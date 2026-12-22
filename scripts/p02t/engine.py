"""Exact FP32 P01-B update with the frozen P02 schedule and per-source accounting."""

import math
from functools import lru_cache

import numpy as np
import torch
from benchmark_v1.common import checked, read, save, sha
from p01.base import DEPS
from p01.model import Policy, weights
from p01.train import randomness, restore
from p01b.learning import PARAMETERS, Terms, adam_steps, atomic_save, load_state, select

from .core import ARCH, BC, ENDS, OUT, checkpoint, name
from .sampling import ROOT, keyname, mapping

PARTS = ("regular", "compressed", "recovery", "R1", "R2")
SUMS = ("axes", "left", "right", "action", "L_p", "L_w", "R_p", "R_w")
FIELDS = (
  "L0",
  "LJp",
  "LJw",
  "total",
  "norm",
  "axes",
  "left",
  "right",
  *(f"{g}_{s}" for g in PARTS for s in SUMS),
)
PREF = OUT / "preflight"


def rate(t):
  if t <= 4096:
    return 3e-4 * t / 4096
  if t <= BC:
    return 3e-5 + 2.7e-4 * (1 + math.cos(math.pi * (t - 4096) / (BC - 4096))) / 2
  return 1e-5 + 1e-5 * (1 + math.cos(math.pi * (t - BC - 1) / 16383))


def policy(arch, s):
  with torch.random.fork_rng():
    torch.manual_seed(42)
    return Policy(arch, s).cuda()


def load_net(path):
  info = read(path.with_suffix(".json"))
  state = load_state(checked(path, info["sha256"]))
  net = policy(state["arch"], state["scale"])
  net.load_state_dict(state["network"])
  assert weights(net) == state["weights"] == info["weights"]
  return net.requires_grad_(False).eval(), info


def optimizer(net):
  lr = torch.zeros((), device="cuda")
  return torch.optim.AdamW(
    net.parameters(),
    lr=lr,
    capturable=True,
    betas=PARAMETERS["betas"],
    eps=PARAMETERS["eps"],
    weight_decay=PARAMETERS["weight_decay"],
    fused=True,
  )


def step(net, opt, b, partition, columns):
  opt.zero_grad(set_to_none=True)
  terms = Terms(net, net(b[:, :514]), b, columns)
  v = terms.mean()
  loss = select(v, "L1")
  loss.backward()
  norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
  opt.step()
  return torch.cat(
    (
      v.detach(),
      loss.detach().view(1),
      norm.view(1),
      terms.count,
      terms.sums(partition).ravel(),
    )
  )


class Execution:
  """Graph capture does not apply updates. Warm-up uses disposable tensors."""

  def __init__(self, net, opt, arch, s):
    self.net, self.opt = net, opt
    self.lr = opt.param_groups[0]["lr"]
    self.x = torch.zeros(2048, 638, device="cuda")
    self.p = torch.zeros((len(PARTS), 2048), device="cuda")
    cols = tuple(torch.tensor(k, device="cuda") for k in DEPS)
    self.graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
      scratch = policy(arch, s)
      example = optimizer(scratch)
      for _ in range(3):
        step(scratch, example, self.x, self.p, cols)
    torch.cuda.current_stream().wait_stream(stream)
    del scratch, example
    # Adam state must be allocated before capture. For a new controller the
    # first actual update is performed eagerly, using the same operator.
    self.cols = cols
    self.captured = False

  def apply(self, x, p, lr):
    self.x.copy_(x)
    self.p.copy_(p)
    self.lr.copy_(lr)
    if not self.opt.state:
      return step(self.net, self.opt, self.x, self.p, self.cols)
    if not self.captured:
      with torch.cuda.graph(self.graph):
        self.out = step(self.net, self.opt, self.x, self.p, self.cols)
      self.captured = True
    self.graph.replay()
    return self.out

  def train(self, t, data, parts):
    count = len(data)
    rates = np.fromiter((rate(i) for i in range(t + 1, t + count + 1)), dtype="f8")
    lr = torch.as_tensor(rates, device="cuda", dtype=torch.float32)
    log = torch.empty((count, len(FIELDS)), device="cuda")
    for i in range(count):
      log[i].copy_(self.apply(data[i], parts[i], lr[i]))
    values = log.cpu().numpy()
    assert np.isfinite(values).all() and (values[:, 5] > 0).all()
    assert int(next(iter(self.opt.state.values()))["step"]) == t + count
    return rates, values


@lru_cache(maxsize=9)
def quotas(key, arm):
  with np.load(ROOT / "quotas.npz") as z:
    return z[key if arm == "BC" else key + "-" + arm].astype("i8").cumsum(0)


def sampler(g, arm, t, online):
  key = keyname(g)
  h = read(PREF / "orders.json")
  entry = h["files"][key + "-" + arm]
  prefix = (
    quotas(key, "BC")[min(t, BC) - 1] if t else np.zeros(len(h["names"]) + 1, "i8")
  )
  r = max(t - BC, 0)
  if r:
    prefix = prefix + quotas(key, arm)[r - 1]
  return dict(
    seed=42,
    order=entry["sha256"],
    file=mapping(g, arm).name,
    stored_stream=True,
    step=t if arm == "BC" else r,
    draws=int(t) * 2048,
    consumed=prefix.tolist(),
    online=online,
    r1=1024 * min(r, 8192) + 256 * max(0, r - 8192) if arm == "DA" else 0,
    r2=768 * max(0, r - 8192) if arm == "DA" else 0,
  )


class Trainer:
  def __init__(self, g, arm, path=None):
    self.g, self.arm = g, arm
    self.scale = read(OUT / "data/scale.json")
    self.arch = ARCH[g]
    self.net = policy(self.arch, self.scale)
    self.opt = optimizer(self.net)
    self.config = sha(PREF / "formal.json")
    self.parent = None
    self.t = 0
    self.online = {}
    if path is not None:
      m = read(path.with_suffix(".json"))
      st = load_state(checked(path, m["sha256"]))
      assert (
        st["group"] == g and st["config"] == self.config and st["scale"] == self.scale
      )
      self.net.load_state_dict(st["network"])
      assert weights(self.net) == st["weights"] == m["weights"]
      self.t = st["steps"]
      if self.t:
        self.opt.load_state_dict(st["optimizer"])
        self.opt.param_groups[0]["lr"] = self.opt.param_groups[0]["lr"].to("cuda")
        assert self.t == adam_steps(self.opt) == st["scheduler"]["step"]
        assert st["scheduler"]["lr"] == rate(self.t)
      assert st["sampler"] == sampler(g, st["arm"], self.t, st["online"])
      if st["arm"] == arm:
        self.parent = st["parent"]
        self.online = st["online"]
      else:
        assert st["arm"] == "BC" and self.t == BC and arm in ("DA", "BCplus")
        self.parent = m["sha256"]
      restore(st["rng"])
    self.net.train()

  def start(self):
    return Execution(self.net, self.opt, self.arch, self.scale)

  def save(self, path=None):
    assert self.t == adam_steps(self.opt)
    path = checkpoint(self.g, self.arm, self.t) if path is None else path
    sch = dict(
      step=self.t,
      lr=rate(self.t),
      next_lr=rate(self.t + 1) if self.t < ENDS[-1] else None,
    )
    meta = dict(
      group=self.g,
      arm=self.arm,
      step=self.t,
      id=name(self.g, self.arm, self.t),
      parent=self.parent,
      arch=self.arch,
      weights=weights(self.net),
      config=self.config,
      online=self.online,
      scheduler=sch,
      sampler=sampler(self.g, self.arm, self.t, self.online),
    )
    atomic_save(
      dict(
        **meta,
        network=self.net.state_dict(),
        steps=self.t,
        optimizer=self.opt.state_dict(),
        rng=randomness(),
        scale=self.scale,
      ),
      path,
    )
    save(
      path.with_suffix(".json"),
      dict(**meta, sha256=sha(path), bytes=path.stat().st_size),
    )
    return path
