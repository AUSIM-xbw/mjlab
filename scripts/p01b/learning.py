"""Formal loss and optimizer. Adam clocks count completed real updates."""

import copy
import math
import random
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from benchmark_v1.common import digest, read
from benchmark_v1.runtime import configure
from p01.base import DEPS
from p01.model import Policy, weights
from p01.train import randomness, restore

from .common import CACHE, LAMBDA, REPORT, SEED


class AdamOptions(TypedDict):
  lr: float
  betas: tuple[float, float]
  eps: float
  weight_decay: float
  fused: bool


PARAMETERS: AdamOptions = dict(
  lr=3e-4, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01, fused=True
)


def setup():
  configure()
  torch.use_deterministic_algorithms(True)
  random.seed(SEED)
  np.random.seed(SEED)
  torch.manual_seed(SEED)
  assert (
    torch.get_default_dtype() == torch.float32
    and not torch.backends.cuda.matmul.allow_tf32
  )


def rate(t):
  if t <= 410:
    return 3e-4 * t / 410
  if t <= 8192:
    return 3e-5 + 2.7e-4 * (1 + math.cos(math.pi * (t - 410) / 7782)) / 2
  return 1e-5 + 2e-5 * (1 + math.cos(math.pi * (t - 8193) / 1023)) / 2


def select(total, loss):
  return total[0] + (LAMBDA * total[1:].mean() if loss == "L1" else 0.0)


class Terms:
  """Per-tick sufficient statistics. A partition uses either its own or full denominators."""

  def __init__(self, net, y, b, columns=None):
    target = b[:, 514:530]
    axis = torch.isfinite(target)
    delta = torch.where(axis, y - target, 0.0)
    err = (delta / net.a).square()
    self.act = ((1 + err).sqrt() - 1 + 0.04 * err).sum(1)
    j = b[:, 530:].view(-1, 2, 6, 9)
    # Two contiguous arm slices and the same two waist columns for both hands.
    cols = columns if columns is not None else [k.tolist() for k in DEPS]
    m = torch.stack([axis[:, c].all(1) for c in cols], 1) & torch.isfinite(j).all(
      (2, 3)
    )
    w = torch.stack([delta[:, c] for c in cols], 1)
    r = (torch.where(m[:, :, None, None], j, 0.0) @ w.unsqueeze(-1)).reshape(
      -1, 2, 2, 3
    )
    self.lj = r.square().sum(-1) / net.task.square()
    self.den = torch.cat((axis.sum(1, keepdim=True), m), 1)
    self.count = self.den.sum(0)

  def mean(self, mask=None, whole=False):
    act = self.act
    lj = self.lj
    n = self.count
    if mask is not None:
      act = act * mask
      lj = lj * mask[:, None, None]
      if not whole:
        n = (self.den * mask[:, None]).sum(0)
    hands = n[1:]
    geo = (lj.sum(0) / hands.clamp_min(1)[:, None]).sum(0) / (
      hands > 0
    ).sum().clamp_min(1)
    return torch.cat(((act.sum() / n[0].clamp_min(1)).view(1), geo))

  def sums(self, mask):
    # Counts, L0 and the two per-hand (p,w) numerators. Accumulate across updates.
    q = torch.cat(
      (self.den, self.act.detach()[:, None], self.lj.detach().flatten(1)), 1
    )
    return mask.to(q.dtype) @ q


def load_network(arch, state):
  # Loading a model must not advance the optimizer RNG.
  with torch.random.fork_rng():
    net = Policy(arch)
  net.load_state_dict(state)
  return net.to("cuda")


def atomic_save(obj, p):
  p = Path(p)
  p.parent.mkdir(exist_ok=True, parents=True)
  tmp = p.with_suffix(".part")
  torch.save(obj, tmp)
  tmp.replace(p)


def load_state(p):
  return torch.load(p, weights_only=False, map_location="cpu")


def adam_steps(opt):
  clocks = {int(state["step"].item()) for state in opt.state.values()}
  return clocks.pop() if len(clocks) == 1 else 0 if not clocks else -1


def update(net, opt, b, loss, t, partitions=None):
  for group in opt.param_groups:
    group["lr"] = rate(t)
  opt.zero_grad(set_to_none=True)
  terms = Terms(net, net(b[:, :514]), b)
  v = terms.mean()
  total = select(v, loss)
  total.backward()
  before = torch.nn.utils.clip_grad_norm_(
    net.parameters(), 1.0, error_if_nonfinite=True
  )
  opt.step()
  row = torch.cat((v.detach(), total.detach().view(1), before.view(1), terms.count))
  if partitions is not None:
    row = torch.cat((row, terms.sums(partitions).ravel()))
  return row


def sampler_state(t, arm, pools):
  return dict(
    order=read(REPORT / "preflight/sampler.json")["order"],
    cursor=t,
    half=arm == "DA",
    r1=0 if arm != "DA" else 1024 * min(512, t - 8192) + 256 * max(0, t - 8704),
    r2=0 if arm != "DA" else 768 * max(0, t - 8704),
    pools=copy.deepcopy(pools),
  )


class Trainer:
  def __init__(self, group, arm, path):
    self.group = group
    self.arm = arm
    state = load_state(path)
    self.net = load_network(group[:2], state["network"])
    assert weights(self.net) == state["weights"]
    self.opt = torch.optim.AdamW(self.net.parameters(), **PARAMETERS)
    self.t = state["steps"]
    self.pool = {}
    self.logs = []
    self.origin = state["weights"]
    self.schedule = dict(step=self.t, next_lr=rate(self.t + 1))
    if self.t:
      assert state["group"] == group and state["arm"] in ("BC", arm)
      self.opt.load_state_dict(state["optimizer"])
      self.pool = state["sampler"]["pools"]
      assert state["sampler"] == sampler_state(self.t, state["arm"], self.pool)
      assert self.t == adam_steps(self.opt) == state["scheduler"]["step"]
      assert self.opt.param_groups[0]["lr"] == rate(self.t)
      if arm == state["arm"]:
        self.logs = state["updates"]
        self.origin = state["origin"]
      else:
        assert self.t == 8192 and arm in ("DA", "BCplus")
    else:
      assert state["arch"] == group[:2] and arm == "BC"
    restore(state["rng"])
    self.net.train()

  def save(self, p):
    assert adam_steps(self.opt) == self.t
    sch = dict(
      step=self.t, lr=rate(self.t), next_lr=rate(self.t + 1) if self.t < 9216 else None
    )
    state = dict(
      group=self.group,
      arm=self.arm,
      steps=self.t,
      origin=self.origin,
      network=self.net.state_dict(),
      optimizer=self.opt.state_dict(),
      scheduler=sch,
      sampler=sampler_state(self.t, self.arm, self.pool),
      weights=weights(self.net),
      rng=randomness(),
      updates=self.logs,
      config=digest(read(REPORT / "config/formal.json")),
    )
    atomic_save(state, p)
    return state["weights"]


def gpu_data(split):
  x = np.load(CACHE / f"{split}.npy", mmap_mode="c")
  return torch.from_numpy(x).cuda()
