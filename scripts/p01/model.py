"""Both encoders expose the same 768 channels. Public forward returns physical requests."""

import hashlib

import torch
from benchmark_v1.common import read
from torch import nn

from .base import DEPS, REVIEW
from .features import input_scale

LAMBDA = 0.30
SEED = 260301
DIMS = {"N0": 5059504, "N1": 5059664}


def weights(net):
  h = hashlib.sha256()
  for name, p in net.named_parameters():
    h.update(name.encode())
    h.update(p.detach().cpu().numpy().tobytes())
  return h.hexdigest()


class Block(nn.Module):
  def __init__(self, n):
    super().__init__()
    self.f = nn.Sequential(nn.Linear(n, n), nn.ReLU(), nn.Linear(n, n))

  def forward(self, x):
    return torch.relu(x + self.f(x))


def dense(a, b):
  return nn.Sequential(nn.Linear(a, b), nn.ReLU())


class Policy(nn.Module):
  def __init__(self, arch, s=None):
    super().__init__()
    self.arch = arch
    s = s or read(REVIEW / "scale.json")
    for k, z in zip(
      ["center", "width", "a", "task"],
      (*input_scale(s), s["action"], s["task"]),
      strict=True,
    ):
      self.register_buffer(k, torch.tensor(z, dtype=torch.float32))
    if arch == "N0":
      self.encoder = nn.Sequential(dense(514, 1056), dense(1056, 768))
    elif arch == "N1":
      self.pose = nn.Sequential(dense(290, 512), Block(512), Block(512))
      self.state = nn.Sequential(dense(352, 256), dense(256, 256))
    else:
      raise ValueError(arch)
    self.trunk = nn.Sequential(
      dense(768, 704), Block(704), Block(704), Block(704), dense(704, 256)
    )
    self.head = nn.Linear(256, 16)
    assert sum(p.numel() for p in self.parameters()) == DIMS[arch]

  def encode(self, x):
    z = (x - self.center) / self.width
    if self.arch == "N0":
      return self.encoder(z)
    return torch.cat((self.pose(z[:, :290]), self.state(z[:, 162:])), dim=-1)

  def forward(self, x):
    return self.head(self.trunk(self.encode(x))) * self.a


def components(net, out, b, task=True, *, subset=None):
  """Masked numerators with whole-batch denominators, optionally restricted to one stratum."""
  y = b[:, 514:530]
  mask = torch.isfinite(y)
  used = mask if subset is None else mask & subset[:, None]
  if not mask.any():
    return None
  d = (out[used] - y[used]) / net.a.expand_as(y)[used]
  square = d.square()
  act = ((1 + square).sqrt() - 1 + 0.04 * square).sum() / mask.sum()
  lj = out.new_zeros(2)
  hands = 0
  if task:
    J = b[:, 530:].reshape(-1, 2, 6, 9)
    for h, dep in enumerate(DEPS.tolist()):
      valid = mask[:, dep].all(1) & torch.isfinite(J[:, h]).all(dim=(1, 2))
      if not valid.any():
        continue
      take = valid if subset is None else valid & subset
      delta = out[take][:, dep] - y[take][:, dep]
      w = (J[take, h] @ delta.unsqueeze(-1)).reshape(-1, 2, 3)
      lj = lj + w.square().sum((0, 2)) / (valid.sum() * net.task.square())
      hands += 1
    lj = lj / max(1, hands)
  return act, lj, hands


def objective(net, b, loss, lam=LAMBDA):
  if not torch.isfinite(b[:, 514:530]).any():
    return None
  r = components(net, net(b[:, :514]), b, loss == "L1")
  assert r is not None
  a, uv, _ = r
  return a + lam * uv.mean(), a, uv


def init(arch, seed=SEED, device="cuda"):
  torch.manual_seed(seed)
  return Policy(arch).to(device)


def update(net, b, opt, loss, lam=LAMBDA):
  opt.zero_grad(set_to_none=True)
  parts = objective(net, b, loss, lam)
  if parts is None:
    return None
  total, a, uv = parts
  total.backward()
  norm = torch.nn.utils.get_total_norm(
    [p.grad for p in net.parameters() if p.grad is not None], error_if_nonfinite=True
  )
  opt.step()
  return dict(
    total=total.item(),
    action=a.item(),
    position=uv[0].item(),
    omega=uv[1].item(),
    gradient=norm.item(),
  )
