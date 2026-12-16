"""A feed-forward policy. No solver, kinematics or hidden rollout in the graph."""

import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from ..model import ResidualBlock
from ..timed.corpus import sha
from .features import DIMS, POSE_ERROR


@dataclass(frozen=True)
class Layout:
  dim: int = 384
  width: int = 768

  def __post_init__(self):
    if self.dim not in DIMS or self.width not in (640, 768, 960):
      raise ValueError("Unregistered layout")

  @property
  def size(self):
    w = self.width
    return (
      71 * 512
      + 4 * 513 * 512
      + (self.dim - 69) * 256
      + 257 * 256
      + 769 * w
      + 6 * (w + 1) * w
      + (w + 1) * 256
      + 257 * 16
    )


DEFAULT_LAYOUT = Layout()


class MLP(nn.Module):
  """Forward predicts standardized absolute acceleration. Fold units for export."""

  def __init__(self, layout=DEFAULT_LAYOUT):
    super().__init__()
    self.layout = layout
    w = layout.width
    self.spatial = nn.Sequential(
      nn.Linear(70, 512), nn.ReLU(), ResidualBlock(512), ResidualBlock(512)
    )
    self.history = nn.Sequential(
      nn.Linear(layout.dim - 70, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU()
    )
    self.merge = nn.Sequential(nn.Linear(768, w), nn.ReLU(), ResidualBlock(w))
    self.middle = ResidualBlock(w)
    self.control = nn.Sequential(
      ResidualBlock(w), nn.Linear(w, 256), nn.ReLU(), nn.Linear(256, 16)
    )
    if sum(p.numel() for p in self.parameters()) != layout.size:
      raise ValueError("Policy size differs from registered architecture")

  def layers(self, x):
    fused = torch.cat((self.spatial(x[:, :70]), self.history(x[:, 70:])), 1)
    first = self.merge(fused)
    second = self.middle(first)
    return self.control(second), first, second

  def forward(self, x):
    return self.layers(x)[0]

  @torch.no_grad()
  def export_model(self, a_scale):
    """One learned linear output in rad/s². No auxiliary heads or post-processor."""
    result = copy.deepcopy(self).cpu().eval()
    head = result.control[-1]
    assert isinstance(head, nn.Linear) and head.bias is not None
    factor = torch.as_tensor(a_scale).cpu()
    head.weight.mul_(factor[:, None])
    head.bias.mul_(factor)
    return result

  @torch.no_grad()
  def initialize(self, parent):
    if sha(parent["path"]) != parent["sha256"]:
      raise ValueError("Changed D6 parent")
    src = torch.load(parent["path"], map_location="cpu", weights_only=True)[
      "policy_state_dict"
    ]
    old = src["kinematic.0.weight"]
    # First 20 and final 50 columns only. Change the absolute target basis
    # to (target - measured FK) and measured FK, exactly at initialization.
    w = torch.cat((old[:, :20], old[:, 45:]), 1)
    w[:, 52:70] += old[:, :18]
    w[:, :18] *= torch.from_numpy(POSE_ERROR) / src["pose_scale"]
    self.spatial.load_state_dict(
      {
        k: w if k == "0.weight" else src["kinematic." + k]
        for k in self.spatial.state_dict()
      }
    )


class TrainingModel(nn.Module):
  def __init__(self, layout=DEFAULT_LAYOUT):
    super().__init__()
    self.policy = MLP(layout)
    self.ik = nn.Linear(layout.width, 20)
    self.ref = nn.Linear(layout.width, 192)

  def forward(self, x):
    a, h1, h2 = self.policy.layers(x)
    return a, self.ik(h1), self.ref(h2)


def save(path, net, scale, opt, step, **extra):
  path = Path(path)
  tmp = path.with_suffix(".partial")
  torch.save(
    dict(
      layout=asdict(net.policy.layout),
      model=net.state_dict(),
      stats={k: torch.as_tensor(v) for k, v in scale.items()},
      optimizer=opt.state_dict(),
      step=step,
      **extra,
    ),
    tmp,
  )
  tmp.replace(path)


def load(path, device="cpu"):
  data = torch.load(path, map_location="cpu", weights_only=True)
  model = TrainingModel(Layout(**data["layout"]))
  model.load_state_dict(data["model"])
  return model.to(device), {k: v.numpy() for k, v in data["stats"].items()}
