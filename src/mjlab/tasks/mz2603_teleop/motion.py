"""Structured perturbations of an H50 actor for paired policy search."""

import copy

import torch
from torch import nn

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import (
  POSE_CHANGE,
  POSE_ERROR,
)


class MotionMLP(nn.Module):
  """Allow the spatial branch to read the same observed history as the second branch."""

  def __init__(self, source):
    super().__init__()
    self.spatial = copy.deepcopy(source.spatial)
    self.history = copy.deepcopy(source.history)
    self.merge = copy.deepcopy(source.merge)
    self.middle = copy.deepcopy(source.middle)
    self.control = copy.deepcopy(source.control)
    old = self.spatial[0]
    self.spatial[0] = nn.Linear(
      384, 512, device=old.weight.device, dtype=old.weight.dtype
    )
    with torch.no_grad():
      self.spatial[0].weight.zero_()
      self.spatial[0].weight[:, :70].copy_(old.weight)
      self.spatial[0].bias.copy_(old.bias)

  def forward(self, x):
    features = torch.cat((self.spatial(x), self.history(x[:, 70:])), 1)
    return self.control(self.middle(self.merge(features)))


@torch.no_grad()
def perturb(
  source,
  near=0.0,
  mid=0.0,
  far=0.0,
  anchor=0.0,
  rot=1.0,
  gain=1.0,
  rgain=1.0,
  history=1.0,
  output=1.0,
  velocity=1.0,
  gap=1.0,
  inertia=1.0,
  damping=1.0,
):
  """Build a deterministic MLP. All parameter changes happen before inference.

  Directions in weight space are tied across hands and expressed in nominal
  5 ms units. Actual packet availability and ages remain those of the host.
  """
  net = (
    MotionMLP(source) if any((near, mid, far, anchor)) else copy.deepcopy(source)
  ).eval()
  w = net.spatial[0].weight
  h = net.history[0].weight
  factors = w.new_tensor(POSE_CHANGE / POSE_ERROR)
  pose = w.new_tensor(([gain] * 3 + [rgain] * 6) * 2)
  angular = w.new_tensor(([1.0] * 3 + [rot] * 6) * 2)
  for i, coeff in enumerate([near, mid, 0.0, far, 0.0, anchor]):
    offset = 120 + 22 * i
    if coeff:
      w[:, offset : offset + 18].copy_(
        w[:, :18] * (-coeff / (5 * (i + 1)) * factors * angular)
      )
    h[:, offset - 70 : offset - 52].mul_(history)
  w[:, :18].mul_(pose)
  w[:, 36:52].mul_(velocity)
  h[:, :16].mul_(gap)
  h[:, 16:32].mul_(damping)
  h[:, 32:48].mul_(inertia)
  net.control[-1].weight.mul_(output)
  net.control[-1].bias.mul_(output)
  return net
