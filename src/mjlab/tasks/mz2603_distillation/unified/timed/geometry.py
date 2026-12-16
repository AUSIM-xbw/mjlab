"""A fixed depth task-space consistency layer for the learned joint increment.

There is no native IK call, optimizer loop or measured-state reset in the graph.
The 6x6 layer conditions a predicted arm increment on the local FK differential.
"""

import torch
from torch import nn
from torch.nn import functional as F

from ...stage3_losses import HandKinematics


def cross(a, b):
  return torch.stack(
    (
      a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
      a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
      a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
    ),
    -1,
  )


def discrepancy(position, rotation, goal):
  u, v = goal[..., 3:6], goal[..., 6:9]
  w = cross(u, v)
  angle = (
    cross(rotation[..., 0], u) + cross(rotation[..., 1], v) + cross(rotation[..., 2], w)
  ) * 0.5
  return torch.cat((goal[..., :3] - position, angle), -1)


def symmetric_layer(matrix, rhs):
  # SPD from positive damping. Fixed elimination sequence also exports on ONNX.
  cols = torch.cat((matrix, rhs), dim=-1)
  for i in range(6):
    pivot = cols[..., i : i + 1, i : i + 1]
    ratio = cols[..., i : i + 1, :] / pivot
    basis = torch.eye(6, device=matrix.device, dtype=matrix.dtype)[:, i : i + 1]
    cols = cols - (cols[..., i : i + 1] - basis) * ratio
  return cols[..., -1:]


class WristGeometry(nn.Module):
  """Batched FK and a smooth arm-only correction, conditioned on the waist prior."""

  idx: torch.Tensor
  axis: torch.Tensor
  ref: torch.Tensor
  bias: torch.Tensor
  r0: torch.Tensor
  r1: torch.Tensor
  r2: torch.Tensor
  linear: torch.Tensor
  last: torch.Tensor

  def __init__(self):
    super().__init__()
    model = HandKinematics().float()
    if model.pivot.abs().max() != 0 or model.indices[3:10].T.tolist() != [
      list(range(2, 9)),
      list(range(9, 16)),
    ]:
      raise ValueError("Unexpected MZ2603 kinematic chain")
    self.register_buffer("idx", model.indices.T.contiguous())
    skew = model.skew.transpose(0, 1)
    self.register_buffer(
      "axis", torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), -1)
    )
    self.register_buffer("ref", model.reference.T.contiguous())
    self.register_buffer("bias", model.offset.transpose(0, 1).unsqueeze(-1))
    rot = model.rotation.transpose(0, 1)
    self.register_buffer("r0", rot)
    self.register_buffer("r1", rot @ skew)
    self.register_buffer("r2", rot @ model.skew_squared.transpose(0, 1))
    self.register_buffer("linear", torch.tensor([1.0, 1.0, 1.0, 0.20, 0.20, 0.20]))
    self.register_buffer("last", torch.tensor([[0.0, 0.0, 0.0, 1.0]]))

  def frames(self, q):
    theta = (F.pad(q, (0, 1))[:, self.idx] - self.ref)[..., None, None]
    r = self.r0 + self.r1 * theta.sin() + self.r2 * (1 - theta.cos())
    t = torch.cat((r, self.bias.expand_as(r[..., :1])), -1)
    frames = torch.cat((t, self.last.expand_as(t[..., :1, :])), -2)
    for step in (1, 2, 4, 8):
      frames = torch.cat(
        (frames[:, :, :step], frames[:, :, :-step] @ frames[:, :, step:]), dim=2
      )
    return frames

  def forward(self, q):
    frame = self.frames(q)[:, :, -1]
    return frame[..., :3, 3], frame[..., :3, :3]

  def correct(self, q, target, lower, upper, damping=0.013):
    chain = self.frames(q)
    last = chain[:, :, -1]
    p = last[..., :3, 3]
    residual = discrepancy(p, last[..., :3, :3], target) * self.linear
    direction = (chain[:, :, 3:10, :3, :3] @ self.axis[:, 3:10, :, None]).squeeze(-1)
    dp = cross(direction, p[:, :, None, :] - chain[:, :, 3:10, :3, 3])
    jt = torch.cat((dp, direction), -1) * self.linear
    # Downweight joints close to their travel limits, never invert a singular J.
    margin = torch.minimum(q - lower, upper - q)[:, 2:].reshape(-1, 2, 7, 1)
    mobility = 0.04 + 0.96 * (margin / 0.10).clamp(0, 1)
    weight = jt * mobility
    gram = jt.transpose(-2, -1) @ weight
    gram = gram + (damping * damping) * torch.eye(6, device=q.device, dtype=q.dtype)
    update = (weight @ symmetric_layer(gram, residual[..., None])).squeeze(-1)
    update = update / ((update.abs().amax(2, keepdim=True) / 0.11).clamp_min(1))
    return torch.cat((q[:, :2], q[:, 2:] + update.flatten(1)), 1)
