"""Weight sharing for the short-horizon control head, fitted from Train actions.

Learn a 7-input response on each of the 1, 2 and 3 interval cases. No QP data,
solver output other than demonstrations, control weights or horizon matrices
are used. A bounded learned residual captures deviations near saturation.
"""

import torch
from torch import nn


def response_features(q, v, previous, position, velocity):
  times = torch.arange(1, 4, device=q.device, dtype=q.dtype) * 0.005
  delta = position[:, 1:].transpose(1, 2) - q[:, :, None] - v[:, :, None] * times
  dv = velocity[:, 1:].transpose(1, 2) - v[:, :, None]
  return torch.cat((delta * 25, dv, previous[:, :, None] * 0.1), dim=-1)


class AxisResponse(nn.Module):
  maximum: torch.Tensor

  def __init__(self):
    super().__init__()
    self.coefficients = nn.Parameter(torch.zeros(3, 7))
    first, second, final = nn.Linear(10, 48), nn.Linear(48, 48), nn.Linear(48, 1)
    self.net = nn.Sequential(first, nn.SiLU(), second, nn.SiLU(), final)
    nn.init.zeros_(final.weight)
    nn.init.zeros_(final.bias)
    self.register_buffer(
      "maximum",
      torch.tensor([30.0, 30.0] + [60.0] * 5 + [80.0] * 2 + [60.0] * 5 + [80.0] * 2),
    )

  def forward(self, obs, q, v, valid, vm):
    feature = response_features(obs[:, 306:322], obs[:, 322:338], obs[:, 338:354], q, v)
    count = (valid[:, 1:] > 0.5).to(obs.dtype).sum(1)
    idx = (count - 1).clamp(0, 2).long()
    response = (feature * self.coefficients[idx]).sum(-1)
    clip = (response / self.maximum).clamp(-1, 1)
    extra = torch.stack((obs[:, 322:338] / vm, clip, count / 3.0), dim=2)
    correction = self.net(
      torch.cat((feature / self.maximum[..., None] * 10, extra), dim=-1).clamp(-4, 4)
    ).squeeze(-1)
    raw = response + self.maximum * correction
    return torch.maximum(-self.maximum, torch.minimum(self.maximum, raw))


class MotionResidual(nn.Module):
  """Bounded tangent features trained on complete previews at Student visits."""

  def __init__(self):
    super().__init__()
    self.gain = nn.Parameter(torch.zeros(2))

  def forward(self, a, velocity, valid, maximum):
    # Shared across all joints. The second feature describes the change in
    # reference velocity over the 15 ms horizon. No time or pose is shifted.
    full = (valid > 0.5).all(dim=1)
    mean = velocity.mean(1)
    change = velocity[:, 3] - velocity[:, 0]
    residual = 0.12 * self.gain[0] * mean + 2.25 * self.gain[1] * change
    raw = a + torch.where(full, residual.clamp(-1.5, 1.5), 0.0)
    return torch.maximum(-maximum, torch.minimum(maximum, raw))
