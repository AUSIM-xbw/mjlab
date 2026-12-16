"""On-policy variance reduction and optional PPO weight tying for H50."""

import copy

import torch
from torch import nn
from torch.nn import functional as F


def exploration_scale(scale: torch.Tensor, rms: float):
  """Match H50's per-axis training scales while preserving total noise power."""
  if scale.shape != (16,) or not torch.isfinite(scale).all() or (scale <= 0).any():
    raise ValueError("Expected sixteen finite positive H50 acceleration scales")
  if not 0 < rms < float("inf"):
    raise ValueError("Expected a finite positive exploration RMS")
  return rms * scale / scale.square().mean().sqrt()


class TiedActor(nn.Module):
  """Learn a small number of shared directions in existing MLP layers.

  Identity initialization has zero changes to H50. No input transformation
  or residual controller is needed at replay. The training graph and the
  exported actor use the same effective linear maps, down to FP32 rounding.
  """

  directions: torch.Tensor
  names = (
    "position",
    "rotation",
    "history_position",
    "history_rotation",
    "arm_velocity",
    "gap",
    "damping",
    "inertia",
    "pitch_bias",
    "pitch_velocity",
    "yaw_velocity",
  )

  def __init__(self, source):
    super().__init__()
    self.source = source.requires_grad_(False)
    weight = source.spatial[0].weight
    self.delta = nn.Parameter(weight.new_zeros(len(self.names)))
    directions = weight.new_zeros((len(self.names), 384 + 16))
    for hand in range(2):
      now = 9 * hand
      directions[0, now : now + 3] = 1
      directions[1, now + 3 : now + 9] = 1
      for j in range(6):
        k = 120 + j * 22 + now
        directions[2, k : k + 3] = 1
        directions[3, k + 3 : k + 9] = 1
    directions[4, 38:52] = 0.25
    directions[5, 70:86] = 0.2
    directions[6, 86:102] = 0.3
    directions[7, 102:118] = 0.08
    directions[8, 385] = 1.0
    directions[9, 37] = 0.25
    directions[10, 36] = 0.25
    self.register_buffer("directions", directions)

  def effective(self):
    x = self.delta @ self.directions
    return (
      self.source.spatial[0].weight * (1 + x[:70]),
      self.source.history[0].weight * (1 + x[70:384]),
      self.source.control[-1].weight,
      self.source.control[-1].bias + x[384:],
    )

  def forward(self, x):
    spatial, history, output, bias = self.effective()
    net = self.source
    s = F.linear(x[:, :70], spatial, net.spatial[0].bias)
    h = F.linear(x[:, 70:], history, net.history[0].bias)
    for layer in list(net.spatial)[1:]:
      s = layer(s)
    for layer in list(net.history)[1:]:
      h = layer(h)
    y = net.middle(net.merge(torch.cat((s, h), dim=1)))
    for layer in list(net.control)[:-1]:
      y = layer(y)
    return F.linear(y, output, bias)

  @torch.no_grad()
  def fold(self):
    model = copy.deepcopy(self.source)
    spatial, history, output, bias = self.effective()
    model.spatial[0].weight.copy_(spatial)
    model.history[0].weight.copy_(history)
    model.control[-1].weight.copy_(output)
    model.control[-1].bias.copy_(bias)
    return model


class TemporalActor(TiedActor):
  """Projected PPO around the BC weights, with separate time and joint groups.

  Only training parameters are projected. The 384 observations, physical
  action, executor and measurement paths are untouched. All multipliers
  start at identity and disappear into ordinary linear maps at export.
  """

  names = TiedActor.names + (
    "recent_position",
    "recent_rotation",
    "past_position",
    "past_velocity",
    "past_applied",
    "waist_gap",
    "waist_damping",
    "yaw_response",
    "pitch_response",
    "proximal_response",
    "wrist_response",
  )
  radius: torch.Tensor

  def __init__(self, source):
    super().__init__(source)
    d = F.pad(self.directions, (0, 16))
    # Separate the three most recent displacement features from older ones.
    d[11:13, 120:186] = d[2:4, 120:186]
    d[2:4, 120:186] = 0
    for start in (256, 304):
      d[13, start : start + 16] = 0.25
      d[14, start + 16 : start + 32] = 0.25
      d[15, start + 32 : start + 48] = 0.125
    d[13, 352:384] = 0.25
    d[5, 70:72] = 0
    d[6, 86:88] = 0
    d[16, 70:72] = 0.125
    d[17, 86:88] = 0.25
    # The last sixteen columns are shared directions in the output layer.
    d[18, 400] = 0.5
    d[19, 401] = 0.5
    for start in (402, 409):
      d[20, start : start + 4] = 0.25
      d[21, start + 4 : start + 7] = 0.25
    self.directions = d
    radius = d.new_tensor(
      [
        0.32,
        0.30,
        0.25,
        0.25,
        0.24,
        0.35,
        0.25,
        0.75,
        0.065,
        0.4,
        0.4,
        0.25,
        0.25,
        0.3,
        0.4,
        0.6,
        0.4,
        0.4,
        0.45,
        0.45,
        0.4,
        0.4,
      ]
    )
    if len(radius) != len(self.names):
      raise ValueError("Mismatched parameter projection")
    self.register_buffer("radius", radius)

  @torch.no_grad()
  def project(self):
    self.delta.clamp_(-self.radius, self.radius)

  def effective(self):
    x = self.delta @ self.directions
    output = 1 + x[400:]
    return (
      self.source.spatial[0].weight * (1 + x[:70]),
      self.source.history[0].weight * (1 + x[70:384]),
      self.source.control[-1].weight * output[:, None],
      self.source.control[-1].bias * output + x[384:400],
    )


class WaistActor(TemporalActor):
  """Adapt how each learned hidden feature drives yaw and pitch.

  The two readout rows are existing MLP weights. A separate training
  parameter for each connection permits a posture-dependent response
  without introducing another observation, layer or controller at replay.
  """

  limit = 0.5

  def __init__(self, source):
    super().__init__(source)
    self.waist_delta = nn.Parameter(torch.zeros_like(source.control[-1].weight[:2]))

  @torch.no_grad()
  def project(self):
    super().project()
    self.waist_delta.clamp_(-self.limit, self.limit)

  def effective(self):
    spatial, history, output, bias = super().effective()
    waist = output[:2] * (1 + 0.25 * self.waist_delta)
    return spatial, history, torch.cat((waist, output[2:])), bias


class TargetHistoryActor(TemporalActor):
  """Adapt the six target displacements in the existing history layer.

  In addition to the shared directions, learn only the connections from
  the 18 pose differences in each packet. The added weights contribute
  exactly zero when the six stored poses equal the most recent target.
  Leave the clock, validity and feedback columns out of this extra update.
  """

  limit = 0.5
  scale = 1 / 150  # With LR 9e-4, matches a 6e-6 history-layer step.

  def __init__(self, source):
    super().__init__(source)
    weight = source.history[0].weight
    if weight.shape != (256, 314):
      raise ValueError("Target-history adaptation requires the H50 layout")
    self.target_delta = nn.Parameter(weight.new_zeros((256, 6, 18)))

  @torch.no_grad()
  def project(self):
    super().project()
    self.target_delta.clamp_(-self.limit, self.limit)

  def effective(self):
    spatial, history, output, bias = super().effective()
    # Host columns [120,252), after the 70 spatial inputs. Each slot
    # ends with two validity flags and two clock features.
    update = F.pad(self.target_delta, (0, 4)).flatten(1)
    update = F.pad(update, (120 - 70, 384 - 252))
    return spatial, history + self.scale * update, output, bias


class PostureActor(TargetHistoryActor):
  """Learn how measured configuration affects the existing spatial branch.

  Retain H50's target error, validity and velocity columns under the shared
  update. Give the 16 joint positions and 18 measured FK features separate
  small updates. This adds no features or inference-time operations.
  """

  posture_scale = 1 / 600

  def __init__(self, source):
    super().__init__(source)
    weight = source.spatial[0].weight
    if weight.shape != (512, 70):
      raise ValueError("Posture adaptation requires the H50 spatial layer")
    self.posture_delta = nn.Parameter(weight.new_zeros((512, 34)))

  @torch.no_grad()
  def project(self):
    super().project()
    self.posture_delta.clamp_(-self.limit, self.limit)

  def effective(self):
    spatial, history, output, bias = super().effective()
    q = F.pad(self.posture_delta[:, :16], (20, 16))
    update = torch.cat((q, self.posture_delta[:, 16:]), dim=1)
    return spatial + self.posture_scale * update, history, output, bias


def tied_actor(source, profile="baseline"):
  if profile == "baseline":
    return TiedActor(source)
  if profile == "temporal":
    return TemporalActor(source)
  if profile == "waist":
    return WaistActor(source)
  if profile == "target":
    return TargetHistoryActor(source)
  if profile == "posture":
    return PostureActor(source)
  raise ValueError(f"Unknown weight sharing profile: {profile}")


def _cross_baseline(diff, alive, mass, raw):
  """Predict a pair's reward difference with past samples only.

  Fit on the other half of the independent recording pairs. This avoids
  using a pair's own future to choose its baseline. There is no intercept,
  so the baseline vanishes at rollout and episode starts. Keep the estimator
  antisymmetric under swapping the two lanes in any pair.
  """
  if diff.shape[1] < 2:
    raise ValueError("Cross fitting needs at least two recording pairs")
  lags = (1, 2, 4, 8, 16)
  # Episode index changes at the first sample following termination.
  episode = F.pad((1 - alive[:-1]).cumsum(0), (0, 0, 1, 0))
  features = []
  for lag in lags:
    x = torch.zeros_like(diff)
    x[lag:] = diff[:-lag] * (episode[lag:] == episode[:-lag])
    features.append(x * mass)
  features = torch.stack(features, dim=-1).double()
  baseline = torch.empty_like(raw)
  for fold in (0, 1):
    design = features[:, 1 - fold :: 2].reshape(-1, len(lags))
    y = raw[:, 1 - fold :: 2].flatten().double()
    cov = design.T @ design
    ridge = cov.diagonal().mean().clamp_min(1e-12) * 1e-3
    cov.diagonal().add_(ridge)
    coef = torch.linalg.solve(cov, design.T @ y)
    baseline[:, fold::2] = (features[:, fold::2] @ coef).to(raw.dtype)
  return baseline


@torch.no_grad()
def paired_advantage(
  rewards, done, decay, *, center=True, cross_fit=False, diagnostics=None
):
  """Independent exploration on two lanes with identical exogenous conditions.

  Subtract the other lane's discounted reward-to-go at the same clock tick.
  No other lane's observation or action is exposed to the policy. Optional
  lagged baseline uses rewards strictly before the current pair of actions.
  Truncate the actor estimate at the end of a rollout or recording. Critic
  targets are still RSL-RL returns with their original timeout bootstrap.
  """
  if rewards.ndim != 2 or rewards.shape[1] % 2 or done.shape != rewards.shape:
    raise ValueError("Need [time, 2 * pairs] rewards and paired episode boundaries")
  if not torch.equal(done[:, ::2], done[:, 1::2]):
    raise ValueError("Asynchronous paired rollouts")
  if not 0 < decay <= 1:
    raise ValueError("Invalid reward discount")
  diff = rewards[:, ::2] - rewards[:, 1::2]
  alive = 1 - done[:, ::2].to(diff.dtype)
  raw = torch.zeros_like(diff)
  mass = torch.zeros_like(diff)
  raw[-1] = diff[-1]
  mass[-1] = 1
  for i in range(len(diff) - 2, -1, -1):
    raw[i] = diff[i] + decay * alive[i] * raw[i + 1]
    mass[i] = 1 + decay * alive[i] * mass[i + 1]
  if cross_fit:
    if diagnostics is not None:
      previous = raw.clone()
      previous[1:] -= mass[1:] * alive[:-1] * diff[:-1]
      diagnostics["paired_raw_rms"] = raw.square().mean().sqrt().item()
      diagnostics["paired_center_rms"] = previous.square().mean().sqrt().item()
    raw -= _cross_baseline(diff, alive, mass, raw)
  elif center:
    # Cancel slowly changing offsets between diverging integral states.
    raw[1:] -= mass[1:] * alive[:-1] * diff[:-1]
  return torch.stack((raw, -raw), dim=-1).flatten(1)
