"""Causal, diagnostic-only replacements for the explicit R8 IK and reference channels."""

from dataclasses import dataclass

import numpy as np
import torch

from .observations import N
from .rollout import predict_batch_output
from .sequence_dataset import reference_labels

MODES = ("B0", "B1", "B2", "B3", "BV")


@dataclass
class OracleValues:
  """Physical units before normalization. BV is B2 plus true validity in fusion."""

  ik: torch.Tensor | None = None
  ik_mask: torch.Tensor | None = None
  elbow: torch.Tensor | None = None
  elbow_mask: torch.Tensor | None = None
  q_ref: torch.Tensor | None = None
  v_ref: torch.Tensor | None = None
  ref_mask: torch.Tensor | None = None
  replace_validity: bool = False

  @classmethod
  def from_batch(cls, mode, batch, t):
    if mode not in MODES:
      raise ValueError(f"Unknown oracle mode: {mode}")
    values = cls()
    if mode in ("B1", "B3"):
      values.ik, values.ik_mask, values.elbow, values.elbow_mask = (
        batch[key][:, t] for key in ("ik_position", "ik_mask", "elbow", "elbow_mask")
      )
    if mode in ("B2", "B3", "BV"):
      values.q_ref, values.v_ref, values.ref_mask = (
        batch[key][:, t] for key in ("ref_q", "ref_v", "ref_mask")
      )
      values.replace_validity = mode == "BV"
    return values

  @classmethod
  def from_ticks(cls, mode, now, events_by_lane, ticks, device):
    if mode not in MODES:
      raise ValueError(f"Unknown oracle mode: {mode}")
    values = cls()
    if mode in ("B1", "B3"):
      batch = len(ticks)
      max_events = max(map(len, events_by_lane))
      position = np.full((batch, max_events, N), np.nan, np.float32)
      elbow = np.full((batch, max_events, 4), np.nan, np.float32)
      for lane, (events, tick) in enumerate(zip(events_by_lane, ticks, strict=True)):
        for k, (event, label) in enumerate(zip(events, tick.ik_events, strict=True)):
          if (label.event_id, label.stamp_ns) != (event.index, event.stamp_ns):
            raise ValueError("Teacher IK does not belong to this target event")
          if event.available_ns > now:
            raise ValueError("Oracle cannot use an unreceived target")
          if label.admitted and label.result in (1, 2):
            position[lane, k] = label.position
            angles = label.elbow_angle
            elbow[lane, k] = np.stack((np.sin(angles), np.cos(angles)), -1).ravel()
      values.ik = torch.as_tensor(position, device=device)
      values.ik_mask = values.ik.isfinite()
      values.elbow = torch.as_tensor(elbow, device=device)
      values.elbow_mask = values.elbow.isfinite()
    if mode in ("B2", "B3", "BV"):
      data = {
        key: np.stack([getattr(tick, key) for tick in ticks])
        for key in (
          "reference_count",
          "reference_stamp_ns",
          "reference_position",
          "reference_velocity",
        )
      }
      data["decision_ns"] = np.full(len(ticks), now, np.int64)
      # Identical integer-stamp matching as the supervised Trace v2 reader.
      values.q_ref, values.v_ref, values.ref_mask = (
        torch.as_tensor(x, device=device) for x in reference_labels(data)
      )
      values.replace_validity = mode == "BV"
    return values

  def forward(
    self,
    policy,
    control,
    events,
    stamps,
    arrivals,
    event_mask,
    decision_ns,
    state,
    active=None,
  ):
    return policy._forward(
      control,
      events,
      stamps,
      arrivals,
      event_mask,
      decision_ns,
      state,
      active,
      oracle=self,
    )


def predict_oracle_batch(runners, now, inputs, ticks, mode):
  policy = runners[0].policy
  values = OracleValues.from_ticks(
    mode, now, [item[2] for item in inputs], ticks, runners[0].device
  )

  def forward(*args):
    return values.forward(policy, *args)

  output = predict_batch_output(runners, now, inputs, forward=forward)
  return output.acceleration.cpu().numpy(), output
