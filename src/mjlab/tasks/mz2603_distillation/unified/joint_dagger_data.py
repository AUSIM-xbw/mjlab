"""Read-only episode columns for causal joint BC and same-state DAgger."""

from dataclasses import fields
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .observation import SLICES, N
from .storage import MappedArrays
from .student_history import CausalHistory

FORCED_HOLD = ("target_jump", "all_hands_missing", "malformed_target")
COLUMNS = (
  "observation",
  "event_present",
  "feedback_fresh",
  "reseed",
  "source_ns",
  "target_arrival_ns",
  "decision_ns",
  "ik_q",
  "ik_mask",
  "ik_elbow",
  "elbow_mask",
  "reference_q",
  "reference_v",
  "reference_valid",
  "reference_supervise",
  "action",
  "action_mask",
  "guard_reason",
)
DIFFICULTY = (
  "ik_rejection",
  "braking_or_hold",
  "nominal_limit",
  "reseed",
  "low_arm_speed",
  "arm_velocity_reversal",
  "task_error_above_scale",
)


def supervise_mask(arrays):
  return (
    arrays["action_mask"].any(-1)
    | arrays["ik_mask"].any(-1)
    | arrays["elbow_mask"].any(-1)
    | arrays["reference_supervise"]
  )


class SequenceStore:
  def __init__(self, records, arm_angles, *, cached_episodes=96):
    self.records = records
    self.arm_angles = arm_angles
    self.columns = lru_cache(maxsize=cached_episodes)(self._columns)

  def _columns(self, index):
    record = self.records[index]
    home = Path(record["arrays"])
    names = (*COLUMNS, "state_q", "target_origin_ns")
    if record["kind"] == "dagger":
      names = (*names, "task_weight", "difficulty")
    arrays = MappedArrays(home, names)
    return {key: arrays[key] for key in names}

  def window(self, descriptors, loss_mask, device, steps):
    """Pad inactive tails while carrying the active lane history separately."""
    block = []
    for index, start, count in descriptors:
      if not 0 < count <= steps or not 0 <= start:
        raise ValueError("Invalid frozen episode window")
      arrays = self.columns(int(index))
      positions = np.minimum(np.arange(start, start + steps), start + count - 1)
      data = {name: arrays[name][positions] for name in COLUMNS}
      if start + count > len(arrays["decision_ns"]):
        raise ValueError("Window exceeds the recorded episode")
      data["now_ns"] = data.pop("decision_ns") + arrays["target_origin_ns"]
      data["forced_hold"] = np.isin(data.pop("guard_reason"), FORCED_HOLD)
      data["active"] = np.arange(steps) < count
      q = arrays["state_q"][start : start + count]
      elbows = np.stack([self.arm_angles(measured) for measured in q])
      data["measured_elbow"] = elbows[positions - start]
      kind = self.records[index]["kind"]
      data["dagger"] = np.full(steps, kind == "dagger")
      data["task_weight"] = (
        arrays["task_weight"][positions]
        if kind == "dagger"
        else np.ones(steps, np.float32)
      )
      data["difficulty"] = (
        arrays["difficulty"][positions]
        if kind == "dagger"
        else np.zeros((steps, len(DIFFICULTY)), dtype=bool)
      )
      block.append(data)
    batch = {
      key: torch.from_numpy(np.stack([lane[key] for lane in block])).to(device)
      for key in block[0]
    }
    batch["loss_mask"] = torch.from_numpy(np.asarray(loss_mask).copy()).to(device)
    return batch


def reset_new_lanes(history, batch, new):
  seed_q = batch["observation"][:, 0, SLICES["state_q"]].reshape(-1, 4, N)[:, -1]
  reset = CausalHistory.reset(seed_q, batch["measured_elbow"][:, 0])
  if history is None:
    if not new.all():
      raise ValueError("A fresh causal run must start at episode boundaries")
    return reset
  use_reset = torch.as_tensor(new.copy(), device=seed_q.device)
  state = type(reset.state)(
    *(
      torch.where(
        use_reset.reshape((-1,) + (1,) * (candidate.ndim - 1)),
        candidate,
        getattr(history.state, field.name),
      )
      for field in fields(reset.state)
      for candidate in (getattr(reset.state, field.name),)
    )
  )
  return CausalHistory(
    state,
    torch.where(use_reset, reset.last_source_ns, history.last_source_ns),
    torch.where(use_reset, reset.last_arrival_ns, history.last_arrival_ns),
  )
