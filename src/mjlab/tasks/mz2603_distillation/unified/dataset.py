"""Versioned training data from executed 200 Hz Teacher transactions."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES

from ..detachment import DetachmentRule
from ..native import Status, urdf_bounds
from .labels import TEACHER_PLAYBACK_NS, reference_labels
from .observation import (
  DT,
  JOINT_NAMES,
  OBS_DIM,
  SLICES,
  TARGET_FRAMES,
  TICKS_NS,
  IKHistory,
  N,
)

CONTRACT = "unified_markov_200hz_v1"
DATA_CONTRACT = "unified_teacher_200hz_v1"
TEACHER_COMMIT = "55af492238ad869ba2a7c7b573818cea8287bcab"
STAT_KEYS = (
  "pose_mean",
  "pose_scale",
  "q_mean",
  "q_scale",
  "v_scale",
  "a_scale",
  "q_min",
  "q_max",
  "v_max",
)
AXES = np.array([PUBLIC_JOINT_NAMES.index(name) for name in JOINT_NAMES])
LABEL_SHAPES = {
  "observation": (OBS_DIM,),
  "admitted": (),
  "event_present": (),
  "reseed": (),
  "source_ns": (),
  "decision_ns": (),
  "ik_q": (N,),
  "ik_mask": (N,),
  "ik_elbow": (4,),
  "elbow_mask": (4,),
  "reference_q": (4, N),
  "reference_v": (4, N),
  "reference_valid": (4, N),
  "reference_supervise": (),
  "action": (N,),
  "action_mask": (N,),
  "applied_acceleration": (N,),
  "command_q": (N,),
  "command_v": (N,),
  "state_q": (N,),
  "state_v": (N,),
  "state_fk": (18,),
  "mpc_start_q": (N,),
  "mpc_start_v": (N,),
  "mpc_previous_a": (N,),
  "mpc_start_ns": (N,),
  "mpc_period_ns": (N,),
}


@dataclass(frozen=True)
class UnifiedEpisode:
  path: Path
  split: str
  source_sha256: str
  arrays: dict[str, np.ndarray]

  def __len__(self):
    return len(self.arrays["decision_ns"])


def load_episode(path: Path | str) -> UnifiedEpisode:
  path = Path(path)
  with np.load(path, allow_pickle=False) as stored:
    arrays = dict(stored)
  if (
    arrays.get("data_contract") != DATA_CONTRACT
    or arrays.get("teacher_commit") != TEACHER_COMMIT
    or tuple(arrays.get("joint_names", ())) != JOINT_NAMES
  ):
    raise ValueError(f"{path} is outside the new 200 Hz Teacher data contract")
  if set(LABEL_SHAPES) - arrays.keys():
    raise ValueError(f"Missing label fields in {path}")
  clock = arrays["decision_ns"]
  n = len(clock)
  if not n or not np.array_equal(clock, np.arange(n, dtype=np.int64) * TICKS_NS):
    raise ValueError(f"{path} has an incomplete or relabeled 5 ms clock")
  if any(arrays[k].shape != (n, *shape) for k, shape in LABEL_SHAPES.items()):
    raise ValueError(f"{path} contains invalid array shapes")
  if (
    arrays["observation"].dtype != np.float32
    or not np.isfinite(arrays["observation"]).all()
  ):
    raise ValueError(f"{path} contains invalid observations")
  split = str(arrays["split"].item())
  if split not in {"train", "validation", "test"}:
    raise ValueError(f"Unknown split for {path}")
  return UnifiedEpisode(path, split, str(arrays["source_sha256"].item()), arrays)


def effective_bounds(controller: Path, ik: Path, urdf: Path):
  """Intersect physical, URDF and active Express IK bounds by joint name."""
  rule = DetachmentRule.from_config()
  lower, upper = np.asarray(rule.lower), np.asarray(rule.upper)
  urdf_limits = urdf_bounds(urdf, JOINT_NAMES)
  ik_config = yaml.safe_load(ik.read_text())
  by_name = {}
  for side in ("left_arm", "right_arm"):
    arm = ik_config[side]
    by_name.update(
      zip(
        arm["joint_names"],
        np.deg2rad(
          np.stack((arm["joint_lower_bound"], arm["joint_upper_bound"]), axis=-1)
        ),
        strict=True,
      )
    )
  for name, key in zip(JOINT_NAMES[:2], ("yaw", "pitch"), strict=True):
    section = ik_config["waist_shoulder"][key]
    by_name[name] = (section["lower_bound"], section["upper_bound"])
  ik_limits = np.stack([by_name[name] for name in JOINT_NAMES])
  params = yaml.safe_load(controller.read_text())["/**"]["ros__parameters"]
  trajectory = params["trajectory_mpc"]
  common = trajectory["common"]["joints"]
  overrides = trajectory["teleop"].get("joints", {})
  limits = [common[name] | overrides.get(name, {}) for name in JOINT_NAMES]
  q_min = np.stack((lower, urdf_limits[:, 0], ik_limits[:, 0])).max(axis=0)
  q_max = np.stack((upper, urdf_limits[:, 1], ik_limits[:, 1])).min(axis=0)
  return {
    "q_min": q_min,
    "q_max": q_max,
    "physical_q_min": np.asarray(lower),
    "physical_q_max": np.asarray(upper),
    "v_max": np.array([axis["max_velocity"] for axis in limits]),
    "a_max": np.array([axis["max_acceleration"] for axis in limits]),
  }


def fit_normalization(episodes, bounds):
  """Derive normalization exclusively from finite inputs and Train labels."""
  count = 0
  pose_sum, pose_square = np.zeros(18), np.zeros(18)
  q_sum, q_square, v_square, action_square = (np.zeros(N) for _ in range(4))
  action_count = np.zeros(N, dtype=np.int64)
  seen = set()
  for episode in episodes:
    if episode.split != "train" or episode.source_sha256 in seen:
      raise ValueError("Normalization requires unique Train source recordings")
    seen.add(episode.source_sha256)
    data = episode.arrays
    targets = data["observation"][:, SLICES["targets"]].reshape(-1, TARGET_FRAMES, 20)
    target = targets[:, -1, :18].astype(np.float64)
    fk = data["state_fk"].astype(np.float64)
    pose_sum += target.sum(0) + fk.sum(0)
    pose_square += np.square(target).sum(0) + np.square(fk).sum(0)
    q, v = (data[k].astype(np.float64) for k in ("state_q", "state_v"))
    q_sum += q.sum(0)
    q_square += np.square(q).sum(0)
    v_square += np.square(v).sum(0)
    action_square += np.square(np.where(data["action_mask"], data["action"], 0)).sum(0)
    action_count += data["action_mask"].sum(0)
    count += len(episode)
  if not count or (action_count == 0).any():
    raise ValueError("Normalization requires actual tracking labels on every axis")
  mean_pose, mean_q = pose_sum / (2 * count), q_sum / count
  return {
    "pose_mean": mean_pose,
    "pose_scale": np.sqrt(np.maximum(pose_square / (2 * count) - mean_pose**2, 1e-4)),
    "q_mean": mean_q,
    "q_scale": np.sqrt(np.maximum(q_square / count - mean_q**2, 1e-4)),
    "v_scale": np.sqrt(np.maximum(v_square / count, 1e-4)),
    "a_scale": np.sqrt(np.maximum(action_square / action_count, 1e-2)),
    **bounds,
  }


def native_labels(wave, ticks):
  """Align each announced knot without shifting or compacting its clock."""
  tick = np.arange(ticks, dtype=np.int64) * TICKS_NS
  if not np.array_equal(wave["decision_ns"], tick):
    raise ValueError("Teacher must record every original control tick")
  time = wave["reference_ns"]
  labels = reference_labels(
    tick, time, wave["reference_count"], wave["reference_q"], wave["reference_v"]
  )
  tracking = wave["status"] == int(Status.TRACKING)
  if np.any(
    tracking & (wave["reference_playback_ns"] != tick[:, None] - TEACHER_PLAYBACK_NS)
  ):
    raise ValueError("Active Teacher playback clock differs from frozen 25 ms profile")
  start = wave.get("mpc_start_ns")
  period = wave.get("mpc_period_ns")
  reconstructed = start is None or period is None
  if reconstructed:
    # Old acceptance waveform schema omitted these ABI fields. Infer only
    # full-grid tracking rows whose observed start and endpoint prove a 5 ms step.
    expected = tick[:, None] - TEACHER_PLAYBACK_NS
    eligible = (
      tracking
      & (wave["reference_count"] == 4)
      & labels.valid.all(axis=1)
      & (time[..., 0] == expected)
      & (wave["body_cmd_reference_endpoint_ns"] - time[..., 0] == TICKS_NS)
    )
    start = np.where(eligible, time[..., 0], -1)
    period = np.where(eligible, TICKS_NS, -1)
  return labels, tracking, start, period, reconstructed


def pack_episode(source, wave, ik_events, make_history, measured_elbow):
  """Join the executed native waveform and causal Student-side observations.

  The stored observation uses sanctioned Teacher-forced *previous* IK
  history for pretraining. Replace that suffix with explicit Student history
  for joint training and independent evaluation.
  """
  state = wave["body_state"]
  ticks = len(wave["decision_ns"])
  body_n = len(PUBLIC_JOINT_NAMES)
  if (
    state.shape != (ticks + 1, 2 * body_n + 21)
    or not np.array_equal(wave["body_state_ns"], np.arange(ticks + 1) * TICKS_NS)
    or not np.isfinite(state).all()
  ):
    raise ValueError(
      "Each control tick requires actual pre- and post-simulation states"
    )
  refs, tracking, start, period, historical = native_labels(wave, ticks)
  command = wave["body_cmd"]
  q = state[:, AXES]
  v = state[:, body_n + AXES]
  applied = wave["applied_acceleration"]
  a = wave["raw_acceleration"]
  if not np.isfinite(command).all() or not np.isfinite(applied).all():
    raise ValueError("Executed receipts must be finite")
  past_q = np.vstack((q[0], command[:-1, :, 0]))
  # Startup aligns with the independent executor's reset command velocity.
  # The measured velocity remains available in the physical history.
  past_v = np.vstack((np.zeros(N), command[:-1, :, 1]))
  past_a = np.vstack((np.zeros(N), applied[:-1]))
  same_history = (
    np.isclose(past_q, wave["nominal_start_q"], atol=1e-9, rtol=0)
    & np.isclose(past_v, wave["nominal_start_v"], atol=1e-9, rtol=0)
    & np.isclose(past_a, wave["previous_acceleration"], atol=1e-9, rtol=0)
  )
  # Each action label corresponds to the same nominal state and 5 ms step
  # used by the independent executor. HOLD/BRAKE/REUSED retain raw evidence.
  action_mask = tracking & np.isfinite(a) & same_history & (period == TICKS_NS)
  if "native_command_valid" in wave:
    action_mask &= wave["native_command_valid"][:, None]
  output = {
    "observation": np.zeros((ticks, OBS_DIM), np.float32),
    "admitted": np.zeros(ticks, bool),
    "native_ik_admitted": np.zeros(ticks, bool),
    "raw_target_valid": np.zeros((ticks, 2), bool),
    "event_present": np.zeros(ticks, bool),
    "reseed": np.zeros(ticks, bool),
    "feedback_fresh": np.zeros(ticks, bool),
    "current_dt": np.zeros(ticks, np.float32),
    "source_ns": np.full(ticks, -1, dtype=np.int64),
    "target_arrival_ns": np.full(ticks, -1, dtype=np.int64),
    "ik_q": np.zeros((ticks, N), np.float32),
    "ik_mask": np.zeros((ticks, N), bool),
    "ik_elbow": np.zeros((ticks, 4), np.float32),
    "elbow_mask": np.zeros((ticks, 4), bool),
    "state_fk": np.zeros((ticks, 18), np.float32),
    "event_count": np.zeros(ticks, dtype=np.int32),
    "coalesced_event_count": np.zeros(ticks, dtype=np.int32),
    "guard_reason": np.empty(ticks, dtype="<U40"),
  }
  measured = np.asarray(measured_elbow(q[0]), dtype=np.float32)
  input_history = make_history(state[0])
  history = IKHistory.reset(torch.from_numpy(q[0:1]), torch.from_numpy(measured[None]))
  output["initial_measured_elbow"] = measured
  event_buffer = source.buffer()
  event_indices = {
    (int(d), int(e)): i
    for i, (d, e) in enumerate(
      zip(ik_events["decision_ns"], ik_events["event_id"], strict=True)
    )
  }
  last_accepted = None
  for i, now in enumerate(wave["decision_ns"]):
    new_events = event_buffer.advance(int(now))
    frame = input_history.advance(int(now), state[i], new_events)
    output["event_count"][i] = len(new_events)
    output["coalesced_event_count"][i] = frame.coalesced
    output["guard_reason"][i] = frame.guard_reason
    output["raw_target_valid"][i] = np.asarray(frame.targets[-1, -2:], dtype=bool)
    output["feedback_fresh"][i] = bool(frame.feedback_fresh)
    output["reseed"][i] = bool(frame.reseed)
    if frame.reseed:
      angles = np.asarray(measured_elbow(q[i]), dtype=np.float32)
      history = IKHistory.reset(
        torch.from_numpy(q[i : i + 1]), torch.from_numpy(angles[None])
      )
      last_accepted = None
    event = frame.event
    ns = int(event.stamp_ns) if event is not None else None
    interval = DT if ns is None or last_accepted is None else (ns - last_accepted) / 1e9
    if interval <= 0:
      raise ValueError("Repeated accepted source clock reached the observation packer")
    output["current_dt"][i] = interval
    output["observation"][i] = np.asarray(
      frame.pack(past_q[i], past_v[i], past_a[i], history, interval)
    ).reshape(OBS_DIM)
    output["state_fk"][i] = np.asarray(frame.state_fk)
    new_q, new_elbow = history.q[:, -1].numpy().copy(), history.elbow.numpy().copy()
    accepted = False
    if event is not None:
      output["event_present"][i] = True
      output["source_ns"][i] = source.origin_ns + ns
      output["target_arrival_ns"][i] = source.origin_ns + int(event.available_ns)
      index = event_indices.get((int(now), int(event.index)))
      if index is not None and int(ik_events["stamp_ns"][index]) == ns:
        admitted = bool(ik_events["admitted"][index])
        output["native_ik_admitted"][i] = admitted
        accepted = admitted and ik_events["result"][index] in (1, 2)
        if accepted:
          target_q = ik_events["position"][index]
          sides = output["raw_target_valid"][i]
          q_mask = (
            np.isfinite(target_q)
            & np.r_[np.repeat(sides.any(), 2), np.repeat(sides, 7)]
          )
          angle = ik_events["elbow_angle"][index]
          safe_angle = np.where(np.isfinite(angle), angle, 0)
          target_angles = np.stack(
            (np.sin(safe_angle), np.cos(safe_angle)), axis=-1
          ).ravel()
          e_mask = np.repeat(sides & np.isfinite(angle), 2)
          output["ik_mask"][i], output["elbow_mask"][i] = q_mask, e_mask
          new_q[0, q_mask], new_elbow[0, e_mask] = (
            target_q[q_mask],
            target_angles[e_mask],
          )
          accepted = bool(q_mask.any())
          if accepted:
            last_accepted = ns
    output["ik_q"][i], output["ik_elbow"][i] = new_q[0], new_elbow[0]
    output["admitted"][i] = accepted
    history = history.advance(
      torch.from_numpy(new_q),
      torch.from_numpy(new_elbow),
      torch.tensor([accepted]),
      torch.tensor([[interval]], dtype=torch.float32),
    )
  action_mask &= output["feedback_fresh"][:, None]
  output.update(
    decision_ns=wave["decision_ns"],
    reference_q=refs.position,
    reference_v=refs.velocity,
    reference_valid=refs.valid,
    reference_supervise=refs.supervise,
    reference_ns=wave["reference_ns"],
    reference_count=wave["reference_count"],
    reference_playback_ns=wave["reference_playback_ns"],
    action=np.where(np.isfinite(a), a, 0).astype(np.float32),
    action_mask=action_mask,
    raw_acceleration=a,
    selected_acceleration=a.copy(),
    applied_acceleration=applied,
    command_q=command[..., 0],
    command_v=command[..., 1],
    command_effort=command[..., 2],
    state_q=q[:-1],
    state_v=v[:-1],
    next_state_q=q[1:],
    next_state_v=v[1:],
    measured_acceleration_from_velocity=(v[1:] - v[:-1]) / DT,
    nominal_q=past_q,
    nominal_v=past_v,
    nominal_previous_a=past_a,
    mpc_start_q=wave["nominal_start_q"],
    mpc_start_v=wave["nominal_start_v"],
    mpc_previous_a=wave["previous_acceleration"],
    mpc_start_ns=start,
    mpc_period_ns=period,
    mpc_endpoint_ns=wave["body_cmd_reference_endpoint_ns"],
    status=wave["status"],
    self_contact_penetration_mm=wave["penetration_mm"],
    body_state_ns=wave["body_state_ns"],
    target_origin_ns=np.asarray(source.origin_ns, dtype=np.int64),
  )
  if "native_command_valid" in wave:
    output["native_command_valid"] = wave["native_command_valid"]
  audit = {
    "ticks": ticks,
    "declared_reference_nodes": refs.declared_nodes,
    "unmatched_reference_nodes": refs.unmatched_nodes,
    "nonfinite_reference_nodes": refs.nonfinite_nodes,
    "valid_reference_nodes": int(refs.valid.sum()),
    "reference_supervise_ticks": int(refs.supervise.sum()),
    "action_ticks": int(action_mask.any(-1).sum()),
    "action_samples_per_axis": action_mask.sum(0).tolist(),
    "different_tracking_receipt_axes": int((tracking & ~same_history).sum()),
    "initial_nominal_receipt_axes": int(same_history[0].sum()),
    "reference_clocks_reconstructed": historical,
    "native_ik_outputs": int(len(ik_events["event_id"])),
    "multiarrival_ticks": int((output["event_count"] > 1).sum()),
    "coalesced_events": int(output["coalesced_event_count"].sum()),
    "guard_reason_counts": dict(Counter(output["guard_reason"].tolist())),
    "selected_source_events": int(output["event_present"].sum()),
    "ik_admitted_ticks": int(output["admitted"].sum()),
  }
  return output, audit
