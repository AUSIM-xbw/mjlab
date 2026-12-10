"""Reconstruct end-effector errors from saved independent E3 layer waveforms."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mz2603_compare_unified_eval import HANDS, read_evaluation, require
from mz2603_evaluate_unified_nominal import command_poses
from mz2603_teacher_acceptance import MAX_LAG_MS, pose_valid, stats
from scipy.spatial.transform import Rotation

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.observation import REF_NODES, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.runtime import AXES, BODY_AXES

MODES = ("tracking", "braking", "hold")
LAYERS = ("held_ik", "first_reference_knot", "command", "measured")
SPATIAL_GAPS = (
  "target_to_held_ik",
  "held_ik_to_first_reference_knot",
  "first_reference_knot_to_command",
  "command_to_measured",
)


def pose_at(clock, pose, queries):
  """Interpolate only within a finite bracket in the original time domain."""
  right = np.searchsorted(clock, queries)
  require(np.all(right < len(clock)) and np.all(queries >= clock[0]), "Invalid query")
  left = np.where(clock[right] == queries, right, np.maximum(right - 1, 0))
  good = pose_valid(pose[left]) & pose_valid(pose[right])
  result = np.full((len(queries), 7), np.nan)
  lo, hi, query = left[good], right[good], queries[good]
  fraction = (query - clock[lo]) / np.maximum(clock[hi] - clock[lo], 1)
  start, end = pose[lo], pose[hi]
  result[good, :3] = start[:, :3] + fraction[:, None] * (end[:, :3] - start[:, :3])
  if np.any(good):
    a, b = Rotation.from_quat(start[:, 3:]), Rotation.from_quat(end[:, 3:])
    result[good, 3:] = (
      a * Rotation.from_rotvec((a.inv() * b).as_rotvec() * fraction[:, None])
    ).as_quat()
  return result


def score_pose(estimate, target):
  valid = pose_valid(estimate) & pose_valid(target)
  finite = estimate[valid]
  desired = target[valid]
  result = {"samples": len(finite), "unavailable": len(estimate) - len(finite)}
  if len(finite):
    p = np.linalg.norm(finite[:, :3] - desired[:, :3], axis=1) * 1000
    inv = Rotation.from_quat(desired[:, 3:]).inv()
    r = np.rad2deg((inv * Rotation.from_quat(finite[:, 3:])).magnitude())
    result.update(position_mm=stats(p), orientation_deg=stats(r))
  return result


def held_ik_positions(measured_q, predicted_q, reseed, admitted):
  """Reconstruct the state consumed after today's IK admission decision."""
  states = measured_q.copy()
  states[admitted] = predicted_q[admitted]
  updates = np.where(reseed | admitted, np.arange(len(admitted)), 0)
  return states[np.maximum.accumulate(updates)]


def spatial_gaps(poses, target):
  """Project each successive spatial difference on the measured error vector."""
  valid = np.stack([pose_valid(x) for x in poses]).all(axis=0)
  error = (poses[-1][valid, :3] - target[valid, :3]) * 1000
  norms = np.linalg.norm(error, axis=1)
  axis = np.divide(
    error, norms[:, None], out=np.zeros_like(error), where=norms[:, None] > 0
  )
  layers = [target[valid, :3], *(x[valid, :3] for x in poses)]
  gaps = np.diff(np.stack(layers), axis=0) * 1000
  if not len(error):
    return {"samples": 0, "unavailable": len(valid)}
  projections = (gaps * axis[None]).sum(-1)
  require(
    np.allclose(projections.sum(0), norms, atol=1e-8, rtol=1e-8),
    "Inconsistent spatial decomposition",
  )
  return {
    "samples": len(error),
    "unavailable": len(valid) - len(error),
    "measured_position_mean_mm": float(norms.mean()),
    "signed_mean_mm": dict(
      zip(SPATIAL_GAPS, projections.mean(1).tolist(), strict=True)
    ),
    "unsigned_mean_mm": dict(
      zip(SPATIAL_GAPS, np.linalg.norm(gaps, axis=-1).mean(1).tolist(), strict=True)
    ),
  }


def fk_poses(fk, joints):
  valid = np.isfinite(joints).all(-1)
  poses = np.full((len(joints), 2, 7), np.nan)
  if np.any(valid):
    poses[valid] = command_poses(fk, joints[valid])
  return poses


def intervals(flags):
  edges = np.diff(np.r_[False, flags, False].astype(np.int8))
  return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def stability(decision, mode, event, admitted, command, bounds):
  over = np.maximum(bounds.lower - command, command - bounds.upper).clip(min=0)
  violations = np.any(over > 0.001, axis=1)
  starts, stops = intervals(violations)
  observed = np.flatnonzero(event)
  rejected_start, rejected_stop = intervals(~admitted[observed])
  hold_start, hold_stop = intervals(mode == "hold")
  return {
    "nominal_limit_contiguous_intervals_gt_1_mrad": len(starts),
    "nominal_limit_ticks_gt_1_mrad": int(violations.sum()),
    "nominal_limit_total_ns": int(violations.sum()) * TICKS_NS,
    "nominal_limit_longest_ns": int((stops - starts).max(initial=0)) * TICKS_NS,
    "nominal_limit_max_rad": float(over.max(initial=0)),
    "longest_contiguous_hold_ns": int((hold_stop - hold_start).max(initial=0))
    * TICKS_NS,
    "longest_consecutive_ik_rejected_events": int(
      (rejected_stop - rejected_start).max(initial=0)
    ),
    "longest_ik_rejection_event_run_ns": int(
      (
        decision[observed[rejected_stop - 1]]
        - decision[observed[rejected_start]]
        + TICKS_NS
      ).max(initial=0)
    ),
  }


def audit_wave(wave, episode, fk, bounds, *, source_clock=False):
  full_state = wave["body_state"]
  bad_state = np.flatnonzero(~np.isfinite(full_state).all(axis=1))
  count = int(bad_state[0]) if len(bad_state) else len(full_state)
  if count < 2:
    return {"valid_feedback_rows": count, "hands": {}}
  ticks = count - 1
  observed = full_state[:count]
  clock = wave["body_state_ns"][:count]
  decision = wave["decision_ns"][:ticks]
  endpoint = wave["command_endpoint_ns"][:ticks]
  candidate = wave["predicted_ik"][:ticks]
  reference = wave["reference_q"][:ticks]
  reseed = wave["reseed"][:ticks]
  admitted = wave["ik_admitted"][:ticks]
  event = wave["target_available"][:ticks]
  mode = wave["mode"][:ticks]
  require(
    endpoint.shape == (ticks, N)
    and np.all(endpoint == clock[1:, None])
    and candidate.shape == (ticks, N)
    and reference.shape == (ticks, REF_NODES, N)
    and all(x.shape == (ticks,) for x in (reseed, admitted, event, mode))
    and all(x.dtype == np.bool_ for x in (reseed, admitted, event))
    and not np.any(admitted & ~event)
    and np.isin(mode, MODES).all(),
    "Unexpected E3 runtime or native receipt semantics",
  )
  measured_q = observed[:, AXES]
  physical_pose = observed[:, 2 * BODY_AXES :].reshape(-1, 3, 7)[:, :2]
  held = held_ik_positions(measured_q[:-1], candidate, reseed, admitted)
  command_q = np.vstack((measured_q[0], wave["body_cmd"][:ticks, :, 0]))
  health = stability(decision, mode, event, admitted, command_q[1:], bounds)
  recorded_health = episode["health"]
  require(
    health["nominal_limit_ticks_gt_1_mrad"]
    == recorded_health["nominal_limit_gt_1_mrad_ticks"]
    and health["nominal_limit_max_rad"] == recorded_health["nominal_limit_max_rad"],
    "Nominal limit reconstruction disagrees with the evaluated bounds",
  )
  layer_series = (
    (decision, fk_poses(fk, held)),
    (decision, fk_poses(fk, reference[:, 0])),
    (clock, fk_poses(fk, command_q)),
    (clock, physical_pose),
  )
  parity = fk_poses(fk, measured_q)
  raw_ns = wave["original_target_stamp_ns"]
  raw_target = wave["original_target"]
  hands = {}
  for i, hand in enumerate(HANDS):
    target = raw_target[:, i]
    valid = pose_valid(target)
    common = valid & (raw_ns >= clock[0]) & (raw_ns + MAX_LAG_MS * 10**6 <= clock[-1])
    fits = (episode["endpoint"].get("student") or {}).get(hand, {})
    offsets = {"fixed_50_ms": 50}
    if source_clock:
      offsets["source_clock"] = 0
    if fits.get("fitted"):
      offsets["body_fitted"] = fits["fitted"]["delay_ms"]
    scores = {}
    for label, lag in offsets.items():
      queries = raw_ns + lag * 10**6
      use = common & (queries <= decision[-1])
      target_sample = target[use]
      queries = queries[use]
      poses = [pose_at(t, p[:, i], queries) for t, p in layer_series]
      # Physical poses at τ>0 belong to the preceding integration interval.
      modes = mode[np.searchsorted(clock[1:], queries)]
      scores[label] = {
        "offset_ms": lag,
        "outside_common_window_or_missing": int((~common).sum()),
        "common_rows_after_last_decision": int((common & ~use).sum()),
        "layers": {
          name: score_pose(p, target_sample)
          for name, p in zip(LAYERS, poses, strict=True)
        },
        "position_components": spatial_gaps(poses, target_sample),
        "measured_by_mode": {
          kind: score_pose(poses[-1][modes == kind], target_sample[modes == kind])
          for kind in MODES
        },
      }
    hands[hand] = {
      "fit_status": fits.get("fitted_delay_status"),
      "actual_fk_reconstruction": score_pose(parity[:, i], physical_pose[:, i]),
      "scores": scores,
    }
  return {
    "valid_feedback_rows": count,
    "target_events": int(event.sum()),
    "admitted_events": int(admitted.sum()),
    "mode_ticks": {kind: int((mode == kind).sum()) for kind in MODES},
    "stability": health,
    "hands": hands,
  }


def audit_run(directory, fk, bounds, *, source_clock=False):
  evaluation = read_evaluation(directory, allow_smoke=False)
  require(evaluation.kind == "E3", f"{directory}: independent E3 required")
  episodes = {}
  for name, details in evaluation.episodes.items():
    path = directory / Path(name).stem / "waveform.npz"
    attribution = {}
    if path.is_file():
      with np.load(path, allow_pickle=False) as wave:
        attribution = audit_wave(wave, details, fk, bounds, source_clock=source_clock)
    episodes[name] = {
      "input_sha256": details["input_sha256"],
      "completed": details["completed"],
      "failure": details["failure"],
      **attribution,
    }
  return {
    "metrics_sha256": evaluation.metrics_sha256,
    "checkpoint_sha256": evaluation.checkpoint,
    "episodes": episodes,
  }


@torch.inference_mode()
def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("evaluations", type=Path, nargs="+")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--source-clock", action="store_true")
  args = parser.parse_args()
  fk = HandKinematics().double()
  bounds = DetachmentRule.from_config()
  report = {
    "kind": "observational spatial attribution on independent E3",
    "clock": (
      "Original target source plus shared offset. Held IK and first Reference "
      "knot are indexed at their decision. Nominal commands and measured "
      "feedback are indexed at the executed endpoint."
    ),
    "projection": (
      "Signed spatial differences projected along the target-to-measured "
      "error, on common finite rows. They add to mean position error, "
      "without identifying the causal effect of intervening on a layer."
    ),
    "evaluations": {
      str(path): audit_run(path, fk, bounds, source_clock=args.source_clock)
      for path in args.evaluations
    },
  }
  with args.out.open("x") as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
    stream.write("\n")


if __name__ == "__main__":
  main()
