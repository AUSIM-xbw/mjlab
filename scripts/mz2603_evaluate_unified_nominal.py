"""E2: autonomous nominal execution with prerecorded measured feedback."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from mz2603_evaluate_unified import (
  ARTIFACTS,
  ASSET_URDF,
  CONFIG,
  SCENE,
  decision_row,
  digest,
  find_baselines,
  hand_score,
  stats,
  untrained,
)
from scipy.spatial.transform import Rotation

from mjlab.tasks.mz2603_distillation.dataset import Episode, read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import Status
from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  AXES,
  BODY_AXES,
  FEEDBACK_SIZE,
  ArrivalQueue,
  StudentRunner,
  step_students,
)


@dataclass
class RecordedWorld:
  path: Path
  episode: Episode
  baseline: Path
  wave: dict[str, np.ndarray]
  runner: StudentRunner
  queue: ArrivalQueue
  rows: list[dict] = field(default_factory=list)

  @property
  def ticks(self):
    return len(self.wave["decision_ns"])


def open_world(path, baselines, policy, executor_library, arm_angles, stack):
  if path.name not in baselines:
    raise ValueError(f"No independent recorded feedback baseline for {path.name}")
  folder, provenance = baselines[path.name]
  if provenance["input_sha256"] != digest(path):
    raise ValueError(f"Recorded feedback is for a different stimulus than {path.name}")
  ticks = provenance["expected_ticks"]
  if provenance["failure"] or provenance["ticks"] != ticks or ticks <= 0:
    raise ValueError(f"Incomplete measured feedback for {path.name}")
  if tuple(provenance["joint_names"]) != JOINT_NAMES:
    raise ValueError(f"Unexpected Teacher command joint order for {path.name}")
  baseline = folder / path.stem / "waveform.npz"
  with np.load(baseline, allow_pickle=False) as archive:
    wave = {
      key: archive[key]
      for key in (
        "body_state",
        "body_state_ns",
        "decision_ns",
        "body_cmd",
        "raw_acceleration",
        "applied_acceleration",
        "status",
      )
    }
  state_clock = np.arange(ticks + 1, dtype=np.int64) * TICKS_NS
  if not (
    np.array_equal(wave["decision_ns"], state_clock[:-1])
    and np.array_equal(wave["body_state_ns"], state_clock)
    and wave["body_state"].shape == (ticks + 1, FEEDBACK_SIZE)
    and wave["body_cmd"].shape == (ticks, N, 3)
    and all(
      wave[key].shape == (ticks, N)
      for key in ("raw_acceleration", "applied_acceleration", "status")
    )
    and np.isfinite(wave["body_state"]).all()
    and np.isfinite(wave["body_cmd"]).all()
    and np.isfinite(wave["applied_acceleration"]).all()
  ):
    raise ValueError(
      f"Recorded feedback or command clocks do not match for {path.name}"
    )
  episode = read_episode(path)
  executor = stack.enter_context(
    NativeAccelerationExecutor(executor_library, CONFIG / "controller.yaml", ASSET_URDF)
  )
  runner = StudentRunner(policy, executor, arm_angles, wave["body_state"][0])
  return RecordedWorld(path, episode, baseline, wave, runner, ArrivalQueue(episode))


@torch.inference_mode()
def replay(worlds, tick_limit):
  last = max(w.ticks for w in worlds)
  for i in range(min(last, tick_limit or last)):
    now = i * TICKS_NS
    active = [w for w in worlds if i < w.ticks]
    begin = perf_counter_ns()
    steps = step_students(
      [w.runner for w in active],
      now,
      [w.wave["body_state"][i] for w in active],
      [w.queue.advance(now) for w in active],
    )
    wall_ns = perf_counter_ns() - begin
    for world, step in zip(active, steps, strict=True):
      world.rows.append(decision_row(now, step, wall_ns))


def difference(predicted, target, mask=None):
  delta = np.abs(predicted - target)
  finite = np.isfinite(delta)
  include = finite if mask is None else finite & mask
  by_axis = []
  for i in range(N):
    values = delta[include[:, i], i]
    by_axis.append({"samples": len(values)} | (stats(values) if len(values) else {}))
  valid = delta[include]
  return {
    "samples": len(valid),
    "nonfinite_axis_samples": int((~finite).sum()),
    "all_axes": stats(valid) if len(valid) else {},
    "by_axis": by_axis,
  }


@torch.inference_mode()
def command_poses(fk, nominal_q):
  position, rotation = fk(torch.from_numpy(nominal_q).double())
  quaternion = Rotation.from_matrix(rotation.numpy().reshape(-1, 3, 3)).as_quat()
  return np.concatenate((position.numpy(), quaternion.reshape(-1, 2, 4)), axis=-1)


def summarize(world, out, bounds, fk):
  folder = out / world.path.stem
  folder.mkdir()
  rows = {key: np.stack([r[key] for r in world.rows]) for key in world.rows[0]}
  count = len(world.rows)
  state = world.wave["body_state"][: count + 1]
  clock = world.wave["body_state_ns"][: count + 1]
  teacher = {
    k: v[:count] for k, v in world.wave.items() if not k.startswith("body_state")
  }
  student_cmd, teacher_cmd = rows["body_cmd"], teacher["body_cmd"]
  initial_q = state[:1, AXES]
  student_fk = command_poses(fk, np.vstack((initial_q, student_cmd[..., 0])))
  teacher_fk = command_poses(fk, np.vstack((initial_q, teacher_cmd[..., 0])))
  with np.load(world.path, allow_pickle=False) as source:
    raw_ns = source["original_target_stamp_ns"] - world.episode.origin_ns
    arrival = source["original_target_available_ns"] - world.episode.origin_ns
    target = source["original_poses"]
  np.savez_compressed(
    folder / "waveform.npz",
    allow_pickle=False,
    **rows,
    recorded_body_state=state,
    recorded_body_state_ns=clock,
    teacher_body_cmd=teacher_cmd,
    teacher_raw_acceleration=teacher["raw_acceleration"],
    teacher_applied_acceleration=teacher["applied_acceleration"],
    teacher_status=teacher["status"],
    student_nominal_hand_pose=student_fk,
    teacher_nominal_hand_pose=teacher_fk,
    original_target=target,
    original_target_stamp_ns=raw_ns,
    original_target_available_ns=arrival,
  )
  q, v = student_cmd[..., 0], student_cmd[..., 1]
  outside = np.maximum(np.maximum(bounds.lower - q, q - bounds.upper), 0)
  common_tracking = (teacher["status"] == int(Status.TRACKING)) & (
    rows["mode"] == "tracking"
  )[:, None]
  # These errors quantify divergent nominal histories under the same recorded
  # feedback. They do not compare actions computed on the same nominal state.
  return {
    "input": world.path.name,
    "input_sha256": digest(world.path),
    "recorded_feedback_sha256": digest(world.baseline),
    "expected_ticks": world.ticks,
    "executed_ticks": count,
    "complete_replay": count == world.ticks,
    "mode": dict(Counter(rows["mode"].tolist())),
    "student_ik_admitted": int(rows["ik_admitted"].sum()),
    "student_ik_rejected": int((rows["target_available"] & ~rows["ik_admitted"]).sum()),
    "reseed_events": int(rows["reseed"].sum()),
    "raw_events": int(rows["arrivals"].sum()),
    "decision_batch_wall_ms": stats(rows["decision_batch_wall_ns"] / 1e6),
    "nominal_limit_gt_1_mrad_ticks": int(np.any(outside > 0.001, axis=1).sum()),
    "nominal_limit_max_rad": float(outside.max()),
    "command_q_difference_rad": difference(q, teacher_cmd[..., 0]),
    "command_v_difference_rad_s": difference(v, teacher_cmd[..., 1]),
    "command_q_vs_recorded_feedback_rad": difference(q, state[1:, AXES]),
    "command_v_vs_recorded_feedback_rad_s": difference(v, state[1:, BODY_AXES + AXES]),
    "raw_a_common_tracking_difference_rad_s2": difference(
      rows["raw_acceleration"], teacher["raw_acceleration"], common_tracking
    ),
    "applied_a_difference_rad_s2": difference(
      rows["applied_acceleration"], teacher["applied_acceleration"]
    ),
    "nominal_endpoint": {
      "student_command_fk": hand_score(raw_ns, target, clock, student_fk),
      "teacher_command_fk": hand_score(raw_ns, target, clock, teacher_fk),
    },
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "inputs", nargs="+", type=Path, help="200 Hz resampled target NPZ"
  )
  selection = parser.add_mutually_exclusive_group(required=True)
  selection.add_argument("--checkpoint", type=Path)
  selection.add_argument("--smoke-untrained", action="store_true")
  parser.add_argument("--teacher-run", action="append", required=True, type=Path)
  parser.add_argument("--executor", required=True, type=Path)
  parser.add_argument(
    "--arm-angles",
    type=Path,
    default=ARTIFACTS / "arm-angle-build/libmz2603_measured_arm_angles.so",
  )
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--policy-device", default="cpu")
  parser.add_argument("--smoke-ticks", type=int)
  args = parser.parse_args()
  if args.smoke_ticks is not None and (
    not args.smoke_untrained or args.smoke_ticks <= 0
  ):
    parser.error("A partial run is permitted only for a positive untrained smoke test")
  if len({p.stem for p in args.inputs}) != len(args.inputs):
    parser.error("Use a distinct stimulus name for each episode")
  controller, ik = CONFIG / "controller.yaml", CONFIG / "analytic_ik_service_node.yaml"
  fingerprints = {
    str(path): digest(path)
    for path in (controller, ik, ASSET_URDF, SCENE, args.executor, args.arm_angles)
  }
  bounds = DetachmentRule.from_config()
  capabilities = DifferentiableExecutor(controller)
  policy = (
    untrained(args.inputs, bounds, capabilities, args.policy_device)
    if args.smoke_untrained
    else load_policy(args.checkpoint, args.policy_device)
  )
  baselines = find_baselines(args.teacher_run, args.executor)
  args.out.mkdir(parents=True, exist_ok=False)
  with ExitStack() as stack:
    angles = stack.enter_context(MeasuredArmAngles(args.arm_angles, ik))
    worlds = [
      open_world(path, baselines, policy, args.executor, angles, stack)
      for path in args.inputs
    ]
    replay(worlds, args.smoke_ticks)
  fk = HandKinematics().eval()
  result = {
    "evaluation": "E2_untrained_smoke" if args.smoke_untrained else "E2",
    "state_source": "prerecorded Teacher physics feedback, at the matching decision tick",
    "command_source": "Student outputs and independent native receipts",
    "policy_contract": CONTRACT,
    "checkpoint": str(args.checkpoint) if args.checkpoint else None,
    "checkpoint_sha256": digest(args.checkpoint) if args.checkpoint else None,
    "joint_names": JOINT_NAMES,
    "control_period_ns": TICKS_NS,
    "asset_sha256": fingerprints,
    "episodes": [summarize(w, args.out, bounds, fk) for w in worlds],
  }
  (args.out / "metrics.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
