"""Run oracle-assisted Control in live physics as a module-isolation diagnostic."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from mz2603_collect import ASSET_URDF, SCENE, digest, read_feedback
from mz2603_evaluate_unified import (
  ARTIFACTS,
  CONFIG,
  find_baselines,
  initial_conditions,
  paired_teacher,
  physical_health,
  score,
  stats,
  untrained,
)
from mz2603_teacher_acceptance import TAIL_NS

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import NativeController, Status
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, load_policy
from mjlab.tasks.mz2603_distillation.unified.labels import TEACHER_PLAYBACK_NS
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.oracle_diagnostic import (
  SameVisitedTeacher,
  oracle_control_step,
)
from mjlab.tasks.mz2603_distillation.unified.runtime import ArrivalQueue, StudentRunner


def oracle_row(now, decision, decision_wall_ns, physics_wall_ns, penetration):
  tick = decision.teacher
  step = decision.step
  frame, receipt = step.frame, step.receipt
  event = frame.event
  return {
    "decision_ns": now,
    "body_cmd": np.stack((receipt.position, receipt.velocity, receipt.effort), -1),
    "raw_acceleration": step.raw[0],
    "selected_acceleration": step.selected_acceleration,
    "applied_acceleration": receipt.acceleration,
    "command_endpoint_ns": receipt.endpoint_ns,
    "execution_sequence": receipt.sequence,
    "mode": step.mode,
    "guard_reason": frame.guard_reason,
    "reseed": frame.reseed,
    "feedback_fresh": frame.feedback_fresh,
    "arrivals": frame.arrivals,
    "coalesced_arrivals": frame.coalesced,
    "target_index": event.index if event is not None else -1,
    "target_stamp_ns": event.stamp_ns if event is not None else -1,
    "target_available_ns": event.available_ns if event is not None else -1,
    "raw_target_valid": frame.targets[-1, -2:].astype(bool),
    "decision_wall_ns": decision_wall_ns,
    "physics_batch_wall_ns": physics_wall_ns,
    "penetration_mm": penetration,
    "oracle_history_advanced": step.ik_admitted,
    "control_axes": decision.control_axes,
    "oracle_ik": decision.ik,
    "oracle_elbow": decision.elbow,
    "oracle_reference_q": decision.q_ref,
    "oracle_reference_v": decision.v_ref,
    "oracle_reference_valid": decision.ref_valid,
    "oracle_nodes_declared": decision.oracle_nodes_declared,
    "oracle_nodes_unmatched": decision.oracle_nodes_unmatched,
    "oracle_nodes_nonfinite": decision.oracle_nodes_nonfinite,
    "teacher_acceleration": tick.acceleration,
    "teacher_status": tick.status,
    "teacher_feedback_stamp_ns": tick.feedback_stamp_ns,
    "teacher_nominal_start_q": tick.position_start,
    "teacher_nominal_start_v": tick.velocity_start,
    "teacher_previous_acceleration": tick.previous_acceleration,
    "teacher_reference_stamp_ns": tick.reference_stamp_ns,
    "teacher_reference_count": tick.reference_count,
    "teacher_reference_position": tick.reference_position,
    "teacher_reference_velocity": tick.reference_velocity,
    "teacher_reference_start_ns": tick.start_ns,
    "teacher_reference_endpoint_ns": tick.endpoint_ns,
  }


@torch.inference_mode()
def simulate(args, episode, policy):
  ik = CONFIG / "analytic_ik_service_node.yaml"
  controller = CONFIG / "controller.yaml"
  q0, v0, _ = initial_conditions([episode])
  cfg = make_mz2603_distillation_env_cfg(q0, v0)
  rows, states, ik_rows = [], [], []
  failure = None
  end = max(episode.available_ns[-1], episode.stamp_ns.max() + TAIL_NS)
  ticks = int((end + TICKS_NS - 1) // TICKS_NS)
  with ExitStack() as stack:
    env = ManagerBasedRlEnv(cfg, device=args.device)
    stack.callback(env.close)
    if not np.allclose((env.step_dt, env.physics_dt), (0.005, 0.001)):
      raise RuntimeError("Unexpected control and physics periods")
    executor = stack.enter_context(
      NativeAccelerationExecutor(args.executor, controller, ASSET_URDF)
    )
    angle = stack.enter_context(MeasuredArmAngles(args.arm_angles, ik))
    teacher = stack.enter_context(
      NativeController(
        args.teacher, ik, controller, ASSET_URDF, origin_ns=episode.origin_ns
      )
    )
    oracle = SameVisitedTeacher(teacher)
    action = env.action_manager.get_term("joint_acceleration")
    if not isinstance(action, JointAcceleration):
      raise RuntimeError("Oracle diagnosis requires the native receipt action term")
    observation, _ = env.reset()
    feedback = read_feedback(observation)[0]
    states.append(feedback)
    runner = StudentRunner(policy, executor, angle, feedback)
    queue = ArrivalQueue(episode)
    for i in range(min(ticks, args.tick_limit or ticks)):
      now = i * TICKS_NS
      started = perf_counter_ns()
      try:
        decision = oracle_control_step(
          runner, oracle, now, feedback, queue.advance(now)
        )
      except (RuntimeError, ValueError) as error:
        failure = f"Decision {now} before physics: {error}"
        break
      decision_ns = perf_counter_ns() - started
      receipt = decision.step.receipt
      action.queue_receipts([receipt])
      value = torch.as_tensor(receipt.acceleration[None], device=args.device)
      started = perf_counter_ns()
      observation, _, done, timeout, _ = env.step(value)
      feedback = read_feedback(observation)[0]
      physics_ns = perf_counter_ns() - started
      contact = env.scene["self_collision"].data.dist_history
      penetration = float((-contact).clamp_min(0).max() * 1000)
      states.append(feedback)
      row = oracle_row(now, decision, decision_ns, physics_ns, penetration)
      row["receipt_committed"] = False
      rows.append(row)
      ik_rows.extend(
        {"decision_ns": now, **asdict(ik)} for ik in decision.teacher.ik_events
      )
      try:
        oracle.commit(receipt)
      except (RuntimeError, ValueError) as error:
        failure = f"Decision {now} after physics: {error}"
        break
      row["receipt_committed"] = True
      if bool((done | timeout)[0]) or not np.isfinite(feedback).all():
        failure = f"Physical termination or nonfinite feedback on decision {now}"
        break
    solver = teacher.solver_statistics()
  return rows, np.stack(states), ik_rows, ticks, solver, failure


def summarize(path, episode, out, traces, bounds, capabilities, baseline):
  rows, state, ik, ticks, solver, failure = traces
  clock = np.arange(len(state), dtype=np.int64) * TICKS_NS
  destination = out / path.stem
  destination.mkdir()
  wave = {key: np.stack([r[key] for r in rows]) for key in rows[0]} if rows else {}
  with np.load(path, allow_pickle=False) as source:
    raw_ns = source["original_target_stamp_ns"] - episode.origin_ns
    arrival = source["original_target_available_ns"] - episode.origin_ns
    raw_pose = source["original_poses"]
  np.savez_compressed(
    destination / "waveform.npz",
    allow_pickle=False,
    **wave,
    body_state=state,
    body_state_ns=clock,
    original_target_stamp_ns=raw_ns,
    original_target_available_ns=arrival,
    original_target=raw_pose,
    received_target_stamp_ns=episode.stamp_ns,
    received_target_available_ns=episode.available_ns,
    received_target=episode.poses,
  )
  if ik:
    np.savez_compressed(
      destination / "oracle_ik_events.npz",
      allow_pickle=False,
      **{key: np.stack([r[key] for r in ik]) for key in ik[0]},
    )
  summary = {
    "input": path.name,
    "input_sha256": digest(path),
    "expected_ticks": ticks,
    "executed_ticks": len(rows),
    "completed": len(rows) == ticks and failure is None,
    "failure": failure,
    "same_visited_teacher_solver": solver,
  }
  if not rows:
    return summary
  keep = wave["control_axes"]
  shot = np.abs(wave["raw_acceleration"] - wave["teacher_acceleration"])[keep]
  dropped = np.flatnonzero(~np.isfinite(state).all(1))
  count = int(dropped[0]) if len(dropped) else len(state)
  comparison = (
    paired_teacher(path, baseline, raw_ns, raw_pose, clock[:count], state[:count])
    if baseline
    else score(raw_ns, raw_pose, clock[:count], state[:count])
  )
  if baseline:
    root, _ = baseline[path.name]
    with np.load(root / path.stem / "waveform.npz", allow_pickle=False) as teacher:
      end = min(count, len(teacher["body_state_ns"]))
      comparison["teacher_full_stimulus_health"] = comparison.pop("teacher_health")
      comparison["teacher_score_window_ticks"] = end - 1
      comparison["teacher_health_on_common_window"] = physical_health(
        {
          key: teacher[key][: end - 1]
          for key in ("body_cmd", "applied_acceleration", "penetration_mm")
        },
        teacher["body_state"][:end],
        bounds,
        capabilities,
      )
  return summary | {
    "receipt_commit_ticks": int(wave["receipt_committed"].sum()),
    "mode": dict(Counter(wave["mode"].tolist())),
    "oracle_ik_admitted": int(wave["oracle_history_advanced"].sum()),
    "oracle_control_axis_ticks": keep.sum(0).tolist(),
    "teacher_tracking_axis_ticks": (wave["teacher_status"] == int(Status.TRACKING))
    .sum(0)
    .tolist(),
    "oracle_nodes_declared": int(wave["oracle_nodes_declared"].sum()),
    "oracle_nodes_unmatched": int(wave["oracle_nodes_unmatched"].sum()),
    "oracle_nodes_nonfinite": int(wave["oracle_nodes_nonfinite"].sum()),
    "physical_health": physical_health(
      {key: value[: count - 1] for key, value in wave.items()},
      state[:count],
      bounds,
      capabilities,
    ),
    "decision_with_oracle_wall_ms": stats(wave["decision_wall_ns"] / 1e6),
    "physics_wall_ms": stats(wave["physics_batch_wall_ns"] / 1e6),
    "same_visited_raw_acceleration_error_rad_s2": {"samples": len(shot)}
    | (stats(shot) if len(shot) else {}),
    "physical_endpoint_with_oracle": comparison,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "inputs", nargs="+", type=Path, help="Offline-resampled target NPZ"
  )
  selection = parser.add_mutually_exclusive_group(required=True)
  selection.add_argument("--checkpoint", type=Path)
  selection.add_argument("--smoke-untrained", action="store_true")
  parser.add_argument("--teacher", type=Path, required=True)
  parser.add_argument("--executor", type=Path, required=True)
  parser.add_argument("--teacher-run", type=Path, action="append", default=[])
  parser.add_argument(
    "--arm-angles",
    type=Path,
    default=ARTIFACTS / "arm-angle-build/libmz2603_measured_arm_angles.so",
  )
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--policy-device", default="cpu")
  duration = parser.add_mutually_exclusive_group()
  duration.add_argument("--smoke-ticks", type=int)
  duration.add_argument("--max-ticks", type=int, help="Limit a diagnostic to a prefix")
  args = parser.parse_args()
  if args.smoke_ticks is not None and (
    not args.smoke_untrained or args.smoke_ticks <= 0
  ):
    parser.error("Use a positive smoke length with untrained weights")
  if args.max_ticks is not None and args.max_ticks <= 0:
    parser.error("Use a positive prefix length")
  args.tick_limit = args.smoke_ticks or args.max_ticks
  if len(set(p.stem for p in args.inputs)) != len(args.inputs):
    parser.error("Use distinct stimulus names")
  files = (
    args.teacher,
    args.executor,
    args.arm_angles,
    ASSET_URDF,
    SCENE,
    SCENE.with_name("geometry.json"),
    CONFIG / "controller.yaml",
    CONFIG / "analytic_ik_service_node.yaml",
  )
  fingerprints = {str(path): digest(path) for path in files}
  baseline = find_baselines(args.teacher_run, args.executor)
  for folder in args.teacher_run:
    evidence = json.loads((folder / "metrics.json").read_text())
    if (
      evidence["sha256"]["libmz2603_distillation_native.so"]
      != fingerprints[str(args.teacher)]
    ):
      parser.error(f"The native Teacher differs from the matched baseline in {folder}")
  for path in args.inputs:
    if path.suffix != ".npz" or not path.is_file():
      parser.error(f"Expected a resampled pose archive at {path}")
    with np.load(path, allow_pickle=False) as stimulus:
      if not {
        "original_target_stamp_ns",
        "original_target_available_ns",
        "original_poses",
      }.issubset(stimulus.files):
        parser.error(f"Resampled pose archive lacks original targets at {path}")
    if args.teacher_run and (
      path.name not in baseline
      or baseline[path.name][1]["input_sha256"] != digest(path)
    ):
      parser.error(f"No matched independent Teacher metrics for {path}")
  bounds = DetachmentRule.from_config()
  capabilities = DifferentiableExecutor(CONFIG / "controller.yaml")
  checkpoint_stage = None
  if args.smoke_untrained:
    policy = untrained(args.inputs, bounds, capabilities, args.policy_device)
  else:
    meta = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint_stage = meta.get("stage")
    if checkpoint_stage not in ("control", "joint_bc", "joint_rollout"):
      parser.error("Use a trained Control, Joint BC or Joint Rollout checkpoint")
    policy = load_policy(args.checkpoint, args.policy_device)
  report = {
    "evaluation": "control_oracle_assisted_smoke"
    if args.smoke_untrained
    else "control_oracle_assisted_diagnostic",
    "assistance": "same-visited-state native Teacher IK and four timestamp-matched knots",
    "policy_contract": CONTRACT,
    "checkpoint": str(args.checkpoint) if args.checkpoint else None,
    "checkpoint_stage": checkpoint_stage,
    "checkpoint_sha256": digest(args.checkpoint) if args.checkpoint else None,
    "run_scope": "prefix" if args.tick_limit is not None else "complete_stimulus",
    "requested_max_ticks": args.tick_limit,
    "asset_sha256": fingerprints,
    "joint_names": JOINT_NAMES,
    "control_period_ns": TICKS_NS,
    "teacher_reference_clock_behind_physics_ns": TEACHER_PLAYBACK_NS,
    "episodes": [],
  }
  args.out.mkdir(parents=True, exist_ok=False)
  for path in args.inputs:
    episode = read_episode(path)
    traces = simulate(args, episode, policy)
    report["episodes"].append(
      summarize(path, episode, args.out, traces, bounds, capabilities, baseline)
    )
    (args.out / "metrics.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
  if any(e["failure"] for e in report["episodes"]):
    raise SystemExit("Oracle-assisted diagnostic stopped early. See metrics.json.")


if __name__ == "__main__":
  main()
