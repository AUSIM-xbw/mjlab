"""Independent physical E3 for the 200 Hz Unified Student."""

import argparse
import json
import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from typing import cast

import numpy as np
import torch
from mz2603_collect import ASSET_URDF, REPO, SCENE, digest, read_feedback
from mz2603_precomputed_unified_e3 import reuse
from mz2603_teacher_acceptance import (
  CONFIG,
  MAX_LAG_MS,
  TAIL_NS,
  endpoint,
  initial_conditions,
  pose_valid,
  stats,
)

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.dataset import Episode, read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import (
  CONTRACT,
  OUTPUT_NAMES,
  host_profile,
  load_policy,
)
from mjlab.tasks.mz2603_distillation.unified.model import UnifiedPolicy
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  AXES,
  BODY_AXES,
  ArrivalQueue,
  StudentRunner,
  step_students,
)
from mjlab.tasks.mz2603_distillation.unified.static_runtime import (
  StaticStudentRunner,
  load_host_bounds,
)

ARTIFACTS = REPO / "artifacts/mz2603_unified_200hz"


@dataclass
class World:
  path: Path
  episode: Episode
  executor: NativeAccelerationExecutor
  runner: StudentRunner
  queue: ArrivalQueue
  rows: list[dict] = field(default_factory=list)
  states: list[np.ndarray] = field(default_factory=list)
  receipt: ExecutionReceipt | None = None
  failure: str | None = None

  @property
  def ticks(self):
    end = max(self.episode.available_ns[-1], self.episode.stamp_ns.max() + TAIL_NS)
    return int((end + TICKS_NS - 1) // TICKS_NS)


def decision_row(now, step, inference_ns):
  out = step.raw
  frame, receipt = step.frame, step.receipt
  event = frame.event
  recorded = {
    "decision_ns": now,
    "body_cmd": np.stack((receipt.position, receipt.velocity, receipt.effort), -1),
    "raw_acceleration": out[0],
    "selected_acceleration": step.selected_acceleration,
    "applied_acceleration": receipt.acceleration,
    "command_endpoint_ns": receipt.endpoint_ns,
    "predicted_ik": out[1],
    "predicted_elbow": out[2],
    "reference_q": out[3],
    "reference_v": out[4],
    "reference_logits": out[5],
    "mode": step.mode,
    "ik_admitted": step.ik_admitted,
    "reseed": frame.reseed,
    "guard_reason": frame.guard_reason,
    "arrivals": frame.arrivals,
    "coalesced_arrivals": frame.coalesced,
    "target_available": event is not None,
    "target_index": event.index if event is not None else -1,
    "target_stamp_ns": event.stamp_ns if event is not None else -1,
    "target_available_ns": event.available_ns if event is not None else -1,
    "raw_target_valid": frame.targets[-1, -2:].astype(bool),
    "last_packet_index": frame.last_packet_index,
    "last_packet_stamp_ns": frame.last_packet_stamp_ns,
    "last_packet_available_ns": frame.last_packet_available_ns,
    "last_packet_hand_valid": frame.last_packet_hand_valid,
    "decision_batch_wall_ns": inference_ns,
  }
  if step.observation is not None:
    recorded.update(
      observation_482=step.observation,
      used_ik=step.used_ik,
      history_updated=step.ik_admitted,
      nonfinite_output=step.nonfinite_output,
      execution_sequence=receipt.sequence,
      feedback_fresh=frame.feedback_fresh,
    )
  if step.constraint_flags is not None:
    recorded["nominal_constraint_flags"] = step.constraint_flags
  if step.projected_ik is not None:
    recorded.update(
      projected_ik=step.projected_ik,
      used_ik=step.used_ik,
      projection_decision=step.projection_decision,
    )
  return recorded


@torch.inference_mode()
def simulate(
  paths,
  policy,
  executor_library,
  arm_angles,
  device,
  stack,
  *,
  tick_limit,
  onnx=None,
  mechanism=None,
):
  episodes = [read_episode(path) for path in paths]
  q0, v0, _ = initial_conditions(episodes)
  env = ManagerBasedRlEnv(make_mz2603_distillation_env_cfg(q0, v0), device=device)
  stack.callback(env.close)
  if not np.allclose((env.step_dt, env.physics_dt), (0.005, 0.001)):
    raise RuntimeError("Unexpected control and physics periods")
  action = env.action_manager.get_term("joint_acceleration")
  if not isinstance(action, JointAcceleration):
    raise RuntimeError("Independent physics requires the native receipt action term")
  obs, _ = env.reset()
  state = read_feedback(obs)
  bounds = DetachmentRule.from_config()
  stopping = mechanism is not None and mechanism.stopping_constraints
  projection = mechanism.event_rule(bounds) if mechanism is not None else None
  effective_limits = np.column_stack((bounds.lower, bounds.upper)) if stopping else None
  detached_ticks = np.zeros((len(episodes), N), dtype=np.int32)
  worlds = []
  for path, episode, measured in zip(paths, episodes, state, strict=True):
    executor = stack.enter_context(
      NativeAccelerationExecutor(
        executor_library,
        CONFIG / "controller.yaml",
        ASSET_URDF,
        effective_limits=effective_limits,
        recovery_limit_rad=mechanism.recovery_limit_rad if stopping else 0.030,
      )
    )
    if onnx is None:
      runner = StudentRunner(
        policy, executor, arm_angles, measured, projection=projection
      )
    else:
      if projection is not None:
        raise ValueError("Use the separate corrected host profile for projected ONNX")
      infer, profile = onnx
      runner = StaticStudentRunner(infer, profile, executor, arm_angles, measured)
    worlds.append(
      World(path, episode, executor, runner, ArrivalQueue(episode), states=[measured])
    )
  for i in range(
    min(max(w.ticks for w in worlds), tick_limit or np.iinfo(np.int64).max)
  ):
    active = [j for j, w in enumerate(worlds) if w.failure is None and i < w.ticks]
    if not active:
      break
    now = i * TICKS_NS
    begin = perf_counter_ns()
    runners = [worlds[j].runner for j in active]
    arrivals = [worlds[j].queue.advance(now) for j in active]
    if onnx is None:
      result = step_students(runners, now, state[active], arrivals)
    else:
      result = [
        cast(StaticStudentRunner, runner).step(now, state[j], received)
        for runner, j, received in zip(runners, active, arrivals, strict=True)
      ]
    decision_ns = perf_counter_ns() - begin
    for j, step in zip(active, result, strict=True):
      worlds[j].receipt = step.receipt
    receipts = []
    for world in worlds:
      if world.receipt is None:
        raise RuntimeError("Each fresh physical lane requires an execution receipt")
      receipts.append(world.receipt)
    action.queue_receipts(receipts)
    values = torch.as_tensor(
      np.stack([receipt.acceleration for receipt in receipts]),
      device=device,
    )
    begin = perf_counter_ns()
    obs, _, done, timeout, _ = env.step(values)
    state = read_feedback(obs)
    physics_ns = perf_counter_ns() - begin
    ended = (done | timeout).cpu().numpy()
    contact = env.scene["self_collision"].data.dist_history
    penetration = (-contact).clamp_min(0).flatten(1).amax(1).cpu().numpy() * 1000
    failed = []
    for j, step in zip(active, result, strict=True):
      world = worlds[j]
      world.rows.append(
        decision_row(now, step, decision_ns)
        | {"physics_batch_wall_ns": physics_ns, "penetration_mm": penetration[j]}
      )
      world.states.append(state[j])
      if stopping:
        detached = bounds.axis_mask(
          step.receipt.position, step.receipt.velocity, state[j, AXES]
        )
        detached_ticks[j] = np.where(detached, detached_ticks[j] + 1, 0)
        if (detached_ticks[j] >= bounds.sustained_ticks).any():
          world.failure = f"Severe nominal detachment on tick {i}"
          failed.append(j)
      if step.nonfinite_output:
        world.failure = f"Nonfinite network output on tick {i}"
        failed.append(j)
      if ended[j] or not np.isfinite(state[j]).all():
        world.failure = f"Physical termination or nonfinite state on tick {i}"
        failed.append(j)
    if failed and any(w.failure is None and i + 1 < w.ticks for w in worlds):
      # Preserve the failed lane's genuine terminal sample, then make room for
      # unrelated lanes to continue in the same vectorized simulation.
      env.reset(env_ids=torch.tensor(failed, device=device))
  return worlds


def score(raw_ns, targets, clock, state):
  fk = state[:, 2 * BODY_AXES :].reshape(-1, 3, 7)
  return hand_score(raw_ns, targets, clock, fk[:, :2])


def hand_score(raw_ns, targets, clock, fk):
  outcomes = {}
  for i, hand in enumerate(("left", "right")):
    valid = pose_valid(targets[:, i])
    eligible = (raw_ns >= clock[0]) & (raw_ns + MAX_LAG_MS * 1_000_000 <= clock[-1])
    summary = endpoint(raw_ns, targets[:, i], clock, fk[:, i]) if len(clock) > 1 else {}
    fit = summary.get("fitted")
    fit_status = (
      "insufficient_motion_or_window"
      if fit is None
      else "at_search_boundary"
      if fit["delay_ms"] in (0, MAX_LAG_MS)
      else "interior_minimum"
    )
    outcomes[hand] = {
      "raw_rows": int(len(raw_ns)),
      "original_missing": int(np.sum(~valid)),
      "valid_outside_common_window": int(np.sum(valid & ~eligible)),
      "fitted_delay_status": fit_status,
      **summary,
    }
  return outcomes


def physical_health(rows, state, bounds, capabilities):
  q = state[1:, AXES]
  cmd_q, cmd_v = rows["body_cmd"][..., :2].transpose(2, 0, 1)
  detach = bounds.sustained(bounds.axis_mask(cmd_q, cmd_v, q))
  limits = np.stack((bounds.lower, bounds.upper))
  excursion = np.maximum(np.maximum(limits[0] - q, q - limits[1]), 0)
  nominal = np.maximum(np.maximum(limits[0] - cmd_q, cmd_q - limits[1]), 0)
  return {
    "physical_limit_gt_1_mrad_ticks": int(np.any(excursion > 0.001, axis=1).sum()),
    "physical_limit_max_rad": float(excursion.max(initial=0)),
    "nominal_limit_gt_1_mrad_ticks": int(np.any(nominal > 0.001, axis=1).sum()),
    "nominal_limit_max_rad": float(nominal.max(initial=0)),
    "nominal_measured_max_gap_rad": float(np.abs(cmd_q - q).max(initial=0)),
    "severe_detachment_axis_ticks": detach.sum(axis=0).tolist(),
    "self_collision_gt_1_mm_ticks": int(np.sum(rows["penetration_mm"] > 1)),
    "self_collision_peak_mm": float(rows["penetration_mm"].max(initial=0)),
    "velocity_saturated_axis_ticks": (
      np.abs(cmd_v) >= 0.999 * capabilities.v_max.numpy()
    )
    .sum(axis=0)
    .tolist(),
    "acceleration_saturated_axis_ticks": (
      np.abs(rows["applied_acceleration"]) >= 0.999 * capabilities.a_max.numpy()
    )
    .sum(axis=0)
    .tolist(),
  }


def paired_teacher(path, index, raw_ns, targets, clock, state):
  summary = index.get(path.name)
  if summary is None:
    raise ValueError(f"No independent Teacher baseline for {path.name}")
  root, row = summary
  if row["input_sha256"] != digest(path):
    raise ValueError(f"Teacher stimulus hash differs for {path.name}")
  with np.load(root / path.stem / "waveform.npz", allow_pickle=False) as trace:
    t_clock, teacher = trace["body_state_ns"], trace["body_state"]
  np.testing.assert_allclose(state[0], teacher[0], atol=1e-6, rtol=0)
  count = min(len(t_clock), len(clock))
  if not np.array_equal(clock[:count], t_clock[:count]):
    raise ValueError(f"Teacher and Student decision grids differ for {path.name}")
  return {
    "student": score(raw_ns, targets, clock[:count], state[:count]),
    "teacher": score(raw_ns, targets, t_clock[:count], teacher[:count]),
    "teacher_completion": row["ticks"] == row["expected_ticks"] and not row["failure"],
    "teacher_health": {
      key: row[key]
      for key in (
        "maximum_limit_violation_rad",
        "severe_outward_detachment_ticks_by_axis",
        "self_collision_gt_1_mm_ticks",
        "self_collision_peak_mm",
      )
    },
  }


def summarize(world, root, teacher_index, bounds, capabilities):
  path = root / world.path.stem
  path.mkdir()
  rows = {k: np.stack([r[k] for r in world.rows]) for k in world.rows[0]}
  state = np.stack(world.states)
  clock = np.arange(len(state), dtype=np.int64) * TICKS_NS
  with np.load(world.path, allow_pickle=False) as source:
    raw_ns = source["original_target_stamp_ns"] - world.episode.origin_ns
    target = source["original_poses"]
    arrival = source["original_target_available_ns"] - world.episode.origin_ns
  np.savez_compressed(
    path / "waveform.npz",
    allow_pickle=False,
    **rows,
    body_state=state,
    body_state_ns=clock,
    original_target_stamp_ns=raw_ns,
    original_target_available_ns=arrival,
    original_target=target,
  )
  bad = np.flatnonzero(~np.isfinite(state).all(axis=1))
  count = int(bad[0]) if len(bad) else len(state)
  healthy = {key: value[: count - 1] for key, value in rows.items()}
  outcome = {
    "input": world.path.name,
    "input_sha256": digest(world.path),
    "expected_ticks": world.ticks,
    "executed_ticks": len(world.rows),
    "completed": len(world.rows) == world.ticks and world.failure is None,
    "failure": world.failure,
    "nonfinite_feedback_rows": int(len(bad)),
    "mode": dict(Counter(rows["mode"].tolist())),
    "raw_target_guard": dict(Counter(rows["guard_reason"].tolist())),
    "student_ik_admitted": int(rows["ik_admitted"].sum()),
    "student_ik_rejected": int(np.sum(rows["target_available"] & ~rows["ik_admitted"])),
    "raw_events": int(rows["arrivals"].sum()),
    "coalesced_events": int(rows["coalesced_arrivals"].sum()),
    "reseed_events": int(rows["reseed"].sum()),
    "decision_batch_wall_ms": stats(rows["decision_batch_wall_ns"] / 1e6),
    "physics_batch_wall_ms": stats(rows["physics_batch_wall_ns"] / 1e6),
    "health": physical_health(healthy, state[:count], bounds, capabilities),
  }
  outcome["endpoint"] = (
    paired_teacher(
      world.path, teacher_index, raw_ns, target, clock[:count], state[:count]
    )
    if teacher_index
    else score(raw_ns, target, clock[:count], state[:count])
  )
  return outcome


def find_baselines(paths, executor):
  matching_assets = {
    path.name: digest(path)
    for path in (
      CONFIG / "controller.yaml",
      CONFIG / "analytic_ik_service_node.yaml",
      ASSET_URDF,
    )
  }
  matching_assets["libmz2603_acceleration_executor.so"] = digest(executor)
  optional_assets = {
    path.name: digest(path) for path in (SCENE, SCENE.with_name("geometry.json"))
  }
  matches = {}
  for path in paths:
    report = json.loads((path / "metrics.json").read_text())
    stored = report["sha256"]
    expected = matching_assets | {
      key: value for key, value in optional_assets.items() if key in stored
    }
    for asset, checksum in expected.items():
      if stored.get(asset) != checksum:
        raise ValueError(f"Teacher baseline {path} does not match {asset}")
    for row in report["simulated"]:
      name = row["input"]
      if name in matches:
        raise ValueError(f"Multiple Teacher baselines for {name}")
      matches[name] = (path, row)
  return matches


def untrained(paths, bounds, capabilities, device):
  torch.manual_seed(26031208)
  q0, _, _ = initial_conditions([read_episode(paths[0])])
  # Smoke-test only: keep random IK near the measured posture and away from
  # bounds so the native path sees small nonzero commands in addition to hold.
  q_mean = np.clip(q0[0, AXES], bounds.lower + 0.03, bounds.upper - 0.03)
  return (
    UnifiedPolicy(
      pose_mean=torch.zeros(18),
      pose_scale=torch.ones(18),
      q_mean=q_mean,
      q_scale=torch.full((N,), 0.04),
      v_scale=torch.ones(N),
      a_scale=torch.full((N,), 0.1),
      q_min=bounds.lower,
      q_max=bounds.upper,
      v_max=capabilities.v_max,
    )
    .to(device)
    .eval()
  )


def onnx_backend(evidence, checkpoint, *, test_only=False):
  """Load a single verified FP32 graph and bind it to the rollout checkpoint."""
  metrics = evidence.resolve() / "onnx_metrics.json"
  proof = json.loads(metrics.read_text())
  name = "test_only_policy.onnx" if test_only else "policy.onnx"
  graph = metrics.with_name(name)
  if test_only:
    checkpoint = metrics.with_name("test_only_random_checkpoint.pt")
  if (
    checkpoint is None
    or proof["test_only"] != test_only
    or proof["policy_contract"] != CONTRACT
    or proof["onnx_filename"] != name
    or proof["checkpoint_sha256"] != digest(checkpoint)
    or proof["onnx_sha256"] != digest(graph)
    or not all(proof["onnx_cpu"][key]["passed"] for key in OUTPUT_NAMES)
    or proof["host_ik_admission"]["mismatched_cases"]
  ):
    raise ValueError("ONNX rollout requires verified graph, checkpoint and host parity")
  profile = proof["host_profile"]
  load_host_bounds(profile)
  checkpoint_profile = host_profile(load_policy(checkpoint, test_only=test_only))
  if json.dumps(profile, sort_keys=True) != json.dumps(
    checkpoint_profile, sort_keys=True
  ):
    raise ValueError("ONNX host admission profile differs from the checkpoint bounds")
  ort = import_module("onnxruntime")
  if ort.__version__ != proof["onnxruntime_version"]:
    raise ValueError("ONNX Runtime version differs from the graph parity evidence")
  options = ort.SessionOptions()
  options.intra_op_num_threads = 1
  session = ort.InferenceSession(
    str(graph), sess_options=options, providers=["CPUExecutionProvider"]
  )

  def infer(observation):
    return session.run(list(OUTPUT_NAMES), {"observation": observation})

  return (infer, profile), {
    "name": "onnxruntime_cpu",
    "runtime_version": ort.__version__,
    "evidence": str(metrics.parent),
    "metrics_sha256": digest(metrics),
    "graph_sha256": proof["onnx_sha256"],
    "checkpoint_sha256": proof["checkpoint_sha256"],
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "inputs", nargs="+", type=Path, help="200 Hz resampled pose .npz files"
  )
  selection = parser.add_mutually_exclusive_group(required=True)
  selection.add_argument("--checkpoint", type=Path)
  selection.add_argument("--smoke-untrained", action="store_true")
  parser.add_argument("--teacher-run", action="append", default=[], type=Path)
  parser.add_argument("--executor", required=True, type=Path)
  parser.add_argument(
    "--arm-angles",
    type=Path,
    default=ARTIFACTS / "arm-angle-build/libmz2603_measured_arm_angles.so",
  )
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--policy-device", default="cpu")
  parser.add_argument(
    "--onnx-evidence", type=Path, help="Verified fixed batch-1 graph and host profile"
  )
  parser.add_argument("--smoke-ticks", type=int)
  args = parser.parse_args()
  if args.smoke_ticks is not None and (
    not args.smoke_untrained or args.smoke_ticks <= 0
  ):
    parser.error("A partial run is permitted only for a positive untrained smoke test")
  if not args.smoke_untrained and not args.teacher_run:
    parser.error("Provide separately recorded matched Teacher output for E3")
  if args.onnx_evidence is not None and args.policy_device != "cpu":
    parser.error("--onnx-evidence uses the CPU policy backend")
  if len({p.stem for p in args.inputs}) != len(args.inputs):
    parser.error("Use a distinct stimulus name for each episode")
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
  index = find_baselines(args.teacher_run, args.executor)
  if args.teacher_run:
    for path in args.inputs:
      if path.name not in index or index[path.name][1]["input_sha256"] != digest(path):
        parser.error(f"No matched Teacher baseline for {path}")
  controller, ik = CONFIG / "controller.yaml", CONFIG / "analytic_ik_service_node.yaml"
  fingerprints = {
    str(path): digest(path)
    for path in (controller, ik, ASSET_URDF, SCENE, args.executor, args.arm_angles)
  }
  bounds = DetachmentRule.from_config()
  capabilities = DifferentiableExecutor(controller)
  onnx = None
  if args.onnx_evidence is None:
    policy = (
      untrained(args.inputs, bounds, capabilities, args.policy_device)
      if args.smoke_untrained
      else load_policy(args.checkpoint, args.policy_device, test_only=False)
    )
    backend = {
      "name": "pytorch",
      "policy_device": args.policy_device,
      "runtime_version": str(torch.__version__),
      "matmul_precision": torch.get_float32_matmul_precision(),
    }
  else:
    onnx, backend = onnx_backend(
      args.onnx_evidence, args.checkpoint, test_only=args.smoke_untrained
    )
    policy = None
  thresholds = {
    "overshoot_rad": bounds.overshoot_rad,
    "boundary_band_rad": bounds.boundary_band_rad,
    "sustained_ticks": bounds.sustained_ticks,
    "provenance": "bounded MZ2603 frozen profile with legacy criteria pending calibration",
  }
  if reuse(
    args, sys.argv[1:], index, fingerprints, backend, thresholds, CONTRACT, TICKS_NS
  ):
    return
  args.out.mkdir(parents=True, exist_ok=False)
  with ExitStack() as stack:
    angles = stack.enter_context(MeasuredArmAngles(args.arm_angles, ik))
    worlds = simulate(
      args.inputs,
      policy,
      args.executor,
      angles,
      args.device,
      stack,
      tick_limit=args.smoke_ticks,
      onnx=onnx,
    )
  result = {
    "evaluation": "untuned_untrained_smoke" if args.smoke_untrained else "E3",
    "policy_contract": CONTRACT,
    "checkpoint": str(args.checkpoint) if args.checkpoint else None,
    "checkpoint_sha256": digest(args.checkpoint) if args.checkpoint else None,
    "policy_backend": backend,
    "physics_device": args.device,
    "joint_names": JOINT_NAMES,
    "control_period_ns": TICKS_NS,
    "asset_sha256": fingerprints,
    "detachment_thresholds": thresholds,
    "episodes": [
      summarize(world, args.out, index, bounds, capabilities) for world in worlds
    ],
  }
  (args.out / "metrics.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
