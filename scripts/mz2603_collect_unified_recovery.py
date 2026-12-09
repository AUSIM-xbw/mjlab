"""Collect opt-in Teacher recovery and hand-back in a frozen Train simulation."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import ASSET_URDF, digest, read_feedback
from mz2603_collect_unified_dagger import (
  RecordedStudent,
  expert_labels,
  resolve_train_sources,
)
from mz2603_collect_unified_policy import library_paths, origins
from mz2603_evaluate_unified import ARTIFACTS, CONFIG
from mz2603_teacher_acceptance import TAIL_NS, initial_conditions

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import NativeController
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.oracle_diagnostic import SameVisitedTeacher
from mjlab.tasks.mz2603_distillation.unified.recovery import (
  RECOVERY_CONTRACT,
  RecoveryConfig,
  RecoveryRouter,
  RecoverySupervisor,
)
from mjlab.tasks.mz2603_distillation.unified.runtime import ArrivalQueue, step_students

LABEL_MASKS = (
  "teacher_counterfactual_a_mask",
  "teacher_reference_mask",
  "teacher_reference_supervise",
  "teacher_ik_mask",
  "teacher_elbow_mask",
)


def stacked(rows):
  return {key: np.stack([r[key] for r in rows]) for key in rows[0]} if rows else {}


@torch.inference_mode()
def run_episode(args, episode, policy, bounds, config):
  ik, controller = CONFIG / "analytic_ik_service_node.yaml", CONFIG / "controller.yaml"
  teacher_library, executor_library = library_paths(args.native)
  q0, v0, _ = initial_conditions([episode])
  target_end = max(episode.available_ns[-1], episode.stamp_ns.max() + TAIL_NS)
  expected = int((target_end + TICKS_NS - 1) // TICKS_NS)
  rows, labels, events, states = [], [], [], []
  failure = None
  with ExitStack() as stack:
    env = ManagerBasedRlEnv(
      make_mz2603_distillation_env_cfg(q0, v0), device=args.device
    )
    stack.callback(env.close)
    if not np.allclose((env.step_dt, env.physics_dt), (0.005, 0.001)):
      raise RuntimeError("Unexpected control and physics periods")
    native = stack.enter_context(
      NativeController(
        teacher_library, ik, controller, ASSET_URDF, origin_ns=episode.origin_ns
      )
    )
    observer = SameVisitedTeacher(native)
    executor = stack.enter_context(
      NativeAccelerationExecutor(executor_library, controller, ASSET_URDF)
    )
    arm = stack.enter_context(MeasuredArmAngles(args.arm_angles, ik))
    route = RecoveryRouter(executor)
    supervisor = RecoverySupervisor(config, bounds)
    action = env.action_manager.get_term("joint_acceleration")
    if not isinstance(action, JointAcceleration):
      raise RuntimeError("Recovery requires the native receipt action term")
    obs, _ = env.reset()
    feedback = read_feedback(obs)[0]
    states.append(feedback)
    runner = RecordedStudent(policy, route, arm, feedback)
    queue = ArrivalQueue(episode)
    for i in range(min(expected, args.smoke_ticks or expected)):
      now = i * TICKS_NS
      arrivals = queue.advance(now)
      owner, reason = supervisor.owner, supervisor.next_reason
      try:
        tick = observer.observe(now, feedback, arrivals, runner.q)
        route.prepare(owner, tick)
        step = step_students([runner], now, [feedback], [arrivals])[0]
        teacher = expert_labels(now, tick, step)
        receipt = step.receipt
        action.queue_receipts([receipt])
        applied = torch.as_tensor(receipt.acceleration[None], device=args.device)
        obs, _, done, timeout, _ = env.step(applied)
        feedback = read_feedback(obs)[0]
      except (RuntimeError, ValueError) as error:
        failure = f"Decision {now} before a successful physics step: {error}"
        break
      states.append(feedback)
      contact = env.scene["self_collision"].data.dist_history
      penetration = float((-contact).clamp_min(0).max() * 1000)
      event = step.frame.event
      row = {
        "decision_ns": now,
        "execution_sequence": receipt.sequence,
        "owner": owner,
        "applied_owner": route.applied_owner,
        "transition_reason_before_tick": reason,
        "teacher_control_axes": route.teacher_axes,
        "teacher_tracking_axes": route.tracking_axes,
        "student_mode": step.mode,
        "student_ik_admitted": step.ik_admitted,
        "student_reseed": step.frame.reseed,
        "student_feedback_fresh": step.frame.feedback_fresh,
        "student_raw_target_valid": step.frame.targets[-1, -2:].astype(bool),
        "student_guard_reason": step.frame.guard_reason,
        "target_index": event.index if event is not None else -1,
        "target_stamp_ns": event.stamp_ns if event is not None else -1,
        "target_available_ns": event.available_ns if event is not None else -1,
        "target_arrivals": step.frame.arrivals,
        "target_coalesced_arrivals": step.frame.coalesced,
        "observation_482": runner.observation,
        "student_predicted_ik": step.raw[1],
        "student_predicted_elbow": step.raw[2],
        "student_predicted_reference_q": step.raw[3],
        "student_predicted_reference_v": step.raw[4],
        "student_predicted_reference_logits": step.raw[5],
        "student_raw_acceleration": step.raw[0],
        "student_selected_acceleration": step.selected_acceleration,
        "actual_selected_acceleration": route.selected,
        "applied_acceleration": receipt.acceleration,
        "body_cmd": np.stack((receipt.position, receipt.velocity, receipt.effort), -1),
        "command_endpoint_ns": receipt.endpoint_ns,
        "penetration_mm": penetration,
        "teacher_receipt_committed": False,
      }
      healthy_state = bool(
        np.isfinite(feedback).all() and not bool((done | timeout)[0])
      )
      flags = supervisor.observe(
        now, step, feedback, penetration, bool(route.tracking_axes.all())
      )
      rows.append(row | flags)
      labels.append(
        teacher
        | {
          "executed_teacher_recovery_a": receipt.acceleration,
          "executed_teacher_recovery_mask": route.teacher_axes.copy(),
        }
      )
      events.extend(
        {"decision_ns": now, **asdict(ik_event)} for ik_event in tick.ik_events
      )
      try:
        observer.commit(receipt)
      except (RuntimeError, ValueError) as error:
        failure = f"Decision {now} after physics: {error}"
        break
      rows[-1]["teacher_receipt_committed"] = True
      if not healthy_state:
        failure = f"Physical termination or nonfinite feedback on decision {now}"
        break
    solver = native.solver_statistics()
  actor, teacher = stacked(rows), stacked(labels)
  summary = {
    "expected_ticks": expected,
    "executed_ticks": len(rows),
    "failure": failure,
    "shadow_teacher_solver": solver,
  }
  if rows:
    committed = actor["teacher_receipt_committed"]
    unassisted_student = committed & (actor["owner"] == "student")
    for key in LABEL_MASKS:
      mask = teacher[key]
      teacher[key] = mask & unassisted_student.reshape(
        len(mask), *([1] * (mask.ndim - 1))
      )
    teacher["executed_teacher_recovery_mask"] &= committed[:, None]
    summary |= {
      "committed_ticks": int(committed.sum()),
      "owners": dict(Counter(actor["owner"])),
      "applied_owners": dict(Counter(actor["applied_owner"])),
      "transitions": [
        {
          "decision_ns": r["decision_ns"],
          "owner": r["owner"],
          "reason": r["transition_reason_before_tick"],
        }
        for r in rows
        if r["transition_reason_before_tick"]
      ],
      "eligible_student_action_axis_samples": int(
        teacher["teacher_counterfactual_a_mask"].sum()
      ),
      "executed_teacher_recovery_axis_samples": int(
        teacher["executed_teacher_recovery_mask"].sum()
      ),
      "physical_limit_gt_1_mrad_ticks": int(actor["physical_limit_axes"].any(1).sum()),
      "severe_detachment_ticks": int(actor["severe_detachment_axes"].any(1).sum()),
      "self_contact_gt_1_mm_ticks": int(actor["self_contact_gt_1_mm"].sum()),
    }
  actor |= {
    "body_state": np.stack(states),
    "body_state_ns": np.arange(len(states), dtype=np.int64) * TICKS_NS,
    "received_target_stamp_ns": episode.stamp_ns,
    "received_target_available_ns": episode.available_ns,
    "received_targets": episode.poses,
  }
  return actor, teacher, stacked(events), summary


def store(args, rows, cfg, policy, bounds, report):
  for source, prepared, path in rows:
    episode = read_episode(path)
    actor, teacher, events, summary = run_episode(args, episode, policy, bounds, cfg)
    directory = args.out / f"train_{source['id']:04d}"
    directory.mkdir()
    files = {}
    for name, arrays in (
      ("actor_execution", actor),
      ("same_state_and_recovery", teacher),
      ("teacher_ik_events", events),
    ):
      if not arrays:
        continue
      destination = directory / f"{name}.npz"
      with destination.open("xb") as handle:
        np.savez_compressed(
          handle,
          allow_pickle=False,
          **arrays,
          data_contract=RECOVERY_CONTRACT,
          split="train",
          source_sha256=source["source_sha256"],
          input_sha256=prepared["input_sha256"],
          target_origin_ns=episode.origin_ns,
          joint_names=JOINT_NAMES,
        )
      files[name] = {
        "path": str(destination.relative_to(args.out)),
        "sha256": digest(destination),
        "bytes": destination.stat().st_size,
      }
    report["episodes"].append(
      {
        "source_id": source["id"],
        "source_sha256": source["source_sha256"],
        "input": str(path.resolve()),
        "input_sha256": prepared["input_sha256"],
        "eligible_for_teacher_nominal_rollout": False,
        "eligible_for_pure_dagger_optimizer": False,
        "files": files,
        **summary,
      }
    )
    (args.out / "manifest.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("frozen", "selection"):
    parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(f"--{name}-sha256", required=True)
  parser.add_argument("--ids", type=int, nargs="+", required=True)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--native", type=Path, required=True)
  parser.add_argument(
    "--arm-angles",
    type=Path,
    default=ARTIFACTS / "arm-angle-build/libmz2603_measured_arm_angles.so",
  )
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--policy-device", default="cpu")
  parser.add_argument("--reject-events", type=int, default=8)
  parser.add_argument("--unhealthy-ticks", type=int, default=10)
  parser.add_argument("--teacher-tracking-ticks", type=int, default=10)
  parser.add_argument("--handback-ticks", type=int, default=10)
  parser.add_argument("--smoke-ticks", type=int)
  args = parser.parse_args()
  if args.smoke_ticks is not None and not 1 <= args.smoke_ticks <= 400:
    parser.error("The engineering smoke is limited to 1–400 decisions per trajectory")
  if len(set(args.ids)) != len(args.ids):
    parser.error("Use each frozen Train ID at most once")
  rows = list(resolve_train_sources(args))
  cfg = RecoveryConfig(
    args.reject_events,
    args.unhealthy_ticks,
    args.teacher_tracking_ticks,
    args.handback_ticks,
  )
  checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  if checkpoint.get("stage") not in (
    "control",
    "joint_bc",
    "joint_rollout",
    "dagger_supervised",
    "recovery_supervised",
  ):
    parser.error("Use a complete Student checkpoint with a trained Control network")
  del checkpoint
  policy = load_policy(args.checkpoint, args.policy_device)
  bounds = DetachmentRule.from_config()
  report = {
    "data_contract": RECOVERY_CONTRACT,
    "policy_contract": CONTRACT,
    "split": "train",
    "assisted_recovery": True,
    "engineering_smoke": args.smoke_ticks is not None,
    "smoke_ticks": args.smoke_ticks,
    "control_period_ns": TICKS_NS,
    "joint_names": JOINT_NAMES,
    "eligible_for_pure_dagger_optimizer": False,
    "eligible_for_teacher_nominal_rollout": False,
    "recovery_config": asdict(cfg),
    "detachment_sustained_ticks": bounds.sustained_ticks,
    "detachment_overshoot_rad": bounds.overshoot_rad,
    "detachment_boundary_band_rad": bounds.boundary_band_rad,
    "frozen_sha256": args.frozen_sha256.lower(),
    "selection_sha256": args.selection_sha256.lower(),
    "checkpoint_sha256": digest(args.checkpoint),
    "native_provenance": origins(args.native),
    "measured_arm_angles_sha256": digest(args.arm_angles),
    "episodes": [],
  }
  args.out.mkdir(parents=True, exist_ok=False)
  store(args, rows, cfg, policy, bounds, report)
  if (
    report["native_provenance"] != origins(args.native)
    or report["checkpoint_sha256"] != digest(args.checkpoint)
    or report["measured_arm_angles_sha256"] != digest(args.arm_angles)
    or report["frozen_sha256"] != digest(args.frozen)
    or report["selection_sha256"] != digest(args.selection)
    or any(digest(path) != prepared["input_sha256"] for _, prepared, path in rows)
  ):
    report["failure"] = "Native, model, manifest or source stimulus bytes changed"
    (args.out / "manifest.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    raise RuntimeError(report["failure"])
  if any(row["failure"] for row in report["episodes"]):
    raise SystemExit("Assisted collection stopped early. See manifest.json.")


if __name__ == "__main__":
  main()
