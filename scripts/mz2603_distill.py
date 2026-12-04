"""Collect streaming IK/MPC demonstrations and train the MZ2603 acceleration policy."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from mjlab.asset_zoo.robots.mz2603 import POLICY_JOINT_NAMES, PUBLIC_JOINT_NAMES
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import BodyCommand, JointAcceleration
from mjlab.tasks.mz2603_distillation.commands import (
  FRAME_NAMES,
  JOINT_NAMES,
  POLICY_HZ,
  TARGET_HZ,
  TeleopTrajectory,
)
from mjlab.tasks.mz2603_distillation.learning import Policy, train
from mjlab.tasks.mz2603_distillation.native import CONTROL_NS, NativeController

SOURCE = "express_streaming_shared_trajectory_target_feedforward"
REPO = Path(__file__).resolve().parents[1]
CONTROLLER_SOURCE = REPO / "controller-ik-source"
NATIVE_LIBRARY = (
  REPO / "artifacts/mz2603_distillation/native/libmz2603_distillation_native.so"
)
ASSET_URDF = (
  REPO
  / "src/mjlab/asset_zoo/robots/mz2603/xmls"
  / "source_8bb48fbbefb0152869187336a8f2e1db63cf2fff0c07d82d5267b6a88de9e80f.urdf"
)
IK_CONFIG = (
  CONTROLLER_SOURCE / "mq02_kinematics/config/MZ2603_V1.1/analytic_ik_service_node.yaml"
)
CONTROLLER_CONFIG = CONTROLLER_SOURCE / "controller/config/MZ2603_V1.1/controller.yaml"
TARGET_TICKS = POLICY_HZ // TARGET_HZ
RECORD_ADVANCE_NS = 80_000_000
RECORD_ADVANCE_TICKS = RECORD_ADVANCE_NS // CONTROL_NS
LABEL_AXES = [POLICY_JOINT_NAMES.index(joint) for joint in JOINT_NAMES]


def new_env(args, ids: list[int], *, streaming: bool = True):
  controller = NativeController(
    args.library, args.ik_config, args.controller_config, args.urdf, len(ids)
  )
  env = None
  try:
    cfg = make_mz2603_distillation_env_cfg(
      str(args.trajectory_file),
      num_envs=len(ids),
      drain_steps=max(controller.alignment_steps, RECORD_ADVANCE_TICKS)
      if streaming
      else 0,
    )
    env = ManagerBasedRlEnv(cfg, device=args.device)
    command = env.command_manager.get_term("teleop")
    action = env.action_manager.get_term("joint_acceleration")
    assert isinstance(command, TeleopTrajectory) and isinstance(
      action, JointAcceleration
    )
    if not 1 <= args.steps <= command.trajectory_steps:
      raise ValueError("Steps must fit within one dataset trajectory")
    robot = env.scene["robot"]
    roll_ids, _ = robot.find_joints(("Waist3_Joint",))
    controller.default_roll = robot.data.default_joint_pos[:, roll_ids]
    action.force_control = controller
    command.queue_trajectories(
      torch.arange(len(ids), device=args.device), torch.tensor(ids, device=args.device)
    )
  except BaseException:
    controller.close()
    if env is not None:
      env.close()
    raise
  return env, command, action, controller


def tracking_errors(target: torch.Tensor, state: torch.Tensor):
  goal = target.reshape(-1, 3, 7)
  measured = state.reshape(-1, 3, 7)
  position = (measured[..., :3] - goal[..., :3]).norm(dim=-1)
  angle = 2 * (measured[..., 3:] * goal[..., 3:]).sum(dim=-1).abs().clamp(0, 1).acos()
  return position.cpu(), angle.cpu()


def error_metrics(position_errors, rotation_errors):
  position = torch.stack(position_errors)
  angle = torch.stack(rotation_errors)
  return {
    "position_error_mean_m": position.mean(dim=0).tolist(),
    "position_error_rmse_m": position.square().mean(dim=0).sqrt().tolist(),
    "position_error_p95_m": position.quantile(0.95, dim=0).tolist(),
    "position_error_max_m": position.amax(dim=0).tolist(),
    "rotation_error_mean_rad": angle.mean(dim=0).tolist(),
  }


@torch.inference_mode()
def run_teacher(args, ids: list[int]):
  env, command, action_term, controller = new_env(args, ids)
  try:
    obs, _ = env.reset()
    robot = env.scene["robot"]
    body_ids, _ = robot.find_joints(PUBLIC_JOINT_NAMES, preserve_order=True)
    q_initial = robot.data.joint_pos[:, body_ids].cpu()
    applied = BodyCommand(
      q_initial, torch.zeros_like(q_initial), torch.zeros_like(q_initial)
    )
    observations, position_errors, rotation_errors = [], [], []
    trace_frames: dict[str, list[torch.Tensor]] = {}
    ik_frames: dict[str, list[torch.Tensor]] = {}
    ik_events = []

    last_target_tick = ((args.steps + TARGET_TICKS - 1) // TARGET_TICKS) * TARGET_TICKS
    steps = args.steps + max(controller.alignment_steps, RECORD_ADVANCE_TICKS)
    sample_rows = slice(RECORD_ADVANCE_TICKS, RECORD_ADVANCE_TICKS + args.steps)
    for step in range(steps):
      x = obs["actor"]
      q = robot.data.joint_pos[:, body_ids].cpu()
      dq = robot.data.joint_vel[:, body_ids].cpu()
      target = None
      if step % TARGET_TICKS == 0 and step <= last_target_tick:
        target = command.command.clone()
        # The dataset third pose is the head. ROS receives a chest/waist slot
        # here, so leave that slot absent for the configured passive waist.
        target[:, 14:] = torch.nan
      decision_ns = step * CONTROL_NS
      tick = controller.teacher_tick(decision_ns, q, dq, target)
      if target is not None:
        ik_events.append({"target_stamp_ns": decision_ns, "reason": tick.ik_reason})
        ik_frames.setdefault("ik_target_pose", []).append(
          target[:, :14].reshape(-1, 2, 7).cpu()
        )
        if tick.ik_diagnostics is not None:
          for name, value in (
            ("ik_joint_position", tick.ik_diagnostics.position),
            ("ik_elbow_angle", tick.ik_diagnostics.elbow_angle),
            ("ik_residual", tick.ik_diagnostics.residual),
          ):
            ik_frames.setdefault(name, []).append(value)
      selected = tick.command_valid[:, None]
      applied = BodyCommand(
        torch.where(selected, tick.command.position, applied.position),
        torch.where(selected, tick.command.velocity, applied.velocity),
        torch.where(selected, tick.command.effort, applied.effort),
      )
      if not torch.isfinite(x).all() or not all(
        torch.isfinite(value).all()
        for value in (applied.position, applied.velocity, applied.effort)
      ):
        raise RuntimeError(f"Nonfinite simulation state or command at step {step}")

      if sample_rows.start <= step < sample_rows.stop:
        sample_step = step - sample_rows.start
        goal = command.pose_at_frame(sample_step // TARGET_TICKS)
        pos_error, rot_error = tracking_errors(goal, x[:, -21:])
        position_errors.append(pos_error)
        rotation_errors.append(rot_error)
        observations.append(torch.cat((goal, x[:, 21:]), dim=-1).cpu())

      fields = {
        "decision_stamp_ns": torch.full((len(ids),), decision_ns, dtype=torch.int64),
        "target_stamp_ns": torch.full(
          (len(ids),), decision_ns if target is not None else -1, dtype=torch.int64
        ),
        "aligned_pose_time_ns": tick.reference_time_ns[:, 0] - controller.ik_offset_ns,
        "reference_time_ns": tick.reference_time_ns,
        "feedback_stamp_ns": tick.feedback_stamp_ns,
        "integration_start_ns": tick.integration_start_ns,
        "integration_period_ns": tick.integration_period_ns,
        "position_start": tick.position_start,
        "velocity_start": tick.velocity_start,
        "acceleration": tick.acceleration,
        "status": tick.status,
        "command_valid": tick.command_valid,
        "ik_result": tick.ik_result,
        "ik_stamp_ns": tick.ik_stamp_ns,
        "ik_admitted": tick.ik_admitted,
        "body_state": torch.cat((q, dq, x[:, -21:].cpu()), dim=-1),
        "body_cmd": torch.stack(
          (applied.position, applied.velocity, applied.effort), dim=-1
        ),
      }
      for name, value in fields.items():
        trace_frames.setdefault(name, []).append(value)

      action_term.set_body_command(applied)
      a = tick.acceleration[:, LABEL_AXES].nan_to_num(nan=0.0).to(x)
      obs, _, done, truncated, _ = env.step(a)
      if (done | truncated).any() and step + 1 < steps:
        raise RuntimeError(f"Unexpected termination after step {step + 1}")
      if (step + 1) % 400 == 0:
        print(f"Teacher control steps {step + 1}/{steps}", flush=True)

    if len(observations) != args.steps:
      raise RuntimeError(
        f"Expected {args.steps} aligned samples, got {len(observations)}"
      )
    trace = {name: torch.stack(values, dim=1) for name, values in trace_frames.items()}
    trace.update(
      {name: torch.stack(values, dim=1) for name, values in ik_frames.items()}
    )
    obs = torch.stack(observations, dim=1)
    aligned = {
      name: trace[name][:, sample_rows].clone()
      for name in ("acceleration", "body_state", "body_cmd", "status", "command_valid")
    }
    a = aligned.pop("acceleration")
    labels = a[..., LABEL_AXES].float()
    mask = (
      aligned["command_valid"][..., None]
      & (aligned["status"][..., LABEL_AXES] != 0)
      & torch.isfinite(labels)
    )
    source_ns = trace["decision_stamp_ns"][0, sample_rows].clone()
    sample_ns = source_ns - RECORD_ADVANCE_NS
    target_period_ns = CONTROL_NS * TARGET_TICKS
    samples = {
      **aligned,
      "obs": obs,
      "a": a,
      "acceleration": labels,
      "valid": mask,
      "target_pose": obs[..., : 7 * len(FRAME_NAMES)].reshape(
        len(ids), args.steps, len(FRAME_NAMES), 7
      ),
      "sample_stamp_ns": sample_ns,
      "target_pose_stamp_ns": sample_ns // target_period_ns * target_period_ns,
      "source_decision_stamp_ns": source_ns,
      "mpc_pose_reference_stamp_ns": trace["aligned_pose_time_ns"][
        :, sample_rows
      ].clone(),
      "record_advance_ns": RECORD_ADVANCE_NS,
    }
    metrics = {
      "trajectory_ids": ids,
      "steps_per_trajectory": args.steps,
      "executed_steps_per_trajectory": steps,
      "playback_delay_ns": controller.playback_delay_ns,
      "ik_offset_ns": controller.ik_offset_ns,
      "record_advance_ns": RECORD_ADVANCE_NS,
      "solver_workers": controller.solver_workers,
      **error_metrics(position_errors, rotation_errors),
      "max_acceleration_rad_s2": float(labels.abs().nan_to_num(nan=0.0).max()),
      "ik_exact_frames": (trace["ik_result"] == 1).sum(dim=1).tolist(),
      "ik_approximate_frames": (trace["ik_result"] == 2).sum(dim=1).tolist(),
      "ik_failed_frames": (trace["ik_result"] == 3).sum(dim=1).tolist(),
      "ik_admitted_frames": trace["ik_admitted"].sum(dim=1).tolist(),
      "brake_ticks": (trace["status"] == 3).any(dim=-1).sum(dim=1).tolist(),
      "invalid_command_ticks": (~trace["command_valid"]).sum(dim=1).tolist(),
      "valid_aligned_ticks": mask.all(dim=-1).sum(dim=1).tolist(),
    }
    print(json.dumps(metrics), flush=True)
    return samples, metrics, trace, ik_events
  finally:
    controller.close()
    env.close()


@torch.inference_mode()
def run_policy(args, ids: list[int], policy: Policy):
  env, _, _, controller = new_env(args, ids, streaming=False)
  try:
    obs, _ = env.reset()
    policy.eval().to(args.device)
    accelerations, position_errors, rotation_errors = [], [], []
    for step in range(args.steps):
      x = obs["actor"]
      a = policy(x).clamp(-30, 30)
      if not torch.isfinite(x).all() or not torch.isfinite(a).all():
        raise RuntimeError(f"Nonfinite observation or action at step {step}")
      pos_error, rot_error = tracking_errors(x[:, :21], x[:, -21:])
      position_errors.append(pos_error)
      rotation_errors.append(rot_error)
      accelerations.append(a.cpu())
      obs, _, done, truncated, _ = env.step(a)
      if (done | truncated).any() and step + 1 < args.steps:
        raise RuntimeError(f"Unexpected termination after step {step + 1}")
    metrics = {
      "trajectory_ids": ids,
      "steps_per_trajectory": args.steps,
      **error_metrics(position_errors, rotation_errors),
      "max_acceleration_rad_s2": float(torch.stack(accelerations).abs().max()),
    }
    print(json.dumps(metrics), flush=True)
    return metrics
  finally:
    controller.close()
    env.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--library", type=Path, default=NATIVE_LIBRARY)
  parser.add_argument("--ik-config", type=Path, default=IK_CONFIG)
  parser.add_argument("--controller-config", type=Path, default=CONTROLLER_CONFIG)
  parser.add_argument("--urdf", type=Path, default=ASSET_URDF)
  parser.add_argument("--trajectory-file", type=Path, required=True)
  parser.add_argument("--out-root", type=Path, required=True)
  parser.add_argument(
    "--run-id", default=datetime.now(timezone.utc).strftime("native_%Y%m%d_%H%M%S")
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--steps", type=int, default=4000)
  parser.add_argument("--epochs", type=int, default=12)
  parser.add_argument("--train-ids", type=int, nargs="+", default=[35, 90, 202, 229])
  parser.add_argument("--validation-ids", type=int, nargs="+", default=[130, 240])
  parser.add_argument(
    "--check-only", action="store_true", help="Run teacher collection without training."
  )
  args = parser.parse_args()

  ids = args.train_ids + args.validation_ids
  if len(set(ids)) != len(ids) or min(ids) < 0:
    parser.error("Training and validation require unique nonnegative trajectory IDs")
  if (
    args.steps < 1
    or args.epochs < 1
    or Path(args.run_id).name != args.run_id
    or args.run_id in {"", ".", ".."}
  ):
    parser.error("Use positive step and epoch counts and a simple run ID")
  if not args.library.is_file():
    parser.error(
      f"Native library missing at {args.library}. "
      "See docs/mz2603_distillation.md for the build command or pass --library."
    )
  torch.manual_seed(2603)
  torch.set_num_threads(4)
  data = args.out_root / "data" / args.run_id
  logs = args.out_root / "logs" / args.run_id
  data.mkdir(parents=True)
  logs.mkdir(parents=True)
  samples, teacher_metrics, trace, ik_events = run_teacher(args, ids)
  torch.save(
    {
      **samples,
      "teacher_source": SOURCE,
      "trajectory_ids": ids,
      "train_ids": args.train_ids,
      "validation_ids": args.validation_ids,
      "joint_names": JOINT_NAMES,
      "acceleration_joint_names": POLICY_JOINT_NAMES,
      "body_joint_names": PUBLIC_JOINT_NAMES,
      "body_cmd_fields": ("position", "velocity", "effort"),
      "target_pose_groups": FRAME_NAMES,
      "target_pose_fields": ("x", "y", "z", "qx", "qy", "qz", "qw"),
      "reference_frame": "base_link",
      "sample_rate_hz": POLICY_HZ,
      "playback_delay_ns": teacher_metrics["playback_delay_ns"],
      "ik_offset_ns": teacher_metrics["ik_offset_ns"],
    },
    data / "teacher_samples.pt",
  )
  torch.save(
    {
      **trace,
      "body_joint_names": PUBLIC_JOINT_NAMES,
      "acceleration_joint_names": POLICY_JOINT_NAMES,
      "trajectory_ids": ids,
      "ik_events": ik_events,
    },
    data / "teacher_trace.pt",
  )
  (logs / "teacher.json").write_text(json.dumps(teacher_metrics, indent=2) + "\n")
  if args.check_only:
    return
  if not samples["valid"].all():
    raise RuntimeError(
      "Collection contains invalid labels. See teacher_trace.pt for details."
    )
  policy = train(
    samples["obs"],
    samples["acceleration"],
    len(args.train_ids),
    args.epochs,
    logs,
    teacher_source=SOURCE,
  )
  student_metrics = run_policy(args, args.validation_ids, policy)
  (logs / "student_rollout.json").write_text(
    json.dumps(student_metrics, indent=2) + "\n"
  )


if __name__ == "__main__":
  main()
