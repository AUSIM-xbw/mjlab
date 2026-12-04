"""Compare a waist-locked preview-teacher replay against the recorded robot."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml
from mz2603_distill import ASSET_URDF, CONTROLLER_CONFIG, IK_CONFIG, NATIVE_LIBRARY
from replay_mz2603_bag import fk, pose_errors, read_bag, stats
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
from rosbags.typesys.stores.ros2_humble import (
  trajectory_msgs__msg__JointTrajectory as JointTrajectory,
)

from mjlab.asset_zoo.robots.mz2603 import (
  POLICY_JOINT_NAMES,
  PUBLIC_JOINT_NAMES,
  get_mz2603_robot_cfg,
  get_mz2603_sim_cfg,
)
from mjlab.asset_zoo.robots.mz2603.actuators import ParallelWaistActuatorCfg
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import Simulation
from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import CONTROL_NS
from mjlab.tasks.mz2603_distillation.preview_native import (
  TARGET_FRAMES,
  NativePreviewTeacher,
)

NS = 1_000_000_000
N_CONTROLLED = len(JOINT_NAMES)
WAIST = POLICY_JOINT_NAMES[:3]
GROUPS = {
  "both_arms": POLICY_JOINT_NAMES[3:],
  "left": POLICY_JOINT_NAMES[3:10],
  "right": POLICY_JOINT_NAMES[10:],
}
PREVIEW_LIBRARY = NATIVE_LIBRARY.with_name("libmz2603_preview_teacher.so")
EXECUTOR_LIBRARY = NATIVE_LIBRARY.with_name("libmz2603_acceleration_executor.so")


def locked_spec() -> mujoco.MjSpec:
  spec = get_spec()
  pitch = spec.joint(WAIST[1])
  # Allow the recorded zero pitch in this test model's soft range.
  pitch.range[0] = 0.0
  for equality in list(spec.equalities):
    if equality.name == "zero_hold_Waist3":
      spec.delete(equality)
  for name in WAIST:
    spec.add_equality(
      name=f"lock_{name}",
      type=mujoco.mjtEq.mjEQ_JOINT,
      objtype=mujoco.mjtObj.mjOBJ_JOINT,
      name1=name,
      data=[0.0] * mujoco.mjNEQDATA,
      solref=[0.002, 1.0],
      solimp=[0.9999, 0.9999, 0.001, 0.5, 2.0],
      active=True,
    )
  return spec


def sample(stamps, values, query):
  return np.column_stack([np.interp(query, stamps, column) for column in values.T])


def joint_columns(names, selected):
  return [names.index(name) for name in selected]


def target_window(records):
  if any(frame != "base_link" or len(poses) < 2 for _, frame, poses in records):
    raise ValueError("Expected two hand targets in base_link")
  stamps = np.asarray([stamp for stamp, _, _ in records], dtype=np.int64)
  wxyz = np.asarray([poses[:2] for _, _, poses in records])
  if len(stamps) < 2 or np.any(np.diff(stamps) <= 0) or not np.isfinite(wxyz).all():
    raise ValueError("Expected finite hand poses with an increasing header clock")
  return stamps, wxyz[..., [0, 1, 2, 4, 5, 6, 3]]


def initial_state(stream, origin):
  valid = np.isfinite(stream["q"]).all(axis=1) & np.isfinite(stream["v"]).all(axis=1)
  stamps = stream["ns"][valid] - origin
  if len(stamps) < 2 or not stamps[0] <= 0 <= stamps[-1]:
    raise ValueError("Missing valid body state at the first target")
  initial = np.stack([sample(stamps, stream[k][valid], [0])[0] for k in ("q", "v")])
  initial[:, : len(WAIST)] = 0.0
  return initial


@torch.inference_mode()
def run_preview(clock, poses, windows, seed, ik_config, device):
  robot_cfg = get_mz2603_robot_cfg()
  robot_cfg.spec_fn = locked_spec
  assert robot_cfg.articulation is not None
  for actuator in robot_cfg.articulation.actuators:
    if isinstance(actuator, ParallelWaistActuatorCfg):
      # The physical equality sets the pitch. Allow the state at recorded zero.
      actuator.hard_pitch_limits = (False, False)
  sim_cfg = get_mz2603_sim_cfg()
  sim_cfg.capture_actuator_graphs = True
  dt = sim_cfg.mujoco.timestep
  substeps = round(CONTROL_NS / (NS * dt))
  if not np.isclose(substeps * dt, CONTROL_NS / NS, rtol=0, atol=1e-12):
    raise ValueError("The physics timestep must divide the 5 ms control step")
  scene = Scene(SceneCfg(num_envs=1, entities={"robot": robot_cfg}), device=device)
  sim = Simulation(num_envs=1, cfg=sim_cfg, spec=scene.spec, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot = scene["robot"]
  joints, _ = robot.find_joints(PUBLIC_JOINT_NAMES, preserve_order=True)
  joint_ids = torch.tensor(joints, device=device)
  controlled = joint_columns(PUBLIC_JOINT_NAMES, JOINT_NAMES)
  env_id = torch.zeros(1, dtype=torch.long, device=device)
  sim.reset(env_id)
  scene.reset(env_id)
  q, v = torch.as_tensor(seed, device=device, dtype=torch.float32).unsqueeze(1)
  robot.write_joint_state_to_sim(q, v, joint_ids, env_id)
  ctrl = torch.cat((q, v, torch.zeros_like(q)))
  robot.set_joint_position_target(ctrl[0:1], joint_ids)
  robot.set_joint_velocity_target(ctrl[1:2], joint_ids)
  robot.set_joint_effort_target(ctrl[2:3], joint_ids)
  scene.write_data_to_sim(env_id)
  sim.forward()

  n = len(clock)
  states = np.empty((n + 1, 2, len(PUBLIC_JOINT_NAMES)))
  commands = np.empty((n, 3, N_CONTROLLED))
  ik_q = np.empty((n, N_CONTROLLED))
  ik_result = np.empty((n, TARGET_FRAMES), dtype=np.int32)
  applied = np.empty((n, N_CONTROLLED))
  label_ok = np.zeros(n, dtype=bool)
  statuses, failures = Counter(), Counter()
  pose_tensor = torch.from_numpy(poses)
  previous = None
  qv_error = np.zeros(2)
  run_start = time.monotonic()
  with (
    NativePreviewTeacher(
      PREVIEW_LIBRARY, ik_config, CONTROLLER_CONFIG, ASSET_URDF
    ) as teacher,
    NativeAccelerationExecutor(
      EXECUTOR_LIBRARY, CONTROLLER_CONFIG, ASSET_URDF
    ) as executor,
  ):
    for i, now in enumerate(clock):
      measured = (
        robot.data.joint_pos[0, joint_ids].cpu(),
        robot.data.joint_vel[0, joint_ids].cpu(),
      )
      states[i] = torch.stack(measured).numpy()
      body = (measured[0][controlled], measured[1][controlled])
      tick = teacher.preview_step(int(now), body, pose_tensor[windows[i]], previous)
      statuses[tick.status.name] += 1
      if tick.position_start is None or tick.velocity_start is None:
        raise RuntimeError(f"Invalid teacher state at {now / NS:.3f} s {tick.reason}")
      if tick.control_end_ns != now + CONTROL_NS:
        raise RuntimeError("Unexpected teacher control duration")
      if i:
        delta = np.stack((tick.position_start.numpy(), tick.velocity_start.numpy()))
        qv_error = np.maximum(
          qv_error, np.max(abs(delta - commands[i - 1, :2]), axis=1)
        )
      acceleration = tick.acceleration
      label_ok[i] = acceleration is not None
      if acceleration is None:
        failures[tick.reason] += 1
        acceleration = -tick.velocity_start * (NS / CONTROL_NS)
      command, previous = executor.body_cmd_from_acceleration(acceleration, body)
      cmd = torch.cat((command.position, command.velocity, command.effort))
      commands[i] = cmd.numpy()
      applied[i] = previous.numpy()
      ik_q[i] = tick.ik_position[0].numpy()
      ik_result[i] = tick.ik_result.numpy()
      ctrl[:, controlled] = cmd.to(ctrl)
      robot.set_joint_position_target(ctrl[0:1], joint_ids)
      robot.set_joint_velocity_target(ctrl[1:2], joint_ids)
      robot.set_joint_effort_target(ctrl[2:3], joint_ids)
      for _ in range(substeps):
        sim.run_actuator_stage(scene.write_data_to_sim)
        sim.step()
        sim.run_actuator_stage(scene.update, dt)
      sim.forward()
      if (i + 1) % 1000 == 0 or i + 1 == n:
        print(
          f"Preview {i + 1}/{n} steps, {time.monotonic() - run_start:.1f} s", flush=True
        )
  states[-1, 0] = robot.data.joint_pos[0, joint_ids].cpu().numpy()
  states[-1, 1] = robot.data.joint_vel[0, joint_ids].cpu().numpy()
  if not np.isfinite(states).all() or not np.isfinite(commands).all():
    raise RuntimeError("Replay produced nonfinite body state or command")
  report = {
    "wall_time_s": time.monotonic() - run_start,
    "physics_step_s": dt,
    "teacher_status": dict(statuses),
    "fallback_reasons": dict(failures),
    "max_nominal_position_mismatch_rad": float(qv_error[0]),
    "max_nominal_velocity_mismatch_rad_s": float(qv_error[1]),
    "sim_waist_peak_abs_deg": np.rad2deg(abs(states[:, 0, :3])).max(axis=0).tolist(),
    "sim_waist_peak_speed_rad_s": abs(states[:, 1, :3]).max(axis=0).tolist(),
  }
  trace = {
    "state_ns": np.append(clock, clock[-1] + CONTROL_NS),
    "control_ns": clock,
    "body_state": states,
    "body_cmd": commands,
    "ik_position": ik_q,
    "ik_result": ik_result,
    "teacher_has_label": label_ok,
    "a_applied": applied,
    "target_frame_ids": windows,
    "body_joint_names": PUBLIC_JOINT_NAMES,
    "command_joint_names": JOINT_NAMES,
  }
  return trace, report


def metrics(q_sim, v_sim, q_real, v_real, names):
  columns = joint_columns(PUBLIC_JOINT_NAMES, names)
  q_error = np.rad2deg(q_sim - q_real[:, columns])
  v_error = v_sim - v_real[:, columns]
  q_fk = q_real.copy()
  q_fk[:, columns] = q_sim
  if WAIST[2] not in names:
    q_fk[:, PUBLIC_JOINT_NAMES.index(WAIST[2])] = 0.0
  pos, angle = pose_errors(fk(q_fk), fk(q_real))
  return {
    "arm_groups": {
      key: {
        "position_deg": stats(q_error[:, joint_columns(names, joints)].ravel()),
        "velocity_rad_s": stats(v_error[:, joint_columns(names, joints)].ravel()),
      }
      for key, joints in GROUPS.items()
    },
    "per_joint": {
      "names": names,
      "position_deg": stats(q_error),
      "velocity_rad_s": stats(v_error),
    },
    "hand_order": ["left", "right"],
    "hand_position_mm": stats(pos),
    "hand_orientation_deg": stats(angle),
  }


def compare(clock, sim, real, origin, names, fixed_leads_ms=()):
  valid = np.isfinite(real["q"]).all(axis=1) & np.isfinite(real["v"]).all(axis=1)
  stamps = real["ns"][valid] - origin
  q_real, v_real = real["q"][valid], real["v"][valid]
  if len(stamps) < 3:
    raise ValueError("Too few valid recorded joint samples")
  keep = (clock >= stamps[0]) & (clock <= stamps[-1])
  ts = clock[keep]
  if len(ts) < 3:
    raise ValueError("Too few overlapping samples for the joint comparison")
  q, v = sim[keep, 0], sim[keep, 1]
  raw = metrics(q, v, sample(stamps, q_real, ts), sample(stamps, v_real, ts), names)
  raw["samples"] = len(ts)
  raw["span_s"] = (np.asarray([ts[0], ts[-1]]) / NS).tolist()
  # Use a common overlap for every candidate lag. A positive value means the
  # simulated signal is later than the corresponding recorded one.
  max_lag = min(250_000_000, (ts[-1] - ts[0]) // (4 * CONTROL_NS) * CONTROL_NS)
  middle = (ts >= stamps[0] + max_lag) & (ts <= stamps[-1] - max_lag)
  ts, q, v = ts[middle], q[middle], v[middle]
  sim_arms = joint_columns(names, GROUPS["both_arms"])
  real_arms = joint_columns(PUBLIC_JOINT_NAMES, GROUPS["both_arms"])
  shifts = np.arange(-max_lag, max_lag + 1, CONTROL_NS)
  mse = [
    np.mean((q[:, sim_arms] - sample(stamps, q_real[:, real_arms], ts - lag)) ** 2)
    for lag in shifts
  ]
  shift = int(shifts[np.argmin(mse)])
  aligned = metrics(
    q, v, sample(stamps, q_real, ts - shift), sample(stamps, v_real, ts - shift), names
  )
  aligned["samples"] = len(ts)
  aligned["sim_lags_real_ms"] = shift / 1e6
  fixed = {}
  for lead_ms in fixed_leads_ms:
    query = ts + round(lead_ms * 1_000_000)
    in_range = (query >= stamps[0]) & (query <= stamps[-1])
    if in_range.sum() < 3:
      raise ValueError(f"Too few overlapping samples at a {lead_ms:g} ms lead")
    values = metrics(
      q[in_range],
      v[in_range],
      sample(stamps, q_real, query[in_range]),
      sample(stamps, v_real, query[in_range]),
      names,
    )
    values["samples"] = int(in_range.sum())
    fixed[f"{lead_ms:g}"] = values
  return {
    "excluded_nonfinite_real_samples": int((~valid).sum()),
    "raw": raw,
    "aligned": aligned,
    "fixed_sim_lead_ms": fixed,
  }


def state_lag_ms(command_ns, command_q, state_ns, state_q):
  if len(command_ns) < 3 or len(state_ns) < 3:
    return None
  earliest = max(command_ns[0], state_ns[0])
  duration_ms = (min(command_ns[-1], state_ns[-1]) - earliest) // 1_000_000
  lags_ms = np.arange(0, min(150, duration_ms // 4) + 1)
  if len(lags_ms) == 0:
    return None
  keep = (state_ns >= command_ns[0] + lags_ms[-1] * 1_000_000) & (
    state_ns <= command_ns[-1]
  )
  if keep.sum() < 3:
    return None
  clock, measured = state_ns[keep], state_q[keep]
  mse = [
    np.mean((measured - sample(command_ns, command_q, clock - lag * 1_000_000)) ** 2)
    for lag in lags_ms
  ]
  return int(lags_ms[np.argmin(mse)])


def compare_recorded_ik(bag, trace, origin, target_ns, offset_ms):
  store = get_typestore(Stores.ROS2_HUMBLE)
  names = GROUPS["both_arms"]
  arms = joint_columns(tuple(trace["command_joint_names"]), names)
  rows = []
  with Reader(bag) as reader:
    sources = [c for c in reader.connections if c.topic == "/ik_joint_trajectory_cmd"]
    if not sources:
      raise ValueError("Bag is missing /ik_joint_trajectory_cmd")
    for connection, receive_ns, raw in reader.messages(connections=sources):
      msg = store.deserialize_cdr(raw, connection.msgtype)
      if not isinstance(msg, JointTrajectory):
        raise ValueError("Expected JointTrajectory on /ik_joint_trajectory_cmd")
      columns = {name: i for i, name in enumerate(msg.joint_names)}
      if msg.points and all(name in columns for name in names):
        if len(msg.points[0].positions) != len(msg.joint_names):
          continue
        stamp = msg.header.stamp.sec * NS + msg.header.stamp.nanosec
        q = msg.points[0].positions[[columns[name] for name in names]]
        rows.append((stamp - origin, stamp - receive_ns, q))
  if len(rows) < 2:
    raise ValueError("Need recorded /ik_joint_trajectory_cmd samples for IK comparison")
  rows.sort(key=lambda row: row[0])
  stamps = np.array([row[0] for row in rows], dtype=np.int64)
  recorded = np.stack([row[2] for row in rows])
  goals, steps = np.unique(trace["target_frame_ids"][:, 0], return_index=True)
  query = target_ns[goals] + round(offset_ms * 1_000_000)
  following = np.clip(np.searchsorted(stamps, query), 1, len(stamps) - 1)
  preceding = following - 1
  nearest = np.where(
    abs(stamps[preceding] - query) < abs(stamps[following] - query),
    preceding,
    following,
  )
  valid = (
    (abs(stamps[nearest] - query) <= 8_000_000)
    & np.isfinite(recorded[nearest]).all(axis=1)
    & np.isin(trace["ik_result"][steps, 0], (1, 2))
  )
  delta = np.rad2deg(
    trace["ik_position"][steps[valid]][:, arms] - recorded[nearest[valid]]
  )
  return {
    "pairs": int(valid.sum()),
    "recorded_ik_stamp_offset_ms": offset_ms,
    "paired_source_stamp_tolerance_ms": 8,
    "recorded_header_ahead_of_bag_receipt_median_ms": float(
      np.median([row[1] for row in rows]) / 1e6
    ),
    "position_rmse_deg": float(np.sqrt(np.mean(delta**2))) if len(delta) else None,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("bag", type=Path)
  parser.add_argument("--output", required=True, type=Path)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument(
    "--duration", type=float, help="Limit the replay duration in seconds"
  )
  parser.add_argument(
    "--fixed-lead-ms",
    type=float,
    action="append",
    default=[],
    help="Also score a fixed time shift. Positive means simulation leads the robot.",
  )
  parser.add_argument(
    "--recorded-ik-offset-ms",
    type=float,
    help="Compare IK with the recorded trajectory, compensating for its header offset.",
  )
  args = parser.parse_args()
  torch.set_num_threads(4)
  streams, targets = read_bag(args.bag, require_finite=False)
  stamps, poses = target_window(targets)
  origin = int(stamps[0])
  relative = stamps - origin
  stop = int(relative[-1])
  if args.duration is not None:
    stop = min(stop, round(args.duration * NS))
  clock = np.arange(0, stop, CONTROL_NS, dtype=np.int64)
  if len(clock) < 3:
    raise ValueError("Need at least three 5 ms control steps")
  current = np.searchsorted(relative, clock, side="right") - 1
  # Keep the latest recorded goal and its four successors together. Jitter in
  # the original publisher clock only affects when the window moves forward.
  requested = current[:, None] + np.arange(TARGET_FRAMES)
  windows = np.minimum(requested, len(stamps) - 1)
  seed = initial_state(streams["/body_state"], origin)
  args.output.mkdir(parents=True, exist_ok=False)
  ik_config = args.output / "ik_waist_locked.yaml"
  config = yaml.safe_load(IK_CONFIG.read_text())
  config["general_config"].update(
    waist_control_mode="hold", reset_home_waist_qpos=[0.0, 0.0, 0.0]
  )
  ik_config.write_text(yaml.safe_dump(config, sort_keys=False))
  trace, report = run_preview(clock, poses, windows, seed, ik_config, args.device)
  np.savez_compressed(
    args.output / "trace.npz", **trace, target_ns=relative, target_poses=poses
  )
  report.update(
    bag=str(args.bag.resolve()),
    bag_sha256={
      p.name: hashlib.sha256(p.read_bytes()).hexdigest()
      for p in args.bag.glob("*.mcap")
    },
    library_sha256={
      p.name: hashlib.sha256(p.read_bytes()).hexdigest()
      for p in (PREVIEW_LIBRARY, EXECUTOR_LIBRARY)
    },
    target_origin_ns=origin,
    target_messages=len(stamps),
    tail_held_waypoints=int(np.count_nonzero(requested >= len(stamps))),
    waist_joint_names=WAIST,
    waist_lock_position_rad=[0.0, 0.0, 0.0],
    device=args.device,
    control_step_ns=CONTROL_NS,
    steps=len(clock),
    duration_s=len(clock) * CONTROL_NS / NS,
    body_cmd=compare(
      clock,
      trace["body_cmd"],
      streams["/body_cmd"],
      origin,
      JOINT_NAMES,
      args.fixed_lead_ms,
    ),
    body_state=compare(
      trace["state_ns"],
      trace["body_state"],
      streams["/body_state"],
      origin,
      PUBLIC_JOINT_NAMES,
      args.fixed_lead_ms,
    ),
  )
  recorded_cmd, recorded_state = streams["/body_cmd"], streams["/body_state"]
  command_ok = np.isfinite(recorded_cmd["q"]).all(axis=1)
  state_ns = recorded_state["ns"] - origin
  state_ok = (
    np.isfinite(recorded_state["q"]).all(axis=1)
    & (state_ns >= 0)
    & (state_ns <= trace["state_ns"][-1])
  )
  command_arms = joint_columns(JOINT_NAMES, GROUPS["both_arms"])
  body_arms = joint_columns(PUBLIC_JOINT_NAMES, GROUPS["both_arms"])
  report["fitted_state_after_command_ms"] = {
    "simulation": state_lag_ms(
      clock,
      trace["body_cmd"][:, 0][:, command_arms],
      trace["state_ns"],
      trace["body_state"][:, 0][:, body_arms],
    ),
    "recorded": state_lag_ms(
      recorded_cmd["ns"][command_ok] - origin,
      recorded_cmd["q"][command_ok][:, body_arms],
      state_ns[state_ok],
      recorded_state["q"][state_ok][:, body_arms],
    ),
  }
  if args.recorded_ik_offset_ms is not None:
    report["recorded_ik_comparison"] = compare_recorded_ik(
      args.bag, trace, origin, relative, args.recorded_ik_offset_ms
    )
  (args.output / "comparison.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
  )
  print(f"Saved comparison and trace to {args.output}", flush=True)


if __name__ == "__main__":
  main()
