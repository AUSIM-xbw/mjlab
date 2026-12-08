"""Identify native actuator delay using the original 200 Hz body commands."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import torch
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

from mjlab.actuator.native_pid_actuator import NativePidActuator
from mjlab.asset_zoo.robots.mz2603 import (
  PUBLIC_JOINT_NAMES,
  get_mz2603_robot_cfg,
  get_mz2603_sim_cfg,
)
from mjlab.asset_zoo.robots.mz2603.actuators import MOTOR_NAMES
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import Simulation
from mjlab.tasks.mz2603_distillation.commands import CONTROL_NS, JOINT_NAMES

NAMES = tuple(PUBLIC_JOINT_NAMES)
CONTROLLED = np.asarray([NAMES.index(name) for name in JOINT_NAMES])
AXES = {
  "left": np.asarray([i for i, name in enumerate(NAMES) if name.startswith("Larm")]),
  "right": np.asarray([i for i, name in enumerate(NAMES) if name.startswith("Rarm")]),
  "arms": np.arange(3, 17),
  "controlled": CONTROLLED,
  "yaw": np.asarray([NAMES.index("Waist1_Joint")]),
}
DELAY_JOINTS = {"Waist1_Joint", *(NAMES[i] for i in AXES["arms"])}
ROLL = NAMES.index("Waist3_Joint")


def stamp_ns(stamp):
  return int(stamp.sec) * 10**9 + int(stamp.nanosec)


def read_recording(bag):
  store = get_typestore(Stores.ROS2_JAZZY)
  records = defaultdict(list)
  for_topic = {"/body_cmd", "/body_state", "/ik_joint_cmd", "/target_pose"}
  with Reader(bag) as reader:
    for connection, received, raw in reader.messages():
      topic = connection.topic
      if topic not in for_topic:
        continue
      msg = store.deserialize_cdr(raw, connection.msgtype)
      header = stamp_ns(msg.header.stamp)
      if topic == "/target_pose":
        poses = np.array(
          [
            [
              p.position.x,
              p.position.y,
              p.position.z,
              p.orientation.x,
              p.orientation.y,
              p.orientation.z,
              p.orientation.w,
            ]
            for p in msg.poses[:2]
          ]
        )
        if len(poses) != 2 or not np.isfinite(poses).all():
          continue
        records[topic].append((header, received, poses))
        continue
      index = {name: i for i, name in enumerate(msg.name)}
      required = JOINT_NAMES if topic == "/ik_joint_cmd" else NAMES
      if not set(required) <= index.keys():
        raise ValueError(f"Incomplete controlled joint array in {topic}")
      q, v, ff = (
        np.asarray(
          [
            values[index[name]] if name in index and len(values) else np.nan
            for name in NAMES
          ]
        )
        for values in (msg.position, msg.velocity, msg.effort)
      )
      records[topic].append((header, received, q, v, ff))
  streams = {}
  for topic, rows in records.items():
    names = (
      ("ns", "received", "poses")
      if topic == "/target_pose"
      else (
        "ns",
        "received",
        "q",
        "v",
        "ff",
      )
    )
    streams[topic] = {
      k: np.stack(values)
      for k, values in zip(names, zip(*rows, strict=True), strict=True)
    }
    if np.any(np.diff(streams[topic]["ns"]) <= 0):
      raise ValueError(f"Nonmonotonic source clock in {topic}")
  if not all(np.isfinite(streams["/body_cmd"][k]).all() for k in ("q", "v", "ff")):
    raise ValueError("Direct replay requires finite position, velocity and effort")
  if not for_topic <= streams.keys():
    raise ValueError(f"Missing recording topics {for_topic - streams.keys()}")
  return streams


def interp(signal_ns, values, query_ns):
  origin = int(signal_ns[0])
  return np.stack(
    [
      np.interp(query_ns - origin, signal_ns - origin, values[:, j])
      for j in range(values.shape[1])
    ],
    axis=-1,
  )


def fit_joint_delay(source, result, axes, interval, *, max_ms=100):
  """Fit a shared position delay on the same source samples at every lag."""
  t0, t1 = interval
  samples = (source["ns"] >= max(t0, result["ns"][0])) & (
    source["ns"] <= min(t1, result["ns"][-1] - max_ms * 10**6)
  )
  x = source["q"][samples][:, axes]
  if len(x) < 40 or np.max(np.ptp(x, axis=0)) < 0.015:
    return {"samples": len(x), "delay_ms": None, "reason": "insufficient motion"}
  stamp = source["ns"][samples]
  observation = result["q"][:, axes]
  delays = np.arange(max_ms + 1, dtype=np.int64)
  errors = np.rad2deg(
    interp(result["ns"], observation, stamp[:, None] + delays * 10**6) - x[:, None]
  )
  rmse = np.sqrt(np.mean(np.square(errors), axis=(0, 2)))
  best = int(rmse.argmin())
  aligned = errors[:, best]
  near = delays[rmse <= rmse[best] + 0.005]
  return {
    "samples": len(stamp),
    "delay_ms": best,
    "near_optimal_ms": [int(near[0]), int(near[-1])],
    "rmse_deg": float(rmse[best]),
    "mean_abs_deg": float(np.mean(np.abs(aligned))),
    "p95_abs_deg": float(np.quantile(np.abs(aligned), 0.95)),
    "source_clock_rmse_deg": float(rmse[0]),
    "axis_rmse_deg": np.sqrt(np.mean(np.square(aligned), axis=0)).tolist(),
  }


def compare_feedback(recorded, simulated, interval):
  stamps = recorded["ns"]
  mask = (stamps >= max(interval[0], simulated["ns"][0])) & (
    stamps <= min(interval[1], simulated["ns"][-1])
  )
  return {
    key: {
      group: float(
        np.sqrt(
          np.mean(
            np.square(
              (
                interp(simulated["ns"], simulated[key][:, axes], stamps[mask])
                - recorded[key][mask][:, axes]
              )
              * unit
            )
          )
        )
      )
      for group, axes in AXES.items()
    }
    for key, unit in (("q", 180.0 / np.pi), ("v", 1.0))
  }


def robot_spec(delay_ms):
  spec = get_spec(hold_roll=True)
  delayed = [act for act in spec.actuators if act.target in DELAY_JOINTS]
  if len(delayed) != 15:
    raise ValueError("Expected 15 delayed arm/yaw motor actuators")
  for actuator in delayed:
    actuator.delay = delay_ms * 0.001
  return spec


def replay(command, recorded, delay_ms, device, duration):
  spec = robot_spec(delay_ms)
  cfg = replace(get_mz2603_robot_cfg(hold_roll=True), spec_fn=lambda: spec)
  scene = Scene(SceneCfg(num_envs=1, entities={"robot": cfg}), device=device)
  sim = Simulation(
    num_envs=1,
    cfg=replace(get_mz2603_sim_cfg(), capture_actuator_graphs=True),
    spec=scene.spec,
    device=device,
  )
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot = scene["robot"]
  joint_ids = torch.as_tensor(
    robot.find_joints(NAMES, preserve_order=True)[0], device=device
  )
  rows = torch.tensor([0], device=device)
  actuator_objects = [a for a in robot.actuators if isinstance(a, NativePidActuator)]
  assert all(a.cfg.delay_max_lag == 0 for a in actuator_objects)
  model = sim.mj_model
  dt = model.opt.timestep
  dt_ns = round(dt * 10**9)
  assert dt_ns == 1_000_000 and CONTROL_NS // dt_ns == 5
  loaded = {}
  count = len(model.actuator_delay)
  for i in range(count):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    loaded[name] = float(model.actuator_delay[i])
  for name in DELAY_JOINTS:
    key = next(key for key in loaded if key.endswith(f"motor_{name}"))
    assert np.isclose(loaded[key], delay_ms * 0.001)
  parallel = [key for key in loaded if key.rsplit("/", 1)[-1] in MOTOR_NAMES]
  assert len(parallel) == 2 and all(loaded[key] == 0 for key in parallel), loaded
  source_sim = getattr(sim.model, "actuator_delay", None)
  if source_sim is None:
    raise RuntimeError("Warp runtime does not expose native actuator delay")
  np.testing.assert_allclose(
    source_sim.cpu().numpy().reshape(-1, count)[0], model.actuator_delay
  )

  reset_index = int(np.searchsorted(recorded["ns"], command["ns"][0]))
  t0 = int(recorded["ns"][reset_index])
  stop = min(int(recorded["ns"][-1]), int(command["ns"][-1]))
  if duration is not None:
    stop = min(stop, t0 + round(duration * 10**9))
  clock = np.arange(t0, stop + 1, dt_ns, dtype=np.int64)
  packets = np.searchsorted(command["ns"], clock, side="right") - 1
  assert len(clock) > 5 and packets[0] >= 0
  q0, v0 = [recorded[k][reset_index : reset_index + 1].copy() for k in ("q", "v")]
  limits = np.stack([model.joint(f"robot/{name}").range for name in NAMES])
  q0 = np.clip(q0, limits[:, 0], limits[:, 1])
  v0[(q0 <= limits[:, 0]) & (v0 < 0) | (q0 >= limits[:, 1]) & (v0 > 0)] = 0
  q0[:, ROLL], v0[:, ROLL] = 0, 0

  def tensor(x):
    return torch.as_tensor(x, device=device, dtype=torch.float32)

  q, v, ff = [command[name].copy() for name in ("q", "v", "ff")]
  q[:, ROLL], v[:, ROLL], ff[:, ROLL] = 0, 0, 0
  targets = [tensor(value) for value in (q, v, ff)]
  sim.reset(rows)
  scene.reset(rows)
  robot.write_joint_state_to_sim(tensor(q0), tensor(v0), joint_ids, rows)
  scene.write_data_to_sim(rows)
  sim.forward()
  trace = torch.empty((len(clock), 2, len(NAMES)), device=device)
  setters = (
    robot.set_joint_position_target,
    robot.set_joint_velocity_target,
    robot.set_joint_effort_target,
  )
  packet = -1
  started = time.monotonic()
  for i, source_packet in enumerate(packets):
    trace[i, 0] = robot.data.joint_pos[0, joint_ids]
    trace[i, 1] = robot.data.joint_vel[0, joint_ids]
    if i + 1 == len(clock):
      break
    if source_packet != packet:
      packet = source_packet
      for setter, value in zip(setters, targets, strict=True):
        setter(value[packet : packet + 1], joint_ids)
    sim.run_actuator_stage(scene.write_data_to_sim)
    if i == 0:
      for actuator in actuator_objects:
        actuator.seed_history(sim.data.ctrl[:, actuator.global_ctrl_ids], rows)
    sim.step()
    sim.run_actuator_stage(scene.update, dt)
  measured = trace.cpu().numpy()
  if not np.isfinite(measured).all():
    raise RuntimeError("Nonfinite physical feedback during delay replay")
  sim_ns = {"ns": clock, "q": measured[:, 0], "v": measured[:, 1]}
  return sim_ns, {
    "wall_s": time.monotonic() - started,
    "physics_timestep_ns": dt_ns,
    "nominal_control_period_ns": CONTROL_NS,
    "native_delays_s": loaded,
    "initial_header_ns": t0,
    "initial_q": measured[0, 0].tolist(),
    "initial_v": measured[0, 1].tolist(),
    "recorded_init_projection_max_rad": float(
      np.abs(measured[0, 0] - recorded["q"][reset_index]).max()
    ),
    "used_command_count": len(np.unique(packets[:-1])),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("bag", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--delays", type=int, nargs="+", default=[0, 5, 10, 15, 20])
  parser.add_argument("--duration", type=float)
  args = parser.parse_args()
  streams = read_recording(args.bag)
  args.out.mkdir(parents=True, exist_ok=False)
  cmd, state, ik = [
    streams[topic] for topic in ("/body_cmd", "/body_state", "/ik_joint_cmd")
  ]
  goals = streams["/target_pose"]["ns"]
  intervals = [int(goals[0]), int(goals[-1])]
  metrics = {
    "bag_files": {
      p.name: hashlib.sha256(p.read_bytes()).hexdigest()
      for p in sorted(args.bag.glob("*.db3"))
    },
    "joint_names": NAMES,
    "evaluation_interval_ns": intervals,
    "timing": {
      topic: {
        "count": len(value["ns"]),
        "header_interval_ms_p01_p50_p99": np.percentile(
          np.diff(value["ns"]) / 1e6, [1, 50, 99]
        ).tolist(),
        "max_header_gap_ms": float(np.diff(value["ns"]).max() / 1e6),
        "first_header_ns": int(value["ns"][0]),
        "last_header_ns": int(value["ns"][-1]),
      }
      for topic, value in streams.items()
    },
    "real": {
      name: {
        label: fit_joint_delay(a, b, axes, intervals) for label, axes in AXES.items()
      }
      for name, a, b in (
        ("cmd_to_state", cmd, state),
        ("ik_to_cmd", ik, cmd),
        ("ik_to_state", ik, state),
      )
    },
    "sim": {},
  }
  path = args.out / "metrics.json"
  path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
  for delay_ms in args.delays:
    print(f"Replaying body_cmd with {delay_ms} ms native delay", flush=True)
    trace, config = replay(cmd, state, delay_ms, args.device, args.duration)
    metrics["sim"][str(delay_ms)] = {
      "model": config,
      "cmd_to_state": {
        label: fit_joint_delay(cmd, trace, axes, intervals)
        for label, axes in AXES.items()
      },
      "sim_minus_real_rmse": compare_feedback(state, trace, intervals),
    }
    with (args.out / f"delay_{delay_ms:02d}.npz").open("xb") as fout:
      np.savez_compressed(fout, **trace, joint_names=NAMES)
    path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics["sim"][str(delay_ms)]["cmd_to_state"]["arms"]), flush=True)


if __name__ == "__main__":
  main()
