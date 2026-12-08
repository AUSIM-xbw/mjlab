"""Replay the recorded inputs through the independently built production ROS nodes."""

import argparse
import csv
import json
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from morphi_msgs.msg import FsmState
from mz2603_teacher_acceptance import ASSET_URDF, CONFIG, NATIVE
from mz2603_teacher_delay import NAMES, ROLL, read_recording
from mz2603_teacher_transport_parity import inject_edge_cases
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory

from mjlab.tasks.mz2603_distillation.commands import CONTROL_NS, JOINT_NAMES, PoseEvent
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.native import NativeController


def stamp(field, ns):
  field.sec, field.nanosec = divmod(int(ns), 10**9)


def packet_state(ns, q, v):
  msg = JointState(name=NAMES, position=q.tolist(), velocity=v.tolist())
  stamp(msg.header.stamp, ns)
  return msg


def packet_pose(ns, poses):
  msg = PoseArray()
  msg.header.frame_id = "base_link"
  stamp(msg.header.stamp, ns)
  for row in poses:
    item = Pose()
    item.position.x, item.position.y, item.position.z = map(float, row[:3])
    item.orientation.x, item.orientation.y, item.orientation.z, item.orientation.w = (
      map(float, row[3:])
    )
    msg.poses.append(item)
  return msg


def stop(process):
  if process.poll() is None:
    process.terminate()
    try:
      process.wait(timeout=5)
    except subprocess.TimeoutExpired:
      process.kill()
      process.wait(timeout=5)


def launch(stack, out, name, program):
  with (out / f"{name}.log").open("wb") as stream:
    proc = subprocess.Popen(program, cwd=out, stdout=stream, stderr=subprocess.STDOUT)
  stack.callback(stop, proc)
  return proc


def stats(rows):
  if not rows:
    return {"rows": 0}
  delta = np.asarray(rows)
  delta = delta[np.isfinite(delta)]
  if not len(delta):
    return {"rows": len(rows), "finite_elements": 0}
  return {
    "rows": len(rows),
    "finite_elements": len(delta),
    "rmse": float(np.sqrt(np.mean(np.square(delta)))),
    "max_abs": float(np.max(np.abs(delta))),
  }


def ros_replay(args, episode, feedback, clocks):
  outputs = {"ik": {}, "cmd": {}, "last_cmd": {}}
  counts = {"ik": 0, "cmd": 0}
  target_arrivals = []
  body_arrivals = feedback["received"] - episode.origin_ns
  origin = episode.origin_ns

  def subscribe(kind, msg, names, values):
    counts[kind] += 1
    header = msg.header.stamp
    ns = header.sec * 10**9 + header.nanosec - origin
    index = {name: i for i, name in enumerate(names)}
    if not set(JOINT_NAMES) <= index.keys():
      return
    for_frame = np.array([index[n] for n in JOINT_NAMES])
    output = np.asarray(values)
    outputs[kind].setdefault(ns, output[..., for_frame])
    if kind == "cmd":
      outputs["last_cmd"][ns] = output[..., for_frame]

  with ExitStack() as stack:
    ik_node = launch(
      stack,
      args.out,
      "ik",
      [
        args.ik_node,
        "--cfg-dir",
        str(CONFIG),
        "--ros-args",
        "-p",
        "use_sim_time:=true",
      ],
    )
    mpc = launch(
      stack,
      args.out,
      "mpc",
      [
        args.mpc_node,
        "--ros-args",
        "--params-file",
        str(CONFIG / "controller.yaml"),
        "-p",
        "use_sim_time:=true",
        "-p",
        f"urdf_path:={ASSET_URDF}",
        "-p",
        "shared_trajectory.parallelism:=1",
        "-p",
        f"trajectory_mpc.teleop.reference_trace.path:={args.out / 'mpc_reference.csv'}",
        "-p",
        "trajectory_mpc.teleop.reference_trace.max_rows:=100000",
      ],
    )
    rclpy.init()
    stack.callback(rclpy.shutdown)
    node = rclpy.create_node("teacher_200hz_validation")
    stack.callback(node.destroy_node)
    qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.BEST_EFFORT)
    clock = node.create_publisher(Clock, "/clock", qos)
    body = node.create_publisher(JointState, "/body_state", 10)
    target = node.create_publisher(PoseArray, "/target_pose", 10)
    fsm = node.create_publisher(FsmState, "/fsm_state", 10)
    node.create_subscription(
      JointTrajectory,
      "/ik_joint_trajectory_cmd",
      lambda msg: (
        subscribe("ik", msg, msg.joint_names, msg.points[0].positions)
        if msg.points
        else None
      ),
      qos,
    )
    node.create_subscription(
      JointState,
      "/body_cmd",
      lambda msg: subscribe(
        "cmd", msg, msg.name, (msg.position, msg.velocity, msg.effort)
      ),
      qos,
    )

    def spin(seconds):
      until = monotonic() + seconds
      while (left := until - monotonic()) > 0:
        for name, process in (("IK", ik_node), ("MPC", mpc)):
          if process.poll() is not None:
            raise RuntimeError(f"{name} exited {process.returncode}, see its node log")
        rclpy.spin_once(node, timeout_sec=min(0.001, left))

    def publish_clock(ns):
      msg = Clock()
      stamp(msg.clock, ns)
      clock.publish(msg)

    # Allow the unmodified production node to finish its normal boot wait.
    first = origin - CONTROL_NS
    k = int(np.searchsorted(body_arrivals, -CONTROL_NS, side="right")) - 1
    if k < 0:
      raise ValueError("Need a feedback packet before the first control tick")
    initial = packet_state(feedback["ns"][k], feedback["q"][k], feedback["v"][k])
    fsm_msg = FsmState(state="TELEOP", state_code=FsmState.STATE_TELEOP)
    stamp(fsm_msg.header.stamp, first)
    for _ in range(225):
      publish_clock(first)
      spin(0.1)
    if target.get_subscription_count() != 1 or body.get_subscription_count() != 2:
      raise RuntimeError(
        "Expected exactly one IK and one MPC on the local replay domain"
      )
    for _ in range(4):
      body.publish(initial)
      spin(0.025)
    fsm.publish(fsm_msg)
    spin(0.01)
    outputs["cmd"].clear()
    outputs["last_cmd"].clear()
    outputs["ik"].clear()
    counts.update(ik=0, cmd=0)
    buffer = episode.buffer()
    for now in clocks:
      j = int(np.searchsorted(body_arrivals, now, side="right")) - 1
      msg = packet_state(feedback["ns"][j], feedback["q"][j], feedback["v"][j])
      if not args.ordered:
        publish_clock(origin + now)
      body.publish(msg)
      spin(0.0015)
      for event in buffer.advance(int(now)):
        target.publish(packet_pose(origin + event.stamp_ns, event.pose))
        target_arrivals.append(monotonic())
        if args.ordered:
          deadline = monotonic() + 0.012
          while event.stamp_ns not in outputs["ik"] and monotonic() < deadline:
            spin(0.0003)
        else:
          spin(0.0004)
      if args.ordered:
        spin(0.0006)
        publish_clock(origin + now)
        deadline = monotonic() + 0.015
        while now not in outputs["cmd"] and monotonic() < deadline:
          spin(0.0003)
        # Hold the replay clock until the periodic publisher has a full turn.
        spin(CONTROL_NS / 1e9)
      else:
        spin(args.pace_ms / 1000 - 0.0015)
    spin(0.025)
  return outputs, counts, np.diff(target_arrivals) * 1000


def compare(args, episode, feedback, clocks, outputs):
  arrivals = feedback["received"] - episode.origin_ns
  config = CONFIG / "controller.yaml"
  commands, last_commands, solutions = [], [], []
  replay_cmd, replay_ik = [], []
  core_frames = {}
  admitted = 0
  with NativeController(
    NATIVE / "libmz2603_distillation_native.so",
    CONFIG / "analytic_ik_service_node.yaml",
    config,
    ASSET_URDF,
    origin_ns=episode.origin_ns - CONTROL_NS,
    reference_only=True,
  ) as teacher:
    buffer = episode.buffer()
    start = int(np.searchsorted(arrivals, -CONTROL_NS, side="right")) - 1
    teacher.teacher_tick(
      0,
      feedback["q"][start],
      feedback["v"][start],
      feedback_stamp_ns=int(feedback["ns"][start] - episode.origin_ns + CONTROL_NS),
      feedback_available_ns=int(arrivals[start] + CONTROL_NS),
    )
    for now in clocks:
      j = int(np.searchsorted(arrivals, now, side="right")) - 1
      tick = teacher.teacher_tick(
        int(now + CONTROL_NS),
        feedback["q"][j],
        feedback["v"][j],
        tuple(
          PoseEvent(
            e.index, e.stamp_ns + CONTROL_NS, e.available_ns + CONTROL_NS, e.pose
          )
          for e in buffer.advance(int(now))
        ),
        feedback_stamp_ns=int(feedback["ns"][j] - episode.origin_ns + CONTROL_NS),
        feedback_available_ns=int(arrivals[j] + CONTROL_NS),
      )
      expected = np.stack((tick.position, tick.velocity, tick.effort))
      replay_cmd.append(expected)
      core_frames[int(now)] = tick
      if now in outputs["cmd"]:
        commands.append(outputs["cmd"][now] - expected)
      if now in outputs["last_cmd"]:
        last_commands.append(outputs["last_cmd"][now] - expected)
      for event in tick.ik_events:
        admitted += event.admitted
        at = event.stamp_ns - CONTROL_NS
        replay_ik.append((at, event.position))
        if at in outputs["ik"]:
          solutions.append(outputs["ik"][at] - event.position)
  np.savez_compressed(
    args.out / "command_comparison.npz",
    ros_cmd_stamp=np.array(list(outputs["cmd"])),
    ros_cmd=np.array(list(outputs["cmd"].values())),
    ros_latest_cmd_stamp=np.array(list(outputs["last_cmd"])),
    ros_latest_cmd=np.array(list(outputs["last_cmd"].values())),
    native_cmd_stamp=clocks,
    native_cmd=np.asarray(replay_cmd),
    ros_ik_stamp=np.array(list(outputs["ik"])),
    ros_ik=np.array(list(outputs["ik"].values())),
    native_ik_stamp=np.array([s for s, _ in replay_ik]),
    native_ik=np.array([q for _, q in replay_ik]),
  )
  solver = compare_reference_trace(args.out / "mpc_reference.csv", episode, core_frames)
  return {
    "native_decisions": len(clocks),
    "native_ik_admitted": admitted,
    "ik_q_rad": stats(solutions),
    "body_cmd": {
      name: stats([x[i] for x in commands])
      for i, name in enumerate(("position_rad", "velocity_rad_s", "effort_nm"))
    },
    "body_cmd_last_publication": {
      name: stats([x[i] for x in last_commands])
      for i, name in enumerate(("position_rad", "velocity_rad_s", "effort_nm"))
    },
    "mpc_trace": solver,
  }


def compare_reference_trace(path, episode, frames):
  if not path.exists():
    return {}
  axes = {n: i for i, n in enumerate(JOINT_NAMES)}
  differences = {
    k: [] for k in ("reference_q", "reference_v", "cmd_q", "cmd_v", "cmd_a")
  }
  matched, unique = set(), set()
  reference_time_misses = 0
  with path.open() as stream:
    for row in csv.DictReader(stream):
      name = row["joint"]
      if name not in axes:
        continue
      decision = int(row["playback_ns"]) + 25_000_000 - episode.origin_ns
      tick = frames.get(decision)
      if tick is None:
        continue
      axis = axes[name]
      ref = int(row["sample_ns"]) - episode.origin_ns + CONTROL_NS
      key = (decision, name, ref)
      unique.add(key)
      knots = tick.reference_stamp_ns[axis, : tick.reference_count[axis]]
      ids = np.flatnonzero(knots == ref)
      if not len(ids):
        reference_time_misses += 1
        continue
      matched.add(key)
      index = ids[0]
      for label, ros, native in (
        ("reference_q", "ref_q", tick.reference_position[axis, index]),
        ("reference_v", "ref_v", tick.reference_velocity[axis, index]),
        ("cmd_q", "cmd_q", tick.position[axis]),
        ("cmd_v", "cmd_v", tick.velocity[axis]),
        ("cmd_a", "cmd_a", tick.acceleration[axis]),
      ):
        differences[label].append(float(row[ros]) - native)
  return {
    "unique_decision_axis_knots": len(unique),
    "common_decision_axis_knots": len(matched),
    "rows_without_matching_native_knot": reference_time_misses,
    **{k: stats(v) for k, v in differences.items()},
  }


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("bag", type=Path)
  p.add_argument("--ik-node", type=Path, required=True)
  p.add_argument("--mpc-node", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--seconds", type=float, default=8)
  p.add_argument("--pace-ms", type=float, default=5)
  p.add_argument("--ordered", action="store_true")
  p.add_argument("--inject-edges", action="store_true")
  args = p.parse_args()
  if args.pace_ms <= 1.5:
    p.error("Pace must exceed 1.5 ms")
  args.out = args.out.resolve()
  args.out.mkdir(parents=True)
  args.ik_node = str(args.ik_node.resolve())
  args.mpc_node = str(args.mpc_node.resolve())
  os.environ.update(
    ROS_DOMAIN_ID=str(190 + os.getpid() % 31),
    ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
  )
  os.environ.pop("ROS_STATIC_PEERS", None)
  ep = read_episode(args.bag)
  injected = {}
  if args.inject_edges:
    ep, injected = inject_edge_cases(ep)
  feedback = read_recording(args.bag)["/body_state"]
  feedback["q"][:, ROLL] = feedback["v"][:, ROLL] = 0
  clocks = np.arange(0, round(args.seconds * 1e9), CONTROL_NS, dtype=np.int64)
  received, counts, pose_intervals = ros_replay(args, ep, feedback, clocks)
  summary = compare(args, ep, feedback, clocks, received)
  summary.update(
    mode="ordered" if args.ordered else "paced",
    injected_source_indices=injected,
    ros_messages=counts,
    ros_unique_stamped_messages={k: len(v) for k, v in received.items()},
    wall_pose_interval_ms=stats([pose_intervals.tolist()]),
  )
  (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
  main()
