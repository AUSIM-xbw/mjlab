"""Replay a recording through independently built ROS nodes on a localhost test domain."""

import argparse
import gc
import json
import os
import subprocess
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rclpy
from analytic_ik_service.msg import TeacherIkResult
from geometry_msgs.msg import PoseArray
from morphi_msgs.msg import FsmState
from mz2603_collect import ASSET_URDF as URDF
from mz2603_collect import CONTROLLER_CONFIG, IK_CONFIG, TEACHER_LIBRARY, digest
from mz2603_validate_pipeline import compare, distribution, stamp_ns
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.tasks.mz2603_distillation.commands import (
  CONTROL_NS,
  JOINT_NAMES,
)
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.native import NativeController, Status

NS_PER_SEC = 1_000_000_000


def set_stamp(field, timestamp):
  field.sec, field.nanosec = divmod(int(timestamp), NS_PER_SEC)


def extract(msg, names, field):
  indices = {name: i for i, name in enumerate(names)}
  values = getattr(msg, field)
  return np.array([values[indices[name]] for name in JOINT_NAMES])


def terminate(process):
  if process.poll() is None:
    process.terminate()
    try:
      process.wait(timeout=5)
    except subprocess.TimeoutExpired:
      process.kill()
      process.wait(timeout=5)


def launch(stack, directory, binary, name, flags):
  log = stack.enter_context((directory / (name + ".log")).open("w"))
  process = subprocess.Popen(
    [str(binary), *flags],
    cwd=directory,
    stdout=log,
    stderr=subprocess.STDOUT,
  )
  stack.callback(terminate, process)
  return name, process


def read_messages(path, skipped_initial_targets=0):
  reader = SequentialReader()
  reader.open(
    StorageOptions(uri=str(path), storage_id="mcap"), ConverterOptions("", "")
  )
  result = []
  while reader.has_next():
    topic, raw, timestamp = reader.read_next()
    if topic == "/body_state":
      message = deserialize_message(raw, JointState)
      positions, velocities = list(message.position), list(message.velocity)
      roll = list(message.name).index("Waist3_Joint")
      positions[roll], velocities[roll] = 0.0, 0.0
      message.position, message.velocity = positions, velocities
      result.append((int(timestamp), message))
    elif topic == "/target_pose":
      if skipped_initial_targets:
        skipped_initial_targets -= 1
        continue
      result.append((int(timestamp), deserialize_message(raw, PoseArray)))
  return result


def replay_ros(args, source, messages):
  """Both ROS modes see identical recorded messages and /clock decisions."""
  outputs = {"ik": {}, "ik_result": {}, "mpc": {}, "command": {}}
  duplicates = {"mpc": 0, "command": 0}
  target_publish_times = []
  published_mpc_status = Counter()

  def store(name, message):
    stamp = stamp_ns(message) - source.origin_ns
    if name == "mpc":
      statuses = extract(message, message.joint_names, "status")
      published_mpc_status.update(Status(int(status)).name for status in statuses)
    if name in duplicates and stamp in outputs[name]:
      duplicates[name] += 1
      return
    outputs[name][stamp] = message

  rclpy.init()
  node = rclpy.create_node("mz2603_replay_driver")
  gc_enabled = gc.isenabled()
  # Keep the driver from introducing wall-clock gaps while retaining ROS messages.
  gc.collect()
  gc.disable()
  try:
    clock_pub = node.create_publisher(
      Clock, "/clock", QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    )
    pose = node.create_publisher(PoseArray, "/target_pose", 20)
    state = node.create_publisher(JointState, "/body_state", 20)
    fsm = node.create_publisher(FsmState, "/fsm_state", 20)

    def publish_pose(message):
      target_publish_times.append(time.monotonic_ns())
      pose.publish(message)

    topics = [
      ("ik", JointTrajectory, "/teacher/ik_joint_trajectory_cmd"),
      ("ik_result", TeacherIkResult, "/teacher/ik_result"),
    ]
    if args.mpc_node:
      from mpc_controller.msg import TeacherAcceleration

      topics.extend(
        [
          ("mpc", TeacherAcceleration, "/teacher/acceleration"),
          ("command", JointState, "/body_cmd"),
        ]
      )
    for name, kind, topic in topics:
      node.create_subscription(
        kind,
        topic,
        lambda message, key=name: store(key, message),
        QoSProfile(depth=30, reliability=ReliabilityPolicy.BEST_EFFORT),
      )
    with ExitStack() as stack:
      names = [
        launch(
          stack,
          args.out,
          args.ik_node,
          "ik",
          [
            "--cfg-dir",
            str(IK_CONFIG.parent),
            "--ros-args",
            "-p",
            "distillation.mode:=teacher",
            "-p",
            "use_sim_time:=true",
          ],
        ),
      ]
      if args.mpc_node:
        flags = [
          "--ros-args",
          "--params-file",
          str(CONTROLLER_CONFIG),
          "-p",
          "use_sim_time:=true",
          "-p",
          f"urdf_path:={URDF}",
          "-p",
          f"shared_trajectory.parallelism:={args.parallelism}",
        ]
        names.extend(
          [
            launch(
              stack,
              args.out,
              args.mpc_node,
              "mpc",
              [*flags, "-p", "distillation.mode:=teacher", "-r", "__node:=mpc_teacher"],
            ),
            launch(
              stack,
              args.out,
              args.mpc_node,
              "body",
              [
                *flags,
                "-r",
                "__node:=mpc_body",
                "-r",
                "/ik_joint_trajectory_cmd:=/teacher/ik_joint_trajectory_cmd",
              ],
            ),
          ]
        )

      def spin_until(until, ready=lambda: False):
        while (remaining := until - time.monotonic()) > 0:
          for label, process in names:
            if process.poll() is not None:
              raise RuntimeError(
                f"ROS {label} exited {process.returncode}; see {label}.log"
              )
          rclpy.spin_once(node, timeout_sec=min(remaining, 0.003))
          if ready():
            return

      def publish_clock(timestamp):
        message = Clock()
        set_stamp(message.clock, timestamp)
        clock_pub.publish(message)

      # Begin the ROS clock just before the first source stamp. The controller's
      # FSM source switch must precede the first recorded target.
      first = int(source.stamp_ns.min()) + source.origin_ns - CONTROL_NS
      deadline = time.monotonic() + 8
      expected_mpc = 2 if args.mpc_node else 0
      while (
        pose.get_subscription_count() < 1
        or state.get_subscription_count() < 1 + expected_mpc
        or fsm.get_subscription_count() < expected_mpc
        or any(node.count_publishers(topic) == 0 for _, _, topic in topics)
      ):
        if time.monotonic() >= deadline:
          raise RuntimeError("ROS nodes did not discover all replay topics")
        publish_clock(first)
        spin_until(time.monotonic() + 0.05)
      command = FsmState()
      command.state_code = FsmState.STATE_TELEOP
      command.state = "TELEOP"
      set_stamp(command.header.stamp, first)
      for _ in range(4):
        publish_clock(first)
        fsm.publish(command)
        spin_until(time.monotonic() + 0.012)

      cursor = 0
      latest_feedback = None
      if args.lockstep:
        initial = [
          (arrival, message)
          for arrival, message in messages
          if arrival < source.origin_ns and isinstance(message, JointState)
        ]
        if initial:
          stamp, latest_feedback = initial[-1]
          publish_clock(max(first, stamp))
          state.publish(latest_feedback)
          spin_until(time.monotonic() + 0.020)
      now_wall = time.monotonic()
      for tick in range(source.steps):
        now_ns = source.origin_ns + tick * CONTROL_NS
        pending = []
        while cursor < len(messages) and messages[cursor][0] <= now_ns:
          pending.append(messages[cursor][1])
          cursor += 1
        if args.lockstep:
          for message in pending:
            if isinstance(message, JointState):
              latest_feedback = message
          if latest_feedback is not None:
            state.publish(latest_feedback)
            spin_until(time.monotonic() + (0.005 if tick == 0 else 0.001))
          for message in pending:
            if isinstance(message, PoseArray):
              key = stamp_ns(message) - source.origin_ns
              publish_pose(message)
              spin_until(
                time.monotonic() + 0.015, lambda key=key: key in outputs["ik_result"]
              )
          publish_clock(now_ns)
          if expected_mpc:
            key = now_ns - source.origin_ns
            spin_until(
              time.monotonic() + 0.011,
              lambda key=key: key in outputs["mpc"] and key in outputs["command"],
            )
          continue
        publish_clock(now_ns)
        for message in pending:
          if isinstance(message, JointState):
            state.publish(message)
          else:
            publish_pose(message)
        now_wall = max(now_wall + CONTROL_NS / NS_PER_SEC, time.monotonic())
        spin_until(now_wall)
      spin_until(time.monotonic() + 0.12)
    timing = {
      "target_publish_wall_interval_ms": distribution(
        np.diff(target_publish_times) / 1e6
      ),
      "ros_all_published_mpc_status_axis_frames": dict(published_mpc_status),
    }
    return outputs, duplicates, timing
  finally:
    if gc_enabled:
      gc.enable()
    node.destroy_node()
    rclpy.shutdown()


def compare_ros(source, messages, outputs, duplicates):
  matched = {"ik": [], "mpc": [], "command": []}
  baseline = {"ik": [], "mpc": [], "command": []}
  ik_stamp_errors = status_mismatch = feedback_mismatch = 0
  ros_status = Counter()
  mpc_start_ros = defaultdict(list)
  mpc_start_native = defaultdict(list)
  ik_disagreements = []
  first_ik_delta = None
  feedback = [
    (arrival - source.origin_ns, msg)
    for arrival, msg in messages
    if isinstance(msg, JointState)
  ]
  arrivals = np.array([item[0] for item in feedback], dtype=np.int64)
  with NativeController(
    TEACHER_LIBRARY,
    IK_CONFIG,
    CONTROLLER_CONFIG,
    URDF,
    origin_ns=source.origin_ns,
    reference_only=True,
  ) as teacher:
    buffer = source.buffer()
    for index in range(source.steps):
      now = index * CONTROL_NS
      k = int(np.searchsorted(arrivals, now, side="right")) - 1
      arrived, state = feedback[k]
      indices = [list(state.name).index(name) for name in PUBLIC_JOINT_NAMES]
      tick = teacher.teacher_tick(
        now,
        np.asarray(state.position)[indices],
        np.asarray(state.velocity)[indices],
        buffer.advance(now),
        feedback_stamp_ns=stamp_ns(state) - source.origin_ns,
        feedback_available_ns=arrived,
      )
      for event in tick.ik_events:
        status = outputs["ik_result"].get(event.stamp_ns)
        if status is None or status.success != (event.result in (1, 2)):
          ik_disagreements.append(
            {
              "id": event.event_id,
              "ros": "no_result" if status is None else status.reason or "success",
              "native": event.reason or "success",
            }
          )
        pose = outputs["ik"].get(event.stamp_ns)
        if pose is not None:
          q_ros = extract(pose.points[0], pose.joint_names, "positions")
          if first_ik_delta is None:
            difference = np.abs(q_ros - event.position)
            if np.any(difference > 1e-6):
              first_ik_delta = {
                "id": event.event_id,
                "max_abs_rad": float(np.nanmax(difference)),
              }
          matched["ik"].append(q_ros)
          baseline["ik"].append(event.position)
      if (mpc := outputs["mpc"].get(now)) is not None:
        matched["mpc"].append(extract(mpc, mpc.joint_names, "acceleration"))
        baseline["mpc"].append(tick.acceleration)
        status = extract(mpc, mpc.joint_names, "status")
        status_mismatch += int(np.count_nonzero(status != tick.status))
        ros_status.update(Status(int(value)).name for value in status)
        for field in ("position_start", "velocity_start", "previous_acceleration"):
          mpc_start_ros[field].append(extract(mpc, mpc.joint_names, field))
          mpc_start_native[field].append(getattr(tick, field))
        ros_stamps = {
          name: stamp.sec * NS_PER_SEC + stamp.nanosec - source.origin_ns
          for name, stamp in zip(mpc.joint_names, mpc.feedback_stamp, strict=True)
        }
        feedback_mismatch += np.count_nonzero(
          np.array([ros_stamps[name] for name in JOINT_NAMES]) != tick.feedback_stamp_ns
        )
      if (cmd := outputs["command"].get(now)) is not None and set(JOINT_NAMES) <= set(
        cmd.name
      ):
        matched["command"].append(
          np.stack(
            [extract(cmd, cmd.name, key) for key in ("position", "velocity", "effort")],
            axis=-1,
          )
        )
        baseline["command"].append(
          np.stack([tick.position, tick.velocity, tick.effort], axis=-1)
        )
    ik_stamp_errors = sum(
      msg.success
      and stamp_ns(msg)
      != msg.trajectory_stamp.sec * NS_PER_SEC + msg.trajectory_stamp.nanosec
      for msg in outputs["ik_result"].values()
    )
  timings = [
    key + source.origin_ns - int(msg.reference_time_ns[0])
    for key, msg in outputs["mpc"].items()
    if len(msg.reference_time_ns)
  ]
  metrics = {
    "samples_on_exact_clock": {key: len(values) for key, values in matched.items()},
    "ros_messages_unique_stamp": {key: len(value) for key, value in outputs.items()},
    "ros_repeated_control_stamps": duplicates,
    "ik_trajectory_stamp_errors": ik_stamp_errors,
    "ik_result_disagreements": ik_disagreements,
    "first_ik_delta_over_1e_6_rad": first_ik_delta,
    "status_axis_frame_mismatches": status_mismatch,
    "feedback_stamp_axis_frame_mismatches": int(feedback_mismatch),
    "ros_status_axis_frames": dict(ros_status),
    "playback_delay_ms": distribution(np.asarray(timings) / 1e6),
    "native_target_events": len(source.stamp_ns),
    "native_control_ticks": source.steps,
  }
  for key in ("ik", "mpc"):
    if matched[key]:
      metrics[key] = compare(matched[key], baseline[key])
  metrics["mpc_integration_start"] = {
    key: compare(value, mpc_start_native[key]) for key, value in mpc_start_ros.items()
  }
  if matched["command"]:
    actual, expected = np.asarray(matched["command"]), np.asarray(baseline["command"])
    metrics["command"] = {
      key: compare(actual[..., i], expected[..., i])
      for i, key in enumerate(("position", "velocity", "effort"))
    }
  return metrics


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("bag", type=Path)
  parser.add_argument("--ik-node", type=Path, required=True)
  parser.add_argument("--mpc-node", type=Path)
  parser.add_argument("--parallelism", type=int, default=1)
  parser.add_argument(
    "--lockstep",
    action="store_true",
    help="Wait for ROS outputs at each replay clock decision",
  )
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out = args.out.resolve()
  args.ik_node = args.ik_node.resolve()
  if args.mpc_node:
    args.mpc_node = args.mpc_node.resolve()
  args.out.mkdir(parents=True, exist_ok=False)
  os.environ.update(
    ROS_DOMAIN_ID=str(100 + os.getpid() % 90),
    ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
    RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
  )
  os.environ.pop("ROS_STATIC_PEERS", None)
  source = read_episode(args.bag)
  messages = read_messages(args.bag, source.skipped_initial_targets)
  outputs, duplicates, timing = replay_ros(args, source, messages)
  summary = compare_ros(source, messages, outputs, duplicates)
  summary["replay_mode"] = "lockstep" if args.lockstep else "paced"
  summary.update(timing)
  summary["ros_parallelism"] = args.parallelism
  summary["ik_binary_sha256"] = digest(args.ik_node)
  if args.mpc_node:
    summary["mpc_binary_sha256"] = digest(args.mpc_node)
  (args.out / "metrics.json").write_text(
    json.dumps(summary, indent=2, allow_nan=False) + "\n"
  )
  print(
    {
      key: summary[key]
      for key in ("samples_on_exact_clock", "ik_trajectory_stamp_errors")
    }
  )


if __name__ == "__main__":
  main()
