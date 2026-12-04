"""Replay a recording through independently built ROS nodes on a localhost test domain."""

import argparse
import json
import os
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rclpy
from analytic_ik_service.msg import TeacherIkResult
from geometry_msgs.msg import PoseArray
from morphi_msgs.msg import FsmState
from mpc_controller.msg import TeacherAcceleration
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
from mjlab.tasks.mz2603_distillation.native import NativeController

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


def read_messages(path):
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
      result.append((int(timestamp), deserialize_message(raw, PoseArray)))
  return result


def replay_ros(args, source, messages):
  """Both ROS modes see identical recorded messages and /clock decisions."""
  outputs = {"ik": {}, "ik_result": {}, "mpc": {}, "command": {}}
  duplicates = {"mpc": 0, "command": 0}

  def store(name, message):
    stamp = stamp_ns(message) - source.origin_ns
    if name in duplicates and stamp in outputs[name]:
      duplicates[name] += 1
      return
    outputs[name][stamp] = message

  rclpy.init()
  node = rclpy.create_node("mz2603_replay_driver")
  try:
    clock_pub = node.create_publisher(
      Clock, "/clock", QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    )
    pose = node.create_publisher(PoseArray, "/target_pose", 20)
    state = node.create_publisher(JointState, "/body_state", 20)
    fsm = node.create_publisher(FsmState, "/fsm_state", 20)
    for name, kind, topic in (
      ("ik", JointTrajectory, "/teacher/ik_joint_trajectory_cmd"),
      ("ik_result", TeacherIkResult, "/teacher/ik_result"),
      ("mpc", TeacherAcceleration, "/teacher/acceleration"),
      ("command", JointState, "/body_cmd"),
    ):
      node.create_subscription(
        kind, topic, lambda message, key=name: store(key, message), 30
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

      def spin_until(until):
        while (remaining := until - time.monotonic()) > 0:
          for label, process in names:
            if process.poll() is not None:
              raise RuntimeError(
                f"ROS {label} exited {process.returncode}; see {label}.log"
              )
          rclpy.spin_once(node, timeout_sec=min(remaining, 0.003))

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
      now_wall = time.monotonic()
      for tick in range(source.steps):
        now_ns = source.origin_ns + tick * CONTROL_NS
        publish_clock(now_ns)
        while cursor < len(messages) and messages[cursor][0] <= now_ns:
          message = messages[cursor][1]
          (state if isinstance(message, JointState) else pose).publish(message)
          cursor += 1
        now_wall = max(now_wall + CONTROL_NS / NS_PER_SEC, time.monotonic())
        spin_until(now_wall)
      spin_until(time.monotonic() + 0.12)
    return outputs, duplicates
  finally:
    node.destroy_node()
    rclpy.shutdown()


def compare_ros(source, messages, outputs, duplicates):
  matched = {"ik": [], "mpc": [], "command": []}
  baseline = {"ik": [], "mpc": [], "command": []}
  ik_stamp_errors = status_mismatch = 0
  feedback = [
    (arrival - source.origin_ns, msg)
    for arrival, msg in messages
    if isinstance(msg, JointState)
  ]
  arrivals = np.array([item[0] for item in feedback], dtype=np.int64)
  with NativeController(
    TEACHER_LIBRARY, IK_CONFIG, CONTROLLER_CONFIG, URDF, reference_only=True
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
        pose = outputs["ik"].get(event.stamp_ns)
        if pose is not None:
          matched["ik"].append(extract(pose.points[0], pose.joint_names, "positions"))
          baseline["ik"].append(event.position)
      if (mpc := outputs["mpc"].get(now)) is not None:
        matched["mpc"].append(extract(mpc, mpc.joint_names, "acceleration"))
        baseline["mpc"].append(tick.acceleration)
        status_mismatch += int(
          np.count_nonzero(extract(mpc, mpc.joint_names, "status") != tick.status)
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
    "status_axis_frame_mismatches": status_mismatch,
    "playback_delay_ms": distribution(np.asarray(timings) / 1e6),
    "native_target_events": len(source.stamp_ns),
    "native_control_ticks": source.steps,
  }
  for key in ("ik", "mpc"):
    if matched[key]:
      metrics[key] = compare(matched[key], baseline[key])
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
  messages = read_messages(args.bag)
  outputs, duplicates = replay_ros(args, source, messages)
  summary = compare_ros(source, messages, outputs, duplicates)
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
