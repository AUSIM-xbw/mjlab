"""Measure MZ2603 replay parity and closed-loop errors on local recordings."""

import argparse
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from mz2603_collect import ASSET_URDF as URDF
from mz2603_collect import (
  CONTROLLER_CONFIG,
  EXECUTOR_LIBRARY,
  IK_CONFIG,
  SCENE,
  TEACHER_LIBRARY,
  digest,
)
from mz2603_data_quality import angle_deg, position_mm, read_joint_limits
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation, Slerp

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.tasks.mz2603_distillation.commands import (
  AXES,
  CONTROL_NS,
  HORIZON_NS,
  JOINT_NAMES,
  PLAYBACK_NS,
)
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import NativeController, Status
from mjlab.tasks.mz2603_distillation.pipeline import ControllerPipeline

plt.switch_backend("Agg")


def stamp_ns(msg):
  return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def read_feedback(path, origin_ns):
  """Latest strictly causal feedback sample, indexed by recorder receipt clock."""
  store = get_typestore(Stores.ROS2_HUMBLE)
  samples = []
  with Reader(path) as reader:
    connections = [c for c in reader.connections if c.topic == "/body_state"]
    for connection, arrival, raw in reader.messages(connections=connections):
      msg: Any = store.deserialize_cdr(raw, connection.msgtype)
      indices = [list(msg.name).index(name) for name in PUBLIC_JOINT_NAMES]
      samples.append(
        (
          arrival - origin_ns,
          stamp_ns(msg) - origin_ns,
          msg.position[indices],
          msg.velocity[indices],
        )
      )
  if not samples:
    raise ValueError("Validation needs recorded body_state")
  return tuple(np.stack(values) for values in zip(*samples, strict=True))


def distribution(values):
  values = np.asarray(values)
  values = values[np.isfinite(values)]
  if not len(values):
    return {"count": 0}
  return {
    "count": len(values),
    "rmse": float(np.sqrt(np.mean(np.square(values)))),
    "p95_abs": float(np.quantile(np.abs(values), 0.95)),
    "max_abs": float(np.max(np.abs(values))),
  }


def compare(actual, expected, channels=JOINT_NAMES, axis=1):
  actual, expected = np.asarray(actual), np.asarray(expected)
  delta = actual - expected
  if not np.issubdtype(delta.dtype, np.floating):
    delta = delta.astype(np.float64)
  different_masks = np.count_nonzero(np.isfinite(actual) != np.isfinite(expected))
  by_axis = np.moveaxis(delta, axis, 0)
  return distribution(delta) | {
    "different_finite_masks": int(different_masks),
    "per_channel": {
      name: distribution(values) for name, values in zip(channels, by_axis, strict=True)
    },
  }


def replay_native(source, out):
  episode = read_episode(source)
  arrivals, stamps, positions, velocities = read_feedback(source, episode.origin_ns)
  clock = np.arange(episode.steps) * CONTROL_NS
  indices = np.searchsorted(arrivals, clock, side="right") - 1
  if np.any(indices < 0):
    raise ValueError("Recorded feedback must precede the first decision")
  args = TEACHER_LIBRARY, IK_CONFIG, CONTROLLER_CONFIG, URDF
  primary_axes = [JOINT_NAMES.index(name) for name in ("Larm7_Joint", "Rarm7_Joint")]
  split = defaultdict(list)
  baseline = defaultdict(list)
  ik_split, ik_baseline, statuses = [], [], Counter()
  sync = defaultdict(list)
  last = None
  perturbed = 0
  with (
    NativeController(
      *args, origin_ns=episode.origin_ns, reference_only=True
    ) as original,
    NativeController(*args, origin_ns=episode.origin_ns) as teacher,
    NativeController(*args, origin_ns=episode.origin_ns) as disturbed,
    NativeAccelerationExecutor(EXECUTOR_LIBRARY, CONTROLLER_CONFIG, URDF) as executor,
  ):
    reference_events = episode.buffer()
    disturbed_events = episode.buffer()
    pipeline = ControllerPipeline(teacher, executor, episode.buffer())
    for now, index in zip(clock.tolist(), indices, strict=True):
      q, v = positions[index], velocities[index]
      feedback_stamp = int(stamps[index])
      feedback_available = int(arrivals[index])
      feedback = dict(
        feedback_stamp_ns=feedback_stamp, feedback_available_ns=feedback_available
      )
      ref = original.teacher_tick(now, q, v, reference_events.advance(now), **feedback)
      receipt, trace, ik = pipeline.step(
        now,
        q,
        v,
        feedback_stamp_ns=feedback_stamp,
        feedback_available_ns=feedback_available,
      )
      if not ref.command_valid:
        raise RuntimeError(f"Original streaming command is invalid at {now} ns")
      for key in (
        "acceleration",
        "reference_time_ns",
        "reference_count",
        "reference_stamp_ns",
        "reference_position",
        "reference_velocity",
        "status",
      ):
        split[key].append(trace[key])
        baseline[key].append(getattr(ref, key))
      for key in ("position", "velocity", "effort", "endpoint_ns"):
        split[key].append(getattr(receipt, key))
        baseline[key].append(getattr(ref, key))
      ik_split.extend(ik)
      ik_baseline.extend(ref.ik_events)
      statuses.update(Status(int(s)).name for s in trace["status"])

      tick = disturbed.teacher_tick(
        now, q, v, disturbed_events.advance(now), **feedback
      )
      active = tick.status == Status.TRACKING
      if last is not None:
        for key, prior, start in (
          ("position", last.position, tick.position_start),
          ("velocity", last.velocity, tick.velocity_start),
          ("acceleration", last.acceleration, tick.previous_acceleration),
          ("endpoint_ns", last.endpoint_ns, tick.start_ns),
        ):
          sync[key].append(np.where(active, start - prior, np.nan))
      choice = tick.acceleration.copy()
      # A bounded burst excites two joints with different configured rate limits.
      if 200_000_000 <= now < 350_000_000:
        choice[primary_axes] = [120.0, -120.0]
        perturbed += int(active[primary_axes].any())
      last = executor.execute(tick, choice)
      disturbed.commit(last)
  metrics = {key: compare(value, baseline[key]) for key, value in split.items()}
  metrics["ik_position"] = compare(
    [e.position for e in ik_split],
    [e.position for e in ik_baseline],
  )
  metrics["ik_elbow_angle"] = compare(
    [e.elbow_angle for e in ik_split],
    [e.elbow_angle for e in ik_baseline],
    ("left_hand", "right_hand"),
  )
  metrics["ik_stamp_errors"] = sum(
    item.stamp_ns != int(episode.stamp_ns[item.event_id]) for item in ik_split
  )
  metrics["ik_result_mismatches"] = sum(
    (got.result, got.admitted, got.reason) != (ref.result, ref.admitted, ref.reason)
    for got, ref in zip(ik_split, ik_baseline, strict=True)
  )
  metrics["control_status_counts"] = dict(statuses)
  metrics["ticks"] = len(clock)
  metrics["target_events"] = len(ik_split)
  metrics["feedback_messages"] = len(arrivals)
  metrics["duration_s"] = float(clock[-1] / 1e9)
  metrics["receipt_sync"] = {
    key: compare(values, 0 * np.array(values)) for key, values in sync.items()
  }
  metrics["external_action_ticks"] = perturbed
  figure, axes = plt.subplots(
    3, 1, figsize=(8, 6), sharex=True, constrained_layout=True
  )
  t = clock / 1e9
  a_error = np.abs(np.subtract(split["acceleration"], baseline["acceleration"]))
  axes[0].plot(t, a_error.max(axis=1))
  axes[0].set_ylabel("Acceleration error\n(rad/s²)")
  for ax, key, unit in zip(
    axes[1:], ("position", "velocity"), ("rad", "rad/s"), strict=True
  ):
    error = np.abs(np.subtract(split[key], baseline[key]))
    ax.plot(t, error.max(axis=1), label="Split vs original")
    ax.plot(
      t[1:], np.max(np.abs(sync[key]), axis=1), "--", label="Next start vs receipt"
    )
    ax.set_ylabel(f"{key.capitalize()} error\n({unit})")
    ax.legend(loc="upper right")
  axes[-1].set_xlabel("Elapsed time (s)")
  for ax in axes:
    ax.axvspan(0.20, 0.35, color="#d97706", alpha=0.15)
  figure.savefig(out / "native_difference.png", dpi=125)
  plt.close(figure)
  return metrics


def endpoint_errors(stamps, targets, clock_ns, measured):
  """Compare on the original source clock plus diagnostic offsets only."""
  samples = {}
  signal = np.isfinite(targets).all(axis=-1)
  safe = signal & (stamps >= clock_ns[0]) & (stamps + 300_000_000 <= clock_ns[-1])
  stamps, targets = stamps[safe], targets[safe]
  if not len(targets):
    return samples, None

  rotations = Slerp(clock_ns / 1e9, Rotation.from_quat(measured[:, 3:]))

  def errors(offset):
    at = stamps + offset
    pos = np.column_stack([np.interp(at, clock_ns, p) for p in measured[:, :3].T])
    quat = rotations(at / 1e9).as_quat()
    return position_mm(pos, targets), angle_deg(quat, targets[:, 3:])

  motion = position_mm(targets, targets[0]).max() > 5
  rotation = angle_deg(targets[:, 3:], targets[0, 3:]).max() > 0.5
  lag = None
  if motion or rotation:
    offsets = np.arange(61) * CONTROL_NS
    lag = int(min(offsets, key=lambda off: np.mean(errors(off)[int(not motion)] ** 2)))
  offsets = {"source_clock": 0, "playback_80_ms": PLAYBACK_NS}
  if lag is not None:
    offsets["fitted_for_evaluation"] = lag
  playback_error = None
  for name, off in offsets.items():
    pe, oe = errors(off)
    samples[name] = {
      "offset_ms": off / 1e6,
      "position_mm": distribution(pe),
      "orientation_deg": distribution(oe),
    }
    if name == "playback_80_ms":
      playback_error = stamps / 1e9, pe, oe
  return samples, playback_error


def closed_loop(path, plot_dir, label):
  metadata = json.loads((path / "meta.json").read_text())
  result = {
    "result": metadata["result"],
    "ticks": metadata["ticks"],
    "ik_events": metadata["ik_events"],
  }
  if metadata["result"] != "complete":
    result["failure"] = metadata.get("error", "unknown")
    return result
  with np.load(path / "targets.npz") as raw, np.load(path / "ik_events.npz") as events:
    stamps, arrivals, poses = (raw[k] for k in ("stamp_ns", "available_ns", "poses"))
    ik_result, ik_admitted = events["result"], events["admitted"]
  keys = (
    "decision_ns",
    "body_state_next",
    "body_cmd",
    "teacher_body_cmd",
    "status",
    "applied_acceleration",
    "reference_time_ns",
    "reference_stamp_ns",
    "reference_count",
    "contact_penetration_mm",
  )
  trace = defaultdict(list)
  for shard in sorted(path.glob("trace_*.npz")):
    with np.load(shard) as raw:
      for key in keys:
        trace[key].append(raw[key])
  trace = {key: np.concatenate(values) for key, values in trace.items()}
  clock = trace["decision_ns"]
  state = trace["body_state_next"]
  command = trace["body_cmd"]
  refs = trace["reference_stamp_ns"]
  count = trace["reference_count"]
  present = count > 0
  end = np.take_along_axis(refs, np.maximum(count - 1, 0)[..., None], axis=-1)[..., 0]
  horizon = (end - trace["reference_time_ns"])[present] / 1e6
  status = trace["status"]
  penetration = trace["contact_penetration_mm"]
  body_axes = len(PUBLIC_JOINT_NAMES)
  q_err = command[..., 0] - state[:, AXES]
  v_err = command[..., 1] - state[:, body_axes + AXES]
  _, _, v_max, a_max, _ = read_joint_limits(CONTROLLER_CONFIG, SCENE, JOINT_NAMES)
  result |= {
    "duration_s": float(len(clock) * CONTROL_NS / 1e9),
    "physics_substeps": len(clock) * 5,
    "target_source_interval_ms": distribution(np.diff(stamps) / 1e6),
    "target_availability_delay_ms": distribution((arrivals - stamps) / 1e6),
    "decision_interval_ms": distribution(np.diff(clock) / 1e6),
    "playback_delay_ms": distribution(
      (clock[:, None] - trace["reference_time_ns"]) / 1e6
    ),
    "prediction_horizon_ms": distribution(horizon),
    "full_horizon_axis_frames": int(np.count_nonzero(horizon == HORIZON_NS / 1e6)),
    "reference_node_histogram": dict(Counter(map(int, count.flat))),
    "status_counts": dict(Counter(Status(int(s)).name for s in status.flat)),
    "ik_result_counts": dict(Counter(map(int, ik_result))),
    "ik_admission_count": int(ik_admitted.sum()),
    "third_pose_with_orientation_count": int(
      np.isfinite(poses[:, 2, 3:]).all(axis=-1).sum()
    ),
    "reset_projection": metadata.get("reset_projection"),
    "source_commit": metadata["provenance"]["git_commit"],
    "waist_span_rad": {
      "command_yaw_pitch": np.ptp(command[:, :2, 0], axis=0).tolist(),
      "feedback_yaw_pitch": np.ptp(state[:, :2], axis=0).tolist(),
    },
    "limit_axis_frames": {
      "velocity": int(np.count_nonzero(np.abs(command[..., 1]) >= v_max - 1e-9)),
      "acceleration": int(
        np.count_nonzero(np.abs(trace["applied_acceleration"]) >= a_max - 1e-9)
      ),
    },
    "teacher_executor_cmd": {
      key: compare(trace["teacher_body_cmd"][..., i], command[..., i])
      for i, key in enumerate(("position", "velocity", "effort"))
    },
    "command_to_feedback": {
      "position": compare(q_err, np.zeros_like(q_err)),
      "velocity": compare(v_err, np.zeros_like(v_err)),
    },
    "abs_roll_max_rad": float(np.max(abs(state[:, 2]))),
    "self_contact": {
      "positive_penetration_ticks": int(np.count_nonzero(penetration > 0)),
      "max_penetration_mm": float(penetration.max()),
    },
    "endpoints": {},
  }
  figure, axes = plt.subplots(3, 1, figsize=(8, 8), constrained_layout=True)
  t = clock / 1e9
  finite = count[:, 2] > 0
  axes[0].plot(t, (clock - trace["reference_time_ns"][:, 2]) / 1e6, label="Playback")
  axes[0].plot(
    t[finite],
    (end[:, 2] - trace["reference_time_ns"][:, 2])[finite] / 1e6,
    label="Actual horizon",
  )
  axes[0].set_ylabel("Time offset (ms)")
  axes[0].legend()
  measured = state[:, 2 * body_axes :].reshape(-1, 3, 7)
  for side, name in enumerate(("left_hand", "right_hand")):
    result["endpoints"][name], points = endpoint_errors(
      stamps, poses[:, side], clock + CONTROL_NS, measured[:, side]
    )
    if points is not None:
      axes[1].plot(points[0], points[1], label=name)
  axes[1].set_ylabel("TCP error at 80 ms (mm)")
  if axes[1].lines:
    axes[1].legend()
  axes[2].plot(t, np.linalg.norm(q_err[:, 2:], axis=1), label="Arms L2")
  for i, name in enumerate(("Waist yaw", "Waist pitch")):
    axes[2].plot(t, abs(q_err[:, i]), label=name)
  axes[2].set(xlabel="Episode time (s)", ylabel="Command to feedback (rad)")
  axes[2].legend()
  figure.savefig(plot_dir / f"{label}_errors.png", dpi=125)
  plt.close(figure)
  if label == "episode_01":
    full = np.flatnonzero((count[:, 2] == 13) & (clock >= PLAYBACK_NS))
    if len(full):
      i = full[0]
      center = clock[i]
      ms = 1e6

      def window(times):
        return (
          times[(times >= center - 90_000_000) & (times <= center + 20_000_000)] / ms
        )

      figure, ax = plt.subplots(figsize=(8, 2.5), constrained_layout=True)
      for y, times in enumerate((clock, arrivals, stamps)):
        x = window(times)
        ax.scatter(x, np.full(len(x), y), s=14)
      ax.scatter(refs[i, 2] / ms, np.full(13, 3), s=18, color="#6b21a8")
      ax.axvline(
        center / ms, linestyle="--", color="#334155", label="Selected decision"
      )
      ax.set(
        yticks=range(4),
        yticklabels=("200 Hz decision", "Target arrival", "Source stamp", "MPC grid"),
        xlabel="Episode elapsed time (ms)",
      )
      ax.legend(loc="upper right")
      figure.savefig(plot_dir / "reference_clock.png", dpi=125)
      plt.close(figure)
  return result


def junit(path):
  suites = ET.parse(path).findall(".//testsuite")
  if not suites:
    suites = [ET.parse(path).getroot()]
  totals = {
    key: sum(int(s.attrib.get(key, 0)) for s in suites)
    for key in ("tests", "failures", "errors", "skipped")
  }
  totals["passed"] = totals["tests"] - sum(
    totals[k] for k in ("failures", "errors", "skipped")
  )
  return totals


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--recorded-feedback", type=Path)
  parser.add_argument("--collection", type=Path)
  parser.add_argument("--quality", type=Path)
  parser.add_argument("--ros-summary", type=Path)
  parser.add_argument("--test-results", type=Path, nargs="*", default=[])
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  result = {"joint_names": JOINT_NAMES, "test_results": {}, "closed_loop": {}}
  with NativeController(TEACHER_LIBRARY, IK_CONFIG, CONTROLLER_CONFIG, URDF) as teacher:
    result["native"] = {
      "solver_workers": teacher.solver_workers,
      "teacher_abi": int(teacher.dll.mz2603_stream_abi_version()),
      "executor_abi": 0,
      **{
        name: digest(file)
        for name, file in (
          ("teacher_library_sha256", TEACHER_LIBRARY),
          ("executor_library_sha256", EXECUTOR_LIBRARY),
          ("ik_config_sha256", IK_CONFIG),
          ("controller_config_sha256", CONTROLLER_CONFIG),
          ("urdf_sha256", URDF),
        )
      },
    }
  with NativeAccelerationExecutor(
    EXECUTOR_LIBRARY, CONTROLLER_CONFIG, URDF
  ) as executor:
    result["native"]["executor_abi"] = int(executor.dll.mz2603_executor_abi_version())
  if args.recorded_feedback:
    result["native_differential"] = replay_native(args.recorded_feedback, args.out)
  if args.collection:
    for index, meta in enumerate(sorted(args.collection.glob("*/meta.json")), 1):
      label = f"episode_{index:02}"
      result["closed_loop"][label] = closed_loop(meta.parent, args.out, label)
  if args.quality:
    quality = json.loads(args.quality.read_text())
    result["quality"] = {
      "counts": quality["counts"],
      "episodes": [
        {
          "result": row["result"],
          "hard_issues": [x["code"] for x in row["hard_issues"]],
          "difficult_issues": [x["code"] for x in row["difficult_issues"]],
        }
        for row in quality["episodes"]
      ],
    }
  if args.ros_summary:
    result["ros"] = json.loads(args.ros_summary.read_text())
  result["test_results"] = {path.stem: junit(path) for path in args.test_results}
  (args.out / "metrics.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
