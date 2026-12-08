"""Compare ROS-typed and standalone replay at the same recorded decisions."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from mz2603_teacher_acceptance import ASSET_URDF, CONFIG, NATIVE
from mz2603_teacher_delay import NAMES, ROLL, read_recording

from mjlab.tasks.mz2603_distillation.commands import CONTROL_NS
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt, NativeController


def inject_edge_cases(episode):
  poses = episode.poses.copy()
  packets = np.ones(len(poses), dtype=bool)
  if len(poses) <= 310:
    raise ValueError("The edge sequence requires at least 311 original targets")
  poses[80:88, 0] = np.nan
  poses[130, 1, 0] += 0.50
  packets[230:310] = False
  return (
    replace(
      episode,
      stamp_ns=episode.stamp_ns[packets],
      available_ns=episode.available_ns[packets],
      poses=poses[packets],
    ),
    {"missing_left": [80, 88], "right_jump": 130, "no_arrival": [230, 310]},
  )


def replay(bag, library, executor_library, *, edges, authoritative=None):
  episode = read_episode(bag)
  injected = {}
  if edges:
    episode, injected = inject_edge_cases(episode)
  feedback = read_recording(bag)["/body_state"]
  arrivals = feedback["received"] - episode.origin_ns
  stamps = feedback["ns"] - episode.origin_ns
  q, v = feedback["q"].copy(), feedback["v"].copy()
  q[:, ROLL] = v[:, ROLL] = 0
  assert q.shape[1] == len(NAMES) and np.isfinite([q, v]).all()
  buffer = episode.buffer()
  end = int(min(arrivals[-1], episode.available_ns[-1] + 100_000_000))
  clocks = np.arange(0, end + 1, CONTROL_NS, dtype=np.int64)
  rows, ik = [], []
  config = CONFIG / "controller.yaml"
  with (
    NativeController(
      library,
      CONFIG / "analytic_ik_service_node.yaml",
      config,
      ASSET_URDF,
      origin_ns=episode.origin_ns,
    ) as teacher,
    NativeAccelerationExecutor(executor_library, config, ASSET_URDF) as executor,
  ):
    for i, now in enumerate(clocks):
      body = int(np.searchsorted(arrivals, now, side="right")) - 1
      if body < 0:
        raise ValueError("Recording does not contain initial feedback")
      tick = teacher.teacher_tick(
        int(now),
        q[body],
        v[body],
        buffer.advance(int(now)),
        feedback_stamp_ns=int(stamps[body]),
        feedback_available_ns=int(arrivals[body]),
      )
      receipt = executor.execute(tick, tick.acceleration)
      values = asdict(tick)
      del values["ik_events"]
      execution = asdict(receipt)
      del execution["sequence"]
      values.update({f"executed_{key}": value for key, value in execution.items()})
      values["decision_ns"] = now
      rows.append(values)
      ik.extend(asdict(event) for event in tick.ik_events)
      if authoritative is not None:
        receipt = ExecutionReceipt(
          tick.sequence,
          *(
            authoritative[f"executed_{key}"][i]
            for key in (
              "position",
              "velocity",
              "effort",
              "acceleration",
              "endpoint_ns",
            )
          ),
        )
      teacher.commit(receipt)
    solver = teacher.solver_statistics()
  output = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
  output.update({f"ik_{key}": np.stack([r[key] for r in ik]) for key in ik[0]})
  return output, {"injected_source_indices": injected, "solver": solver}


def compare(a, b):
  delta = {}
  for k, expected in a.items():
    got = b[k]
    if got.shape != expected.shape:
      raise ValueError(f"{k}: expected {expected.shape}, got {got.shape}")
    if np.issubdtype(expected.dtype, np.floating):
      finite = np.isfinite(expected) & np.isfinite(got)
      err = got[finite] - expected[finite]
      delta[k] = {
        "compared": int(finite.sum()),
        "different_finite_masks": int(
          np.sum(np.isfinite(expected) != np.isfinite(got))
        ),
        "max_abs": float(np.abs(err).max(initial=0)),
        "over_1e_9": int(np.sum(np.abs(err) > 1e-9)),
      }
    else:
      delta[k] = {
        "compared": int(expected.size),
        "different": int(np.sum(got != expected)),
      }
  return delta


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("bag", type=Path)
  p.add_argument("--ros-library", required=True, type=Path)
  p.add_argument("--out", required=True, type=Path)
  args = p.parse_args()
  args.out.mkdir(parents=True)
  report = {}
  for name, edges in (("recorded", False), ("injected_edges", True)):
    executor = NATIVE / "libmz2603_acceleration_executor.so"
    standalone, native_stats = replay(
      args.bag,
      NATIVE / "libmz2603_distillation_native.so",
      executor,
      edges=edges,
    )
    typed, ros_stats = replay(
      args.bag,
      args.ros_library,
      executor,
      edges=edges,
      authoritative=standalone,
    )
    np.savez_compressed(args.out / f"{name}_native.npz", **standalone)
    np.savez_compressed(args.out / f"{name}_ros_typed.npz", **typed)
    report[name] = {
      "native": native_stats,
      "ros_typed": ros_stats,
      "ik_result_counts": {
        str(i): int(np.sum(standalone["ik_result"] == i))
        for i in np.unique(standalone["ik_result"])
      },
      "differences": compare(standalone, typed),
    }
  (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
  main()
