"""Replay recorded ONNX feedback for CPU host parity, timeline and timing checks.

This is a deterministic replay benchmark, independent from physical E3 results.
"""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from mz2603_collect import ASSET_URDF
from mz2603_teacher_acceptance import CONFIG

from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.runtime import TICKS_NS, ArrivalQueue
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_distillation.unified.timed.host import (
  StaticInference,
  TimedRunner,
)
from mjlab.tasks.mz2603_distillation.unified.timed.window import encode_history


def check_clock(w, episode):
  online = w["observation"][:, 482:638]
  counts = online[:, 23].astype(np.int64)
  packed = encode_history(
    w["decision_ns"],
    w["target_stamp_ns"],
    w["target_arrival_ns"],
    w["ik_admitted"],
    counts,
    w["ik_reseed"],
    (episode.stamp_ns, episode.available_ns, episode.poses),
  )
  np.testing.assert_allclose(online, packed, rtol=0, atol=1.0e-6)
  return float(np.abs(online - packed).max())


def check(study, tag, export):
  torch.set_num_threads(1)
  info = read(Path(read(study / "protocol.json")["phase0"]) / "inputs.json")
  for key in ("angles", "executor"):
    if sha(info[key]["path"]) != info[key]["sha256"]:
      raise ValueError("Frozen host asset changed")
  bounds = DetachmentRule.from_config()
  root = study / "rollouts" / ("onnx-" + tag) / "new" / tag
  report = read(root / "protocol.json")
  session = StaticInference(study / "exports" / export, Path(report["checkpoint"]))
  if report["onnx_sha256"] != session.hash or report["teacher_queries"]:
    raise ValueError("Expected a matching autonomous graph replay")
  folder = study / "exports" / export
  times = []
  rows = []
  with (
    MeasuredArmAngles(
      Path(info["angles"]["path"]), CONFIG / "analytic_ik_service_node.yaml"
    ) as seed,
    NativeAccelerationExecutor(
      Path(info["executor"]["path"]),
      CONFIG / "controller.yaml",
      ASSET_URDF,
      effective_limits=np.column_stack((bounds.lower, bounds.upper)),
      recovery_limit_rad=0.030,
    ) as executor,
  ):
    for entry in report["inputs"]:
      directory = root / str(entry["id"])
      path = directory / "waveform.npz"
      done = read(directory / "done.json")
      if (
        done["failure"]
        or sha(path) != done["sha256"]
        or sha(entry["input"]) != entry["sha256"]
      ):
        raise ValueError("Unverified ONNX replay")
      episode = read_episode(Path(entry["input"]))
      queue = ArrivalQueue(episode)
      with np.load(path) as data:
        wave = dict(data)
      clock_error = check_clock(wave, episode)
      states = wave["body_state"]
      host = TimedRunner(executor, seed, states[0])
      receipts = []
      actions = []
      duration = []
      for index in range(entry["ticks"]):
        t = index * TICKS_NS
        events = queue.advance(t)
        start = perf_counter_ns()
        step = host.step(session.session, t, states[index], events)
        duration.append((perf_counter_ns() - start) / 1.0e6)
        receipt = step.receipt
        receipts.append(
          np.stack((receipt.position, receipt.velocity, receipt.effort), -1)
        )
        actions.append(receipt.acceleration)
      times.extend(duration)
      np.testing.assert_allclose(receipts, wave["body_cmd"], atol=1.0e-9, rtol=0)
      np.testing.assert_allclose(
        actions, wave["applied_acceleration"], atol=1.0e-9, rtol=0
      )
      rows.append(
        dict(
          id=entry["id"],
          ticks=len(duration),
          sha256=done["sha256"],
          max_clock_delta_ticks=clock_error,
          max_cmd=float(np.abs(np.asarray(receipts) - wave["body_cmd"]).max()),
          max_applied=float(
            np.abs(np.asarray(actions) - wave["applied_acceleration"]).max()
          ),
        )
      )
      print(rows[-1], flush=True)
  elapsed = np.asarray(times)
  np.save(folder / "host_ms.npy", elapsed)
  result = dict(
    onnx_sha256=session.hash,
    cases=rows,
    threads=1,
    hardware="x86_64 CPU",
    includes="observation, ONNX, R3 integration, feed-forward and history",
    excludes="feedback and target acquisition, physics, transport, model load",
    p50_p95_p99_max_ms=np.percentile(elapsed, [50, 95, 99, 100]).tolist(),
    ticks=len(times),
    over_5ms=int((elapsed > 5).sum()),
    sha256=sha(folder / "host_ms.npy"),
  )
  dump(folder / "host_check.json", result)
  print("Host ms", result["p50_p95_p99_max_ms"], result["over_5ms"])


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("study", type=Path)
  parser.add_argument("tag")
  parser.add_argument("export")
  args = parser.parse_args()
  check(args.study, args.tag, args.export)
