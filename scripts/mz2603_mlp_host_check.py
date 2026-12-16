"""Single-sample CPU ONNX physical check and deterministic public API replay."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from mz2603_mlp_collect import ASSET_URDF, CFG, DT, Physics, paths
from mz2603_mlp_run import validation
from mz2603_mlp_score import measure, summarize

from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import (
  measured,
  normalize,
  offline,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.host import open_policy
from mjlab.tasks.mz2603_distillation.unified.runtime import ArrivalQueue
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, sha


def command(receipt):
  return np.stack(
    (receipt.position, receipt.velocity, receipt.effort, receipt.acceleration)
  )


def replay(host, episode, states, cmd, selected, raw):
  host.reset()
  queue = ArrivalQueue(episode)
  times = []
  for i, s in enumerate(states[:-1]):
    t = i * DT
    events = queue.advance(t)
    start = perf_counter_ns()
    step = host.step(t, s, events)
    times.append((perf_counter_ns() - start) * 1e-6)
    if (
      not np.array_equal(command(step.receipt), cmd[i])
      or not np.array_equal(selected[i], step.request)
      or not np.array_equal(raw[i], step.acceleration)
    ):
      raise RuntimeError(f"Replay differs at {i}")
  return times


@torch.inference_mode()
def check(root, bundle, ids, limit, dest):
  choices = {r["id"]: r for group in validation(root).values() for r in group}
  rows = [choices[k] for k in ids]
  if len(ids) != len(set(ids)) or any(
    sha(r["input"]) != r["input_sha256"] for r in rows
  ):
    raise ValueError("Missing or duplicate Validation input")
  eps = [read_episode(Path(r["input"])) for r in rows]
  _, _, exe = paths(root)
  bounds = DetachmentRule.from_config()
  n = len(rows)
  lengths = [r["ticks"] if not limit else min(limit, r["ticks"]) for r in rows]
  maximum = max(lengths)
  dest.mkdir(parents=True)
  episodes = []
  with ExitStack() as stack:
    hosts = []
    for _ in eps:
      executor = stack.enter_context(
        NativeAccelerationExecutor(
          exe,
          CFG,
          ASSET_URDF,
          effective_limits=np.column_stack((bounds.lower, bounds.upper)),
          recovery_limit_rad=0.030,
        )
      )
      host = open_policy(bundle, executor)
      stack.callback(host.close)
      hosts.append(host)
    queues = [ArrivalQueue(ep) for ep in eps]
    sim = Physics(stack, eps)
    states = np.empty((maximum + 1, n, 59), np.float32)
    states[0] = sim.state
    receipts = np.empty((maximum, n, 4, 16))
    selected = np.empty((maximum, n, 16))
    actions = np.empty((maximum, n, 16))
    flags = np.empty((maximum, n, 4), np.int32)
    inputs = np.empty((maximum, n, hosts[0].dim), np.float32)
    contacts = np.empty((maximum, n), np.float32)
    for i in range(maximum):
      for j, host in enumerate(hosts):
        step = host.step(i * DT, states[i, j], queues[j].advance(i * DT))
        r = step.receipt
        assert np.all(r.endpoint_ns == (i + 1) * DT) and r.sequence == i + 1
        receipts[i, j] = command(r)
        actions[i, j] = step.acceleration
        selected[i, j] = step.request
        inputs[i, j] = step.input
        flags[i, j] = step.flags
      states[i + 1], contacts[i], done = sim.advance(receipts[i])
      if np.any(done & (i < np.asarray(lengths))):
        raise ValueError("Physical termination")
      if (i + 1) % 1000 == 0:
        print("ONNX tick", i + 1)
    durations = []
    for j, (row, ep, host, k) in enumerate(zip(rows, eps, hosts, lengths, strict=True)):
      s = states[: k + 1, j]
      cmd = receipts[:k, j]
      raw = actions[:k, j]
      req = selected[:k, j]
      prev = np.zeros_like(cmd)
      prev[0, 0] = s[0, AXES]
      prev[1:] = cmd[:-1]
      x, signals = offline(
        host.library, measured(s[:-1], prev), ep.stamp_ns, ep.available_ns, ep.poses
      )
      np.testing.assert_array_equal(signals[:, 1:], flags[:k, j, 1:])
      np.testing.assert_array_equal(
        normalize(x, host.scale)[:, : host.dim], inputs[:k, j]
      )
      times = replay(host, ep, s, cmd, req, raw)
      durations.extend(times)
      path = dest / f"{row['id']}.npz"
      clock = np.arange(k + 1) * DT
      np.savez(
        path,
        decision_ns=clock[:-1],
        body_state_ns=clock,
        body_state=s,
        receipt=cmd,
        raw_acceleration=raw,
        selected_acceleration=req,
        input=inputs[:k, j],
        host=flags[:k, j],
        contact=contacts[:k, j],
        runtime_ms=times,
      )
      metrics = {}
      if k == row["ticks"]:
        with np.load(row["input"]) as f:
          stamps = f["original_target_stamp_ns"] - f["target_available_ns"][0]
          for h, side in enumerate(("left", "right")):
            lag, _, errors = measure(
              stamps, f["original_poses"][:, h], clock, s[:, 38 + h * 7 : 45 + h * 7]
            )
            metrics[side] = dict(delay_ms=lag, **summarize(errors))
      episodes.append(
        dict(
          **row,
          steps=k,
          sha256=sha(path),
          complete=k == row["ticks"],
          replay_identical=True,
          features_identical=True,
          contacts_gt1=int((contacts[:k, j] > 1).sum()),
          metrics=metrics,
        )
      )
      print("matched", row["id"], k)
  times = np.asarray(durations)
  info = dict(
    graph=sha(bundle / "policy.onnx"),
    executor=sha(exe),
    validation=episodes,
    steps=len(times),
    teacher_queries=0,
    hardware="x86_64 single thread CPU ONNX, GPU physics",
    replay_scope="observation, inference, guard, receipt and history only",
    replay_ms_p50_p95_p99_max=np.percentile(times, [50, 95, 99, 100]).tolist(),
    over_5ms=int((times > 5).sum()),
  )
  dump(dest / "check.json", info)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("bundle", type=Path)
  parser.add_argument("name")
  parser.add_argument("--ids", nargs="+", type=int, default=[365, 100416])
  parser.add_argument("--limit", type=int)
  args = parser.parse_args()
  check(args.root, args.bundle, args.ids, args.limit, args.root / "onnx" / args.name)
