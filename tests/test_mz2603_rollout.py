"""Causal timing and recovery of the independent MZ2603 student."""

import numpy as np
import pytest
import torch

from mjlab.tasks.mz2603_distillation.commands import PoseEvent
from mjlab.tasks.mz2603_distillation.evaluation import ErrorStats
from mjlab.tasks.mz2603_distillation.policy import RecurrentPreviewPolicy
from mjlab.tasks.mz2603_distillation.rollout import (
  RawTargetSchedule,
  StudentRunner,
  predict_batch,
)


def test_raw_student_schedule_start_brake_hold_and_reconnect():
  schedule = RawTargetSchedule()
  valid = np.zeros((3, 7))
  valid[:, 6] = 1
  missing = valid.copy()
  missing[0] = np.nan
  moving = np.ones(16)
  stopped = np.zeros(16)

  def observe(stamp, arrival, pose=valid):
    schedule.observe(
      PoseEvent(0, stamp * 10**6, arrival * 10**6, pose), arrival * 10**6
    )

  observe(0, 0)
  assert schedule.mode(0, stopped) == "hold"
  observe(0, 5)
  observe(10, 10, missing)
  assert schedule.mode(10 * 10**6, stopped) == "hold"
  observe(20, 20)
  assert schedule.mode(20 * 10**6, stopped) == "tracking"
  assert schedule.mode(95 * 10**6, moving) == "tracking"
  assert schedule.mode(100 * 10**6, moving) == "braking"
  assert schedule.mode(100 * 10**6, stopped) == "hold"
  # A newer stamp is still too late to splice into the issued reference.
  observe(40, 100)
  assert schedule.mode(100 * 10**6, moving) == "braking"
  assert schedule.mode(175 * 10**6, moving) == "hold"
  observe(500, 500, missing)
  assert schedule.mode(500 * 10**6, stopped) == "hold"
  # The prior valid knot still supplies slope history across this long outage.
  observe(520, 520)
  assert schedule.mode(520 * 10**6, stopped) == "tracking"


def test_evaluation_reports_real_event_errors_and_rejects_invalid_predictions():
  stats = ErrorStats((1,))
  error = np.full((256, 1), np.nan)
  error[1::4] = 2
  mask = np.isfinite(error)
  stats.add(error, mask)
  assert stats.result() == {
    "count": [64],
    "rmse": [2.0],
    "p95_sampled": [2.0],
    "max_abs": [2.0],
  }
  error[1] = np.nan
  with pytest.raises(ValueError, match="valid evaluation channel"):
    stats.add(error, mask)


def test_future_event_does_not_partially_advance_the_student():
  policy = RecurrentPreviewPolicy(hidden=32, width=32, heads=4, attention_layers=1)
  runner = StudentRunner(policy, None, np.zeros(59))
  pose = np.zeros((3, 7))
  arrivals = (PoseEvent(0, 0, 0, pose), PoseEvent(1, 1, 1, pose))
  with pytest.raises(ValueError, match="arrived targets"):
    runner.step(0, np.zeros(59), arrivals)
  assert runner.schedule.latest_stamp is None
  assert runner.sequence == 0


def test_batched_student_preserves_independent_history_and_masks():
  torch.manual_seed(29)
  policy = RecurrentPreviewPolicy(hidden=32, width=32, heads=4, attention_layers=1)
  policy.eval()
  feedback = np.zeros(59)
  feedback[38:59].reshape(3, 7)[:, 6] = 1
  runners = [
    [StudentRunner(policy, None, feedback) for _ in range(2)] for _ in range(2)
  ]
  pose = np.zeros((3, 7))
  pose[:, 6] = 1
  for tick in range(5):
    now = tick * 5_000_000
    # Unequal arrivals and missing hands exercise both the row mask and anchor.
    event_lanes = []
    for lane in range(2):
      p = pose.copy()
      p[0, 0] = lane + tick
      if lane and tick == 3:
        p[1] = np.nan
      event_lanes.append(
        (PoseEvent(tick, now, now, p),) if (tick + lane) % 2 == 0 else ()
      )
    inputs = [
      [r.prepare(now, feedback, event_lanes[i]) for i, r in enumerate(group)]
      for group in runners
    ]
    batch = predict_batch(runners[0], now, inputs[0])
    single = np.stack(
      [
        predict_batch([r], now, [inp])[0]
        for r, inp in zip(runners[1], inputs[1], strict=True)
      ]
    )
    np.testing.assert_allclose(batch, single, rtol=3e-5, atol=1e-5)
    for left, right in zip(*runners, strict=True):
      torch.testing.assert_close(
        left.state.kinematic, right.state.kinematic, rtol=3e-5, atol=1e-5
      )
      torch.testing.assert_close(
        left.state.control, right.state.control, rtol=3e-5, atol=1e-5
      )
      assert left.schedule == right.schedule
      # Only command receipts advance this clock during a real rollout.
      left.last_decision_ns = right.last_decision_ns = now


def test_dagger_window_plan_independent_of_workers_and_excludes_used_takeovers(
  tmp_path, monkeypatch
):
  import json
  from argparse import Namespace
  from importlib import import_module
  from pathlib import Path

  root = Path(__file__).resolve().parents[1]
  monkeypatch.syspath_prepend(str(root / "scripts"))
  plan = import_module("mz2603_dagger").plan_collection
  parents = []
  for k in range(12):
    path = tmp_path / f"source_{k}"
    path.mkdir()
    (path / "meta.json").write_text(json.dumps({"ticks": 2000}))
    parents.append(path)

  def execute(groups):
    for group in groups:
      yield (
        sum(w["stop"] - w["start"] for w in group),
        sum(w["start"] for w in group),
        [],
      )

  def build(name, workers, exclude=()):
    out = tmp_path / name
    out.mkdir()
    args = Namespace(
      out=out,
      seed=96,
      num_envs=2,
      workers=workers,
      student_seconds=10.0,
      curriculum="D1",
      prefix_seconds=None,
      window_max_seconds=None,
      takeover_seconds=None,
      exclude_windows=exclude,
    )
    plan(args, parents, {"checkpoint_sha256": "test"}, execute)
    window_file = out / "windows.jsonl"
    windows = list(map(json.loads, window_file.read_text().splitlines()))
    assert sum(w["stop"] - w["start"] for w in windows) == 2000
    return window_file, windows

  first_path, first = build("one", 1)
  _, parallel = build("parallel", 3)
  assert parallel == first
  _, new = build("later", 3, [first_path])
  visited = [(w["parent"], w["start"]) for w in first + new]
  assert len(set(visited)) == len(visited)
