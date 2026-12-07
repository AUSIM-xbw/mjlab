from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_boundary_visits_merge_chatter_and_preserve_censoring(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  visits = import_module("mz2603_boundary_events").natural_events
  # Two near bouts briefly leave the 0.03 band, before the first 0.06 return.
  q = np.r_[
    np.full(3, 0.4),
    np.full(4, 0.49),
    np.full(2, 0.46),
    np.full(11, 0.48),
    0.43,
    np.full(3, 0.48),
  ]
  assert list(visits(q, 1, 0.5)) == [(3, 20, 20, 18), (21, 24, None, None)]
  assert list(visits(-q, -1, -0.5)) == [(3, 20, 20, 18), (21, 24, None, None)]


def test_joint_takeover_changes_one_action_and_uses_native_receipt(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  module = import_module("mz2603_boundary_recovery")
  intervention = module.Takeover(
    "Rarm4_Joint", [{"start": 6, "ticks": 20, "axis": "same_joint"}]
  )
  j = module.JOINT_NAMES.index("Rarm4_Joint")
  raw = np.linspace(-1, 1, 16)
  teacher = np.linspace(2, 3, 16)
  actual = teacher.copy()
  actual[j] -= 0.5
  tick = SimpleNamespace(acceleration=teacher)
  runner = SimpleNamespace(
    q=np.zeros(16), v=np.zeros(16), endpoint=np.zeros(16, dtype=int), sequence=6
  )

  def base(now, proposed):
    runner.selected_acceleration = proposed.copy()
    return SimpleNamespace(acceleration=proposed), "tracking"

  runner.execute = base
  runner.executor = SimpleNamespace(
    execute=lambda _tick, _a: SimpleNamespace(acceleration=actual),
    integrate=lambda a, _q, _v, _end, *, sequence: SimpleNamespace(
      acceleration=a.copy(), sequence=sequence
    ),
  )
  assert (
    intervention.execute(0, runner, 5 * module.CONTROL_NS, raw, tick, None, 0) is None
  )
  receipt, mode, selected = intervention.execute(
    0, runner, 6 * module.CONTROL_NS, raw, tick, None, 0
  )
  want = raw.copy()
  want[j] = actual[j]
  np.testing.assert_array_equal(receipt.acceleration, want)
  np.testing.assert_array_equal(selected, want)
  assert receipt.sequence == 7 and mode == "diagnostic_joint"
  assert (
    intervention.execute(0, runner, 26 * module.CONTROL_NS, raw, tick, None, 0) is None
  )
