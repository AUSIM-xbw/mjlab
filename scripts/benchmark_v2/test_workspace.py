"""Regression checks for the fixed workspace and raw measurement contract."""

import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from benchmark_v1.common import read

from .run import HERE
from .space import Outside, Space


@pytest.fixture(scope="module")
def space():
  return Space(
    Path(os.environ.get("MZ2603_RESET_SPACE", str(HERE.parent / "reset_workspace")))
    / "waist-ellipse"
  )


def test_exterior_and_holes(space):
  for j in (0, 1):
    with pytest.raises(Outside, match="ellipsoid"):
      space.cells(np.array([[651.0, 0, 0]]), j)
    hole = space.grid[~space.allowed[j]][0]
    with pytest.raises(Outside, match="hole"):
      space.cells(hole[None, :], j)
    assert space.allowed[j].sum() == (33649, 33663)[j]


@pytest.mark.parametrize("side", [0, 1])
def test_reset_constraints(space, side):
  x = np.tile(space.home, (5, 1, 1))
  x[2, side, 0] += 0.015
  assert len(space.targets(side, x)) == 5
  for arm, axis in ((1 - side, 0), (side, 4), (1 - side, 5)):
    changed = x.copy()
    changed[2, arm, axis] += 0.001
    with pytest.raises(Outside):
      space.targets(side, changed)
  x[2, side, 0] += 0.01
  with pytest.raises(Outside, match="jump"):
    space.targets(side, x)


def test_fixed_suite_and_steady_windows():
  from .motions import standards

  assert read(HERE / "protocol.json")["suites"] == ["Calibration8", "B2", "B3", "B5"]
  cases = list(standards())
  assert {c["scenario"] for c in cases} == {f"S0{i}" for i in range(1, 9)}
  for c in cases:
    if c["scenario"] == "S02":
      for a, b in c["windows"].values():
        v = 200 * np.linalg.norm(np.diff(c["xyz"][a:b], axis=0), axis=1)
        np.testing.assert_allclose(v, c["parameters"]["speed_mm_s"])
    if c["scenario"] == "S08":
      a, b = c["windows"]["recovery"]
      assert np.ptp(c["xyz"][a:b], axis=0).max() < 1e-9


@pytest.mark.parametrize("lag", [None, 45.0])
def test_measurement_mask_and_no_grading(space, lag):
  from .score import aggregate, hand

  t = defaultdict(list)
  ref = np.tile(space.home[0], (400, 1))
  fk = np.tile(space.home[0], (430, 1))
  fk[:, 0] += 0.003
  own = np.ones(400, bool)
  shared = own.copy()
  shared[120:150] = False
  c = dict(
    id="S01_control",
    scenario="S01",
    parameters={},
    windows={"hold": [10, 320]},
    samples=400,
    moving=[],
    suite="B2",
  )
  key = dict(role="holding", controller="H50", hand="left", tau=lag)
  joint = dict(yaw_span_rad=0, pitch_span_rad=0, waist_excited=False)
  hand(t, c, 0, ref, fk, own, shared, key, lag, joint)
  common = t["hands"][0]
  assert common["M1_ms"] is None and common["ticks"] == 370
  assert common["sync_mm"] == pytest.approx(3)
  if lag is None:
    assert common["M2_mm"] is None
  else:
    assert common["M2_mm"] == pytest.approx(3)
  rows = list(aggregate(t["hands"], ("controller", "domain")))
  assert len(rows) == 3 and all("within" not in r and "pass" not in r for r in rows)
  assert not {"reference", "reference_summary", "ratios"}.intersection(t)
