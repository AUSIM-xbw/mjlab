"""Targeted checks for the analysis-only DAgger evidence builders."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mjlab.tasks.mz2603_distillation.unified.observation import SLICES as S
from mjlab.tasks.mz2603_distillation.unified.runtime import candidate_admissible


@pytest.fixture
def diagnostics(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  return SimpleNamespace(
    **{
      key: import_module(f"mz2603_dagger_diagnosis_{key}")
      for key in ("data", "parity", "physics")
    }
  )


def test_axis_and_history_gates_agree_with_host(diagnostics):
  n = 16
  q = np.zeros((5, n), np.float32)
  q[1, 1] = -0.01
  q[2, 3] = 0.20
  q[3, 3] = 0.20
  obs = np.zeros((len(q), 482), np.float32)
  obs[:, S["elbow"]] = [0, 1, 0, 1]
  obs[:, S["ik_dt"]] = 0.005
  obs[3, S["initializing"]] = 1
  elbow = obs[:, S["elbow"]].copy()
  elbow[4, :2] = 0
  q_min = torch.full((n,), -1.0)
  q_min[1] = 0.0
  policy = SimpleNamespace(
    q_min=q_min, q_max=torch.ones(n), v_max=torch.full((n,), 4.0)
  )
  actual = candidate_admissible(
    torch.from_numpy(q),
    torch.from_numpy(elbow),
    torch.zeros_like(torch.from_numpy(q)),
    policy.q_min,
    policy.q_max,
    policy.v_max,
    torch.full((5,), 0.005),
    initializing=torch.from_numpy(obs[:, S["initializing"]]).bool(),
  )
  known, _, pos, jump, arm = diagnostics.data.gates(
    obs, q, elbow, np.ones_like(q, bool), np.ones_like(elbow, bool), policy
  )
  assert actual.tolist() == known.tolist() == [True, False, False, True, False]
  assert pos[1, 1]
  assert jump[2, 3]
  assert arm[4]


def test_reason_intersection_does_not_multiply_count_visits(diagnostics):
  flags = {
    "limit": np.array([True, True, False, False]),
    "held": np.array([False, True, True, False]),
  }
  result = diagnostics.data.signature_counts(flags)
  assert result == {"none": 1, "limit": 1, "held": 1, "limit+held": 1}
  np.testing.assert_array_equal(diagnostics.data.runs(flags["limit"]), [[0, 2]])


def test_parity_reports_discrete_timing_even_for_small_signal(diagnostics):
  clock = np.arange(6) * 5_000_000
  q = np.zeros((len(clock), 2))
  other = q.copy()
  other[2, 1] = 1e-7
  continuous = diagnostics.parity.difference(q, other, clock)
  exact = diagnostics.parity.difference(q, other, clock, discrete=True)
  assert continuous["mismatched_rows"] == 0
  assert continuous["max"] == 1e-7
  assert exact["mismatched_rows"] == 1
  assert exact["first_ns"] == 10_000_000


def test_branch_schedule_keeps_rejection_limit_and_hold_distinct(diagnostics):
  n = 300
  wave = {
    "body_cmd": np.zeros((n, 16, 3)),
    "ik_admitted": np.arange(n) < 5,
    "target_available": np.ones(n, bool),
    "mode": np.where(np.arange(n) >= 20, "hold", "tracking"),
  }
  wave["body_cmd"][10:, 1, 0] = -0.05
  lower, upper = np.zeros(16), np.ones(16)
  bounds = SimpleNamespace(lower=lower, upper=upper)
  assert diagnostics.physics.parent_branch_points(wave, bounds, train=False) == {
    "before_first_limit": 9,
    "first_rejection_after_acceptance": 5,
    "in_sustained_hold": 40,
  }
