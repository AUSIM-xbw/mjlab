"""Small synthetic controls. No recording, checkpoint or optimizer required."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mjlab.tasks.mz2603_distillation.commands import AXES, CONTROL_NS
from mjlab.tasks.mz2603_teleop import b0, commands
from mjlab.tasks.mz2603_teleop.rewards import Weights
from mjlab.tasks.mz2603_teleop.standard_motion import metrics as mt
from mjlab.tasks.mz2603_teleop.standard_motion.audit import prefix
from mjlab.tasks.mz2603_teleop.standard_motion.benchmark import compare, contributions
from mjlab.tasks.mz2603_teleop.standard_motion.cases import Geometry, motions, ramp
from mjlab.tasks.mz2603_teleop.standard_motion.inputs import SOURCE, load_synthetic
from mjlab.tasks.mz2603_teleop.standard_motion.scoring import (
  bend_cost,
  dynamics,
  rescore,
)

CFG = json.loads(Path(mt.__file__).with_name("thresholds.json").read_text())
LIMITS = SimpleNamespace(lower=-np.ones(16), upper=np.ones(16))


def poses(n):
  p = np.zeros((n, 7))
  p[:, 6] = 1
  return p


def stream(n=200):
  t = np.arange(n + 1) * CONTROL_NS
  targets = np.tile(poses(n + 1)[:, None], (1, 3, 1))
  state = np.zeros((n + 1, 59))
  state[:, 1] = 0.12
  state[:, 38:] = targets.reshape(-1, 21)
  return SimpleNamespace(stamp_ns=t, poses=targets), dict(
    body_state=state,
    body_state_ns=t,
    decision_ns=t[:-1],
    receipt=np.zeros((n, 4, 16)),
    raw_acceleration=np.zeros((n, 16)),
    failed=np.zeros(n, bool),
    contact=np.zeros(n),
    waist_effort_nm=np.zeros((n, 5)),
  )


def test_recipe_exhaustive_and_opt_in():
  values = asdict(b0.weights())
  assert set(values) == set(asdict(Weights()))
  assert {k: v for k, v in values.items() if v} == {
    "position": 1,
    "rotation": 0.35,
    "velocity": 0.08,
    "large_error": 0.18,
    "state_jerk": 0.12,
    "velocity_bend": 0.25,
    "acceleration_mismatch": 12,
    "waist_effort": 0.12,
    "low_pitch": 1.2,
    "failure": 10,
  }
  assert Weights().hold == 0.10 and Weights().velocity_bend == 0
  assert b0.recipe()["yaw_scale_nm"] == 8


def test_fixed_target_2mm_bias_vs_4hz_circle_position_plus_velocity_only():
  for hz, expected in ((0, 1.05894), (4, 1.05673)):
    ep, w = stream()
    phase = 2 * np.pi * hz * np.arange(201) / 200
    for i in (38, 45):
      w["body_state"][:, i : i + 2] = 0.002 * np.c_[np.cos(phase), np.sin(phase)]
    p = w["body_state"][:, 38:45]
    stats = mt.holding(ep.poses[:, 0], p)
    assert stats["bias_mm"] == pytest.approx(0.00995 if hz else 2, abs=1e-4)
    assert stats["jitter_mm"] == pytest.approx(2 if hz else 0, abs=1e-4)
    assert stats["speed_rms_mm_s"] == pytest.approx(50.23 if hz else 0, abs=0.01)
    terms = rescore(ep, w, LIMITS, np.ones(16))["weighted"]
    np.testing.assert_allclose(terms["position"], 0.97894, atol=1e-5)
    np.testing.assert_allclose(
      terms["position"] + terms["velocity"], expected, atol=1e-5
    )


def test_delay_sign_fractional_grid_angle_and_no_excitation():
  t = np.arange(201) * 0.005
  u = np.arange(231) * 0.005 - 0.037
  ref, obs = poses(len(t)), poses(len(u))
  assert mt.fit_delay(ref, obs, CFG["lag"])["lag_status"] == "fixed"
  ref[:, 3:] = Rotation.from_euler("z", t).as_quat()
  obs[:, 3:] = -Rotation.from_euler("z", u).as_quat()
  obs[::2, 3:] *= -1
  pure = mt.fit_delay(ref, obs, CFG["lag"])
  assert "lag_ms" not in pure and pure["angular_lag_ms"] == 37
  ref[:, 0], obs[:, 0] = 0.08 * t, 0.08 * u
  delay = mt.fit_delay(ref, obs, CFG["lag"])
  assert delay["lag_ms"] == 37 and delay["aligned_mm"] < 1e-9
  assert delay["aligned_deg"] < 1e-7
  assert mt.fit_delay(ref, obs[:-1], CFG["lag"])["lag_status"] == "insufficient_tail"
  obs[:, 0] += 0.08 * 0.037
  assert mt.fit_delay(ref, obs, CFG["lag"])["lag_status"] == "boundary"
  assert mt.tracking(ref, obs[:201], np.arange(201))["n50"] == 51


def test_periodic_delay_ambiguity_and_fundamental():
  p, q = poses(201), poses(231)
  p[:, 0] = 0.02 * np.sin(np.arange(201) * np.pi / 10)
  q[:, 0] = 0.02 * np.sin((np.arange(231) - 5) * np.pi / 10)
  assert mt.fit_delay(p, q, CFG["lag"])["lag_status"] == "ambiguous"
  t = np.arange(600) / 200
  r = mt.harmonic(
    t, np.sin(2 * np.pi * t), 0.25 + 0.8 * np.sin(2 * np.pi * (t - 0.041)), 1
  )
  assert r["gain"] == pytest.approx(0.8)
  assert r["phase_lag_ms"] == pytest.approx(41)
  assert r["fit_residual"] < 1e-10


@pytest.mark.parametrize("speed", [20, 50, 100])
def test_two_stall_definitions_and_follow_window(speed):
  p = poses(201)
  p[:, 0] = np.arange(len(p)) * speed / 200000
  steady, events = mt.slow_move(p, p, CFG["stall"])
  assert not events and steady["speed_ratio"] == pytest.approx(1)
  q = p.copy()
  q[31:36, 0] = q[30, 0]
  q[110:114, 0] = q[109, 0]
  row, events = mt.slow_move(p, q, CFG["stall"], 200)
  assert row["relative_count"] == 1
  assert row["absolute_count"] == (1 if speed > 80 else None)
  assert events[-1]["start_ms"] == 1150 and events[-1]["duration_ms"] == 25
  assert events[-1]["catchup_mm_s"] == pytest.approx(6 * speed)
  assert row["displacement_ratio"] == pytest.approx(1)


def test_stop_distinguishes_quiet_from_arrived_and_reentry():
  p = poses(100)
  p[:10, 0] = -0.03
  p[40:50, 0] = 0.012
  p[40:50, 1] = 0.003
  direction = np.array([1.0, 0, 0])
  r, exits = mt.stopping(p[-1], p, direction, CFG["settle"])
  assert r["overshoot_mm"] == 12 and r["lateral_peak_mm"] == 3
  assert r["first_quiet_ms"] == 5 and r["first_in_band_ms"] == 50
  assert r["first_dwell_ms"] == 55 and r["settled_ms"] == 255
  assert len(exits) == r["re_exits"] == 1
  r, _ = mt.stopping(p[-1], p[:8], direction, CFG["settle"])
  assert r["stop_status"] == "short"
  r, _ = mt.stopping(
    p[-1], p + 0.0 + [-0.04, 0, 0, 0, 0, 0, 0], direction, CFG["settle"]
  )
  assert r["stop_status"] == "quiet_off_target"


def test_measured_history_no_gap_or_reset_leak():
  _, w = stream(22)
  v = np.arange(23, dtype=float) ** 2 * 0.0001
  state = w["body_state"]
  state[:, 19 + AXES] = v[:, None]
  _, _, j, b = dynamics(w["body_state_ns"], state)
  np.testing.assert_allclose(j[1:], 8)
  np.testing.assert_allclose(b[11:], 0.0072)
  assert not j[0].any() and not b[:11].any()
  expected = 0.25 * (np.hypot(1, 0.0072 / 0.034) - 1) + 0.75 * (
    np.hypot(1, 0.0072 / 0.28) - 1
  )
  np.testing.assert_allclose(bend_cost(state[:, 19 + AXES])[11:], expected)
  assert not bend_cost(state[15:, 19 + AXES]).any()
  with pytest.raises(ValueError, match="consecutive"):
    dynamics(np.delete(w["body_state_ns"], 4), np.delete(state, 4, axis=0))


def test_offline_failure_and_units_each_penalty_once():
  ep, w = stream(15)
  w["failed"][-1] = True
  w["raw_acceleration"][:, 0] = 30
  w["selected_acceleration"] = np.zeros((15, 16))
  w["receipt"][:, 2] = 10000
  w["waist_effort_nm"][:, :2] = [8, -20]
  w["body_state"][:, 1] = 0.0125
  w["body_state"][:, 38] = 0.18
  w["body_state"][:, 45] = 0.18
  out = rescore(ep, w, LIMITS, np.full(16, 30))
  terms = out["weighted"]
  for name, val in {
    "waist_effort": -0.12,
    "low_pitch": -0.3,
    "large_error": -0.18 * (np.sqrt(2) - 1),
    "acceleration_mismatch": -0.75,
  }.items():
    np.testing.assert_allclose(terms[name][:-1], val)
  assert out["total"][-1] == -10.75 and out["common"][-1] == -10
  assert not any(
    terms[k][-1] for k in terms.keys() - {"failure", "acceleration_mismatch"}
  )
  assert abs(out["residual"]).max() < CFG["b0_atol"]
  rows = list(contributions({}, out, 0, 15))
  assert sum(row["weighted_sum"] for row in rows) == pytest.approx(out["total"].sum())


def test_masks_interpolate_source_and_exclude_300ms_tail():
  ep, w = stream(63)
  ep.stamp_ns = np.array([0, 2500000, 10000000, 15000000])
  ep.poses = ep.poses[:4]
  ep.poses[1, 1] = np.nan
  ep.poses[1, 0, 0] = 0.01
  w["body_state"][1, 38] = 0.02
  score = rescore(ep, w, LIMITS, np.ones(16))
  assert score["weighted"]["position"][0] == pytest.approx(1)
  assert score["weighted"]["velocity"][:2].sum() == 0
  assert score["ref"][2, :, 11].all() and not score["ref"][3:, :, 7].any()
  assert not score["weighted"]["position"][3:].any()
  w["body_state"][6, 3] = np.nan
  cut = prefix(w)
  assert len(cut["receipt"]) == 5 and len(cut["body_state"]) == 6
  with pytest.raises(ValueError):
    rescore(ep, w, LIMITS, np.ones(16))


def test_fixed_input_is_explicit_synthetic_and_causal(tmp_path, monkeypatch):
  ep, w = stream(5)
  path = tmp_path / "synthetic.npz"
  np.savez(
    path,
    source=SOURCE,
    stamp_ns=ep.stamp_ns,
    available_ns=ep.stamp_ns,
    poses=ep.poses,
    q0=w["body_state"][0, :19],
    v0=np.zeros(19),
  )
  buf = load_synthetic(path).buffer()
  for k in range(6):
    assert [a.index for a in buf.advance(k * CONTROL_NS)] == [k]
  row = dict(
    id="example",
    input=str(path),
    input_sha256=commands.sha(path),
    split="synthetic",
    ticks=65,
  )
  limits = np.tile([-1, 1], (19, 1))
  assert commands.Sampler(tmp_path, limits, 42, [row]).draw(0).row == row
  monkeypatch.setattr(commands, "train_rows", lambda _: [row])
  with pytest.raises(ValueError, match="cannot enter Train"):
    commands.Sampler(tmp_path, limits, 42).draw(0)


def test_scenarios_include_all_speeds_three_cycles_and_true_offsets():
  g = Geometry()
  suite = list(motions(g))
  assert len(suite) == 25
  assert {s["scenario"] for s, *_ in suite} == {f"S{i:02}" for i in range(1, 9)}
  for s, q, p, w in suite:
    params = s["parameters"]
    if s["scenario"] == "S08":
      assert mt.norm(g.fk(q)[0, :3] - p[0, 0, :3]) * 1000 == pytest.approx(
        params["offset_mm"], abs=1e-4
      )
    if s["scenario"] == "S02":
      a, b = s["windows"]["cruise"]
      v, _ = mt.velocity(p[a : b + 1, s["moving"][0]])
      np.testing.assert_allclose(mt.norm(v), params["speed_mm_s"])
    if s["scenario"] == "S03":
      a, b = s["windows"]["cycles"]
      assert (b - a) * params["hz"] == 600
    if s["scenario"] == "S07":
      np.testing.assert_allclose(
        p[:, 1 - s["moving"][0]], np.tile(p[0, 1 - s["moving"][0]], (len(p), 1))
      )
      assert np.ptp(w[:, 1]) > 0.2
  assert ramp(2, 0.2, 0.8, 0.2) == pytest.approx(1.0)


def test_pair_decision_needs_engineering_dominance():
  a = dict(
    case="S01_a",
    scenario="S01",
    window="hold",
    controller="A1",
    sync_mm=1.0,
    sync_deg=1.0,
    jitter_mm=0.2,
    failed=False,
    reward=0.5,
    common_reward=0.6,
    **dict.fromkeys(b0.ACTIVE, 0.0),
  )
  b = dict(a, controller="H50", sync_mm=3.0, reward=0.6)
  assert compare(a, b, CFG)["verdict"] == "opposite"
  assert compare(a, dict(b, jitter_mm=0.05), CFG)["verdict"] == "tradeoff"
  assert compare(a, dict(b, reward=0.3), CFG)["verdict"] == "consistent"
  assert compare(a, dict(b, failed=True), CFG)["verdict"] == "failure"
  assert compare(a, dict(b, sync_mm=1.0), CFG)["verdict"] == "tie"


def test_measured_reversal_and_window_alignment():
  time = (np.arange(101) - 40) * 0.005
  target, observed = poses(101), poses(101)
  target[:, 0] = -(time**2)
  observed[:, 0] = -((time - 0.035) ** 2) - 0.003
  turn = mt.reversal(target, observed, 40, 20, 90)
  assert turn["reversal_lag_ms"] == pytest.approx(35)
  assert turn["cut_mm"] == pytest.approx(3)
  assert turn["extra_reversals"] == 0
  values = np.zeros((90, 2))
  values[10:30, 1] = -2
  peak = mt.joint_window(values, ("yaw", "pitch"), 201, 20)
  assert peak["short_start_ms"] == 1050 and peak["short_rms"] == pytest.approx(
    np.sqrt(2)
  )
  assert peak["peak_axis"] == "pitch" and peak["peak_ms"] == 1055


def test_duplicate_clock_and_unknown_synthetic_source_rejected(tmp_path):
  ep, w = stream(3)
  f = tmp_path / "times.npz"
  fields = dict(
    stamp_ns=ep.stamp_ns,
    available_ns=ep.stamp_ns,
    poses=ep.poses,
    q0=w["body_state"][0, :19],
    v0=np.zeros(19),
  )
  np.savez(f, source="measured", allow_pickle=False, **fields)
  with pytest.raises(ValueError, match="Unknown synthetic"):
    load_synthetic(f)
  ep.stamp_ns[2] = ep.stamp_ns[1]
  np.savez(f, source=SOURCE, allow_pickle=False, **fields)
  with pytest.raises(ValueError, match="Invalid synthetic"):
    load_synthetic(f)
  w["decision_ns"] = w["decision_ns"][:-1]
  with pytest.raises(ValueError, match="T actions"):
    rescore(ep, w, LIMITS, np.ones(16))


def test_b0_dynamic_penalties_match_independent_units():
  ep, w = stream(20)
  t = np.arange(21)
  v = (t[:, None] ** 2) * np.linspace(0.00001, 0.0001, 16)
  w["body_state"][:, 19 + AXES] = v
  score = rescore(ep, w, LIMITS, np.ones(16))

  def direct(x, waist, arms):
    return 0.25 * (np.sqrt(1 + (x[:, :2] / waist) ** 2) - 1).mean(1) + 0.75 * (
      np.sqrt(1 + (x[:, 2:] / arms) ** 2) - 1
    ).mean(1)

  j = (v[2:] - 2 * v[1:-1] + v[:-2]) / 0.005**2
  b = v[12:] - 2 * v[6:-6] + v[:-12]
  np.testing.assert_allclose(
    score["weighted"]["state_jerk"], np.r_[0, -0.12 * direct(j, 150, 500)], atol=1e-12
  )
  np.testing.assert_allclose(
    score["weighted"]["velocity_bend"],
    np.r_[np.zeros(11), -0.25 * direct(b, 0.034, 0.28)],
    atol=1e-12,
  )
  assert score["masks"]["velocity_bend"].sum() == 9
  w["waist_effort_nm"][2, 1] = np.nan
  with pytest.raises(FloatingPointError):
    rescore(ep, w, LIMITS, np.ones(16))
