"""Small offline checks. No weights, simulation, training data or browser required."""

import base64
import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES
from mjlab.tasks.mz2603_teleop.standard_motion.metrics import stopping


@pytest.fixture
def review(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  modules = (
    "analysis",
    "report",
    "mesh",
    "behaviors",
    "scoring",
    "shared",
    "targets",
    "events",
    "verify",
  )
  ns = SimpleNamespace(**{x: import_module("review68." + x) for x in modules})
  ns.cfg = ns.shared.read(ns.shared.HERE / "thresholds.json")
  return ns


def pose(n):
  x = np.zeros((n, 7))
  x[:, 6] = 1
  return x


@pytest.mark.parametrize("ms", [0, 37, 150])
def test_delay_brackets_and_endpoints(review, ms):
  p = pose(401)
  x = pose(461)
  p[:, 0] = np.arange(len(p)) * 0.005
  x[:, 0] = np.arange(len(x)) * 0.005 - ms * 0.001
  for z in (p, x):
    z[:, 3:] = Rotation.from_euler("z", z[:, 0]).as_quat()
  x[1::2, 3:] *= -1
  lag, errors = review.scoring.position_scores(p, x)
  assert lag == ms
  np.testing.assert_allclose(errors[:, 0], ms, atol=1e-10)
  np.testing.assert_allclose(errors[:, 2:], 0, atol=1e-9)
  assert review.scoring.shifted(x[:1], ms, 2).shape == (2, 7)
  assert np.isnan(review.scoring.shifted(x[:10], 5, 10)[-1]).all()
  delay, status = review.behaviors.local_delay(p, x, 0, 400, review.cfg["local"])
  assert (delay, status) == ((37, "identified") if ms == 37 else (None, "edge"))


def test_static_slerp_and_left_right(review):
  t = pose(241)
  p = np.stack([t, t], axis=1)
  p[:, 1, 1] = 0.15
  hand = review.targets.label(p, review.cfg)
  for x in hand:
    assert x["labels"]["hold"].sum() == 224
    assert not x["turns"] and not x["stops"]
    assert not x["labels"]["slow_steady"].any()
  assert review.behaviors.local_delay(t, pose(301), 0, 240, review.cfg["local"]) == (
    None,
    "unexcited",
  )
  rot = pose(2)
  rot[1, 3:] = Rotation.from_euler("z", 90, degrees=True).as_quat()
  rot[1, 3:] *= -1
  assert review.scoring.error(rot[:1], review.scoring.shifted(rot, 2, 1))[
    0, 1
  ] == pytest.approx(36)
  hold = review.behaviors.holding(t, p[:, 1], np.zeros((240, 3)), np.zeros(240))
  assert hold["bias_mm"] == pytest.approx(150)
  assert hold["jitter_mm"] == pytest.approx(0)


def test_reversal_crossings_and_noise(review):
  p = pose(201)
  p[:, 0] = np.r_[np.arange(101), np.arange(99, -1, -1)] * 0.002
  d = review.targets.target_hand(p, review.cfg)
  k, i, j, axis = d["turns"][0]
  assert abs(k - 100) < 10
  v = np.diff(p[i : j + 1, :3], axis=0) * 200000
  v[100 - i + 10 : 100 - i + 13, 0] *= -1
  measure = review.behaviors.turn_result(
    v, p[i : j + 1, :3], p[k, :3], axis, i, k, review.cfg
  )
  assert measure["extra_crossings"] == 2
  assert measure["confirmed_reverse_ms"] - measure["first_reverse_ms"] == 20
  band = review.targets.schmitt(
    np.r_[np.zeros(12), [120, 0] * 3, np.full(20, 120)], [100], 0.1, 8
  )
  assert band.sum() == 20


def test_slow_projection_near_stop_and_chase(review):
  v = np.zeros((56, 3))
  v[:, 0] = 100
  v[1:5, 0] = 0
  v[11:16] = [0, 130, 0]
  v[16] = [250, 80, 0]
  v[-5:] = 0
  direction = np.zeros_like(v)
  direction[:, 0] = 1
  s = np.full(len(v), 100.0)
  along, m = review.behaviors.project(v, direction, s)
  assert m["lateral_rms_mm_s"] > 0 and m["displacement_ratio"] < 1
  ok = np.ones(len(v), bool)
  flags = dict(guard=~ok, refused=~ok)
  flags["refused"][14] = True
  hand = dict(labels=dict(turn=~ok, linear_still=~ok))

  def hits(below):
    return list(
      review.behaviors.near_stops(ok, below, v, direction, hand, flags, review.cfg)
    )

  absolute = hits(np.linalg.norm(v, axis=1) < 35)
  relative = hits(along < s * 0.25)
  assert len(absolute) == 1 and len(relative) == 2
  assert relative[0]["duration_ms"] == 25 and not relative[0]["clean"]
  assert relative[0]["forward_peak_mm_s"] == 250
  assert relative[0]["speed_peak_mm_s"] > 250
  assert relative[-1]["speed_peak_mm_s"] is None
  ok[12] = False
  assert len(hits(along < s * 0.25)) == 1


def test_stop_reentry_short_window(review):
  p = pose(70)
  p[30:36, 0] = 0.015
  gate = review.cfg["settle"]
  row, _ = stopping(p[0], p, np.array([1, 0, 0]), gate)
  assert row["first_dwell_ms"] == 5
  assert row["settled_ms"] > 180
  assert row["re_exits"] == 1 and row["band_exits"] == 1
  assert row["overshoot_mm"] == pytest.approx(15)
  assert stopping(p[0], p[:10], np.ones(3), gate)[0]["stop_status"] == "short"
  assert review.behaviors.local_delay(p, p, 0, 6, review.cfg["local"])[0] is None


def test_joint_mask_missing_endpoint_and_no_frames(review):
  flags = {x: np.zeros(4, bool) for x in review.scoring.FLAGS}
  flags["state_limit"][1] = True
  flags["refused"][3] = True
  assert review.scoring.valid_mask(flags).tolist() == [True, False, True, False]
  streams = [
    dict(valid=np.ones(45, bool), trusted=np.ones(44, bool), lag=np.array([7, 0]))
    for _ in range(3)
  ]
  streams[2]["valid"][2] = False
  raw, mask, _ = review.scoring.common_masks(streams, 10)
  assert raw[0] and not mask[0, 0] and mask[0, 1]
  assert not mask[1, 0] and not mask[2].any()
  streams[0]["valid"][:] = False
  assert not review.scoring.common_masks(streams, 10)[1].any()
  assert review.scoring.describe(np.empty((0, 4)))["aligned_mm"] is None
  lag, err = review.scoring.position_scores(pose(41), pose(12))
  assert lag is None and np.isnan(err[12:]).all()


def test_duplicate_sessions_and_multilabel_coverage(review):
  data = pose(201)
  data[:, 0] = 0.001 * np.arange(201)
  inputs = np.stack((pose(201), data), axis=1)
  h = review.targets.label(inputs, review.cfg)
  assert h[0]["labels"]["held_hand"].any()
  for desc in h:
    for family in ["linear", "angular"]:
      masks = [desc["labels"][family + "_" + k] for k in review.targets.SPEED]
      np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones(200))
  coverage = [dict(hand="left", group="hold", seconds=1.0)]
  rows = [
    dict(
      controller="a",
      scope="raw",
      group="hold",
      hand="left",
      id=i,
      session="same",
      segments=1,
      ticks=100,
      position_mm=i,
    )
    for i in [1, 2]
  ]
  result = next(
    review.behaviors.aggregate(coverage, ["a"], rows, [], [], 200, review.cfg)
  )
  assert result["sessions"] == 1 and result["trajectories"] == 2
  assert result["position_mm"] == 1.5


def test_cache_identity_and_wave_replacement(review, tmp_path):
  x = review.shared
  model = dict(name="a", sha256="hash")
  contract = dict(inputs="clock and q0", sources="code", assets="physics", seed=42)
  key = x.cache_key(contract, model)
  for field in contract:
    assert key != x.cache_key(contract | {field: "changed"}, model)
  assert key != x.cache_key(contract, model | {"sha256": "changed"})
  row = dict(id=1, session="A", input_sha256="original")
  manifest = dict(contract=contract, models=dict(teacher=model))
  path = x.wave_path(tmp_path, "teacher", row)
  path.parent.mkdir()
  path.write_bytes(b"original")
  x.save(
    path.with_suffix(".json"),
    dict(
      row,
      controller="a",
      role="teacher",
      key=key,
      model_sha256="hash",
      sha256=x.sha(path),
    ),
  )
  x.verify_record(tmp_path, manifest, "teacher", row)
  with pytest.raises(ValueError):
    x.verify_record(tmp_path, manifest, "teacher", row | dict(session="B"))
  path.write_bytes(b"replacement")
  with pytest.raises(ValueError):
    x.verify_record(tmp_path, manifest, "teacher", row)


def test_event_boundaries_one_direction_and_diversity(review):
  windows = [
    dict(
      kind="window",
      id=i // 2,
      start_ms=0,
      end_ms=500,
      metric="metric",
      labels="hold",
      coverage=1,
      teacher=i,
      baseline=i,
      candidate=i - 1,
      delta=-1,
      hand="left",
    )
    for i in range(10)
  ]
  chosen = review.events.select(windows, review.cfg)
  winners = [x for x in chosen if x["category"] == "better"]
  assert len({x["id"] for x in winners}) == 3
  assert all(x["context_start_ms"] == 0 for x in chosen)
  assert not any(x["category"] == "worse" for x in chosen)
  assert not review.events.select([windows[0] | dict(coverage=0)], review.cfg)


def test_visual_rig_and_source_identity(review, tmp_path):
  scene = review.mesh.SCENE
  digest = {"scene.xml": review.shared.sha(scene)}
  meta = {"axes": JOINT_NAMES, "assets": {"teacher": {"sha256": digest}}}
  src = tmp_path / "manifest.json"
  review.shared.save(src, dict(contract=meta))
  review.mesh.pack(tmp_path)
  bundle = json.loads(
    (tmp_path / "robot.js").read_text().removeprefix("window.MZ2603=")
  )
  assert bundle["meshCount"] == 22
  assert bundle["triangles"] == 25937
  assert len(bundle["joints"]) == 19
  assert [bundle["joints"][i] for i in [0, 1, *range(3, 17)]] == list(JOINT_NAMES)
  names = {x["name"] for x in bundle["links"]}
  assert {"base_link", "Larm09_link", "Rarm09_link"} <= names
  for i, link in enumerate(bundle["links"]):
    assert link["parent"] < i
    for mesh in link["meshes"]:
      xyz = np.frombuffer(base64.b64decode(mesh["vertices"]), dtype="<f4")
      assert xyz.size == mesh["triangles"] * 18
      assert np.isfinite(xyz).all()
      assert np.max(abs(xyz.reshape(-1, 6)[:, :3])) < 2
  digest["scene.xml"] = "stale"
  review.shared.save(src, dict(contract=meta))
  with pytest.raises(ValueError, match="kinematics"):
    review.mesh.pack(tmp_path)


def test_overview_uses_measured_roll_and_head_up_to_failure(review):
  n = 102
  data = {"target": np.zeros((n, 2, 7))}
  data["target"][51, 0, 0] = 2
  for j in range(3):
    size = 63 if j == 1 else n
    data[f"{j}_pose"] = np.zeros((size, 14))
    data[f"{j}_q"] = np.arange(size * 16).reshape(size, 16).astype(float)
    data[f"{j}_aux"] = np.tile([0.03, 0.1, 0.2], (size, 1))
  result = review.report.overview(data)
  ticks = result["ticks"]
  assert {0, 51, 62, 101} <= set(ticks)
  for j, (dtype, shape, raw) in enumerate(result["joints"]):
    sample = np.frombuffer(base64.b64decode(raw), dtype=dtype).reshape(shape)
    full = np.column_stack((data[f"{j}_q"], data[f"{j}_aux"]))
    np.testing.assert_array_equal(sample, full[ticks[ticks < len(full)]])
