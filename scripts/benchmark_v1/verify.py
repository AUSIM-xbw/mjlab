"""Independent reconstruction with scipy Slerp and fresh P1 forward kinematics."""

import importlib.metadata as md
import platform
from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_teleop.standard_motion.cases import Geometry

from .common import (
  DT,
  HANDS,
  angle,
  episode,
  load,
  norm,
  read,
  rows,
  sha,
  table,
  wavepath,
)
from .run import manifest, result_dir, signature, validate


def eligibility(w, caps, count):
  rule = DetachmentRule.from_config()
  m = min(count, len(w["decision_ns"]) - 29)
  obs = w["body_state"][1 : m + 1, AXES]
  q, v, _, a = w["receipt"][:m].transpose(1, 0, 2)
  ok = w["admitted"][:m] & ~w["bypass"][:m] & ~w["guard"][:m] & ~w["failed"][:m]
  if "ik_result" in w:
    ok &= w["ik_admitted"][:m] & (w["ik_result"][:m] != 3)
  for z in (q, obs):
    ok &= np.all(
      (z >= np.array(caps["q_lower_rad"]) - 1.0e-6)
      & (z <= np.array(caps["q_upper_rad"]) + 1.0e-6),
      1,
    )
  ok &= np.all(abs(v) <= np.array(caps["velocity_rad_s"]) + 1.0e-7, 1) & np.all(
    abs(a) <= np.array(caps["acceleration_rad_s2"]) + 1.0e-7, 1
  )
  return ok & ~rule.sustained(rule.axis_mask(q, v, obs)).any(1)


def sample(g, ep, w, mask, tau, scored):
  n = len(mask)
  s = w["body_state"]
  fk = s[:, 38:52].reshape(-1, 2, 7)
  step = 200 // int(scored["hz"])
  j = HANDS.index(scored["hand"])
  ids = np.flatnonzero(mask & (np.arange(n) % step == 0))
  check = np.unique(np.linspace(0, n - 1, 9, dtype=int))
  poses = np.stack([g.fk(q[:19])[:2] for q in s[check]])
  mm = (norm(poses[:, :, :3] - fk[check, :, :3]) * 1000).max()
  deg = angle(poses[:, :, 3:], fk[check, :, 3:]).max()
  assert mm < 0.005 and deg < 0.003
  assert len(ids) == int(scored["ticks"])
  row = dict(
    controller=scored["controller"],
    id=scored["id"],
    suite=scored["suite"],
    hand=scored["hand"],
    ticks=len(ids),
    fk_mm=mm,
    fk_deg=deg,
  )
  if not len(ids):
    assert not scored["M2"] and not scored["M3"]
    return dict(row, empty_preserved=True)
  t = np.arange(len(fk)) * 5
  x = ids * 5 + tau
  actual = np.column_stack([np.interp(x, t, fk[:, j, k]) for k in range(3)])
  M2 = np.linalg.norm(actual - ep.poses[ids, j, :3], axis=1).mean() * 1000
  r = Slerp(t, Rotation.from_quat(fk[:, j, 3:]))(x)
  M3 = np.degrees(
    (r.inv() * Rotation.from_quat(ep.poses[ids, j, 3:])).magnitude()
  ).mean()
  offsets = abs(
    np.array([M2, M3]) - np.array([float(scored["M2"]), float(scored["M3"])])
  )
  assert (offsets < 1.0e-5).all(), (scored, offsets)
  return dict(row, M2=M2, M3=M3, delta_mm=offsets[0], delta_deg=offsets[1])


def version(k):
  import importlib

  module = importlib.import_module(k.replace("-", "_"))
  value = getattr(module, "__version__", None)
  if value is None:
    value = md.version(k)
  return dict(version=str(value), file=str(module.__file__))


def verify(folder, dest, models, cases, output, *, limits=None):
  m = manifest(folder)
  result = result_dir(dest, models, cases, m)
  tables = result / "tables"
  mat = rows(tables / "matrix.csv")
  scores = {
    (z["id"], z["controller"], z["hand"]): z
    for z in rows(tables / "hands.csv")
    if z["domain"] == "common" and z["primary"] == "True"
  }
  expected = {(x["id"], model) for model in models for x in cases}
  assert len(mat) == len(expected) and expected == {
    (x["id"], x["controller"]) for x in mat
  }
  assert len(scores) == len(expected) * 2
  counts = read(result / "counts.json")
  for name, total in [
    ("windows", sum(len(c["windows"]) + 1 for c in cases) * 2),
    ("local", sum(len(range(0, c["samples"] - 159, 80)) for c in cases) * 4),
    ("hands", sum(2 if c["suite"] == "B1" else 1 for c in cases) * 8),
  ]:
    assert counts[name] == total * len(models), (name, total, counts[name])
  flips = (
    sum(len(c["parameters"]["reversals"]) for c in cases if c["scenario"] == "S05")
    * 2
    * len(models)
  )
  actual = (
    sum(x["suite"] == "B2" for x in rows(tables / "Q6.csv")) if counts.get("Q6") else 0
  )
  assert actual == flips
  for name, key, n in [
    ("Q5", "S04", sum(c["scenario"] == "S04" for c in cases)),
    ("Q8", "recovery", sum("recovery" in c["windows"] for c in cases)),
  ]:
    data = rows(tables / (name + ".csv")) if counts.get(name) else []
    assert (
      sum(
        x.get("reference") == "planned_static"
        if key == "recovery"
        else x["scenario"] == key
        for x in data
      )
      == n * len(models) * 2
    )
  g = Geometry()
  spot = []
  evidence = []
  groups = {}
  summaries = []
  raw = cases + [c for c in m["cases"] if c["suite"] == "Calibration8"]
  chosen = {
    "S08_100mm",
    "S01_control",
    "S08_continuous100_L",
    "S05_1.25Hz",
    "S03_r_Z_1Hz",
    "570000",
    "B3_05_speed",
    "B3_random1",
    "B4_dynamic_L_stress",
    "B4_far_R",
    "2950000",
    "S05_0.5Hz",
    "B4_high_R",
    "B4_twist_L",
    "B4_conflict_R",
  }
  for suite in {x["suite"] for x in cases}:
    chosen.add(next(c["id"] for c in cases if c["suite"] == suite))
  chosen.update(x["id"] for x in mat if x["complete"] != "True")
  locks = {model: read(dest / "calibration" / f"{model}.json") for model in models}
  sig = {model: signature(folder, dest, model) for model in models}
  for model in models:
    groups[model] = {
      s: dict(
        Counter(
          x["execution"] for x in mat if x["controller"] == model and x["suite"] == s
        )
      )
      for s in sorted({x["suite"] for x in cases})
    }
    fits = rows(dest / "calibration" / f"{model}-fits.csv")
    means = [
      np.mean(
        [
          float(x["ms"])
          for x in fits
          if x["hand"] == h and x["channel"] == ch and x["status"] == "identified"
        ]
      )
      for h in HANDS
      for ch in "pr"
    ]
    assert (
      abs(np.mean(means) - locks[model]["tau_ms"]) < 1.0e-8
      and locks[model]["signature"] == sig[model]
    )
  for c in raw:
    ep = episode(folder, c)
    samples = c["samples"]
    key = c["id"]
    ww = {}
    masks = []
    assert samples == len(ep.stamp_ns)
    for model in models:
      assert validate(folder, dest, model, c, sig[model])
      p = wavepath(dest, model, c)
      z = read(p.with_suffix(".json"))
      if model == "H50":
        assert z["teacher_calls"] == 0
      if c["suite"] == "Calibration8":
        assert z["complete"] and locks[model]["source"][key] == z["sha256"]
      w = ww[model] = load(p)
      t = w["decision_ns"]
      k = len(t)
      assert np.array_equal(t, np.arange(k) * DT)
      assert np.array_equal(w["body_state_ns"], np.arange(k + 1) * DT)
      assert (w["reference_ns"] <= t[:, None]).all() and (
        w["last_source_ns"] <= t
      ).all()
      assert not (w["preview_count"] > 5).any()
      assert w["outer_reason"].shape == (samples,)
      assert (w["native_preview"] == 0).astype(bool)[~w["bypass"]].sum() == 0
      receipt = w["receipt"]
      b = w["bypass"]
      np.testing.assert_allclose(receipt[b, 0], w["pre"][b, 0], atol=1.0e-9)
      from .run import h50_runtime

      if h50_runtime(dest, model):
        np.testing.assert_allclose(receipt[b][:, [1, 3]], 0, atol=1e-12, rtol=0)
      else:
        assert not receipt[b][:, [1, 3]].any()
      if k > 1:
        np.testing.assert_allclose(
          w["pre"][1:], receipt[:-1][:, [0, 1, 3]], atol=1.0e-9
        )
      sel = w["period_ns"] == DT
      x, v = w["effective_start"].transpose(1, 0, 2)
      q, u, _, a = receipt.transpose(1, 0, 2)
      dq = abs(q - x - 0.0025 * (u + v))[sel].max(initial=0)
      dv = abs(u - v - 0.005 * a)[sel].max(initial=0)
      assert max(dq, dv) < 1.0e-6, (key, model, dq, dv)
      delta_q = max(abs(ep.q0 - w["body_state"][0, :19]))
      delta_v = max(abs(ep.v0 - w["body_state"][0, 19:38]))
      evidence.append(
        dict(
          controller=model,
          suite=c["suite"],
          id=key,
          input_sha256=c["input_sha256"],
          wave=p,
          sha256=z["sha256"],
          signature=z["signature"],
          complete=z["complete"],
          ticks=k,
          expected=c["ticks"],
          max_q=dq,
          max_v=dv,
          reset_q=delta_q,
          reset_v=delta_v,
          reason=z["reason"],
          last_feedback_ms=k * 5,
          full_hold=int(b.sum()),
          outer_rejected=int(np.count_nonzero(w["outer_reason"])),
          future_reads=int((w["reference_ns"] > t[:, None]).sum()),
          teacher_calls=z["teacher_calls"],
        )
      )
      if key in chosen:
        masks.append(eligibility(w, (limits or {}).get(model, m["limits"]), samples))
    if len(models) == 2:
      np.testing.assert_array_equal(
        ww[models[0]]["outer_reason"], ww[models[1]]["outer_reason"]
      )
      np.testing.assert_allclose(
        ww[models[0]]["body_state"][0], ww[models[1]]["body_state"][0], atol=2.0e-6
      )
    if key in chosen:
      k = min(map(len, masks))
      mask = np.all(np.stack([x[:k] for x in masks]), axis=0)
      for model in models:
        for h in HANDS:
          spot.append(
            sample(
              g, ep, ww[model], mask, locks[model]["tau_ms"], scores[key, model, h]
            )
          )
  table(output / "tables/recomputed.csv", spot)
  table(output / "manifests/physical.csv", evidence)
  for model in models:
    for suite in sorted({c["suite"] for c in raw}):
      z = [x for x in evidence if x["controller"] == model and x["suite"] == suite]
      expected = sum(c["suite"] == suite for c in raw)
      assert len(z) == expected
      summaries.append(
        dict(
          controller=model,
          suite=suite,
          expected=expected,
          actual=len(z),
          full=sum(x["complete"] for x in z),
          ticks=sum(x["ticks"] for x in z),
          target=sum(x["expected"] for x in z),
          early=sum(not x["complete"] for x in z),
          not_received=groups[model].get(suite, {}).get("not_received", 0),
          partial=groups[model].get(suite, {}).get("partial_admission", 0),
        )
      )
  table(output / "tables/denominators.csv", summaries)
  return dict(
    version=m["version"],
    manifest_sha256=sha(folder / "manifest.json"),
    L2_expected=len(raw) * len(models),
    actual=len(evidence),
    by_controller=summaries,
    states=groups,
    locks=locks,
    counts=counts,
    hand_primary=len(scores),
    S05_turns=actual,
    spot_checks=len(spot),
    spot_cases=sorted({x["id"] for x in spot}),
    max_recomputed_mm=max((x.get("delta_mm", 0) for x in spot), default=None),
    max_recomputed_deg=max((x.get("delta_deg", 0) for x in spot), default=None),
    max_integrator_q=max(x["max_q"] for x in evidence),
    max_integrator_v=max(x["max_v"] for x in evidence),
    max_reset_delta_q=max(x["reset_q"] for x in evidence),
    max_reset_delta_v=max(x["reset_v"] for x in evidence),
    isolation=m["isolation"],
    H50_teacher_calls=sum(
      x["teacher_calls"] for x in evidence if x["controller"] == "H50"
    ),
    old_wave_reads=0,
    source="new physics with signed current run only",
    future_reads=sum(x["future_reads"] for x in evidence),
    training=False,
    randomization=False,
    normalization_updates=0,
    test_opened=False,
    python=platform.python_version(),
    packages={
      k: version(k)
      for k in [
        "numpy",
        "scipy",
        "torch",
        "mujoco",
        "mujoco-warp",
        "rosbags",
        "matplotlib",
      ]
    },
  )
