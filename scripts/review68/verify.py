"""Verify published reductions against raw feedback and an independent scorer."""

import csv
import gzip
from collections import defaultdict

import numpy as np
from mz2603_candidate import verify_binding
from mz2603_mlp_score import measure
from scipy.spatial.transform import Rotation, Slerp

from mjlab.tasks.mz2603_distillation.commands import AXES, FRAME_BODIES
from mjlab.tasks.mz2603_teleop.standard_motion.cases import Geometry

from .shared import (
  DT,
  METRICS,
  ROLES,
  ROOT,
  SIDES,
  check,
  input_data,
  load,
  names,
  read,
  read_table,
  save,
  sealed,
  sha,
  table,
  verify_record,
  wave_path,
)


def historical(m, review):
  """Only compare an exact release. No values from these CSVs enter scoring."""
  policy = ROOT / "reports/mz2603_buffer68_20261214"
  teacher = ROOT / "reports/mz2603_teacher_a1_union_20261215"
  base = read(policy / "policies/recipe.json")
  locked = {x["id"]: x for x in read(policy / "evidence/inputs.json")}
  for role in ROLES:
    model = m["models"][role]
    tag = model["name"]
    if tag == "A1":
      rows = [
        x
        for x in read_table(teacher / "evidence/tracks.csv")
        if x["variant"] == "A1-4992b2d9"
      ]
      overall = next(
        x
        for x in read_table(teacher / "evidence/comparison.csv")
        if x["variant"] == "A1-4992b2d9"
      )
      if model["sha256"] != overall["lib_sha256"]:
        raise ValueError("A1 identity")
    elif tag in ("H50", "Mirror_288"):
      if model["sha256"] not in (
        base["models"][tag]["sha256"],
        base["assets"]["selected.pt"] if tag == "H50" else "",
      ):
        raise ValueError("Policy identity")
      archive = read(policy / f"evidence/metrics/{tag}.json")
      rows, overall = archive["tracks"], archive["summary"]
      if overall["sha256"] != base["models"][tag]["sha256"]:
        raise ValueError("Archive mismatch")
    else:
      continue
    history = {(x["session"], int(x["id"])): x for x in rows}
    if len(history) != 68:
      raise ValueError("Historical coverage")
    for new in review["tracks"] + (
      review["summary"] if len(review["matrix"]) == 204 else []
    ):
      if new["scope"] != "official" or new["controller"] != tag:
        continue
      idx = new.get("id")
      old = overall if idx is None else history[new["session"], idx]
      if idx is not None and locked[idx]["input_sha256"] != new["input_sha256"]:
        raise ValueError("Source mismatch")
      prefix = "" if new["hand"] == "both" else new["hand"] + "_"
      item = dict(
        controller=tag, hand=new["hand"], id=idx or "ALL", session=new.get("session")
      )
      for metric in METRICS:
        prior = float(old[prefix + metric])
        item[metric] = new[metric]
        item["old_" + metric] = prior
        item["change_" + metric] = None if new[metric] is None else new[metric] - prior
      yield item


def source_check(data):
  raw = data["original_poses"]
  poses = data["poses"]
  np.testing.assert_array_equal(raw, poses[::4])
  clock = np.arange(len(poses)) * DT
  for key in ("target_stamp_ns", "target_available_ns"):
    np.testing.assert_array_equal(data[key] - data["initial_stamp_ns"], clock)
    np.testing.assert_array_equal(data["original_" + key], data[key][::4])
  if str(data["frame_id"]) != "base_link" or list(data["frame_names"]) != [
    "left_hand",
    "right_hand",
  ]:
    raise ValueError("Target frame")
  for h in range(2):
    times = clock[::4]
    for j in range(3):
      np.testing.assert_allclose(
        poses[:, h, j], np.interp(clock, times, raw[:, h, j]), atol=1e-12
      )
    reference = Slerp(times, Rotation.from_quat(raw[:, h, 3:]))(clock)
    magnitude = (reference.inv() * Rotation.from_quat(poses[:, h, 3:])).magnitude()
    if magnitude.max() > 1e-9:
      raise ValueError("Interpolation")


def named_scores(x, lag):
  return dict(zip(METRICS, (*x.mean(0), lag), strict=True))


def close(x, y, tolerance):
  if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
    raise ValueError("Nonfinite proof")
  delta = float(np.max(abs(np.asarray(x) - np.asarray(y))))
  if delta > tolerance:
    raise ValueError(f"Mismatch {delta} > {tolerance}")
  return delta


def verify(run, out):
  info = sealed(run / "physical.json")
  manifest = sealed(run / "manifest.json")
  check(run / "manifest.json", info["manifest"])
  products = sealed(out / "products.json")
  for name, digest in products["files"].items():
    check(out / name, digest)
  review = read(out / "review.json")
  for name, digest in manifest["contract"]["sources"].items():
    check(ROOT / name, digest)
  for mdl in manifest["models"].values():
    check(mdl["path"], mdl["sha256"])
  proof = info["proof"]
  verify_binding(manifest["models"]["candidate"], proof)
  while proof:
    if (
      proof["before"] != proof["after"]
      or proof["inference_before"] != proof["inference_after"]
      or proof["after"]["updates"]
      or proof["after"]["iteration"]
    ):
      raise ValueError("Weights changed")
    proof = proof.get("reference")
  if FRAME_BODIES[:3] != ("base_link", "Larm09_link", "Rarm09_link"):
    raise ValueError("Wrist convention")
  geometry = Geometry()
  only = read(out / "analysis.json")["id"]
  rows = [r for r in manifest["rows"] if only is None or r["id"] == only]
  plan = {
    (r["session"], r["id"], r["input_sha256"], name)
    for r in rows
    for name in names(manifest)
  }
  actual = {
    (a["session"], a["id"], a["input_sha256"], a["controller"])
    for a in review["matrix"]
  }
  if (
    plan != actual
    or len(plan) != len(review["matrix"])
    or len(plan) != (204 if only is None else 3)
  ):
    raise ValueError("Incomplete matrix")
  if only is None and (
    len({r["session"] for r in rows}),
    sum(r["knots"] for r in rows),
    sum(r["samples"] for r in rows),
  ) != (67, 217857, 871224):
    raise ValueError("Incomplete sources")
  joints = {
    (int(x["id"]), x["controller"], x["group"], x["metric"]): float(x["rms"])
    for x in read_table(out / "joints.csv")
  }
  track = {
    (a["controller"], a["id"], a["hand"]): a
    for a in review["tracks"]
    if a["scope"] == "official"
  }
  aggregated = defaultdict(list)
  delays = defaultdict(list)
  maxima = defaultdict(float)
  n_fk = 0
  n_scores = 0
  smoke = {}
  step_count = 0
  derived = {int(r["id"]): r["sha256"] for r in read_table(out / "derived.csv")}
  for row in rows:
    idx = row["id"]
    z = input_data(row)
    source_check(z)
    data = load(check(out / f"derived/{idx}.npz", derived[idx]))
    initial = []
    for role, tag in zip(ROLES, names(manifest), strict=True):
      meta = verify_record(run / "waves", manifest, role, row)
      if info["records"][role][str(idx)] != meta:
        raise ValueError("Replaced wave")
      w = load(wave_path(run / "waves", role, row))
      n = meta["ticks"]
      step_count += n
      if len(w["receipt"]) != n or (
        meta["complete"] and (n != row["ticks"] or w["failed"].any())
      ):
        raise ValueError("Incorrect terminal status")
      np.testing.assert_array_equal(w["body_state_ns"], np.arange(n + 1) * DT)
      np.testing.assert_array_equal(w["decision_ns"], np.arange(n) * DT)
      state = w["body_state"].astype(float)
      initial.append(state[0])
      maxima["reset"] = max(
        maxima["reset"], close(state[0, :38], np.r_[row["q0"], row["v0"]], 2e-6)
      )
      if idx == info["smoke"] and (run / "smoke" / role).exists():
        one = load(wave_path(run / "smoke", role, row))
        smoke[tag] = {
          k: close(one[k], w[k], 1e-5)
          for k in ("body_state", "receipt", "raw_acceleration", "waist_effort_nm")
        }
      if not meta["complete"]:
        continue
      for i in np.unique(np.linspace(0, n, 17, dtype=int)):
        expected = geometry.fk(state[i, :19])[:2]
        wrist = state[i, 38:52].reshape(2, 7)
        d = 1000 * np.linalg.norm(expected[:, :3] - wrist[:, :3], axis=1)
        angle = np.degrees(
          (
            Rotation.from_quat(expected[:, 3:]).inv() * Rotation.from_quat(wrist[:, 3:])
          ).magnitude()
        )
        maxima["fk_mm"] = max(maxima["fk_mm"], float(d.max()))
        maxima["fk_deg"] = max(maxima["fk_deg"], float(angle.max()))
        n_fk += 2
      if role == "teacher":
        np.testing.assert_array_equal(w["ik_stamp"], np.arange(row["samples"]) * DT)
        if w["teacher"][:, 272:].any():
          raise ValueError("MPC playback")
      else:
        if (w["host"][:, 0] > np.arange(n)).any():
          raise ValueError("Future packet")
        close(w["receipt"][:, 1] - w["pre"][:, 16:32], w["receipt"][:, 3] * 0.005, 1e-8)
        close(
          w["receipt"][:, 0] - w["pre"][:, :16],
          (w["receipt"][:, 1] + w["pre"][:, 16:32]) * 0.0025,
          1e-8,
        )
      for h, side in enumerate(SIDES):
        fk = state[:, 38 + 7 * h : 45 + 7 * h]
        lag, _, scores = measure(
          w["body_state_ns"][: row["samples"] : 4],
          z["original_poses"][:, h],
          w["body_state_ns"],
          fk,
        )
        if lag != track[tag, idx, side]["delay_ms"]:
          raise ValueError("Delay disagreement")
        n_scores += 1
        maxima["score_frame"] = max(
          maxima["score_frame"], close(scores, data[role + "_err"][::4, h], 1e-8)
        )
        for k, v in named_scores(scores, lag).items():
          maxima[k] = max(maxima[k], close(v, track[tag, idx, side][k], 1e-8))
        for key in ((tag, side), (tag, "both")):
          aggregated[key].append(scores)
          delays[key].append(lag)
      for group, sl in [
        ("waist", slice(0, 2)),
        ("left", slice(2, 9)),
        ("right", slice(9, 16)),
      ]:
        v = state[: row["samples"], 19 + AXES[sl]]
        for key, step in (("J5", 1), ("B30", 6)):
          x = v[step * 2 :] - 2 * v[step:-step] + v[: -step * 2]
          if key == "J5":
            x /= 0.005**2
          if len(x):
            maxima[key] = max(
              maxima[key],
              close(np.sqrt(np.mean(x**2)), joints[(idx, tag, group, key)], 1e-7),
            )
    np.testing.assert_array_equal(initial[0], initial[1])
    np.testing.assert_array_equal(initial[0], initial[2])
  if maxima["fk_mm"] > 0.005 or maxima["fk_deg"] > 0.002:
    raise ValueError(f"FK transform mismatch {maxima}")
  for r in review["summary"]:
    if r["scope"] == "official":
      key = (r["controller"], r["hand"])
      if aggregated[key]:
        for k, v in named_scores(
          np.concatenate(aggregated[key]), np.mean(delays[key])
        ).items():
          maxima["aggregate"] = max(maxima["aggregate"], close(r[k], v, 1e-8))
  history = list(historical(manifest, review))
  table(out / "history.csv", history)
  events = 0
  wanted = {x["event_id"] for x in review["clips"]}
  with gzip.open(out / "events.csv.gz", "rt") as f:
    end = {str(r["id"]): (r["samples"] - 1) * 5 for r in rows}
    for event in csv.DictReader(f):
      events += 1
      lo, hi, k = [int(event[x]) for x in ("start_ms", "end_ms", "worst_ms")]
      if not 0 <= lo <= k <= hi <= end[event["id"]]:
        raise ValueError(event["event_id"])
      wanted.discard(event["event_id"])
  if wanted or events != review["event_count"]:
    raise ValueError("Event index")
  site = sealed(out / "site.json")
  for name, digest in site["files"].items():
    check(out / name, digest)
  result = dict(
    manifest=info["manifest"],
    physical=sha(run / "physical.json"),
    products=sha(out / "products.json"),
    site=sha(out / "site.json"),
    runs=len(plan),
    steps=step_count,
    completed=sum(r["complete"] for r in review["matrix"]),
    failed=sum(not r["complete"] for r in review["matrix"]),
    wrist_samples=n_fk,
    independent_hand_scores=n_scores,
    max_difference=dict(maxima),
    history_rows=len(history),
    events=events,
    smoke_max=smoke,
    proof=info["proof"],
    verified_weights=True,
    training=False,
    source_frames=sum(r["knots"] for r in rows),
    control_frames=sum(r["samples"] for r in rows),
    segments=len(rows),
    sessions=len({r["session"] for r in rows}),
  )
  save(out / "verification.json", result)
  print(
    "Verified",
    len(plan),
    "runs",
    n_scores,
    "hand scores",
    events,
    "events",
    dict(maxima),
  )
