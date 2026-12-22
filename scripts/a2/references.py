"""Declared historical Train68 delay and common-knot comparisons. A2@P2 always denotes the teacher.

Source functions from the archived T06 t04/scores, t05_delay, t05_measure and t05_fixed.
Only paths, reference identity and per-controller caps differ.
"""

import os
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from benchmark_v1.common import DT, norm, table
from benchmark_v1.common import rows as read_table
from mz2603_mlp_score import NAMES, measure
from mz2603_rl_validation_score import measure_grid
from review68 import scoring
from review68.analysis import parameters
from review68.shared import (
  METRICS,
  SIDES,
  check,
  load,
  read,
  save,
  seal,
  sealed,
  sha,
  verify_record,
)
from scipy.spatial.transform import Rotation, Slerp
from t03.frames import transforms

from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_teleop import t03
from mjlab.tasks.mz2603_teleop.standard_motion.audit import prefix as wave_prefix

RUN = Path(os.environ["Z"])
MS = 1000000
CANDIDATES = np.arange(151)
OUT = RUN / "references/calibration"
TAG = "A2@P2"
BASE = RUN / "references"
TH = read(Path(__file__).resolve().parents[1] / "review68/thresholds.json")
COMPARE = (*METRICS[:-1], "tau_aligned_mm", "tau_aligned_deg")
END = {TAG}


@lru_cache(maxsize=1)
def std():
  return sealed(RUN / "standard/manifest.json")


@lru_cache(maxsize=1)
def limits():
  return DetachmentRule.from_config(), np.array(std()["acceleration_rad_s2"])


def directory(tag, suite):
  return (
    (BASE if tag == TAG else Path(os.environ[sys.argv[1]]) / "derived") / tag / suite
  )


def records(tag, suite):
  return read_table(directory(tag, suite) / "records.csv")


@lru_cache(maxsize=4)
def knots(tag, suite):
  return load(directory(tag, suite) / "knots.npz")


def controlled(w, rule, caps):
  q = w["body_state"][:, AXES].astype(float)
  cmd = w["receipt"]

  def inside(x):
    return ((x >= rule.lower - 1e-6) & (x <= rule.upper + 1e-6)).all(-1)

  ok = inside(q)
  normal = ok[:-1] & ok[1:] & inside(cmd[:, 0])
  for k, name in [(1, "velocity_rad_s"), (3, "acceleration_rad_s2")]:
    normal &= (abs(cmd[:, k]) <= np.asarray(caps[name]) + 1e-7).all(1)
  if "teacher" in w:
    return normal & ~w["failed"], (w["teacher"][:, 64:80] == 3).any(1)
  host = w["host"]
  normal &= ~w["failed"] & (host[:, 2] == 0) & (host[:, 1] != 7)
  return normal, host[:, 3].astype(bool)


def losses(t, target, valid, clock, fk, normal):
  # All 151 offsets must be in the same source segment and inside the
  # uninterrupted controlled interval ending at s. Never use an extra tail.
  start = t - 150 * MS
  first = np.maximum(0, np.searchsorted(t, start, side="right") - 1)
  split = np.r_[True, np.diff(t) > 40 * MS] | ~valid | np.r_[False, ~valid[:-1]]
  seg = split.cumsum()
  i = np.maximum(0, np.searchsorted(clock, start, side="right") - 1)
  j = np.searchsorted(clock, t).clip(0, len(normal))
  bad = np.r_[0, np.cumsum(~normal)]
  use = valid & (start >= max(t[0], clock[0])) & (t <= clock[-1])
  use &= (seg[first] == seg) & (bad[i] == bad[j])
  s = t[use]
  if not len(s):
    return 0, None
  p = np.column_stack([np.interp(s, clock, c) for c in fk.T])
  query = s[:, None] - CANDIDATES * MS
  loss = sum(
    (np.interp(query, t, c) - x[:, None]) ** 2
    for c, x in zip(target.T, p.T, strict=True)
  )
  return len(s), loss.mean(0)


def fit(tag):
  dest = OUT / tag
  dest.mkdir(exist_ok=True)
  rule = DetachmentRule.from_config()
  caps = sealed(RUN / "standard/manifest.json")
  root = RUN / "train68"
  fixed = sealed(Path(os.environ["T05"]) / "assets/fixed_train68.json")
  meta = sealed(root / "physical.json")["records"][
    "teacher" if tag == "A2@P2" else "candidate"
  ]
  waves = root / "waves" / ("teacher" if tag == "A2@P2" else "")
  groups = {"controlled": []}
  if tag == "H50":
    groups["including_guard"] = []
    groups["controlled_without_101537"] = []
  detail = []
  for row in fixed:
    idx = row["id"]
    m = meta[str(idx)]
    with np.load(Path(row["input"])) as ep:
      t = ep["original_target_stamp_ns"] - ep["target_available_ns"][0]
      target = ep["original_poses"][:, :2]
      valid = ep["original_target_valid"][:, :2].astype(bool)
    with np.load(check(waves / f"{idx}.npz", m["sha256"])) as w:
      clock = w["body_state_ns"]
      fk = w["body_state"][:, 38:52].reshape(-1, 2, 7).astype(float)
      ok, guard = controlled(w, rule, caps)
    for h, side in enumerate(SIDES):
      for mode in ["controlled", "including_guard"] if tag == "H50" else ["controlled"]:
        mask = ok & ~guard if mode == "controlled" else ok
        n, values = losses(t, target[:, h, :3], valid[:, h], clock, fk[:, h, :3], mask)
        info = dict(
          policy=tag,
          mask=mode,
          id=idx,
          hand=side,
          n=n,
          missing=n == 0,
          guard_ticks=guard.sum(),
          invalid_ticks=(~ok).sum(),
          source_frames=len(t),
          wave_sha256=m["sha256"],
          model_sha256=m["model_sha256"],
        )
        if n:
          groups[mode].append((n, values))
          if tag == "H50" and idx != 101537 and mode == "controlled":
            groups["controlled_without_101537"].append((n, values))
          info.update({f"loss_m2_{k:03}ms": v for k, v in enumerate(values)})
        detail.append(info)
  table(dest / "hands.csv", detail)
  result = {}
  curves = []
  for key, items in groups.items():
    counts, values = zip(*items, strict=True)
    avg = np.mean(values, axis=0)
    out = dict(
      policy=tag,
      mask=key,
      n_pairs=len(items),
      frames=sum(counts),
      missing_pairs=(134 if key.endswith("101537") else 136) - len(items),
    )
    curves.extend(dict(out, tau_ms=i, loss_m2=x) for i, x in enumerate(avg))
    result[key] = dict(out, tau_ms=int(np.argmin(avg)), loss_m2=avg.min())
  table(dest / "candidates.csv", curves)
  save(dest / "fit.json", result)
  print(result, flush=True)
  return result["controlled"]["tau_ms"]


def alignment(path, ep, wave, val):
  clock = wave["body_state_ns"]
  fk = wave["body_state"][:, 38:52].astype(float).reshape(-1, 2, 7)
  if not val:
    with np.load(path) as inp:
      times = inp["original_target_stamp_ns"] - inp["target_available_ns"][0]
      targets = inp["original_poses"][:, :2]
  result = {}
  for h, side in enumerate(("left", "right")):
    if val and len(fk) >= len(ep.poses) + 30:
      lag, errors, _ = measure_grid(ep.poses[:, h], fk[:, h])
    else:
      if val:
        times, targets = ep.stamp_ns[::4], ep.poses[::4, :2]
      lag, _, errors = measure(times, targets[:, h], clock, fk[:, h])
    result[side] = dict(
      frames=len(errors), delay_ms=lag, **dict(zip(NAMES, errors.mean(0), strict=True))
    )
  return result


def record(tag, suite, row, meta, arrays, n, hands):
  d = arrays
  w = d["b0_signed"][:n]
  means = dict(zip(t03.base.TERMS, w.mean(0), strict=True))
  means.update(dict.fromkeys(t03.NEW, 0.0))
  paired = sum(x["frames"] for x in hands.values())
  tracking = {
    k: sum(x[k] * x["frames"] for x in hands.values()) / paired for k in NAMES
  }
  for side, x in hands.items():
    tracking.update({side + "_" + key: v for key, v in x.items()})

  def rms2(key, skip=0):
    return np.sqrt(d[key][skip:n].mean())

  return dict(
    policy=tag,
    suite=suite,
    id=row["id"],
    session=row.get("session"),
    input_sha256=row["input_sha256"],
    model_sha256=meta["model_sha256"],
    wave_sha256=meta["sha256"],
    complete=meta["complete"],
    failure=meta["failure"],
    ticks=n,
    episode_ticks=len(d["totals"]),
    B0_TRACK=d["totals"][:n, 0].mean(dtype=float),
    B0_TRACK_with_tail=d["totals"][:, 0].mean(dtype=float),
    tracking_score=sum(means[k] for k in TRACK),
    **{"weighted_" + k: v for k, v in means.items()},
    frames=paired,
    delay_ms=np.mean([x["delay_ms"] for x in hands.values()]),
    **tracking,
    J5=rms2("jerk2", 1),
    B30=rms2("bend2", 11),
    yaw_rad=d["yaw"][:n].mean(),
    abs_yaw_rad=abs(d["yaw"][:n]).mean(),
    yaw_span_rad=np.ptp(d["yaw"][:n]),
    pitch_rad=d["pitch"][:n].mean(),
    pitch_span_rad=np.ptp(d["pitch"][:n]),
    abs_phi_rad=abs(d["phi"][:n]).mean(),
    left_phi_rad=d["phi"][:n, 0].mean(),
    right_phi_rad=d["phi"][:n, 1].mean(),
    elbow_mm=d["elbow"][:n].mean() * 1000,
    elbow_over420=(d["elbow"][:n].max(1) > 0.42).mean(),
    min_joint_gap_rad=d["joint_gap"][:n].min(),
    min_arm_gap_rad=d["arm_gap"][:n].min(),
    correction_rms=np.sqrt((d["correction_rms"][:n] ** 2).mean()),
    correction_peak=d["correction_peak"][:n].max(),
    corrected=d["corrected"][:n].mean(),
    guard=d["guard"][:n].mean(),
    contact=(d["contact"][:n] > 0).mean(),
    failed_ticks=int(d["failed"].sum()),
  )


def admissible(w, tag, suite, row):
  if suite == "validation68":
    return scoring.health(w, row, TH, *parameters())[2]
  rule, amax = limits()
  cmd = w["receipt"]
  q = w["body_state"][:, AXES]

  def inside(x):
    return ((x >= rule.lower - 1e-6) & (x <= rule.upper + 1e-6)).all(1)

  mask = inside(q)
  mask[1:] &= inside(cmd[:, 0]) & ~w["failed"]
  mask[1:] &= (abs(cmd[:, 1]) <= np.array(std()["velocity_rad_s"]) + 1e-7).all(1)
  mask[1:] &= (abs(cmd[:, 3]) <= amax + 1e-7).all(1)
  mask[1:] &= ~rule.sustained(rule.axis_mask(cmd[:, 0], cmd[:, 1], q[1:])).any(1)
  return mask


def knot_errors(w, tag, suite, row, ep, baseline, uniform):
  if suite == "validation68":
    target = ep.poses[::4, :2]
    source = ep.stamp_ns[::4]
  else:
    with np.load(row["input"]) as z:
      source = z["original_target_stamp_ns"] - z["target_available_ns"][0]
      target = z["original_poses"][:, :2]
  clock = w["body_state_ns"]
  valid = admissible(w, tag, suite, row)
  fk = w["body_state"][:, 38:52].reshape(-1, 2, 7).astype(float)
  use = np.isfinite(target).all(2) & (norm(target[:, :, 3:]) > 1e-8)
  use &= ((source >= 0) & (source + 150_000_000 <= clock[-1]))[:, None]
  data = np.full((len(source), 2, 6), np.nan)
  delay = np.full(2, np.nan)
  for h, side in enumerate(SIDES):
    if baseline[side + "_delay_ms"] in (None, ""):
      continue
    delay[h] = float(baseline[side + "_delay_ms"])
    xyz = fk[:, h, :3]
    rot = Slerp(clock * 1e-9, Rotation.from_quat(fk[:, h, 3:]))
    mask = use[:, h].copy()
    for j, d in enumerate((0, delay[h], uniform)):
      if d is None:
        continue
      t = source + int(d) * 1_000_000
      a = (t // DT).clip(0, len(clock) - 1)
      b = ((t + DT - 1) // DT).clip(0, len(clock) - 1)
      good = mask & valid[a] & valid[b]
      if j == 0:
        mask &= good
      if good.any():
        s = t[good]
        pred = np.column_stack(
          [*[np.interp(s, clock, q) for q in xyz.T], rot(s * 1e-9).as_quat()]
        )
        data[good, h, j * 2 : j * 2 + 2] = scoring.error(target[good, h], pred)
  pitch = np.interp(source, clock, w["body_state"][:, AXES[1]]) >= 0.025
  return data, delay, use, source, pitch


def compare(first, second, suite, head, writer, pitch=False, others=()):
  a = knots(first, suite)
  b = knots(second, suite)
  uniform = first in END and second in END and suite == "validation68"
  recs = records(first, suite)
  other_tags = (second, *others)
  extra = [knots(q, suite) for q in others]
  for q in other_tags:
    assert [(r["id"], r["session"], r["input_sha256"]) for r in recs] == [
      (r["id"], r["session"], r["input_sha256"]) for r in records(q, suite)
    ]
  joint: list[dict] = []
  for rec in recs:
    idx = rec["id"]
    x, y = a["e" + idx], b["e" + idx]
    da, db = a["d" + idx], b["d" + idx]
    eligible = a["u" + idx].copy()
    for z in (b, *extra):
      if sys.argv[1] == "T05":
        # T05's original e,d,u archive is joined by session, id and input SHA.
        assert not pitch and not others and x.shape == y.shape
      else:
        assert np.array_equal(a["t" + idx], z["t" + idx])
      eligible &= z["u" + idx]
    pitch_mask = a["p" + idx] & b["p" + idx] if pitch else None
    for h, hand in enumerate(SIDES):
      values: dict = dict(
        head,
        suite=suite,
        id=idx,
        hand=hand,
        session=rec["session"],
        input_sha256=rec["input_sha256"],
        possible=int(eligible[:, h].sum()),
      )
      for j, scope in enumerate(("official", "uniform")):
        if j and not uniform:
          continue
        sl = slice(0, 4) if j == 0 else slice(4, 6)
        good = np.isfinite(x[:, h, sl]).all(1) & np.isfinite(y[:, h, sl]).all(1)
        if sys.argv[1] == "T05":
          assert not (good & ~eligible[:, h]).any()
        else:
          good &= eligible[:, h]
        for z in extra:
          good &= np.isfinite(z["e" + idx][:, h, sl]).all(1)
        if pitch:
          if not j:
            values["before_pitch"] = int(good.sum())
          good &= pitch_mask
        values[scope + "_frames"] = int(good.sum())
        for coeff, q in (("first_", x), ("second_", y)):
          z = q[good, h, sl].mean(0) if good.any() else [None] * len(COMPARE[sl])
          for name, v in zip(COMPARE[sl], z, strict=True):
            values[coeff + name] = v
        for name in COMPARE[sl]:
          values["delta_" + name] = (
            values["first_" + name] - values["second_" + name] if good.any() else None
          )
      for field_prefix, d in (("first_", da), ("second_", db)):
        values[field_prefix + "delay_ms"] = d[h] if np.isfinite(d[h]) else None
      values["delta_delay_ms"] = da[h] - db[h] if np.isfinite(da[h] + db[h]) else None
      for metric in COMPARE[4:]:
        for prefix in ("first_", "second_", "delta_"):
          values.setdefault(prefix + metric, None)
      values.setdefault("uniform_frames", None)
      if writer is not None:
        writer.append(values)
      joint.append(values)
  summary = []
  for side in (*SIDES, "both"):
    rr = [x for x in joint if side == "both" or x["hand"] == side]
    ok = [x for x in rr if x["official_frames"]]
    n = sum(x["official_frames"] for x in ok)
    total = sum(x["possible"] for x in rr)
    row = dict(
      head,
      suite=suite,
      hand=side,
      recordings=len({x["id"] for x in ok}),
      delay_hands=len(ok),
      unidentified_hands=sum(x["delta_delay_ms"] is None for x in rr),
      frames=n,
      possible=total,
      coverage=n / total if total else None,
      uniform_frames=sum(x["uniform_frames"] for x in rr) if uniform else None,
    )
    if pitch:
      row["before_pitch"] = sum(x["before_pitch"] for x in rr)
      row["retained_fraction"] = (
        n / row["before_pitch"] if row["before_pitch"] else None
      )
    for metric in (*COMPARE, "delay_ms"):
      if metric.startswith("tau_") and not uniform:
        continue
      mask = "uniform_frames" if metric.startswith("tau_") else "official_frames"
      used = [r for r in rr if r[mask] and r["delta_" + metric] is not None]
      if used:
        by_id = defaultdict(float)
        for x in used:
          by_id[x["id"]] += x["delta_" + metric] * (
            1 if metric == "delay_ms" else x[mask]
          )
        row["n_recordings_" + metric] = len(by_id)
        row["lower_recordings_" + metric] = sum(v < 0 for v in by_id.values())
        for label in ("first_", "second_", "delta_"):
          k = label + metric
          row[k] = np.average(
            [x[k] for x in used],
            weights=None if metric == "delay_ms" else [x[mask] for x in used],
          )
    summary.append(row)
  return summary


TRACK = ("position", "rotation", "velocity", "large_error")


def evaluate(suite, trial=False):
  root = RUN / suite
  m = sealed(root / "manifest.json")
  dst = directory(TAG, suite)
  dst.mkdir(parents=True, exist_ok=True)
  rows = m["rows"]
  if trial:
    rows = [
      r for r in rows if (root / "waves/teacher" / (str(r["id"]) + ".json")).exists()
    ][:2]
  meta = {
    str(row["id"]): verify_record(root / "waves", m, "teacher", row) for row in rows
  }
  if not trial:
    save(
      root / "physical.json",
      dict(manifest=sha(root / "manifest.json"), records=dict(teacher=meta)),
    )
    seal(root / "physical.json")
  uniform = None
  if suite == "train68" and not trial:
    OUT.mkdir(exist_ok=True, parents=True)
    fit(TAG)
  if suite == "validation68" and not trial:
    uniform = read(OUT / TAG / "fit.json")["controlled"]["tau_ms"]
  samples = {}
  results = []
  rule, amax = limits()
  for r in rows:
    uid = str(r["id"])
    e = read_npz(check(r["input"], r["input_sha256"]))
    w = wave_prefix(load(root / "waves/teacher" / (uid + ".npz")))
    hand = alignment(Path(r["input"]), e, w, suite == "validation68")
    score = t03.rescore("B0-P1", e, w, rule, amax)
    d = transforms(w, score["geometry"], score["ref"], rule)
    d["b0_signed"] = np.column_stack([score["weighted"][k] for k in t03.base.TERMS])
    d["totals"] = score["total"][:, None]
    n = min(int((e.stamp_ns.max() + DT - 1) // DT), len(d["totals"]))
    b = record(TAG, suite, r, meta[uid], d, n, hand)
    results.append(b)
    a, lag, valid, t, pitch = knot_errors(w, TAG, suite, r, e, b, uniform)
    for key, val in zip("edutp", (a, lag, valid, t, pitch), strict=True):
      samples[key + uid] = val
    if len(results) % 10 == 0:
      print("records", len(results))
  print(suite, len(rows))
  if trial:
    print(str(results[0])[:176])
    return
  table(dst / "records.csv", results)
  np.savez(dst / "knots.npz", **samples)
  save(
    dst / "summary.json",
    dict(
      suite=suite,
      recordings=len(rows),
      ticks=sum(x["ticks"] for x in results),
      complete=sum(x["complete"] for x in results),
      weighted={
        k: float(
          np.average(
            [x[k] for x in results],
            weights=[x["frames" if k in NAMES else "ticks"] for x in results],
          )
        )
        for k in [*NAMES, "B0_TRACK", "tracking_score"]
      },
    ),
  )


def pair(version):
  ref = Path(os.environ[version])
  rows = [
    r
    for r in read_table(ref / "tables/fixed_deltas.csv")
    if r["second"] == "A1" and r["available"] == "True" and r["hand"] == "both"
  ]
  old = sealed(Path(os.environ["T05"]) / "assets/fixed_train68.json")
  learn = {r["input_sha256"]: r for r in old}
  assert len(learn) == 68
  joined = []
  detail = []
  seen = set()
  for r in rows:
    tag, suite = r["first"], r["suite"]
    key = (r["group"], r["step"], suite, tag)
    if key in seen:
      continue
    seen.add(key)
    if r["uniform_frames"] != "":
      END.add(tag)
    head = dict(
      group=r["group"],
      step=r["step"],
      first=tag,
      second=TAG,
      physics_first="P1",
      physics_second="P2",
      reference=TAG,
      basis=r["basis"],
    )
    if suite == "train68":
      assert all(x["input_sha256"] in learn for x in records(tag, suite))
    for fast in (False,) if version == "T05" else (False, True):
      joined.extend(
        compare(tag, TAG, suite, dict(head, pitch_filter=fast), detail, pitch=fast)
      )
    if len(seen) % 20 == 0:
      print(version, "pairs", len(seen), "/", len(rows))
  assert len(seen) == len(rows)
  table(BASE / (version + "-paired.csv"), joined)
  table(BASE / (version + "-recordings.csv.gz"), detail)
  print("DONE", version, len(rows), len(joined))


if __name__ == "__main__":
  mode = sys.argv[1]
  if mode in ("T05", "T06"):
    pair(mode)
  else:
    evaluate(mode, len(sys.argv) > 2)
