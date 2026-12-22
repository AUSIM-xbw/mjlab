"""Stream one frozen policy at a time. Keep full prefix signals and source mappings."""

import sys
from pathlib import Path

import numpy as np
from b0_track.reconcile import fk_check
from review68.shared import check, load, read, save, seal, sealed, sha, table

from mjlab.asset_zoo.robots.mz2603 import profile
from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_teleop import b0_track, t03
from mjlab.tasks.mz2603_teleop.posture import arm_angles, wrap, wrist_centers
from mjlab.tasks.mz2603_teleop.rewards import REACH_BAND_M
from mjlab.tasks.mz2603_teleop.standard_motion.audit import diagnostics, prefix
from mjlab.tasks.mz2603_teleop.standard_motion.cases import Geometry
from mjlab.tasks.mz2603_teleop.standard_motion.inputs import load_synthetic
from mjlab.tasks.mz2603_teleop.standard_motion.metrics import angle, norm
from mjlab.tasks.mz2603_teleop.standard_motion.scoring import dynamics

from .layout import DONOR, PRE, REF, ROLES, SUITES, location, wave
from .pairs import B0, catalog, label, role_for, track
from .pipeline import ORDER


def folder(run, key):
  return run / "measurements" / key[0] / key[1]


def own(key):
  if key[1] in PRE:
    return PRE[key[1]][0]
  return "reference" if key[1] in ROLES else key[1] if key[1] in ORDER else "B0_TRACK"


def coefficients(w, geom, scores):
  failed = w["failed"].astype(bool)
  original = np.column_stack([scores["weighted"][k] for k in b0_track.TERMS])
  totals = []
  max_residual = 0.0
  for recipe in ORDER:
    total, columns = t03.apply(recipe, original, geom, failed)
    if recipe == B0:
      np.testing.assert_array_equal(total, scores["total"])
    max_residual = max(max_residual, float(abs(columns.sum(1) - total).max()))
    totals.append(total)
  if max_residual > b0_track.TOLERANCE:
    raise ValueError(f"Replay residual {max_residual}")
  return dict(
    b0_signed=original,
    applicable=np.column_stack([scores["masks"][k] for k in t03.TERMS]),
    features=geom["values"],
    totals=np.column_stack(totals),
  ), max_residual


def transforms(w, g, ref, rule):
  state = w["body_state"].astype(float)
  q = state[:, AXES]
  fk = state[:, 38:52].reshape(-1, 2, 7)
  vel, _, jerk, bend = dynamics(w["body_state_ns"], state)
  a, _ = arm_angles(q[:1])
  phi_rate = wrap(np.diff(np.vstack((t03.mirrored(a), g["phi"])), axis=0)) / 0.005
  gaps = np.minimum(q[1:] - rule.lower, rule.upper - q[1:])
  side = gaps[:, 2:].reshape(-1, 2, 7)
  length = norm(wrist_centers(ref) - w["shoulders"])
  measured = norm(wrist_centers(fk[1:]) - w["shoulders"])
  lo, hi = REACH_BAND_M
  v = np.diff(fk[:, :, :3], axis=0) * 200000.0
  bias = (fk[1:, :, :3] - ref[:, :, :3]) * 1000.0
  deg = np.column_stack([angle(fk[1:, i, 3:], ref[:, i, 3:7]) for i in range(2)])
  valid = ref[:, :, 7] > 0
  tar = ref[:, :, 8:11] * 1000.0
  direction = tar / np.maximum(1.0e-10, norm(tar)[..., None])
  along = np.einsum("ijk,ijk->ij", direction, v)
  correction = w["receipt"][:, 3].astype(float) - w["raw_acceleration"]
  tau = w["waist_effort_nm"][:, :2]
  trust = (q[1:, 1] >= 0.025) & (q[1:, 1] <= 0.8)
  out = dict(
    q19=state[1:, :19].astype(np.float32),
    initial=state[0, :19],
    pitch=q[1:, 1],
    yaw=q[1:, 0],
    yaw_rate=vel[:, 0],
    phi_rate=phi_rate,
    radial=length,
    radial_gap=np.minimum(length - lo, hi - length),
    measured_radial=measured,
    arm_gap=side.min(2),
    normalized_gap=(side / (rule.upper - rule.lower)[2:].reshape(2, 7)).min(2),
    wrist_gap=side[:, :, 4:].min(2),
    joint_gap=gaps.min(1),
    gap16=gaps.astype(np.float32),
    psi=g["raw"],
    psi_ref=g["clipped"],
    psi_enabled=g["active"],
    psi_both=g["both"],
    radius=g["radius"],
    err_raw=g["error_raw"],
    err_clip=g["error_clipped"],
    phi=g["phi"],
    confidence=g["confidence"],
    elbow=g["width"],
    valid=valid,
    failed=w["failed"].astype(bool),
    bias=bias,
    sync_mm=norm(bias),
    sync_deg=deg,
    velocity=v,
    speed=norm(v),
    target_speed=norm(tar),
    along=along,
    lateral=norm(v - along[..., None] * direction),
    correction_rms=np.sqrt(np.mean(correction**2, axis=1)),
    correction_peak=abs(correction).max(1),
    corrected=(abs(correction) > 1e-5).any(1),
    contact=w["contact"],
    trusted=trust,
    tau=tau,
    jerk2=np.square(jerk).mean(1),
    bend2=np.square(bend).mean(1),
    jerk_side2=np.square(jerk[:, 2:].reshape(-1, 2, 7)).mean(2),
    bend_side2=np.square(bend[:, 2:].reshape(-1, 2, 7)).mean(2),
    guard=(w["teacher"][:, 64:80] == 3).any(1)
    if "teacher" in w
    else (w["status"] == 3).any(1)
    if "status" in w
    else w["host"][:, 3].astype(bool),
  )
  for name, x in out.items():
    if not np.isfinite(x).all():
      raise FloatingPointError(name)
  return out


def read_standard(run, key):
  root = location(run, *key, "standard")
  m = sealed(root / "manifest.json")
  rule = DetachmentRule.from_config()
  for value, field in ((rule.lower, "q_lower_rad"), (rule.upper, "q_upper_rad")):
    np.testing.assert_array_equal(value, m[field])
  return (rule, m, read(root / "thresholds.json"), Geometry())


def extract(run, key, suite, row, parameters, dest):
  physics, name = key
  rule, std, cfg, geo = parameters
  idx = row["id"]
  root = location(run, *key, suite)
  validation = suite == "validation68"
  m = catalog(root)[0] if validation else std
  role = role_for(name)
  identity = (
    m["models"][role]["sha256"] if validation else m["controllers"]["models"][name]
  )
  src, info = wave(run, *key, suite, idx)
  if info["input_sha256"] != row["input_sha256"] or info["model_sha256"] != identity:
    raise ValueError(src)
  raw = load(src)
  w = prefix(raw)
  n = len(w["receipt"])
  target_n = row["samples"] - 1
  base = dict(
    model=label(key),
    physics=physics,
    controller=name,
    training_recipe=own(key),
    suite=suite,
    session=row.get("session"),
    id=idx,
    input_sha256=row["input_sha256"],
    model_sha256=identity,
    wave=str(src),
    wave_sha256=info["sha256"],
    raw_ticks=len(raw["receipt"]),
    ticks=n,
    expected=row["ticks"],
    regular=target_n,
    complete=info["complete"],
    failure=info["failure"],
  )
  if not n:
    return base
  load_ep = read_npz if validation else load_synthetic
  ep = load_ep(check(root / row["input"], row["input_sha256"]))
  count, err = fk_check(geo, w)
  scores = t03.rescore(B0, ep, w, rule, np.asarray(std["acceleration_rad_s2"]))
  ref = scores["ref"]
  if ref[target_n:, :, 7].any():
    raise ValueError("Valid tail")
  data, residual = coefficients(w, scores["geometry"], scores)
  data.update(transforms(w, scores["geometry"], ref, rule))
  if validation:
    t = track(run, key, row)
    with np.load(
      check(root / "report/derived" / f"{idx}.npz", catalog(root)[2][idx])
    ) as a:
      data["valid_pair"] = t["mask"][1 : n + 1]
      data["safe"] = a[role + "_valid"][1 : n + 1]
      data["error4"] = t["error"][1 : n + 1]
      data["label_names"] = a["label_names"]
      data["labels"] = np.stack((a["labels0"], a["labels1"]), axis=1)[:n]
      data["k00_history"] = (
        a[role + "_weighted"][:, 0] if role + "_weighted" in a else np.array([])
      )
  else:
    rec = diagnostics(ep, w, rule, std, cfg)
    data["safe"] = rec["safe"]
    data["valid_pair"] = np.tile(rec["safe"][:, None], (1, 2))
    data["k00_history"] = rec["score"]["total"]
  if physics == "P0" and name in (*ROLES, REF):
    prior = DONOR / suite / "b0_track_frames" / f"{role}-{idx}.npz"
    with np.load(prior) as original:
      np.testing.assert_array_equal(data["totals"][:, 0], original["total"])
  target = dest / (str(idx) + ".npz")
  np.savez(target, **data)
  return dict(
    base,
    fk_checks=count,
    fk_max_mm=err,
    failed_ticks=int(w["failed"].sum()),
    file=str(target.relative_to(run)),
    sha256=sha(target),
    max_residual=residual,
    beyond_old_ticks=int((abs(data["yaw"][:target_n]) > 0.5).sum()),
  )


def check_index(run, key):
  root = folder(run, key)
  rec = sealed(root / "verified.json")
  check(root / "index.csv", rec["index"])
  for f, h in rec["frames"].items():
    check(run / f, h)
  return rec


def execute(run, key):
  if key[0] != profile.PHYSICS:
    raise ValueError(key)
  params = read_standard(run, key)
  out = folder(run, key)
  rows = []
  for suite in SUITES:
    dest = out / suite
    dest.mkdir(parents=True, exist_ok=True)
    source = location(run, *key, suite)
    spec = sealed(source / "manifest.json")
    for row in spec["rows" if suite == "validation68" else "cases"]:
      item = extract(run, key, suite, row, params, dest)
      rows.append(item)
      if len(rows) % 10 == 0:
        print(key, suite, row["id"], len(rows), flush=True)
  if len(rows) != 93:
    raise ValueError("Incomplete episode index")
  table(out / "index.csv", rows)
  report = dict(
    model=label(key),
    index=sha(out / "index.csv"),
    code=sha(Path(__file__)),
    masks=t03.TERMS,
    recipes=ORDER,
    b0_columns=b0_track.TERMS,
    max_abs_residual=max(x.get("max_residual", 0) for x in rows),
    atol=b0_track.TOLERANCE,
    fk_max_mm=max(x.get("fk_max_mm", 0) for x in rows),
    fk_checks=sum(x.get("fk_checks", 0) for x in rows),
    ticks=sum(x["ticks"] for x in rows),
    episodes=len(rows),
    incomplete=sum(not x["complete"] for x in rows),
    frames={x["file"]: x["sha256"] for x in rows if "file" in x},
  )
  save(out / "verified.json", report)
  seal(out / "verified.json")
  print({k: v for k, v in report.items() if k != "frames"})


if __name__ == "__main__":
  execute(Path(sys.argv[1]), (sys.argv[2], sys.argv[3]))
