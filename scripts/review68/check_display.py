"""Compare actual browser readbacks with the uncompressed original trajectories."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .shared import (
  ROLES,
  SIDES,
  input_data,
  load,
  names,
  read,
  save,
  sealed,
  table,
  wave_path,
)


def difference(x, y):
  return (
    np.linalg.norm(np.subtract(x[:3], y[:3])) * 1000,
    np.degrees(
      (Rotation.from_quat(x[3:]).inv() * Rotation.from_quat(y[3:])).magnitude()
    ),
  )


def sample(w, h, t, lag, valid):
  start, fraction = divmod(lag, 5)
  left = t + start
  right = left + bool(fraction)
  if valid is not None and not (valid[left] and valid[right]):
    return None
  fk = w["body_state"][:, 38:52].astype(float).reshape(-1, 2, 7)
  if not fraction:
    return fk[left, h]
  a, b = fk[left : right + 1, h]
  q = Slerp([0, 5], Rotation.from_quat([a[3:], b[3:]]))(fraction)
  return np.r_[a[:3] + (b[:3] - a[:3]) * fraction / 5, q.as_quat()]


def checks(run, reports, out):
  m = sealed(run / "manifest.json")
  tracks = read(run / "report/review.json")["tracks"]
  delays = {
    (x["id"], x["hand"], x["controller"]): x["delay_ms"]
    for x in tracks
    if x["scope"] == "official"
  }
  snapshots = defaultdict(list)
  summary = {}
  for src in reports:
    site = read(src)
    if site["errors"] or site["external"]:
      raise ValueError("Page errors")
    tag = site["edition"]
    summary[tag] = {k: v for k, v in site.items() if k != "observations"}
    for frame in site["observations"]:
      snapshots[frame["id"]].append((tag, frame))
  readings = []
  maxima = defaultdict(float)

  def verify(key, delta, limit=1e-9):
    if not np.isfinite(delta) or delta > limit:
      raise ValueError(f"{key}: {delta} > {limit}")
    maxima[key] = max(maxima[key], float(delta))

  for row in m["rows"]:
    idx = row["id"]
    if idx not in snapshots:
      continue
    target = input_data(row)["poses"]
    derived = load(run / f"report/derived/{idx}.npz")
    for j, (role, label) in enumerate(zip(ROLES, names(m), strict=True)):
      w = load(wave_path(run / "waves", role, row))
      for tag, f in snapshots[idx]:
        t = f["tick"]
        robot = f["robots"][j]
        if (
          robot["role"] != j + 1
          or t != f["scene"]
          or t != f["slider"]
          or t != f["plot"]
        ):
          raise ValueError("Unsynchronized cursor")
        state = w["body_state"][t]
        verify("mesh_q_rad", abs(state[:19] - robot["q"]).max(), 0)
        verify("target", abs(target[t] - f["source"]).max(), 0)
        for h in (0, 1):
          original = state[38:52].reshape(2, 7)[h]
          mm, deg = difference(original, robot["wrists"][h])
          verify("mesh_wrist_mm", mm, 0.001)
          verify("mesh_wrist_deg", deg, 0.0001)
        for r in f["readings"]:
          if r["r"] != j + 1:
            continue
          h, axis = r["h"], f["joint"]
          side = SIDES[h]
          lag = int(delays[idx, side, label]) if f["aligned"] else 0
          valid = derived[role + "_valid"] if f["aligned"] else None
          expected = sample(w, h, t, lag, valid)
          record = dict(
            edition=tag,
            session=row["session"],
            id=idx,
            controller=label,
            t_ms=5 * t,
            hand=side,
            aligned=f["aligned"],
            lag_applied_ms=lag,
            sample_ms=r["sample"],
            mm=r["mm"],
            deg=r["deg"],
            joint=axis,
            q=r["feedback"],
            cmd=r["cmd"],
            raw=r["action"],
            applied=r["applied"],
            pitch_nm=r["torque"],
          )
          readings.append(record)
          if expected is None:
            if r["fk"] is not None or r["sample"] or r["mm"] or r["deg"]:
              raise ValueError("Masked data displayed")
          else:
            verify("time_ms", abs(float(r["sample"]) - (5 * t + lag)), 0)
            mm, deg = difference(expected, r["fk"])
            verify("displayed_fk_mm", mm)
            verify("displayed_fk_deg", deg)
            mm, deg = difference(expected, target[t, h])
            verify("error_mm", abs(mm - float(r["mm"])))
            verify("error_deg", abs(deg - float(r["deg"])))
            for value, shown in zip([mm, deg], r["text"][1:3], strict=True):
              verify("two_decimal_rounding", abs(value - float(shown)), 0.00500001)
          for k, value in {
            "action": w["raw_acceleration"][t, axis],
            "feedback": state[axis + int(axis >= 2)],
            "cmd": w["receipt"][t, 0, axis],
            "applied": w["receipt"][t, 3, axis],
            "torque": w["waist_effort_nm"][t - 1, 1] if t > f["offset"] else None,
          }.items():
            if value is None:
              if r[k] is not None:
                raise ValueError("Missing previous transition")
            else:
              verify(k, abs(value - r[k]), 0)
  if not readings:
    raise ValueError("No measurements")
  out.mkdir(parents=True, exist_ok=True)
  table(out / "readbacks.csv", readings)
  proof = dict(
    editions=summary,
    comparisons=len(readings),
    segments=len(snapshots),
    frames=sum(map(len, snapshots.values())),
    aligned=sum(x["aligned"] for x in readings),
    masked=sum(not x["sample_ms"] for x in readings),
    max_abs=dict(maxima),
  )
  save(out / "browser.json", proof)
  print({k: v for k, v in proof.items() if k != "editions"})


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("run", type=Path)
  parser.add_argument("out", type=Path)
  parser.add_argument("reports", type=Path, nargs="+")
  args = parser.parse_args()
  checks(args.run, args.reports, args.out)
