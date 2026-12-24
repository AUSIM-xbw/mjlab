"""Reference sweep of the selected world-fixed ellipsoids, one shared waist at a time."""

import csv
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

base = Path(__file__).resolve().parents[1]
folder = base / "work" / "waist-ellipse"
w = base / "work"
source = (folder / "input.json").read_bytes()
doc = json.loads(source)
q = doc["query"].copy()
a = doc["settings"]
assert (
  q["ell"]
  and q["follow"]
  and q["step"] == 20
  and q["rotations"] == [[[0, 0, 0]], [[0, 0, 0]]]
)
q["follow"] = False
assert q["limits"][0] == q["limits"][1]
L = q["limits"][0]
ranges = [np.arange(-(L[i] // 20), L[i + 1] // 20 + 1) * 20 for i in (0, 2, 4)]
z, y, x = np.meshgrid(*ranges[::-1], indexing="ij")
xyz = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=-1)
mask = (
  sum(
    (xyz[:, k] / np.where(xyz[:, k] > 0, L[k * 2 + 1], L[k * 2])) ** 2 for k in range(3)
  )
  <= 1.0000001
)
n = len(xyz)
old = q["hips"]
regular = [
  [math.degrees(y / 10), math.degrees(p / 10)] for p in range(9) for y in range(-5, 6)
]
all_angles = old + sorted(
  [v for v in regular if v not in old], key=lambda v: math.hypot(*v)
)
assert len(all_angles) == 107
steps = np.deg2rad(np.array(all_angles))
profile = {
  **a,
  "follow": False,
  "hipRange": True,
  "yawLo": -math.degrees(0.5),
  "yawHi": math.degrees(0.5),
  "pitchLo": 0,
  "pitchHi": math.degrees(0.8),
  "samples": 0.1,
  "retainHips": old,
}
(w / "ellipse-profile.json").write_text(json.dumps(profile, separators=(",", ":")))
env = {**os.environ, "OMP_NUM_THREADS": "20"}


def run(hips):
  req = {**q, "hips": hips}
  data = subprocess.check_output(
    [w / "reach", os.environ["IK"]], input=json.dumps(req).encode(), env=env
  )
  f = np.frombuffer(data, np.uint8, count=len(hips) * 2)
  states = np.frombuffer(data, np.uint8, count=n * 2, offset=len(f)).reshape(2, n)
  assert np.all((states > 0) == mask[None, :])
  answers = np.frombuffer(data, "<f4", offset=len(f) + 2 * n).reshape(-1, 20)
  assert len(answers) == (states == 1).sum()
  return data, states, answers


def check(hips, path):
  t = time.time()
  data, states, answers = run(hips)
  (w / (path + ".bin")).write_bytes(data)
  (w / (path + ".json")).write_text(
    json.dumps({**q, "hips": hips}, separators=(",", ":"))
  )
  print(
    path,
    "time",
    round(time.time() - t, 2),
    [np.bincount(r).tolist() for r in states],
    flush=True,
  )
  return states, answers


old_states, old_a = check(old, "ellipse-locked-old")

new_states, new_a = check(all_angles, "ellipse-locked")
assert not np.any((old_states == 1) & (new_states != 1))
assert np.array_equal(old_a, new_a[(old_states.ravel()[new_states.ravel() == 1]) == 1])
masks = []
flags = []
rows = []
start = time.time()
for k, hip in enumerate(all_angles):
  data, s1, answers = run([hip])
  s = s1[:, mask]
  flags.append([data[1], data[0]])
  row = [
    k,
    round(steps[k, 0], 12),
    round(steps[k, 1], 12),
    *hip,
    int(k < 9),
    int(hip in regular),
  ]
  for side in range(2):
    b = np.bincount(s[side], minlength=7)
    row.extend(b[1:].tolist())
    row.append(int(s1[side][np.flatnonzero((xyz == 0).all(axis=1))[0]] == 1))
  row.extend(flags[-1])
  rows.append(row)
  masks.append(s)
  if k % 20 == 0:
    print(
      k, "angles", round(time.time() - start, 2), row[:3], row[7], row[14], flush=True
    )
with (folder / "waist-coverage.csv").open("w", newline="") as f:
  writer = csv.writer(f)
  writer.writerow(
    ["index", "yaw_rad", "pitch_rad", "yaw_deg", "pitch_deg", "original", "regular"]
    + [
      s + "_" + k
      for s in ("left", "right")
      for k in (
        "kept",
        "collision",
        "gap",
        "joint_delta",
        "no_exact_ik",
        "held_unavailable",
        "home_tcp_reachable",
      )
    ]
    + ["right_held_for_left_code", "left_held_for_right_code"]
  )
  writer.writerows(rows)
masks = np.array(masks)
np.savez_compressed(
  folder / "waist-masks.npz",
  yaw_pitch_rad=steps,
  delta_x_outward_z_mm=xyz[mask].astype("i2"),
  origin_m=np.stack([doc[s]["origin_m"] for s in ("left", "right")]),
  status=masks,
  held_code=np.asarray(flags, dtype="u1"),
)
valid = masks == 1
all_ok = valid.any(axis=0)
assert np.array_equal(all_ok, new_states[:, mask] == 1)
assert np.array_equal(valid[:9].any(axis=0), old_states[:, mask] == 1)
i0 = np.flatnonzero((xyz[mask] == 0).all(axis=1))[0]


def covered(h):
  return {
    "angles": len(h),
    "any": h.any(axis=0).sum(axis=1).tolist(),
    "all": h.all(axis=0).sum(axis=1).tolist(),
    "min_kept": h.sum(axis=2).min(axis=0).tolist(),
    "max_kept": h.sum(axis=2).max(axis=0).tolist(),
    "home_reachable": h[:, :, i0].sum(axis=0).tolist(),
    "all_nonempty": h.sum(axis=2).all(axis=0).tolist(),
    "max_angle_count_at_point": h.sum(axis=0).max(axis=1).tolist(),
  }


summary: dict[str, Any] = {
  "target_mode": "hold TCP at base_link reset position and orientation",
  "yaw_rad": [-0.5, 0.5],
  "pitch_rad": [0, 0.8],
  "input_sha256": hashlib.sha256(source).hexdigest(),
  "positions_per_arm": int(mask.sum()),
  "original": covered(valid[:9]),
  "regular": covered(valid[[bool(r[6]) for r in rows]]),
  "combined": covered(valid),
  "old_witnesses_unchanged": True,
  "min_gap_mm": float(new_a[:, 5].min()),
}
samples = new_a
payload = (
  np.column_stack([np.deg2rad(samples[:, :2].astype(float)), samples[:, 6:]])
  .astype("<f4")
  .tobytes()
)
data = subprocess.check_output(
  [w / "validate-live", os.environ["IK"]], input=payload, env=env
)
out = np.frombuffer(data, "<f4").reshape(-1, 44)
gap = out[:, :12].min(1) * 1000
assert gap.min() > profile["margin"] and abs(gap - samples[:, 5]).max() < 0.003
fk = out[:, 12:].reshape(-1, 2, 4, 4).swapaxes(2, 3).astype(float)
side, ip = np.where(new_states == 1)
targets = np.array(doc["reset"]["tcp_reset_transform"])
pos = np.tile(targets[:, :3, 3] * 1000, (len(ip), 1, 1))
pos[np.arange(len(ip)), side] += xyz[ip] * np.stack(
  [np.ones(len(ip)), 1 - side * 2, np.ones(len(ip))], axis=1
)
err = np.linalg.norm(fk[:, :, :3, 3] * 1000 - pos, axis=2)
dr = (
  R.from_matrix(
    (fk[:, :, :3, :3] @ targets[:, :3, :3].transpose(0, 2, 1)).reshape(-1, 3, 3)
  )
  .magnitude()
  .reshape(-1, 2)
)
err_other = err[np.arange(len(ip)), 1 - side]
assert err.max() < 0.05 and np.rad2deg(dr.max()) < 0.02
maxdiff = float(
  np.max(abs(np.degrees(samples[:, 6:] - np.array(doc["reset"]["q_rad"][3:]))))
)
assert maxdiff <= 106.001
summary["audit"] = {
  "held_max_mm": float(err_other.max()),
  "both_max_mm": float(err.max()),
  "max_rotation_error_deg": float(np.rad2deg(dr.max())),
  "joint_peak_deg": maxdiff,
  "min_gap_mm": float(gap.min()),
  "checked": len(samples),
}
for label, sel in [
  ("regular", [bool(r[6]) for r in rows]),
  ("combined", [True] * len(rows)),
]:
  m = valid[sel].any(2)
  summary[label]["waists_with_solutions"] = m.sum(0).tolist()
  summary[label]["waists_feasible_either_role"] = int(m.any(1).sum())
  summary[label]["waists_feasible_both_roles"] = int(m.all(1).sum())
  summary[label]["max_pitch_with_solution_rad"] = [
    round(float(steps[sel][m[:, s], 1].max()), 12) for s in range(2)
  ]
print(summary)


def sha(p):
  return hashlib.sha256(p.read_bytes()).hexdigest()


idx = {
  "engine": sha(w / "reach"),
  "ik": sha(Path(os.environ["IK"])),
  "queries": {
    name: {
      "request": sha(w / ("ellipse-" + name + ".json")),
      "response": sha(w / ("ellipse-" + name + ".bin")),
    }
    for name in ["locked", "locked-old"]
  },
}
(w / "ellipse-index.json").write_text(json.dumps(idx, indent=2))
(folder / "summary.json").write_text(json.dumps(summary, indent=2))
