"""Recompute measured waist torque and holding motion using the original per-tick feedback.

No simulator step, policy, or reward evaluator is called. This audit differentiates
the spatial rod-length constraint analytically, independently from the finite-difference
Jacobian that generated the saved waist effort. Excludes gas and constraint reactions.
"""

import csv
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def load(path, expected):
  data = Path(path).read_bytes()
  check(hashlib.sha256(data).hexdigest() == expected, path)
  return np.load(io.BytesIO(data), allow_pickle=False)


def read(path):
  return json.loads(path.read_bytes())


def check(valid, where):
  if not valid:
    raise ValueError(where)


def rows(path):
  with path.open(newline="") as f:
    return list(csv.DictReader(f))


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def dot(a, b):
  return np.sum(a * b, axis=-1)


def length(a):
  return np.sqrt(dot(a, a))


def mapping(model, q):
  origin = np.zeros(3)
  mat = np.eye(3)
  joints = []
  for j in range(2):
    segment = model.body(f"waist0{j + 2}_link")
    axis = model.joint(f"Waist{j + 2}_Joint").axis
    origin = origin + mat @ segment.pos
    pre = mat @ Rotation.from_quat(np.roll(segment.quat, -1)).as_matrix()
    joints.append((origin, pre @ axis))
    mat = pre @ Rotation.from_rotvec(q[:, j, None] * axis).as_matrix()
  columns = []
  gap = 0.0
  for side in ("left", "right"):
    motor = "tendon_motor_" + side
    rod = "tendon_rod_" + side
    axis = mat @ model.joint(motor).axis
    center = origin + mat @ model.body(motor).pos
    swing = mat @ model.site(rod + "_0").pos
    base = model.site(rod + "_1").pos
    radius = model.tendon_length0[model.tendon(rod).id]
    # The crank tip is on a circle. Intersect with the rod sphere.
    parallel = axis * dot(axis, swing)[:, None]
    u = swing - parallel
    v = np.cross(axis, swing)
    offset = base - center - parallel
    rhs = (dot(offset, offset) + dot(u, u) - radius**2) / 2
    x, y = dot(offset, u), dot(offset, v)
    ratio = rhs / np.hypot(x, y)
    check(np.max(abs(ratio)) <= 1.000000001, "rod solution")
    da = np.arccos(np.clip(ratio, -1, 1))
    theta = np.arctan2(y, x)
    choices = (np.stack([theta + da, theta - da], axis=1) + np.pi) % (2 * np.pi) - np.pi
    angle = choices[np.arange(len(q)), np.argmin(abs(choices), axis=1), None]
    tip = center + parallel + np.cos(angle) * u + np.sin(angle) * v
    vec = tip - base
    gap = max(gap, float(np.max(np.abs(length(vec) - radius))))
    # d(|tip-base|^2)/dq = 0. Divide the two angular lever arms.
    den = dot(vec, np.cross(axis, tip - center))
    check(np.min(np.abs(den)) > 1e-10, "leverage")
    columns.append(
      np.column_stack([-dot(vec, np.cross(a, tip - c)) / den for c, a in joints])
    )
  return np.stack(columns, axis=1), gap


def hold(t, pose, guard):
  # Raw source interval ending at the current post-step measurement.
  speed = length(np.diff(pose[:, :3], axis=0)) * 200
  q = pose[:, 3:]
  valid = np.isfinite(pose).all(1) & (length(q) > 1e-8)
  q = q / np.maximum(length(q)[:, None], 1e-12)
  cosine = abs(dot(q[:-1], q[1:]))
  idx = (t[1:] - 1) // 5_000_000
  ok = (
    (np.diff(t) == 5_000_000) & valid[:-1] & valid[1:] & (idx >= 0) & (idx < len(guard))
  )
  still = np.zeros(len(guard), bool)
  still[idx[ok]] = (speed[ok] < 0.035) & (cosine[ok] > np.cos(0.15 / 400))
  still &= ~guard
  transitions = np.diff(np.r_[0, still, 0])
  mask = np.zeros_like(still)
  for first, last in zip(
    np.where(transitions == 1)[0], np.where(transitions == -1)[0], strict=True
  ):
    if last - first >= 24:
      mask[first + 16 : last] = True
  mask[:4] = False
  mask[-4:] = False
  return mask


def run(folder):
  manifest = folder / "ARTIFACT_MANIFEST.json"
  index = read(manifest)["files"]
  xml = Path("src/mjlab/asset_zoo/robots/mz2603/xmls/scene.xml")
  check(
    sha(xml)
    == next(
      i["sha256"]
      for i in rows(folder / "analysis/external_inputs.csv")
      if i["id"] == "scene.xml"
    ),
    "scene",
  )
  model = mujoco.MjModel.from_xml_path(str(xml.resolve()))
  refs = {
    (r["experiment"], r["tag"], r["group"]): r
    for r in rows(folder / "report/benchmark.csv")
  }
  groups = defaultdict(list)
  for key in read(folder / "decision.json")["long_stress"]:
    group, name = key.split("/")
    groups[group].append(name)
  max_rod_gap = 0.0
  residual = np.zeros(2)
  largest = defaultdict(float)
  values = {}
  nt = 0
  for group, tags in groups.items():
    parent = folder / "groups" / group / "runs/e3"
    spec = read(parent / "recipe.json")
    check(not spec["test_opened"] and not spec["teacher_calls"], group)
    stats = defaultdict(lambda: defaultdict(float))
    for row in spec["rows"]:
      split = row["cohort"]
      check(row["split"] == "validation", row["id"])
      with load(row["input"], row["input_sha256"]) as f:
        t = f["target_stamp_ns"] - f["target_available_ns"][0]
        target = f["poses"][:, :2].astype(float)
      for tag in ["H50", *tags]:
        path = parent / tag / f"{row['id']}.npz"
        with load(path, index[path.relative_to(folder).as_posix()]["sha256"]) as stream:
          st = stream["body_state"].astype(float)
          motors = stream["waist_effort_nm"].astype(float)
          if tag == "H50":
            guard = stream["host"][:, 3] != 0
            masks = [hold(t, target[:, h], guard) for h in range(2)]
        pitch = st[1:, 1]
        jac, gap = mapping(model, st[1:, 1:3])
        max_rod_gap = max(max_rod_gap, gap)
        physical = np.einsum("nij,ni->nj", jac, motors[:, 3:])
        residual = np.maximum(residual, np.abs(physical - motors[:, 1:3]).max(0))
        tau = physical[:, 0]
        if tag == "H50":
          base_tau = tau
          base_trusted = pitch >= 0.025
        same = base_trusted & (pitch >= 0.025)
        agg = stats[tag, split]
        nt += len(tau)
        agg["ticks"] += len(tau)
        agg["low"] += int(((pitch >= 0) & (pitch < 0.025)).sum())
        agg["torque"] += tau @ tau
        agg["yaw"] += motors[:, 0] @ motors[:, 0]
        agg["same"] += int(same.sum())
        agg["base"] += base_tau[same] @ base_tau[same]
        agg["candidate"] += tau[same] @ tau[same]
        for h, mask in enumerate(masks):
          pos = st[:, 38 + h * 7 : 41 + h * 7]
          v = np.diff(pos, axis=0)[mask] * 200
          agg["hold_n"] += len(v)
          agg["hold_ss"] += float((v * v).sum())
        for part, vel in (("arms", st[:, 22:36]), ("waist", st[:, 19:21])):
          jerk = np.diff(vel, n=2, axis=0) * 40_000
          agg[part + "_ss"] += np.sum(jerk * jerk)
          agg[part + "_n"] += jerk.size
    for (tag, split), r in stats.items():
      ref = refs[group, tag, split]
      row = dict(
        ticks=int(r["ticks"]),
        hold_n=int(r["hold_n"]),
        below_pct=100 * r["low"] / r["ticks"],
        yaw_rms=float(np.sqrt(r["yaw"] / r["ticks"])),
        pitch_rms=float(np.sqrt(r["torque"] / r["ticks"])),
        hold_v=float(np.sqrt(r["hold_ss"] / r["hold_n"])),
      )
      for part in ("arms", "waist"):
        row[part + "_jerk_rms"] = float(np.sqrt(r[part + "_ss"] / r[part + "_n"]))
      if tag != "H50":
        row["pitch_tau_trusted_delta"] = float(
          np.sqrt(r["candidate"] / r["same"]) - np.sqrt(r["base"] / r["same"])
        )
      for metric, val in row.items():
        largest[metric] = max(largest[metric], abs(val - float(ref[metric])))
      values[f"{group}/{tag}/{split}"] = row
    print(group, nt, residual, dict(largest), file=sys.stderr, flush=True)
  check(nt == 9 * 591458, "coverage")
  return dict(
    script_sha256=sha(Path(__file__)),
    manifest_sha256=sha(manifest),
    mjcf_sha256=sha(xml),
    description="Reconstruct J from implicit spatial rod constraints and multiply by measured signed motor torques, reclassify holding windows by the original rules, use unfiltered measured velocities. No A0 estimates included. hold_v unit m/s.",
    total_ticks=nt,
    maximum_rod_length_error_m=max_rod_gap,
    maximum_pitch_roll_feedback_difference_nm=residual.tolist(),
    worst_difference_from_report=dict(largest),
    groups=values,
  )


if __name__ == "__main__":
  print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
