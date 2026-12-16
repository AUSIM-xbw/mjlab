"""Cross-check the published E3 scores from joint feedback without importing any mjlab evaluators.

Run from the checkout root using uv run --offline --no-sync python <this file> <study>.
The merged JSON on stdout is a separate, post-selection audit of the original files.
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


def read(path):
  return json.loads(path.read_bytes())


def rows(path):
  with path.open(newline="") as f:
    return list(csv.DictReader(f))


def check(condition, label):
  if not condition:
    raise ValueError(label)


def sha(data):
  return hashlib.sha256(data).hexdigest()


def load(path, expected):
  data = Path(path).read_bytes()
  check(sha(data) == expected, path)
  return np.load(io.BytesIO(data), allow_pickle=False)


def norm(x):
  return np.sqrt(np.einsum("...i,...i->...", x, x))


def unit(x):
  return x / norm(x)[:, None]


def degrees(a, b):
  # Select the closer of the two possible quaternion signs, then use chord length.
  a, b = unit(a), unit(b)
  chord = np.minimum(norm(a - b), norm(a + b))
  return np.degrees(4 * np.arcsin(chord / 2))


def reference_fk(xml):
  model = mujoco.MjModel.from_xml_path(str(xml.resolve()))
  data = mujoco.MjData(model)
  joints = [
    model.joint(f"{name}{i}_Joint").qposadr[0]
    for name, count in zip(("Waist", "Larm", "Rarm", "Head"), (3, 7, 7, 2), strict=True)
    for i in range(1, count + 1)
  ]
  indices = np.array(joints)
  base = data.body("base_link")
  left = data.body("Larm09_link")
  right = data.body("Rarm09_link")
  mujoco.mj_kinematics(model, data)
  check(np.array_equal(base.xpos, np.zeros(3)), "base translation")
  check(np.array_equal(base.xquat, [1, 0, 0, 0]), "base orientation")

  def solve(q):
    frames = np.empty((len(q), 2, 7))
    for values, pose in zip(q, frames, strict=True):
      data.qpos[indices] = values
      mujoco.mj_kinematics(model, data)
      pose[0, :3], pose[1, :3] = left.xpos, right.xpos
      pose[0, 3:], pose[1, 3:] = left.xquat, right.xquat
    frames[:, :, 3:] = np.roll(frames[:, :, 3:], -1, axis=-1)
    return frames

  return solve


def score(t, goal, pose):
  # 5 ms state spacing is checked separately. Preserve the full common 150 ms interval.
  keep = (t >= 0) & (t <= 5_000_000 * (len(pose) - 1) - 150_000_000)
  keep &= np.isfinite(goal).all(axis=1) & (norm(goal[:, 3:]) > 1e-8)
  stamp, xyz, orientation = t[keep], goal[keep, :3], unit(goal[keep, 3:])
  check(len(stamp) > 0, "empty hand")

  def slots(offset):
    lo, rem = np.divmod(stamp + offset * 1_000_000, 5_000_000)
    return lo, np.minimum(lo + 1, len(pose) - 1), rem[:, None] * 2e-7

  def squared(offset):
    i, j, u = slots(offset)
    diff = (1 - u) * pose[i, :3] + u * pose[j, :3] - xyz
    return np.einsum("ij,ij->i", diff, diff)

  def rotation_error(offset):
    i, j, u = slots(offset)
    a, b = unit(pose[i, 3:]), unit(pose[j, 3:])
    sign = np.where((a * b).sum(axis=1, keepdims=True) >= 0, 1, -1)
    b = sign * b
    theta = np.arccos(np.clip((a * b).sum(axis=1, keepdims=True), 0, 1)) / np.pi
    # sin((1-u)*angle)/sin(angle) and sin(u*angle)/sin(angle), continuous at zero.
    q = ((1 - u) * np.sinc((1 - u) * theta) * a + u * np.sinc(u * theta) * b) / np.sinc(
      theta
    )
    return degrees(q, orientation)

  cost = [float(squared(ms).sum()) for ms in range(151)]
  best = min(range(151), key=cost.__getitem__)
  return best, np.column_stack(
    [
      np.sqrt(squared(0)) * 1000,
      rotation_error(0),
      np.sqrt(squared(best)) * 1000,
      rotation_error(best),
    ]
  )


def run(folder):
  manifest = folder / "ARTIFACT_MANIFEST.json"
  external = rows(folder / "analysis/external_inputs.csv")
  a0 = {int(r["id"]): r for r in external if r["kind"] == "A0"}
  inputs = {int(r["id"]): r for r in external if r["kind"] == "validation"}
  check(set(inputs) == set(a0) and len(a0) == 60, "evaluation inputs")
  xml = Path("src/mjlab/asset_zoo/robots/mz2603/xmls/scene.xml")
  xml_hash = sha(xml.read_bytes())
  check(xml_hash == next(r["sha256"] for r in external if r["id"] == "scene.xml"), xml)
  fk = reference_fk(xml)
  report = folder / "report"
  items = {
    (r["experiment"], r["model"], int(r["id"])): r
    for r in rows(report / "recordings.csv")
  }
  selected = read(folder / "decision.json")
  groups = defaultdict(list)
  for pair in selected["long_stress"]:
    name, tag = pair.split("/")
    groups[name].append(tag)
  fields = ["position_mm", "angle_deg", "aligned_mm", "aligned_deg"]
  report_delta = np.zeros(4)
  max_xyz = max_rotation = 0
  ticks = count = 0
  differences = []
  results = {}
  positions = defaultdict(dict)
  for group, names in groups.items():
    base = folder / "groups" / group / "runs" / "e3"
    spec = read(base / "recipe.json")
    for tag in (["Teacher"] if group == "joint" else []) + ["H50", *names]:
      if tag in names:
        check(selected["weights"][tag] == spec["models"][tag]["sha256"], tag)
      key = f"{group}/{tag}"
      acc = defaultdict(list)
      for task in spec["rows"]:
        rid = task["id"]
        inp = inputs[rid]
        cohort = task["cohort"]
        check(
          inp["sha256"] == task["input_sha256"] and task["split"] == "validation", rid
        )
        with load(inp["path"], inp["sha256"]) as raw:
          t = raw["original_target_stamp_ns"] - raw["target_available_ns"][0]
          goals = raw["original_poses"][:, :2].astype(float)
        if tag == "Teacher":
          path, expected = a0[rid]["path"], a0[rid]["sha256"]
        else:
          meta = read(base / tag / f"{rid}.json")
          path, expected = base / tag / f"{rid}.npz", meta["sha256"]
          check(meta["model_sha256"] == spec["models"][tag]["sha256"], path)
        with load(path, expected) as f:
          q = f["body_state"].astype(float)
          check(np.array_equal(f["body_state_ns"], np.arange(len(q)) * 5_000_000), path)
          check(np.isfinite(q).all() and len(q) == task["ticks"] + 1, path)
          if tag != "Teacher":
            valid = f["host"][:, 3] == 0
            check("teacher" not in f, path)
            check(
              np.array_equal(
                f["selected_acceleration"][valid], f["raw_acceleration"][valid]
              ),
              path,
            )
        count += 1
        ticks += len(q) - 1
        pose = fk(q[:, :19])
        logged = q[:, 38:52].reshape(len(q), 2, 7)
        max_xyz = max(
          max_xyz, float(norm(pose[:, :, :3] - logged[:, :, :3]).max() * 1000)
        )
        dr = degrees(pose[:, :, 3:].reshape(-1, 4), logged[:, :, 3:].reshape(-1, 4))
        max_rotation = max(max_rotation, float(dr.max()))
        row = items[group, tag, rid]
        per_hand = []
        for h, side in enumerate(["left", "right"]):
          lag, errors = score(t, goals[:, h], pose[:, h])
          delay = int(row[f"{side}_delay_ms"])
          if lag != delay:
            differences.append([key, rid, side, delay, lag])
          recorded = np.array([float(row[f"{side}_{metric}"]) for metric in fields])
          report_delta = np.maximum(report_delta, abs(errors.mean(0) - recorded))
          per_hand.append(errors[:, 0].mean())
          acc[cohort, side].append((lag, errors))
        positions[key][rid] = float(np.mean(per_hand))
      pools = {}
      for split in ["fixed", "new"]:
        values, lags = [], []
        for side in ["left", "right"]:
          segment = acc[split, side]
          lags.extend(e[0] for e in segment)
          values.append(np.vstack([e[1] for e in segment]).mean(0))
        pools[split] = dict(zip(fields, np.mean(values, 0).tolist(), strict=True))
        pools[split]["delay_ms"] = float(np.mean(lags))
      if tag in names:
        for ref in [f"{group}/H50", "joint/Teacher"]:
          pools[f"wins_vs_{ref}"] = sum(
            x < positions[ref][rid] for rid, x in positions[key].items()
          )
      results[key] = pools
      print(
        key,
        count,
        ticks,
        round(max_xyz, 7),
        len(differences),
        report_delta.tolist(),
        file=sys.stderr,
      )
  check(count == 600 and ticks == 5_914_580, "audit coverage")
  return {
    "source": "Frozen 31 + 29 Validation only. CPU MuJoCo FK on the 19 measured angles, independent integer time interpolation, quaternion chord, 1 ms lag search. No policy updates.",
    "script_sha256": sha(Path(__file__).read_bytes()),
    "manifest_sha256": sha(manifest.read_bytes()) if manifest.exists() else None,
    "mjcf_sha256": xml_hash,
    "mujoco": mujoco.__version__,
    "recordings": count,
    "physical_ticks": ticks,
    "hand_lags": count * 2,
    "lag_differences": differences,
    "worst_fk_position_difference_mm": max_xyz,
    "worst_fk_rotation_difference_deg": max_rotation,
    "worst_recording_hand_mean_difference": dict(
      zip(fields, report_delta.tolist(), strict=True)
    ),
    "comparison": results,
  }


if __name__ == "__main__":
  print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
