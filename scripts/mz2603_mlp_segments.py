"""Paired diagnostics by original hand speed, joint divergence and contact."""

import argparse
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from mz2603_mlp_score import summarize
from mz2603_timed_contacts import attribute
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def speeds(t, target):
  # Keep gaps and the first samples of fragments separate.
  speed, omega = np.full((2, len(t)), np.nan)
  usable = np.isfinite(target).all(1) & (np.linalg.norm(target[:, 3:], axis=1) > 1.0e-8)
  dt = np.diff(t) / 1e9
  before = np.flatnonzero(usable[1:] & usable[:-1] & (dt > 0.001) & (dt <= 0.04))
  speed[before + 1] = (
    np.linalg.norm(target[before + 1, :3] - target[before, :3], axis=1) / dt[before]
  )
  r0 = Rotation.from_quat(target[before, 3:])
  r1 = Rotation.from_quat(target[before + 1, 3:])
  omega[before + 1] = (r0.inv() * r1).magnitude() / dt[before]
  return speed, omega


def diagnose(root, run, tag, cohort, model, state, indices):
  out = root / "runs" / run
  recipe = read(out / "recipe.json")
  report = read(out / "scores" / (cohort + ".json"))
  assert report["full_cohort"]
  rows = {r["id"]: r for r in recipe["rows"] if r["cohort"] == cohort}
  teachers = {
    e["id"]: e for e in read(root / "freeze/protocol.json")["validation"][cohort]
  }
  assert rows.keys() == teachers.keys()
  result = []
  all_states = []
  contacts = Counter()
  regions = ("slow", "normal", "fast", "gap")
  groups = {name: [] for name in regions}
  for idx, row in rows.items():
    ref = teachers[idx]["A0"]
    meta = read(out / tag / f"{idx}.json")
    if sha(meta["pack"]) != meta["sha256"] or sha(ref["path"]) != ref["sha256"]:
      raise ValueError("Changed waveform")
    with (
      np.load(meta["pack"]) as wave,
      np.load(ref["path"]) as f,
      np.load(row["input"]) as ep,
      np.load(out / "scores" / f"{idx}.npz") as errors,
    ):
      q = wave["body_state"][:, :17]
      q0 = f["body_state"][:, :17]
      joint_gap = abs(q - q0)
      all_states.append(joint_gap)
      count = Counter(
        attribute(model, state, indices, v)
        for v in wave["body_state"][1:, :19][wave["contact"] > 1]
      )
      contacts.update(count)
      t = ep["original_target_stamp_ns"] - ep["target_available_ns"][0]
      for j, h in enumerate(("left", "right")):
        stamps = errors[h + "_ns"]
        truth = errors["Teacher_" + h]
        student = errors[tag + "_" + h]
        delta = student - truth
        speed, omega = speeds(t, ep["original_poses"][:, j])
        ix = np.searchsorted(t, stamps)
        np.testing.assert_array_equal(t[ix], stamps)
        v, w = speed[ix], omega[ix]
        kind = np.where(
          ~np.isfinite(v + w),
          3,
          np.where((v < 0.1) & (w < 0.5), 0, np.where((v > 1) | (w > 3), 2, 1)),
        )
        for i, r in enumerate(regions):
          groups[r].append(np.stack((truth, student), 1)[kind == i])
        # Localize the worst position excess in contiguous one-second bins.
        windows = stamps // 1_000_000_000
        bins = np.bincount(windows)
        eligible = np.where(
          bins >= 20,
          np.bincount(windows, weights=delta[:, 2]) / np.maximum(bins, 1),
          -np.inf,
        )
        peak = int(np.argmax(eligible))
        item = dict(
          id=idx,
          side=h,
          points=len(delta),
          source_mm=float(delta[:, 0].mean()),
          source_deg=float(delta[:, 1].mean()),
          aligned_mm=float(delta[:, 2].mean()),
          aligned_deg=float(delta[:, 3].mean()),
          worst_second=peak,
          worst_aligned_mm=float(eligible[peak]),
          joint_gap_p50_p99_rad=np.percentile(joint_gap.max(1), [50, 99]).tolist(),
          contacts=dict(count),
        )
        result.append(item)
  aggregated = {}
  for r, parts in groups.items():
    combined = np.concatenate(parts)
    if len(combined):
      aggregated[r] = dict(
        teacher=summarize(combined[:, 0]), student=summarize(combined[:, 1])
      )
  gaps = np.concatenate(all_states)
  print(
    cohort,
    tag,
    contacts.most_common(4),
    [
      (
        k,
        round(v["student"]["aligned_mm"] - v["teacher"]["aligned_mm"], 2),
        round(v["student"]["aligned_deg"] - v["teacher"]["aligned_deg"], 2),
      )
      for k, v in aggregated.items()
    ],
  )
  assert contacts.total() == report["metrics"][tag]["health"]["contact_gt1"]
  return dict(
    records=result,
    by_speed=aggregated,
    mean_abs_joint_gap_rad=gaps.mean(0).tolist(),
    approx_pairs_at_endpoint=dict(contacts),
    sensors=contacts.total(),
  )


def main():
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("run")
  p.add_argument("tag")
  args = p.parse_args()
  model = get_spec(hold_roll=True).compile()
  state = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, state, 0)
  indices = [model.joint(j).qposadr[0] for j in PUBLIC_JOINT_NAMES]
  result = {
    name: diagnose(args.root, args.run, args.tag, name, model, state, indices)
    for name in ("fixed", "new")
  }
  dump(args.root / "reports" / (args.tag + "-segments.json"), result)


if __name__ == "__main__":
  main()
