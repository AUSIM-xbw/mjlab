"""Reconstruct source-time position MAE from joint angles and frozen stimuli on CPU."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import MAX_LAG_MS, pose_valid

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.unified.ik_constraints import CandidateGeometry
from mjlab.tasks.mz2603_distillation.unified.observation import TICKS_NS


def check(study, group, cohort, output, evidence_root):
  def locate(path):
    if evidence_root is None:
      return Path(path)
    return evidence_root / Path(path).relative_to("/")

  anchor = read(study / "FROZEN_STUDY.json")
  teacher = group == "teacher"
  name = "baseline" if teacher or group == "D6_R2" else "complete"
  name += "-" + cohort
  if group.endswith("_R3"):
    model = read(study / "CHECKPOINT_SWEEP.json")["selected_D7"]
    name += "-" + ("D6-000128" if group == "D6_R3" else model)
  source = read(study / "shadow" / name / "index.json")
  root = locate(source["teacher_comparison" if teacher else "source"])
  scored = read(study / "scored" / (("teacher-" if teacher else "") + name + ".json"))
  geom = CandidateGeometry()
  model, data = geom.model, geom.data
  base = model.body("base_link").id
  axes = [model.jnt_qposadr[model.joint(n).id] for n in PUBLIC_JOINT_NAMES]
  records: list[dict] = []
  for stimulus, row in zip(
    anchor[cohort + "_validation"], scored["records"], strict=True
  ):
    p = locate(stimulus["input"])
    assert stimulus["id"] == row["id"]
    assert digest(p) == stimulus["sha256"] == row["input_sha256"]
    with np.load(p) as target, np.load(root / p.stem / "waveform.npz") as wave:
      stamps = target["original_target_stamp_ns"] - read_episode(p).origin_ns
      poses = target["original_poses"]
      state, clock = wave["body_state"], wave["body_state_ns"]
    np.testing.assert_array_equal(clock, np.arange(len(state)) * TICKS_NS)
    xyz = np.empty((len(state), 2, 3))
    for i, q in enumerate(state[:, : len(axes)]):
      data.qpos[axes] = q
      mujoco.mj_kinematics(model, data)
      xyz[i] = data.xpos[geom.hands] - data.xpos[base]
    recorded = state[:, 2 * len(axes) :].reshape(-1, 3, 7)[:, :2, :3]
    difference = np.linalg.norm(xyz - recorded, axis=-1) * 1000
    one = {
      "id": row["id"],
      "state_rows": len(state),
      "max_xyz_gap_mm": float(difference.max()),
      "hands": {},
    }
    for index, hand in enumerate(("left", "right")):
      valid = (
        pose_valid(poses[:, index])
        & (stamps >= 0)
        & (stamps + MAX_LAG_MS * 1_000_000 <= clock[-1])
      )
      tick, sub = np.divmod(stamps[valid], TICKS_NS)
      observed = (
        xyz[tick, index]
        + (xyz[tick + 1, index] - xyz[tick, index]) * (sub / TICKS_NS)[:, None]
      )
      err = np.linalg.norm(observed - poses[valid, index, :3], axis=-1) * 1000
      prior = row["hands"][hand]["source_clock"]["position_mm"]
      assert len(err) == prior["n"]
      one["hands"][hand] = {
        "count": len(err),
        "sum_mm": float(err.sum()),
        "delta_mm": float(err.mean() - prior["mean"]),
      }
    records.append(one)
  means = []
  for hand in ("left", "right"):
    rows = [item["hands"][hand] for item in records]
    means.append(sum(r["sum_mm"] for r in rows) / sum(r["count"] for r in rows))
  original = scored["summary"]["endpoint"]["source_clock"]["position_mm"]
  result = {
    "cohort": cohort,
    "group": group,
    "rows": sum(r["state_rows"] for r in records),
    "max_xyz_gap_mm": max(r["max_xyz_gap_mm"] for r in records),
    "source_clock_mm": float(np.mean(means)),
    "waveform_mm": original,
    "delta_mm": float(np.mean(means) - original),
    "recordings": records,
  }
  print({k: v for k, v in result.items() if k != "recordings"})
  write_json(output / (cohort + "-" + group + ".json"), result)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--study", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--evidence-root", type=Path)
  parser.add_argument("--cohort", required=True, choices=("fixed", "new"))
  parser.add_argument(
    "--groups", nargs="+", required=True, choices=("teacher", "D6_R2", "D6_R3", "D7_R3")
  )
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  for key in args.groups:
    check(args.study, key, args.cohort, args.out, args.evidence_root)
