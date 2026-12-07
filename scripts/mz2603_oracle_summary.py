"""Report oracle coverage, numerical parity and pooled layer errors for Task A/B."""

import argparse
import json
from pathlib import Path

import numpy as np
from mz2603_root_cause_baseline import FIXED, STAGE
from mz2603_root_cause_compare import e3_waveforms

from mjlab.tasks.mz2603_distillation.commands import AXES, CONTROL_NS
from mjlab.tasks.mz2603_distillation.oracle import MODES
from mjlab.tasks.mz2603_distillation.sequence_dataset import (
  TraceEpisode,
  reference_labels,
)


def oracle_coverage(ep, mode):
  j = ep.event_rows
  accepted = ep.ik["admitted"][j] & np.isin(ep.ik["result"][j], (1, 2))
  ik = np.isfinite(ep.ik["position"][j]) & accepted[:, None]
  elbow = np.isfinite(ep.ik["elbow_angle"][j]) & accepted[:, None]
  counts = np.zeros((13, 16), np.int64)
  for start in range(0, ep.ticks, 512):
    d = ep.read(
      start,
      start + 512,
      (
        "decision_ns",
        "reference_count",
        "reference_stamp_ns",
        "reference_position",
        "reference_velocity",
      ),
    )
    _, _, keep = reference_labels(d)
    counts += keep.sum(0)
  total = int(ep.ticks * 13 * 16)
  valid = int(counts.sum())
  return {
    "source_events": len(j),
    "accepted_events": int(accepted.sum()),
    "IK_possible_axis_events": int(len(j) * 16),
    "IK_finite_accepted_axis_events": int(ik.sum()),
    "IK_replaced_axis_events": int(ik.sum()) if mode in ("B1", "B3") else 0,
    "elbow_possible_hand_events": int(len(j) * 2),
    "elbow_finite_accepted_hand_events": int(elbow.sum()),
    "elbow_replaced_hand_events": int(elbow.sum()) if mode in ("B1", "B3") else 0,
    "reference_possible_axis_nodes": total,
    "reference_finite_matched_axis_nodes": valid,
    "reference_replaced_qv_pairs": valid if mode in ("B2", "B3", "BV") else 0,
    "validity_replaced_probabilities": total if mode == "BV" else 0,
  }


def parity(ep, archive):
  keys = ("decision_ns", "body_state_next", "applied_acceleration", "body_cmd")
  d = ep.read(0, ep.ticks, keys)
  with np.load(archive, allow_pickle=False) as w:
    if not (
      np.array_equal(w["clock_ns"], d["decision_ns"] + CONTROL_NS)
      and np.array_equal(w["target_stamp"], ep.stamps)
      and np.array_equal(w["target_available"], ep.arrivals)
      and np.array_equal(w["raw_target"], ep.raw_poses, equal_nan=True)
    ):
      raise ValueError("Archived R8 and B0 clocks/targets differ")
    diffs = {
      "command_q_rad": d["body_cmd"][..., 0] - w["student_cmd"][..., 0],
      "command_v_rad_s": d["body_cmd"][..., 1] - w["student_cmd"][..., 1],
      "state_q_rad": d["body_state_next"][:, AXES] - w["student_state"][:, AXES],
      "state_v_rad_s": d["body_state_next"][:, 19 + AXES]
      - w["student_state"][:, 19 + AXES],
      "applied_a_rad_s2": d["applied_acceleration"] - w["student_applied_a"],
    }
  return {
    k: {
      "max_abs": float(np.abs(v).max()),
      "rmse": float(np.sqrt(np.square(v, dtype=np.float64).mean())),
      "elements": v.size,
      "exact_elements": int(np.count_nonzero(v == 0)),
    }
    for k, v in diffs.items()
  }


def pooled(stat):
  n = np.asarray(stat["n"], int)
  e = np.asarray(stat["rmse"], float)
  return (
    float(np.sqrt(np.sum(np.where(n > 0, n * e * e, 0)) / n.sum())) if n.sum() else None
  )


def preview_group(stat, axis, node):
  return pooled({k: np.asarray(v)[node, axis] for k, v in stat.items()})


def compact_layer(path):
  data = json.loads(path.read_text())
  agg = data["aggregate"]
  ik = agg["ik"]
  pre = agg["preview"]
  task = ik["task_space"]["all"]
  groups = {
    "waist": slice(0, 2),
    "left": slice(2, 9),
    "right": slice(9, 16),
    "all": slice(None),
  }
  preview = {}
  for group, sl in groups.items():
    preview[group] = {}
    for key in ("q_error_rad", "v_error_rad_s"):
      stat = pre[key]
      preview[group][key] = {
        "rmse": preview_group(stat, sl, slice(None)),
        "rmse_by_node": [preview_group(stat, sl, i) for i in range(13)],
      }
  fk = {}
  for key, st in pre["fk_difference"].items():
    n = np.asarray(st["n"], int)
    m = np.asarray(st["mean"], float)
    fk[key] = {
      "pooled_mean_position_mm_and_angle_deg_by_hand": (
        np.where(n > 0, n * m, 0).sum(0) / np.maximum(1, n.sum(0))
      ).tolist(),
      "per_node_mean": st["mean"],
    }
  return {
    "IK_q_rmse_rad": pooled(ik["joint_error_rad"]),
    "IK_axis_signed_mean_rad": ik["joint_error_rad"]["mean"],
    "IK_axis_rmse_rad": ik["joint_error_rad"]["rmse"],
    "elbow_deg": ik["elbow_wrapped_error_deg"],
    "IK_task_space_mean_mm_deg": {key: st["mean"] for key, st in task.items()},
    "IK_task_space_by_solution": {
      kind: {
        key: st
        for key, st in rows.items()
        if key
        in (
          "teacher_FK_to_effective",
          "teacher_FK_to_repair_adjusted",
          "student_FK_to_teacher_FK",
        )
      }
      for kind, rows in ik["task_space"].items()
    },
    "collision_repaired_counts_by_hand": np.sum(
      [r["ik_events"]["collision_repaired_by_hand"] for r in data["recordings"]], axis=0
    ).tolist(),
    "preview": preview,
    "preview_fk": fk,
    "validity": {
      k: v for k, v in pre["validity"].items() if k != "per_node_axis_TP_FP_FN_TN"
    },
  }


def compact_actions(path):
  data = json.loads(path.read_text())
  result = {}
  for mode, cohorts in data["score"].items():
    result[mode] = {
      k: {key: stats["pooled"] for key, stats in row.items()}
      for k, row in cohorts.items()
    }
  return result


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=STAGE / "root_cause/oracle")
  p.add_argument(
    "--manifest",
    type=Path,
    default=STAGE.parent / "stage1_stage2/training/frozen_training_split.json",
  )
  p.add_argument("--mode", choices=(*MODES, "Teacher"), required=True)
  p.add_argument("--ids", nargs="+", type=int, default=list(FIXED))
  p.add_argument("--compact", action="store_true")
  a = p.parse_args()
  mode = a.mode
  root = a.root
  if a.compact:
    result = {}
    for role in ("Teacher", "R8"):
      result[role] = {
        "layer": compact_layer(root / f"layers_{role}.json"),
        "action": compact_actions(root / f"action_{role}.json"),
      }
    (root / "layer_and_action_summary.json").write_text(
      json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return
  m = json.loads(a.manifest.read_text())
  paths = dict(zip(m["groups"]["validation"], m["validation"], strict=True))
  waves = e3_waveforms(STAGE / "evaluation/round8")
  rows = []
  for i in a.ids:
    ep = TraceEpisode(
      a.manifest.parent / paths[i] if mode == "Teacher" else root / mode / str(i)
    )
    row = {"id": i, "coverage": oracle_coverage(ep, mode)}
    if mode == "B0":
      row["frozen_R8_parity"] = parity(ep, waves[i][0])
    rows.append(row)
  sums = {k: sum(row["coverage"][k] for row in rows) for k in rows[0]["coverage"]}
  result = {
    "mode": mode,
    "recording_ids": a.ids,
    "interpretation": "Matched axis-node counts are q/v pairs; each finite elbow hand replaces its sin/cos pair. Source events include rejected labels.",
    "aggregate_counts": sums,
    "recordings": rows,
  }
  if mode == "B0":
    total = {}
    for key in rows[0]["frozen_R8_parity"]:
      stats = [r["frozen_R8_parity"][key] for r in rows]
      n = sum(x["elements"] for x in stats)
      total[key] = {
        "elements": n,
        "max_abs": max(x["max_abs"] for x in stats),
        "rmse": float(np.sqrt(sum(x["rmse"] ** 2 * x["elements"] for x in stats) / n)),
        "exact_fraction": sum(x["exact_elements"] for x in stats) / n,
      }
    result["frozen_R8_parity"] = total
  (root / f"coverage_{mode}.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
