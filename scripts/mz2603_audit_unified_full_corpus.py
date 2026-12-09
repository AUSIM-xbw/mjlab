"""Audit 5 ms Teacher packs and report actual state and supervision coverage."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import ASSET_URDF, CONFIG

from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.tasks.mz2603_distillation.native import Status
from mjlab.tasks.mz2603_distillation.resampling import resample_pose_stream
from mjlab.tasks.mz2603_distillation.unified.dataset import effective_bounds
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS

SPEED = [0.0, 0.02, 0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, np.inf]
ACCEL = [0.0, 0.1, 0.5, 1.0, 3.0, 6.0, 12.0, 24.0, 40.0, 60.0, 80.0, np.inf]


def check_targets(path):
  with np.load(path, allow_pickle=False) as original:
    clock = original["original_target_stamp_ns"]
    raw_valid = original["original_target_valid"][:, :2]
    ns, arrival, pose = resample_pose_stream(
      clock,
      original["original_target_available_ns"],
      original["original_poses"],
      orientation_only=(2,),
    )
    if "initial_available_ns" in original:
      arrival = np.maximum(arrival, original["initial_available_ns"])
    np.testing.assert_array_equal(ns, original["target_stamp_ns"])
    np.testing.assert_array_equal(arrival, original["target_available_ns"])
    np.testing.assert_array_equal(pose, original["poses"])
  gaps = np.diff(clock) > 40_000_000
  return {
    "source_target_span_ns": int(clock[-1] - clock[0]),
    "original_target_events": len(clock),
    "resampled_target_events": len(ns),
    "original_missing_left": int((~raw_valid[:, 0]).sum()),
    "original_missing_right": int((~raw_valid[:, 1]).sum()),
    "original_both_hands_missing": int((~raw_valid.any(1)).sum()),
    "original_gaps_gt_40ms": int(gaps.sum()),
    "original_gaps_gt_150ms": int((np.diff(clock) > 150_000_000).sum()),
  }


def verify_pack(path, raw, ticks):
  with (
    np.load(path, allow_pickle=False) as data,
    np.load(raw / "native_clock.npz", allow_pickle=False) as native,
  ):
    for key in ("decision_ns", "mpc_start_ns", "mpc_period_ns", "native_command_valid"):
      np.testing.assert_array_equal(native[key], data[key])
    ns = data["decision_ns"]
    np.testing.assert_array_equal(ns, np.arange(ticks) * TICKS_NS)
    np.testing.assert_array_equal(
      data["body_state_ns"], np.arange(ticks + 1) * TICKS_NS
    )
    q, v = data["state_q"], data["state_v"]
    mask, action = data["action_mask"], data["action"]
    ik = data["ik_mask"]
    reference = data["reference_valid"] & data["reference_supervise"][:, None, None]
    if (
      not np.isfinite(q).all()
      or not np.isfinite(v).all()
      or not np.isfinite(action[mask]).all()
    ):
      raise ValueError(f"Nonfinite physical or active supervision in {path}")
    np.testing.assert_array_equal(data["nominal_q"][1:], data["command_q"][:-1])
    np.testing.assert_array_equal(data["nominal_v"][1:], data["command_v"][:-1])
    np.testing.assert_array_equal(
      data["nominal_previous_a"][1:], data["applied_acceleration"][:-1]
    )
    raw_a = data["raw_acceleration"]
    expected = (
      (data["status"] == Status.TRACKING)
      & np.isfinite(raw_a)
      & (native["mpc_period_ns"] == TICKS_NS)
      & native["native_command_valid"][:, None]
      & data["feedback_fresh"][:, None]
    )
    for nominal, mpc in (
      ("nominal_q", "mpc_start_q"),
      ("nominal_v", "mpc_start_v"),
      ("nominal_previous_a", "mpc_previous_a"),
    ):
      expected &= np.isclose(data[nominal], data[mpc], atol=1e-9, rtol=0)
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(action[mask], raw_a[mask].astype(np.float32))
    elbow = data["ik_elbow"].reshape(-1, 2, 2)
    elbow_valid = data["elbow_mask"].reshape(-1, 2, 2).all(axis=-1)
    action_counts = {
      "action_supervised_ticks": int(mask.any(1).sum()),
      "action_supervised_axes": int(mask.sum()),
      "kinematic_supervised_ticks": int(ik.any(1).sum()),
      "kinematic_supervised_axes": int(ik.sum()),
      "reference_supervised_ticks": int(reference.any((1, 2)).sum()),
      "reference_supervised_axes": int(reference.sum()),
      "any_optimizer_label_ticks": int(
        (
          mask.any(1) | ik.any(1) | elbow_valid.any(1) | data["reference_supervise"]
        ).sum()
      ),
    }
    return q, v, action, mask, elbow, elbow_valid, action_counts


def motion_coverage(q, v, physical, ik_bounds):
  arm_speed = np.abs(v[:, 2:]).max(axis=1)
  pitch = q[:, 1]
  arm = v[:, 2:]
  previous, now = arm[:-20], arm[20:]
  margin = np.minimum(q - physical[:, 0], physical[:, 1] - q)
  ik_margin = np.minimum(q - ik_bounds[:, 0], ik_bounds[:, 1] - q)
  return {
    "waist_pitch_near_zero_ticks": int((np.abs(pitch) <= 0.02).sum()),
    "waist_pitch_near_zero_first_500ms_ticks": int((np.abs(pitch[:100]) <= 0.02).sum()),
    "waist_yaw_gt_0_25rad_ticks": int((np.abs(q[:, 0]) > 0.25).sum()),
    "waist_pitch_gt_0_25rad_ticks": int((pitch > 0.25).sum()),
    "arm_high_speed_gt_3rad_s_ticks": int((arm_speed > 3.0).sum()),
    "arm_low_speed_0_02_to_0_1rad_s_ticks": int(
      ((arm_speed > 0.02) & (arm_speed <= 0.1)).sum()
    ),
    "arm_near_static_le_0_02rad_s_ticks": int((arm_speed <= 0.02).sum()),
    "arm_axes_slowed_1_to_0_1rad_s_over_100ms_rows": int(
      ((np.abs(previous) >= 1.0) & (np.abs(now) <= 0.1)).any(1).sum()
    ),
    "arm_axes_reversed_ge_0_5rad_s_over_100ms_rows": int(
      ((previous * now < 0) & (np.minimum(np.abs(previous), np.abs(now)) >= 0.5))
      .any(1)
      .sum()
    ),
    "legal_physical_near_boundary_lt_50mrad_ticks": int(
      ((margin >= -1e-6) & (margin < 0.05)).any(1).sum()
    ),
    "legal_effective_ik_near_boundary_lt_50mrad_ticks": int(
      ((ik_margin >= -1e-6) & (ik_margin < 0.05)).any(1).sum()
    ),
  }


def audit(args):
  frozen = json.loads(args.frozen.read_text())
  pack_bytes = args.packs.read_bytes()
  manifest = json.loads(pack_bytes)
  split = manifest["frozen_split"]
  expected = {row["id"]: row for row in frozen["episodes"] if row["split"] == split}
  found = {row["id"]: row for row in manifest["episodes"]}
  if (
    manifest["frozen_sha256"] != digest(args.frozen)
    or not found.keys() <= expected.keys()
  ):
    raise ValueError("Frozen source inventory and pack membership disagree")
  if not args.allow_partial and (
    not manifest["finalized"] or found.keys() != expected.keys()
  ):
    raise ValueError(
      "Wait for finalized packs or explicitly audit a partial publication"
    )
  if len(found) != len(manifest["episodes"]):
    raise ValueError("Duplicate source in pack manifest")

  model = get_spec(hold_roll=True).compile()
  physical = np.stack([model.joint(name).range for name in JOINT_NAMES])
  bounds = effective_bounds(
    CONFIG / "controller.yaml", CONFIG / "analytic_ik_service_node.yaml", ASSET_URDF
  )
  ik_bounds = np.column_stack((bounds["q_min"], bounds["q_max"]))
  q_range = np.stack(
    (np.full(len(JOINT_NAMES), np.inf), np.full(len(JOINT_NAMES), -np.inf))
  )
  speeds = np.zeros((len(JOINT_NAMES), len(SPEED) - 1), dtype=np.int64)
  accelerations = np.zeros((len(JOINT_NAMES), len(ACCEL) - 1), dtype=np.int64)
  elbow_angles = np.zeros((2, 12), dtype=np.int64)
  totals, reasons, per_source, collections = Counter(), Counter(), [], {}

  for ident, entry in found.items():
    record = expected[ident]
    if any(entry[key] != record[key] for key in ("source_sha256", "source", "split")):
      raise ValueError(f"Frozen source identity changed for {ident}")
    collection = Path(entry["collection"])
    if collection not in collections:
      selected = collection.parent / "selection.json"
      metrics = collection / split / "metrics.json"
      selection_bytes, simulation_bytes = selected.read_bytes(), metrics.read_bytes()
      simulation = json.loads(simulation_bytes)
      if any(
        simulation[key] != manifest["provenance"][key]
        for key in ("sha256", "teacher_commit")
      ):
        raise ValueError(f"Native provenance changed at {collection}")
      selections = json.loads(selection_bytes)
      collections[collection] = (
        {r["id"]: r for r in selections},
        {r["input"]: r for r in simulation["simulated"]},
        {
          str(selected): hashlib.sha256(selection_bytes).hexdigest(),
          str(metrics): hashlib.sha256(simulation_bytes).hexdigest(),
        },
      )
    selection, simulations, _ = collections[collection]
    source = selection[ident]
    input_path = Path(source.get("input", ""))
    summary = simulations.get(input_path.name)
    stats = {
      "id": ident,
      "source_sha256": record["source_sha256"],
      "raw_duration_ns": record["source_duration_ns"],
      "status": entry["status"],
    }
    if source.get("input"):
      if not input_path.is_absolute():
        input_path = collection.parent / input_path
      if digest(input_path) != entry["input_sha256"]:
        raise ValueError(f"Resampled input changed at {ident}")
      stats.update(check_targets(input_path))
    if summary is not None:
      raw = collection / split / input_path.stem
      stats["physical_ticks"] = summary["ticks"]
      stats["native_complete"] = (
        summary["ticks"] == summary["expected_ticks"] and summary["failure"] is None
      )
      if stats["physical_ticks"]:
        stats["raw_sha256"] = {
          name: digest(raw / name)
          for name in ("waveform.npz", "native_clock.npz", "ik.npz")
        }
      stats["gap_recovery_count"] = sum(
        row["first_all_axes_tracking_ms_after_gap"] is not None
        for row in summary.get("gap_recovery", [])
      )
    if entry["status"] == "accepted":
      if not stats.get("native_complete") or stats["raw_sha256"] != entry["raw_sha256"]:
        raise ValueError(f"Accepted native trace is incomplete or changed at {ident}")
      pack = args.packs.parent / entry["path"]
      if digest(pack) != entry["sha256"]:
        raise ValueError(f"Packed payload changed at {ident}")
      raw = Path(entry["waveform"])
      q, v, action, mask, elbow, valid, labels = verify_pack(
        pack, raw, stats["physical_ticks"]
      )
      stats.update(labels, **motion_coverage(q, v, physical, ik_bounds))
      stats["max_arm_speed_rad_s"] = float(np.abs(v[:, 2:]).max())
      stats["arm_speed_p95_rad_s"] = float(np.quantile(np.abs(v[:, 2:]).max(1), 0.95))
      stats["waist_range_rad"] = np.ptp(q[:, :2], axis=0).tolist()
      stats["pack_sha256"] = entry["sha256"]
      stats["self_contact_gt_1mm_ticks"] = summary["self_collision_gt_1_mm_ticks"]
      stats["physical_limit_axis_ticks_gt_1mrad"] = sum(
        summary["limit_excursions_gt_1_mrad"].values()
      )
      stats["severe_detachment_axis_ticks"] = sum(
        summary["severe_outward_detachment_ticks_by_axis"]
      )
      q_range[0] = np.minimum(q_range[0], q.min(axis=0))
      q_range[1] = np.maximum(q_range[1], q.max(axis=0))
      for axis in range(len(JOINT_NAMES)):
        speeds[axis] += np.histogram(np.abs(v[:, axis]), SPEED)[0]
        accelerations[axis] += np.histogram(np.abs(action[mask[:, axis], axis]), ACCEL)[
          0
        ]
      for hand in range(2):
        s, c = elbow[valid[:, hand], hand].T
        elbow_angles[hand] += np.histogram(
          np.arctan2(s, c), bins=12, range=(-np.pi, np.pi)
        )[0]
      totals["accepted_physical_ticks"] += len(q)
    else:
      stats["error"] = entry["error"]
      reasons[entry["error"]] += 1
    totals.update(
      {key: value for key, value in stats.items() if type(value) is int and key != "id"}
    )
    totals[entry["status"]] += 1
    per_source.append(stats)

  report = {
    "split": split,
    "finalized": manifest["finalized"],
    "expected_sessions": len(expected),
    "audited_sessions": len(found),
    "frozen_sha256": manifest["frozen_sha256"],
    "pack_manifest_sha256": hashlib.sha256(pack_bytes).hexdigest(),
    "native": manifest["provenance"],
    "collection_provenance_sha256": {
      key: val for _, _, files in collections.values() for key, val in files.items()
    },
    "totals": totals,
    "rejections": reasons,
    "per_source": per_source,
    "hours": {
      "original_arrival_clock": totals["raw_duration_ns"] / 3.6e12,
      "frozen_source_arrival_clock": sum(
        e["source_duration_ns"] for e in expected.values()
      )
      / 3.6e12,
      **{
        key: totals[key] * TICKS_NS / 3.6e12
        for key in (
          "physical_ticks",
          "accepted_physical_ticks",
          "action_supervised_ticks",
          "kinematic_supervised_ticks",
          "reference_supervised_ticks",
          "any_optimizer_label_ticks",
        )
      },
    },
    "physical_q_range_rad": dict(zip(JOINT_NAMES, q_range.T.tolist(), strict=True))
    if totals["accepted"]
    else {},
    "absolute_speed_bin_edges_rad_s": [*SPEED[:-1], "inf"],
    "absolute_supervised_acceleration_bin_edges_rad_s2": [*ACCEL[:-1], "inf"],
    "speed_histogram": dict(zip(JOINT_NAMES, speeds.tolist(), strict=True)),
    "action_histogram": dict(zip(JOINT_NAMES, accelerations.tolist(), strict=True)),
    "arm_angle_histogram": {
      "interval_rad": [-np.pi, np.pi],
      "counts_L_R": elbow_angles.tolist(),
    },
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  if args.out.exists():
    raise FileExistsError(args.out)
  write_json(args.out, report)
  print(
    json.dumps(
      {
        "split": split,
        "finalized": manifest["finalized"],
        "totals": totals,
        "hours": report["hours"],
      }
    ),
    flush=True,
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--frozen", type=Path, required=True)
  parser.add_argument("--packs", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--allow-partial", action="store_true")
  audit(parser.parse_args())


if __name__ == "__main__":
  main()
