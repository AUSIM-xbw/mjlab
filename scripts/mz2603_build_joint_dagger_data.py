"""Verify frozen BC and physically executed DAgger episodes for joint training."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_collect_unified_dagger import source_clock_errors
from mz2603_prepare_corpus import write_json

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import (
  COUNTERFACTUAL_CONTRACT,
  archive,
  counterfactual_targets,
  verify_trajectory_clocks,
)
from mjlab.tasks.mz2603_distillation.unified.export import STAT_KEYS, load_policy
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_data import (
  COLUMNS,
  DIFFICULTY,
  supervise_mask,
)
from mjlab.tasks.mz2603_distillation.unified.observation import (
  SLICES,
  TICKS_NS,
  history_from_observation,
)
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  AXES,
  BODY_AXES,
  candidate_admissible,
)
from mjlab.tasks.mz2603_distillation.unified.storage import MappedArrays

J0_SHA256 = "ac533b61a78d4dae848109f6f6366d38d60418e1f8c315d8709615067d5f83ce"
TASK_POSITION_M = 0.030
TASK_ROTATION_RAD = float(np.deg2rad(5))
TASK_MAX_WEIGHT = 3.0


def read(path):
  return json.loads(path.read_bytes())


def verify_j0(checkpoint, normalization=None):
  if digest(checkpoint) != J0_SHA256:
    raise ValueError("Initial weights differ from frozen C1 Response epoch 3")
  policy = load_policy(checkpoint, "cpu", test_only=False)
  if normalization is not None:
    norm = read(normalization)
    for key in STAT_KEYS:
      tensor = getattr(policy, key)
      if not torch.equal(tensor, torch.as_tensor(norm[key], dtype=tensor.dtype)):
        raise ValueError(f"Frozen J0 normalization differs for {key}")
  return policy


def freeze_bc_row(row, *, args, sources, coverage):
  ident = row["id"]
  expected = sources[ident]
  stats = coverage[ident]
  if (
    row["source_sha256"] != expected["source_sha256"]
    or stats["pack_sha256"] != row["sha256"]
  ):
    raise ValueError(f"Old source, coverage and pack differ for {ident}")
  path = args.packs.parent / row["path"]
  key = row["sha256"]
  if digest(path) != key:
    raise ValueError(f"Frozen BC pack SHA differs for {path}")
  folder = args.cache / "episodes" / key
  index_path = folder / "index.json"
  index = read(index_path)
  columns = (
    *COLUMNS,
    "state_q",
    "target_origin_ns",
    "source_sha256",
    "split",
    "status",
    "raw_acceleration",
  )
  if (
    index["identity"]["pack_sha256"] != key
    or index["extra"]["source_sha256"] != row["source_sha256"]
    or index["extra"]["split"] != "train"
    or any(name not in index["arrays"] for name in columns)
  ):
    raise ValueError(f"Wrong cached BC source {ident}")
  arrays = MappedArrays(folder, columns)
  used = supervise_mask(arrays)
  if (
    len(used) != row["audit"]["ticks"]
    or len(used) != index["extra"]["ticks"]
    or int(used.sum()) != stats["any_optimizer_label_ticks"]
    or not np.array_equal(arrays["decision_ns"], np.arange(len(used)) * TICKS_NS)
  ):
    raise ValueError(f"Cached BC mask or clock differs from finalized data for {ident}")
  bits = args.out / "masks" / f"{ident}.npy"
  np.save(bits, used, allow_pickle=False)
  return {
    "id": ident,
    "kind": "bc",
    "source_sha256": row["source_sha256"],
    "pack": str(path),
    "pack_sha256": key,
    "arrays": str(folder),
    "array_index_sha256": digest(index_path),
    "eligible": str(bits),
    "eligible_sha256": digest(bits),
    "ticks": len(used),
    "supervised_ticks": int(used.sum()),
    "action_ticks": int(arrays["action_mask"].any(-1).sum()),
    "stratum": [
      Path(expected["source_parts"][0]["path"]).name[:8],
      int(np.searchsorted([0.5, 1.5, 3.0], stats["arm_speed_p95_rad_s"])),
      bool(max(stats["waist_range_rad"]) >= 0.25),
      bool(stats["original_gaps_gt_40ms"] or stats["original_both_hands_missing"]),
    ],
  }


def build_bc(args):
  packs = read(args.packs)
  frozen = read(args.frozen)
  audit = read(args.coverage)
  norm = args.packs.parent / "normalization.json"
  if (
    not packs["finalized"]
    or packs["frozen_split"] != "train"
    or packs["frozen_sha256"] != digest(args.frozen)
    or packs["normalization_sha256"] != digest(norm)
    or audit["pack_manifest_sha256"] != digest(args.packs)
  ):
    raise ValueError("BC inputs disagree with last round's frozen corpus")
  verify_j0(args.j0, norm)
  sources = {row["id"]: row for row in frozen["episodes"] if row["split"] == "train"}
  coverage = {row["id"]: row for row in audit["per_source"]}
  rows = sorted(
    (row for row in packs["episodes"] if row["status"] == "accepted"),
    key=lambda row: row["id"],
  )
  if len(rows) != 975 or len({row["id"] for row in rows}) != len(rows):
    raise ValueError("Expected all 975 distinct accepted BC Train recordings")
  args.out.mkdir(parents=True, exist_ok=False)
  (args.out / "masks").mkdir()
  with ThreadPoolExecutor(max_workers=args.workers) as pool:
    verify = partial(freeze_bc_row, args=args, sources=sources, coverage=coverage)
    records = []
    for result in pool.map(verify, rows):
      records.append(result)
      if len(records) % 100 == 0:
        print(f"BC packs verified: {len(records)}/975", flush=True)
  write_json(
    args.out / "manifest.json",
    {
      "j0": str(args.j0.resolve()),
      "j0_sha256": J0_SHA256,
      "normalization": str(norm.resolve()),
      "normalization_sha256": digest(norm),
      "frozen": str(args.frozen.resolve()),
      "frozen_sha256": digest(args.frozen),
      "packs": str(args.packs.resolve()),
      "packs_sha256": digest(args.packs),
      "episodes": records,
      "totals": {
        name: sum(row[name] for row in records)
        for name in ("ticks", "supervised_ticks", "action_ticks")
      },
    },
  )


def train_targets(student, expert, events, policy, bounds):
  verify_trajectory_clocks(student, expert)
  labels = counterfactual_targets(student, expert, events, verify_ik=True)
  state = student["body_state"][:-1]
  measured_q = state[:, AXES]
  executed_feedback_q = student["body_state"][1:, AXES]
  body_cmd = student["body_cmd"]
  trained_q, trained_v = body_cmd[..., 0], body_cmd[..., 1]
  source_error = source_clock_errors(student, int(student["target_origin_ns"]))
  if any(
    not np.array_equal(value, student[key], equal_nan=True)
    for key, value in source_error.items()
  ):
    raise ValueError(
      "Recorded task error does not match original target and physical time"
    )
  valid = source_error["source_clock_task_valid"]
  p = source_error["source_clock_task_position_m"]
  r = source_error["source_clock_task_rotation_rad"]
  scaled = 0.5 * p / TASK_POSITION_M + 0.5 * r / TASK_ROTATION_RAD
  error = np.where(valid, scaled, 0).sum(1) / np.maximum(1, valid.sum(1))
  weight = np.clip(1 + error, 1, TASK_MAX_WEIGHT).astype(np.float32)

  obs = torch.from_numpy(labels["observation"])
  history = history_from_observation(obs)
  q = torch.where(
    torch.from_numpy(labels["ik_mask"]),
    torch.from_numpy(labels["ik_q"]),
    history.q[:, -1],
  )
  elbow = torch.where(
    torch.from_numpy(labels["elbow_mask"]),
    torch.from_numpy(labels["ik_elbow"]),
    history.elbow,
  )
  feasible = candidate_admissible(
    q,
    elbow,
    history.q[:, -1],
    policy.q_min,
    policy.q_max,
    policy.v_max,
    obs[:, SLICES["ik_dt"]][:, 0],
    initializing=history.initializing,
  ).numpy()
  tagged = labels["ik_mask"].any(-1)
  # The host's short-step IK gate checks whether this new pose can replace
  # Student IK history. The native reference/action already start at the
  # actual executed q/v/a. A failed history admission alone says nothing
  # about that MPC query's physical validity.
  teacher_angles = labels["ik_elbow"].reshape(-1, 2, 2)
  current_angles = history.elbow.numpy().reshape(-1, 2, 2)
  angle_valid = labels["elbow_mask"].reshape(-1, 2, 2).all(-1)
  magnitude = np.linalg.norm(teacher_angles, axis=-1) * np.linalg.norm(
    current_angles, axis=-1
  )
  cosine = (teacher_angles * current_angles).sum(-1) / np.maximum(magnitude, 1e-8)
  elbow_branch = (angle_valid & (cosine < 0.5)).any(-1)
  incompatible = tagged & (~feasible | elbow_branch)
  nominal_start = expert["teacher_nominal_start_q"]
  ref_far = (
    (
      np.abs(labels["reference_q"] - nominal_start[:, None])
      > (0.60 + 0.025 * policy.v_max.numpy())[None, None]
    )
    & labels["reference_valid"]
  ).any((1, 2))
  incompatible_ref = elbow_branch | ref_far
  physical = (
    (executed_feedback_q < bounds.lower - 0.001)
    | (executed_feedback_q > bounds.upper + 0.001)
  ).any(-1)
  nominal = (
    (trained_q < bounds.lower - 0.001) | (trained_q > bounds.upper + 0.001)
  ).any(-1)
  detached = bounds.sustained(
    bounds.axis_mask(trained_q, trained_v, executed_feedback_q)
  ).any(-1)
  collision = student["penetration_mm"] > 1.0
  safe = ~(physical | detached | collision)
  use_ik = feasible & ~elbow_branch & safe
  use_downstream = safe & ~incompatible_ref
  labels["ik_mask"] &= use_ik[:, None]
  labels["elbow_mask"] &= use_ik[:, None]
  labels["action_mask"] &= use_downstream[:, None]
  labels["reference_valid"] &= use_downstream[:, None, None]
  # Pure empty-reference frames remain replay context and cannot inflate the
  # effective duration of a completely held trajectory.
  primary = (
    labels["action_mask"].any(-1)
    | labels["ik_mask"].any(-1)
    | labels["reference_valid"].any((1, 2))
  )
  labels["reference_supervise"] &= use_downstream & primary

  origin = int(student["target_origin_ns"])
  event = student["target_index"] >= 0
  vel = state[:, BODY_AXES + AXES]
  reversal = np.zeros(len(state), dtype=bool)
  if len(state) > 20:
    reversal[20:] = (
      (vel[:-20, 2:] * vel[20:, 2:] < 0)
      & (np.minimum(np.abs(vel[:-20, 2:]), np.abs(vel[20:, 2:])) >= 0.5)
    ).any(-1)
  difficulty = np.stack(
    (
      event & ~student["ik_admitted"],
      np.isin(student["mode"], ("braking", "hold")),
      nominal,
      student["reseed"],
      (np.max(np.abs(vel[:, 2:]), axis=-1) < 0.1),
      reversal,
      error >= 1,
    ),
    axis=-1,
  )
  data = labels | {
    "state_q": measured_q,
    "decision_ns": student["decision_ns"],
    "source_ns": np.where(event, student["target_stamp_ns"] + origin, -1),
    "target_arrival_ns": np.where(event, student["target_available_ns"] + origin, -1),
    "event_present": event,
    "reseed": student["reseed"],
    "feedback_fresh": student["feedback_fresh"],
    "guard_reason": student["guard_reason"],
    "target_origin_ns": np.asarray(origin, dtype=np.int64),
    "task_weight": weight,
    "difficulty": difficulty,
  }
  supervised = supervise_mask(data)
  stats = {
    "supervised_ticks": int(supervised.sum()),
    "action_ticks": int(labels["action_mask"].any(-1).sum()),
    "action_axis_samples": int(labels["action_mask"].sum()),
    "ik_axis_samples": int(labels["ik_mask"].sum()),
    "elbow_elements": int(labels["elbow_mask"].sum()),
    "reference_nodes": int(labels["reference_valid"].sum()),
    "reference_validity_ticks": int(labels["reference_supervise"].sum()),
    "rejected_ik_branch_incompatible": int(incompatible.sum()),
    "rejected_downstream_branch_incompatible": int(incompatible_ref.sum()),
    "large_elbow_branch_difference_ticks": int(elbow_branch.sum()),
    "reference_outside_nominal_branch_guard_ticks": int(ref_far.sum()),
    "ik_rejection_not_used_as_downstream_veto": int(
      (incompatible & ~incompatible_ref).sum()
    ),
    "physical_limit_ticks": int(physical.sum()),
    "nominal_limit_ticks": int(nominal.sum()),
    "severe_detachment_ticks": int(detached.sum()),
    "self_collision_ticks": int(collision.sum()),
    "task_labels_by_hand": valid.sum(0).tolist(),
    "task_weights_gt_1_supervised_ticks": int(((weight > 1) & supervised).sum()),
    "difficulty_ticks": dict(
      zip(DIFFICULTY, difficulty[supervised].sum(0).tolist(), strict=True)
    ),
  }
  return data, supervised, stats


def build_dagger(args):
  policy = verify_j0(args.j0)
  bounds = DetachmentRule.from_config()
  frozen = read(args.frozen)
  members = {row["id"]: row for row in frozen["episodes"]}
  selection = read(args.selection)
  picked = {row["id"]: row for row in selection if "input" in row}
  held = {
    p["sha256"]
    for row in read(args.new_frozen)["episodes"]
    if row["split"] != "train"
    for p in row["source_parts"]
  }
  held |= {
    p["sha256"]
    for row in frozen["episodes"]
    if row["split"] != "train"
    for p in row["source_parts"]
  }
  args.out.mkdir(parents=True, exist_ok=False)
  records, exclusions, captures = [], [], {}
  seen = set()
  raw_visited_ticks = 0
  for path in args.capture:
    raw = read(path)
    if (
      raw["engineering_smoke"]
      and not args.engineering
      or raw.get("failure")
      or raw["checkpoint_sha256"] != J0_SHA256
      or raw["data_contract"] != COUNTERFACTUAL_CONTRACT
      or raw["frozen_source_sha256"] != digest(args.frozen)
      or raw["prepared_selection_sha256"] != digest(args.selection)
      or raw["split"] != "train"
    ):
      raise ValueError(f"Unexpected capture provenance at {path}")
    captures[str(path.resolve())] = digest(path)
    for entry in raw["episodes"]:
      raw_visited_ticks += entry["executed_ticks"]
      ident = entry["source_id"]
      source, prepared = members[ident], picked[ident]
      if (
        ident in seen
        or source["split"] != "train"
        or source["source_sha256"] != entry["source_sha256"]
        or any(part["sha256"] in held for part in source["source_parts"])
        or prepared["input_sha256"] != entry["input_sha256"]
        or digest(Path(entry["input_path"])) != prepared["input_sha256"]
      ):
        raise ValueError(f"Leaked, duplicated or mismatched stimulus {ident}")
      seen.add(ident)
      if (
        not entry["eligible_for_same_state_supervision"]
        and not args.engineering
        or entry.get("failure")
        or entry.get("initial_state_source") != "measured"
      ):
        exclusions.append(
          {"id": ident, "reason": entry.get("failure") or "ineligible_capture"}
        )
        continue
      payload = {}
      for key, value in entry["files"].items():
        source_path = (path.parent / value["path"]).resolve()
        if (
          not source_path.is_relative_to(path.parent.resolve())
          or digest(source_path) != value["sha256"]
        ):
          raise ValueError(f"Capture digest differs for {source_path}")
        payload[key] = archive(source_path)
      student, expert = payload["student_execution"], payload["teacher_counterfactual"]
      data, mask, stats = train_targets(
        student, expert, payload.get("teacher_ik_events", {}), policy, bounds
      )
      if not mask.any():
        exclusions.append(
          {"id": ident, "reason": "no_labels_after_same_state_quality_checks"}
        )
        continue
      folder = args.out / str(ident)
      folder.mkdir()
      for key, values in data.items():
        np.save(folder / f"{key}.npy", values, allow_pickle=False)
      eligible = folder / "eligible.npy"
      np.save(eligible, mask, allow_pickle=False)
      write_json(
        folder / "index.json", {p.name: digest(p) for p in sorted(folder.glob("*.npy"))}
      )
      records.append(
        {
          "id": ident,
          "kind": "dagger",
          "source_sha256": source["source_sha256"],
          "capture_manifest": str(path.resolve()),
          "raw": entry["files"],
          "arrays": str(folder.resolve()),
          "array_index_sha256": digest(folder / "index.json"),
          "eligible": str(eligible.resolve()),
          "eligible_sha256": digest(eligible),
          "ticks": len(mask),
          "stratum": [source.get("device", "prior"), source.get("capture", "")[:8]],
          **stats,
        }
      )
      print(
        f"Verified DAgger {ident}: {stats['supervised_ticks']}/{len(mask)} supervised",
        flush=True,
      )
  supervised = sum(row["supervised_ticks"] for row in records)
  hours = supervised * TICKS_NS / 3.6e12
  write_json(
    args.out / "manifest.json",
    {
      "j0_sha256": J0_SHA256,
      "engineering": args.engineering,
      "captures": captures,
      "frozen_sha256": digest(args.frozen),
      "new_frozen_sha256": digest(args.new_frozen),
      "selection_sha256": digest(args.selection),
      "excluded": exclusions,
      "episodes": records,
      "supervised_hours": hours,
      "captured_episodes": len(seen),
      "captured_hours_before_exclusions": raw_visited_ticks * TICKS_NS / 3.6e12,
      "retained_episode_context_hours": sum(row["ticks"] for row in records)
      * TICKS_NS
      / 3.6e12,
      "totals": {
        "supervised_ticks": supervised,
        "action_ticks": sum(row["action_ticks"] for row in records),
        "action_axis_samples": sum(row["action_axis_samples"] for row in records),
        "ik_axis_samples": sum(row["ik_axis_samples"] for row in records),
        "reference_nodes": sum(row["reference_nodes"] for row in records),
        "difficulty_ticks": dict(
          sum((Counter(row["difficulty_ticks"]) for row in records), Counter())
        ),
      },
      "quality_rule": {
        "ik": "existing Student continuity plus native matched elbow branch",
        "reference_and_action": "independent native-clock, nominal reference and elbow checks",
        "elbow_cosine_min": 0.5,
        "reference_nominal_guard_base_rad": 0.60,
        "reference_nominal_guard_speed_time_s": 0.025,
        "empty_reference_only_frames_counted_as_supervision": False,
      },
      "task_scales": {
        "position_m": TASK_POSITION_M,
        "rotation_rad": TASK_ROTATION_RAD,
        "side_reduction": "equal weight per available hand",
        "min_weight": 1,
        "max_weight": TASK_MAX_WEIGHT,
        "beta": 1.0,
      },
    },
  )
  if not args.engineering and not 0.5 <= hours <= 1.0:
    raise ValueError(
      f"Initial collection needs 0.5–1 supervised hours, observed {hours:.4f}"
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  bc, dagger = commands.add_parser("bc"), commands.add_parser("dagger")
  for command in (bc, dagger):
    for flag in ("j0", "frozen", "out"):
      command.add_argument(f"--{flag}", required=True, type=Path)
  for flag in ("packs", "coverage", "cache"):
    bc.add_argument(f"--{flag}", required=True, type=Path)
  bc.add_argument("--workers", type=int, default=4)
  for flag in ("selection", "new-frozen"):
    dagger.add_argument(f"--{flag}", required=True, type=Path)
  dagger.add_argument("--capture", required=True, type=Path, nargs="+")
  dagger.add_argument("--engineering", action="store_true")
  args = parser.parse_args()
  (build_bc if args.command == "bc" else build_dagger)(args)


if __name__ == "__main__":
  main()
