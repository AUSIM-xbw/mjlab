"""Bind verified corrected capture, causal BC windows, and fixed D6 draws."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_collect import digest
from mz2603_collect_corrected_dagger import CONFIG_PATH
from mz2603_corrected_e3 import PROFILES, read
from mz2603_prepare_corpus import write_json

from mjlab.tasks.mz2603_distillation.unified.corrected_capture import CAPTURE_CONTRACT
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import (
  archive,
  verify_trajectory_clocks,
)
from mjlab.tasks.mz2603_distillation.unified.export import STAT_KEYS
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_losses import BASE_WEIGHTS
from mjlab.tasks.mz2603_distillation.unified.observation import DT, SLICES, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.storage import write_replay_rows


def check_file(path, sha):
  if digest(path) != sha:
    raise ValueError(f"Frozen SHA-256 changed at {path}")
  return path


def read_capture(root, entry):
  recorded = {}
  for name, ref in entry["files"].items():
    path = root / ref["path"]
    check_file(path, ref["sha256"])
    if path.stat().st_size != ref["bytes"]:
      raise ValueError(f"Captured file size changed at {path}")
    recorded[name] = archive(path)
  return recorded


def verified_prefix(root, entry):
  """Keep the raw file intact and expose only a consecutive verified prefix."""
  captured = read_capture(root, entry)
  actor, teacher = captured["student"], captured["teacher"]
  n = len(actor["decision_ns"])
  raw_history = entry.get("raw_history", False)
  if n != entry["executed_ticks"] or n > entry["expected_ticks"]:
    raise ValueError("Incorrect execution length")
  if raw_history:
    keep = entry["verified_prefix_ticks"]
    if not 0 < keep <= n or (entry["complete_stimulus"] and keep != n):
      raise ValueError("Incorrect R3 prefix")
    if keep != n:
      for arrays in (actor, teacher):
        for key, value in arrays.items():
          if key in ("body_state", "body_state_ns"):
            arrays[key] = value[: keep + 1]
          elif key not in (
            "joint_names",
            "received_target_stamp_ns",
            "received_target_available_ns",
            "received_targets",
            "original_targets",
            "original_target_stamp_ns",
            "original_target_available_ns",
          ) and value.shape[:1] == (n,):
            arrays[key] = value[:keep]
  elif n != entry["expected_ticks"]:
    raise ValueError("Formal D6 requires complete verified Train recordings")
  verify_trajectory_clocks(actor, teacher)
  return captured


def checked_arrays(root, entry):
  data = verified_prefix(root, entry)
  actor, teacher = data["student"], data["teacher"]
  raw_history = entry.get("raw_history", False)
  np.testing.assert_array_equal(actor["owner"][1:], actor["next_owner"][:-1])
  obs = actor["observation_482"]
  preserve = ~actor["reseed"][1:]
  np.testing.assert_array_equal(
    obs[1:, SLICES["ik_q"]][preserve, -N:],
    actor["used_ik"][:-1][preserve],
  )
  accepted = actor["ik_admitted"]
  np.testing.assert_array_equal(
    actor["predicted_ik" if raw_history else "projected_ik"][accepted],
    actor["used_ik"][accepted],
  )
  qa, va = teacher["teacher_nominal_start_q"], teacher["teacher_nominal_start_v"]
  applied = teacher["teacher_action_preview_a"]
  np.testing.assert_allclose(
    teacher["teacher_action_preview_q"],
    qa + DT * va + DT**2 * applied / 2,
    rtol=0,
    atol=1e-10,
  )
  np.testing.assert_allclose(
    teacher["teacher_action_preview_v"], va + DT * applied, rtol=0, atol=1e-10
  )
  np.testing.assert_array_equal(
    teacher["teacher_action_preview_endpoint_ns"], actor["command_endpoint_ns"]
  )
  a_mask, ik_mask, elbow = (
    teacher["action_mask"],
    teacher["ik_mask"],
    teacher["elbow_mask"],
  )
  ref, validity = teacher["reference_mask"], teacher["validity_mask"]
  active = a_mask.any(1) | ik_mask.any(1)
  if (
    np.any(active & (actor["owner"] != "student"))
    or np.any(
      a_mask
      & (
        ~teacher["teacher_action_candidate_mask"]
        | (teacher["teacher_action_improvement"] <= 0)
      )
    )
    or np.any(ik_mask & (teacher["teacher_branch_result"] != "compatible")[:, None])
    or ref.any()
    or validity.any()
    or not np.isfinite(applied[a_mask]).all()
    or int(active.sum()) != entry["counts"]["supervised_ticks"]
  ):
    raise ValueError(
      "Effective labels disagree with the capture/historical branch masks"
    )
  return {
    "observation": obs,
    "action": applied.astype(np.float32),
    "action_mask": a_mask,
    "ik_q": teacher["teacher_ik_q"],
    "ik_mask": ik_mask,
    "ik_elbow": teacher["teacher_ik_elbow"],
    "elbow_mask": elbow,
    "reference_q": teacher["teacher_reference_q"],
    "reference_v": teacher["teacher_reference_v"],
    "reference_valid": ref,
    "validity_mask": validity,
    "eligible": active,
    "decision_ns": actor["decision_ns"],
    "branch_compatible": teacher["teacher_branch_result"] == "compatible",
    "student_owned": actor["owner"] == "student",
  }


def inherited_bc(prior, parent):
  plan = read(prior / "training-plan/manifest.json")
  bc_path = check_file(Path(plan["bc_manifest"]), plan["bc_sha256"])
  bc = read(bc_path)
  frozen = read(check_file(Path(bc["frozen"]), bc["frozen_sha256"]))
  old_train = {
    row["source_sha256"] for row in frozen["episodes"] if row["split"] == "train"
  }
  if any(
    row["kind"] != "bc" or row["source_sha256"] not in old_train
    for row in bc["episodes"]
  ):
    raise ValueError("Inherited BC manifests contain non-Train recordings")
  norm = check_file(Path(bc["normalization"]), bc["normalization_sha256"])
  original, selected = [
    torch.load(path, map_location="cpu", weights_only=True)["policy_state_dict"]
    for path in (
      check_file(Path(bc["j0"]), bc["j0_sha256"]),
      check_file(Path(parent["path"]), parent["sha256"]),
    )
  ]
  if not all(torch.equal(original[key], selected[key]) for key in STAT_KEYS):
    raise ValueError("Selected BC parent has different normalization or bounds")
  stats = read(norm)
  packs = read(check_file(Path(bc["packs"]), bc["packs_sha256"]))
  if (
    packs["frozen_split"] != "train"
    or packs["normalization_sha256"] != digest(norm)
    or any(
      not torch.equal(
        original[key], torch.as_tensor(stats[key], dtype=original[key].dtype)
      )
      for key in STAT_KEYS
    )
  ):
    raise ValueError("Normalization was not fitted on Train")
  return bc_path, bc, norm, plan


def matched_prior_counts(prior, entries, mapped):
  """Compare the same source and tick support across old and new captures."""
  old = read(prior / "dagger-data/manifest.json")
  old_index = {row["id"]: row for row in old["episodes"]}
  counts = Counter()
  for i, entry in enumerate(entries):
    ident = entry["source"]["id"]
    if ident not in old_index:
      continue
    previous = old_index[ident]
    if previous["source_sha256"] != entry["source"]["source_sha256"]:
      raise ValueError(f"Old capture source fingerprint differs at {ident}")
    old_arrays = Path(previous["arrays"])
    start, stop = mapped["episode_offsets"][i : i + 2]
    if stop - start != previous["ticks"]:
      raise ValueError(f"Old capture tick support differs at {ident}")
    old_ik = np.load(old_arrays / "ik_mask.npy", mmap_mode="r", allow_pickle=False)
    old_ref = np.load(
      old_arrays / "reference_valid.npy", mmap_mode="r", allow_pickle=False
    )
    new_actor = mapped["student_owned"][start:stop]
    counts.update(
      {
        "recordings": 1,
        "shared_student_ticks": int(new_actor.sum()),
        "old_ik_axis_labels": int(old_ik[new_actor].sum()),
        "new_compatible_ik_axis_labels": int(
          mapped["ik_mask"][start:stop][new_actor].sum()
        ),
        "old_reference_nodes": int(old_ref[new_actor].sum()),
        "new_compatible_reference_nodes": int(
          mapped["reference_valid"][start:stop][new_actor].sum()
        ),
      }
    )
  return dict(counts)


def prepare(args):
  config = yaml.safe_load(args.config.read_text())
  settings = config["training"] | {"base_weights": BASE_WEIGHTS}
  if (
    settings["updates"] != 256
    or settings["bc_bptt"] != 64
    or settings["checkpoint_period"] != 64
  ):
    raise ValueError("Prepare only the frozen 256-step D6 recipe")
  capture = read(args.capture)
  selection = read(args.parent)
  if not (
    capture["contract"] == CAPTURE_CONTRACT
    and capture["train_ready"]
    and not capture["pilot"]
    and capture["split"] == "train"
    and selection["freeze_passed"]
    and capture["parent_selection_sha256"] == digest(args.parent)
    and capture["parent"]["sha256"] == selection["parent_sha256"]
    and capture["mechanism"]["name"] == selection["mechanism"]
    and capture["profiles_sha256"] == digest(args.profiles)
    and capture["capture_config_sha256"] == digest(args.config)
  ):
    raise ValueError(
      "D6 requires fresh capture from the frozen corrected mechanism and parent"
    )
  bc_path, bc, norm, old_plan = inherited_bc(args.prior, capture["parent"])
  for name in ("executor", "arm_angles"):
    check_file(Path(capture[name]["path"]), capture[name]["sha256"])
  new_rows = [entry for entry in capture["recordings"] if entry["train_retained"]]
  if any(not entry["complete_stimulus"] for entry in new_rows):
    raise ValueError("Cannot optimize a truncated recording")
  lengths = [entry["executed_ticks"] for entry in new_rows]
  offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
  args.out.mkdir(parents=True, exist_ok=False)

  def chunks():
    for i, row in enumerate(new_rows):
      yield (
        np.arange(offsets[i], offsets[i + 1], dtype=np.int64),
        checked_arrays(args.capture.parent, row),
      )

  mapped, digests = write_replay_rows(args.out / "fixed-observation", offsets, chunks())
  eligible = np.flatnonzero(mapped["eligible"])
  if len(eligible) != capture["retained"]["supervised_ticks"]:
    raise ValueError("Capture supervision budget differs from the verified rows")
  horizon = settings["updates"]
  old_draw = check_file(
    args.prior / "training-plan/draws.npz", old_plan["draws_sha256"]
  )
  with np.load(old_draw, allow_pickle=False) as previous:
    windows = previous["bc_windows"][:horizon]
    mask = previous["bc_mask"][:horizon]
  # Accumulate the intended allocation over visits. Rounding does not add an
  # extra example at each update or repeatedly pick the same DAgger row.
  ratio = settings["dagger_fraction"] / (1 - settings["dagger_fraction"])
  d_edges = np.r_[0, np.rint(mask.sum(axis=(1, 2)).cumsum() * ratio)].astype(np.int64)
  rng = np.random.default_rng(config["sampling"]["seed"])
  dagger = rng.choice(eligible, size=d_edges[-1], replace=False)
  members = np.searchsorted(offsets, dagger, side="right") - 1
  ticks = dagger - offsets[members]
  raw_ids = np.array([row["source"]["id"] for row in new_rows], dtype=np.int32)
  b_rows = []
  for update, (select, used) in enumerate(zip(windows, mask, strict=True), start=1):
    lane, time = np.where(used)
    b_rows.append(
      np.column_stack(
        (
          np.full(len(lane), update),
          select[lane, 0],
          select[lane, 1] + time,
        )
      ).astype(np.int32)
    )
  b_rows = np.concatenate(b_rows)
  plan_path = args.out / "sample-plan.npz"
  np.savez_compressed(
    plan_path,
    bc_windows=windows,
    bc_mask=mask,
    bc_index=b_rows,
    dagger_rows=dagger,
    dagger_offsets=d_edges,
    dagger_recording_id=raw_ids[members],
    dagger_tick=ticks,
    dagger_segment=ticks // config["sampling"]["logical_segment_ticks"],
  )
  # Exposures above are a frozen plan. The trainer logs executed rows per step.
  coverage = {
    "planned_bc_presentation": len(b_rows),
    "planned_bc_unique_recording_ticks": len(np.unique(b_rows[:, 1:], axis=0)),
    "planned_dagger_presentation": len(dagger),
    "planned_dagger_unique_recording_ticks": len(np.unique(dagger)),
    "available_dagger_ticks": len(eligible),
    "dagger_fraction": len(dagger) / (len(b_rows) + len(dagger)),
    "dagger_recording_id_counts": dict(Counter(map(int, raw_ids[members]))),
    "matched_previous_source_coverage": matched_prior_counts(
      args.prior, new_rows, mapped
    ),
    "supervised_minutes": len(eligible) * TICKS_NS / 60e9,
  }
  write_json(args.out / "PLANNED_EXPOSURE.json", coverage)
  recipe = {
    "settings": settings,
    "capture": str(args.capture.resolve()),
    "capture_sha256": digest(args.capture),
    "parent_selection": str(args.parent.resolve()),
    "parent_selection_sha256": digest(args.parent),
    "checkpoint": capture["parent"],
    "mechanism": capture["mechanism"]["name"],
    "profiles": str(args.profiles.resolve()),
    "profiles_sha256": digest(args.profiles),
    "config": str(args.config.resolve()),
    "config_sha256": digest(args.config),
    "bc_manifest": str(bc_path),
    "bc_manifest_sha256": digest(bc_path),
    "normalization": str(norm),
    "normalization_sha256": digest(norm),
    "bc_array_indexes": [
      int(i) for i in sorted(set(windows[..., 0].flatten().tolist()).difference({-1}))
    ],
    "arm_angles": capture["arm_angles"],
    "dagger_files": digests,
    "sample_plan_sha256": digest(plan_path),
    "stopped_after": settings["updates"],
    "reference_validity_in_dagger": "masked until compatible Teacher spline history is observable",
    "optimizer_updates_during_preparation": 0,
  }
  write_json(args.out / "uncalibrated-recipe.json", recipe)
  print(coverage, flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("prior", "capture", "parent", "out"):
    parser.add_argument(f"--{name}", required=True, type=Path)
  parser.add_argument("--config", default=CONFIG_PATH, type=Path)
  parser.add_argument("--profiles", default=PROFILES, type=Path)
  prepare(parser.parse_args())


if __name__ == "__main__":
  main()
