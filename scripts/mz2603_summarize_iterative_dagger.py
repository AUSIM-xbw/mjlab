"""Assemble the finalized multi-round experiment evidence and model selection."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_iterative_eval import compare, indicators, response
from mz2603_prepare_corpus import write_json
from mz2603_select_corrected_d6 import position

ANCHOR = "D6-000128"
J0 = "J0-000000"


def timing(root, frozen, state, audits):
  began = datetime.fromisoformat(frozen["started_at"])
  finished = datetime.fromisoformat(state["last_updated"])
  measured = datetime.now().astimezone()
  pipeline: dict[str, float] = defaultdict(float)
  intervals = []

  def record(section, start, seconds):
    pipeline[section] += seconds
    intervals.append(
      (max(began, start), min(start + timedelta(seconds=seconds), finished))
    )

  def legacy_elapsed(section, file):
    seconds = float(file.read_text().splitlines()[-1])
    end = datetime.fromtimestamp(file.stat().st_mtime, tz=began.tzinfo)
    record(section, end - timedelta(seconds=seconds), seconds)

  for file in root.glob("DAGR-*/**/logs/*.json"):
    item = read(file)
    if item["exit_code"] is not None:
      record(
        item["section"], datetime.fromisoformat(item["begin"]), item["wall_seconds"]
      )
  for stage in ("phase-a-teacher", "phase-a-students", "phase-a-original-j0"):
    file = root / "logs" / f"{stage}.time"
    if file.is_file():
      legacy_elapsed("physical_evaluation", file)
  for file in root.glob("DAGR-*/logs/round-preprocess.time"):
    legacy_elapsed("dagger_data", file)
  occupied, previous_end = 0.0, began
  for start, end in sorted(intervals):
    occupied += max(0.0, (end - max(start, previous_end)).total_seconds())
    previous_end = max(end, previous_end)
  actual = sum(row["optimization_wall_seconds"] for row in audits)
  return {
    "started_at": began.isoformat(),
    "rounds_finished_at": finished.isoformat(),
    "reported_at": measured.isoformat(),
    "wall_clock_seconds_at_report": (measured - began).total_seconds(),
    "research_wall_seconds_through_last_round": (finished - began).total_seconds(),
    "measured_stage_wall_union_seconds": occupied,
    "engineering_diagnostics_and_other_wall_seconds_estimate": max(
      0.0, (finished - began).total_seconds() - occupied
    ),
    "post_round_report_assembly_seconds": (measured - finished).total_seconds(),
    "update_loop_wall_seconds": actual,
    "cuda_training_stream_seconds": sum(
      row["cuda_timing"]["cuda_training_stream_ms"] or 0 for row in audits
    )
    / 1000,
    "cuda_adamw_stream_seconds": sum(
      row["cuda_timing"]["cuda_adamw_stream_ms"] or 0 for row in audits
    )
    / 1000,
    "stage_wall_seconds": dict(pipeline),
    "cuda_timing_scope": "CUDA event elapsed time on the training stream. May include launch and synchronization gaps.",
  }


def verify_isolation(prior, root, frozen, rounds, audits):
  source_manifests = [
    prior / "sources/train_and_fixed_evaluation.json",
    prior / "sources/new_frozen.json",
  ]
  sources = [row for path in source_manifests for row in read(path)["episodes"]]
  train = {row["source_sha256"]: row for row in sources if row["split"] == "train"}
  held = {
    sha
    for row in sources
    if row["split"] != "train"
    for sha in (row["source_sha256"], *(part["sha256"] for part in row["source_parts"]))
  }
  verified_rounds = {}
  for trial, audit in zip(rounds, audits, strict=True):
    path = root / trial["round"]
    capture = read(path / "capture/manifest.json")
    for row in capture["recordings"]:
      stimulus = row["source"]
      source = train.get(stimulus["source_sha256"])
      hashes = {
        stimulus["source_sha256"],
        *(p["sha256"] for p in stimulus["source_parts"]),
      }
      if (
        source is None
        or hashes & held
        or stimulus["split"] != "train"
        or source["id"] != stimulus["id"]
        or source["source_parts"] != stimulus["source_parts"]
      ):
        raise ValueError(f"Train capture overlaps a held-out session in {path}")
    for list_name in ("bc_recordings", "dagger_recordings"):
      if any(
        row["source_sha256"] not in train or row["source_sha256"] in held
        for row in audit["sampling"][list_name]
      ):
        raise ValueError(f"Realized {list_name} left the frozen Train split")
    verified_rounds[path.name] = {
      "physically_attempted_train_recordings": len(capture["recordings"]),
      "bc_train_sources_seen": len(audit["sampling"]["bc_recordings"]),
      "dagger_train_sources_seen": len(audit["sampling"]["dagger_recordings"]),
    }
  validation = {
    row["input"]: row
    for row in [*frozen["fixed_validation"], *frozen["new_validation"]]
  }
  evaluation_protocols = [
    root / "phase-a-students/protocol.json",
    root / "phase-a-original-j0/protocol.json",
    *sorted(root.glob("DAGR-*/through-*/e3-*/protocol.json")),
  ]
  for path in evaluation_protocols:
    evaluation = read(path)
    if (
      evaluation["test_episodes"]
      or evaluation["optimizer_updates"]
      or not evaluation["teacher_reference_only"]
      or any(validation.get(row["input"]) != row for row in evaluation["inputs"])
    ):
      raise ValueError(f"Unexpected input, split or control ownership in {path}")
  return {
    "frozen_membership_sha256": {str(path): digest(path) for path in source_manifests},
    "verified_train_rounds": verified_rounds,
    "independent_validation_protocols": {
      str(path): digest(path) for path in evaluation_protocols
    },
    "test_episodes": 0,
    "held_out_original_and_part_hashes_checked_for_train_overlap": len(held),
  }


def finalize(args):
  root, report = args.study, args.reports
  report.mkdir(parents=True, exist_ok=True)
  frozen, state = [
    read(root / name) for name in ("FROZEN_STUDY.json", "LIVE_STATE.json")
  ]
  if state["phase"] != "rounds_finished" or state["test_episodes"]:
    raise ValueError("The state must be terminal and preserve the Test seal")
  winner = state["best"]
  original = {
    "name": "D0",
    "fixed": str(args.prior / "post-training/e3-fixed"),
    "new": str(root / "phase-a-original-j0"),
    "new_model_id": J0,
  }
  j0 = {
    "name": J0,
    "record": frozen["j0"],
    "fixed": str(args.d6 / "fixed/R2-0.5mrad"),
    "new": str(root / "phase-a-students"),
  }
  anchor = {
    "name": ANCHOR,
    "record": frozen["parent"],
    "fixed": str(args.d6 / "post-training/e3-fixed"),
    "new": str(root / "phase-a-students"),
  }
  rounds, audits, checkpoints, data, gradients, promotions = [], [], {}, {}, {}, []
  for link in state["completed_rounds"]:
    file = Path(link["file"])
    if digest(file) != link["result_sha256"]:
      raise ValueError(f"Round result changed since the promotion decision: {file}")
    row = read(file)
    folder = file.parent
    name = folder.name
    audit = read(Path(row["training_audit"]))
    captured = folder / "capture/manifest.json"
    if digest(captured) != row["capture_sha256"]:
      raise ValueError(f"Recorded raw capture manifest has changed: {folder}")
    capture = read(captured)
    captures = read(folder / "CAPTURE_AUDIT.json")
    recipe = read(folder / "prepared/recipe.json")
    replay = read(Path(recipe["capture"]))
    data[name] = {
      "capture": str(captured),
      "sha256": row["capture_sha256"],
      "captured_with": capture["parent"],
      "teacher": capture["teacher"],
      "executor": capture["executor"],
      "new_effective_minutes": captures["effective_minutes"],
      "selected_sources": captures["retained_recordings"],
      "observed_recordings": len(capture["recordings"]),
      "quality_and_recovery": captures,
      "replay_inputs": replay["captures"],
      "actual_exposure": audit["sampling"],
    }
    gradients[name] = audit["gradient"]
    audits.append(audit)
    for label, item in audit["checkpoints"].items():
      if digest(Path(item["path"])) != item["sha256"]:
        raise ValueError(f"Checkpoint changed since the audited round: {label}")
      checkpoints[label] = item
    if row["selected"]:
      promotions.append(row["selected"])
    rounds.append(
      {
        "round": name,
        "parent": row["parent"],
        "start": row["start"],
        "finished": row["finished"],
        "conclusion": row["conclusion"],
        "primary_change": row["primary_change"],
        "reason": row["reason"],
        "stopped_before_full_budget": row["stopped_before_full_budget"],
        "updates": row["updates"],
        "selected": row["selected"],
        "training_audit": row["training_audit"],
        "training_configuration": recipe["settings"],
        "new_effective_minutes": captures["effective_minutes"],
        "reviewed_stages": [
          {
            "through": stage["through"],
            "selection": str(Path(stage["root"]) / "STAGE_SELECTION.json"),
            "candidates": {
              key: {
                "quick_advance": item["advance_to_fixed"],
                "position_mm": {
                  phase: position(item[phase])
                  for phase in ("diagnostic", "sentinel", "fixed", "business")
                  if phase in item
                },
                "parent_deltas_mm": {
                  phase: item[phase]["vs_parent"]["delta_mm"]
                  for phase in ("diagnostic", "sentinel", "fixed", "business")
                  if phase in item
                },
                "parent_safety_gates": {
                  phase: item[phase]["vs_parent"]["gates"]
                  for phase in ("diagnostic", "sentinel", "fixed", "business")
                  if phase in item
                },
                "promotion_pass": item.get("promotion_pass"),
              }
              for key, item in stage["selection"]["checked"].items()
            },
          }
          for stage in row["stages"]
        ],
      }
    )
  models = [original, j0, anchor, *promotions]
  if winner["name"] not in {row["name"] for row in models}:
    raise ValueError("Winning model did not pass the independent frozen cohorts")
  for model in models:
    for key, count in (("fixed", 31), ("new", 29)):
      score = indicators(Path(model[key]), model.get(f"{key}_model_id", model["name"]))[
        1
      ]
      if score["completed"] != score["expected"] or score["expected"] != count:
        raise ValueError(
          f"Incomplete independent closed-loop evaluation at {model[key]}"
        )
  comparison: dict[str, Any] = {}
  for key, filename in (
    ("fixed", "VALIDATION_COMPARISON.json"),
    ("new", "NEW_VALIDATION_COMPARISON.json"),
  ):
    reference = Path(anchor[key]), anchor["name"]
    results = {
      entry["name"]: indicators(
        Path(entry[key]), entry.get(f"{key}_model_id", entry["name"])
      )[1]
      for entry in models
    }
    alignment = {
      "recordings": results[ANCHOR]["expected"],
      "teacher": results[ANCHOR]["teacher_endpoint_on_matched_support"],
      "models": results,
      "promotions_vs_initial_d6": {
        entry["name"]: compare((Path(entry[key]), entry["name"]), reference)
        for entry in promotions
      },
      "original_j0_mechanism": "R0",
      "reference_mechanism": frozen["mechanism"]["name"],
      "test_episodes": 0,
    }
    write_json(report / filename, alignment)
    comparison[key] = alignment
  checked = Path(winner["record"]["path"])
  if digest(checked) != winner["record"]["sha256"]:
    raise ValueError("Final selected weight fingerprint changed")
  held_root = root / "held-response-final"
  held = (
    read(held_root / "metrics.json")
    if held_root.exists()
    else response(
      args.prior,
      held_root,
      {m["name"]: m["record"] for m in [j0, anchor, *promotions]},
    )
  )
  selection = {
    "winner": winner["name"],
    "winner_checkpoint": winner["record"],
    "winner_prepared": winner["prepared"],
    "initial_anchor": anchor,
    "mechanism": frozen["mechanism"]["name"],
    "requires_new_validation": [],
    "test_episodes": 0,
    "stop_reason": state["stop_reason"],
    "independent_fixed_e3": winner["fixed"],
    "independent_business_e3": winner["new"],
    "fixed_position_mm": position(comparison["fixed"]["models"][winner["name"]]),
    "business_position_mm": position(comparison["new"]["models"][winner["name"]]),
    "control_response": held["runs"][winner["name"]],
    "evaluated_rounds": len(rounds),
    "promotions": [entry["name"] for entry in promotions],
  }
  write_json(report / "BEST_MODEL_SELECTION.json", selection)
  write_json(report / "ROUND_HISTORY.json", {"rounds": rounds, "test_episodes": 0})
  write_json(
    report / "CHECKPOINT_INDEX.json", {ANCHOR: frozen["parent"], **checkpoints}
  )
  write_json(report / "GRADIENT_SUMMARY.json", gradients)
  write_json(report / "DAGGER_DATA_LINEAGE.json", data)
  write_json(
    report / "ISOLATION_AUDIT.json",
    verify_isolation(args.prior, root, frozen, rounds, audits),
  )
  write_json(report / "CONTROL_RESPONSE.json", held)
  write_json(report / "TIMING.json", timing(root, frozen, state, audits))
  print(
    f"Selected {winner['name']} from {len(rounds)} fully audited rounds", flush=True
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for key in ("study", "prior", "d6", "reports"):
    parser.add_argument(f"--{key}", type=Path, required=True)
  finalize(parser.parse_args())


if __name__ == "__main__":
  main()
