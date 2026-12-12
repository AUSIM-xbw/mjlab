"""Bind the reviewed choice to a pre-full screen, evaluations, weights and exports."""

import argparse
from datetime import datetime
from pathlib import Path

from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_r3_compare import PARENT, health_ok, primary


def selection(study, report, pick, rationale):
  frozen = read(study / "PARENT_FREEZE.json")
  anchor = read(study / "FROZEN_STUDY.json")
  training = read(study / "TRAINING_AUDIT.json")
  screen = read(study / "CHECKPOINT_SWEEP.json")
  full = read(study / "FULL_EVALUATION.json")
  contacts = read(study / "CONTACT_INTERVALS.json")
  registry = read(study / "d7.json")
  assert frozen["protocol_sha256"] == digest(study / "FROZEN_STUDY.json")
  assert (
    anchor["protocol_sha256"]
    == screen["protocol_sha256"]
    == digest(report / "PROTOCOL.md")
  )
  assert (
    frozen["parent_sha256"]
    == training["initial_checkpoint_sha256"]
    == registry[PARENT]["sha256"]
  )
  assert training["status"] == "complete" and training["updates"] == 128
  assert (
    digest(study / "run/training_metrics.jsonl") == training["training_metrics_sha256"]
  )
  for key, item in screen["candidates"].items():
    assert (
      training["checkpoints"][key.replace("D7-", "D7-NoIKGate-Joint-")]
      == item["checkpoint"]
      == registry[key]
    )
    assert digest(Path(registry[key]["path"])) == registry[key]["sha256"]
  winner = screen["selected_D7"]
  assert winner == full["D7"] == screen["ranking"][0]
  assert not screen["test_episodes"] and not full["test_episodes"]
  assert full["selection_sha256"] == digest(study / "CHECKPOINT_SWEEP.json")
  started = {
    group: (study / "logs" / (group + ".log")).read_text().splitlines()[0]
    for group in ("compatibility", "complete-fixed", "complete-new")
  }
  assert all(
    datetime.fromisoformat(screen["selected_at"]) < datetime.fromisoformat(t)
    for t in started.values()
  )
  exports = {}
  for model in (PARENT, winner):
    folder = study / "onnx" / model
    parity, host = (
      read(folder / "verification.json"),
      read(folder / "host_profile.json"),
    )
    ckpt = registry[model]
    assert ckpt == parity["checkpoint"] and parity["passed"]
    assert ckpt["sha256"] == host["checkpoint_sha256"] == digest(Path(ckpt["path"]))
    assert host["model_sha256"] == parity["sha256"] == digest(folder / "policy.onnx")
    assert host["constrained_executor_sha256"] == frozen["executor_sha256"]
    assert host["simulation_only"] and host["stopping_constraints"]
    assert host["execution_mechanism"] == frozen["mechanism"]
    exports[model] = {
      "checkpoint": Path(ckpt["path"]).relative_to("/").as_posix(),
      "checkpoint_sha256": ckpt["sha256"],
      "onnx": (folder / "policy.onnx").relative_to("/").as_posix(),
      "onnx_sha256": host["model_sha256"],
      "parity_samples": parity["samples"],
      "host_sha256": digest(folder / "host_profile.json"),
    }
  choices = {"D6_R3": PARENT, "D7_R3": winner}
  summaries: dict[str, dict] = {}
  for cohort, result in full["cohorts"].items():
    rows = {}
    for key, stats in result["scores"].items():
      check = read(
        report
        / "fk"
        / (cohort + "-" + ("teacher" if key == "Teacher" else key) + ".json")
      )
      assert check["waveform_mm"] == primary(stats)
      if key in choices:
        measured = read(study / "scored" / f"complete-{cohort}-{choices[key]}.json")
        assert measured["mode"] == frozen["mechanism"]
        assert measured["checkpoint_sha256"] == registry[choices[key]]["sha256"]
        assert stats == measured["summary"]
      rows[key] = {
        "completed": stats["completed"],
        "position_mm": primary(stats),
        "orientation_deg": stats["endpoint"]["source_clock"]["orientation_deg"],
        "cpu_fk_position_mm": check["source_clock_mm"],
        "numerical_health": health_ok(stats),
        "contact_gt1mm_ticks": stats["counts"]["self_contact_gt1mm_ticks"],
        "peak_mm": stats["moments"]["contact_mm"]["max"],
        "contact_runs_ge_10_ticks": contacts[cohort][key]["at_least_10_ticks"],
        "correction_rate": stats["rates"].get("corrected"),
        "accel_saturation_rate": stats["rates"]["accel_saturation"],
        "speed_saturation_rate": stats["rates"]["speed_saturation"],
      }
    summaries[cohort] = {
      "metrics": rows,
      "lowest_R3_mae": min(
        choices, key=lambda key, rows=rows: rows[key]["position_mm"]
      ),
      "paired_position_mm": {
        label: {
          k: v
          for k, v in result["paired"][label]["position_mm"].items()
          if k != "deltas_by_id"
        }
        for label in ("runtime", "training", "combined")
      },
    }
  assert all(item["metrics"][pick]["numerical_health"] for item in summaries.values())
  write_json(
    report / "FINAL_SELECTION.json",
    {
      "reviewed_at": datetime.now().astimezone().isoformat(),
      "screened_at": screen["selected_at"],
      "full_start": started,
      "protocol_sha256": screen["protocol_sha256"],
      "screen_sha256": full["selection_sha256"],
      "full_sha256": digest(study / "FULL_EVALUATION.json"),
      "screen_ranking": screen["ranking"],
      "D7_shortlist_winner": winner,
      "research_choice": {
        "model": choices[pick],
        "mode": frozen["mechanism"],
        "rationale": rationale,
      },
      "retained_baseline": {"model": PARENT, "mode": "R2-0.5mrad"},
      "exports": exports,
      "cohorts": summaries,
      "test_episodes": 0,
      "simulation_only": True,
      "deployment_authorized": False,
      "scope": "Screen on frozen eight. Sentinel separately. Full cohorts reviewed separately. Historical zero-update arms outside the full comparison are not ranked globally.",
    },
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--study", type=Path, required=True)
  parser.add_argument("--report", type=Path, required=True)
  parser.add_argument("--pick", choices=("D6_R3", "D7_R3"), required=True)
  parser.add_argument("--rationale", required=True)
  args = parser.parse_args()
  selection(args.study, args.report, args.pick, args.rationale)
