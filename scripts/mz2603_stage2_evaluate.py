"""Evaluate a Stage 2 checkpoint on matched recorded targets and real mjlab physics."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES
from mjlab.tasks.mz2603_distillation.detachment import DEFAULT_CONFIG, DetachmentRule
from mjlab.tasks.mz2603_distillation.evaluation_stats import e1_counts, pooled_rmse
from mjlab.tasks.mz2603_distillation.stage2_evaluation import (
  LIMIT_EPS_RAD,
  summarize_physical,
  summarize_recording,
)

ROOT = Path(__file__).resolve().parents[1]
EVALUATE = Path(__file__).with_name("mz2603_evaluate.py")


def read(path):
  return json.loads(path.read_text())


def digest(path):
  with path.open("rb") as file:
    return hashlib.file_digest(file, "sha256").hexdigest()


def evaluate_job(
  checkpoint, manifest, split, level, ids, directory, tag, batch_size, checkpoint_sha
):
  output = directory / (tag + ".json")
  if output.exists():
    saved = read(output)
    if (saved["checkpoint_sha256"], saved["recording_ids"], saved["split"]) != (
      checkpoint_sha,
      ids,
      split,
    ):
      raise ValueError(f"Saved {tag} belongs to different evaluation inputs")
    return saved
  temp = output.with_suffix(".partial")
  temp.unlink(missing_ok=True)
  command = [
    sys.executable,
    str(EVALUATE),
    "--checkpoint",
    str(checkpoint),
    "--manifest",
    str(manifest),
    "--out",
    str(temp),
    "--split",
    split,
    "--level",
    level,
    "--batch-size",
    str(batch_size),
    "--device",
    "cuda:0" if level == "E3" else "cpu",
    "--policy-device",
    "cpu",
    "--recording-ids",
    *map(str, ids),
  ]
  if level == "E3":
    command.extend(["--waveforms", str(directory / "waveforms")])
  with (directory / (tag + ".log")).open("w") as log:
    proc = subprocess.run(
      command,
      stdout=log,
      stderr=subprocess.STDOUT,
      env={
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
      },
    )
  # A genuinely terminated episode is still an evaluation; infrastructure exceptions raise.
  if not temp.is_file():
    raise RuntimeError(f"Evaluation {tag} exited {proc.returncode}; see the job log")
  report = read(temp)
  if proc.returncode and report.get("completion_rate", 1) >= 1:
    raise RuntimeError(f"Evaluation {tag} exited {proc.returncode}; see the job log")
  if report["checkpoint_sha256"] != checkpoint_sha:
    raise RuntimeError(f"Checkpoint changed during {tag}")
  temp.replace(output)
  return report


def _e1(report):
  names = (
    "acceleration",
    "normalized_acceleration",
    "ik_position",
    "elbow_deg",
    "reference_position",
    "reference_velocity",
    "delta_acceleration",
  )
  return {
    "coverage": e1_counts(report),
    "pooled_rmse": {k: pooled_rmse(report[k]) for k in names},
    "by_axis": {k: report[k] for k in names},
    "direction_agreement": report["direction_agreement"],
    "reference_validity": report["reference_validity"],
  }


def _e2(report):
  records = [
    {
      k: r[k]
      for k in (
        "complete",
        "ticks",
        "expected_ticks",
        "error",
        "first_command_deviation_s",
        "prefix",
        "saturation",
        "joint_error",
      )
      if k in r
    }
    | {"recording_id": i}
    for i, r in zip(report["recording_ids"], report["episodes"], strict=True)
  ]
  return {
    "coverage": {
      "requested": len(records),
      "complete": sum(r["complete"] for r in records),
      "control_ticks": sum(r["ticks"] for r in records),
    },
    "pooled_rmse": {k: pooled_rmse(report[k]) for k in ("q_cmd", "v_cmd", "effort")},
    "recordings": records,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--manifest", type=Path, required=True)
  parser.add_argument(
    "--fixed-ids",
    type=Path,
    required=True,
    help="Frozen Stage 1 E1/E2/E3 and single-hand recording IDs",
  )
  parser.add_argument("--suite", choices=("fixed", "validation", "test"), required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument(
    "--import-group-b",
    type=Path,
    help="Re-score previous Group B physical traces on the identical fixed set",
  )
  parser.add_argument(
    "--reuse-fixed",
    type=Path,
    help="Reuse this checkpoint's already evaluated validation E3 trajectories",
  )
  parser.add_argument("--detachment-config", type=Path, default=DEFAULT_CONFIG)
  parser.add_argument("--batch-size", type=int, default=8)
  args = parser.parse_args()
  if args.batch_size < 1:
    parser.error("--batch-size must be positive")
  if (
    args.import_group_b
    and args.suite != "fixed"
    or args.reuse_fixed
    and args.suite != "validation"
  ):
    parser.error(
      "Baseline import applies to fixed evaluation and fixed-trace reuse to full validation"
    )
  args.out.mkdir(parents=True, exist_ok=True)
  fixed = read(args.fixed_ids)
  manifest = read(args.manifest)
  split = "test" if args.suite == "test" else "validation"
  ids = (
    list(manifest["groups"][split])
    if args.suite != "fixed"
    else list(fixed["paired_final_E3"])
  )
  special = fixed["extra_single_hand_validation"]
  selected = (
    ids + [special] if args.suite == "fixed" and special not in ids else ids.copy()
  )
  if len(set(selected)) != len(selected):
    raise ValueError("Duplicated recording IDs")
  ck_sha = digest(args.checkpoint)
  rule = DetachmentRule.from_config(args.detachment_config)
  rows = {}
  if args.reuse_fixed:
    prior = read(args.reuse_fixed / "metrics.json")
    if (
      prior["suite"],
      prior["checkpoint_sha256"],
      prior["manifest_sha256"],
      prior["detachment_sha256"],
      prior["scoring_source_sha256"],
    ) != (
      "fixed",
      ck_sha,
      digest(args.manifest),
      digest(args.detachment_config),
      digest(ROOT / "src/mjlab/tasks/mz2603_distillation/stage2_evaluation.py"),
    ):
      raise ValueError(
        "Reuse requires the same weights, split policy and physical scoring rule"
      )
    rows.update(
      {
        r["recording_id"]: r
        for r in prior["e3"]["recordings"]
        if r["recording_id"] in selected
      }
    )
    special_data = prior.get("single_hand_specialist")
    if special_data and special_data["recording_id"] in selected:
      rows[special_data["recording_id"]] = special_data
  if args.import_group_b:
    source = args.import_group_b
    e1, e2 = read(source / "E1.json"), read(source / "E2.json")
    e3 = [read(source / "E3.json"), read(source / "E3_paired_extra.json")]
  else:
    work = [i for i in selected if i not in rows]
    if args.suite == "fixed":
      physics_jobs = [
        ("E3_primary", fixed["E3"]),
        ("E3_additional", [i for i in work if i not in fixed["E3"]]),
      ]
    else:
      # Similar-length worlds finish together; every selected original reset is still independent.
      paths = dict(zip(manifest["groups"][split], manifest[split], strict=True))
      work.sort(
        key=lambda i: read(args.manifest.parent / paths[i] / "meta.json")["ticks"]
      )
      physics_jobs = [
        (f"E3_{k // args.batch_size:03d}", work[k : k + args.batch_size])
        for k in range(0, len(work), args.batch_size)
      ]

    def job(level, recording_ids, tag):
      return evaluate_job(
        args.checkpoint,
        args.manifest,
        split,
        level,
        recording_ids,
        args.out,
        tag,
        args.batch_size,
        ck_sha,
      )

    with (
      ThreadPoolExecutor(max_workers=2) as cpu,
      ThreadPoolExecutor(max_workers=2) as gpu,
    ):
      e1_job = cpu.submit(
        job, "E1", fixed["E1"] if args.suite == "fixed" else ids, "E1"
      )
      e2_job = cpu.submit(
        job, "E2", fixed["E2"] if args.suite == "fixed" else ids, "E2"
      )
      physical = [
        gpu.submit(job, "E3", chunk, tag) for tag, chunk in physics_jobs if chunk
      ]
      e1, e2 = e1_job.result(), e2_job.result()
      e3 = [f.result() for f in physical]
  expected_monitor_ids = (
    (fixed["E1"], fixed["E2"]) if args.suite == "fixed" else (ids, ids)
  )
  if (e1["recording_ids"], e2["recording_ids"]) != expected_monitor_ids:
    raise ValueError("E1/E2 IDs differ from the requested evaluation cohort")
  for report in [e1, e2, *e3]:
    if report["checkpoint_sha256"] != ck_sha or report["split"] != split:
      raise ValueError("Evaluation split or checkpoint SHA does not match")
    if report.get("prefix_seconds") is not None:
      raise ValueError("Complete episodes required")
  for report in e3:
    for i, r in zip(report["recording_ids"], report["episodes"], strict=True):
      if i in rows:
        raise ValueError(f"Repeated E3 recording {i}")
      rows[i] = summarize_recording(r, i, rule)
  if set(rows) != set(selected):
    raise ValueError("Missing or unexpected physical recordings")
  records = [rows[i] for i in ids]
  public = {
    "suite": args.suite,
    "checkpoint_sha256": ck_sha,
    "optimizer_updates": e1["updates"],
    "manifest_sha256": digest(args.manifest),
    "detachment_sha256": digest(args.detachment_config),
    "scoring_source_sha256": digest(
      ROOT / "src/mjlab/tasks/mz2603_distillation/stage2_evaluation.py"
    ),
    "joint_names": list(JOINT_NAMES),
    "e1": _e1(e1),
    "e2": _e2(e2),
    "e3": {"summary": summarize_physical(records), "recordings": records},
    "protocol": {
      "clock_ms": 5,
      "target_playback_ms": 80,
      "overshoot_counting_epsilon_rad": LIMIT_EPS_RAD,
      "endpoint": "Mean of completed recordings' exact per-hand P95s on valid original poses; fitted lag is diagnostic under persistent joint deviation.",
      "recovery": "State q RMSE above 0.1 rad for 20 consecutive post-step samples; recovery at first of 20 consecutive samples at or below 0.1 rad. Unrecovered intervals are censored through episode end.",
      "limits": "Nominal bounds use the effective 16-axis command domain. Actual hard checks include all coupled pitch/roll faces; soft upper pitch excursion is reported separately.",
      "detachment": "Scored after full execution with the collection rule; only confirmed ticks count. Neither detection nor collision truncates evaluation.",
      "joint_error": "Pooled 16-axis RMSE weighted by evaluated ticks.",
    },
  }
  if args.suite == "fixed":
    public["single_hand_specialist"] = rows[special]
  dest = args.out / "metrics.json"
  temp = dest.with_suffix(".tmp")
  temp.write_text(json.dumps(public, indent=2, allow_nan=False) + "\n")
  temp.replace(dest)


if __name__ == "__main__":
  main()
