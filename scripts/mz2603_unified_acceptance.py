"""Seal a full Validation E3 choice and record its single final Test E3."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_compare_unified_eval import (
  HANDS,
  is_sha,
  markdown,
  read_evaluation,
  require,
  summarize_group,
)
from mz2603_evaluate_unified import find_baselines, onnx_backend

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.dataset import (
  DATA_CONTRACT,
  TEACHER_COMMIT,
)
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS

SCHEMA = "unified_validation_selection_v1"
FROZEN_COUNTS = {"train": 341, "validation": 31, "test": 31}
SCRIPTS = Path(__file__).resolve().parent
SEALED_CODE = (
  "configs/mz2603_dagger.yaml",
  "scripts/mz2603_collect.py",
  "scripts/mz2603_evaluate_unified.py",
  "scripts/mz2603_compare_unified_eval.py",
  "scripts/mz2603_teacher_acceptance.py",
  "src/mjlab/asset_zoo/robots/mz2603/collisions.py",
  "src/mjlab/asset_zoo/robots/mz2603/kinematics.py",
  "src/mjlab/asset_zoo/robots/mz2603/mz2603_constants.py",
  "src/mjlab/asset_zoo/robots/mz2603/xmls/geometry.json",
  "src/mjlab/tasks/mz2603_distillation/actions.py",
  "src/mjlab/tasks/mz2603_distillation/detachment.py",
  "src/mjlab/tasks/mz2603_distillation/env_cfg.py",
  "src/mjlab/tasks/mz2603_distillation/unified/model.py",
  "src/mjlab/tasks/mz2603_distillation/unified/runtime.py",
  "src/mjlab/tasks/mz2603_distillation/unified/static_runtime.py",
  "src/mjlab/tasks/mz2603_distillation/unified/export.py",
  "src/mjlab/tasks/mz2603_distillation/unified/observation.py",
  "src/mjlab/tasks/mz2603_distillation/executor_native.py",
  "src/mjlab/tasks/mz2603_distillation/target_completion.py",
)
TEST_OUTPUTS = (
  "test_e3",
  "test_e3.log",
  "test_comparison.json",
  "test_comparison.md",
  "test_result.json",
)


def utc_now():
  return datetime.now(UTC).isoformat()


def json_read(path):
  return json.loads(path.read_text())


def record(path, value, *, exclusive=False):
  """Publish a complete JSON object. Exclusive claims never overwrite a file."""
  temp = None
  try:
    with tempfile.NamedTemporaryFile(
      dir=path.parent, prefix=".", mode="w", delete=False
    ) as stream:
      temp = Path(stream.name)
      json.dump(value, stream, indent=2, allow_nan=False)
      stream.write("\n")
      stream.flush()
      os.fsync(stream.fileno())
    if exclusive:
      os.link(temp, path)
    else:
      os.replace(temp, path)
  finally:
    if temp is not None:
      temp.unlink(missing_ok=True)


def fingerprint(path):
  path = path.resolve()
  return {"path": str(path), "sha256": digest(path)}


def verified_path(entry):
  path = Path(entry["path"])
  require(digest(path) == entry["sha256"], f"Recorded evidence changed: {path}")
  return path


def frozen_cohort(path, expected_sha, *, full_bc=False):
  require(digest(path) == expected_sha, "Unexpected frozen corpus hash")
  raw = json_read(path)
  counts = raw["source_membership"]
  if full_bc:
    require(
      counts.keys() == FROZEN_COUNTS.keys()
      and counts["train"] > FROZEN_COUNTS["train"]
      and counts["validation"] == FROZEN_COUNTS["validation"]
      and counts["test"] == FROZEN_COUNTS["test"]
      and is_sha(raw["prior_unified_sha256"])
      and is_sha(raw["inventory_sha256"]),
      "The expanded, hash-audited Unified BC corpus is required",
    )
  else:
    require(
      counts == FROZEN_COUNTS
      and is_sha(raw["prior_split_sha256"])
      and is_sha(raw["prior_plan_sha256"]),
      "The documented 341/31/31 frozen corpus is required",
    )
  require(
    raw["data_contract"] == DATA_CONTRACT and raw["policy_contract"] == CONTRACT,
    "Unexpected frozen Unified policy or data contract",
  )
  rows = raw["episodes"]
  cohort = {r["id"]: r for r in rows}
  require(
    len(rows) == len(cohort) == sum(counts.values())
    and len({r["source_sha256"] for r in rows}) == len(rows)
    and all(is_sha(r["source_sha256"]) for r in rows)
    and all(
      sum(r["split"] == split for r in rows) == count for split, count in counts.items()
    ),
    "Frozen source membership is incomplete or ambiguous",
  )
  return cohort


def inputs_for(
  selection, cohort, split, *, verify_contents=True, external_prepared=False
):
  expected = {k: v for k, v in cohort.items() if v["split"] == split}
  records = json_read(selection)
  names = {}
  seen = set()
  base = selection.resolve().parent
  for item in records:
    ident = item["id"]
    require(
      ident in expected and ident not in seen, f"Unexpected {split} source {ident}"
    )
    origin = expected[ident]
    require(
      all(item[k] == origin[k] for k in ("source", "source_sha256", "split")),
      f"Prepared source does not match frozen source {ident}",
    )
    path = (base / item["input"]).resolve()
    require(
      (external_prepared or path.is_relative_to(base / "inputs" / split))
      and path.suffix == ".npz"
      and (not external_prepared or path.name.startswith(f"{ident:04d}_"))
      and path.name not in names
      and is_sha(item["input_sha256"])
      and (not verify_contents or digest(path) == item["input_sha256"]),
      f"Prepared input path or fingerprint mismatch for frozen source {ident}",
    )
    seen.add(ident)
    names[path.name] = {
      "id": ident,
      "source_sha256": origin["source_sha256"],
      "path": str(path),
      "sha256": item["input_sha256"],
    }
  require(seen == expected.keys(), f"Prepared {split} does not cover its frozen split")
  return names


def assets_for(directory, saved):
  assets = {}
  for name, checksum in saved.items():
    path = Path(name)
    if not path.is_absolute():
      path = SCRIPTS.parent / path
    require(digest(path) == checksum, f"Validation asset changed: {directory} {path}")
    assets[path.name] = {"path": str(path.resolve()), "sha256": checksum}
  return assets


def teacher_evidence(directory, inputs, executor):
  index = find_baselines([directory], executor)
  report = directory / "metrics.json"
  provenance = json_read(report)
  require(
    provenance["teacher_commit"] == TEACHER_COMMIT
    and is_sha(provenance["sha256"].get("libmz2603_distillation_native.so")),
    "Wrong Teacher version or missing native Teacher fingerprint",
  )
  require(
    index.keys() == inputs.keys(), "Teacher does not cover the entire frozen split"
  )
  waves = {}
  for name, (folder, row) in index.items():
    require(
      row["input_sha256"] == inputs[name]["sha256"]
      and row["failure"] is None
      and row["ticks"] == row["expected_ticks"]
      and tuple(row["joint_names"]) == JOINT_NAMES
      and row["physics_control_and_tick_ns"] == [1_000_000, TICKS_NS],
      f"Teacher baseline identity, clocks or completion mismatch: {name}",
    )
    path = folder / Path(name).stem / "waveform.npz"
    waves[name] = fingerprint(path)
  return index, {
    "metrics": fingerprint(report),
    "waveforms": waves,
    "replay_sha256": provenance["sha256"],
  }


def verify_e3(run, inputs, checkpoint, assets, teacher):
  evaluation = read_evaluation(run, allow_smoke=False)
  require(
    evaluation.kind == "E3" and evaluation.checkpoint == checkpoint["sha256"],
    f"{run}: independent E3 for the selected checkpoint is required",
  )
  require(
    evaluation.episodes.keys() == inputs.keys(),
    f"{run}: E3 covers {len(evaluation.episodes)} inputs, expected all {len(inputs)}",
  )
  require(
    evaluation.assets == {name: asset["sha256"] for name, asset in assets.items()},
    "E3 physics assets differ from the frozen selection",
  )
  waves = {}
  for name, result in evaluation.episodes.items():
    folder, baseline = teacher[name]
    require(
      result["input_sha256"] == inputs[name]["sha256"]
      and result["teacher_completed"] is True
      and result["expected_ticks"] == baseline["expected_ticks"],
      f"{name}: E3 stimulus, Teacher completion or expected clock mismatch",
    )
    wave = run / Path(name).stem / "waveform.npz"
    with (
      np.load(wave, allow_pickle=False) as student,
      np.load(folder / Path(name).stem / "waveform.npz", allow_pickle=False) as expert,
    ):
      require(
        np.allclose(
          student["body_state"][0], expert["body_state"][0], atol=1e-6, rtol=0
        ),
        f"{name}: initial measured state differs from the Teacher baseline",
      )
      count = len(student["body_state_ns"])
      require(
        np.array_equal(student["body_state_ns"], expert["body_state_ns"][:count]),
        f"{name}: Student and Teacher physical clocks do not match",
      )
    if result["completed"]:
      for hand in HANDS:
        require(
          all(
            result["endpoint"]["teacher"][hand].get(k)
            == baseline["endpoint"][hand].get(k)
            for k in ("samples", "source_clock", "fixed_50_ms", "fitted")
          ),
          f"{name} {hand}: paired Teacher scores differ from the frozen baseline",
        )
    waves[name] = fingerprint(wave)
  return evaluation, {"metrics": fingerprint(run / "metrics.json"), "waveforms": waves}


def verify_policy_backend(backend, checkpoint):
  if backend is None or backend["name"] == "pytorch":
    if backend is not None:
      require(
        isinstance(backend["policy_device"], str) and bool(backend["policy_device"]),
        "The selected PyTorch evaluation did not declare a policy device",
      )
      require(
        backend["runtime_version"] == str(torch.__version__)
        and backend["matmul_precision"] == torch.get_float32_matmul_precision(),
        "The selected PyTorch runtime or matrix precision changed",
      )
    load_policy(checkpoint, test_only=False)
    return backend
  require(backend["name"] == "onnxruntime_cpu", "Unknown selected inference backend")
  _, actual = onnx_backend(Path(backend["evidence"]), checkpoint)
  require(actual == backend, "The selected ONNX runtime or proof changed")
  return backend


def freeze(args):
  base = args.state
  cohort = frozen_cohort(args.frozen, args.frozen_sha256)
  validation = inputs_for(args.validation_selection, cohort, "validation")
  test = inputs_for(args.test_selection, cohort, "test", verify_contents=False)
  require(
    not validation.keys() & test.keys()
    and not {item["sha256"] for item in validation.values()}
    & {item["sha256"] for item in test.values()},
    "Validation and Test prepared inputs are not disjoint",
  )
  require(args.reason.strip(), "Describe why this checkpoint was chosen on Validation")
  run = args.validation_run.resolve()
  checkpoint = fingerprint(args.checkpoint)
  raw = json_read(run / "metrics.json")
  assets = assets_for(run, raw["asset_sha256"])
  executor = Path(assets["libmz2603_acceleration_executor.so"]["path"])
  teacher, teacher_files = teacher_evidence(
    args.teacher_validation, validation, executor
  )
  evaluation, evidence = verify_e3(run, validation, checkpoint, assets, teacher)
  backend = verify_policy_backend(raw.get("policy_backend"), args.checkpoint)
  report = {"primary": summarize_group({"selected_validation": evaluation})}
  selection = {
    "schema": SCHEMA,
    "frozen_utc": utc_now(),
    "criterion": args.reason,
    "checkpoint": checkpoint,
    "policy_backend": backend,
    "physics_device": raw.get("physics_device"),
    "assets": assets,
    "detachment_thresholds": evaluation.thresholds,
    "evaluation_code": [fingerprint(SCRIPTS.parent / path) for path in SEALED_CODE],
    "frozen_corpus": fingerprint(args.frozen),
    "validation_selection": fingerprint(args.validation_selection),
    "test_selection": fingerprint(args.test_selection),
    "validation_e3": evidence,
    "validation_teacher": teacher_files,
    "test_inputs": test,
  }
  base.mkdir(parents=True, exist_ok=False)
  record(base / "validation_comparison.json", report, exclusive=True)
  selection["validation_comparison"] = fingerprint(base / "validation_comparison.json")
  record(base / "selection.json", selection, exclusive=True)


def run_test(args):
  base = args.state.resolve()
  attempt = base / "test_attempt.json"
  require(
    not (attempt.exists() or attempt.is_symlink()),
    "A Test attempt is already recorded for this selection",
  )
  for name in TEST_OUTPUTS:
    path = base / name
    require(not (path.exists() or path.is_symlink()), f"Unexpected Test output: {path}")
  seal = base / "selection.json"
  chosen = json_read(seal)
  require(chosen["schema"] == SCHEMA, "Unexpected frozen selection schema")
  cohort = frozen_cohort(
    verified_path(chosen["frozen_corpus"]), chosen["frozen_corpus"]["sha256"]
  )
  checkpoint = verified_path(chosen["checkpoint"])
  backend = verify_policy_backend(chosen.get("policy_backend"), checkpoint)
  test = inputs_for(verified_path(chosen["test_selection"]), cohort, "test")
  require(test == chosen["test_inputs"], "Frozen Test prepared inputs changed")
  verified_path(chosen["validation_selection"])
  verified_path(chosen["validation_comparison"])
  for role in ("validation_e3", "validation_teacher"):
    group = chosen[role]
    verified_path(group["metrics"])
    for wave in group["waveforms"].values():
      verified_path(wave)
  for script in chosen["evaluation_code"]:
    verified_path(script)
  assets = chosen["assets"]
  for asset in assets.values():
    verified_path(asset)
  executor = Path(assets["libmz2603_acceleration_executor.so"]["path"])
  teacher, teacher_files = teacher_evidence(args.teacher_test, test, executor)
  validation_metrics = Path(chosen["validation_teacher"]["metrics"]["path"])
  require(
    teacher_files["replay_sha256"] == json_read(validation_metrics)["sha256"],
    "Test Teacher replay assets differ from Validation",
  )
  bounds = DetachmentRule.from_config()
  require(
    all(
      chosen["detachment_thresholds"][name] == getattr(bounds, name)
      for name in ("overshoot_rad", "boundary_band_rad", "sustained_ticks")
    ),
    "Current detachment thresholds differ from Validation",
  )
  out = base / "test_e3"
  command = [
    sys.executable,
    str(SCRIPTS / "mz2603_evaluate_unified.py"),
    *(entry["path"] for entry in test.values()),
    "--checkpoint",
    str(checkpoint),
    "--teacher-run",
    str(args.teacher_test.resolve()),
    "--executor",
    str(executor),
    "--arm-angles",
    assets["libmz2603_measured_arm_angles.so"]["path"],
    "--out",
    str(out),
    "--device",
    chosen.get("physics_device") or args.device,
    "--policy-device",
    args.policy_device if backend is None else backend.get("policy_device", "cpu"),
  ]
  if backend is not None and backend["name"] == "onnxruntime_cpu":
    command.extend(("--onnx-evidence", backend["evidence"]))
  record(
    attempt,
    {
      "started_utc": utc_now(),
      "coordinator_pid": os.getpid(),
      "selection": fingerprint(seal),
      "teacher_evidence": teacher_files,
      "command": command,
    },
    exclusive=True,
  )
  try:
    with (base / "test_e3.log").open("x") as log:
      subprocess.run(
        command, cwd=SCRIPTS.parent, stdout=log, stderr=subprocess.STDOUT, check=True
      )
    evaluation, evidence = verify_e3(out, test, chosen["checkpoint"], assets, teacher)
    result_metadata = json_read(out / "metrics.json")
    if backend is not None:
      require(
        result_metadata["policy_backend"] == backend,
        "Test and Validation inference backends differ",
      )
    if chosen.get("physics_device") is not None:
      require(
        result_metadata["physics_device"] == chosen["physics_device"],
        "Test and Validation physics devices differ",
      )
    require(
      evaluation.thresholds == chosen["detachment_thresholds"],
      "Test and Validation safety scoring thresholds differ",
    )
    report = {"primary": summarize_group({"selected_test": evaluation})}
    record(base / "test_comparison.json", report, exclusive=True)
    with (base / "test_comparison.md").open("x") as stream:
      stream.write(markdown(report))
    result = {
      "status": "measured",
      "test_e3": evidence,
      "completed_episodes": sum(
        int(e["completed"]) for e in evaluation.episodes.values()
      ),
      "expected_episodes": len(test),
      "comparison": fingerprint(base / "test_comparison.json"),
    }
  except (OSError, KeyError, subprocess.CalledProcessError, ValueError) as error:
    result = {"status": "attempt_failed", "failure": str(error)}
    record(
      base / "test_result.json", result | {"finished_utc": utc_now()}, exclusive=True
    )
    raise
  record(
    base / "test_result.json", result | {"finished_utc": utc_now()}, exclusive=True
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--state", type=Path, required=True, help="Final acceptance directory"
  )
  sub = parser.add_subparsers(dest="command", required=True)
  seal = sub.add_parser(
    "freeze", help="Record the Validation decision before final Test"
  )
  seal.add_argument("--frozen", type=Path, required=True)
  seal.add_argument("--frozen-sha256", required=True)
  seal.add_argument("--validation-selection", type=Path, required=True)
  seal.add_argument("--test-selection", type=Path, required=True)
  seal.add_argument("--validation-run", type=Path, required=True)
  seal.add_argument("--teacher-validation", type=Path, required=True)
  seal.add_argument("--checkpoint", type=Path, required=True)
  seal.add_argument("--reason", required=True)
  test = sub.add_parser("test", help="Launch the single final frozen Test E3")
  test.add_argument("--teacher-test", type=Path, required=True)
  test.add_argument("--device", default="cuda:0")
  test.add_argument("--policy-device", default="cuda:0")
  args = parser.parse_args()
  try:
    if args.command == "freeze":
      freeze(args)
    else:
      run_test(args)
  except (
    KeyError,
    OSError,
    TypeError,
    ValueError,
    subprocess.CalledProcessError,
  ) as error:
    parser.error(str(error))


if __name__ == "__main__":
  main()
