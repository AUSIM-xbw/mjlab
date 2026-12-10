"""Adopt an explicitly published precomputed E3 only for the same evaluation."""

import argparse
import json
import shlex
from pathlib import Path

from mz2603_collect import digest

RECEIPT = "precomputed_e3.json"
ENTRY_POINT = "scripts/mz2603_evaluate_unified.py"
EVALUATOR = Path(__file__).with_name("mz2603_evaluate_unified.py")


def evaluation_files(directory, report):
  results = {"metrics.json": digest(directory / "metrics.json")}
  for row in report["episodes"]:
    name = Path(row["input"]).name
    if name != row["input"]:
      raise ValueError("Invalid stimulus name in precomputed E3")
    relative = f"{Path(name).stem}/waveform.npz"
    path = directory / relative
    if path.is_file():
      results[relative] = digest(path)
    elif row["executed_ticks"]:
      raise ValueError(f"Missing precomputed E3 waveform for {name}")
  return results


def publish(prepared, target, command, evaluator_commit):
  """Keep the live scheduler's output slot empty until evaluation is complete."""
  prepared = prepared.resolve(strict=True)
  command = command.resolve(strict=True)
  argv = shlex.split(command.read_text())
  args = argv[argv.index(ENTRY_POINT) + 1 :]
  output_index = args.index("--out") + 1
  if Path(args[output_index]).resolve() != prepared or target.name != prepared.name:
    raise ValueError("Precomputed command and output locations disagree")
  if target.exists() or target.is_symlink():
    raise FileExistsError(target)
  args[output_index] = str(target)
  report = json.loads((prepared / "metrics.json").read_text())
  if report["evaluation"] != "E3" or len(report["episodes"]) != 31:
    raise ValueError("Precomputed result must cover the 31 frozen Validation stimuli")
  teacher = Path(args[args.index("--teacher-run") + 1]) / "metrics.json"
  proof = {
    "schema": "unified_e3_precomputed_v1",
    "evaluator_commit_at_launch": evaluator_commit,
    "evaluator_sha256_before_reuse": digest(EVALUATOR),
    "executed_command_sha256": digest(command),
    "requested_evaluator_args": args,
    "teacher_metrics_sha256": digest(teacher),
    "result_sha256": evaluation_files(prepared, report),
  }
  with (prepared / RECEIPT).open("x") as stream:
    json.dump(proof, stream, indent=2)
    stream.write("\n")
  target.symlink_to(prepared, target_is_directory=True)


def reuse(args, argv, index, assets, backend, thresholds, policy_contract, period_ns):
  """Validate the original receipts before allowing an explicit output alias."""
  marker = args.out / RECEIPT
  if not args.out.is_symlink() or not marker.is_file():
    return False

  proof = json.loads(marker.read_text())
  path = args.out / "metrics.json"
  result = json.loads(path.read_text())
  expected_inputs = [
    (path.name, index[path.name][1]["input_sha256"]) for path in args.inputs
  ]
  recorded_inputs = [(row["input"], row["input_sha256"]) for row in result["episodes"]]
  if not (
    proof["schema"] == "unified_e3_precomputed_v1"
    and proof["evaluator_sha256_before_reuse"] == digest(EVALUATOR)
    and proof["requested_evaluator_args"] == argv
    and not args.smoke_untrained
    and args.onnx_evidence is None
    and len(args.teacher_run) == 1
    and proof["teacher_metrics_sha256"] == digest(args.teacher_run[0] / "metrics.json")
    and result["evaluation"] == "E3"
    and result["policy_contract"] == policy_contract
    and result["control_period_ns"] == period_ns
    and result["checkpoint_sha256"] == digest(args.checkpoint)
    and result["physics_device"] == args.device
    and result["policy_backend"] == backend
    and result["asset_sha256"] == assets
    and result["detachment_thresholds"] == thresholds
    and len(expected_inputs) == 31
    and recorded_inputs == expected_inputs
    and proof["result_sha256"] == evaluation_files(args.out, result)
  ):
    raise ValueError(
      f"Precomputed E3 evidence does not match the requested run: {args.out}"
    )
  print(f"Reused the verified independent physical E3 for {args.out.name}", flush=True)
  return True


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--prepared", type=Path, required=True)
  parser.add_argument("--target", type=Path, required=True)
  parser.add_argument("--command", type=Path, required=True)
  parser.add_argument("--evaluator-commit", required=True)
  args = parser.parse_args()
  publish(args.prepared, args.target, args.command, args.evaluator_commit)


if __name__ == "__main__":
  main()
