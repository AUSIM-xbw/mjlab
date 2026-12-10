"""Run independent physical Validation for verified frozen DAgger checkpoints."""

import argparse
import json
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from mz2603_collect import digest
from mz2603_collect_unified_policy import origins
from mz2603_evaluate_unified import find_baselines
from mz2603_prepare_corpus import write_json

GROUPS = ("D0", "B1", "D1", "D2", "D3", "D4", "D5")


def read(path):
  return json.loads(path.read_bytes())


def evaluate(args):
  recipe, audit = read(args.recipe), read(args.audit)
  if digest(args.recipe) != audit["recipe_sha256"]:
    raise ValueError("Training audit belongs to a different recipe")
  cohorts = recipe[{"fixed": "fixed_validation", "new": "new_validation"}[args.cohort]]
  if len(cohorts) != {"fixed": 31, "new": 29}[args.cohort]:
    raise ValueError("The selected cohort differs from the frozen Validation input set")
  inputs = [Path(row["input"]) for row in cohorts]
  if len({path.name for path in inputs}) != len(inputs):
    raise ValueError("Validation file names are not unique")
  if any(
    digest(path) != row["sha256"] for path, row in zip(inputs, cohorts, strict=True)
  ):
    raise ValueError("A frozen evaluation stimulus changed")
  native = args.native.resolve()
  executor = native / "libmz2603_acceleration_executor.so"
  native_fingerprints = origins(native)
  aux = Path(recipe["arm_angles"])
  if digest(aux) != recipe["arm_angles_sha256"]:
    raise ValueError("Arm angle asset differs from the frozen recipe")
  baselines = find_baselines([args.teacher_run], executor)
  teacher_file = args.teacher_run / "metrics.json"
  teacher = read(teacher_file)
  if (
    teacher["teacher_commit"] != native_fingerprints["teacher_commit"]
    or teacher["sha256"]["libmz2603_distillation_native.so"]
    != native_fingerprints["sha256"]["libmz2603_distillation_native.so"]
  ):
    raise ValueError("The matched baseline uses different Teacher code")
  if any(
    baselines[path.name][1]["input_sha256"] != row["sha256"]
    or baselines[path.name][1]["failure"] is not None
    or baselines[path.name][1]["ticks"] != baselines[path.name][1]["expected_ticks"]
    for path, row in zip(inputs, cohorts, strict=True)
  ):
    raise ValueError("Independent Teacher baseline is incomplete or mismatched")
  models = {"D0": audit["j0"]} | {
    group: audit["groups"][group]["final"] for group in GROUPS[1:]
  }
  for group in args.groups:
    row = models[group]
    if digest(Path(row["path"])) != row["sha256"]:
      raise ValueError(f"Final checkpoint changed for {group}")
  args.out.mkdir(parents=True, exist_ok=False)
  logs = args.out / "commands"
  logs.mkdir()
  plan = {
    "cohort": args.cohort,
    "inputs": cohorts,
    "teacher_run": str(args.teacher_run.resolve()),
    "teacher_metrics_sha256": digest(teacher_file),
    "recipe_sha256": digest(args.recipe),
    "training_audit_sha256": digest(args.audit),
    "assets": native_fingerprints,
    "groups": {group: models[group] for group in args.groups},
  }
  write_json(args.out / "plan.json", plan)

  def run(group):
    checkpoint = models[group]
    evaluator = Path(__file__).with_name("mz2603_evaluate_unified.py")
    cli = [
      str(evaluator),
      *map(str, inputs),
      "--checkpoint",
      checkpoint["path"],
      "--teacher-run",
      str(args.teacher_run),
      "--executor",
      str(executor),
      "--arm-angles",
      str(aux),
      "--device",
      args.device,
      "--policy-device",
      args.device,
      "--out",
      str(args.out / group),
    ]
    (logs / f"{group}.sh").write_text(
      shlex.join(["uv", "run", "--offline", "--with", "rosbags", "python", *cli]) + "\n"
    )
    print(f"E3 {args.cohort}/{group} started on {len(inputs)} trajectories", flush=True)
    with (logs / f"{group}.log").open("x") as stream:
      subprocess.run(
        [sys.executable, *cli], stdout=stream, stderr=subprocess.STDOUT, check=True
      )
    result = args.out / group / "metrics.json"
    metrics = read(result)
    if metrics["checkpoint_sha256"] != checkpoint["sha256"] or len(
      metrics["episodes"]
    ) != len(inputs):
      raise ValueError(f"Incomplete or mismatched E3 output for {group}")
    summary = {
      "metrics_sha256": digest(result),
      "completed": sum(row["completed"] for row in metrics["episodes"]),
      "episodes": len(inputs),
      "executed_decisions": sum(row["executed_ticks"] for row in metrics["episodes"]),
    }
    print(
      f"E3 {args.cohort}/{group} completed {summary['completed']}/{len(inputs)}",
      flush=True,
    )
    return summary

  reports = {}
  with ThreadPoolExecutor(max_workers=args.jobs) as pool:
    pending = {pool.submit(run, group): group for group in args.groups}
    for future in as_completed(pending):
      group = pending[future]
      try:
        reports[group] = future.result()
      except (subprocess.CalledProcessError, OSError, ValueError) as error:
        reports[group] = {"error": str(error)}
        print(
          f"E3 {args.cohort}/{group} failed, see {logs / (group + '.log')}", flush=True
        )
      write_json(args.out / "execution.json", reports)
  if any("error" in row for row in reports.values()):
    raise RuntimeError(
      f"At least one E3 evaluator failed. See {args.out / 'execution.json'}"
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("recipe", "audit", "teacher-run", "native", "out"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  parser.add_argument("--cohort", choices=("fixed", "new"), default="fixed")
  parser.add_argument("--groups", choices=GROUPS, nargs="+", default=GROUPS)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--jobs", type=int, default=3)
  args = parser.parse_args()
  if args.jobs < 1 or len(set(args.groups)) != len(args.groups):
    parser.error("Provide a positive concurrency and unique groups")
  evaluate(args)


if __name__ == "__main__":
  main()
