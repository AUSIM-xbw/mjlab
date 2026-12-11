"""Replay frozen historical Unified checkpoints without optimizer updates."""

import argparse
import json
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch
from mz2603_collect import digest
from mz2603_collect_unified_policy import origins
from mz2603_compare_joint_dagger_e3 import baseline_fields, health_summary
from mz2603_compare_unified_eval import read_evaluation, summarize_group
from mz2603_evaluate_unified import find_baselines, simulate, summarize
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import load_policy

HERE = Path(__file__).parent
REPORTS = HERE.parent / "reports"
PRIOR = REPORTS / "mz2603_unified_joint_dagger"
CANDIDATES = ("B1", "D1", "D4")
STEPS = (256, 512, 1024, 2048, 4687)
CASES = {
  162: "Longest D1 rejection and Waist2 limit plateau",
  467: "Second distinct long D1/D4 rejection",
  673: "Long D1/D4 rejection with no nominal excursion or rejection under J0",
  595: "Longest B1 excursion and long D4 rejection",
  1069: "Longest J0 nominal excursion",
  788: "Normally tracking across the archived control arms",
  1028: "Largest archived B1 same-time position gain",
  934: "Largest Waist2 range in J0 command (0.590 rad)",
}


def read(path):
  return json.loads(path.read_bytes())


def model_records(audit):
  return {"J0-000000": audit["j0"] | {"step": 0}} | {
    f"{group}-{row['step']:06d}": row
    for group in CANDIDATES
    for row in audit["groups"][group]["checkpoints"]
  }


def verify_assets(recipe, audit, prior_plan, native):
  if origins(native) != prior_plan["assets"]:
    raise ValueError("Teacher or physical asset fingerprints differ")
  if digest(Path(recipe["arm_angles"])) != recipe["arm_angles_sha256"]:
    raise ValueError("Arm angle library fingerprint differs")
  for name in ("J0-000000", "B1-004687"):
    row = model_records(audit)[name]
    expected = {
      "J0-000000": "ac533b61a78d4dae848109f6f6366d38d60418e1f8c315d8709615067d5f83ce",
      "B1-004687": "0d07c057e8e38762e862a776bdf426a67ed525ed404054c5a7a1bafcbde2412d",
    }[name]
    if row["sha256"] != expected or digest(Path(row["path"])) != expected:
      raise ValueError(f"Frozen anchor {name} has changed")
  return native / "libmz2603_acceleration_executor.so"


def summarize_sweep(path, ids):
  run = read_evaluation(path, allow_smoke=False)
  expected = set(ids)
  if set(run.episodes) != expected:
    raise ValueError(f"Expected precisely the frozen inputs at {path}")
  report = summarize_group({"student": run})["runs"]["student"]
  return {
    "metrics_sha256": digest(path / "metrics.json"),
    "completed": sum(row["completed"] for row in run.episodes.values()),
    "expected": len(expected),
    "endpoint": baseline_fields(report, "student"),
    "health": health_summary(run),
    "episode_primary": {
      key: row["endpoint"]["student"] for key, row in run.episodes.items()
    },
  }


class CheckpointBatch(torch.nn.Module):
  """Batch independent physical worlds, each with its frozen model and history."""

  def __init__(self, policies):
    super().__init__()
    self.policies = torch.nn.ModuleList(policies)
    self.ticks = 0
    self.cohort_widths = None
    for key in ("q_min", "q_max", "v_max"):
      value = getattr(policies[0], key)
      if any(not torch.equal(getattr(policy, key), value) for policy in policies):
        raise ValueError(f"Sweep policies differ in frozen limits for {key}")
      self.register_buffer(key, value)

  def blocks(self, value):
    width, extra = divmod(len(value), len(self.policies))
    if extra:
      raise RuntimeError(
        "A physical lane terminated early, replay the affected models independently"
      )
    return value.split(width)

  def predict_ik(self, obs):
    self.ticks += 1
    if self.ticks % 2000 == 0:
      print(f"Independent worlds reached {self.ticks} decisions", flush=True)
    if self.cohort_widths is not None:
      n_expected = sum(n > self.ticks - 1 for n in self.cohort_widths)
      if len(obs) != len(self.policies) * n_expected:
        raise RuntimeError(
          "Nonfinite or terminated lane changed the independent cohort layout"
        )
    outputs = [
      model.predict_ik(x)
      for model, x in zip(self.policies, self.blocks(obs), strict=True)
    ]
    return tuple(torch.cat(values) for values in zip(*outputs, strict=True))

  def from_ik(self, obs, q, elbow, *, admitted):
    outputs = [
      model.from_ik(x, k, e, admitted=admit)
      for model, x, k, e, admit in zip(
        self.policies,
        self.blocks(obs),
        self.blocks(q),
        self.blocks(elbow),
        self.blocks(admitted),
        strict=True,
      )
    ]
    return type(outputs[0])(
      *(torch.cat(values) for values in zip(*outputs, strict=True))
    )


def joined_rollout(
  args, wanted, records, inputs, executor, angle, index, prior_metrics
):
  """Use the original evaluator with per-checkpoint groups in one physics batch."""
  pending = [
    name for name in wanted if not (args.out / name / "metrics.json").is_file()
  ]
  if not pending:
    return
  ctrl = CONFIG / "controller.yaml"
  ik = CONFIG / "analytic_ik_service_node.yaml"
  bounds = DetachmentRule.from_config()
  capabilities = DifferentiableExecutor(ctrl)
  policies = [
    load_policy(Path(records[name]["path"]), args.device, test_only=False)
    for name in pending
  ]
  batch = CheckpointBatch(policies)
  batch.cohort_widths = [index[p.name][1]["expected_ticks"] for p in inputs]
  fingerprints = prior_metrics["asset_sha256"]
  raw_assets = {str(path): checksum for path, checksum in fingerprints.items()}
  print(
    f"Batching {len(pending)} frozen models in {len(inputs) * len(pending)} independent worlds",
    flush=True,
  )
  with ExitStack() as stack:
    geometry = stack.enter_context(MeasuredArmAngles(Path(angle), ik))
    worlds = simulate(
      inputs * len(pending),
      batch,
      executor,
      geometry,
      args.device,
      stack,
      tick_limit=None,
    )
  for i, name in enumerate(pending):
    out = args.out / name
    if out.exists():
      suffix = len(list(args.out.glob(f".{name}-partial-*")))
      out.rename(args.out / f".{name}-partial-{suffix}")
    out.mkdir()
    picked = worlds[i * len(inputs) : (i + 1) * len(inputs)]
    assert all(
      world.failure is None and len(world.rows) == world.ticks for world in picked
    )
    group = {
      key: prior_metrics[key]
      for key in (
        "evaluation",
        "policy_contract",
        "joint_names",
        "control_period_ns",
        "detachment_thresholds",
      )
    } | {
      "checkpoint": records[name]["path"],
      "checkpoint_sha256": records[name]["sha256"],
      "policy_backend": {
        "name": "pytorch",
        "policy_device": args.device,
        "runtime_version": str(torch.__version__),
        "matmul_precision": torch.get_float32_matmul_precision(),
      },
      "physics_device": args.device,
      "asset_sha256": raw_assets,
      "episodes": [
        summarize(world, out, index, bounds, capabilities) for world in picked
      ],
    }
    write_json(out / "metrics.json", group)
    print(f"Complete unassisted rollout for {name}", flush=True)


def run_sweep(args):
  recipe_path = args.prior / "recipe.json"
  recipe, audit = read(recipe_path), read(PRIOR / "TRAINING_AUDIT.json")
  if digest(recipe_path) != audit["recipe_sha256"]:
    raise ValueError("Training recipe does not match the archived audit")
  previous = args.prior / "post-training/e3-fixed/plan.json"
  prior_plan = read(previous)
  prior_metrics = read(previous.parent / "D0/metrics.json")
  native = Path(
    next(
      name
      for name in prior_metrics["asset_sha256"]
      if name.endswith("/libmz2603_acceleration_executor.so")
    )
  ).parent
  executor = verify_assets(recipe, audit, prior_plan, native)
  teacher = args.teacher_run or Path(prior_plan["teacher_run"])
  teacher_hash = digest(teacher / "metrics.json")
  if args.cohort != "new" and teacher_hash != prior_plan["teacher_metrics_sha256"]:
    raise ValueError("Teacher Validation waveform index changed")
  if args.cohort == "diagnostic":
    selected = list(CASES)
    rows = {row["id"]: row for row in recipe["fixed_validation"]}
    stimuli = [rows[ident] | {"reason": CASES[ident]} for ident in selected]
  elif args.cohort == "fixed":
    stimuli = recipe["fixed_validation"]
    if len(stimuli) != 31:
      raise ValueError("Full fixed Validation requires all 31 episodes")
  else:
    stimuli = recipe["new_validation"]
    if len(stimuli) != 29 or args.teacher_run is None:
      raise ValueError(
        "New Validation needs the proven 29-source cohort and its native Teacher"
      )
    teacher_report = read(teacher / "metrics.json")
    if (
      teacher_report["teacher_commit"] != prior_plan["assets"]["teacher_commit"]
      or teacher_report["sha256"] != prior_plan["assets"]["sha256"]
    ):
      raise ValueError("New Validation Teacher assets are different")
  if any(digest(Path(row["input"])) != row["sha256"] for row in stimuli):
    raise ValueError("A frozen Validation stimulus changed")
  inputs = [Path(row["input"]) for row in stimuli]
  index = find_baselines([teacher], executor)
  for path, row in zip(inputs, stimuli, strict=True):
    episode = index[path.name][1]
    if (
      episode["input_sha256"] != row["sha256"]
      or episode["failure"]
      or episode["ticks"] != episode["expected_ticks"]
    ):
      raise ValueError(f"Matched native Teacher baseline unavailable for {path.name}")
  records = model_records(audit)
  wanted = args.models or [
    "J0-000000",
    *(f"{group}-{step:06d}" for step in STEPS for group in CANDIDATES),
  ]
  for name in wanted:
    row = records[name]
    if digest(Path(row["path"])) != row["sha256"]:
      raise ValueError(f"Archived checkpoint changed for {name}")
  args.out.mkdir(parents=True, exist_ok=True)
  logs = args.out / "commands"
  logs.mkdir(exist_ok=True)
  plan = {
    "cohort": args.cohort,
    "inputs": stimuli,
    "teacher_run": str(teacher),
    "teacher_metrics_sha256": teacher_hash,
    "assets": prior_plan["assets"],
    "arm_angles": recipe["arm_angles"],
    "arm_angles_sha256": recipe["arm_angles_sha256"],
    "training_audit_sha256": digest(PRIOR / "TRAINING_AUDIT.json"),
    "parent_e3_plan_sha256": digest(previous),
    "policy_device": args.device,
    "physics_device": args.device,
    "control_ns": 5_000_000,
    "physics_ns": 1_000_000,
    "optimizer_updates": 0,
  }
  plan_path = args.out / "protocol.json"
  if plan_path.exists() and read(plan_path) != plan:
    raise ValueError("Cannot extend a sweep with a different locked protocol")
  write_json(plan_path, plan)
  if args.joined:
    write_json(logs / "joined-groups.json", {"models": wanted, "device": args.device})
    joined_rollout(
      args,
      wanted,
      records,
      inputs,
      executor,
      recipe["arm_angles"],
      index,
      prior_metrics,
    )

  def run(name):
    record = records[name]
    out = args.out / name
    if not (out / "metrics.json").is_file():
      if out.exists():
        index = len(list(args.out.glob(f".{name}-partial-*")))
        out.rename(args.out / f".{name}-partial-{index}")
      cmd = [
        str(HERE / "mz2603_evaluate_unified.py"),
        *map(str, inputs),
        "--checkpoint",
        record["path"],
        "--teacher-run",
        str(teacher),
        "--executor",
        str(executor),
        "--arm-angles",
        recipe["arm_angles"],
        "--device",
        args.device,
        "--policy-device",
        args.device,
        "--out",
        str(out),
      ]
      (logs / f"{name}.sh").write_text(
        shlex.join(
          [
            "uv",
            "run",
            "--frozen",
            "--python",
            "3.12",
            "--extra",
            "cu130",
            "--with",
            "rosbags",
            "python",
            *cmd,
          ]
        )
        + "\n"
      )
      print(f"Starting {name}, {len(inputs)} complete recordings", flush=True)
      with (logs / f"{name}.log").open("a") as stream:
        subprocess.run(
          [sys.executable, *cmd], check=True, stdout=stream, stderr=subprocess.STDOUT
        )
    if read(out / "metrics.json")["checkpoint_sha256"] != record["sha256"]:
      raise ValueError(f"Mismatch in executed weights for {name}")
    result = summarize_sweep(out, [p.name for p in inputs])
    print(f"{name}: {result['completed']}/{result['expected']} completed", flush=True)
    return name, result | {"checkpoint": record}

  report = args.out / "CHECKPOINT_SWEEP.json"
  scores = read(report)["runs"] if report.exists() else {}
  with ThreadPoolExecutor(max_workers=args.jobs) as pool:
    futures = [pool.submit(run, name) for name in wanted]
    for future in futures:
      name, result = future.result()
      scores[name] = result
      write_json(report, {"protocol_sha256": digest(plan_path), "runs": scores})


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--prior", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument(
    "--cohort", choices=("diagnostic", "fixed", "new"), default="diagnostic"
  )
  parser.add_argument("--teacher-run", type=Path)
  parser.add_argument("--joined", action="store_true")
  parser.add_argument("--models", nargs="+")
  parser.add_argument("--jobs", type=int, default=3)
  parser.add_argument("--device", default="cuda:0")
  run_sweep(parser.parse_args())


if __name__ == "__main__":
  main()
