"""Run short DAgger rounds with validation gates and durable research evidence."""

import argparse
import fcntl
import os
import shlex
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
import yaml
from mz2603_audit_iterative_round import audit_stage
from mz2603_collect import REPO, digest
from mz2603_collect_corrected_dagger import CONFIG_PATH
from mz2603_corrected_e3 import read
from mz2603_iterative_data import plan_sources
from mz2603_iterative_eval import (
  MIN_GAIN_MM,
  assess,
  business_pass,
  compare,
  fixed_pass,
  indicators,
  quick_pass,
  response,
  validate_protocol,
  waist_boundary,
)
from mz2603_prepare_corpus import write_json
from mz2603_select_corrected_d6 import position

HERE = Path(__file__).resolve().parent
ANCHOR = "D6-000128"
J0 = "J0-000000"
PROFILES = REPO / "configs/mz2603_unified_contact_screen.yaml"


def now():
  return datetime.now().astimezone().isoformat(timespec="seconds")


def run_command(log_root, label, section, script, *args):
  log_root.mkdir(parents=True, exist_ok=True)
  receipt = log_root / f"{label}.json"
  cmd = [sys.executable, "-u", str(HERE / script), *map(str, args)]
  if receipt.exists():
    previous = read(receipt)
    if (
      previous["exit_code"] == 0
      and previous["cwd"] == str(REPO)
      and previous["argv"][1:] == cmd[1:]
    ):
      return previous
    raise RuntimeError(f"Review the previous command before retrying: {receipt}")
  started = monotonic()
  print(f"{now()} {label}: {shlex.join(cmd)}", flush=True)
  output = log_root / f"{label}.log"
  with (
    output.open("x") as stream,
    subprocess.Popen(
      cmd,
      stdout=stream,
      stderr=subprocess.STDOUT,
      cwd=REPO,
    ) as process,
  ):
    run = {
      "argv": cmd,
      "cwd": str(REPO),
      "section": section,
      "pid": process.pid,
      "begin": now(),
      "exit_code": None,
      "log": str(output),
    }
    write_json(receipt, run)
    run["exit_code"] = process.wait()
  run.update(end=now(), wall_seconds=monotonic() - started, log_sha256=digest(output))
  write_json(receipt, run)
  if run["exit_code"]:
    raise RuntimeError(f"Command failed with exit {run['exit_code']}. See {output}")
  return run


class Research:
  def __init__(self, args):
    self.root, self.prior, self.d6 = args.study, args.prior, args.d6
    self.frozen = read(self.root / "FROZEN_STUDY.json")
    self.clock = datetime.fromisoformat(self.frozen["started_at"])
    self.teacher = self.root / "phase-a-teacher/teacher/validation"
    self.executor = self.d6 / "native/libmz2603_acceleration_executor.so"
    self.mechanism = self.frozen["mechanism"]["name"]
    self.state_path = self.root / "LIVE_STATE.json"
    self.fixed = self.frozen["fixed_validation"]
    self.new = self.frozen["new_validation"]
    self.diagnostic = tuple(self.frozen["diagnostic"])
    self.sentinel = tuple(self.frozen["sentinel"])
    self.state: dict[str, Any]
    if self.state_path.exists():
      self.state = read(self.state_path)
    else:
      self.state = {
        "study_base": self.frozen["base"],
        "frozen_sha256": digest(self.root / "FROZEN_STUDY.json"),
        "started_at": self.frozen["started_at"],
        "test_episodes": 0,
        "best": {
          "name": ANCHOR,
          "record": self.frozen["parent"],
          "fixed": str(self.d6 / "post-training/e3-fixed"),
          "new": str(self.root / "phase-a-students"),
          "prepared": str(self.d6 / "prepared"),
        },
        "completed_rounds": [],
        "consecutive_failed_rounds": 0,
      }
    self.save()

  def save(self, **changes):
    self.state.update(changes, last_updated=now(), supervisor_pid=os.getpid())
    write_json(self.state_path, self.state)
    write_json(self.root / "CURRENT_BEST.json", self.state["best"])

  def e3(self, out, label, cohort, weights, episodes=()):
    teacher = (
      self.teacher
      if cohort == "new"
      else Path(read(self.prior / "post-training/e3-fixed/plan.json")["teacher_run"])
    )
    extra = out.with_suffix(".weights.json")
    write_json(extra, weights)
    argv = [
      "--prior",
      self.prior,
      "--out",
      out,
      "--profiles",
      PROFILES,
      "--executor",
      self.executor,
      "--mechanism",
      self.mechanism,
      "--cohort",
      cohort,
      "--teacher-run",
      teacher,
      "--additional-weights",
      extra,
      "--models",
      *weights,
    ]
    if episodes:
      argv += ["--episode-ids", *episodes]
    run_command(
      out.parent / "logs", label, "physical_evaluation", "mz2603_corrected_e3.py", *argv
    )
    selected = self.new if cohort == "new" else self.fixed
    if episodes:
      index = {row["id"]: row for row in selected}
      selected = [index[i] for i in episodes]
    validate_protocol(out, selected, weights, self.frozen, teacher)

  def phase_a(self):
    students = self.root / "phase-a-students"
    ref = read(self.teacher / "metrics.json")
    if (
      ref["teacher_commit"] != self.frozen["teacher"]["teacher_commit"]
      or ref["sha256"] != self.frozen["teacher"]["sha256"]
      or {e["input"]: e["input_sha256"] for e in ref["simulated"]}
      != {Path(e["input"]).name: e["sha256"] for e in self.new}
      or any(
        e["failure"] or e["ticks"] != e["expected_ticks"] for e in ref["simulated"]
      )
    ):
      raise ValueError("New business cohort lacks the full matched Teacher replay")
    validate_protocol(
      students,
      self.new,
      {J0: self.frozen["j0"], ANCHOR: self.frozen["parent"]},
      self.frozen,
      self.teacher,
    )
    comparison = compare((students, ANCHOR), (students, J0))
    metadata = {
      row["id"]: row
      for row in read(self.root / "NEW_VALIDATION_SOURCES.json")["episodes"]
    }
    device = defaultdict(list)
    motion = defaultdict(list)
    for row in self.new:
      source = metadata[row["id"]]
      name = Path(row["input"]).name
      values = comparison["per_recording"][name]
      if values:
        point = {
          "id": row["id"],
          "equal_hand_delta_mm": float(np.mean(list(values.values()))),
        }
        device[source["device"]].append(point)
        with np.load(row["input"], allow_pickle=False) as wave:
          p = wave["original_poses"][:, :2, :3]
          dt = np.diff(wave["original_target_stamp_ns"]) / 1e9
          v = np.linalg.norm(np.diff(p, axis=0), axis=-1) / dt[:, None]
          valid = v[np.isfinite(v) & (dt[:, None] <= 0.04)]
          speed = float(np.quantile(valid, 0.95)) if len(valid) else 0.0
        motion[str(int(np.searchsorted([0.35, 0.75, 1.2], speed)))].append(
          point | {"hand_speed_p95_m_s": speed}
        )
    phase = {
      "baseline": indicators(students, J0)[1],
      "initial_anchor": indicators(students, ANCHOR)[1],
      "paired": comparison,
      "per_device": dict(device),
      "per_hand_speed_bin": dict(motion),
      "speed_edges_m_s": [0.35, 0.75, 1.2],
      "test_episodes": 0,
    }
    write_json(self.root / "PHASE_A_GENERALIZATION.json", phase)
    print(f"{now()} Phase A D6 vs J0: {comparison['delta_mm']} mm", flush=True)
    self.save(phase="phase_a_complete")

  def plan(self, path, number, parent, history):
    source_preproc = path / "stimuli"
    plan_path = path / "ROUND_PLAN.json"
    if plan_path.exists():
      plan = read(plan_path)
      if plan["parent"]["record"]["sha256"] != parent["record"]["sha256"]:
        raise ValueError("Existing round is bound to a different parent")
      return plan
    path.mkdir(exist_ok=True)
    previous_failures = self.state["consecutive_failed_rounds"]
    steps = 128
    d6_recipe = read(self.d6 / "prepared/recipe.json")
    settings = d6_recipe["settings"].copy()
    if parent["name"] != ANCHOR:
      settings["learning_rates"] = read(Path(parent["prepared"]) / "recipe.json")[
        "settings"
      ]["learning_rates"]
    reasons = "D6 loss, 5% DAgger and unchanged optimizer rates. Refresh the selected parent's Train visits."
    policy_change = "new_student_state_coverage"
    minimum = 42000
    if previous_failures == 1:
      last_capture = self.root / history[-1]["round"] / "capture/manifest.json"
      last_effective = read(last_capture)["retained"]["supervised_ticks"]
      minimum = min(112000, max(60000, last_effective + 4000))
      reasons = "Expand fresh Train coverage after the previous short round did not pass both cohorts."
      policy_change = "larger_fresh_capture"
    if previous_failures >= 2:
      settings["learning_rates"] = {
        k: v * 0.7 for k, v in settings["learning_rates"].items()
      }
      last_plan = self.root / history[-1]["round"] / "ROUND_PLAN.json"
      minimum = read(last_plan)["minimum_fresh_supervised_ticks"]
      reasons = "Use 70% of the current parent's learning rates after two attempts without reliable E3 gains."
      policy_change = "reduced_learning_rate"
    settings.update(
      group=path.name, updates=steps, checkpoint_period=32, maximum_initial_updates=192
    )
    captures = [
      self.root / entry["round"] / "capture/manifest.json"
      for entry in history[-2:][::-1]
    ] + [self.d6 / "capture/manifest.json"]
    shares = {
      1: [0.8, 0.2],
      2: [0.7, 0.2, 0.1],
      3: [0.7, 0.12, 0.08, 0.10],
    }[len(captures)]
    seed = 26031211 + number
    immutable = yaml.safe_load(CONFIG_PATH.read_bytes())
    immutable["training"] = settings
    immutable["sampling"].update(
      seed=seed,
      minimum_supervised_ticks=minimum,
      maximum_supervised_ticks=120000,
      capture_shares=shares,
    )
    cfg = path / "round.yaml"
    cfg.write_text(yaml.safe_dump(immutable, sort_keys=False))
    exclude = set()
    for file in [
      self.d6 / "capture/manifest.json",
      *(self.root / entry["round"] / "capture/manifest.json" for entry in history),
    ]:
      exclude.update(entry["source"]["id"] for entry in read(file)["recordings"])
    selected = plan_sources(self.prior, source_preproc, seed, exclude)
    executable_sha = digest(self.executor)
    write_json(
      path / "PARENT_FREEZE.json",
      {
        "freeze_passed": True,
        "parent": parent["name"],
        "parent_sha256": parent["record"]["sha256"],
        "mechanism": self.mechanism,
        "executor_sha256": executable_sha,
        "profiles_sha256": self.frozen["profiles_sha256"],
        "fixed_e3": parent["fixed"],
        "business_e3": parent["new"],
      },
    )
    write_json(path / "PARENT_WEIGHT.json", {parent["name"]: parent["record"]})
    plan = {
      "round": path.name,
      "number": number,
      "parent": parent,
      "start": now(),
      "reason": reasons,
      "primary_change": policy_change,
      "config_sha256": digest(cfg),
      "train_plan": str(selected),
      "train_plan_sha256": digest(selected),
      "historical_captures": list(map(str, captures)),
      "checkpoint_period": 32,
      "first_stage": 64,
      "maximum_updates": steps,
      "minimum_fresh_supervised_ticks": minimum,
    }
    write_json(plan_path, plan)
    return plan

  def review_stage(self, root, parent, weights):
    fast = root / "e3-diagnostic"
    self.e3(fast, "diagnostic", "fixed", weights, self.diagnostic + self.sentinel)
    base_fixed = Path(parent["fixed"]), parent["name"]
    anchor_fixed = self.d6 / "post-training/e3-fixed", ANCHOR
    details = {}
    for name in weights:
      a = assess(fast, name, base_fixed, anchor_fixed, self.diagnostic)
      b = assess(fast, name, base_fixed, anchor_fixed, self.sentinel)
      details[name] = {
        "diagnostic": a,
        "sentinel": b,
        "advance_to_fixed": quick_pass(a, b),
      }
    config = read(Path(parent["prepared"]) / "recipe.json")
    bounds = read(Path(config["normalization"]))
    trace = {
      name: waist_boundary(fast, name, bounds["q_min"][1], bounds["q_max"][1])
      for name in weights
    }
    write_json(root / "WAIST2_BOUNDARY_TRACE.json", trace)
    passed = {
      name: weights[name] for name, row in details.items() if row["advance_to_fixed"]
    }
    finalists = {}
    if passed:
      fixed = root / "e3-fixed"
      self.e3(fixed, "fixed", "fixed", passed)
      for name in passed:
        result = assess(fixed, name, base_fixed, anchor_fixed)
        details[name]["fixed"] = result
        if fixed_pass(result):
          finalists[name] = weights[name]
    selected = None
    if finalists:
      business = root / "e3-business"
      self.e3(business, "business", "new", finalists)
      base_new = Path(parent["new"]), parent["name"]
      anchor_new = self.root / "phase-a-students", ANCHOR
      held = response(
        self.prior,
        root / "held-response",
        {ANCHOR: self.frozen["parent"], parent["name"]: parent["record"], **finalists},
      )
      for name in finalists:
        result = assess(business, name, base_new, anchor_new)
        details[name]["business"] = result
        details[name]["response"] = held["runs"][name]
        details[name]["control_response_regressions"] = [
          f"{reference}/{axis}"
          for reference in {ANCHOR, parent["name"]}
          for axis in ("q_all", "v_all")
          if held["runs"][name][axis]["error_rmse"]
          > held["runs"][reference][axis]["error_rmse"]
          + max(0.015, held["runs"][reference][axis]["error_rmse"] * 0.20)
        ]
        details[name]["promotion_pass"] = (
          business_pass(result, details[name]["fixed"])
          and not details[name]["control_response_regressions"]
        )
      good = [name for name in finalists if details[name]["promotion_pass"]]
      if good:
        chosen = min(good, key=lambda name: (position(details[name]["fixed"]), name))
        selected = {
          "name": chosen,
          "record": weights[chosen],
          "fixed": str(fixed),
          "new": str(business),
          "prepared": str(root.parent / "prepared"),
        }
    result = {
      "checked": details,
      "selected": selected,
      "test_episodes": 0,
      "minimum_fixed_gain_mm": MIN_GAIN_MM,
    }
    write_json(root / "STAGE_SELECTION.json", result)
    return result

  def short_round(self, number):
    path = self.root / f"DAGR-{number:02d}"
    history = self.state["completed_rounds"]
    parent = self.state["best"]
    self.save(phase="round_preparation", active_round=path.name)
    plan = self.plan(path, number, parent, history)
    logs = path / "logs"
    cfg, frozen_parent = path / "round.yaml", path / "PARENT_FREEZE.json"
    capture = path / "capture"
    self.save(phase="collect_latest_student")
    run_command(
      logs,
      "capture",
      "dagger_data",
      "mz2603_collect_corrected_dagger.py",
      "--prior",
      self.prior,
      "--config",
      cfg,
      "--profiles",
      PROFILES,
      "--parent",
      frozen_parent,
      "--executor",
      self.executor,
      "--additional-weights",
      path / "PARENT_WEIGHT.json",
      "--train-plan",
      plan["train_plan"],
      "--out",
      capture,
      "--batch-size",
      8,
      "--teacher-workers",
      8,
    )
    run_command(
      logs,
      "capture_audit",
      "dagger_data",
      "mz2603_audit_corrected_capture.py",
      "--capture",
      capture / "manifest.json",
      "--out",
      path / "CAPTURE_AUDIT.json",
    )
    prepared = path / "prepared"
    run_command(
      logs,
      "prepare",
      "dagger_data",
      "mz2603_iterative_data.py",
      "--prior",
      self.prior,
      "--study",
      self.root,
      "--parent",
      frozen_parent,
      "--config",
      cfg,
      "--profiles",
      PROFILES,
      "--out",
      prepared,
      "--captures",
      capture / "manifest.json",
      *plan["historical_captures"],
    )
    recipe, run = prepared / "recipe.json", path / "run"
    reviewed: list[dict[str, Any]] = []
    pause_reason = None
    for budget in (plan["first_stage"], plan["maximum_updates"]):
      stage = path / f"through-{budget:06d}"
      stage.mkdir(exist_ok=True)
      self.save(phase="optimize", through=budget)
      if not (stage / "audit/TRAINING_AUDIT.json").exists():
        latest = run / "latest.json"
        current = read(latest)["step"] if latest.exists() else 0
        if current < budget:
          train = ["--recipe", recipe, "--out", run, "--through", budget]
          if latest.exists():
            train.append("--resume")
          run_command(
            logs,
            f"optimize-{budget}",
            "optimization",
            "mz2603_train_corrected_d6.py",
            "train-round",
            *train,
          )
        elif current != budget:
          raise ValueError("The optimizer ran beyond this unaudited validation gate")
        audit_stage(prepared, run, stage / "audit", budget)
      audit = read(stage / "audit/TRAINING_AUDIT.json")
      candidates = {
        name: checkpoint
        for name, checkpoint in audit["checkpoints"].items()
        if checkpoint["step"] > (reviewed[-1]["through"] if reviewed else 0)
      }
      self.save(phase="independent_e3")
      result = (
        read(stage / "STAGE_SELECTION.json")
        if (stage / "STAGE_SELECTION.json").exists()
        else self.review_stage(stage, parent, candidates)
      )
      reviewed.append({"through": budget, "root": str(stage), "selection": result})
      if result["selected"]:
        pause_reason = "Validated improvement at the current checkpoint gate"
        break
      if all(
        item["diagnostic"]["completed"] != item["diagnostic"]["expected"]
        or item["diagnostic"]["health"].get("physical_limit_ticks", 0)
        or item["diagnostic"]["health"].get("severe_integral_detachment_axis_ticks", 0)
        for item in result["checked"].values()
      ):
        pause_reason = (
          "Both checkpoints failed the physical completion or hard safety gate"
        )
        break
    chosen = reviewed[-1]["selection"]["selected"]
    round_result = {
      **plan,
      "updates": reviewed[-1]["through"],
      "stages": reviewed,
      "conclusion": "promoted" if chosen else "rolled_back",
      "selected": chosen,
      "stopped_before_full_budget": pause_reason,
      "training_audit": str(stage / "audit/TRAINING_AUDIT.json"),
      "capture_sha256": digest(capture / "manifest.json"),
      "finished": now(),
      "actual_optimization_seconds": audit["optimization_wall_seconds"],
    }
    write_json(path / "ROUND_RESULT.json", round_result)
    streak = 0 if chosen else self.state["consecutive_failed_rounds"] + 1
    self.save(
      phase="round_complete",
      best=chosen or parent,
      completed_rounds=[
        *history,
        {
          "round": path.name,
          "file": str(path / "ROUND_RESULT.json"),
          "result_sha256": digest(path / "ROUND_RESULT.json"),
          "conclusion": round_result["conclusion"],
          "updates": round_result["updates"],
        },
      ],
      consecutive_failed_rounds=streak,
    )
    print(
      f"{now()} {path.name} {round_result['conclusion']}; best {self.state['best']['name']}",
      flush=True,
    )

  def run(self, hours):
    if not (self.root / "PHASE_A_GENERALIZATION.json").exists():
      self.phase_a()
    while True:
      elapsed = (datetime.now().astimezone() - self.clock).total_seconds() / 3600
      if self.state["consecutive_failed_rounds"] >= 3:
        self.save(
          phase="rounds_finished",
          stop_reason="Three successive Short DAgger rounds had no verifiable promotion after broader Train coverage and a lower learning rate",
        )
        return
      if elapsed >= hours and len(self.state["completed_rounds"]) >= 2:
        self.save(
          phase="rounds_finished",
          stop_reason="Planned research time reached after the last completed round",
        )
        return
      self.short_round(len(self.state["completed_rounds"]) + 1)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for key in ("study", "prior", "d6"):
    parser.add_argument(f"--{key}", type=Path, required=True)
  parser.add_argument("--hours", type=float, default=10.5)
  args = parser.parse_args()
  if args.hours < 10:
    parser.error("The normal productive budget must be at least ten hours")
  with (args.study / ".iterative-study.lock").open("a") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    research = Research(args)
    if research.state.get("phase") != "rounds_finished":
      research.run(args.hours)


if __name__ == "__main__":
  main()
