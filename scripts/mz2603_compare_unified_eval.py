"""Compare matched Unified Policy E3 results and optional recorded-feedback E2."""

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.runtime import FEEDBACK_SIZE

# Frozen fit bound from mz2603_teacher_acceptance.py. Older metrics omit it.
MAX_LAG_MS = 150
EVALUATIONS = {"E3": "E3", "E2": "E2"}
SMOKES = {"untuned_untrained_smoke": "E3", "E2_untrained_smoke": "E2"}
HANDS = ("left", "right")
OFFSETS = ("source_clock", "fixed_50_ms", "fitted")
UNITS = ("position_mm", "orientation_deg")
ASSETS = {
  "controller.yaml",
  "analytic_ik_service_node.yaml",
  "scene.xml",
  "libmz2603_acceleration_executor.so",
  "libmz2603_measured_arm_angles.so",
}
HEALTH_COUNTS = (
  "physical_limit_gt_1_mrad_ticks",
  "nominal_limit_gt_1_mrad_ticks",
  "self_collision_gt_1_mm_ticks",
)
HEALTH_PEAKS = (
  "physical_limit_max_rad",
  "nominal_limit_max_rad",
  "nominal_measured_max_gap_rad",
  "self_collision_peak_mm",
)
E2_GAPS = (
  "command_q_difference_rad",
  "command_v_difference_rad_s",
  "command_q_vs_recorded_feedback_rad",
  "command_v_vs_recorded_feedback_rad_s",
  "raw_a_common_tracking_difference_rad_s2",
  "applied_a_difference_rad_s2",
)


def is_sha(value):
  return (
    isinstance(value, str)
    and len(value) == 64
    and all(char in "0123456789abcdef" for char in value)
  )


def require(condition, message):
  if not condition:
    raise ValueError(message)


def asset_inventory(records, path):
  inventory = {Path(name).name: digest for name, digest in records.items()}
  require(
    len(inventory) == len(records)
    and ASSETS <= inventory.keys()
    and sum(name.endswith(".urdf") for name in inventory) == 1
    and all(is_sha(value) for value in inventory.values()),
    f"{path}: missing or ambiguous native/configuration/scene asset hashes",
  )
  return inventory


def target_fingerprint(wave, input_path):
  stamps = wave["original_target_stamp_ns"]
  arrival = wave["original_target_available_ns"]
  poses = wave["original_target"]
  require(
    stamps.ndim == 1
    and len(stamps) > 0
    and arrival.shape == stamps.shape
    and poses.shape == (len(stamps), 3, 7)
    and np.all(np.diff(stamps) > 0)
    and np.all(arrival >= stamps),
    f"{input_path}: invalid original target stream",
  )
  content = hashlib.sha256()
  for array in (stamps, arrival, poses):
    content.update(str((array.dtype.str, array.shape)).encode())
    content.update(np.ascontiguousarray(array).tobytes())
  return content.hexdigest()


def waveform_info(path, kind, row):
  wave = path / Path(row["input"]).stem / "waveform.npz"
  if not wave.is_file():
    require(not row["completed"], f"{wave}: completed result is missing its waveform")
    return None
  with np.load(wave, allow_pickle=False) as archive:
    state_key, time_key = (
      ("body_state", "body_state_ns")
      if kind == "E3"
      else ("recorded_body_state", "recorded_body_state_ns")
    )
    physical = "physics_batch_wall_ns" in archive
    require(
      physical == (kind == "E3")
      and not any(key.startswith("oracle_") for key in archive.files)
      and ("recorded_body_state" in archive) == (kind == "E2"),
      f"{wave}: waveform state provenance disagrees with {kind}",
    )
    state = archive[state_key]
    clock = archive[time_key]
    executed = row["executed_ticks"]
    expected_clock = np.arange(executed + 1, dtype=np.int64) * TICKS_NS
    require(
      np.array_equal(clock, expected_clock)
      and np.array_equal(archive["decision_ns"], expected_clock[:-1])
      and state.shape == (len(clock), FEEDBACK_SIZE)
      and archive["body_cmd"].shape == (executed, len(JOINT_NAMES), 3)
      and (not row["completed"] or np.isfinite(state).all()),
      f"{wave}: clocks, executed receipt shape or feedback disagree with metrics",
    )
    if kind == "E2":
      require(
        archive["student_nominal_hand_pose"].shape == (executed + 1, 2, 7)
        and archive["teacher_nominal_hand_pose"].shape == (executed + 1, 2, 7),
        f"{wave}: missing E2 command FK evidence",
      )
    initial_state = np.ascontiguousarray(state[0], dtype=np.float64)
    return {
      "original_target_sha256": target_fingerprint(archive, wave),
      "initial_feedback_sha256": hashlib.sha256(initial_state.tobytes()).hexdigest(),
    }


def fit_state(hand):
  fit = hand.get("fitted")
  status = hand.get("fitted_delay_status")
  if fit is None and status == "insufficient_motion_or_window":
    return "unidentified"
  if (
    fit is not None
    and status == "interior_minimum"
    and 0 < fit["delay_ms"] < MAX_LAG_MS
  ):
    return "interior"
  if (
    fit is not None
    and status == "at_search_boundary"
    and fit["delay_ms"] in (0, MAX_LAG_MS)
  ):
    return "lower_boundary" if fit["delay_ms"] == 0 else "upper_boundary"
  raise ValueError("Inconsistent end-effector delay-fit status")


def roles(row, kind):
  if kind == "E3":
    result = row.get("endpoint", {})
    keys = ("student", "teacher")
  else:
    result = row.get("nominal_endpoint", {})
    keys = ("student_command_fk", "teacher_command_fk")
  return {
    name: result.get(key)
    for name, key in zip(("student", "teacher"), keys, strict=True)
  }


@dataclass
class Evaluation:
  directory: Path
  stage: str
  kind: str
  checkpoint: str | None
  assets: dict
  thresholds: dict | None
  metrics_sha256: str
  episodes: dict


def read_evaluation(directory, allow_smoke):
  path = directory / "metrics.json"
  content = path.read_bytes()
  metrics = json.loads(content)
  stage = metrics.get("evaluation")
  allowed = EVALUATIONS | SMOKES if allow_smoke else EVALUATIONS
  require(stage in allowed, f"{path}: expected autonomous E2/E3 (got {stage!r})")
  kind = allowed[stage]
  require(
    metrics.get("policy_contract") == CONTRACT
    and tuple(metrics.get("joint_names", ())) == JOINT_NAMES
    and metrics.get("control_period_ns") == TICKS_NS
    and not {"assistance", "oracle", "teacher_reference_clock_behind_physics_ns"}
    & metrics.keys(),
    f"{path}: mismatched Unified policy contract or oracle-assisted evaluation",
  )
  if kind == "E2":
    require(
      metrics.get("state_source")
      == "prerecorded Teacher physics feedback, at the matching decision tick"
      and metrics.get("command_source")
      == "Student outputs and independent native receipts",
      f"{path}: expected autonomous E2 with recorded feedback",
    )
  else:
    require(
      "state_source" not in metrics, f"{path}: E3 must independently simulate feedback"
    )
  checkpoint = metrics.get("checkpoint_sha256")
  require(
    is_sha(checkpoint) if stage in EVALUATIONS else checkpoint is None,
    f"{path}: missing or inconsistent checkpoint fingerprint",
  )
  thresholds = metrics.get("detachment_thresholds")
  if kind == "E3":
    require(
      isinstance(thresholds, dict) and bool(thresholds),
      f"{path}: missing E3 safety thresholds",
    )
  episodes = {}
  for row in metrics["episodes"]:
    name = row["input"]
    require(
      Path(name).name == name
      and name.endswith(".npz")
      and name not in episodes
      and is_sha(row.get("input_sha256")),
      f"{path}: ambiguous source ID or input hash {name}",
    )
    complete = row["completed" if kind == "E3" else "complete_replay"]
    expected, executed = row["expected_ticks"], row["executed_ticks"]
    require(
      isinstance(complete, bool)
      and 0 <= executed <= expected
      and expected > 0
      and complete == (expected == executed and row.get("failure") is None),
      f"{path}: invalid execution accounting for {name}",
    )
    endpoints = roles(row, kind)
    if complete:
      require(
        all(endpoints.values()), f"{path}: completed {name} is missing hand results"
      )
    for body in endpoints.values():
      if body:
        for hand in HANDS:
          score = body[hand]
          if stage in SMOKES and "fitted_delay_status" not in score:
            fit = score.get("fitted")
            score["fitted_delay_status"] = (
              "insufficient_motion_or_window"
              if fit is None
              else "at_search_boundary"
              if fit["delay_ms"] in (0, MAX_LAG_MS)
              else "interior_minimum"
            )
            score["fitted_delay_status_source"] = (
              "legacy_smoke_report_and_search_bounds"
            )
          fit_state(score)
    if kind == "E3":
      health = row.get("health", {})
      require(
        not complete or bool(health),
        f"{path}: completed {name} is missing physical metrics",
      )
      teacher_complete = row.get("endpoint", {}).get("teacher_completion")
      require(
        stage in SMOKES or isinstance(teacher_complete, bool) or not complete,
        f"{path}: missing Teacher completion for {name}",
      )
    else:
      require(
        is_sha(row.get("recorded_feedback_sha256")),
        f"{path}: missing E2 feedback hash for {name}",
      )
      health = {key: row[key] for key in (*HEALTH_COUNTS, *HEALTH_PEAKS) if key in row}
      teacher_complete = None
    details = {
      "input_sha256": row["input_sha256"],
      "expected_ticks": expected,
      "executed_ticks": executed,
      "completed": complete,
      "failure": row.get("failure"),
      "run_mode": row.get("mode", {}),
      "nonfinite_feedback_rows": row.get("nonfinite_feedback_rows"),
      "teacher_completed": teacher_complete,
      "endpoint": endpoints,
      "health": health,
      "teacher_health": row.get("endpoint", {}).get("teacher_health"),
    }
    if kind == "E2":
      details["recorded_feedback_sha256"] = row["recorded_feedback_sha256"]
      details["nominal_gaps"] = {
        key: {k: value for k, value in row[key].items() if k != "by_axis"}
        for key in E2_GAPS
        if key in row
      }
    details["waveform_evidence"] = waveform_info(
      directory, kind, row | {"completed": complete}
    )
    episodes[name] = details
  require(bool(episodes), f"{path}: no episode results")
  return Evaluation(
    directory,
    stage,
    kind,
    checkpoint,
    asset_inventory(metrics["asset_sha256"], path),
    thresholds,
    hashlib.sha256(content).hexdigest(),
    episodes,
  )


def same_cohort(runs):
  first = next(iter(runs.values()))
  for label, run in runs.items():
    require(
      run.stage == first.stage,
      f"{label}: E2, E3 and smoke modes cannot share an aggregate",
    )
    require(run.assets == first.assets, f"{label}: declared assets differ")
    require(
      run.thresholds == first.thresholds,
      f"{label}: physical detachment thresholds differ",
    )
    require(
      run.episodes.keys() == first.episodes.keys(),
      f"{label}: source episode IDs differ",
    )
  for name in first.episodes:
    rows = [run.episodes[name] for run in runs.values()]
    for key in ("input_sha256", "expected_ticks", "recorded_feedback_sha256"):
      require(len({row.get(key) for row in rows}) == 1, f"{name}: mismatched {key}")
    evidence = [
      row["waveform_evidence"] for row in rows if row["waveform_evidence"] is not None
    ]
    if evidence:
      require(
        all(x == evidence[0] for x in evidence),
        f"{name}: original target or initial state waveform differs",
      )


def pooled(samples):
  count = sum(n for n, _ in samples)
  if not count:
    return {"samples": 0, "episodes": 0}
  return {
    "samples": count,
    "episodes": len(samples),
    "mean": sum(n * numbers["mean"] for n, numbers in samples) / count,
    "rmse": math.sqrt(sum(n * numbers["rmse"] ** 2 for n, numbers in samples) / count),
    "peak": max(numbers["max"] for _, numbers in samples),
  }


def score_groups(runs, names):
  per_role = {}
  for role in ("student", "teacher"):
    for hand in HANDS:
      matched = []
      for name in names:
        scores = [run.episodes[name]["endpoint"][role][hand] for run in runs.values()]
        first = scores[0]
        keys = (
          "raw_rows",
          "original_missing",
          "valid_outside_common_window",
          "samples",
        )
        require(
          all(
            tuple(s.get(k) for k in keys) == tuple(first.get(k) for k in keys)
            for s in scores
          ),
          f"{name}: endpoint scoring samples disagree for {role} {hand}",
        )
        if first.get("samples", 0) >= 2:
          matched.append(name)
      paired_fits = [
        name
        for name in matched
        if all(
          "fitted" in run.episodes[name]["endpoint"][role][hand]
          for run in runs.values()
        )
      ]
      paired_interior = [
        name
        for name in paired_fits
        if all(
          fit_state(run.episodes[name]["endpoint"][role][hand]) == "interior"
          for run in runs.values()
        )
      ]
      per_role[role, hand] = (matched, paired_fits, paired_interior)
  return per_role


def hand_aggregate(run, role, hand, groups):
  matched, paired_fits, paired_interior = groups
  all_scores = {
    name: row["endpoint"][role][hand]
    for name, row in run.episodes.items()
    if row["endpoint"][role] is not None
  }
  states = Counter(fit_state(score) for score in all_scores.values())
  interior = [all_scores[name]["fitted"]["delay_ms"] for name in paired_interior]
  metrics = {}
  for mode, names in zip(
    (*OFFSETS, "fitted_interior"),
    (matched, matched, paired_fits, paired_interior),
    strict=True,
  ):
    key = "fitted" if mode == "fitted_interior" else mode
    metrics[mode] = {
      unit: pooled(
        [(all_scores[name]["samples"], all_scores[name][key][unit]) for name in names]
      )
      for unit in UNITS
    }
  return {
    "all_reported_fit_status": dict(states),
    "interior_delay_ms_median_on_paired_interior": median(interior)
    if interior
    else None,
    "score_groups": {
      "matched": matched,
      "paired_fit": paired_fits,
      "paired_interior": paired_interior,
    },
    "errors": metrics,
  }


def aggregate_health(episodes):
  health = {}
  reports = [row["health"] for row in episodes if row["health"]]
  for mode, keys, reduce in (
    ("count", HEALTH_COUNTS, sum),
    ("peak", HEALTH_PEAKS, max),
  ):
    for key in keys:
      values = [report[key] for report in reports if key in report]
      health[key] = {"episodes": len(values), mode: reduce(values) if values else None}
  axes = [
    report["severe_detachment_axis_ticks"]
    for report in reports
    if "severe_detachment_axis_ticks" in report
  ]
  require(
    all(len(row) == len(JOINT_NAMES) for row in axes), "Invalid detachment joint order"
  )
  if axes:
    totals = [sum(row[i] for row in axes) for i in range(len(JOINT_NAMES))]
    health["severe_detachment_axis_ticks"] = {
      "episodes": len(axes),
      "total": sum(totals),
      "by_joint": dict(zip(JOINT_NAMES, totals, strict=True)),
    }
  return health


def summarize_group(runs):
  same_cohort(runs)
  first = next(iter(runs.values()))
  matched = []
  excluded = {}
  for name in sorted(first.episodes):
    reasons = {}
    for label, run in runs.items():
      row = run.episodes[name]
      if not row["completed"]:
        reasons[label] = row["failure"] or "incomplete execution"
      elif run.kind == "E3" and not row["teacher_completed"]:
        reasons[label] = "incomplete Teacher baseline"
    if reasons:
      excluded[name] = reasons
    else:
      matched.append(name)
      if first.kind == "E3":
        baseline = first.episodes[name]
        for run in runs.values():
          row = run.episodes[name]
          require(
            row["endpoint"]["teacher"] == baseline["endpoint"]["teacher"]
            and row["teacher_health"] == baseline["teacher_health"],
            f"{name}: independently recorded Teacher baselines do not agree",
          )
  groups = score_groups(runs, matched)
  summary = {}
  for label, run in runs.items():
    rows = list(run.episodes.values())
    item = {
      "result_directory": str(run.directory.resolve()),
      "metrics_sha256": run.metrics_sha256,
      "checkpoint_sha256": run.checkpoint,
      "completed": sum(row["completed"] for row in rows),
      "failed": sum(row["failure"] is not None for row in rows),
      "incomplete_without_error": sum(
        not row["completed"] and row["failure"] is None for row in rows
      ),
      "expected_ticks": sum(row["expected_ticks"] for row in rows),
      "executed_ticks": sum(row["executed_ticks"] for row in rows),
      "health_all_available_episodes": aggregate_health(rows),
      "endpoint_matched_complete": {
        role: {
          hand: hand_aggregate(run, role, hand, groups[role, hand]) for hand in HANDS
        }
        for role in ("student", "teacher")
      },
      "episodes": run.episodes,
    }
    if run.kind == "E2":
      item["nominal_gaps_matched_complete"] = {
        key: pooled(
          [
            (gap["samples"], gap["all_axes"])
            for name in matched
            if (gap := run.episodes[name]["nominal_gaps"].get(key)) and gap["samples"]
          ]
        )
        for key in E2_GAPS
      }
    else:
      item["teacher_completed"] = sum(row["teacher_completed"] is True for row in rows)
    summary[label] = item
  return {
    "evaluation": first.stage,
    "declared_asset_sha256": first.assets,
    "asset_scope": "Declared evaluator assets match. Available waveforms share the original target stream and initial feedback per stimulus.",
    "detachment_thresholds": first.thresholds,
    "source_count": len(first.episodes),
    "matched_complete_episode_ids": matched,
    "excluded_from_aggregate": excluded,
    "aggregation": "Target-sample-weighted MAE and pooled RMSE. Fitted and interior fitted use shared episode subsets. Partial episodes remain in evidence.",
    "runs": summary,
  }


def markdown(report):
  lines = ["# Unified Policy 对比", ""]
  for group in report.values():
    stage = group["evaluation"]
    lines.extend(
      [
        f"## {stage}",
        "",
        f"共同完成 {len(group['matched_complete_episode_ids'])}/{group['source_count']} 条。原时间、50 ms 和拟合后的误差为按原始目标样本加权的均值。",
        "",
      ]
    )
    lines.extend(
      [
        "| 运行 | 对象 | 手 | 原时钟 mm / ° | 50 ms mm / ° | 拟合后 mm / ° | 内部拟合中位时延 ms | 边界或无拟合条数 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
      ]
    )
    for label, run in group["runs"].items():
      for role, hands in run["endpoint_matched_complete"].items():
        for side, values in hands.items():
          stats = values["errors"]
          cells = [
            " / ".join(f"{stats[mode][unit]['mean']:.2f}" for unit in UNITS)
            if stats[mode][UNITS[0]]["samples"]
            else "—"
            for mode in OFFSETS
          ]
          delay = values["interior_delay_ms_median_on_paired_interior"]
          counts = values["all_reported_fit_status"]
          fits = "/".join(
            str(counts.get(key, 0))
            for key in ("lower_boundary", "upper_boundary", "unidentified")
          )
          lines.append(
            f"| {label} | {role} | {side} | {' | '.join(cells)} | {delay if delay is not None else '—'} | {fits} |"
          )
    lines.extend(
      [
        "",
        "末列依次为下边界、上边界和无法识别的次数。拟合后误差包括共同有拟合结果的边界样本，时延中位数只用各运行均为内部最优的共同轨迹。",
        "",
      ]
    )
    lines.extend(
      [
        "| 运行 | 完成 | 失败 | 无错误但未完成 | 实测越限拍 / 峰值 rad | 名义越限拍 / 峰值 rad | 严重脱离轴拍 | 自碰撞拍 / 峰值 mm |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
      ]
    )
    for label, run in group["runs"].items():
      data = run["health_all_available_episodes"]
      cells = []
      for count, peak in zip(
        HEALTH_COUNTS, (HEALTH_PEAKS[0], HEALTH_PEAKS[1], HEALTH_PEAKS[-1]), strict=True
      ):
        value = data[count]["count"]
        maximum = data[peak]["peak"]
        cells.append(
          f"{value} / {maximum:.4f}"
          if value is not None and maximum is not None
          else "—"
        )
      detachment = data.get("severe_detachment_axis_ticks", {}).get("total")
      cells.insert(2, str(detachment) if detachment is not None else "—")
      lines.append(
        f"| {label} | {run['completed']} | {run['failed']} | {run['incomplete_without_error']} | {' | '.join(cells)} |"
      )
    lines.append("")
    if stage.startswith("E2"):
      lines.extend(
        [
          "E2 末端误差来自命令 FK，差值参考已录制的 Teacher 命令或反馈。",
          "",
          "| 运行 | Student → Teacher 命令位置 RMSE rad | 速度 RMSE rad/s |",
          "| --- | ---: | ---: |",
        ]
      )
      for label, run in group["runs"].items():
        values = run["nominal_gaps_matched_complete"]
        cells = [
          f"{values[key]['rmse']:.4f}" if values[key]["samples"] else "—"
          for key in E2_GAPS[:2]
        ]
        lines.append(f"| {label} | {' | '.join(cells)} |")
      lines.append("")
    for name, reasons in group["excluded_from_aggregate"].items():
      details = "、".join(f"{label}（{reason}）" for label, reason in reasons.items())
      lines.append(f"- `{name}` 未进入配对均值。{details}。")
    lines.append("")
  return "\n".join(lines)


def parse_run(value):
  label, delimiter, directory = value.partition("=")
  if (
    not delimiter
    or not label
    or not directory
    or not all(c.isalnum() or c in "-_." for c in label)
  ):
    raise argparse.ArgumentTypeError("Expected NAME=RESULT_DIRECTORY")
  return label, Path(directory)


def load_runs(items, allow_smoke):
  require(
    len({name for name, _ in items}) == len(items), "Evaluation names must be unique"
  )
  return {name: read_evaluation(path, allow_smoke) for name, path in items}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--run", type=parse_run, action="append", required=True, metavar="NAME=DIR"
  )
  parser.add_argument(
    "--e2",
    type=parse_run,
    action="append",
    metavar="NAME=DIR",
    help="Optional matching E2 diagnostic for each E3 run",
  )
  parser.add_argument("--allow-untrained-smoke", action="store_true")
  parser.add_argument(
    "--out", type=Path, help="New JSON file (defaults to standard output)"
  )
  parser.add_argument(
    "--markdown", type=Path, help="Optional new readable comparison file"
  )
  args = parser.parse_args()
  try:
    runs = load_runs(args.run, args.allow_untrained_smoke)
    report = {"primary": summarize_group(runs)}
    if args.e2:
      nominal = load_runs(args.e2, False)
      require(
        nominal.keys() == runs.keys(), "Matching E2 diagnostics must name each E3 run"
      )
      for label, physical in runs.items():
        diagnostic = nominal[label]
        require(
          physical.stage == "E3"
          and diagnostic.stage == "E2"
          and physical.assets == diagnostic.assets
          and physical.checkpoint == diagnostic.checkpoint
          and physical.episodes.keys() == diagnostic.episodes.keys(),
          f"{label}: E2 and E3 mode, checkpoint, assets or source IDs disagree",
        )
        for name, e3 in physical.episodes.items():
          e2 = diagnostic.episodes[name]
          require(
            all(e3[key] == e2[key] for key in ("input_sha256", "expected_ticks")),
            f"{name}: E2/E3 input hashes or expected lengths differ",
          )
          if (
            e3["waveform_evidence"] is not None and e2["waveform_evidence"] is not None
          ):
            require(
              e3["waveform_evidence"] == e2["waveform_evidence"],
              f"{name}: E2/E3 original target or initial feedback differs",
            )
      report["recorded_feedback_diagnostic"] = summarize_group(nominal)
    outputs = [path.resolve() for path in (args.out, args.markdown) if path]
    require(
      len(set(outputs)) == len(outputs) and not any(path.exists() for path in outputs),
      "Report outputs must be new, distinct files",
    )
    result = json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    text = markdown(report) if args.markdown else None
    for path, content in ((args.out, result), (args.markdown, text)):
      if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as out:
          out.write(content)
    if args.out is None:
      print(result, end="")
  except (KeyError, OSError, TypeError, ValueError) as error:
    parser.error(str(error))


if __name__ == "__main__":
  main()
