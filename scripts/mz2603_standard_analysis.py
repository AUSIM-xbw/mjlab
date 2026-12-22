"""Rescore from immutable inputs and complete or partial independent waveforms."""

import csv
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from mz2603_standard_replay import frozen
from mz2603_standard_report import aggregate, curves, report

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop.commands import checked
from mjlab.tasks.mz2603_teleop.standard_motion.audit import (
  diagnostics,
  prefix,
  status_intervals,
)
from mjlab.tasks.mz2603_teleop.standard_motion.benchmark import SIDES, evaluate, pairs
from mjlab.tasks.mz2603_teleop.standard_motion.cases import controller_names
from mjlab.tasks.mz2603_teleop.standard_motion.inputs import load_synthetic
from mjlab.tasks.mz2603_teleop.standard_motion.metrics import MS, runs


def csv_file(path, rows):
  names = dict.fromkeys(k for row in rows for k in row)

  def value(x):
    if isinstance(x, (float, np.floating)):
      if not np.isfinite(x):
        raise ValueError(f"Invalid value for {path}")
      return f"{x:.10g}"
    return x if x is not None else ""

  with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(names), lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: value(v) for k, v in row.items()} for row in rows)


def collect(root, spec, manifest, cfg, rule, matrix):
  ep = load_synthetic(root / spec["input"])
  group = {}
  for tag in controller_names(manifest):
    path = root / "waves" / tag / (spec["id"] + ".npz")
    key = dict(scenario=spec["scenario"], case=spec["id"], controller=tag)
    info: dict = dict(
      key, expected=1, expected_steps=spec["ticks"], input_sha256=spec["input_sha256"]
    )
    matrix.append(info)
    if not path.with_suffix(".json").is_file():
      info.update(status="blocked", reason="missing wave")
      continue
    meta = read(path.with_suffix(".json"))
    if (
      meta["input_sha256"] != spec["input_sha256"]
      or meta["model_sha256"] != manifest["controllers"]["models"][tag]
      or meta["model"] != tag
      or meta["id"] != spec["id"]
    ):
      raise ValueError(f"Input or model mismatch {key}")
    with np.load(checked(path, meta["sha256"])) as data:
      wave = prefix(dict(data))
    n = len(wave["receipt"])
    complete = meta["complete"] and n == spec["ticks"] and not wave["failed"].any()
    info.update(
      status="completed" if complete else "failed",
      reason=meta["failure"],
      measured_steps=n,
      raw_path=str(path.relative_to(root)),
      raw_sha256=meta["sha256"],
    )
    if not n:
      info["reason"] = meta["failure"] or "no finite transitions"
      continue
    if tag in manifest.get("reference_P1", []):
      from a2.historical import original

      old_rule, _ = original()
      record = diagnostics(ep, wave, old_rule, read(manifest["parent_manifest"]), cfg)
    else:
      record = diagnostics(ep, wave, rule, manifest, cfg)
    record["complete"] = complete
    info.update(record["info"])
    if info["first_feedback_sha256"] != meta["first_feedback_sha256"]:
      raise ValueError("Initial feedback digest changed")
    np.testing.assert_allclose(
      wave["body_state"][0, :38], np.r_[ep.q0, ep.v0], atol=1e-6
    )
    np.testing.assert_allclose(
      spec["initial_error_mm"],
      [info["initial_left_mm"], info["initial_right_mm"]],
      atol=0.01,
    )
    if complete and (
      info["nominal_history_max"] > 1e-6
      or info["packets"] != spec["samples"]
      or info["roll_abs_rad"] > 1e-6
    ):
      raise ValueError(f"History, input delivery or roll mismatch: {key}")
    if complete:
      ref = record["score"]["ref"]
      if not np.all(ref[: spec["samples"] - 1, :, [7, 11]] == 1) or not np.all(
        ref[spec["samples"] - 1 :, :, [7, 11]] == 0
      ):
        raise ValueError("Unexpected reward coverage")
    group[tag] = record
  if len({r["info"]["first_feedback_sha256"] for r in group.values()}) > 1:
    raise ValueError("Different initial feedback")
  return ep, group


def compare_control(summaries, bench):
  controls = {
    (r["controller"], r["group"]): r for r in bench if r["window"] == "control"
  }
  for row in summaries:
    if not row["complete"] or row["scenario"] not in ("S06", "S07"):
      continue
    held = SIDES[int(row["case"].endswith("_L"))]
    ref = controls.get((row["controller"], held))
    row["held_hand"] = held
    if ref:
      for key in ("jitter_mm", "bias_mm", "max_error_mm"):
        row["static_" + key] = ref[key]
        current = row["held_max_mm" if key == "max_error_mm" else "held_" + key]
        row["extra_" + key] = current - ref[key]
    else:
      row["control_note"] = "No matching static control in subset"


def analyze(root, out, stage):
  manifest = frozen(root)
  out = Path(out)
  out.mkdir(parents=True, exist_ok=True)
  cfg = read(root / "thresholds.json")
  for name in ("manifest.json", "manifest.sha256", "thresholds.json", "b0_recipe.json"):
    shutil.copyfile(root / name, out / name)
  rule = DetachmentRule.from_config()
  bench, terms, events, comparisons, summaries, matrix, coverage = (
    [],
    [],
    [],
    [],
    [],
    [],
    [],
  )
  figures = []
  for spec in manifest["cases"]:
    print("Score", spec["id"], flush=True)
    ep, group = collect(root, spec, manifest, cfg, rule, matrix)
    m = spec["samples"] - 1
    base = dict(scenario=spec["scenario"], case=spec["id"])

    def intersection(field, spec=spec, group=group):
      mask = np.ones(spec["ticks"], bool)
      if len(group) != 3:
        return ~mask
      for record in group.values():
        x = record[field]
        mask[: len(x)] &= x
        mask[len(x) :] = False
      return mask

    common = intersection("safe")
    trusted = intersection("trusted") & common
    for field, mask in (("valid", common), ("trusted", trusted)):
      for i, j in runs(mask[:m]):
        coverage.append(
          dict(
            base,
            subset=field,
            start_ms=i * MS,
            end_ms=j * MS,
            n=j - i,
            total=m,
            fraction=float(mask[:m].mean()),
          )
        )
      if not mask[:m].any():
        coverage.append(dict(base, subset=field, n=0, total=m, fraction=0))
    rows = []
    for tag in controller_names(manifest):
      record = group.get(tag)
      if record is None:
        rows.append(
          dict(
            base,
            controller=tag,
            window=cfg["primary_window"][spec["scenario"]],
            complete=False,
            failed=True,
          )
        )
        continue
      events.extend(
        status_intervals(record, dict(base, controller=tag, source_ticks=m))
      )
      data, reward, marks, row = evaluate(
        spec, cfg, tag, record, ep.poses, common, trusted
      )
      bench.extend(data)
      terms.extend(reward)
      events.extend(marks)
      rows.append(row)
    if stage in ("all", "report"):
      figure = curves(
        spec, ep, group, events, out, csv_file, single=len(manifest["cases"]) == 1
      )
      if figure:
        figures.append(figure)
    comparisons.extend(pairs(rows, cfg))
    summaries.extend(rows)
  compare_control(summaries, bench)
  summary = list(aggregate(summaries))
  csv_file(out / "summary.csv", summary)
  for item, row in zip(matrix, summaries, strict=True):
    item["task_outcome"] = "failed" if row["failed"] else "completed"
    if row["failed"] and item["status"] == "completed":
      item["reason"] = (
        "no target admitted" if not row.get("admitted") else "not settled"
      )
  for filename, table in (
    ("benchmark", bench),
    ("events", events),
    ("reward_terms", terms),
    ("pairwise", comparisons),
    ("cases", summaries),
    ("matrix", matrix),
    ("common", coverage),
  ):
    csv_file(out / (filename + ".csv"), table)
  inventory = []
  for folder in ("inputs", "waves", "logs", "smoke"):
    for f in sorted((root / folder).rglob("*")):
      if f.is_file() and (
        folder != "logs" or f.name in ("generate.log", "smoke.log", "replay.log")
      ):
        inventory.append(
          dict(path=str(f.relative_to(root)), sha256=sha(f), bytes=f.stat().st_size)
        )
  csv_file(out / "raw_index.csv", inventory)
  counts = Counter(item["status"] for item in matrix)
  proof = read(root / "waves/policy_frozen.json")
  if proof["before"] != proof["after"] or proof["after"]["updates"]:
    raise ValueError("Weights changed")
  totals = dict(
    expected=manifest["expected"],
    **{k: counts[k] for k in ("completed", "failed", "blocked")},
    task_failures=sum(bool(row["failed"]) for row in summaries),
    steps=sum(x.get("measured_steps", 0) for x in matrix),
    max_residual_including_tail=max(
      (r.get("max_b0_residual", 0.0) for r in matrix), default=None
    ),
    max_residual=max((item["residual_max"] for item in terms), default=None),
    comparisons=dict(Counter(row["verdict"] for row in comparisons)),
    policy_frozen=proof,
    manifest_sha256=sha(root / "manifest.json"),
  )
  dump(out / "verification.json", totals)
  print(totals, flush=True)
  if stage in ("all", "report"):
    report(out, totals, summary, figures, comparisons)
