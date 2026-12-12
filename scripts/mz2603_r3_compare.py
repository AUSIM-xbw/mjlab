"""Predeclared D7 screening and paired physical comparisons on Validation."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_r3_score import HANDS, summary

PARENT = "D6-000128"
HIST = {
  "J0-000000": "zero-base",
  PARENT: "zero-base",
  "D6-000256": "zero-base",
  "DAGR-01-000064": "zero-first",
  "DAGR-01-000128": "zero-first",
  "DAGR-02-000128": "zero-later",
  "DAGR-03-000128": "zero-later",
}
STEPS = (32, 64, 96, 128)


def compare(a, b):
  if len(a) != len(b):
    raise ValueError("Cannot compare unequal cohorts")
  for x, y in zip(a, b, strict=True):
    if x["id"] != y["id"] or x["input_sha256"] != y["input_sha256"]:
      raise ValueError("Stimulus or ordering changed")
  rng = np.random.default_rng(26031212)
  picks = rng.integers(len(a), size=(10000, len(a)))
  output = {}
  for key in ("position_mm", "orientation_deg"):
    totals = []
    counts = []
    for hand in HANDS:

      def points(group, key=key, hand=hand):
        v = [row["hands"][hand]["source_clock"][key] for row in group]
        return np.array([z["sum"] for z in v]), np.array([z["n"] for z in v])

      total, n = points(a)
      reference, m = points(b)
      np.testing.assert_array_equal(n, m)
      counts.append(n)
      totals.append(total - reference)
    diff = np.array(totals)
    samples = np.array(counts)
    bootstrap = (diff[:, picks].sum(-1) / samples[:, picks].sum(-1)).mean(0)
    deltas = (diff / samples).mean(0)
    output[key] = {
      "delta": float((diff.sum(1) / samples.sum(1)).mean()),
      "recording_paired_ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
      "improved_recordings": int((deltas < 0).sum()),
      "deltas_by_id": {
        str(row["id"]): float(v) for row, v in zip(a, deltas, strict=True)
      },
    }
  return output


def data(study, keys, ids):
  if isinstance(keys, str):
    keys = [keys]
  frames = {}
  for key in keys:
    obj = read(study / "scored" / (key + ".json"))
    for row in obj["records"]:
      if row["id"] in frames:
        raise ValueError(f"Repeated episode at {key}")
      frames[row["id"]] = row
  return [frames[i] for i in ids]


def health_ok(report):
  return report["completed"] == len(report["ids"]) and all(
    report["counts"][key] == 0
    for key in (
      "detached_axis_ticks",
      "nominal_gt1mrad_ticks",
      "physical_gt1mrad_ticks",
      "a_limit_exceeded_ticks",
      "v_limit_exceeded_ticks",
    )
  )


def primary(report):
  return report["endpoint"]["source_clock"]["position_mm"]


def zero(study, frozen):
  out = {}
  for name, base in HIST.items():
    r2 = "baseline-fixed" if name == PARENT else "r2-" + name
    paths = [r2, "r2-sentinel"] if name == "D6-000256" else [r2]
    r3 = base + "-" + name
    assert all(
      read(study / "scored" / (key + ".json"))["checkpoint_sha256"]
      == read(study / "scored" / (r3 + ".json"))["checkpoint_sha256"]
      for key in paths
    )
    models = {}
    for cohort in ("diagnostic", "sentinel"):
      a, b = [data(study, key, frozen[cohort]) for key in (r3, paths)]
      models[cohort] = {"R2": summary(b), "R3": summary(a), "runtime": compare(a, b)}
    out[name] = models
    print(
      name,
      *[
        round(primary(models[cohort][mode]), 4)
        for cohort in ("diagnostic", "sentinel")
        for mode in ("R2", "R3")
      ],
    )
  write_json(
    study / "RUNTIME_COMPARISON.json",
    {"before_D7": out, "optimizer_updates": 0, "test_episodes": 0},
  )


def sweep(study, frozen):
  candidates: dict[str, dict] = {}
  for step in STEPS:
    name = f"D7-{step:06d}"
    group = "early" if step <= 64 else "late"
    key = group + "-" + name
    row: dict = {"step": step, "source": key}
    for cohort in ("diagnostic", "sentinel"):
      ids = frozen[cohort]
      a = data(study, key, ids)
      b = data(study, "zero-base-" + PARENT, ids)
      row[cohort] = summary(a)
      row[cohort + "_training"] = compare(a, b)
    row["physical_pass"] = all(health_ok(row[k]) for k in ("diagnostic", "sentinel"))
    row["checkpoint"] = read(study / "d7.json")[name]
    assert (
      row["checkpoint"]["sha256"]
      == read(study / "scored" / (key + ".json"))["checkpoint_sha256"]
    )
    candidates[name] = row

  def key_fn(name):
    row = candidates[name]
    return (
      not row["physical_pass"],
      -row["diagnostic"]["completed"] - row["sentinel"]["completed"],
      primary(row["diagnostic"]),
      primary(row["sentinel"]),
      row["step"],
    )

  ranking = sorted(candidates, key=key_fn)
  decision = study / "CHECKPOINT_SWEEP.json"
  result = {
    "selected_D7": ranking[0],
    "ranking": ranking,
    "candidates": candidates,
    "protocol_sha256": frozen["protocol_sha256"],
    "selection_scope": "8 diagnostic recordings, 0726 scored separately",
    "test_episodes": 0,
  }
  if decision.exists():
    saved = read(decision)
    saved.pop("selected_at")
    assert result == saved
  else:
    if any(
      (study / path).exists()
      for path in ("complete-fixed", "complete-new", "compatibility")
    ):
      raise ValueError("Full assessment must follow frozen D7 selection")
    write_json(
      decision, result | {"selected_at": datetime.now().astimezone().isoformat()}
    )
  for name in ranking:
    row = candidates[name]
    print(
      name, row["physical_pass"], primary(row["diagnostic"]), primary(row["sentinel"])
    )


def conclude(study, frozen):
  sweep(study, frozen)
  picked = read(study / "CHECKPOINT_SWEEP.json")
  name = picked["selected_D7"]
  results = {}
  for cohort in ("fixed", "new"):
    ids = [x["id"] for x in frozen[cohort + "_validation"]]
    keys = {
      "Teacher": "teacher-baseline-" + cohort,
      "D6_R2": "baseline-" + cohort,
      "D6_R3": "complete-" + cohort + "-" + PARENT,
      "D7_R3": "complete-" + cohort + "-" + name,
    }
    measurements = {label: data(study, key, ids) for label, key in keys.items()}
    assert len(ids) == (31 if cohort == "fixed" else 29)
    scores = {model: summary(rows) for model, rows in measurements.items()}
    comparisons = {
      k: compare(measurements[a], measurements[b])
      for k, a, b in (
        ("runtime", "D6_R3", "D6_R2"),
        ("training", "D7_R3", "D6_R3"),
        ("combined", "D7_R3", "D6_R2"),
        ("D6_teacher_gap", "D6_R3", "Teacher"),
        ("D7_teacher_gap", "D7_R3", "Teacher"),
      )
    }
    results[cohort] = {
      "scores": scores,
      "paired": comparisons,
      "numerical_health": {key: health_ok(s) for key, s in scores.items()},
    }
    print(cohort, {k: primary(v) for k, v in scores.items()})
  compat = {}
  for cohort in ("diagnostic", "sentinel"):
    r2 = data(study, "compatibility-" + name, frozen[cohort])
    r3 = data(study, picked["candidates"][name]["source"], frozen[cohort])
    compat[cohort] = {"R2": summary(r2), "R3_minus_R2": compare(r3, r2)}
  write_json(
    study / "FULL_EVALUATION.json",
    {
      "D7": name,
      "cohorts": results,
      "D7_R2_diagnostic": compat,
      "selection_sha256": digest(study / "CHECKPOINT_SWEEP.json"),
      "test_episodes": 0,
    },
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("phase", choices=["zero", "sweep", "conclude"])
  p.add_argument("--study", required=True, type=Path)
  args = p.parse_args()
  frozen = read(args.study / "FROZEN_STUDY.json")
  {"zero": zero, "sweep": sweep, "conclude": conclude}[args.phase](args.study, frozen)


if __name__ == "__main__":
  main()
