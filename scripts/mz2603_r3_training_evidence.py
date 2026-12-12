"""Verify the D7 replay match, label use and realized optimizer milestones."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import check_file
from mz2603_r3_compare import HIST, PARENT, STEPS, health_ok

from mjlab.tasks.mz2603_distillation.unified.ik_constraints import IKDecision
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES


def check(study, previous):
  frozen = read(study / "FROZEN_STUDY.json")
  prepared = study / "prepared"
  capture = read(study / "DAGGER_CAPTURE_AUDIT.json")
  old = check_file(
    previous / "DAGR-02/prepared/sample-plan.npz", frozen["dagr02_bc_plan_sha256"]
  )
  recipe = read(prepared / "recipe.json")
  preflight = read(
    check_file(
      prepared / "GRADIENT_PREFLIGHT.json", recipe["gradient_preflight_sha256"]
    )
  )
  assert preflight["optimizer_updates"] == 0
  assert (
    preflight["parent_parameter_fingerprint_before_and_after"]
    == frozen["parent_parameters_sha256"]
  )
  assert recipe["settings"] == frozen["training"]
  assert recipe["checkpoint"]["sha256"] == frozen["parent"]["sha256"]
  assert recipe["mechanism"] == "R3-NoIKGate" and recipe["settings"]["updates"] == 128
  assert recipe["normalization_sha256"] == frozen["normalization_sha256"]
  assert preflight["paths"]["raw_ik_action_local_gradient_norm"] > 0
  assert preflight["paths"]["raw_ik_limit_kinematic_gradient_norm"] > 0
  assert preflight["paths"]["masked_dagger_reference_gradient_norm"] == 0
  assert (
    capture["teacher_recovery_ticks"] == capture["test_or_validation_supervision"] == 0
  )
  assert 10 <= capture["effective_minutes"] <= 20
  sources = read(check_file(Path(recipe["capture"]), recipe["capture_sha256"]))
  assert (
    len(sources["captures"]) == 1
    and sources["captures"][0]["sha256"] == capture["capture_sha256"]
  )
  assert all(
    r["raw_history"] and r["source"]["split"] == "train" for r in sources["recordings"]
  )
  runtime = read(study / "RUNTIME_COMPARISON.json")["before_D7"]
  assert set(runtime) == set(HIST)
  assert all(
    health_ok(row[c]["R3"])
    for row in runtime.values()
    for c in ("diagnostic", "sentinel")
  )
  with (
    np.load(old) as a,
    np.load(
      check_file(prepared / "sample-plan.npz", recipe["sample_plan_sha256"])
    ) as b,
  ):
    for k in ("bc_windows", "bc_mask", "bc_index", "dagger_offsets"):
      np.testing.assert_array_equal(a[k], b[k])
    ids = b["dagger_recording_id"]
    ticks = b["dagger_tick"]
    n = len(ids)
    assert n == len(set(zip(ids.tolist(), ticks.tolist(), strict=True)))
    assert len(b["bc_index"]) == frozen["bc_supervised_ticks"]
    assert abs(n / (n + len(b["bc_index"])) - 0.05) < 1e-5
    illegal = np.zeros(n, bool)
    rejected = np.zeros(n, bool)
    for ident in np.unique(ids):
      rows = ids == ident
      with np.load(study / f"shadow/train/{ident}.npz") as s:
        i = ticks[rows]
        illegal[rows] = s["event"][i] & (s["signed_overrun_rad"][i] != 0).any(1)
        rejected[rows] = s["shadow_r2_reason"][i] > 2

    def array(key):
      path = prepared / "fixed-observation" / (key + ".npy")
      return np.load(check_file(path, recipe["dagger_files"][key]), mmap_mode="r")[
        b["dagger_rows"]
      ]

    assert array("eligible").all() and array("student_owned").all()
    obs = array("observation")
    assert np.isfinite(obs).all()
    targets = obs[:, SLICES["targets"]][:, -2:].astype(bool)
    masks = {
      k: array(k)
      for k in (
        "action_mask",
        "ik_mask",
        "elbow_mask",
        "validity_mask",
        "reference_valid",
      )
    }
    assert not masks["validity_mask"].any() and not masks["reference_valid"].any()
    masks["ik_limit"] = np.column_stack(
      [targets.any(1), targets.any(1), np.repeat(targets, 7, axis=1)]
    )
    coverage = {}
    for label, use in (
      ("all", np.ones(n, bool)),
      ("raw_illegal", illegal),
      ("shadow_reject", rejected),
    ):
      coverage[label] = {
        "rows": int(use.sum()),
        "label_elements": {k: int(x[use].sum()) for k, x in masks.items()},
      }
    result = {
      "DAGR02_bc_windows_mask_indices_and_dagger_offsets_equal": True,
      "parent_unchanged": True,
      "D7_recipe_sha256": digest(prepared / "recipe.json"),
      "candidate_plan_sha256": recipe["sample_plan_sha256"],
      "legacy_sample_plan_sha256": digest(old),
      "coverage": coverage,
      "bc_samples": len(b["bc_index"]),
      "dagger_samples": n,
      "dagger_recordings": len(np.unique(ids)),
      "fraction": n / (n + len(b["bc_index"])),
      "target_events": int(targets.any(1).sum()),
      "teacher_recovery_ticks": 0,
    }
  return result


def verify_run(study, match):
  audit = read(study / "audit/TRAINING_AUDIT.json")
  assert audit["status"] == "complete" and audit["planned_updates"] == 128
  lines = (study / "run/training_metrics.jsonl").read_text().splitlines()
  entries = [json.loads(x) for x in lines]
  assert [x["update"] for x in entries] == list(range(1, 129))
  losses = [x["losses"] for x in entries]
  codes = Counter()
  for x in losses:
    codes.update(x["dagger_projection_decisions"])
  assert codes == Counter(
    {
      str(int(IKDecision.RAW_EVENT)): match["target_events"],
      str(int(IKDecision.NO_EVENT)): match["dagger_samples"] - match["target_events"],
    }
  )
  assert (
    sum(x["ik_limit_axes"]["dagger"] for x in losses)
    == match["coverage"]["all"]["label_elements"]["ik_limit"]
  )
  assert sum(x["dagger_admitted"] for x in losses) == match["target_events"]
  assert sum(x["dagger_samples"] for x in losses) == match["dagger_samples"]
  assert sum(x["bc_samples"] for x in losses) == match["bc_samples"]
  for name in ("ref_q", "ref_v", "validity"):
    assert all(x["dagger"][name] == 0 for x in losses)
  windows = []
  for step in STEPS:
    sub = losses[step - 32 : step]
    windows.append(
      {
        "through": step,
        "mean_ik_limit": float(np.mean([x["ik_limit"] for x in sub])),
        "mean_loss_terms": {
          kind: {k: float(np.mean([x[kind][k] for x in sub])) for k in sub[0][kind]}
          for kind in ("bc", "dagger")
        },
      }
    )
  weights = {PARENT: read(study / "weights.json")[PARENT]}
  for x in audit["checkpoints"].values():
    check_file(Path(x["path"]), x["sha256"])
    weights[f"D7-{x['step']:06d}"] = x
  assert set(weights) == {PARENT, *(f"D7-{n:06d}" for n in STEPS)}
  write_json(study / "d7.json", weights)
  write_json(
    study / "TRAINING_AUDIT.json",
    audit
    | {
      "r3_replay": match,
      "dagger_codes": dict(codes),
      "loss_windows": windows,
      "interpretation": "R3 counts inserted finite events as admitted. 7=raw event, 0=no event. No hard projection. DAgger reference and validity gradients are masked.",
    },
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("phase", choices=["preflight", "final"])
  parser.add_argument("--study", type=Path, required=True)
  parser.add_argument("--previous", type=Path, required=True)
  args = parser.parse_args()
  result = check(args.study, args.previous)
  path = args.study / "REPLAY_CHECK.json"
  if args.phase == "preflight":
    if (args.study / "run").exists():
      raise ValueError("The frozen preflight must precede the optimizer")
    write_json(path, result)
  else:
    assert read(path) == result
    verify_run(args.study, result)
  print(args.phase, result)
