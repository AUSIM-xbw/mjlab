"""Bind the R3 experiment to the original physics, D6 and DAGR-02 inputs."""

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_collect import digest
from mz2603_collect_corrected_dagger import planned_sources
from mz2603_corrected_e3 import previous, read
from mz2603_iterative_data import bc_draw
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import check_file, inherited_bc
from mz2603_train_corrected_d6 import weight_fingerprint

from mjlab.tasks.mz2603_distillation.unified.export import STAT_KEYS, load_policy
from mjlab.tasks.mz2603_distillation.unified.ik_constraints import ExecutionMechanism
from mjlab.tasks.mz2603_distillation.unified.model import PARAMETER_COUNT
from mjlab.tasks.mz2603_distillation.unified.observation import OBS_DIM, TICKS_NS, N


def main():
  p = argparse.ArgumentParser(description=__doc__)
  for arg in ("study", "prior", "previous"):
    p.add_argument("--" + arg, type=Path, required=True)
  args = p.parse_args()
  out = args.study
  source = args.previous / "DAGR-02"
  anchor = read(Path("reports/mz2603_iterative_dagger/FROZEN_STUDY.json"))
  prev = read(source / "prepared/recipe.json")
  config = Path("configs/mz2603_d7_joint.yaml")
  profiles = Path("configs/mz2603_no_ik_gate.yaml")
  settings = yaml.safe_load(config.read_text())["training"]
  old = yaml.safe_load((source / "round.yaml").read_text())["training"]
  assert settings == old | {
    "group": "D7-NoIKGate-Joint",
    "maximum_initial_updates": 128,
  }
  r2 = ExecutionMechanism.load(profiles, "R2-0.5mrad")
  r3 = ExecutionMechanism.load(profiles, "R3-NoIKGate")
  assert (
    asdict(r2) == anchor["mechanism"] and r3.stopping_constraints and r3.raw_history
  )
  recipe, records, plan, _, _ = previous(args.prior)
  assert plan["assets"] == anchor["teacher"]
  assert recipe["fixed_validation"] == anchor["fixed_validation"]
  assert recipe["new_validation"] == anchor["new_validation"]
  parent = anchor["parent"]
  assert (
    parent["sha256"]
    == "6b5885e1435ca28bc31c8275b1716c807b26a710dccc5a2ff286f9a6eb9903e7"
  )
  model = load_policy(
    check_file(Path(parent["path"]), parent["sha256"]), test_only=False
  )
  assert weight_fingerprint(model) == anchor["parent_parameters_sha256"]
  assert (sum(p.numel() for p in model.parameters()), OBS_DIM, N, TICKS_NS) == (
    PARAMETER_COUNT,
    482,
    16,
    5000000,
  )
  weights = read(out / "weights.json") | {"J0-000000": records["J0-000000"]}
  for name, rec in weights.items():
    other = load_policy(check_file(Path(rec["path"]), rec["sha256"]), test_only=False)
    assert all(torch.equal(getattr(other, k), getattr(model, k)) for k in STAT_KEYS), (
      name
    )
  assets = read(out / "zero-base/protocol.json")["assets"]
  assert {Path(k).name: v for k, v in assets.items()} == {
    Path(k).name: v for k, v in anchor["physics_assets"].items()
  }
  for path, sha in assets.items():
    check_file(Path(path), sha)
  manifest = read(source / "capture/manifest.json")
  inputs = check_file(
    source / "stimuli/TRAIN_INPUTS.json",
    read(source / "ROUND_PLAN.json")["train_plan_sha256"],
  )
  candidates, _ = planned_sources(args.prior, inputs)
  assert [row["id"] for row in candidates[:24]] == [
    r["source"]["id"] for r in manifest["recordings"]
  ]
  _, bc, norm, old_plan = inherited_bc(args.prior, parent)
  assert digest(norm) == anchor["normalization_sha256"]
  windows, mask, idx = bc_draw(args.prior, old_plan, 128, 0)
  matching = check_file(source / "prepared/sample-plan.npz", prev["sample_plan_sha256"])
  with np.load(matching) as archive:
    for key, values in zip(
      ("bc_windows", "bc_mask", "bc_index"), (windows, mask, idx), strict=True
    ):
      np.testing.assert_array_equal(values, archive[key])
  ids = np.unique(idx[:, 1])
  held = set()
  train = {}
  for file in ("train_and_fixed_evaluation", "new_frozen"):
    for item in read(args.prior / "sources" / (file + ".json"))["episodes"]:
      hashes = {
        item["source_sha256"],
        *(part["sha256"] for part in item["source_parts"]),
      }
      if item["split"] == "train":
        train[item["source_sha256"]] = hashes
      else:
        held.update(hashes)
  for i in ids:
    row = bc["episodes"][i]
    assert not (train[row["source_sha256"]] & held)
    check_file(Path(row["arrays"]) / "index.json", row["array_index_sha256"])
  sha = digest(profiles)
  write_json(
    out / "FROZEN_STUDY.json",
    anchor
    | {
      "base": "ed427576bc0b503375b1275f806a1d4babb3db59",
      "branch": "experiment/unified-end-to-end-no-ik-gate-20261212",
      "started_at": datetime.fromtimestamp((out / "GOAL.md").stat().st_mtime)
      .astimezone()
      .isoformat(),
      "frozen_at": datetime.now().astimezone().isoformat(),
      "goal_sha256": digest(out / "GOAL.md"),
      "profiles_sha256": sha,
      "mechanism": asdict(r3),
      "physics_assets": assets,
      "protocol_sha256": digest(Path("reports/mz2603_no_ik_gate/PROTOCOL.md")),
      "shadow": asdict(r2),
      "training": settings,
      "dagr02_bc_plan_sha256": digest(matching),
      "bc_unique_recordings": len(ids),
      "bc_supervised_ticks": len(idx),
      "checked_train_source_candidates": len(candidates),
      "train_inputs_sha256": digest(inputs),
      "source_or_part_overlaps_held_out": 0,
      "optimizer_updates_at_freeze": 0,
      "optimizer_updates": 128,
      "teacher_execution": False,
    },
  )
  write_json(
    out / "PARENT_FREEZE.json",
    {
      "parent": "D6-000128",
      "parent_sha256": parent["sha256"],
      "mechanism": r3.name,
      "executor_sha256": next(
        v for k, v in assets.items() if k.endswith("executor.so")
      ),
      "profiles_sha256": sha,
      "freeze_passed": True,
      "protocol_sha256": digest(out / "FROZEN_STUDY.json"),
      "scope": "Frozen D6 winner under the R3 simulation profile",
    },
  )
  print(
    "D6, R2 physics, Train isolation, 24 matched sources and BC replay verified",
    len(ids),
    len(idx),
  )


if __name__ == "__main__":
  main()
