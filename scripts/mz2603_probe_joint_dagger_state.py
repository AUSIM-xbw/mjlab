"""Probe q/v response at verified same-visited Student states."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mz2603_cache_unified_response import response
from mz2603_collect import ASSET_URDF, digest
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG

from mjlab.tasks.mz2603_distillation.diagnostic_native import NativeMpcProbe
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import (
  archive,
  counterfactual_targets,
  verify_trajectory_clocks,
)
from mjlab.tasks.mz2603_distillation.unified.observation import N


def collect(args):
  manifest = json.loads(args.capture.read_bytes())
  (entry,) = [row for row in manifest["episodes"] if row["source_id"] == args.id]
  content = {}
  for name, file in entry["files"].items():
    source = args.capture.parent / file["path"]
    if digest(source) != file["sha256"]:
      raise ValueError("Probe input differs from the captured parameter-free rollout")
    content[name] = archive(source)
  student, teacher = content["student_execution"], content["teacher_counterfactual"]
  verify_trajectory_clocks(student, teacher)
  labels = counterfactual_targets(
    student, teacher, content.get("teacher_ik_events", {}), verify_ik=True
  )
  if manifest["split"] != "train" or manifest["native_provenance"]["sha256"].get(
    args.native.name
  ) != digest(args.native):
    raise ValueError(
      "This probe requires the frozen Train rollout and exact Teacher library"
    )
  safe = labels["action_mask"].all(-1) & labels["reference_valid"].all((1, 2))
  indices = np.flatnonzero(safe)
  if not len(indices):
    raise ValueError(
      "A probe requires a complete tracking reference at the actual visit"
    )
  chosen = [
    int(group[0]) for group in np.array_split(indices, min(args.states, len(indices)))
  ]
  fields = {
    "start_ns": "teacher_integration_start_ns",
    "period_ns": "teacher_integration_period_ns",
    "previous_acceleration": "teacher_previous_applied_a",
    "position_start": "teacher_nominal_start_q",
    "velocity_start": "teacher_nominal_start_v",
    "reference_stamp_ns": "teacher_reference_stamp_ns",
    "reference_count": "teacher_reference_count",
    "reference_position": "teacher_raw_reference_q",
    "reference_velocity": "teacher_raw_reference_v",
  }
  rows = []
  with NativeMpcProbe(args.native, CONFIG / "controller.yaml", ASSET_URDF) as probe:
    for index in chosen:
      tick = SimpleNamespace(
        **{key: teacher[name][index] for key, name in fields.items()}
      )
      base = probe.solve(tick)
      recorded = teacher["teacher_counterfactual_a"][index]
      for column in range(2 * N):
        delta = args.q_delta if column < N else args.v_delta
        rows.append(
          {"tick_index": index, "decision_ns": int(student["decision_ns"][index])}
          | response(probe, tick, base, recorded, column, delta, args)
        )
  args.out.mkdir(parents=True, exist_ok=False)
  payload = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
  raw = args.out / "raw_probe.npz"
  np.savez_compressed(raw, **payload)
  write_json(
    args.out / "manifest.json",
    {
      "eligible_for_current_study_optimization": False,
      "capture_sha256": digest(args.capture),
      "native_sha256": digest(args.native),
      "source_id": args.id,
      "input_sha256": entry["input_sha256"],
      "recorded_visit_ticks": chosen,
      "vectors": len(rows),
      "valid_vectors": int(payload["train_mask"].any(-1).sum()),
      "capped_or_nonsmooth_channels_excluded_by_native_response_gate": True,
      "raw_sha256": digest(raw),
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for flag in ("capture", "native", "out"):
    parser.add_argument(f"--{flag}", type=Path, required=True)
  parser.add_argument("--id", type=int, required=True)
  parser.add_argument("--states", type=int, default=8)
  parser.add_argument("--q-delta", type=float, default=1e-3)
  parser.add_argument("--v-delta", type=float, default=1e-2)
  parser.add_argument("--cold-warm-tolerance-rad-s2", type=float, default=0.02)
  parser.add_argument("--slope-atol", type=float, default=0.02)
  parser.add_argument("--slope-rtol", type=float, default=0.15)
  args = parser.parse_args()
  if args.states < 1 or min(args.q_delta, args.v_delta) <= 0:
    parser.error("Require positive state count and representable perturbation scales")
  collect(args)


if __name__ == "__main__":
  main()
