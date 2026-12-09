"""Build a chronological IK gate-feasibility plan from audited Train recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_collect_unified_dagger import confirmed_manifest
from mz2603_train_unified_dagger import gate_reports

from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import (
  IK_FRAMES,
  SLICES,
  TICKS_NS,
)
from mjlab.tasks.mz2603_distillation.unified.runtime import GAP_NS, candidate_admissible


def gate(policy, q, elbow, previous, dt, initializing):
  q, elbow, previous, dt, initializing = map(
    torch.from_numpy, (q, elbow, previous, dt, initializing)
  )
  bounds = policy.q_min, policy.q_max, policy.v_max
  return candidate_admissible(
    q, elbow, previous, *bounds, dt, initializing=initializing
  ).numpy()


def event_edges(event, fresh, reseed, stamp, arrival, valid):
  rows = np.flatnonzero(event)
  left, right = rows[:-1], rows[1:]
  elapsed, received = stamp[right] - stamp[left], arrival[right] - arrival[left]
  epoch = reseed.cumsum()
  eligible = fresh & valid
  keep = (
    eligible[left]
    & eligible[right]
    & (elapsed > 0)
    & (elapsed <= GAP_NS)
    & (received >= 0)
    & (received <= GAP_NS)
    & (epoch[left] == epoch[right])
  )
  return left, right, (elapsed * 1e-9).astype(np.float32), keep


def seedable_chains(left, right, edge, feasible, excluded):
  starts = np.full(len(feasible), -1, dtype=np.int64)
  chains = []
  indices = np.flatnonzero(edge)
  for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
    if not len(run):
      continue
    seeds = np.maximum.accumulate(np.where(feasible[left[run]], left[run], -1))
    eligible = seeds >= 0
    if not eligible.any():
      continue
    following = right[run[eligible]]
    starts[following] = seeds[eligible]
    chains.append(
      {
        "event_rows": [int(seeds[eligible][0]), *following.tolist()],
        "excluded_witness_rows": following[excluded[following]].tolist(),
      }
    )
  return chains, starts


def plan_capture(root, source, policy):
  files = {key: root / row["path"] for key, row in source["files"].items()}
  with (
    np.load(files["student_execution"], allow_pickle=False) as actor,
    np.load(files["teacher_counterfactual"], allow_pickle=False) as teacher,
  ):
    obs = actor["observation_482"]
    previous = obs[:, SLICES["ik_q"]].reshape(len(obs), IK_FRAMES, -1)[:, -1]
    dt = obs[:, SLICES["ik_dt"]][:, 0]
    initial = obs[:, SLICES["initializing"]].astype(bool)
    ik_mask, elbow_mask = teacher["teacher_ik_mask"], teacher["teacher_elbow_mask"]
    q = np.where(ik_mask, teacher["teacher_ik_q"], previous)
    elbow = np.where(elbow_mask, teacher["teacher_ik_elbow"], obs[:, SLICES["elbow"]])
    feasible = gate(policy, q, elbow, previous, dt, initial)
    target, stamp, arrival = map(
      actor.__getitem__, ("target_index", "target_stamp_ns", "target_available_ns")
    )
    event, fresh = target >= 0, actor["feedback_fresh"]
    rejected = event & fresh & ~actor["ik_admitted"] & ik_mask.any(1)
    unusable = rejected & ~feasible
    if int((rejected & feasible).sum()) != source["eligible_rows"]:
      raise ValueError(f"Archived rejection audit differs for Train {source['id']}")
    legal = gate(policy, q, elbow, q, dt, initial)
    left, right, interval, valid = event_edges(
      event,
      fresh,
      actor["reseed"],
      stamp,
      arrival,
      ik_mask.all(1) & elbow_mask.all(1) & legal,
    )
    edge = valid & gate(
      policy, q[right], elbow[right], q[left], interval, np.zeros_like(interval, bool)
    )
    chains, seeds = seedable_chains(left, right, edge, feasible, unusable)
    witnesses = np.flatnonzero(unusable & (seeds >= 0))
    return source | {
      "events": np.column_stack(
        (np.flatnonzero(event), target[event], stamp[event], arrival[event])
      ).tolist(),
      "eligible_single_event_rows": np.flatnonzero(rejected & feasible).tolist(),
      "excluded_rows": np.flatnonzero(unusable).tolist(),
      "excluded_continuity_only_count": int((unusable & legal).sum()),
      "consecutive_teacher_edges": np.column_stack((left[edge], right[edge])).tolist(),
      "seedable_chains": chains,
      "witness_rows": np.column_stack((witnesses, seeds[witnesses])).tolist(),
      "excluded_witnesses_within_ticks": {
        str(n): int(((witnesses - seeds[witnesses] + 1) <= n).sum())
        for n in (4, 8, 16, 32, 64, 128, 256)
      },
    }


def plan_rehearsal(source, policy):
  with np.load(source["pack"], allow_pickle=False) as pack:
    valid = pack["ik_mask"].all(1) & pack["elbow_mask"].all(1)
    left, right, interval, keep = event_edges(
      pack["event_present"],
      pack["feedback_fresh"],
      pack["reseed"],
      pack["source_ns"],
      pack["target_arrival_ns"],
      valid,
    )
    q, elbow = pack["ik_q"], pack["ik_elbow"]
    keep &= gate(
      policy, q[right], elbow[right], q[left], interval, np.zeros_like(interval, bool)
    )
    return source | {
      "consecutive_teacher_edges": np.column_stack((left[keep], right[keep])).tolist()
    }


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  for name in "audit capture checkpoint frozen selection genuine out".split():
    cli.add_argument(f"--{name}", type=Path, required=True)
  cli.add_argument("--audit-sha256", required=True)
  cli.set_defaults(
    optimize=False,
    recovery=None,
    source_kind="dagger",
    kinematic_rejections=True,
    student_tracking_only=False,
  )
  args = cli.parse_args()
  prior = confirmed_manifest(args.audit, args.audit_sha256)
  provenance = prior["provenance"]
  args.capture_sha256 = provenance["dagger_manifest_sha256"]
  args.frozen_sha256 = provenance["frozen_sources_sha256"]
  args.selection_sha256 = provenance["prepared_selection_sha256"]
  args.genuine_sha256 = provenance["genuine_manifest_sha256"]
  args.rehearsal_ids = [row["id"] for row in prior["rehearsal_sources"]]
  current, _, _ = gate_reports(args)
  if not current["optimization_permitted_by_capture"] or current != prior:
    raise ValueError("The complete Train capture and rehearsal audit did not reproduce")
  policy = load_policy(args.checkpoint, "cpu")
  captures = [
    plan_capture(args.capture.parent, row, policy) for row in current["dagger_sources"]
  ]
  rehearsal = [plan_rehearsal(row, policy) for row in current["rehearsal_sources"]]
  summary = {
    "capture_sources": len(captures),
    "rehearsal_sources": len(rehearsal),
    "seedable_chains": sum(len(row["seedable_chains"]) for row in captures),
    "continuity_only_excluded_rows": sum(
      row["excluded_continuity_only_count"] for row in captures
    ),
    "excluded_rows_reachable_by_chain": sum(
      len(row["witness_rows"]) for row in captures
    ),
  }
  payload = {
    "schema": "mz2603_train_kinematic_temporal_plan_v1",
    "split": "train",
    "optimizer_updates": 0,
    "audit": {"path": str(args.audit), "sha256": digest(args.audit)},
    "provenance": provenance,
    "control_period_ns": TICKS_NS,
    "event_columns": [
      "original_decision_row",
      "target_index",
      "stamp_ns",
      "arrival_ns",
    ],
    "edge_columns": ["earlier_original_decision_row", "later_original_decision_row"],
    "witness_columns": ["excluded_original_decision_row", "latest_feasible_seed_row"],
    "ordering": "Original row indexes and selected-event order. Full finite IK and elbow masks, fresh feedback, positive source gap and nonnegative arrival gap of at most 40 ms, no recorded reset crossing.",
    "scope": "Gated Teacher IK chains with recorded feedback. A chain does not execute Student actions or supply genuine Teacher nominal rollout receipts.",
    "capture_sources": captures,
    "rehearsal_sources": rehearsal,
    "summary": summary,
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  with args.out.open("x", encoding="utf-8") as stream:
    json.dump(payload, stream, allow_nan=False, separators=(",", ":"))
    stream.write("\n")
  print(json.dumps(summary))


if __name__ == "__main__":
  main()
