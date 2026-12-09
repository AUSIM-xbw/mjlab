"""Compare a Waist2 startup underflow loss on audited Train inputs only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_collect_unified_dagger import confirmed_manifest
from mz2603_measure_unified_history import prepare, replay
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_unified_dagger import feasible_rejected_ik, gate_reports
from mz2603_train_unified_policy import write_json
from torch import nn
from torch.nn import functional as F

from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dataset import load_episode
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, N

WAIST = JOINT_NAMES.index("Waist2_Joint")
STARTUP_NS = 750_000_000
NEAR_LOWER = 0.02
GATE_SLACK = 1e-6
CAPTURE_COUNTS = {713: 76, 512: 148}
GENUINE_IDS = (39, 499, 130, 1057, 1042)


def sources(args):
  coverage = confirmed_manifest(args.coverage, args.coverage_sha256)
  if coverage["split"] != "train" or coverage["joint"] != JOINT_NAMES[WAIST]:
    raise ValueError("Expected the pinned Train-only Waist2 startup coverage receipt")
  base = args.base
  pilot = base / "pilot"
  train = pilot / "training"
  capture = train / "dagger-round2-wide-tracking/manifest.json"
  audit_path = (
    train / "dagger-round2-kinematic-rejections-paired-zero-update/audit.json"
  )
  snapshots = {
    Path(row["path"]).name: row
    for row in coverage["source_snapshots"]
    if Path(row["path"]).name != "manifest.json"
  }
  audit_ref = next(
    row
    for row in coverage["source_snapshots"]
    if Path(row["path"]).resolve() == audit_path.resolve()
  )
  audit = confirmed_manifest(audit_path, audit_ref["sha256"])
  evidence = audit["provenance"]
  checkpoint = Path(coverage["checkpoint_evidence"]["parent"]["path"])
  if digest(checkpoint) != coverage["checkpoint_evidence"]["parent"]["sha256"]:
    raise ValueError("Pinned initial checkpoint changed")
  frozen = base / "frozen_sources.json"
  membership = confirmed_manifest(frozen, snapshots["frozen_sources.json"]["sha256"])
  checked, _, _ = gate_reports(
    argparse.Namespace(
      capture=capture,
      checkpoint=checkpoint,
      frozen=frozen,
      selection=base / "train_widening_15_v1/selection.json",
      genuine=pilot / "combined_width_packs/manifest.json",
      recovery=None,
      source_kind="dagger",
      optimize=False,
      kinematic_rejections=True,
      student_tracking_only=False,
      rehearsal_ids=[row["id"] for row in audit["rehearsal_sources"]],
      capture_sha256=evidence["dagger_manifest_sha256"],
      frozen_sha256=evidence["frozen_sources_sha256"],
      selection_sha256=evidence["prepared_selection_sha256"],
      genuine_sha256=evidence["genuine_manifest_sha256"],
    )
  )
  if checked != audit or not checked["optimization_permitted_by_capture"]:
    raise ValueError("Original complete DAgger Train audit did not reproduce")
  library = base / "arm-angle-build/libmz2603_measured_arm_angles.so"
  if digest(library) != evidence["arm_angles_sha256"]:
    raise ValueError("Measured arm-angle geometry changed")
  packs = base / "formal_train_v1/packs_incremental/manifest.json"
  manifest_bytes = packs.read_bytes()
  manifest = json.loads(manifest_bytes)
  if manifest["frozen_sha256"] != evidence["frozen_sources_sha256"]:
    raise ValueError("Current published packs changed frozen Train membership")
  published = {
    r["id"]: r
    for r in manifest["episodes"]
    if r["split"] == "train" and r["status"] == "accepted"
  }
  startup_published = {r["id"]: r for r in coverage["genuine_formal_train"]}
  frozen_train = {
    r["id"]: r["source_sha256"] for r in membership["episodes"] if r["split"] == "train"
  }
  selected = []
  for ident in GENUINE_IDS:
    pack = published[ident]
    startup = startup_published[ident]
    file = packs.parent / pack["path"]
    if (
      file.resolve() != Path(startup["pack"]).resolve()
      or pack["source_sha256"] != startup["source_sha256"]
      or pack["source_sha256"] != frozen_train[ident]
      or pack["sha256"] != startup["pack_sha256"]
      or digest(file) != pack["sha256"]
    ):
      raise ValueError(f"Published Train pack {ident} differs from startup evidence")
    selected.append(
      {
        "id": ident,
        "path": str(file),
        "pack_sha256": pack["sha256"],
        "source_sha256": pack["source_sha256"],
      }
    )
  return (
    checkpoint,
    library,
    capture,
    checked,
    selected,
    {
      "split": "train",
      "coverage_sha256": args.coverage_sha256.lower(),
      "published_manifest_sha256_at_read": hashlib.sha256(manifest_bytes).hexdigest(),
      "published_manifest_path": str(packs),
      "startup_coverage_source_snapshots": coverage["source_snapshots"],
      "source_audit_provenance": evidence,
    },
  )


def read_training_rows(policy, library, capture, checked, genuine):
  obs, labels, groups, originals, metadata = [], [], [], [], []
  traces = {}

  def append(source, kind, row_ids, inputs, target):
    row_ids = np.asarray(row_ids, dtype=np.int64)
    if not len(row_ids):
      return
    groups.append(np.full(len(row_ids), len(metadata), dtype=np.int64))
    originals.append(row_ids)
    obs.append(inputs)
    labels.append(target)
    metadata.append(source | {"kind": kind, "rows": row_ids.tolist()})

  for capture_row in checked["dagger_sources"]:
    ident = capture_row["id"]
    item = {
      key: capture.parent / val["path"] for key, val in capture_row["files"].items()
    }
    with (
      np.load(item["student_execution"], allow_pickle=False) as actor,
      np.load(item["teacher_counterfactual"], allow_pickle=False) as expert,
    ):
      observations = actor["observation_482"]
      _, feasible = feasible_rejected_ik(
        actor,
        {
          "observation": observations,
          "ik_q": expert["teacher_ik_q"],
          "ik_mask": expert["teacher_ik_mask"],
          "ik_elbow": expert["teacher_ik_elbow"],
          "elbow_mask": expert["teacher_elbow_mask"],
        },
        policy,
      )
      startup = np.flatnonzero(
        feasible
        & (actor["decision_ns"] < STARTUP_NS)
        & expert["teacher_ik_mask"][:, WAIST]
      )
      if len(startup) != CAPTURE_COUNTS[ident]:
        raise ValueError(f"Pinned startup capture count changed for Train {ident}")
      append(
        capture_row,
        "captured_startup",
        startup,
        observations[startup],
        expert["teacher_ik_q"][startup, WAIST],
      )

  with MeasuredArmAngles(library, CONFIG / "analytic_ik_service_node.yaml") as angle:
    for source in genuine:
      episode = load_episode(source["path"])
      if episode.split != "train" or episode.source_sha256 != source["source_sha256"]:
        raise ValueError("Genuine startup input differs from audited Train source")
      arrays = episode.arrays
      clock, target = arrays["decision_ns"], arrays["ik_q"][:, WAIST]
      eligible = (
        arrays["event_present"] & arrays["feedback_fresh"] & arrays["ik_mask"][:, WAIST]
      )
      early = np.flatnonzero(eligible & (clock < STARTUP_NS))
      inside = np.flatnonzero(
        eligible
        & (clock >= STARTUP_NS)
        & (clock < 8_000_000_000)
        & (target >= 0.1)
        & (target <= 0.7)
      )
      inside = inside[np.linspace(0, len(inside) - 1, min(64, len(inside)), dtype=int)]
      end = max(
        int(np.searchsorted(clock, STARTUP_NS)),
        int(inside[-1]) + 1 if len(inside) else 0,
      )
      clip = prepare([episode], angle, "cpu", stop=end)
      _, _, _, contexts = replay(policy, clip, keep_observations=True)
      assert contexts is not None
      for name, rows in (("genuine_startup", early), ("genuine_interior", inside)):
        append(source, name, rows, contexts[0, rows].numpy(), target[rows])
      last = int(np.searchsorted(clock[:end], STARTUP_NS))
      traces[source["id"]] = (
        {key: value[:, :last] for key, value in clip.items()},
        eligible[:last],
      )
  observations = torch.from_numpy(np.concatenate(obs))
  target = torch.from_numpy(np.concatenate(labels))
  if (
    not torch.isfinite(target).all()
    or not (
      (target >= policy.q_min[WAIST] - GATE_SLACK)
      & (target <= policy.q_max[WAIST] + GATE_SLACK)
    ).all()
  ):
    raise ValueError("A selected Waist2 label lies outside the frozen position bounds")
  return (
    observations,
    target,
    np.concatenate(groups),
    np.concatenate(originals),
    metadata,
    traces,
  )


def affine_row(policy):
  layer = policy.kinematic[-1]
  if (
    not isinstance(layer, nn.Linear)
    or layer.out_features != N + 4
    or layer.bias is None
  ):
    raise ValueError("Expected the fused 16 joint and four elbow outputs")
  return layer


def fixed_features(policy, observations):
  inputs = []
  with affine_row(policy).register_forward_pre_hook(
    lambda _layer, x: inputs.append(x[0])
  ):
    with torch.no_grad():
      q, elbow = policy.predict_ik(observations)
  (hidden,) = inputs
  return hidden, q, elbow


def objectives(predicted, targets, lower, scale):
  point = F.huber_loss(predicted / scale, targets / scale)
  boundary = targets <= lower + NEAR_LOWER
  penalty = ((lower - predicted).relu().div(scale).square() * boundary).sum()
  return point, penalty / boundary.sum().clamp_min(1), boundary


def initial_penalty_weight(layer, x, y, lower, scale, center, ratio):
  w = layer.weight[WAIST : WAIST + 1].detach().clone().requires_grad_()
  b = layer.bias[WAIST : WAIST + 1].detach().clone().requires_grad_()
  q = F.linear(x, w, b).flatten() * scale + center
  point, penalty, boundary = objectives(q, y, lower, scale)
  p_grad = torch.autograd.grad(point, (w, b), retain_graph=True)
  b_grad = torch.autograd.grad(penalty, (w, b))
  p_norm, b_norm = (
    torch.cat([v.flatten() for v in pair]).norm().item() for pair in (p_grad, b_grad)
  )
  if min(p_norm, b_norm) <= 0 or not np.isfinite([p_norm, b_norm]).all():
    raise ValueError("Cannot calibrate the initial point and boundary objectives")
  return {
    "point_gradient_norm": p_norm,
    "underflow_gradient_norm": b_norm,
    "boundary_labels": int(boundary.sum()),
    "target_gradient_ratio": ratio,
    "underflow_weight": ratio * p_norm / b_norm,
  }


def statistics(predicted, target, lower):
  return {
    "rows": len(target),
    "rmse_rad": float((predicted - target).square().mean().sqrt()),
    "underflow_rows": int((predicted < lower - GATE_SLACK).sum()),
    "max_underflow_rad": float((lower - predicted).relu().max()),
  }


def fit(
  args, out, checkpoint, obs, hidden, target, groups, schedule, calibration, reference
):
  policy = load_policy(checkpoint, "cpu").requires_grad_(False)
  layer = affine_row(policy)
  w = nn.Parameter(layer.weight[WAIST : WAIST + 1].detach().clone())
  b = nn.Parameter(layer.bias[WAIST : WAIST + 1].detach().clone())
  initial = (w.detach().clone(), b.detach().clone())
  optimizer = torch.optim.AdamW((w, b), lr=args.learning_rate, weight_decay=0.0001)
  lower, scale, center = (
    policy.q_min[WAIST],
    policy.q_scale[WAIST],
    policy.q_mean[WAIST],
  )
  out.mkdir()
  with (out / "training_metrics.jsonl").open("x", buffering=1) as log:
    for step, rows in enumerate(schedule, 1):
      predicted = F.linear(hidden[rows], w, b).flatten() * scale + center
      point, penalty, mask = objectives(predicted, target[rows], lower, scale)
      objective = point + calibration * penalty
      if not torch.isfinite(objective):
        raise RuntimeError("Waist2 objective is nonfinite")
      optimizer.zero_grad(set_to_none=True)
      objective.backward()
      gradient = torch.nn.utils.clip_grad_norm_((w, b), 1.0, error_if_nonfinite=True)
      with torch.no_grad():
        before = (w.clone(), b.clone())
        optimizer.step()
        delta = torch.cat(
          [(p - q).flatten() for p, q in zip((w, b), before, strict=True)]
        ).norm()
      log.write(
        json.dumps(
          {
            "step": step,
            "loss": float(objective.detach()),
            "point_loss": float(point.detach()),
            "underflow_penalty": float(penalty.detach()),
            "underflow_weight": calibration,
            "boundary_labels": int(mask.sum()),
            "gradient_norm": float(gradient),
            "parameter_update_norm": float(delta),
            "learning_rate": args.learning_rate,
            "rows": len(rows),
            "rows_per_group": np.bincount(
              groups[rows], minlength=int(groups.max()) + 1
            ).tolist(),
          },
          allow_nan=False,
        )
        + "\n"
      )
  with torch.no_grad():
    layer.weight[WAIST : WAIST + 1].copy_(w)
    layer.bias[WAIST : WAIST + 1].copy_(b)
    q, elbow = policy.predict_ik(obs)
  parent = torch.load(checkpoint, map_location="cpu", weights_only=True)
  state = policy.state_dict()
  final_keys = {
    f"kinematic.{len(policy.kinematic) - 1}.{name}" for name in ("weight", "bias")
  }
  nonwaist = [axis for axis in range(N) if axis != WAIST]
  for key, value in parent["policy_state_dict"].items():
    current = state[key]
    if key in final_keys:
      value = torch.cat((value[:WAIST], value[WAIST + 1 :]))
      current = torch.cat((current[:WAIST], current[WAIST + 1 :]))
    if not torch.equal(value, current):
      raise RuntimeError(f"Unexpected change outside the trained affine row: {key}")
  if not torch.equal(q[:, nonwaist], reference[0][:, nonwaist]) or not torch.equal(
    elbow, reference[1]
  ):
    raise RuntimeError("Same observation produced a different non-Waist2 candidate")
  artifact = out / "checkpoint_final.pt"
  config = {
    "underflow_weight": calibration,
    "boundary_width_rad": NEAR_LOWER,
    "learning_rate": args.learning_rate,
    "parent_checkpoint_sha256": digest(checkpoint),
    "training_scope": "final_affine_waist2_row_and_bias",
    "float32_matmul_precision": "highest",
  }
  torch.save(
    {
      "policy_contract": parent["policy_contract"],
      "joint_names": parent["joint_names"],
      "stage": "waist2_startup_paired_pilot",
      "policy_state_dict": state,
      "optimizer_state_dict": optimizer.state_dict(),
      "step": len(schedule),
      "expanded_config": config,
      "split": {"train_source_ids": [*CAPTURE_COUNTS, *GENUINE_IDS], "validation": []},
      "parent_split": parent["split"],
      "eligible_for_teacher_nominal_rollout": False,
    },
    artifact,
  )
  result = {
    "checkpoint": str(artifact),
    "checkpoint_sha256": digest(artifact),
    "config": config,
    "same_input_non_waist2_and_elbow_bitwise": True,
    "frozen_state_tensor_count": len(state) - len(final_keys),
    "waist2_weight_change_norm": float((w.detach() - initial[0]).norm()),
    "waist2_bias_change": float((b.detach() - initial[1]).item()),
  }
  return policy, q[:, WAIST], result


@torch.no_grad()
def replay_scores(policies, traces):
  reports = {}
  for ident, (trace, available) in traces.items():
    scores = {}
    parent_predictions = None
    for name, policy in policies.items():
      q, _, adm, _ = replay(policy, trace)
      if parent_predictions is None:
        parent_predictions = q
      target = trace["ik_q"][0, available, WAIST]
      other = [axis for axis in range(N) if axis != WAIST]
      scores[name] = statistics(q[0, available, WAIST], target, policy.q_min[WAIST]) | {
        "admitted_target_events": int(adm.sum()),
        "target_events": int(trace["event_present"].sum()),
        "max_non_waist2_candidate_delta_vs_parent_rad": float(
          (q[0, :, other] - parent_predictions[0, :, other]).abs().max()
        ),
      }
    reports[ident] = scores
  return reports


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("base", "coverage", "out"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  parser.add_argument("--coverage-sha256", required=True)
  parser.add_argument("--seed", type=int, default=26031208)
  parser.add_argument("--steps", type=int, default=96)
  parser.add_argument("--batch-size", type=int, default=128)
  parser.add_argument("--learning-rate", type=float, default=3e-5)
  parser.add_argument("--underflow-gradient-ratio", type=float, default=0.15)
  args = parser.parse_args()
  if (
    min(args.steps, args.batch_size, args.learning_rate, args.underflow_gradient_ratio)
    <= 0
    or not np.isfinite([args.learning_rate, args.underflow_gradient_ratio]).all()
  ):
    parser.error("Use positive finite training settings")
  if args.out.exists():
    parser.error("Output directory exists")
  torch.set_float32_matmul_precision("highest")
  torch.manual_seed(args.seed)
  checkpoint, library, capture, audit, genuine, provenance = sources(args)
  parent = load_policy(checkpoint, "cpu")
  obs, target, groups, original, metadata, traces = read_training_rows(
    parent, library, capture, audit, genuine
  )
  if args.steps * args.batch_size < len(target):
    parser.error("The paired budget must visit every audited row at least once")
  hidden, q, elbow = fixed_features(parent, obs)
  lower, scale, center = (
    parent.q_min[WAIST],
    parent.q_scale[WAIST],
    parent.q_mean[WAIST],
  )
  if lower.item() != 0.0:
    raise ValueError("This Pilot expects the frozen zero-radian Waist2 lower gate")
  calibration = initial_penalty_weight(
    affine_row(parent),
    hidden,
    target,
    lower,
    scale,
    center,
    args.underflow_gradient_ratio,
  )
  rng = np.random.default_rng(args.seed)
  needed = args.steps * args.batch_size
  picks = np.concatenate(
    [
      rng.permutation(len(target))
      for _ in range((needed + len(target) - 1) // len(target))
    ]
  )[:needed]
  schedule = picks.reshape(args.steps, args.batch_size)
  args.out.mkdir(parents=True, exist_ok=False)
  index = args.out / "training_indices.npz"
  np.savez_compressed(
    index,
    rows=schedule,
    sample_group=groups,
    original_decision_row=original,
    visits=np.bincount(picks, minlength=len(target)),
    teacher_waist2_rad=target.numpy(),
  )
  write_json(
    args.out / "training_inputs.json",
    provenance
    | {
      "sources": metadata,
      "seed": args.seed,
      "paired_rows_sha256": digest(index),
      "device": "cpu",
    },
  )
  write_json(args.out / "calibration.json", calibration)
  outcomes = {}
  policies = {"parent": parent}
  predictions = {"parent": q[:, WAIST]}
  for name, weight in (
    ("pointwise", 0.0),
    ("boundary_underflow", calibration["underflow_weight"]),
  ):
    policies[name], predictions[name], outcomes[name] = fit(
      args,
      args.out / name,
      checkpoint,
      obs,
      hidden,
      target,
      groups,
      schedule,
      weight,
      (q, elbow),
    )
  fixed = {
    name: {
      str(i): statistics(q[groups == i], target[groups == i], lower)
      for i in range(len(metadata))
    }
    for name, q in predictions.items()
  }
  write_json(
    args.out / "result.json",
    {
      "variants": outcomes,
      "fixed_training_input_scores_by_group": fixed,
      "train_fixed_feedback_autonomous_history": replay_scores(policies, traces),
      "training_indices_sha256": digest(index),
      "physical_simulation_run": False,
      "validation_or_test_used": False,
    },
  )
  print(
    json.dumps(
      {
        "output": str(args.out),
        "training_rows": len(target),
        "updates_per_arm": args.steps,
        "calibration": calibration,
      }
    )
  )


if __name__ == "__main__":
  main()
