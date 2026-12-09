"""Audit and optionally fit matched, same-state Unified Policy DAgger arms."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_collect import digest
from mz2603_collect_unified_dagger import confirmed_manifest, resolve_train_sources
from mz2603_measure_unified_history import prepare, replay
from mz2603_teacher_acceptance import CONFIG, TAIL_NS

from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import (
  COUNTERFACTUAL_CONTRACT,
  RowSource,
  archive,
  counterfactual_targets,
  paired_indices,
  student_output,
  verify_trajectory_clocks,
)
from mjlab.tasks.mz2603_distillation.unified.dataset import (
  DATA_CONTRACT,
  TEACHER_COMMIT,
  load_episode,
)
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, load_policy
from mjlab.tasks.mz2603_distillation.unified.losses import (
  masked_mean,
  supervised_losses,
)
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS


def load_counterfactual(root, item, source, selection, stimulus, *, verify_ik):
  if (
    item["source_sha256"] != source["source_sha256"]
    or item["input_sha256"] != selection["input_sha256"]
    or item["eligible_for_teacher_nominal_rollout"] is not False
  ):
    raise ValueError(f"Counterfactual evidence conflicts with Train ID {source['id']}")
  paths = {}
  for kind, metadata in item["files"].items():
    path = (root / metadata["path"]).resolve()
    if (
      not path.is_relative_to(root.resolve())
      or path.stat().st_size != metadata["bytes"]
      or digest(path) != metadata["sha256"]
    ):
      raise ValueError(f"Capture entry has an invalid path or SHA-256: {path}")
    paths[kind] = path
  student = archive(paths["student_execution"])
  expert = archive(paths["teacher_counterfactual"])
  events = archive(paths["teacher_ik_events"]) if "teacher_ik_events" in paths else {}
  for data in (student, expert, events) if events else (student, expert):
    if (
      data["data_contract"] != COUNTERFACTUAL_CONTRACT
      or data["split"] != "train"
      or tuple(data["joint_names"]) != JOINT_NAMES
      or data["source_sha256"] != source["source_sha256"]
      or data["input_sha256"] != selection["input_sha256"]
    ):
      raise ValueError(
        "Capture archive is outside the frozen same-visited Train contract"
      )
  verify_trajectory_clocks(student, expert)
  expected_stop = max(stimulus.available_ns[-1], stimulus.stamp_ns.max() + TAIL_NS)
  expected_ticks = (expected_stop + TICKS_NS - 1) // TICKS_NS
  if (
    len(student["observation_482"]) != item["executed_ticks"]
    or item.get("failure")
    or item["executed_ticks"] != item["committed_ticks"]
    or item["expected_ticks"] != expected_ticks
    or int(student["target_origin_ns"]) != stimulus.origin_ns
    or not np.array_equal(student["received_target_stamp_ns"], stimulus.stamp_ns)
    or not np.array_equal(
      student["received_target_available_ns"], stimulus.available_ns
    )
    or not np.array_equal(student["received_targets"], stimulus.poses, equal_nan=True)
  ):
    raise ValueError(
      "Capture clocks, poses or committed decisions differ from the frozen stimulus"
    )
  return counterfactual_targets(student, expert, events, verify_ik=verify_ik)


def gate_reports(args):
  root = args.dagger.parent
  config = confirmed_manifest(args.dagger, args.dagger_sha256)
  genuine = confirmed_manifest(args.genuine, args.genuine_sha256)
  frozen = confirmed_manifest(args.frozen, args.frozen_sha256)
  if (
    config["data_contract"] != COUNTERFACTUAL_CONTRACT
    or config["policy_contract"] != CONTRACT
    or config["split"] != "train"
    or tuple(config["joint_names"]) != JOINT_NAMES
    or config["control_period_ns"] != TICKS_NS
    or config["eligible_for_teacher_nominal_rollout"] is not False
    or config["frozen_source_sha256"] != args.frozen_sha256.lower()
    or config["prepared_selection_sha256"] != args.selection_sha256.lower()
    or config["label_provenance"]
    != "native_teacher_same_student_visited_state_counterfactual"
    or config["actor_provenance"] != "independent_student_policy_native_executor"
    or config.get("failure")
  ):
    raise ValueError("Unsupported DAgger capture provenance")
  if args.optimize and config["engineering_smoke"]:
    raise ValueError("An engineering-smoke capture cannot enter optimization")
  if (
    genuine["data_contract"] != DATA_CONTRACT
    or genuine["policy_contract"] != CONTRACT
    or tuple(genuine["joint_names"]) != JOINT_NAMES
    or genuine["control_period_ns"] != TICKS_NS
    or genuine["provenance"]["teacher_commit"] != TEACHER_COMMIT
    or config["native_provenance"]["teacher_commit"] != TEACHER_COMMIT
    or genuine["provenance"]["sha256"] != config["native_provenance"]["sha256"]
    or genuine["provenance"]["measured_arm_angles_sha256"]
    != config["arm_angles_sha256"]
  ):
    raise ValueError(
      "Genuine Teacher rehearsal does not match the same-visited labeler"
    )
  if digest(args.checkpoint) != config["checkpoint_sha256"]:
    raise ValueError(
      "The paired arms must start from the same checkpoint that visited the states"
    )
  captures = {r["source_id"]: r for r in config["episodes"]}
  if not captures or len(captures) != len(config["episodes"]):
    raise ValueError("The capture requires distinct frozen Train episodes")
  args.ids = list(captures)
  audited_dagger, dagger_rows = [], []
  for source, selection, path in resolve_train_sources(args):
    ident = source["id"]
    item = captures[ident]
    if args.optimize and (
      item["eligible_for_same_state_supervision"] is not True
      or not item["complete_stimulus"]
      or item["executed_ticks"] != item["expected_ticks"]
    ):
      raise ValueError(f"Capture Train ID {ident} cannot enter optimization")
    arrays = load_counterfactual(
      root, item, source, selection, read_episode(path), verify_ik=True
    )
    eligible = np.flatnonzero(arrays["action_mask"].any(-1))
    if not len(eligible):
      raise ValueError(f"Train ID {ident} has no eligible same-state action label")
    audited_dagger.append(
      {
        "id": ident,
        "stimulus": str(path),
        "source_sha256": source["source_sha256"],
        "rows": len(arrays["observation"]),
        "eligible_rows": len(eligible),
        "action_labels": int(arrays["action_mask"].sum()),
        "ik_labels": int(arrays["ik_mask"].sum()),
        "reference_labels": int(arrays["reference_valid"].sum()),
        "files": item["files"],
      }
    )
    if args.optimize:
      dagger_rows.append(RowSource(f"dagger:{ident}", arrays, eligible))
  members = {r["id"]: r for r in frozen["episodes"]}
  stored = {r["id"]: r for r in genuine["episodes"]}
  if len(stored) != len(genuine["episodes"]):
    raise ValueError("Genuine Teacher manifest repeats a frozen source ID")
  rehearsal, audited_genuine = [], []
  for ident in args.rehearsal_ids:
    source, item = members.get(ident), stored.get(ident)
    if (
      source is None
      or source["split"] != "train"
      or item is None
      or item["split"] != "train"
      or item["source_sha256"] != source["source_sha256"]
      or item["source"] != source["source"]
      or item["status"] != "accepted"
      or item["teacher_metrics"].get("failure")
      or item["teacher_metrics"]["ticks"] != item["teacher_metrics"]["expected_ticks"]
    ):
      raise ValueError(
        f"Rehearsal ID {ident} is outside the frozen executed-Teacher Train set"
      )
    path = (args.genuine.parent / item["path"]).resolve()
    if (
      not path.is_relative_to(args.genuine.parent.resolve())
      or digest(path) != item["sha256"]
    ):
      raise ValueError(
        f"Genuine rehearsal archive has an invalid path or SHA-256: {path}"
      )
    ep = load_episode(path)
    if ep.split != "train" or ep.source_sha256 != source["source_sha256"]:
      raise ValueError(f"Unexpected genuine training pack membership at {path}")
    keep = ep.arrays["action_mask"]
    if (
      keep.dtype != bool
      or not keep.any()
      or not np.isfinite(ep.arrays["action"][keep]).all()
    ):
      raise ValueError(f"Genuine rehearsal has invalid action supervision at {path}")
    audited_genuine.append(
      {
        "id": ident,
        "pack": str(path),
        "pack_sha256": item["sha256"],
        "source_sha256": ep.source_sha256,
        "rows": len(ep),
        "eligible_rows": int(keep.any(1).sum()),
        "action_labels": int(keep.sum()),
      }
    )
    if args.optimize:
      rehearsal.append((ident, ep))
  audit = {
    "capture_is_engineering_smoke": config["engineering_smoke"],
    "optimization_permitted_by_capture": not config["engineering_smoke"]
    and all(
      item["eligible_for_same_state_supervision"] and item["complete_stimulus"]
      for item in captures.values()
    ),
    "eligible_for_teacher_nominal_rollout": False,
    "completed_optimizer_updates": 0,
    "dagger_sources": audited_dagger,
    "rehearsal_sources": audited_genuine,
    "provenance": {
      "frozen_sources_sha256": args.frozen_sha256.lower(),
      "prepared_selection_sha256": args.selection_sha256.lower(),
      "dagger_manifest_sha256": args.dagger_sha256.lower(),
      "genuine_manifest_sha256": args.genuine_sha256.lower(),
      "initial_checkpoint_sha256": config["checkpoint_sha256"],
      "native_provenance": config["native_provenance"],
      "arm_angles_sha256": config["arm_angles_sha256"],
    },
  }
  return audit, rehearsal, dagger_rows


LABEL_FIELDS = (
  "observation",
  "action",
  "action_mask",
  "ik_q",
  "ik_mask",
  "ik_elbow",
  "elbow_mask",
  "reference_q",
  "reference_v",
  "reference_valid",
  "reference_supervise",
)


def build_rehearsal(args, episodes, arm_angles):
  policy = load_policy(args.checkpoint, args.device)
  results = []
  for ident, ep in episodes:
    sample = prepare([ep], arm_angles, args.device)
    _, _, _, packed = replay(policy, sample, keep_observations=True)
    assert packed is not None
    arrays = {key: ep.arrays[key] for key in LABEL_FIELDS}
    arrays["observation"] = packed[0].cpu().numpy()
    results.append(
      RowSource(
        f"genuine:{ident}", arrays, np.flatnonzero(arrays["action_mask"].any(-1))
      )
    )
  return results


def batch_inputs(sources, indexes, device):
  return {
    key: torch.from_numpy(np.stack([sources[i].arrays[key][j] for i, j in indexes])).to(
      device
    )
    for key in LABEL_FIELDS
  }


def same_state_losses(policy, data, auxiliary):
  output = student_output(policy, data["observation"])
  if not auxiliary:
    return {
      "action": masked_mean(
        output.acceleration, data["action"], data["action_mask"], policy.a_scale
      )
    }
  labels = {
    "ik_position": data["ik_q"],
    "ik_mask": data["ik_mask"],
    "elbow": data["ik_elbow"],
    "elbow_mask": data["elbow_mask"],
    "ref_q": data["reference_q"],
    "ref_v": data["reference_v"],
    "ref_mask": data["reference_valid"],
    "reference_supervise": data["reference_supervise"],
    "action": data["action"],
    "action_mask": data["action_mask"],
  }
  terms = supervised_losses(policy, output, labels)
  allow = {"action"}
  for name in auxiliary:
    allow.update(
      ("ik", "elbow", "elbow_unit") if name == "ik" else ("ref_q", "ref_v", "validity")
    )
  return {k: v for k, v in terms.items() if k in allow}


def fit_arm(args, genuine, dagger, variant, audit, config):
  sources = genuine + dagger
  membership = {
    f"{kind}:{row['id']}": row["source_sha256"]
    for kind, items in (
      ("genuine", audit["rehearsal_sources"]),
      ("dagger", audit["dagger_sources"]),
    )
    for row in items
  }
  policy = load_policy(args.checkpoint, args.device).train()
  parameters = list(policy.parameters())
  optimizer = torch.optim.AdamW(
    parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"]
  )
  out = args.out / variant
  out.mkdir()
  visits = Counter()
  indices_path, log_path = (
    out / "training_indices.jsonl",
    out / "training_metrics.jsonl",
  )
  with (
    indices_path.open("x", buffering=1) as samples,
    log_path.open("x", buffering=1) as log,
  ):
    plan = paired_indices(
      args.seed, args.steps, args.batch_size, args.replacement, genuine, dagger
    )
    for step, pair in enumerate(plan, 1):
      indexes = pair[variant == "dagger_mix"]
      data = batch_inputs(sources, indexes, args.device)
      optimizer.zero_grad(set_to_none=True)
      terms = same_state_losses(policy, data, args.auxiliary)
      loss = torch.stack(
        tuple(config["loss_weights"][k] * v for k, v in terms.items())
      ).sum()
      if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite same-state DAgger objective")
      loss.backward()
      gradients = torch.nn.utils.clip_grad_norm_(
        parameters, config["gradient_clip"], error_if_nonfinite=True
      )
      with torch.no_grad():
        before = [p.detach().clone() for p in parameters]
        optimizer.step()
        update = (
          torch.stack(
            [(a - b).square().sum() for a, b in zip(parameters, before, strict=True)]
          )
          .sum()
          .sqrt()
        )
      visits.update(map(tuple, indexes.tolist()))
      samples.write(
        json.dumps({"step": step, "source_and_decision_indexes": indexes.tolist()})
        + "\n"
      )
      log.write(
        json.dumps(
          {
            "step": step,
            "total": float(loss.detach()),
            "losses": {k: float(v.detach()) for k, v in terms.items()},
            "learning_rate": config["learning_rate"],
            "gradient_norm": float(gradients),
            "parameter_step_norm": float(update),
            "action_axis_samples": int(data["action_mask"].sum()),
            "dagger_rows": int(np.sum(indexes[:, 0] >= len(genuine))),
          },
          allow_nan=False,
        )
        + "\n"
      )
  counts = [
    {
      "source": src.name,
      "source_sha256": membership[src.name],
      "eligible_decisions": len(src.eligible),
      "actual_rows": sum(n for (j, _), n in visits.items() if j == i),
      "unique_rows": sum(j == i for j, _ in visits),
      "configured_source_probability": (
        (
          args.replacement / args.batch_size / len(dagger)
          if i >= len(genuine)
          else (1 - args.replacement / args.batch_size) / len(genuine)
        )
        if variant == "dagger_mix"
        else (1 / len(genuine) if i < len(genuine) else 0)
      ),
    }
    for i, src in enumerate(sources)
  ]
  final = out / f"checkpoint_{args.steps:07d}.pt"
  exposure = {
    "updates": args.steps,
    "sources": counts,
    "configured_batch": args.batch_size,
  }
  (out / "training_exposure.json").write_text(json.dumps(exposure, indent=2) + "\n")
  torch.save(
    {
      "policy_contract": CONTRACT,
      "joint_names": JOINT_NAMES,
      "stage": "dagger_supervised",
      "variant": variant,
      "step": args.steps,
      "policy_state_dict": policy.state_dict(),
      "optimizer_state_dict": optimizer.state_dict(),
      "expanded_config": config,
      "training_exposure": exposure,
      "data_provenance": audit["provenance"],
      "split": {"train": counts, "validation": []},
      "eligible_for_teacher_nominal_rollout": False,
    },
    final,
  )
  return {"checkpoint": str(final.resolve()), "sha256": digest(final), **exposure}


def main():
  p = argparse.ArgumentParser(description=__doc__)
  for name in ("frozen", "selection", "dagger", "genuine"):
    p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument(f"--{name}-sha256", required=True)
  p.add_argument("--rehearsal-ids", type=int, nargs="+", required=True)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument(
    "--optimize", action="store_true", help="Enable paired training after the audit"
  )
  p.add_argument("--steps", type=int, default=0)
  p.add_argument("--batch-size", type=int, default=256)
  p.add_argument("--mix-fraction", type=float, default=0.25)
  p.add_argument("--seed", type=int, default=26031208)
  p.add_argument("--auxiliary", choices=("ik", "reference"), nargs="*", default=[])
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--arm-angles", type=Path)
  p.add_argument(
    "--config", type=Path, default=Path("configs/mz2603_unified_policy.yaml")
  )
  args = p.parse_args()
  if len(set(args.rehearsal_ids)) != len(args.rehearsal_ids):
    p.error("Use distinct rehearsal IDs")
  if args.optimize and (args.steps < 1 or args.arm_angles is None):
    p.error("Optimization requires explicit steps and a measured-arm-angle library")
  if not np.isfinite(args.mix_fraction) or not 0 < args.mix_fraction < 1:
    p.error("Mix fraction must be between zero and one")
  args.replacement = round(args.batch_size * args.mix_fraction)
  if args.batch_size < 2 or not 1 <= args.replacement < args.batch_size:
    p.error("Use a mixture that retains both sources in every batch")
  audit, rehearsal, dagger = gate_reports(args)
  args.out.mkdir(parents=True, exist_ok=False)
  (args.out / "audit.json").write_text(
    json.dumps(audit, indent=2, allow_nan=False) + "\n"
  )
  if not args.optimize:
    return
  if digest(args.arm_angles) != audit["provenance"]["arm_angles_sha256"]:
    raise ValueError("Rehearsal replay uses different measured arm geometry")
  yaml_config = yaml.safe_load(args.config.read_text())
  config = {
    **yaml_config["training"],
    "loss_weights": yaml_config["loss"]["base"],
    "seed": args.seed,
    "device": args.device,
    "auxiliary": args.auxiliary,
    "steps_per_arm": args.steps,
    "batch_size": args.batch_size,
    "replaced_rows_per_mixed_update": args.replacement,
    "sampling": "uniform_sources_then_uniform_action_eligible_decisions",
    "eligibility": "same-state only, no continuous Teacher rollout supervision",
    "training_config_sha256": digest(args.config),
  }
  with MeasuredArmAngles(
    args.arm_angles, CONFIG / "analytic_ik_service_node.yaml"
  ) as geometry:
    genuine = build_rehearsal(args, rehearsal, geometry)
  (args.out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
  result = {
    variant: fit_arm(args, genuine, dagger, variant, audit, config)
    for variant in ("rehearsal_only", "dagger_mix")
  }
  (args.out / "result.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
