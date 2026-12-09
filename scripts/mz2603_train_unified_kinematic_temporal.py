"""Matched Train-only Kinematic updates with independent chronological history."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_kinematic_temporal_data import load_temporal_episodes
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_unified_policy import sha256, weighted, write_json

from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.losses import masked_mean
from mjlab.tasks.mz2603_distillation.unified.observation import DT, SLICES, N
from mjlab.tasks.mz2603_distillation.unified.pretraining import hand_errors
from mjlab.tasks.mz2603_distillation.unified.response import gradient_norm
from mjlab.tasks.mz2603_distillation.unified.student_history import CausalHistory

STEP_KEYS = (
  "now_ns",
  "source_ns",
  "arrival_ns",
  "event_present",
  "feedback_fresh",
  "reseed",
  "measured_elbow",
  "active",
)
POINT_TERMS = ("ik", "elbow", "elbow_unit", "fk_position", "fk_rotation")


def frames(batch):
  """Verify that every supervised predecessor is the previous received event."""
  event = batch["event_present"] & batch["active"]
  ticks = torch.arange(event.shape[1], device=event.device).expand_as(event)
  last = torch.where(event, ticks, -1).cummax(dim=1).values
  preceding = torch.cat((torch.full_like(last[:, :1], -1), last[:, :-1]), dim=1)
  predecessor = batch["predecessor_tick"]
  edge = predecessor >= 0
  if bool((edge & (~event | (predecessor != preceding))).any()):
    raise ValueError("Temporal labels must link consecutive observed target events")
  prior_q = batch["ik_q"].gather(
    1, predecessor.clamp_min(0)[..., None].expand(-1, -1, N)
  )
  target_delta = batch["ik_q"] - prior_q
  return event, edge, target_delta


def point_losses(policy, fk, q, elbow, batch, selected):
  q, elbow = q.flatten(0, 1), elbow.flatten(0, 1)
  q_target, q_mask, elbow_target, elbow_mask = (
    batch[key][:, selected].flatten(0, 1)
    for key in ("ik_q", "ik_mask", "ik_elbow", "elbow_mask")
  )
  pair = elbow_mask.reshape(-1, 2, 2).all(-1)
  unit = elbow.reshape(-1, 2, 2).square().sum(-1) - 1
  pos, rot, hand_mask = hand_errors(fk, q, q_target, q_mask)
  return {
    "ik": masked_mean(q, q_target, q_mask, policy.q_scale),
    "elbow": masked_mean(elbow, elbow_target, elbow_mask, squared=True),
    "elbow_unit": masked_mean(unit, torch.zeros_like(unit), pair, squared=True),
    "fk_position": masked_mean(pos, torch.zeros_like(pos), hand_mask, 0.05),
    "fk_rotation": masked_mean(rot, torch.zeros_like(rot), hand_mask, 0.25),
  }


def windows(batch, stop, width):
  for start in range(0, stop, width):
    selected = slice(start, min(start + width, stop))
    counts = {
      key: batch[key][:, selected].flatten(1).sum(1).tolist()
      for key in ("active", "event_present", "ik_mask", "elbow_mask")
    }
    counts["temporal_edges"] = (
      (batch["predecessor_tick"][:, selected] >= 0).sum(1).tolist()
    )
    yield selected, counts


def optimize(args, batch, provenance, frozen, shared, out, *, temporal):
  out.mkdir()
  policy = load_policy(args.checkpoint, args.device)
  policy.requires_grad_(False)
  policy.kinematic.requires_grad_(True)
  policy.train()
  parameters = list(policy.kinematic.parameters())
  fk = HandKinematics().to(device=args.device, dtype=torch.float32)
  optimizer = torch.optim.AdamW(
    parameters, lr=shared["learning_rate"], weight_decay=shared["weight_decay"]
  )
  config = shared | {"temporal_enabled": temporal}
  initial_q = batch["observation"][:, 0, SLICES["state_q"]][:, -N:]
  history = CausalHistory.reset(initial_q, batch["measured_elbow"][:, 0])
  previous_q = initial_q
  event, edge, target_delta = frames(batch)
  clip = shared["gradient_clip"]
  calibration = None
  trained = 0
  accepted_by_lane = torch.zeros(len(initial_q), dtype=torch.int64, device=args.device)
  exposure = dict.fromkeys(("windows", "optimizer_updates"), 0)
  with (out / "training_metrics.jsonl").open("x", buffering=1) as metrics:
    for selected, counts in windows(batch, shared["trace_ticks"], args.window_ticks):
      start, stop = selected.start, selected.stop
      point_q, point_elbow, deltas, admissions = [], [], [], []
      for tick in range(start, stop):
        _, q, elbow, admitted, history = history.step(
          policy,
          batch["observation"][:, tick],
          **{key: batch[key][:, tick] for key in STEP_KEYS},
        )
        point_q.append(q)
        point_elbow.append(elbow)
        deltas.append(q - previous_q)
        admissions.append(admitted)
        previous_q = torch.where(event[:, tick, None], q, previous_q)
        if (tick + 1) % args.kinematic_bptt == 0:
          history, previous_q = history.detach(), previous_q.detach()
      history, previous_q = history.detach(), previous_q.detach()
      admitted = torch.stack(admissions, dim=1).sum(dim=1)
      accepted_by_lane += admitted
      row = {
        "start_tick": start,
        "stop_tick": stop,
        "counts_by_lane": counts,
        "admissions_by_lane": admitted.tolist(),
        "optimizer_step": False,
        "learning_rate": optimizer.param_groups[0]["lr"],
      }
      exposure["windows"] += 1
      if sum(counts["ik_mask"]) + sum(counts["elbow_mask"]):
        terms = point_losses(
          policy,
          fk,
          torch.stack(point_q, dim=1),
          torch.stack(point_elbow, dim=1),
          batch,
          selected,
        )
        point = weighted(terms, shared["point_weights"])
        valid = edge[:, selected, None]
        interval = torch.where(valid, batch["edge_dt"][:, selected, None], DT)
        terms["joint_increment"] = masked_mean(
          torch.stack(deltas, dim=1),
          target_delta[:, selected],
          valid,
          interval * policy.v_max,
        )
        if temporal and calibration is None and sum(counts["temporal_edges"]):
          point_norm = gradient_norm(point, parameters)
          increment_norm = gradient_norm(terms["joint_increment"], parameters)
          if (
            min(point_norm, increment_norm) <= 0
            or not np.isfinite([point_norm, increment_norm]).all()
          ):
            raise RuntimeError(
              "Cannot calibrate finite temporal and pointwise gradients"
            )
          calibration = {
            "start_tick": start,
            "point_gradient_norm": point_norm,
            "increment_gradient_norm": increment_norm,
            "increment_weight": args.temporal_gradient_ratio
            * point_norm
            / increment_norm,
          }
          write_json(out / "calibration.json", calibration)
        weight = calibration["increment_weight"] if calibration is not None else 0.0
        loss = point + weight * terms["joint_increment"] if temporal else point
        if not bool(torch.isfinite(torch.stack([loss, *terms.values()])).all()):
          raise RuntimeError(f"Nonfinite Kinematic training loss at tick {start}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
        with torch.no_grad():
          before = [p.clone() for p in parameters]
          optimizer.step()
          update = (
            torch.stack(
              [
                (p - old).square().sum()
                for p, old in zip(parameters, before, strict=True)
              ]
            )
            .sum()
            .sqrt()
          )
          if not bool(torch.isfinite(update)):
            raise RuntimeError(f"Nonfinite Kinematic parameter update at tick {start}")
        trained += 1
        row.update(
          optimizer_step=True,
          gradient_norm=float(grad),
          parameter_update_norm=float(update),
          loss=float(loss.detach()),
          increment_weight=weight,
          terms={key: float(value.detach()) for key, value in terms.items()},
        )
      metrics.write(json.dumps(row, allow_nan=False) + "\n")

  if trained == 0 or (temporal and calibration is None):
    raise RuntimeError("The requested trace contained no calibrated optimizer updates")
  result_state = policy.state_dict()
  changed = [
    key
    for key, value in frozen.items()
    if not torch.equal(value, result_state[key].cpu())
  ]
  if not changed or any(not key.startswith("kinematic.") for key in changed):
    raise RuntimeError(f"Unexpected parameter changes: {changed}")
  recorded_exposure = dict(
    exposure, optimizer_updates=trained, admissions_by_lane=accepted_by_lane.tolist()
  )
  config["temporal_calibration"] = calibration
  write_json(out / "config.json", config)
  write_json(
    out / "training_exposure.json", recorded_exposure | {"training_inputs": provenance}
  )
  # Keep the export/collector contract and record this fit's actual Train split.
  parent = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  checkpoint = out / f"checkpoint_{trained:07d}.pt"
  torch.save(
    {
      "policy_contract": parent["policy_contract"],
      "joint_names": parent["joint_names"],
      "policy_state_dict": result_state,
      "optimizer_state_dict": optimizer.state_dict(),
      "stage": "dagger_supervised",
      "step": trained,
      "split": {"train": provenance["lanes"], "validation": []},
      "parent_split": parent["split"],
      "expanded_config": config,
      "training_exposure": recorded_exposure,
      "source_hashes": provenance["verified_inputs"],
      "validation_e1": None,
      "eligible_for_teacher_nominal_rollout": False,
    },
    checkpoint,
  )
  result = recorded_exposure | {
    "checkpoint": str(checkpoint),
    "checkpoint_sha256": sha256(checkpoint),
    "changed_kinematic_state_keys": changed,
    "unchanged_tensor_count": len(frozen) - len(changed),
  }
  write_json(out / "result.json", result)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in (
    "plan",
    "audit",
    "capture",
    "checkpoint",
    "frozen",
    "selection",
    "genuine",
    "arm-angle-library",
    "out",
  ):
    parser.add_argument(f"--{name}", type=Path, required=True)
  for name in ("plan-sha256", "audit-sha256"):
    parser.add_argument(f"--{name}", required=True)
  parser.add_argument(
    "--config", type=Path, default=Path("configs/mz2603_unified_policy.yaml")
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--learning-rate", type=float, default=3e-6)
  parser.add_argument("--window-ticks", type=int, default=64)
  parser.add_argument("--kinematic-bptt", type=int, default=4)
  parser.add_argument("--temporal-gradient-ratio", type=float, default=0.15)
  parser.add_argument("--max-windows", type=int)
  args = parser.parse_args()
  if (
    min(args.window_ticks, args.kinematic_bptt, args.max_windows or 1) <= 0
    or args.max_windows == 0
    or args.window_ticks % args.kinematic_bptt
    or not np.isfinite([args.learning_rate, args.temporal_gradient_ratio]).all()
    or min(args.learning_rate, args.temporal_gradient_ratio) <= 0
  ):
    parser.error(
      "Use positive update and trace bounds, with whole BPTT segments per window"
    )
  if args.out.exists():
    parser.error("Output directory already exists")
  cfg = yaml.safe_load(args.config.read_text())
  torch.set_float32_matmul_precision("highest")
  torch.manual_seed(cfg["training"]["seed"])
  with MeasuredArmAngles(
    args.arm_angle_library, CONFIG / "analytic_ik_service_node.yaml"
  ) as angle:
    batch, provenance = load_temporal_episodes(args, angle, args.device)
  stop = batch["active"].shape[1]
  if args.max_windows is not None:
    stop = min(stop, args.max_windows * args.window_ticks)
  base_weights = cfg["loss"]["base"]
  shared = {
    "study": "pilot_train_kinematic_chronological",
    "device": args.device,
    "float32_matmul_precision": torch.get_float32_matmul_precision(),
    "initial_checkpoint_sha256": sha256(args.checkpoint),
    "config_sha256": sha256(args.config),
    "trace_ticks": stop,
    "window_ticks": args.window_ticks,
    "kinematic_bptt": args.kinematic_bptt,
    "learning_rate": args.learning_rate,
    "temporal_gradient_ratio": args.temporal_gradient_ratio,
    "point_weights": {key: base_weights[key] for key in POINT_TERMS},
    "weight_decay": cfg["training"]["weight_decay"],
    "gradient_clip": cfg["training"]["gradient_clip"],
    "validation_evaluated_during_optimization": False,
  }
  args.out.mkdir(parents=True, exist_ok=False)
  write_json(args.out / "training_inputs.json", provenance)
  write_json(args.out / "paired_config.json", shared)
  phase_windows = list(windows(batch, stop, args.window_ticks))
  predecessors = batch["predecessor_tick"][:, :stop]
  np.savez_compressed(
    args.out / "training_indices.npz",
    windows=np.asarray([(window.start, window.stop) for window, _ in phase_windows]),
    active=batch["active"][:, :stop].cpu().numpy(),
    ik_mask=batch["ik_mask"][:, :stop].cpu().numpy(),
    elbow_mask=batch["elbow_mask"][:, :stop].cpu().numpy(),
    predecessor_tick=predecessors.cpu().numpy(),
    edge_dt=batch["edge_dt"][:, :stop].cpu().numpy(),
  )
  frozen = load_policy(args.checkpoint, "cpu").state_dict()
  results = {
    name: optimize(
      args, batch, provenance, frozen, shared, args.out / name, temporal=mode
    )
    for name, mode in (("pointwise", False), ("temporal", True))
  }
  counts = {
    key: [
      sum(row[key][lane] for _, row in phase_windows)
      for lane in range(len(provenance["lanes"]))
    ]
    for key in phase_windows[0][1]
  }
  if (
    results["pointwise"]["optimizer_updates"]
    != results["temporal"]["optimizer_updates"]
  ):
    raise RuntimeError("Matched arms diverged in optimizer budgets")
  write_json(
    args.out / "result.json",
    {
      "variants": results,
      "shared_exposure_by_lane": counts,
      "training_indices_sha256": sha256(args.out / "training_indices.npz"),
    },
  )


if __name__ == "__main__":
  main()
