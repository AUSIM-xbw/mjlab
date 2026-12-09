"""Compare Teacher-forced and Student-owned IK state on full Validation episodes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_unified_policy import load_split, sha256

from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES as S
from mjlab.tasks.mz2603_distillation.unified.observation import N
from mjlab.tasks.mz2603_distillation.unified.pretraining import Metrics, hand_errors
from mjlab.tasks.mz2603_distillation.unified.student_history import CausalHistory

COLUMNS = (
  "observation",
  "event_present",
  "feedback_fresh",
  "reseed",
  "source_ns",
  "target_arrival_ns",
  "decision_ns",
  "ik_q",
  "ik_mask",
)


def prepare(episodes, angle, device, *, start=0, stop=None):
  max_ticks = max(map(len, episodes))
  stop = max_ticks if stop is None else stop
  if not 0 <= start < stop <= max_ticks:
    raise ValueError("Replay tick block must be inside the padded episode length")
  ticks = np.arange(start, stop)
  active = ticks[None, :] < np.array(list(map(len, episodes)))[:, None]
  positions = [np.minimum(ticks, len(ep) - 1) for ep in episodes]
  tensor = {}
  for name in COLUMNS:
    rows = [
      ep.arrays[name][indices] for ep, indices in zip(episodes, positions, strict=True)
    ]
    tensor[name] = torch.from_numpy(np.stack(rows)).to(device)
  angles = []
  for ep, indices in zip(episodes, positions, strict=True):
    begin, end = int(indices[0]), int(indices[-1]) + 1
    measured = np.stack([angle(q) for q in ep.arrays["state_q"][begin:end]])
    angles.append(measured[indices - begin])
  tensor["measured_elbow"] = torch.from_numpy(np.stack(angles)).to(device)
  tensor["active"] = torch.from_numpy(active).to(device)
  origin = torch.tensor(
    [int(ep.arrays["target_origin_ns"]) for ep in episodes], device=device
  )
  tensor["decision_ns"] += origin[:, None]
  return tensor


def score(fk, predicted, batch):
  mask = batch["ik_mask"] & batch["active"][..., None]
  result = Metrics()
  residual = predicted - batch["ik_q"]
  result.add("ik_rad", residual, mask)
  result.add("waist_yaw_rad", residual[..., 0], mask[..., 0])
  result.add("waist_pitch_rad", residual[..., 1], mask[..., 1])
  for b in range(predicted.shape[0]):
    p, r, valid = hand_errors(fk, predicted[b], batch["ik_q"][b], mask[b])
    for i, hand in enumerate(("left", "right")):
      result.add(f"{hand}_fk_mm", p[:, i] * 1000, valid[:, i])
      result.add(f"{hand}_fk_deg", torch.rad2deg(r[:, i]), valid[:, i])
  delta = predicted.diff(dim=1)
  adjacent = batch["active"][:, 1:] & batch["active"][:, :-1]
  result.add("adjacent_ik_delta_rad", delta, adjacent[..., None])
  result.add(
    "adjacent_ik_delta_error_rad", residual.diff(dim=1), mask[:, 1:] & mask[:, :-1]
  )
  return result.summary()


@torch.no_grad()
def replay_block(
  policy, batch, *, keep_observations, keep_reference_inputs, history=None
):
  """Replay a contiguous block, retaining the exact independent lane histories."""
  b, t, _ = batch["observation"].shape
  if history is None:
    seed = batch["observation"][:, 0, S["state_q"]].reshape(b, 4, N)[:, -1]
    history = CausalHistory.reset(seed, batch["measured_elbow"][:, 0])
  raw, held, admits, observations = [], [], [], []
  reference = []
  for i in range(t):
    observation, q, elbow, admitted, history = history.step(
      policy,
      batch["observation"][:, i],
      now_ns=batch["decision_ns"][:, i],
      source_ns=batch["source_ns"][:, i],
      arrival_ns=batch["target_arrival_ns"][:, i],
      event_present=batch["event_present"][:, i],
      feedback_fresh=batch["feedback_fresh"][:, i],
      reseed=batch["reseed"][:, i],
      measured_elbow=batch["measured_elbow"][:, i],
      active=batch["active"][:, i],
    )
    raw.append(q)
    held.append(history.state.q[:, -1])
    admits.append(admitted)
    if keep_observations:
      observations.append(observation)
    if keep_reference_inputs:
      reference.append(policy.current_node(observation, q, elbow, admitted))
  return (
    torch.stack(raw, 1),
    torch.stack(held, 1),
    torch.stack(admits, 1),
    torch.stack(observations, 1) if observations else None,
    tuple(torch.stack(values, 1) for values in zip(*reference, strict=True)),
    history,
  )


def replay(policy, batch, *, keep_observations=False):
  """Replay Kinematic history with the existing four diagnostic outputs."""
  raw, held, admitted, observations, _, _ = replay_block(
    policy, batch, keep_observations=keep_observations, keep_reference_inputs=False
  )
  return raw, held, admitted, observations


def replay_reference_inputs(policy, batch):
  """Return the Reference inputs selected by the same gate as the runtime."""
  raw, _, admitted, observations, current_ik, _ = replay_block(
    policy, batch, keep_observations=True, keep_reference_inputs=True
  )
  assert observations is not None
  return observations, raw, admitted, current_ik


@torch.inference_mode()
def evaluate(policy, episodes, angle, device, *, batch=None):
  batch = prepare(episodes, angle, device) if batch is None else batch
  raw, held, admits, _ = replay(policy, batch)
  fk = HandKinematics().to(device=device, dtype=torch.float32)
  forced_q = policy.predict_ik(batch["observation"].flatten(0, 1))[0].reshape_as(raw)
  metrics = {
    "teacher_forced": score(fk, forced_q, batch),
    "student_raw_candidate": score(fk, raw, batch),
    "student_admitted_or_held": score(fk, held, batch),
    "decisions": int(batch["active"].sum().cpu()),
    "eligible_pose_events": int((batch["active"] & batch["event_present"]).sum().cpu()),
    "student_admitted": int(admits.sum().cpu()),
    "per_recording": [
      {
        "recording": ep.path.name,
        "decisions": len(ep),
        "admitted": int(admits[b, : len(ep)].sum()),
      }
      for b, ep in enumerate(episodes)
    ],
  }
  return metrics, (forced_q, raw, held, admits)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("packs", nargs="+", type=Path)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--arm-angle-library", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--device", default="cuda:0")
  p.add_argument(
    "--matmul-precision",
    default="highest",
    choices=("highest", "high"),
    help="Use high to reproduce the Kinematic trainer's CUDA Validation scores.",
  )
  args = p.parse_args()
  torch.set_float32_matmul_precision(args.matmul_precision)
  episodes, _ = load_split(args.packs, "validation")
  policy = load_policy(args.checkpoint, args.device)
  args.out.mkdir(parents=True, exist_ok=False)
  with MeasuredArmAngles(
    args.arm_angle_library, CONFIG / "analytic_ik_service_node.yaml"
  ) as angle:
    metrics, traces = evaluate(policy, episodes, angle, args.device)
  metrics["checkpoint_sha256"] = sha256(args.checkpoint)
  metrics["matmul_precision"] = args.matmul_precision
  (args.out / "metrics.json").write_text(
    json.dumps(metrics, indent=2, allow_nan=False) + "\n"
  )
  for b, ep in enumerate(episodes):
    np.savez_compressed(
      args.out / ep.path.name,
      decision_ns=ep.arrays["decision_ns"],
      source_ns=ep.arrays["source_ns"],
      target_q=ep.arrays["ik_q"],
      valid=ep.arrays["ik_mask"],
      **{
        k: x[b, : len(ep)].cpu().numpy()
        for k, x in zip(
          ("teacher_forced_q", "student_candidate_q", "student_held_q", "admitted"),
          traces,
          strict=True,
        )
      },
    )


if __name__ == "__main__":
  main()
