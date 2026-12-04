"""Check collection, behavior cloning, and rollout on MZ2603 with a smoke oracle."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES, TeleopTrajectory
from mjlab.tasks.mz2603_distillation.learning import (
  OBS_DIM,
  STATE_DIM,
  TARGET_DIM,
  Policy,
  train,
)

SOURCE = "joint_reference_pd_smoke"


def read_reference(file: Path, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
  with np.load(file, allow_pickle=False) as data:
    names = tuple(data["joint_names"])
    columns = [names.index(name) for name in JOINT_NAMES]
    return data["q"][ids][..., columns], data["dq"][ids][..., columns]


def new_env(
  file: Path, ids: list[int], device: str
) -> tuple[ManagerBasedRlEnv, TeleopTrajectory]:
  cfg = make_mz2603_distillation_env_cfg(str(file), num_envs=len(ids), auto_reset=False)
  env = ManagerBasedRlEnv(cfg, device=device)
  command = env.command_manager.get_term("teleop")
  assert isinstance(command, TeleopTrajectory)
  command.queue_trajectories(
    torch.arange(len(ids), device=device), torch.tensor(ids, device=device)
  )
  return env, command


def actor(observations: dict) -> torch.Tensor:
  result = observations["actor"]
  assert isinstance(result, torch.Tensor)
  return result


@torch.inference_mode()
def collect(
  file: Path, ids: list[int], steps: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
  q_ref, dq_ref = (torch.as_tensor(x, device=device) for x in read_reference(file, ids))
  env, command = new_env(file, ids, device)
  try:
    if not 1 <= steps <= command.trajectory_steps:
      raise ValueError("Requested steps must fit within one trajectory")
    obs, _ = env.reset()
    rows = torch.arange(len(ids), device=device)
    observations, accelerations = [], []
    for step in range(steps):
      feedback = actor(obs)[:, -STATE_DIM:]
      frame = command.frame_ids
      q_error = q_ref[rows, frame] - feedback[:, :16]
      dq_error = dq_ref[rows, frame] - feedback[:, 16:32]
      # This deterministic oracle checks the wiring. Its labels are not IK+MPC labels.
      action = (80.0 * q_error + 10.0 * dq_error).clamp(-30.0, 30.0)
      observations.append(actor(obs).cpu().clone())
      accelerations.append(action.cpu().clone())
      obs, _, done, truncated, _ = env.step(action)
      if (done | truncated).any() and step + 1 < steps:
        raise RuntimeError("Unexpected termination during data collection")
    return torch.stack(observations, dim=1), torch.stack(accelerations, dim=1)
  finally:
    env.close()


@torch.inference_mode()
def rollout(
  policy: Policy, file: Path, trajectory_id: int, steps: int, device: str
) -> dict:
  env, _ = new_env(file, [trajectory_id], device)
  try:
    obs, _ = env.reset()
    policy = policy.eval().to(device)
    errors, actions = [], []
    for _ in range(steps):
      x = actor(obs)
      action = policy(x).clamp(-30, 30)
      obs, _, _, _, _ = env.step(action)
      state = x[:, -TARGET_DIM:].reshape(3, 7)
      target = x[:, :TARGET_DIM].reshape(3, 7)
      errors.append(torch.linalg.vector_norm(state[:, :3] - target[:, :3], dim=1).cpu())
      actions.append(action.cpu())
    errors = torch.stack(errors)
    actions = torch.stack(actions)
    if not torch.isfinite(errors).all() or not torch.isfinite(actions).all():
      raise RuntimeError("Nonfinite closed-loop smoke rollout")
    return {
      "trajectory_id": trajectory_id,
      "steps": steps,
      "seconds": steps / 200,
      "position_mae_m": errors.mean(dim=0).tolist(),
      "max_abs_action_rad_s2": float(actions.abs().max()),
    }
  finally:
    env.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--trajectory-file", type=Path, required=True)
  parser.add_argument("--out-root", type=Path, required=True)
  parser.add_argument("--run-id", required=True)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--steps", type=int, default=200)
  parser.add_argument("--epochs", type=int, default=8)
  parser.add_argument("--train-ids", type=int, nargs="+", default=[35, 90, 202, 229])
  parser.add_argument("--validation-ids", type=int, nargs="+", default=[130, 240])
  args = parser.parse_args()
  if (
    args.epochs < 1
    or set(args.train_ids) & set(args.validation_ids)
    or Path(args.run_id).name != args.run_id
    or args.run_id in {"", ".", ".."}
  ):
    parser.error("Use distinct data splits, positive epochs and a simple run ID")
  torch.manual_seed(2603)
  data = args.out_root / "data" / args.run_id
  logs = args.out_root / "logs" / args.run_id
  data.mkdir(parents=True)
  logs.mkdir(parents=True, exist_ok=True)
  ids = [*args.train_ids, *args.validation_ids]
  print(f"Smoke oracle={SOURCE}; trajectories={ids}; steps={args.steps}", flush=True)
  obs, labels = collect(args.trajectory_file, ids, args.steps, args.device)
  if obs.shape[-1] != OBS_DIM or labels.shape[-1] != len(JOINT_NAMES):
    raise RuntimeError("Unexpected MZ2603 observation or action shape")
  # Leave inference mode before DataLoader tensors enter autograd.
  obs, labels = obs.clone(), labels.clone()
  np.savez_compressed(
    data / "smoke_samples.npz",
    obs=obs.numpy(),
    acceleration_labels=labels.numpy(),
    trajectory_ids=np.asarray(ids),
    train_trajectory_count=len(args.train_ids),
    joint_names=np.asarray(JOINT_NAMES),
    policy_hz=200,
    label_source=SOURCE,
  )
  print(
    f"Collected observations {tuple(obs.shape)}, labels {tuple(labels.shape)}",
    flush=True,
  )
  train(
    obs,
    labels,
    len(args.train_ids),
    args.epochs,
    logs,
    teacher_source=SOURCE,
    checkpoint="smoke_policy.pt",
  )
  policy = Policy()
  policy.load_state_dict(
    torch.load(logs / "smoke_policy.pt", weights_only=True)["policy"]
  )
  result = rollout(
    policy, args.trajectory_file, args.validation_ids[0], args.steps, args.device
  )
  result["teacher_source"] = SOURCE
  (logs / "rollout.json").write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result), flush=True)


if __name__ == "__main__":
  main()
