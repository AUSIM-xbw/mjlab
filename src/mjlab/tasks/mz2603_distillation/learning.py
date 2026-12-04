"""MZ2603 policy normalization and trajectory-split behavior cloning."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .commands import JOINT_NAMES

TARGET_DIM = 21
STATE_DIM = 53
HISTORY = 4
OBS_DIM = TARGET_DIM + STATE_DIM * HISTORY


class Policy(nn.Module):
  obs_mean: torch.Tensor
  obs_scale: torch.Tensor
  action_scale: torch.Tensor
  quaternion_anchor: torch.Tensor

  def __init__(self) -> None:
    super().__init__()
    self.register_buffer("obs_mean", torch.zeros(OBS_DIM))
    self.register_buffer("obs_scale", torch.ones(OBS_DIM))
    self.register_buffer("action_scale", torch.ones(len(JOINT_NAMES)))
    self.register_buffer("quaternion_anchor", torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3))
    self.net = nn.Sequential(
      nn.Linear(OBS_DIM, 256),
      nn.SiLU(),
      nn.Linear(256, 256),
      nn.SiLU(),
      nn.Linear(256, 128),
      nn.SiLU(),
      nn.Linear(128, len(JOINT_NAMES)),
    )

  def fit_normalization(self, obs: torch.Tensor, labels: torch.Tensor) -> None:
    target = obs[:, :TARGET_DIM].reshape(-1, 3, 7)
    state = obs[:, TARGET_DIM:].reshape(-1, HISTORY, STATE_DIM)
    measured = state[..., 32:].reshape(-1, 3, 7)
    positions = torch.cat((target[..., :3], measured[..., :3]), dim=0)
    joint_mean = state[..., :32].mean(dim=(0, 1))
    joint_scale = state[..., :32].std(dim=(0, 1), correction=0)
    joint_scale = torch.maximum(
      joint_scale, joint_scale.new_tensor([0.01] * 16 + [0.1] * 16)
    )
    pose_mean = target.new_zeros((3, 7))
    pose_scale = target.new_ones((3, 7))
    pose_mean[:, :3] = positions.mean(dim=0)
    pose_scale[:, :3] = positions.std(dim=0, correction=0).clamp_min(0.01)
    self.obs_mean.copy_(
      torch.cat(
        (
          pose_mean.flatten(),
          torch.cat((joint_mean, pose_mean.flatten())).repeat(HISTORY),
        )
      )
    )
    self.obs_scale.copy_(
      torch.cat(
        (
          pose_scale.flatten(),
          torch.cat((joint_scale, pose_scale.flatten())).repeat(HISTORY),
        )
      )
    )
    self.quaternion_anchor.copy_(target[0, :, 3:])
    self.action_scale.copy_(torch.quantile(labels.abs(), 0.95, dim=0).clamp_min(1.0))

  def normalized_action(self, obs: torch.Tensor) -> torch.Tensor:
    target = obs[:, :TARGET_DIM].reshape(-1, 1, 3, 7)
    state = obs[:, TARGET_DIM:].reshape(-1, HISTORY, STATE_DIM)
    measured = state[..., 32:].reshape(-1, HISTORY, 3, 7)
    poses = torch.cat((target, measured), dim=1)
    quaternion = poses[..., 3:]
    sign = torch.where(
      (quaternion * self.quaternion_anchor).sum(dim=-1, keepdim=True) < 0, -1, 1
    )
    poses = torch.cat((poses[..., :3], quaternion * sign), dim=-1).flatten(2)
    corrected = torch.cat(
      (
        poses[:, 0],
        torch.cat((state[..., :32], poses[:, 1:]), dim=-1).flatten(1),
      ),
      dim=-1,
    )
    return self.net((corrected - self.obs_mean) / self.obs_scale)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.normalized_action(obs) * self.action_scale


def train(
  obs: torch.Tensor,
  labels: torch.Tensor,
  train_count: int,
  epochs: int,
  logs: Path,
  *,
  teacher_source: str,
  checkpoint: str = "policy.pt",
) -> Policy:
  x_train, x_val = obs[:train_count].flatten(0, 1), obs[train_count:].flatten(0, 1)
  y_train, y_val = (
    labels[:train_count].flatten(0, 1),
    labels[train_count:].flatten(0, 1),
  )
  policy = Policy()
  policy.fit_normalization(x_train, y_train)
  optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-4)
  loss_fn = nn.HuberLoss()
  loader = DataLoader(TensorDataset(x_train, y_train), batch_size=512, shuffle=True)
  with (logs / "metrics.jsonl").open("w") as handle:
    for epoch in range(1, epochs + 1):
      total = 0.0
      for x, y in loader:
        loss = loss_fn(policy.normalized_action(x), y / policy.action_scale)
        if not torch.isfinite(loss):
          raise RuntimeError("Training produced a nonfinite loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * len(x)
      with torch.no_grad():
        mae = float((policy(x_val) - y_val).abs().mean())
      metrics = {
        "epoch": epoch,
        "train_huber": total / len(x_train),
        "validation_mae_rad_s2": mae,
      }
      print(json.dumps(metrics), flush=True)
      handle.write(json.dumps(metrics) + "\n")
      handle.flush()
  torch.save(
    {
      "policy": policy.state_dict(),
      "teacher_source": teacher_source,
      "obs_dim": OBS_DIM,
      "joint_names": JOINT_NAMES,
      "policy_hz": 200,
    },
    logs / checkpoint,
  )
  return policy
