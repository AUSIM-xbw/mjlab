"""Teacher receipt continuity, fixed source alignment and rollout gradients."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mjlab.tasks.mz2603_distillation.commands import FRAME_NAMES
from mjlab.tasks.mz2603_distillation.native import Status
from mjlab.tasks.mz2603_distillation.unified.dataset import (
  CONTRACT,
  DATA_CONTRACT,
  TEACHER_COMMIT,
  UnifiedEpisode,
)
from mjlab.tasks.mz2603_distillation.unified.observation import (
  DT,
  JOINT_NAMES,
  TICKS_NS,
  N,
)
from mjlab.tasks.mz2603_distillation.unified.rollout_objectives import (
  COMMAND_DELAY_NS,
  TeacherRolloutLabels,
  align_source_targets,
  rollout_objectives,
  sha256,
  teacher_receipts,
)


def _teacher_trace():
  now = np.arange(4) * TICKS_NS
  source = now + TICKS_NS - COMMAND_DELAY_NS
  end = np.broadcast_to(source[:, None], (len(now), N))
  a = np.broadcast_to(np.arange(1.0, 5.0)[:, None], end.shape)
  v = np.cumsum(DT * a, axis=0)
  v0 = np.vstack((np.zeros(N), v[:-1]))
  q = np.cumsum(DT * v0 + 0.5 * DT**2 * a, axis=0)
  q0 = np.vstack((np.zeros(N), q[:-1]))
  prev_a = np.vstack((np.zeros(N), a[:-1]))
  return {
    "decision_ns": now,
    "body_state_ns": np.r_[now, now[-1] + TICKS_NS],
    "command_q": q,
    "command_v": v,
    "applied_acceleration": a,
    "mpc_start_q": q0,
    "mpc_start_v": v0,
    "mpc_previous_a": prev_a,
    "mpc_start_ns": end - TICKS_NS,
    "mpc_period_ns": np.full_like(end, TICKS_NS),
    "mpc_endpoint_ns": end.copy(),
    "action_mask": np.ones_like(end, dtype=bool),
    "status": np.full_like(end, int(Status.TRACKING)),
  }


def test_teacher_receipts_check_fixed_clock_and_previous_applied_command():
  data = _teacher_trace()
  data["mpc_previous_a"][2, 7] = -1  # The preceding applied command is mismatched.
  data["mpc_endpoint_ns"][3, 4] += TICKS_NS
  genuine, links, stamps = teacher_receipts(data)
  assert genuine.tolist() == [True, True, True, False]
  assert links.tolist() == [False, True, False, True]
  np.testing.assert_array_equal(
    stamps, data["decision_ns"] + TICKS_NS - COMMAND_DELAY_NS
  )


def test_original_source_alignment_keeps_only_arrived_valid_intervals():
  stamps = np.array([-5, 195, 395, 995]) * 100_000  # Off the 5 ms decision grid.
  arrivals = np.array([0, 250, 700, 1000]) * 100_000
  pose = np.zeros((len(stamps), 2, 7))
  pose[..., 6] = 1
  pose[1, 0, 0] = 2.0
  pose[1, 0, 5:] = -np.sqrt(0.5)  # Negated quaternion still takes the shortest arc.
  valid = np.ones((len(stamps), 2), dtype=bool)
  valid[1, 1] = False
  source = np.array([-10, -5, 95, 195, 295, 495, 995, 1005]) * 100_000
  now = source + COMMAND_DELAY_NS - TICKS_NS
  position, rotation, keep = align_source_targets(
    stamps, arrivals, pose, valid, now, source
  )
  assert keep.tolist() == [
    [False, False],
    [True, True],
    [True, False],
    [True, False],
    [False, False],
    [False, False],
    [True, True],
    [False, False],
  ]
  np.testing.assert_allclose(position[2, 0], [1, 0, 0])
  np.testing.assert_allclose(rotation[2, 0, :, 0], [np.sqrt(0.5), np.sqrt(0.5), 0])


def test_counterfactual_trajectory_cannot_load_as_executed_teacher(tmp_path):
  manifest = tmp_path / "manifest.json"
  manifest.write_text(
    json.dumps(
      {
        "data_contract": DATA_CONTRACT,
        "policy_contract": CONTRACT,
        "joint_names": JOINT_NAMES,
        "control_period_ns": TICKS_NS,
        "provenance": {"teacher_commit": TEACHER_COMMIT},
        "episodes": [
          {
            "status": "accepted",
            "split": "train",
            "source_sha256": "dagger-source",
            "data_source": "dagger",
          },
        ],
      }
    )
  )
  labels = TeacherRolloutLabels(manifest)
  with pytest.raises(ValueError, match="executed Teacher rollout cohort"):
    labels.for_episode(SimpleNamespace(split="train", source_sha256="dagger-source"))


def test_loaded_delay_targets_are_in_the_absolute_joint_clock(tmp_path):
  data = _teacher_trace()
  origin = 1_786_000_000_000_000_000
  data["target_origin_ns"] = np.asarray(origin, dtype=np.int64)
  pack = tmp_path / "packed.npz"
  np.savez(pack, **data)
  episode = UnifiedEpisode(pack, "train", "fixture", data)
  expected = origin + data["decision_ns"] + TICKS_NS - COMMAND_DELAY_NS
  pose = np.zeros((len(episode), 3, 7))
  pose[..., -1] = 1
  source = tmp_path / "input.npz"
  np.savez(
    source,
    frame_names=FRAME_NAMES,
    frame_id="base_link",
    original_target_stamp_ns=expected,
    original_target_available_ns=expected,
    original_poses=pose,
    original_target_valid=np.ones((len(episode), 3), dtype=bool),
  )
  digits = sha256(source)
  manifest = tmp_path / "manifest.json"
  manifest.write_text(
    json.dumps(
      {
        "data_contract": DATA_CONTRACT,
        "policy_contract": CONTRACT,
        "joint_names": JOINT_NAMES,
        "control_period_ns": TICKS_NS,
        "provenance": {"teacher_commit": TEACHER_COMMIT},
        "episodes": [
          {
            "status": "accepted",
            "split": "train",
            "source_sha256": episode.source_sha256,
            "sha256": sha256(pack),
            "source_input": str(source),
            "input_sha256": digits,
            "teacher_metrics": {
              "failure": None,
              "ticks": len(episode),
              "expected_ticks": len(episode),
              "input_sha256": digits,
            },
          }
        ],
      }
    )
  )
  labels = TeacherRolloutLabels(manifest).for_episode(episode)
  np.testing.assert_array_equal(labels["delay_target_source_ns"], expected)
  assert labels["delay_target_valid"].all()


def _linear_hand_fk(q):
  yaw = q[:, 6:8]
  s, c = yaw.sin(), yaw.cos()
  zero, one = torch.zeros_like(yaw), torch.ones_like(yaw)
  rotation = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), dim=-1)
  rotation = rotation.reshape(-1, 2, 3, 3)
  return q[:, :6].reshape(-1, 2, 3), rotation


def test_rollouts_require_an_unbroken_prefix_and_keep_fk_gradients():
  count, horizon = 3, 40
  ticks = (torch.arange(horizon, dtype=torch.int64)[None] * TICKS_NS).repeat(count, 1)
  ticks[1, 7:] += TICKS_NS
  policy = SimpleNamespace(q_scale=torch.ones(N), v_scale=torch.ones(N))
  receipts = torch.full((count, horizon, 3, N), 0.1, requires_grad=True)
  clean = torch.ones((count, horizon), dtype=torch.bool)
  clean[2] = False  # Counterfactual actions cannot label integrated Student receipts.
  links = torch.ones_like(clean)
  links[0, 23] = False
  command = torch.zeros((count, horizon, N))
  command[2] = torch.nan
  delayed_source = ticks + TICKS_NS - COMMAND_DELAY_NS
  delayed_source[0, 0] += 1  # Wrong source stamp despite a valid pose.
  pos = torch.zeros((count, horizon, 2, 3))
  rot = torch.eye(3).expand(count, horizon, 2, 3, 3).clone()
  pos[:, :, 1] = torch.nan
  rot[:, :, 1] = torch.nan
  target_valid = torch.zeros((count, horizon, 2), dtype=torch.bool)
  target_valid[..., 0] = True
  batch = {
    "now_ns": ticks,
    "active": torch.ones_like(clean),
    "genuinely_executed_teacher": clean,
    "teacher_receipt_link": links,
    "action_mask": torch.ones_like(command, dtype=torch.bool),
    "command_q": command,
    "command_v": command,
    "delay_target_source_ns": delayed_source,
    "delay_target_position": pos,
    "delay_target_rotation": rot,
    "delay_target_valid": target_valid,
  }
  losses, exposure = rollout_objectives(policy, _linear_hand_fk, receipts, batch)
  assert exposure == {
    "rollout_windows_4": 2,
    "rollout_windows_10": 1,
    "rollout_windows_20": 1,
    "rollout_windows_40": 0,
    "command_fk_receipts": 80,
    "delay_aware_hands": 79,
  }
  torch.testing.assert_close(losses["rollout_q_4"], torch.tensor(0.005))
  assert float(losses["rollout_q_40"].detach()) == 0
  assert float(losses["command_fk_position"].detach()) > 0
  assert float(losses["delay_aware_position"].detach()) > 0
  assert float(losses["command_fk_rotation"].detach()) > 0
  assert float(losses["delay_aware_rotation"].detach()) > 0
  rotation_gradient = torch.autograd.grad(
    losses["delay_aware_rotation"], receipts, retain_graph=True
  )[0]
  assert rotation_gradient[..., 6].abs().sum() > 0
  assert rotation_gradient[..., 7].abs().sum() == 0  # Right hand's target is missing.
  sum(losses.values()).backward()
  assert receipts.grad is not None and torch.isfinite(receipts.grad).all()
  assert receipts.grad[0, 3, :2].abs().sum() > 0
  assert torch.count_nonzero(receipts.grad[2]) == 0

  losses, exposure = rollout_objectives(
    policy,
    _linear_hand_fk,
    receipts,
    batch | {"delay_target_valid": torch.zeros_like(target_valid)},
  )
  assert exposure["delay_aware_hands"] == 0
  assert float(losses["delay_aware_position"].detach()) == 0
