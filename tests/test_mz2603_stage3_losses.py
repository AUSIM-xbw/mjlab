"""Check the Stage 3 supervision on the installed robot and unmodified policy."""

from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.tasks.mz2603_distillation.commands import FRAME_BODIES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.losses import policy_tick
from mjlab.tasks.mz2603_distillation.observations import CONTROL_DIM, EVENT_DIM
from mjlab.tasks.mz2603_distillation.policy import RecurrentPreviewPolicy
from mjlab.tasks.mz2603_distillation.stage3_losses import (
  HandKinematics,
  ResponseTargets,
  consistency_residual,
  consistency_terms,
  paired_response,
  rotation_distance,
)


def test_hand_fk_matches_mujoco_including_waist_and_hinge_axes():
  fk = HandKinematics()
  model = get_spec(hold_roll=True).compile()
  data = mujoco.MjData(model)
  ii = [model.joint(name).id for name in JOINT_NAMES]
  hands = [model.body(name).id for name in FRAME_BODIES[1:3]]
  addr = model.jnt_qposadr[ii]
  q = np.random.default_rng(12).uniform(*model.jnt_range[ii].T, size=(20, 16))
  position, rotation = fk(torch.from_numpy(q))
  for i, values in enumerate(q):
    data.qpos[addr] = values
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(position[i].numpy(), data.xpos[hands], atol=2e-12)
    np.testing.assert_allclose(
      rotation[i].numpy(), data.xmat[hands].reshape(2, 3, 3), atol=2e-12
    )


def test_fk_loss_gradients_and_identical_rotation():
  fk = HandKinematics()
  q = torch.linspace(-0.3, 0.4, 16, dtype=torch.float64).reshape(1, -1)
  p0, r0 = fk(q + 0.03)

  def objective(q):
    p, r = fk(q)
    return (p - p0).square().sum() + rotation_distance(r, r0).square().sum()

  assert torch.autograd.gradcheck(objective, q.requires_grad_())
  _, r = fk(q)
  identity = rotation_distance(r, r.detach())
  assert torch.allclose(identity, torch.zeros_like(identity), atol=1e-14)
  identity.square().sum().backward()
  assert q.grad is not None and q.grad.isfinite().all()


def test_reference_consistency_retains_teacher_residual_and_masks_holes():
  q = torch.tensor([0.0, 0.005, float("nan"), 0.0])[:, None]
  v = torch.tensor([0.5, 0.5, float("nan"), 0.5])[:, None]
  mask = torch.tensor([True, True, False, True])[:, None]
  batch = {"ref_q": q, "ref_v": v, "ref_mask": mask}
  assert consistency_residual(q, v)[0].item() == 0.5
  predicted = torch.nan_to_num(q).requires_grad_()
  velocity = torch.nan_to_num(v).requires_grad_()
  output = SimpleNamespace(reference_position=predicted, reference_velocity=velocity)
  loss, count = consistency_terms(output, batch, 1.0)
  assert count.item() == 1 and loss.item() == 0.0
  output.reference_position = predicted + torch.tensor([[0.0], [0.0025], [7.0], [8.0]])
  loss, count = consistency_terms(output, batch, 1.0)
  torch.testing.assert_close(loss, torch.tensor([0.125]))
  loss.sum().backward()
  assert predicted.grad is not None and velocity.grad is not None
  assert predicted.grad.isfinite().all() and velocity.grad.isfinite().all()
  assert predicted.grad[2:].count_nonzero() == velocity.grad[2:].count_nonzero() == 0


def test_response_branches_do_not_change_normal_recurrent_history():
  torch.manual_seed(23)
  model = RecurrentPreviewPolicy(hidden=32, width=32, heads=4, attention_layers=1)
  initial = model.initial_state(torch.zeros(2, 16))
  control = torch.randn(2, 2, CONTROL_DIM)
  clocks = np.tile([0, 5_000_000], (2, 1))
  batch = {
    "control": control.clone(),
    "events": torch.randn(2, 2, 1, EVENT_DIM),
    "stamps": clocks[..., None],
    "arrivals": clocks[..., None],
    "event_mask": np.ones((2, 2, 1), bool),
    "decision": clocks,
    "active": np.ones((2, 2), bool),
  }
  _, prior = policy_tick(model, batch, 0, initial)
  original, normal = policy_tick(model, batch, 1, prior)
  targets = ResponseTargets(
    np.array([0, 1]),
    np.array([2, 26]),
    np.array([0.005, 0.05]),
    np.zeros(2),
    np.zeros((2, 16), bool),
  )
  measured = paired_response(model, batch, 1, prior, targets)
  side = []
  for sign in (1, -1):
    x = control[:, 1].clone()
    x[[0, 1], targets.columns] += sign * torch.tensor(targets.deltas, dtype=x.dtype)
    out, _ = policy_tick(model, batch, 1, prior, x)
    side.append(out.acceleration)
  expected = (side[0] - side[1]) / torch.tensor(
    targets.deltas[:, None] * 2, dtype=measured.dtype
  )
  torch.testing.assert_close(measured, expected, rtol=1e-3, atol=5e-5)
  after, unchanged = policy_tick(model, batch, 1, prior)
  torch.testing.assert_close(after.acceleration, original.acceleration, rtol=0, atol=0)
  torch.testing.assert_close(unchanged.control, normal.control, rtol=0, atol=0)
  torch.testing.assert_close(batch["control"], control, rtol=0, atol=0)
  measured.square().sum().backward()
  grad = model.control_gru.weight_hh.grad
  assert grad is not None and grad.norm() > 0
