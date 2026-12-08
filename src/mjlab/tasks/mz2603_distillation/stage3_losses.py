"""Training-only kinematic, preview consistency, and control response objectives."""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec

from .commands import CONTROL_NS, FRAME_BODIES, JOINT_NAMES
from .losses import masked_terms
from .policy import PolicyState


class HandKinematics(nn.Module):
  """Differentiable base_link FK of both hands in the installed locked-roll model."""

  indices: torch.Tensor
  offset: torch.Tensor
  pivot: torch.Tensor
  rotation: torch.Tensor
  skew: torch.Tensor
  skew_squared: torch.Tensor
  reference: torch.Tensor
  identity: torch.Tensor

  def __init__(self):
    super().__init__()
    model = get_spec(hold_roll=True).compile()
    base, *hands = (model.body(name).id for name in FRAME_BODIES[:3])
    chains = []
    for hand in hands:
      chain = []
      body = hand
      while body != base:
        if body == 0:
          raise ValueError("Hand frame is outside the base_link subtree")
        chain.append(body)
        body = model.body_parentid[body]
      chains.append(chain[::-1])
    # Fixed bodies can make either chain longer. Identity steps leave the
    # shorter chain's endpoint unchanged.
    depth = max(map(len, chains))
    n = len(JOINT_NAMES)
    offset = np.zeros((depth, 2, 3))
    pivot = np.zeros_like(offset)
    rot = np.tile(np.eye(3), (depth, 2, 1, 1))
    skew = np.zeros_like(rot)
    ref = np.zeros((depth, 2))
    indices = np.full((depth, 2), n, dtype=np.int64)
    seen = set()
    for side, chain in enumerate(chains):
      for i, body in enumerate(chain):
        offset[i, side] = model.body_pos[body]
        mujoco.mju_quat2Mat(rot[i, side].reshape(9), model.body_quat[body])
        if not model.body_jntnum[body]:
          continue
        j = model.body_jntadr[body]
        name = model.joint(j).name
        if (
          model.body_jntnum[body] != 1
          or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE
        ):
          raise ValueError(f"Expected one hinge in the hand chain at {name}")
        if name == "Waist3_Joint":
          if model.qpos0[model.jnt_qposadr[j]] != 0:
            raise ValueError("Expected zero roll in the hand FK model")
          continue
        indices[i, side] = JOINT_NAMES.index(name)
        seen.add(name)
        ref[i, side] = model.qpos0[model.jnt_qposadr[j]]
        pivot[i, side] = model.jnt_pos[j]
        x, y, z = model.jnt_axis[j]
        skew[i, side] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
    if seen != set(JOINT_NAMES):
      raise ValueError("Policy joints differ from the locked-roll hand kinematic tree")
    self.register_buffer("indices", torch.from_numpy(indices))
    self.register_buffer("offset", torch.from_numpy(offset))
    self.register_buffer("pivot", torch.from_numpy(pivot))
    self.register_buffer("rotation", torch.from_numpy(rot))
    self.register_buffer("skew", torch.from_numpy(skew))
    self.register_buffer("skew_squared", torch.from_numpy(skew @ skew))
    self.register_buffer("reference", torch.from_numpy(ref))
    self.register_buffer("identity", torch.eye(3, dtype=torch.float64))

  def forward(self, q):
    # URDF geometry is static. Only the hinge rotations depend on q.
    theta = F.pad(q, (0, 1))[..., self.indices] - self.reference
    theta = theta[..., None, None]
    hinge = (
      self.identity + theta.sin() * self.skew + (1 - theta.cos()) * self.skew_squared
    )
    relative_rotation = self.rotation @ hinge
    pivot_shift = self.pivot[..., None] - hinge @ self.pivot[..., None]
    relative_position = self.offset + (self.rotation @ pivot_shift).squeeze(-1)
    position = relative_position[..., 0, :, :]
    rotation = relative_rotation[..., 0, :, :, :]
    for i in range(1, self.indices.shape[0]):
      position = position + (rotation @ relative_position[..., i, :, :, None]).squeeze(
        -1
      )
      rotation = rotation @ relative_rotation[..., i, :, :, :]
    return position, rotation


def rotation_distance(predicted, target):
  """Geodesic angle in radians with finite gradients at identical rotations."""
  relative = target.transpose(-2, -1) @ predicted
  skew = relative - relative.transpose(-2, -1)
  sin = 0.5 * torch.linalg.vector_norm(
    torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), dim=-1), dim=-1
  )
  cos = 0.5 * (relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1)
  return torch.atan2(sin, cos)


def consistency_residual(q, v):
  return q.diff(dim=-2) / (CONTROL_NS / 1e9) - 0.5 * (v[..., 1:, :] + v[..., :-1, :])


def consistency_terms(output, batch, scale):
  # reference_labels() matches integer clock slots to the native reference
  # grid. Taking adjacent valid slots therefore spans exactly one 5 ms step.
  mask = batch["ref_mask"]
  adjacent = mask[..., 1:, :] & mask[..., :-1, :]
  # Compute differences of errors first to reduce floating point cancellation.
  q_error = output.reference_position - batch["ref_q"]
  v_error = output.reference_velocity - batch["ref_v"]
  error = consistency_residual(q_error, v_error)
  return masked_terms(torch.zeros_like(error), -error, adjacent, scale)


@dataclass(frozen=True)
class ResponseTargets:
  lanes: np.ndarray
  columns: np.ndarray
  deltas: np.ndarray
  diagonal: np.ndarray
  cross_mask: np.ndarray


def paired_accelerations(policy, batch, t, prior, targets):
  """Evaluate both sides of a perturbation from the same pre-decision history."""
  lanes = np.tile(targets.lanes, 2)
  control = batch["control"][lanes, t]
  n = len(targets.lanes)
  row = torch.arange(2 * n, device=control.device)
  col = torch.as_tensor(np.tile(targets.columns, 2), device=control.device)
  offsets = torch.as_tensor(targets.deltas, device=control.device, dtype=control.dtype)
  control[row, col] += torch.cat((offsets, -offsets))
  state = PolicyState(
    prior.kinematic[lanes],
    prior.control[lanes],
    prior.nodes[lanes],
    prior.stamps[lanes],
    prior.arrivals[lanes],
    prior.occupied[lanes],
    prior.last_arrival[lanes],
  )
  output, _ = policy(
    control,
    batch["events"][lanes, t],
    batch["stamps"][lanes, t],
    batch["arrivals"][lanes, t],
    batch["event_mask"][lanes, t],
    batch["decision"][lanes, t],
    state,
    batch["active"][lanes, t],
  )
  return output.acceleration.split(n)


def paired_response(policy, batch, t, prior, targets):
  plus, minus = paired_accelerations(policy, batch, t, prior, targets)
  width = torch.as_tensor(targets.deltas, device=plus.device, dtype=plus.dtype)[:, None]
  return (plus - minus) / (2 * width)


class Stage3Objectives:
  def __init__(self, config, names, device, *, responses=None):
    self.names = names
    self.config = config
    self.responses = responses
    self.fk = (
      HandKinematics().to(device=device, dtype=torch.float32)
      if "fk_position" in names or "fk_rotation" in names
      else None
    )
    self.coverage = {}

  def close(self):
    if self.responses is not None:
      self.responses.close()

  def prepare(self, batch):
    self.coverage = {}
    if self.responses is None:
      return {}
    probes, coverage = self.responses.prepare(batch)
    self.coverage.update(coverage)
    return probes

  def response(self, accumulator, policy, batch, t, state, targets):
    predicted = paired_response(policy, batch, t, state, targets)
    n = len(JOINT_NAMES)
    config = self.config["response"]
    dtype, device = predicted.dtype, predicted.device
    axes = torch.as_tensor(targets.columns % n, device=device)
    main = predicted.gather(-1, axes[:, None]).squeeze(-1)
    teacher = torch.as_tensor(targets.diagonal, dtype=dtype, device=device)
    cross = torch.as_tensor(targets.cross_mask, device=device)
    for name, select, scale in (
      ("control_q", targets.columns < n, config["position_scale"]),
      ("control_v", targets.columns >= n, config["velocity_scale"]),
    ):
      if name not in self.names or not select.any():
        continue
      primary = F.huber_loss(
        main[select] / scale, teacher[select] / scale, reduction="none"
      )
      off = predicted[select] / scale
      off_loss = F.huber_loss(off, torch.zeros_like(off), reduction="none")
      cross_mask = cross[select]
      off_loss = (off_loss * cross_mask).sum(-1) / cross_mask.sum(-1).clamp_min(1)
      terms = primary + config["cross_joint_weight"] * off_loss
      accumulator.add(name, terms.sum(), terms.new_tensor(terms.numel()))

  def supervised(self, accumulator, output, batch):
    if self.fk is not None:
      admitted = batch["ik_mask"].all(-1)
      predicted, target = output.ik_position[admitted], batch["ik_position"][admitted]
      self.coverage["stage3_ik_fk_events"] = len(predicted)
      if len(predicted):
        p, r = self.fk(predicted)
        with torch.no_grad():
          p0, r0 = self.fk(target)
        for name, error, scale in (
          (
            "fk_position",
            torch.linalg.vector_norm(p - p0, dim=-1),
            self.config["fk"]["position_scale_m"],
          ),
          (
            "fk_rotation",
            rotation_distance(r, r0),
            self.config["fk"]["rotation_scale_rad"],
          ),
        ):
          if name in self.names:
            count = torch.ones_like(error, dtype=torch.bool)
            accumulator.add(
              name, *masked_terms(error, torch.zeros_like(error), count, scale)
            )
    if "ref_consistency" in self.names:
      numerator, count = consistency_terms(
        output, batch, self.config.get("consistency_scale_rad_s", 1.0)
      )
      self.coverage["stage3_ref_pairs"] = int(count.sum())
      accumulator.add("ref_consistency", numerator, count)
