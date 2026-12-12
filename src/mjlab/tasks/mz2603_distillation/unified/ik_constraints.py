"""Bounded IK correction with FK and collision checks on the robot asset."""

from dataclasses import dataclass
from enum import IntEnum
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np
import torch
import yaml

from mjlab.asset_zoo.robots.mz2603.collisions import CAPSULE_NAMES
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec

from ..detachment import DetachmentRule
from .observation import JOINT_NAMES
from .runtime import candidate_admissible


class IKDecision(IntEnum):
  NO_EVENT = 0
  ORIGINAL = 1
  PROJECTED = 2
  OUTSIDE_REPAIR = 3
  CONTINUITY_OR_ELBOW = 4
  FK_CHANGE = 5
  COLLISION = 6
  RAW_EVENT = 7
  NONFINITE = 8


class IKProjection(NamedTuple):
  projected: torch.Tensor
  admitted: torch.Tensor
  reason: torch.Tensor


@dataclass(frozen=True)
class ProjectionConfig:
  max_overrun_rad: float
  max_fk_translation_m: float
  max_fk_rotation_rad: float
  min_elbow_norm: float
  max_elbow_norm: float
  max_penetration_m: float

  def __post_init__(self):
    if not (
      np.isfinite(tuple(vars(self).values())).all()
      and 0 < self.max_overrun_rad <= 0.005
      and 0 < self.max_fk_translation_m <= 0.01
      and 0 < self.max_fk_rotation_rad <= np.deg2rad(2)
      and 0 < self.min_elbow_norm < self.max_elbow_norm
      and 0 <= self.max_penetration_m <= 0.001
    ):
      raise ValueError("Invalid MZ2603 IK projection tolerances")


@dataclass(frozen=True)
class ExecutionMechanism:
  """One reproducible experiment profile, independent of checkpoint weights."""

  name: str
  projection: ProjectionConfig | None
  stopping_constraints: bool
  recovery_limit_rad: float

  @property
  def raw_history(self):
    return self.name == "R3-NoIKGate"

  def event_rule(self, bounds):
    if self.raw_history:
      return RawIKEvents(bounds)
    return IKProjectionGuard(self.projection, bounds) if self.projection else None

  @classmethod
  def load(cls, path: Path, name: str):
    profiles = yaml.safe_load(path.read_text())
    if profiles["version"] != "mz2603-unified-constraints-v1":
      raise ValueError("Unexpected execution profile version")
    entry = profiles["mechanisms"][name]
    if name == "R3-NoIKGate" and (
      not entry.get("simulation_only")
      or not entry["stopping_constraints"]
      or entry.get("max_overrun_rad") is not None
      or entry.get("shadow") != "R2-0.5mrad"
      or profiles["recovery_limit_rad"] != 0.030
    ):
      raise ValueError("R3 requires raw simulation events and constrained execution")
    correction = entry.get("max_overrun_rad")
    projection = (
      ProjectionConfig(max_overrun_rad=correction, **profiles["ik_projection"])
      if correction is not None
      else None
    )
    return cls(
      name, projection, entry["stopping_constraints"], profiles["recovery_limit_rad"]
    )


class CandidateGeometry:
  """Evaluate the same wrist frames and 12 capsule pairs used in physics."""

  def __init__(self):
    self.model = get_spec(hold_roll=True).compile()
    self.data = mujoco.MjData(self.model)
    self.axes = np.array(
      [self.model.jnt_qposadr[self.model.joint(n).id] for n in JOINT_NAMES]
    )
    self.roll = self.model.jnt_qposadr[self.model.joint("Waist3_Joint").id]
    self.hands = [self.model.body(name).id for name in ("Larm09_link", "Rarm09_link")]
    geoms = [self.model.geom(f"ik_{name}_collision").id for name in CAPSULE_NAMES]
    self.pairs = [
      (i, j)
      for i, j in combinations(geoms, 2)
      if (self.model.geom_contype[i] & self.model.geom_conaffinity[j])
      or (self.model.geom_contype[j] & self.model.geom_conaffinity[i])
    ]
    if len(self.pairs) != 12:
      raise ValueError("Unexpected MZ2603 self-collision pair set")

  def update(self, q):
    self.data.qpos[self.axes] = q
    self.data.qpos[self.roll] = 0
    mujoco.mj_kinematics(self.model, self.data)

  def distance(self):
    return min(
      mujoco.mj_geomDistance(self.model, self.data, i, j, 1.0, None)
      for i, j in self.pairs
    )

  def clearance(self, q):
    self.update(q)
    return self.distance()

  def correction(self, q, projected):
    self.update(q)
    before_pos = self.data.xpos[self.hands]
    before_quat = self.data.xquat[self.hands]
    self.update(projected)
    dp = np.linalg.norm(self.data.xpos[self.hands] - before_pos, axis=-1)
    dot = np.abs((self.data.xquat[self.hands] * before_quat).sum(-1))
    dr = 2 * np.arccos(np.clip(dot, 0, 1))
    return float(max(dp)), float(max(dr)), self.distance()


class RawIKEvents:
  """Research mode. Only a real event and finite network values advance IK.

  Effective bounds are retained strictly for the auxiliary IK limit loss.
  Shadow admission is replayed separately after recording the actual rollout.
  """

  raw_history = True

  def __init__(self, bounds):
    self.lower = torch.as_tensor(bounds.lower, dtype=torch.float32)
    self.upper = torch.as_tensor(bounds.upper, dtype=torch.float32)

  def assess(
    self, q, elbow, previous, q_min, q_max, v_max, dt, *, initializing, incoming
  ) -> IKProjection:
    finite = torch.isfinite(q).all(-1) & torch.isfinite(elbow).all(-1)
    code = torch.full_like(incoming, int(IKDecision.RAW_EVENT), dtype=torch.int8)
    code = torch.where(incoming, code, int(IKDecision.NO_EVENT))
    code = torch.where(finite, code, int(IKDecision.NONFINITE))
    return IKProjection(q, incoming & finite, code)


class IKProjectionGuard:
  """Use the same projected pose in inference, history, and joint training."""

  raw_history = False

  def __init__(self, config: ProjectionConfig, bounds: DetachmentRule):
    self.config = config
    self.geometry = CandidateGeometry()
    self.lower = torch.as_tensor(bounds.lower, dtype=torch.float32)
    self.upper = torch.as_tensor(bounds.upper, dtype=torch.float32)

  def assess(
    self,
    q,
    elbow,
    previous,
    q_min,
    q_max,
    v_max,
    dt,
    *,
    initializing,
    incoming,
  ) -> IKProjection:
    config = self.config
    lower = torch.maximum(q_min, self.lower.to(q))
    upper = torch.minimum(q_max, self.upper.to(q))
    candidate = q.clamp(lower, upper)
    change = (candidate - q).abs().amax(-1)
    finite = torch.isfinite(q).all(-1) & torch.isfinite(elbow).all(-1)
    pass_limits = finite & (change <= config.max_overrun_rad)
    continuous = candidate_admissible(
      candidate,
      elbow,
      previous,
      lower,
      upper,
      v_max,
      dt,
      initializing=initializing,
    )
    elbow_norm = torch.linalg.vector_norm(elbow.reshape(-1, 2, 2), dim=-1)
    elbow_ok = (
      (elbow_norm >= config.min_elbow_norm) & (elbow_norm <= config.max_elbow_norm)
    ).all(-1)
    small = change > 0
    eligible = incoming & pass_limits & continuous & (~small | elbow_ok)
    reason = torch.full_like(
      eligible, int(IKDecision.CONTINUITY_OR_ELBOW), dtype=torch.int8
    )
    reason = torch.where(pass_limits, reason, int(IKDecision.OUTSIDE_REPAIR))
    reason = torch.where(eligible & ~small, int(IKDecision.ORIGINAL), reason)
    reason = torch.where(incoming, reason, int(IKDecision.NO_EVENT))
    indices = (eligible & small).nonzero()[:, 0]
    if len(indices):
      checks = []
      # Only candidate geometry checks are discrete. The actual clamp stays
      # connected to Kinematic gradients on unconstrained axes.
      for raw, proposed in zip(
        q[indices].detach().cpu().numpy(),
        candidate[indices].detach().cpu().numpy(),
        strict=True,
      ):
        translation, rotation, clearance = self.geometry.correction(raw, proposed)
        if not np.isfinite([translation, rotation, clearance]).all():
          checks.append(IKDecision.FK_CHANGE)
        elif (
          translation > config.max_fk_translation_m
          or rotation > config.max_fk_rotation_rad
        ):
          checks.append(IKDecision.FK_CHANGE)
        elif clearance < -config.max_penetration_m:
          checks.append(IKDecision.COLLISION)
        else:
          checks.append(IKDecision.PROJECTED)
      reason[indices] = torch.tensor(checks, dtype=reason.dtype, device=q.device)
    admitted = (reason == IKDecision.ORIGINAL) | (reason == IKDecision.PROJECTED)
    return IKProjection(candidate, admitted, reason)
