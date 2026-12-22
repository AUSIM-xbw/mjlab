"""Batched CAD inverse kinematics and state projection for the parallel waist.

Coordinates are structural [pitch, roll] and output-side [left, right] motor angles.
Left is positive about +X; right is positive about -X in the waist-roll frame.
Derived from robot-simulation ed95fa3; all runtime calculations stay on the device.
"""

import json

import numpy as np
import torch

from mjlab.asset_zoo.robots.mz2603 import profile

GEOMETRY = (profile.ACTIVE if profile.PHYSICS == "P2" else profile.P0) / "geometry.json"


class WaistKinematics:
  def __init__(self, device: str, hard_limit_mask: tuple[bool, ...] = (True,) * 8):
    if len(hard_limit_mask) != 8:
      raise ValueError("Expected eight waist boundary flags")
    g = json.loads(GEOMETRY.read_text())

    def tensor(value):
      return torch.tensor(np.asarray(value), dtype=torch.float64, device=device)

    self.origins, self.skews, self.xyz = [], [], []
    for name in ("pitch", "roll"):
      joint = g[name]
      x, y, z = joint["rpy"]
      cx, cy, cz, sx, sy, sz = (
        np.cos(x),
        np.cos(y),
        np.cos(z),
        np.sin(x),
        np.sin(y),
        np.sin(z),
      )
      rotation = (
        np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
      )
      a, b, c = np.array(joint["axis"]) / np.linalg.norm(joint["axis"])
      self.origins.append(tensor(rotation))
      self.skews.append(tensor([[0, -c, b], [c, 0, -a], [-b, a, 0]]))
      self.xyz.append(tensor(joint["xyz"]))
    self.eye = torch.eye(3, device=device, dtype=torch.float64)
    self.anchor = tensor([s["anchor"]["xyz"] for s in g["sides"]])
    self.crank = tensor([s["crank"]["xyz"] for s in g["sides"]])
    self.swing = tensor([s["swing"]["xyz"] for s in g["sides"]])
    # The planar solve below uses +X on both sides. Convert its angles to the
    # actual joint axes before validating/outputting motor coordinates. Since
    # jacobian differentiates ik(), velocity and virtual-work torque mappings
    # inherit this sign change, including reset and hard-stop reclosure.
    axes = np.asarray([s["crank"]["axis"] for s in g["sides"]])
    if not np.allclose(axes[:, 1:], 0) or not np.allclose(np.abs(axes[:, 0]), 1):
      raise ValueError("Parallel crank axes must be +X or -X")
    self.motor_sign = tensor(axes[:, 0])
    limits = tensor([s["crank"]["limits"] for s in g["sides"]])
    self.motor_lower, self.motor_upper = limits.unbind(-1)
    self.length = tensor([np.linalg.norm(s["tip"]["xyz"]) for s in g["sides"]])
    self.delta = tensor([[1e-6, 0], [-1e-6, 0], [0, 1e-6], [0, -1e-6]])
    a = np.array(
      [[1, 0], [0, 1], [-1, 0], [0, -1], [-0.89, 1], [-0.89, -1], [0.62, 1], [0.62, -1]]
    )
    pitch_lower, pitch_upper = g["pitch"]["limits"]
    roll_lower, roll_upper = g["roll"]["limits"]
    b = np.array(
      [pitch_upper, roll_upper, -pitch_lower, -roll_lower, 0.008, 0.008, 0.8094, 0.8094]
    )
    self.a, self.b = tensor(a), tensor(b)
    self.command_vertices = tensor(self._vertices(a, b))
    a, b = a[np.array(hard_limit_mask)], b[np.array(hard_limit_mask)]
    self.hard_a, self.hard_b = tensor(a), tensor(b)
    self.vertices = tensor(self._vertices(a, b))

  @staticmethod
  def _vertices(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    vertices = []
    for i in range(len(a)):
      for j in range(i):
        if abs(np.linalg.det(a[[i, j]])) < 1e-12:
          continue
        v = np.linalg.solve(a[[i, j]], b[[i, j]])
        if np.all(a @ v <= b + 1e-12):
          vertices.append(v)
    return np.asarray(vertices).reshape(-1, 2)

  def ik(
    self, q: torch.Tensor, *, check_limits: bool = True
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve geometry, optionally validating the nominal mechanical range.

    State closure can disable range checks for configured soft boundaries.
    Nonfinite input and geometry with no real IK solution remain invalid.
    """
    q = q.double()
    rotations = []
    for i in range(2):
      angle, k = q[..., i, None, None], self.skews[i]
      rotations.append(
        self.origins[i]
        @ (self.eye + torch.sin(angle) * k + (1 - torch.cos(angle)) * (k @ k))
      )
    r = rotations[0] @ rotations[1]
    t = (rotations[0] @ self.xyz[1][..., None])[..., 0] + self.xyz[0]
    d = ((self.anchor - t[..., None, :]) @ r) - self.crank
    b = self.swing
    c = d[..., 1] * b[:, 1] + d[..., 2] * b[:, 2]
    s = -d[..., 1] * b[:, 2] + d[..., 2] * b[:, 1]
    radius = torch.sqrt(c * c + s * s)
    rhs = (
      (d * d).sum(-1) + (b * b).sum(-1) - 2 * d[..., 0] * b[:, 0] - self.length**2
    ) / 2
    delta = torch.acos((rhs / radius).clamp(-1, 1))
    phase = torch.atan2(s, c)
    first, second = phase + delta, phase - delta
    first = torch.atan2(torch.sin(first), torch.cos(first))
    second = torch.atan2(torch.sin(second), torch.cos(second))
    result = torch.where(first.abs() <= second.abs(), first, second) * self.motor_sign
    valid = (
      torch.isfinite(q).all(-1)
      & (radius > 1e-12).all(-1)
      & (rhs.abs() <= radius + 1e-10).all(-1)
    )
    if check_limits:
      valid &= (
        (result >= self.motor_lower).all(-1)
        & (result <= self.motor_upper).all(-1)
        & (q @ self.a.T <= self.b + 1e-7).all(-1)
      )
    return result, valid

  def jacobian(self, q: torch.Tensor) -> torch.Tensor:
    values, _ = self.ik(q.double()[..., None, :] + self.delta)
    return (
      torch.stack(
        (values[..., 0, :] - values[..., 1, :], values[..., 2, :] - values[..., 3, :]),
        dim=-1,
      )
      / 2e-6
    )

  def project_reset(self, q: torch.Tensor, v: torch.Tensor):
    """Use the same hard boundaries for initialization and runtime stops."""
    return self.project_state(q, v)

  def project_command(self, q: torch.Tensor, v: torch.Tensor):
    """Project targets into all nominal limits, including the soft pitch upper.

    Commands and actual states share projection math but use distinct boundaries.
    The actual-state upper pitch limit can remain soft independently.
    """
    return self._project(q, v, self.a, self.b, self.command_vertices)

  def project_state(self, q: torch.Tensor, v: torch.Tensor):
    """Euclidean pose projection and zero-restitution tangent-cone velocity.

    Soft faces are excluded. This is a kinematic stop, not a mass-weighted
    impact solve. Interior states and inward/tangential velocities are preserved.
    """
    return self._project(q, v, self.hard_a, self.hard_b, self.vertices)

  @staticmethod
  def _project(
    q: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    vertices: torch.Tensor,
  ):
    q, v = q.double(), v.double()
    if a.shape[0] == 0:
      return q, v
    norm2 = (a * a).sum(-1)
    faces = q[:, None, :] - ((q @ a.T - b) / norm2)[..., None] * a
    candidates = torch.cat(
      (q[:, None, :], faces, vertices[None].expand(q.shape[0], -1, -1)), dim=1
    )
    feasible = (candidates @ a.T <= b + 1e-10).all(-1)
    distance = (
      ((candidates - q[:, None]) ** 2).sum(-1).masked_fill(~feasible, torch.inf)
    )
    rows = torch.arange(q.shape[0], device=q.device)
    q = candidates[rows, distance.argmin(-1)]
    # qpos uses float32 on Warp; recognize a rounded point on a hard face.
    active = (b - q @ a.T) / norm2.sqrt() <= 1e-7
    face_v = v[:, None] - ((v @ a.T) / norm2)[..., None] * a
    candidates = torch.cat((v[:, None], face_v, torch.zeros_like(v[:, None])), dim=1)
    feasible = ((candidates @ a.T <= 1e-12) | ~active[:, None]).all(-1)
    distance = (
      ((candidates - v[:, None]) ** 2).sum(-1).masked_fill(~feasible, torch.inf)
    )
    return q, candidates[rows, distance.argmin(-1)]
