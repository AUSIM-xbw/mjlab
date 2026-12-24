"""P2 path witnesses are checked off-line and never supplied to either controller."""

import os
import subprocess
from pathlib import Path

import numpy as np
from benchmark_v1.common import angle, checked, norm, read
from scipy.spatial.transform import Rotation

FILES = {
  "fixed-parameters.json": "989ed6a04371f37dad7926c676c7aa7fa6ab870c6be1c15a818f544b701b14a7",
  "waist-masks.npz": "b57701f7c414e783184b044200df97f4aaca3bcbe67658cb15753fcc5c6ef460",
}
HZ = 200
AX = np.r_[0:2, 3:17]


class Outside(ValueError):
  """A proposal cannot be certified, independent of controller performance."""


class Space:
  def __init__(self, folder):
    for path, signature in FILES.items():
      checked(folder / path, signature)
    self.config = read(folder / "fixed-parameters.json")
    cfg = self.config["settings"]
    self.step = cfg["grid"]
    self.limits = np.array(cfg["limits"]).reshape(2, 3, 2)
    r = self.config["reset"]
    self.q0 = np.r_[r["q_rad"], r["head_rad"]]
    t = np.array(r["tcp_reset_transform"])
    self.home = np.c_[t[:, :3, 3], Rotation.from_matrix(t[:, :3, :3]).as_quat()]
    with np.load(folder / "waist-masks.npz") as f:
      self.grid = f["delta_x_outward_z_mm"]
      self.hips = f["yaw_pitch_rad"]
      self.valid = f["status"] == 1
      np.testing.assert_allclose(self.home[:, :3], f["origin_m"])
    self.allowed = self.valid.any(axis=0)
    # Indices into the original ellipsoid, including holes and untested corners.
    self.low = self.grid.min(0) // self.step
    self.lut = np.full(self.grid.max(0) // self.step - self.low + 1, -1, int)
    self.lut[tuple((self.grid // self.step - self.low).T)] = np.arange(len(self.grid))

  def cells(self, dx, side):
    """Base-relative motion in mm, Y is positive outwards on each side."""
    limits = self.limits[side]
    rho = norm(dx / np.where(dx > 0, limits[:, 1], limits[:, 0]))
    idx = np.floor(dx / self.step + 0.5).astype(int) - self.low
    if (
      not np.isfinite(rho).all()
      or np.max(rho) > 1 + 1e-10
      or np.any(idx < 0)
      or np.any(idx >= self.lut.shape)
    ):
      raise Outside("outside ellipsoid")
    ii = self.lut[tuple(idx.T)]
    if np.any(ii < 0) or not self.allowed[side, ii].all():
      raise Outside("hole in reachable mask")
    return ii

  def targets(self, side, poses):
    if (
      not np.isfinite(poses).all()
      or not np.array_equal(poses[0, :2], self.home)
      or not np.array_equal(poses[-1, :2], self.home)
    ):
      raise Outside("endpoints must be reset")
    if np.any(poses[:, 1 - side, :3] != self.home[1 - side, :3]) or np.any(
      poses[:, :2, 3:] != self.home[:, 3:]
    ):
      raise Outside("held TCP or orientation changed")
    d = poses[:, side, :3] - self.home[side, :3]
    if norm(np.diff(d, axis=0)).max() > 0.0225:
      raise Outside("input jump")
    return self.cells(d * [1000, 1000 * (-1) ** side, 1000], side)

  def certify(self, g, qs, poses):
    from benchmark_v1.generate import certify

    cfg = self.config
    q = qs[:, AX]
    if (
      not np.isfinite(q).all()
      or not np.array_equal(qs[0], self.q0)
      or np.any(qs[:, 2] != 0)
    ):
      raise Outside("invalid joint path or reset")
    for j, key in enumerate(("yaw_rad", "pitch_rad")):
      lo, hi = cfg[key]
      if q[:, j].min() < lo - 1e-10 or q[:, j].max() > hi + 1e-10:
        raise Outside("waist")
    peak = np.rad2deg(abs(q[:, 2:] - self.q0[3:17]).max())
    if peak > cfg["settings"]["angle"]:
      raise Outside("arm departure")
    if np.any(q < g.lim.lower.numpy() - 1e-8) or np.any(q > g.lim.upper.numpy() + 1e-8):
      raise Outside("joint limit")
    out = native(q, cfg["fingerprints"])
    gap = out[:, :12].min() * 1000
    if gap < cfg["settings"]["margin"]:
      raise Outside("gripper or body clearance")
    fk = out[:, 12:].reshape(-1, 2, 4, 4).transpose(0, 1, 3, 2)
    error = norm(fk[:, :, :3, 3] - poses[:, :2, :3]) * 1000
    quat = Rotation.from_matrix(fk[:, :, :3, :3].reshape(-1, 3, 3)).as_quat()
    rot = angle(quat.reshape(-1, 2, 4), poses[:, :2, 3:])
    if not np.isfinite(out).all() or error.max() > 0.05 or rot.max() > 0.02:
      raise Outside(
        f"Cartesian witness residual {error.max():.4g} mm / {rot.max():.4g} deg"
      )
    proof = certify(g, np.arange(len(q)), qs)
    if not proof["timed_witness"]:
      raise Outside(
        "P2 path "
        + str(
          {
            k: round(float(v), 3)
            for k, v in proof.items()
            if "ratio" in k or k == "contact_min_mm"
          }
        )
      )
    return dict(
      proof,
      min_gap_mm=float(gap),
      peak_arm_deg=peak,
      fk_mm=error.max(),
      fk_deg=rot.max(),
      yaw_min_rad=q[:, 0].min(),
      yaw_max_rad=q[:, 0].max(),
      pitch_max_rad=q[:, 1].max(),
    )


def native(q, hashes):
  base = Path(os.environ["MZ2603_RESET_SPACE"])
  lib = Path(os.environ["MZ2603_A2_NATIVE"])
  assets = Path(os.environ["MZ2603_P2_ASSETS"])
  ik = "analytic_ik_service_node.yaml"
  for path in (assets / ik, lib / "libmz2603_distillation_native.so"):
    checked(path, hashes[path.name])
  env = os.environ.copy()
  env["LD_LIBRARY_PATH"] = (
    f"{lib}:{Path.home()}/miniconda3/lib:/opt/openrobots/lib:"
    + env.get("LD_LIBRARY_PATH", "")
  )
  raw = subprocess.check_output(
    [base / "work/validate-live", assets / ik], input=q.astype("<f4").tobytes(), env=env
  )
  return np.frombuffer(raw, "<f4").reshape(len(q), 44)
