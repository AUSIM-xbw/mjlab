"""Frozen P1 contrasts. Post-physics measured state, no policy feature changes."""

from functools import cache
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.mz2603 import profile
from mjlab.tasks.mz2603_distillation.commands import AXES

from . import b0_track as base
from .posture import arm_angles, elbow_width, wrap

PLAN = "07a5e96889ac2569822f308334eb428b550d0d1b17057d19308162721e3e6a21"
NEW = ("arm_angle_excess", "elbow_outward", "yaw_midpoint")
TERMS = (*base.TERMS, *NEW)
VARIABLE = ("velocity_bend", "radial_margin", "joint_margin", *NEW)
TABLE = {
  "B0-P1": (-0.25, -0.03, -0.01, 0, 0, 0),
  "E2": (-0.125, -0.03, -0.01, 0, 0, 0),
  "E3-0": (-0.25, 0, 0, 0, 0, 0),
  "E3-A": (-0.25, 0, 0, -0.01, 0, 0),
  "E3-W": (-0.25, 0, 0, 0, -0.01, 0),
  "E3-B": (-0.25, 0, 0, 0, 0, -0.01),
  "E3-C": (-0.25, 0, 0, -0.01, 0, -0.01),
  "E3-D": (-0.25, 0, 0, 0, -0.01, -0.01),
}
YAW_X = 0.00073909
YAW_LIMIT = 1.047
REFERENCE_LIMIT = 0.997
ANGLE = np.pi / 6


def coefficients(name):
  return base.COEF | dict(zip(VARIABLE, TABLE[name], strict=True))


def recipe(name):
  spec = base.recipe()
  coef = coefficients(name)
  spec.update(
    name=name,
    parent="B0_TRACK rev.1",
    physics="P1",
    plan_sha256=PLAN,
    signed_coefficients=coef,
    effective_signed_coefficients=spec["effective_signed_coefficients"] | coef,
    geometry=dict(
      yaw_origin_xy=[YAW_X, 0],
      ref_clip_rad=REFERENCE_LIMIT,
      min_radius_m=0.05,
      yaw_scale_rad=0.25,
      angle_band_scale_rad=ANGLE,
      width_band_m=0.420,
      width_scale_m=0.100,
      kernel="x²/(1+x²)",
      snapshot="measured q after physics before reset, same source tick as B0_TRACK",
    ),
  )
  spec["scoring"]["hand_terms"].extend(NEW[:2])
  return spec


@cache
def transforms():
  """Fixed link transforms in the common parent of the two shoulders."""
  root = ElementTree.parse(profile.ACTIVE / "scene.xml")
  out = []
  for side in "LR":
    links = []
    for i in range(1, 5):
      body = root.find(f".//body[@name='{side}arm0{i}_Link']")
      if body is None or body.find("joint[@axis='0 0 1']") is None:
        raise ValueError("Unexpected MZ2603 arm transform")
      p, q = (np.fromstring(body.attrib[k], sep=" ") for k in ("pos", "quat"))
      links.append((p, Rotation.from_quat(np.roll(q, -1)).as_matrix()))
    out.append(links)
  return out


def frames(compact):
  """Exact arm01/04 origins from q. Common waist motion cancels in elbow_width."""
  xyz = np.empty((len(compact), 4, 3))
  for h, links in enumerate(transforms()):
    p, _ = links[0]
    xyz[:, h] = p
    offset = np.broadcast_to(links[-1][0], (len(compact), 3))
    for j in (2, 1, 0):
      alpha = compact[:, 2 + h * 7 + j].astype(float)
      c, s = np.cos(alpha), np.sin(alpha)
      x, y, z = offset.T
      p, rot = links[j]
      offset = np.column_stack((c * x - s * y, s * x + c * y, z)) @ rot.T + p
    xyz[:, h + 2] = offset
  return xyz


def mirrored(a):
  return wrap(np.column_stack((a[:, 0], np.pi - a[:, 1])))


def cost(x):
  x2 = x * x
  return x2 / (1 + x2)


def features(phi, confidence, width, yaw, ref):
  valid = ref[..., 7] > 0
  count = np.maximum(valid.sum(1), 1)
  angle = confidence * cost(np.maximum(abs(phi) - ANGLE, 0) / ANGLE)
  elbow = cost(np.maximum(width - 0.420, 0) / 0.100)
  u = np.where(valid[..., None], ref[..., :2], 0).mean(1)
  u[:, 0] -= YAW_X
  radius = np.hypot(*u.T)
  both = valid.all(1) & (ref[:, 0, 7] == ref[:, 1, 7])
  active = both & (radius >= 0.05)
  raw = np.arctan2(u[:, 1], u[:, 0])
  clipped = raw.clip(-REFERENCE_LIMIT, REFERENCE_LIMIT)
  err_raw, err_clip = wrap(yaw - raw), wrap(yaw - clipped)
  vals = np.column_stack(
    (
      np.where(valid, angle, 0).sum(1) / count,
      np.where(valid, elbow, 0).sum(1) / count,
      np.where(active, cost(err_clip / 0.25), 0),
    )
  )
  if not np.isfinite(vals).all():
    raise FloatingPointError("Invalid T03 feature")
  return dict(
    values=vals,
    phi=phi,
    confidence=confidence,
    width=width,
    both=both,
    active=active,
    radius=radius,
    raw=raw,
    clipped=clipped,
    error_raw=err_raw,
    error_clipped=err_clip,
  )


def geometry(state, ref):
  q = state[:, AXES].astype(float)
  a, confidence = arm_angles(q)
  return features(mirrored(a), confidence, elbow_width(frames(q)), q[:, 0], ref)


def apply(name, original, geom, failed):
  """Start from the signed B0 columns. Preserve B0 summation order and override."""
  coef = coefficients(name)
  old = original.copy()
  for k in VARIABLE[:3]:
    old[:, base.TERMS.index(k)] *= coef[k] / base.COEF[k]
  signed = geom["values"] * np.array(TABLE[name][3:])
  signed[failed] = 0
  total = (old.sum(1) + signed.sum(1)).astype(np.float32)
  if not np.isfinite(total).all():
    raise FloatingPointError("Invalid T03 reward")
  return total, np.column_stack((old, signed))


def rescore(name, ep, wave, rule, amax):
  refdata = base.rescore(ep, wave, rule, amax)
  failed = wave["failed"].astype(bool)
  geom = geometry(wave["body_state"][1:], refdata["ref"])
  original = np.column_stack([refdata["weighted"][k] for k in base.TERMS])
  total, columns = apply(name, original, geom, failed)
  refdata["masks"].update(
    {
      NEW[0]: refdata["masks"]["position"],
      NEW[1]: refdata["masks"]["position"],
      NEW[2]: geom["active"] & ~failed,
    }
  )
  weights = dict(zip(TERMS, columns.T, strict=True))
  return dict(
    refdata,
    total=total.astype(float),
    weighted=weights,
    geometry=geom,
    residual=columns.sum(1) - total,
    common_without_mismatch=sum(
      x for k, x in weights.items() if k != "acceleration_mismatch"
    ),
  )
