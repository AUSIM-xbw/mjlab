"""Run-length encoded marginal cells. Motion and supervision counts retain source time."""

import numpy as np
from scipy.spatial.transform import Rotation

from mjlab.tasks.mz2603_teleop.posture import arm_angles

from .base import AX, pose_key, region, xyzcode

POINT = np.dtype(
  [
    ("id", "i4"),
    ("start", "i2"),
    ("ticks", "i2"),
    ("h", "i1"),
    ("fk", "i1"),
    ("xyz", "i2", (3,)),
    ("axis", "i1"),
    ("twist", "i1"),
    ("pitch", "i1"),
    ("yaw", "i1"),
    ("arm", "i1"),
    ("linear", "i1"),
    ("spin", "i1"),
    ("accepted", "?"),
    ("valid", "?"),
    ("own", "?"),
    ("event", "i1"),
    ("mm", "f4"),
    ("deg", "f4"),
  ]
)
JOINT = np.dtype(
  [
    ("id", "i4"),
    ("ticks", "i2"),
    ("fk", "i1"),
    ("both", "i8"),
    ("rel", "i8"),
    ("rot", "i2"),
    ("pitch", "i1"),
    ("yaw", "i1"),
    ("arms", "i2"),
    ("motion", "?"),
    ("event", "i1"),
    ("accepted", "?"),
    ("valid", "?"),
  ]
)


def encode(p):
  k = pose_key(p)
  pos = xyzcode(k, 4)
  both = pos[:, 0] * 512**3 + pos[:, 1]
  left = Rotation.from_quat(p[:, 0, 3:]).inv()
  right = Rotation.from_quat(p[:, 1, 3:])
  relative = pose_key(
    np.c_[left.apply(p[:, 1, :3] - p[:, 0, :3]), (left * right).as_quat()]
  )
  return k, both, xyzcode(relative, 4), relative[:, 3] * 12 + relative[:, 4]


def cfg(q):
  angle, conf = arm_angles(q)
  arm = np.where(conf > 0.1, np.floor((angle + np.pi) * 6 / np.pi) % 12, 12)
  return region(q[:, 1]), np.floor(q[:, 0] * 6 / np.pi), arm


def compress(a, event, error=None):
  if not len(a):
    return a
  x = a.view("V" + str(a.dtype.itemsize))
  i = np.r_[0, np.flatnonzero(x[:-1] != x[1:]) + 1]
  out = a[i]
  out["ticks"] = np.diff(np.r_[i, len(a)])
  out["event"] = np.add.reduceat(event.astype("i4"), i)
  if error is not None:
    out["start"] = i
    for j, key in enumerate(("mm", "deg")):
      out[key] = np.add.reduceat(np.nan_to_num(error[:, j]), i)
  return out


def points(idx, p, w, ev):
  all_p = []
  joint = []
  for fk, pose in enumerate([p, ev["actual"]]):
    n = len(pose)
    if not n:
      continue
    k, both, rel, rot = encode(pose)
    q = w["body_state"][:n, AX] if fk else w["body_state"][0:1, AX]
    pitch, yaw, arms = cfg(q)
    accepted = np.zeros(n, bool)
    valid = np.zeros((n, 2), bool)
    m = min(n, len(w["admitted"]))
    accepted[:m] = w["admitted"][:m]
    valid[:m] = w["hand"][:m]
    speed = ev["measured" if fk else "bins"][:n]
    moving = (speed > 0).any(2)
    onset = moving & ~np.vstack([np.zeros((1, 2), bool), moving[:-1]])
    for h in (0, 1):
      a = np.zeros(n, POINT)
      a["id"], a["h"], a["fk"] = idx, h, fk
      a["xyz"], a["axis"], a["twist"] = k[:, h, :3], k[:, h, 3], k[:, h, 4]
      a["pitch"], a["yaw"], a["arm"] = pitch, yaw, arms[:, h]
      a["linear"], a["spin"] = speed[:, h, 0], speed[:, h, 1]
      a["accepted"], a["valid"], a["own"] = accepted, valid[:, h], ev["own"][:n]
      all_p.append(
        compress(a, onset[:, h], np.where(a["own"][:, None], ev["errors"][:n, h], 0))
      )
    b = np.zeros(n, JOINT)
    b["id"], b["fk"] = idx, fk
    b["both"], b["rel"], b["rot"] = both, rel, rot
    b["pitch"], b["yaw"], b["arms"] = pitch, yaw, arms[:, 0] * 13 + arms[:, 1]
    b["motion"], b["accepted"], b["valid"] = moving.any(1), accepted, valid.all(1)
    joint.append(compress(b, onset.any(1)))
  return np.concatenate(all_p), np.concatenate(joint)
