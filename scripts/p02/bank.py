"""P2 configurations, including geometrically feasible states outside teacher IK."""

import multiprocessing as mp
from collections import Counter
from time import monotonic

import mujoco as mj
import numpy as np
import torch
from benchmark_v1.common import checked, read, save, sha, table
from benchmark_v1.generate import Geometry, WaistKinematics
from benchmark_v1.runtime import configure
from p01 import audit, base, plant
from p01.base import HI, JOINTS, LO, A, V
from scipy.stats import qmc

from mjlab.tasks.mz2603_teleop.posture import arm_angles

from .base import (
  AX,
  LIBRARY,
  OUT,
  RUNTIME,
  SEED,
  Z,
  artifact,
  environment,
  pose_key,
  xyzcode,
)

CHUNK = 16384
COUNT = 64


def check():
  a = audit.sources()
  lib, cfg, tf = plant.assets()
  checked(cfg, "1b64195f704859ff7cec1504c340881365e488f70a2ccf226ff99859470d376a")
  assert (
    tf.provenance == a["teacher"] == RUNTIME["teacher"] and RUNTIME["axes"] == JOINTS
  )
  assert tf.provenance["label"] == "A2@P2" and RUNTIME["runtime"] == read(
    Z / "benchmark/L2/runtime/A2.json"
  )
  for f, h in RUNTIME["files"].items():
    checked(f, h)
  for f, h in RUNTIME["physics"].items():
    checked(Z / "assets/P2" / f, h)
  assert np.array_equal(AX, base.AX)
  assert list(A) == [30, 30] + [60, 60, 60, 120, 60, 80, 80] * 2
  assert np.isclose(HI[0], 1.04719755) and np.isclose(LO[1], -0.00898876404)
  assert np.isclose(HI[1], 0.85) and tf.executor == lib
  save(
    OUT / "provenance/contract.json",
    dict(
      **a,
      student=sha(cfg),
      student_path=cfg,
      axis_names=JOINTS,
      axes=AX,
      lo=LO,
      hi=HI,
      v=V,
      a=A,
      modules=environment(),
    ),
  )


def draw(i):
  f = LIBRARY / f"block{i:02}.npz"
  if f.exists():
    return sha(f)
  rng = np.random.default_rng([SEED, i, 1])
  g = Geometry()
  np.testing.assert_array_equal(LO, g.lim.lower.numpy())
  np.testing.assert_array_equal(HI, g.lim.upper.numpy())
  kin = WaistKinematics("cpu")
  n = CHUNK
  style = np.arange(n) % 10
  sob = qmc.Sobol(16, scramble=True, seed=10000 + i).random_base2(14)
  u = rng.random((n, 16))
  u[style < 5] = sob[style < 5]
  x = LO + (HI - LO) * u
  local = style < 8
  amp = np.r_[0.84, 0.31, np.tile([1.04, 0.54, 1.08, 0.54, 1.12, 0.68, 0.86], 2)]
  x[local] = (
    g.neutral[AX] + amp * (2 * u - 1) * np.where(style < 3, 0.48, 1)[:, None]
  )[local]
  x[local, 1] = 0.006 + 0.625 * u[local, 1]
  x[style == 0, 1] = LO[1] + (0.025 - LO[1]) * u[style == 0, 1]
  edge = np.flatnonzero(style == 9)
  j = rng.integers(0, 16, len(edge))
  side = rng.integers(0, 2, len(edge))
  x[edge, j] = np.where(side, HI[j], LO[j]) + (1 - 2 * side) * rng.uniform(
    0.0004, 0.036, len(j)
  )
  q = np.tile(g.neutral, (n, 1))
  q[:, AX] = x
  motor, ok = kin.ik(torch.from_numpy(q[:, 1:3]))
  mid = [g.model.joint("tendon_motor_" + s).qposadr[0] for s in ("left", "right")]
  margin = np.minimum(x - LO, HI - x)
  why = np.where(margin.min(1) < 0, 1, np.where(ok.numpy(), 0, 2)).astype("i1")
  contacts = np.full(n, -1, "i2")
  mm = np.full(n, np.nan)
  pose = np.empty((n, 2, 7))
  d = g.data
  ids = g.ids[1:3]
  motors = motor.numpy()
  for k in range(n):
    d.qpos[g.ix] = q[k]
    if why[k]:
      mj.mj_kinematics(g.model, d)
    else:
      d.qpos[mid] = motors[k]
      mj.mj_fwdPosition(g.model, d)
      contacts[k] = len(d.contact)
      mm[k] = min(d.contact.dist, default=0) * 1000
      if mm[k] < 0:
        why[k] = 3
    pose[k, :, :3] = d.xpos[ids]
    pose[k, :, 3:] = d.xquat[ids][:, [1, 2, 3, 0]]
  swivel, conf = arm_angles(x)
  return artifact(
    f,
    q=q,
    poses=pose,
    bin=pose_key(pose),
    margin=margin,
    swivel=swivel,
    confidence=conf,
    motor=motors,
    style=style.astype("u1"),
    reason=why,
    pitch_ik=(x[:, 1] >= 0) & (x[:, 1] <= 0.8),
    ik_box=(x[:, 1] >= 0) & (x[:, 1] <= 0.8) & (abs(x[:, 0]) <= 1.04719755),
    contacts=contacts,
    min_mm=mm,
  )


def main():
  configure()
  check()
  start = monotonic()
  with mp.get_context("fork").Pool(12) as pool:
    sums = []
    for i, h in enumerate(pool.imap(draw, range(COUNT))):
      sums.append(h)
      if i % 8 == 7:
        print("BANK", i + 1, round(monotonic() - start, 2))
  growth = []
  bag = Counter()
  seen = {}
  q0 = []
  inside = 0
  for i in range(COUNT):
    with np.load(LIBRARY / f"block{i:02}.npz") as z:
      good = z["reason"] == 0
      bag.update(z["reason"].tolist())
      inside += int(z["ik_box"][good].sum())
      q0.append(z["q"][good][:, AX])
      b = z["bin"][good]
      x, y = xyzcode(b, 4).T
      keys = {"joint100": x * (512**3) + y}
      for j in (0, 1):
        for s in [4, 2, 1]:
          keys[f"h{j}_{25 * s}"] = xyzcode(b[:, j], s)
        keys[f"h{j}_rot"] = b[:, j, 3] * 12 + b[:, j, 4]
        keys[f"h{j}_pose"] = xyzcode(b[:, j], 4) * 576 + keys[f"h{j}_rot"]
      for label, key in keys.items():
        seen.setdefault(label, set()).update(key.tolist())
      growth.append(
        dict(
          n=(i + 1) * CHUNK,
          accepted=bag[0],
          block=int(good.sum()),
          ik_box=inside,
          **{k: len(s) for k, s in seen.items()},
        )
      )
  x = np.ascontiguousarray(np.concatenate(q0))
  unique = len(np.unique(x.view("V128")))
  assert unique == bag[0]
  table(OUT / "coverage/bank_growth.csv", growth)
  meta = dict(
    seed=SEED,
    candidates=CHUNK * COUNT,
    unique=unique,
    accepted=bag[0],
    ik_box=inside,
    rejected=dict(limit=bag[1], coupled=bag[2], collision=bag[3]),
    blocks=sums,
    chunk=CHUNK,
    bins=dict(
      origin=[0, 0, 0],
      tool="+Z",
      z_bands=6,
      azimuths=8,
      pole_phi=0,
      roll="tool +X in north,east",
      twists=12,
    ),
    seconds=monotonic() - start,
  )
  save(OUT / "coverage/bank.json", meta)
  print("BANK PASS", unique, meta["rejected"], meta["seconds"])


if __name__ == "__main__":
  main()
