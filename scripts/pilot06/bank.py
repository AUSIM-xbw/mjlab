"""Coupled full-body samples in the installed P1 collision model."""

from collections import Counter

import mujoco as mj
import numpy as np
import torch
from benchmark_v1.common import save, sha, table
from benchmark_v1.generate import AXES, Geometry, WaistKinematics

from mjlab.tasks.mz2603_teleop.posture import arm_angles

from .base import ROOT, SEED
from .space import pose_bins


def fk(g, q):
  d = g.data
  ids = g.ids[1:]
  d.qpos[g.ix] = q
  mj.mj_kinematics(g.model, d)
  return np.c_[d.xpos[ids], d.xquat[ids][:, [1, 2, 3, 0]]]


def build():
  torch.set_num_threads(1)
  g = Geometry()
  lower, upper = g.lim.lower.numpy(), g.lim.upper.numpy()
  kin = WaistKinematics("cpu")
  ids = [g.model.joint("tendon_motor_" + h).qposadr[0] for h in ("left", "right")]
  rng = np.random.default_rng(SEED)
  growth = []
  hist = [Counter(), Counter()]
  dirs = [set(), set()]
  pairs = set()
  accum = []
  fail = []
  n = 2048
  for i in range(16):
    x = rng.uniform(lower + 0.008, upper - 0.008, (n, 16))
    mode = np.arange(n) % 10
    normal = mode < 9
    u = rng.uniform(-1, 1, (n, 16))
    scale = np.r_[0.475, 0.335, np.tile([0.92, 0.53, 1.06, 0.54, 1.12, 0.68, 0.83], 2)]
    x[normal] = (g.neutral[AXES] + u * scale * np.where(mode < 3, 0.42, 1)[:, None])[
      normal
    ]
    x[normal, 1] = rng.uniform(0.006, 0.61, normal.sum())
    x[mode == 0, 1] = rng.uniform(0.004, 0.024, (mode == 0).sum())
    q = np.tile(g.neutral, (n, 1))
    q[:, AXES] = x
    motors, ok = kin.ik(torch.as_tensor(q[:, 1:3]))
    margin = np.minimum(x - lower, upper - x)
    keep = []
    for j in range(n):
      if not ok[j] or margin[j].min() < 0:
        fail.append(dict(batch=i, row=j, reason="coupling_or_limits"))
        continue
      d = g.data
      d.qpos[g.ix] = q[j]
      d.qpos[ids] = motors[j].numpy()
      mj.mj_fwdPosition(g.model, d)
      gap = min(d.contact.dist, default=0.0)
      if gap < 0.0:
        fail.append(dict(batch=i, row=j, reason="collision", min_mm=gap * 1000))
        continue
      keep.append((j, gap, len(d.contact)))
    ix = np.array([k[0] for k in keep])
    poses = np.stack([fk(g, s) for s in q[ix]])
    elbow, conf = arm_angles(x[ix])
    keys = pose_bins(poses[:, :2])
    rare = []
    for h in (0, 1):
      pos = list(map(tuple, keys[:, h, :3]))
      rare.append([1 / (1 + hist[h][s]) ** 0.55 for s in pos])
      hist[h].update(pos)
      dirs[h].update(map(tuple, keys[:, h]))
    pairs.update(map(tuple, keys[:, :, :3].reshape(-1, 6)))
    accum.append(
      dict(
        q=q[ix],
        pose=poses,
        elbow=elbow,
        confidence=conf,
        margin=margin[ix],
        motor=motors.numpy()[ix],
        batch=np.full(len(ix), i),
        draw=ix,
        extreme=~normal[ix],
        compact=mode[ix] < 3,
        contact_count=np.array([k[2] for k in keep]),
        min_mm=np.array([k[1] for k in keep]) * 1000,
        key=keys,
        novelty=np.array(rare).T,
      )
    )
    total = (i + 1) * n
    growth.append(
      dict(
        batch=i,
        drawn=total,
        accepted=total - len(fail),
        rate=1 - len(fail) / total,
        accepted_batch=len(ix),
        left_cells=len(hist[0]),
        right_cells=len(hist[1]),
        joint_cells=len(pairs),
        left_pose=len(dirs[0]),
        right_pose=len(dirs[1]),
      )
    )
    print(growth[-1], flush=True)
  data = {k: np.concatenate([a[k] for a in accum]) for k in accum[0]}
  data["weight"] = np.array(
    [[1 / np.sqrt(hist[h][tuple(key[h, :3])]) for h in (0, 1)] for key in data["key"]]
  )
  np.savez_compressed(ROOT / "configs.npz", **data)
  table(ROOT / "config_growth.csv", growth)
  table(ROOT / "config_rejections.csv", fail)
  save(
    ROOT / "bank.json",
    dict(
      seed=SEED,
      sha256=sha(ROOT / "configs.npz"),
      code=sha(__file__),
      growth=growth,
      extreme=int(data["extreme"].sum()),
      reasons=Counter(row["reason"] for row in fail),
      lower=lower,
      upper=upper,
      vmax=g.lim.vmax.numpy(),
      amax=g.lim.amax.numpy(),
      axes=AXES,
    ),
  )


if __name__ == "__main__":
  build()
