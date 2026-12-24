"""Cross-check actual browser exports against independent FK and A2 capsule diagnostics."""

import csv
import json
import os
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

root = Path(os.environ["MV"])
work = root / "work"
p = Path(os.environ["MZ"])
meta = json.loads((work / "live-meta.json").read_text())
y = yaml.safe_load((p / "analytic_ik_service_node.yaml").read_text())
q0 = np.array(meta["q"])
robot = mj.MjModel.from_xml_path(str(p / "scene.xml"))
data = mj.MjData(robot)
ix = [int(robot.joint(j).qposadr[0]) for j in meta["names"]]
body = [robot.body(i + "arm09_link").id for i in "LR"]
bounds = np.array(
  [
    [y[s + "_arm"]["joint_" + k + "_bound"] for s in ("left", "right")]
    for k in ("lower", "upper")
  ]
).reshape(2, 14)
result = {}
for key in ("combined", "pair"):
  params = json.loads((work / f"live-{key}.json").read_text())
  with (work / f"live-{key}.csv").open() as f:
    reader = csv.reader(f)
    next(reader)
    rows = list(reader)
  side = np.array([int(row[0] == "R") for row in rows])
  ids = np.arange(len(side))
  x = np.asarray([row[1:] for row in rows], dtype="f8")
  q = np.column_stack((np.deg2rad(x[:, 6:9]), x[:, 14:]))
  assert (
    np.isfinite(x).all()
    and np.all(q[:, 2] == 0.0)
    and abs(q[:, 0]).max() <= np.pi / 3 + 1e-6
  )
  assert q[:, 1].max() <= 0.800001 and q[:, 1].min() >= 0
  arms = np.degrees(q[:, 3:])
  assert (arms >= bounds[0] - 1e-4).all() and (arms <= bounds[1] + 1e-4).all()
  mx = np.degrees(abs(q[:, 3:] - q0[3:])).max()
  assert mx <= params["settings"]["angle"] + 1e-4
  payload = q[:, [0, 1] + list(range(3, 17))].astype("<f4").tobytes()
  out = subprocess.check_output(
    [work / "validate-live", os.environ["IK"]], input=payload
  )
  a = np.frombuffer(out, "<f4").reshape(len(x), 44)
  gap = a[:, :12].min(1) * 1000
  fk = a[:, 12:].reshape(-1, 2, 4, 4).swapaxes(2, 3).astype(float)
  assert gap.min() >= params["settings"]["margin"] - 1e-5
  diff = abs(gap - x[:, 12])
  assert diff.max() < 0.003

  def errors(t, pos, rot):
    err = np.linalg.norm(t[:, :3, 3] * 1000 - pos, axis=1)
    rad = R.from_matrix(t[:, :3, :3] @ rot.transpose(0, 2, 1)).magnitude()
    return [float(err.max()), float(np.rad2deg(rad).max())]

  def expected(s, angles):
    return (
      R.from_euler("xyz", angles, degrees=True).as_matrix()
      @ np.array(meta["tcp"])[s, :3, :3]
    )

  active = errors(fk[ids, side], x[:, :3], expected(side, x[:, 9:12]))
  assert active[0] < 0.05 and active[1] < 0.02
  if params["settings"]["follow"]:
    passive = np.max(
      abs(q[:, 3:].reshape(-1, 2, 7)[ids, 1 - side] - q0[3:].reshape(2, 7)[1 - side])
    )
    assert passive < 1e-6
  else:
    pins = params["query"]["pins"]
    pos = (
      np.array(meta["tcp"])[1 - side, :3, 3] * 1000
      + np.array([a["d"] for a in pins])[1 - side]
    )
    angles = np.array([a["r"] for a in pins])[1 - side]
    passive = errors(fk[ids, 1 - side], pos, expected(1 - side, angles))
    assert max(passive) < 0.05
  probe = np.random.default_rng(2603).choice(
    ids, size=min(1200, len(ids)), replace=False
  )
  T = np.zeros((len(probe), 4, 4))
  for i, j in enumerate(probe):
    data.qpos[ix] = q[j]
    mj.mj_kinematics(robot, data)
    b = body[side[j]]
    T[i, :3, :3] = data.xmat[b].reshape(3, 3)
    T[i, :3, 3] = data.xpos[b]
  p2 = errors(T, x[probe, :3], expected(side[probe], x[probe, 9:12]))
  assert max(p2) < 0.05
  result[key] = dict(
    n=len(rows),
    min_mm=float(gap.min()),
    max_gap_delta_mm=float(diff.max()),
    max_act_err_mm_deg=active,
    passive_error=passive,
    mj_n=len(probe),
    mj_max_err_mm_deg=p2,
    max_joint_delta_deg=float(mx),
    passes=True,
  )
  print(key, result[key])
(work / "live-fk.json").write_text(json.dumps(result, indent=2))
