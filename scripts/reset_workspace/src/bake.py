"""Package the frozen P2 mesh tree and the A2 static inverse-kinematics sweep."""

import gzip
import hashlib
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

B = Path(os.environ["MV"])
P = Path(os.environ["MZ"])
Z = Path(os.environ["Z"])
wrk = B / "work"


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


y = yaml.safe_load((P / "analytic_ik_service_node.yaml").read_text())
r = y["general_config"]
q = np.r_[
  r["reset_home_waist_qpos"], r["reset_home_left_qpos"], r["reset_home_right_qpos"]
]
names = [f"Waist{i}_Joint" for i in [1, 2, 3]] + [
  f"{s}arm{j}_Joint" for s in "LR" for j in range(1, 8)
]
m = mj.MjModel.from_xml_path(str(P / "scene.xml"))
d = mj.MjData(m)
mj.mj_resetDataKeyframe(m, d, 0)
ix = np.array([m.joint(n).qposadr[0] for n in names])
d.qpos[ix] = q
d.qpos[-2:] = 0
mj.mj_forward(m, d)


def T(body):
  b = d.body(body)
  a = np.eye(4)
  a[:3, :3] = b.xmat.reshape(3, 3)
  a[:3, 3] = b.xpos
  return a


def matrices():
  # At yaw=pitch=roll=0 both CAD parallel mechanisms are at the zero branch.
  zero = {}
  geo = json.load((P / "geometry.json").open())
  for item in geo["sides"]:

    def xyz(k, item=item):
      return np.array(item[k]["xyz"])

    base = T("waist03_link")
    for link, x in zip(
      ["crank", "rod", "spring_cylinder", "spring_rod"],
      [
        xyz("crank"),
        xyz("crank") + xyz("swing"),
        xyz("upper"),
        xyz("upper") + xyz("slide"),
      ],
      strict=True,
    ):
      z = base.copy()
      z[:3, 3] += base[:3, :3] @ x
      zero[item["prefix"] + "_" + link + "_link"] = z
    assert np.allclose(
      zero[item["prefix"] + "_rod_link"] @ np.r_[xyz("tip"), 1],
      T("waist01_link") @ np.r_[xyz("anchor"), 1],
      atol=1e-7,
    )
  return zero


fixed = matrices()
inputs = {
  str(p.name): sha(p)
  for p in [
    P / "scene.xml",
    P / "geometry.json",
    P / "mz2603.urdf",
    P / "analytic_ik_service_node.yaml",
    Z / "native/libmz2603_distillation_native.so",
  ]
}
for k, h in json.load((P / "sha.json").open()).items():
  if k in inputs:
    assert inputs[k] == h
mesh = []
stream = bytearray()


def pack(x):
  stream.extend(bytes((-len(stream)) % 4))
  offset = len(stream)
  stream.extend(x.tobytes())
  return [offset, x.size]


for g in range(m.ngeom):
  if m.geom_group[g] != 1:
    continue
  b = int(m.geom_bodyid[g])
  name = m.body(b).name
  mid = m.geom_dataid[g]
  # MuJoCo has already applied STL units, and recentered each mesh.
  N = m.mesh_vertnum[mid]
  a = m.mesh_vertadr[mid]
  t = m.mesh_faceadr[mid]
  v = m.mesh_vert[a : a + N] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
  faces = m.mesh_face[t : t + m.mesh_facenum[mid]]
  mat = fixed.get(name, T(name))
  if name in fixed:
    v = v @ mat[:3, :3].T + mat[:3, 3]
  # Rest-pose coordinates in base_link. The runtime applies joint delta rotations.
  entry = dict(
    name=name,
    v=pack(v.astype("<f4")),
    f=pack(faces.astype("<u2")),
    color=m.geom_rgba[g, :3].round(3).tolist(),
    side=-1,
    joint=-1,
  )
  if name[0] in "LR" and name[1:4] == "arm":
    entry.update(side=int(name[0] == "R"), joint=min(int(name[4:6]), 7) - 1)
  mesh.append(entry)
assert len(mesh) == 30
segments = []
for side in range(2):
  arm = []
  for n in names[3 + 7 * side : 10 + 7 * side]:
    j = m.joint(n).id
    arm.append(
      dict(
        name=n,
        at=d.xanchor[j].tolist(),
        axis=d.xaxis[j].tolist(),
        bounds=m.jnt_range[j].tolist(),
      )
    )
  segments.append(arm)
rig = [list(map(float, k.split())) for k in (wrk / "rig.txt").read_text().splitlines()]
tcp = [np.array(rig[j : j + 4]) for j in [6, 15]]
caps = rig[19:25]
pairs = rig[25:]
assert len(pairs) == 12
for a, n in zip(tcp, ["Larm09_link", "Rarm09_link"], strict=True):
  assert np.max(abs(T(n) - a)) < 0.00005
meta = dict(
  grid=rig[0][:7],
  step=rig[0][7],
  tcp=[u.tolist() for u in tcp],
  theta=[rig[k][3] for k in [1, 10]],
  q=q.tolist(),
  names=names,
  head=d.qpos[3:5].tolist(),
  joints=segments,
  capsules=caps,
  pairs=pairs,
  meshes=mesh,
  hashes=inputs,
  collision=y["wbs_solver"]["self_collision_check"],
  halfTheta=y["wbs_solver"]["solver_params"]["theta_search_half_range"],
  meshHash=hashlib.sha256(stream).hexdigest(),
)
(wrk / "mesh.bin").write_bytes(stream)
(wrk / "asset.json").write_text(json.dumps(meta, separators=(",", ":")))
(wrk / "mesh.gz").write_bytes(gzip.compress(stream, compresslevel=6, mtime=0))
# Structure-of-arrays for faster, lossless decompression in a file:// page.
raw = (wrk / "atlas.bin").read_bytes()
meta["atlasHash"] = hashlib.sha256(raw).hexdigest()
size = np.prod(rig[0][3:6], dtype=int)
nmax = int(2 * size)
counts = np.empty(nmax, "u1")
pos = 0
data = []
for k in range(nmax):
  num = raw[pos]
  pos += 1
  counts[k] = num
  if num and num != 255:
    data.append(np.frombuffer(raw, "<f4", 13 * num, offset=pos).reshape(-1, 13))
    pos += 52 * num
assert pos == len(raw)
pool = np.concatenate(data)
assert np.isfinite(pool).all()
assert np.all(pool[:, 11] > 0)
# Cross-check a deterministic set of candidates against P2 FK including the
# wrist-to-fingertip transform. Capture the reference values for browser QA.
start = np.r_[0, np.cumsum(np.where(counts == 255, 0, counts).astype(int))]
indices = np.nonzero(np.logical_and(counts > 0, counts < 255))[0]
rng = np.random.default_rng(2603)
test = []
for k in rng.choice(indices, 1200, replace=False):
  side = int(k // size)
  i = int(k % size)
  rec = int(rng.integers(start[k], start[k + 1]))
  u = pool[rec]
  d.qpos[ix] = q
  d.qpos[ix[3 + side * 7 : 10 + side * 7]] = u[:7]
  mj.mj_kinematics(m, d)
  actual = T(("R" if side else "L") + "arm09_link")
  grid = rig[0][:7]
  off = (
    (np.array([i % 39, i // 39 % 48, i // 1872]) + grid[:3])
    * np.array([1, 1 - 2 * side, 1])
    * 0.020
  )
  delta = np.linalg.norm(actual[:3, 3] - tcp[side][:3, 3] - off)
  rot = Rotation.from_matrix(actual[:3, :3] @ tcp[side][:3, :3].T).magnitude()
  test.append([delta * 1000, np.degrees(rot)])
maxima = np.max(test, axis=0)
print("P2 sampled", len(test), "max err mm,deg", maxima)
assert maxima[0] < 0.15 and maxima[1] < 0.03


# Per-array byte shuffle improves compression, preserving all original bits.
def encode(counts, pool):
  return gzip.compress(
    counts.tobytes() + np.ascontiguousarray(pool).view("u1").T.tobytes(),
    compresslevel=5,
    mtime=0,
  )


(wrk / "atlas.gz").write_bytes(encode(counts, pool))
(wrk / "asset.json").write_text(json.dumps(meta, separators=(",", ":")))
(wrk / "check.json").write_text(
  json.dumps(
    dict(
      cells=nmax,
      meshes=len(mesh),
      ik_options=len(pool),
      n_P2=len(test),
      max_mm=maxima[0],
      max_deg=maxima[1],
      min_reset_mm=min(x[-1] for x in pairs) * 1000,
      hash=meta["atlasHash"],
    ),
    indent=2,
  )
)
print(
  "geometry",
  len(mesh),
  "candidates",
  len(pool),
  "packed kB",
  *[round((wrk / f).stat().st_size / 1024) for f in ["mesh.gz", "atlas.gz"]],
)
