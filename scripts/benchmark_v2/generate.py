"""Freeze V2 only after both sides of every proposed motion have a timed witness."""

import os
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfile

import numpy as np
from benchmark_v1.common import DT, digest, load, read, save, sha, table
from benchmark_v1.generate import JOINT_NAMES, Geometry
from scipy.interpolate import CubicSpline
from scipy.spatial import KDTree

from . import motions
from .space import FILES, Outside, Space

HERE = Path(__file__).parent


@lru_cache(maxsize=1)
def context(folder):
  g = Geometry()
  s = Space(folder / "space")
  return g, s, g.fk(s.q0)


def witness(g, s, initial, poses, waist):
  # MuJoCo and native A2 differ by ~0.01 mm at reset. Solve for displacements
  # relative to each model's reset, then check every tick against native A2 FK.
  n = len(poses)
  keys = np.unique(np.r_[np.arange(0, n, 5), n - 1])
  targets = np.tile(initial, (len(keys), 1, 1))
  targets[:, :2, :3] += poses[keys, :2, :3] - s.home[:, :3]
  q = s.q0.copy()
  path = []
  for i, p in zip(keys, targets, strict=True):
    q = q.copy()
    q[:2] = waist[i]
    try:
      q = g.solve(q, p)
    except ValueError as e:
      raise Outside("IK continuation") from e
    path.append(q)
  full = CubicSpline(keys, path, bc_type="clamped")(np.arange(n))
  full[:, :2] = waist
  return full


def build(folder, c, side):
  g, s, initial = context(folder)
  xyz = c["xyz"] * [1, (-1) ** side, 1]
  waist = c["waist"] * [(-1) ** side, 1]
  p = np.tile(initial, (len(xyz), 1, 1))
  p[:, :2] = s.home
  p[:, side, :3] += xyz * 0.001
  cells = s.targets(side, p)
  q = witness(g, s, initial, p, waist)
  proof = s.certify(g, q, p)
  t = np.arange(len(xyz)) * DT
  static = c["pair"] == "S01_control"
  name = c["pair"] if static else c["pair"] + "_" + "LR"[side]
  spec = {k: v for k, v in c.items() if k not in ("xyz", "waist")}
  moving = [] if static else [side]
  spec.update(
    id=name,
    moving=moving,
    hand_roles=["moving" if j in moving else "holding" for j in range(2)],
    side=side,
    source="A2 reset workspace",
    split="development",
    samples=len(t),
    ticks=len(t) + 59,
    q0=s.q0,
    v0=g.zero,
    status="sampled_valid",
    feasibility=proof,
    max_jump_mm=np.linalg.norm(np.diff(xyz, axis=0), axis=1).max(),
    unique_cells=len(np.unique(cells)),
    requires_waist_samples=int((~s.valid[0, side, cells]).sum()),
  )
  return (
    spec,
    dict(stamp_ns=t, available_ns=t, poses=p, q0=s.q0, v0=g.zero),
    dict(q19=q, cell=cells),
  )


def store(folder, built):
  c, x, w = built
  for k, v in (("input", x), ("witness", w)):
    loc = folder / ("inputs" if k == "input" else "witnesses") / (c["id"] + ".npz")
    np.savez_compressed(loc, **v)
    c[k] = str(loc.relative_to(folder))
    c[k + "_sha256"] = sha(loc)
  return c


def propose(job):
  folder, kind, data = job
  reasons = Counter()
  if kind == "sweep":
    k, i = data
    _, space, _ = context(folder)
    candidates = motions.sweep(space, k, i)
    label = f"sweep_{k:02d}"
  else:
    label = data["pair"]
    candidates = [data]
  for candidate in candidates:
    try:
      sides = [0] if label == "S01_control" else [0, 1]
      built = [build(folder, candidate, side) for side in sides]
      if kind == "sweep" and k % 8 == 0:
        fast = motions.faster(candidate)
        built.extend(build(folder, fast, side) for side in sides)
      if candidate["scenario"] == "S07" and not all(
        x[0]["requires_waist_samples"] for x in built
      ):
        raise Outside("no waist-dependent cells")
    except Outside as e:
      reasons[str(e)] += 1
      continue
    return [store(folder, x) for x in built], dict(
      pair=label, accepted=True, retries=sum(reasons.values()), issues=dict(reasons)
    )
  return [], dict(
    pair=label, accepted=False, retries=sum(reasons.values()), issues=dict(reasons)
  )


def jobs(folder, s, seed):
  regular = [
    *motions.calibrations(seed),
    motions.case(
      "B2",
      "S01",
      "control",
      np.zeros((1601, 3)),
      {"hold": [200, 1400], "active": [200, 1200]},
    ),
    *motions.standards(),
    *motions.continuous(seed),
  ]
  for c in regular:
    yield folder, "named", c
  for k, i in motions.regions(s):
    yield folder, "sweep", (k, i)


def coverage(folder, s, cases):
  rows = []
  for side in range(2):
    ids = [
      load(folder / c["witness"])["cell"]
      for c in cases
      if c["suite"] != "Calibration8" and c["side"] == side
    ]
    ids = np.unique(np.concatenate(ids))
    pts = s.grid[s.allowed[side]]
    d = KDTree(s.grid[ids]).query(pts)[0]
    rows.append(
      dict(
        hand=["left", "right"][side],
        reachable=len(pts),
        hit=len(ids),
        within_60mm=int((d <= 60).sum()),
        within_100mm=int((d <= 100).sum()),
        farthest_uncovered_mm=float(d.max()),
        min_xyz_mm=s.grid[ids].min(0),
        max_xyz_mm=s.grid[ids].max(0),
      )
    )
  return rows


def generate(folder, workers):
  if (folder / "freeze.json").exists():
    raise ValueError(f"Already frozen: {folder}")
  for name in ("inputs", "witnesses", "space", "generator"):
    (folder / name).mkdir(parents=True, exist_ok=True)
  versions = ("generate.py", "motions.py", "space.py")
  for name in versions:
    copyfile(HERE / name, folder / "generator" / name)
  for name in FILES:
    copyfile(
      Path(os.environ["MZ2603_RESET_SPACE"]) / "waist-ellipse" / name,
      folder / "space" / name,
    )
  s = Space(folder / "space")
  protocol = read(HERE / "protocol.json")
  pending = list(jobs(folder, s, protocol["seed"]))
  cases = []
  attempts = []
  with get_context("fork").Pool(workers) as pool:
    for block, log in pool.imap_unordered(propose, pending):
      cases.extend(block)
      attempts.append(log)
      if not block or len(attempts) % 20 == 0:
        print("checked", len(attempts), "/", len(pending), log, flush=True)
  table(folder / "proposals.csv", sorted(attempts, key=lambda x: x["pair"]))
  missing = [e["pair"] for e in attempts if not e["accepted"]]
  if missing:
    raise ValueError(f"Unresolved motions: {missing}")
  order = [x["pair"] if k == "named" else f"sweep_{x[0]:02d}" for _, k, x in pending]
  cases.sort(
    key=lambda x: (
      order.index(x["parameters"].get("speed_of", x["pair"])),
      x["pair"],
      x["side"],
    )
  )
  sizes = Counter(c["suite"] for c in cases)
  assert len({c["id"] for c in cases}) == len(cases)
  assert sizes["Calibration8"] == 8 and set(sizes) == set(protocol["suites"])
  small = [
    "S01_control",
    "S01_outer_L",
    "S02_X_50_L",
    "S03_Z_1_R",
    "S04_fast_L",
    "S05_1.25_R",
    "S06_arc_L",
    "S06_curve_R",
    "S07_far_L",
    "S07_far_R",
    "S08_brisk_L",
    "S08_brisk_R",
    "sweep_00_L",
    "sweep_01_R",
    "continuous_24_L",
    "continuous_24_R",
  ]
  assert set(small) <= {c["id"] for c in cases}
  a2 = read(Path(os.environ["Z"]) / "review/limits.json")
  previous = read(Path(os.environ["BENCH"]) / "manifests/manifest.json")["limits"]
  student = dict(previous, q_lower_rad=a2["q_lower_rad"], q_upper_rad=a2["q_upper_rad"])
  rows = coverage(folder, s, cases)
  table(folder / "coverage.csv", rows)
  table(
    folder / "tasks.csv",
    [
      {k: v for k, v in c.items() if k not in ("q0", "v0", "feasibility")}
      | c["feasibility"]
      for c in cases
    ],
  )
  save(
    folder / "manifest.json",
    dict(
      version=protocol["version"],
      protocol=protocol,
      limits={"A2": a2, "student": student},
      axes=JOINT_NAMES,
      L1=small,
      L2=sizes,
      cases=cases,
      isolation={"Test_opened": False, "training": False},
      space=FILES,
      coverage=rows,
    ),
  )
  save(
    folder / "freeze.json",
    dict(
      sha256=sha(folder / "manifest.json"),
      inputs=len(cases),
      protocol=digest(protocol),
      code={k: sha(folder / "generator" / k) for k in versions},
      validator=sha(Path(os.environ["MZ2603_RESET_SPACE"]) / "work/validate-live"),
    ),
  )
  print(sizes, rows, flush=True)
