"""Re-read the frozen inputs, including the controllable and non-scoring windows."""

import os
from collections import Counter
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from benchmark_v1.common import DT, checked, episode, load, read, save, sha, table
from benchmark_v1.runtime import gate

from .generate import context, coverage
from .space import AX, HZ


def inspect(c, folder):
  g, s, _ = context(folder)
  n = c["samples"]
  p = checked(folder / c["input"], c["input_sha256"])
  u = load(p)
  assert set(u) == {"poses", "stamp_ns", "available_ns", "q0", "v0"}
  assert c["ticks"] == n + 59 and c["split"] == "development"
  assert np.array_equal(u["q0"], s.q0) and np.array_equal(u["v0"], np.zeros(19))
  for k in ("stamp_ns", "available_ns"):
    np.testing.assert_array_equal(u[k], np.arange(n) * DT)
  assert all(0 <= a < b <= n for a, b in c["windows"].values())
  _, outer = gate(episode(folder, c), c["ticks"])
  assert not outer["outer_reason"].any() and not outer["bypass"][:n].any()
  j = c["side"]
  targets = u["poses"]
  cells = s.targets(j, targets)
  w = load(checked(folder / c["witness"], c["witness_sha256"]))
  np.testing.assert_array_equal(w["cell"], cells)
  qs = w["q19"]
  assert qs.shape == (n, 19)
  v = np.diff(qs[:, AX], axis=0) * HZ
  vfrac = np.max(abs(v) / g.lim.vmax.numpy())
  afrac = np.max(abs(np.diff(v, axis=0) * HZ) / g.lim.amax.numpy())
  assert vfrac <= 1 and afrac <= 1
  proof = s.certify(g, qs, targets)
  for k, x in proof.items():
    if x is None:
      assert c["feasibility"][k] is None
      continue
    np.testing.assert_allclose(x, c["feasibility"][k], rtol=1e-6, atol=1e-7)
  delta = targets[:, j, :3] - s.home[j, :3]
  delta[:, 1] *= (-1) ** j
  if c["scenario"] == "S02":
    for lo, hi in c["windows"].values():
      speed = np.linalg.norm(np.diff(delta[lo:hi], axis=0), axis=1) * 1000 * HZ
      np.testing.assert_allclose(speed, c["parameters"]["speed_mm_s"], atol=1e-7)
  if c["scenario"] == "S07":
    assert np.any(~s.valid[0, j, cells])
  if c["id"] == "S01_control":
    np.testing.assert_array_equal(delta, 0)
  else:
    assert np.max(abs(delta)) > 0.001
  if j == 1:
    left = load(folder / "inputs" / (c["pair"] + "_L.npz"))["poses"]
    np.testing.assert_allclose(delta, left[:, 0, :3] - s.home[0, :3], atol=1e-12)
  if "speed_of" in c["parameters"]:
    name = c["parameters"]["speed_of"] + "_" + "LR"[j] + ".npz"
    np.testing.assert_array_equal(targets, load(folder / "inputs" / name)["poses"][::2])
  return dict(
    suite=c["suite"],
    id=c["id"],
    side=j,
    peak_v_fraction=vfrac,
    peak_a_fraction=afrac,
    **proof,
  )


def verify(folder, m, workers):
  f = read(folder / "freeze.json")
  for name, h in f["code"].items():
    checked(folder / "generator" / name, h)
  checked(
    Path(os.environ["MZ2603_RESET_SPACE"]) / "work" / "validate-live", f["validator"]
  )
  cases = m["cases"]
  assert len({c["input_sha256"] for c in cases}) == len(cases)
  assert {x["scenario"] for x in cases if x["suite"] == "B2"} == {
    f"S0{i}" for i in range(1, 9)
  }
  with get_context("fork").Pool(workers) as pool:
    rows = pool.map(partial(inspect, folder=folder), cases)
  _, s, _ = context(folder)
  out = folder.parent / "verification"
  table(out / "per_path.csv", rows)
  result = dict(
    manifest=sha(folder / "manifest.json"),
    cases=len(rows),
    suites=Counter(c["suite"] for c in cases),
    families=Counter(c["scenario"] for c in cases),
    target_samples=sum(c["samples"] for c in cases),
    held_outside=0,
    coverage=coverage(folder, s, cases),
    min_gap_mm=min(r["min_gap_mm"] for r in rows),
    peaks={
      k: max(r[k] for r in rows)
      for k in (
        "peak_arm_deg",
        "fk_mm",
        "fk_deg",
        "peak_v_fraction",
        "peak_a_fraction",
        "inverse_effort_ratio",
        "pitch_max_rad",
      )
    },
  )
  save(out / "verified.json", result)
  print(result)
