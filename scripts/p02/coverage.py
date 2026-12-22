"""Sparse marginal coverage, cumulative intersection and equal-grid P01 reprojection."""

import multiprocessing as mp
import sys
from collections import defaultdict
from time import monotonic

import numpy as np
from benchmark_v1.common import checked, read, table
from p01.base import CACHE, manifest
from pilot06.signals import data

from .base import AX, BATCHES, LIBRARY, OUT, ROOT, artifact, cases_of, stage, xyzcode
from .cells import cfg, encode, points
from .evaluation import dynamics
from .records import load, write

IDX: tuple[np.ndarray, np.ndarray]
STAT = (
  "families",
  "q0",
  "ticks",
  "motion",
  "valid",
  "events",
  "own",
  "sum_mm",
  "sum_deg",
)
LAYERS = ["target", "accepted", "FK", "supervised"]


def geometry(p, q):
  key, both, rel, twist = encode(p)
  pitch, yaw, arms = cfg(q)
  for h in (0, 1):
    for step in (4, 2, 1):
      yield f"h{h}_{25 * step}", xyzcode(key[:, h], step)
    rot = key[:, h, 3] * 12 + key[:, h, 4]
    yield f"h{h}_rot", rot
    yield f"h{h}_pose", xyzcode(key[:, h], 4) * 576 + rot
    yield f"h{h}_arm", arms[:, h].astype(int)
  yield "both", both - 2**53
  yield "relative", rel
  yield "relative_rot", twist
  yield "waist", (yaw.astype(int) + 32) * 3 + pitch
  yield "arms", (arms[:, 0] * 13 + arms[:, 1]).astype(int)


def candidate():
  path = ROOT / "bank/cells.npz.zst"
  if path.exists():
    return
  acc = defaultdict(list)
  for i, h in enumerate(read(OUT / "coverage/bank.json")["blocks"]):
    with np.load(checked(LIBRARY / f"block{i:02}.npz", h)) as a:
      good = a["reason"] == 0
      for key, x in geometry(a["poses"][good], a["q"][good][:, AX]):
        acc[key].append(x)
  result = {}
  for name, xs in acc.items():
    keys, counts = np.unique(np.concatenate(xs), return_counts=True)
    result[name] = keys
    result[name + "_n"] = counts
  print("BANK MARGINALS", write(path, result))


def levels(c):
  f = c["fk"] == 0
  return dict(target=f, accepted=f & c["accepted"], FK=~f, supervised=f & c["valid"])


def summary(key, f, q, x, side):
  cells, inv = np.unique(key, return_inverse=True)

  def distinct(a):
    marker = np.unique(inv.astype("i8") * 100000 + a)
    return np.bincount(marker // 100000, minlength=len(cells))

  def total(z):
    return np.bincount(inv, weights=z, minlength=len(cells))

  ticks = x["ticks"]
  moving = ((x["linear"] > 0) | (x["spin"] > 0)) if side else x["motion"]
  cols = [
    distinct(f),
    distinct(q),
    total(ticks),
    total(moving * ticks),
    total(ticks * x["valid"]),
    total(x["event"]),
  ]
  if side:
    cols.extend([total(ticks * x["own"]), total(x["mm"]), total(x["deg"])])
  return np.column_stack([cells.astype("i8"), *cols])


def combine(xs):
  a = np.concatenate(xs)
  ids, inv = np.unique(a[:, 0].astype("i8"), return_inverse=True)
  out = np.zeros((len(ids), a.shape[1]))
  out[:, 0] = ids
  for i in range(1, a.shape[1]):
    out[:, i] = np.bincount(inv, weights=a[:, i])
  return out


def reduce_points(x, combos, family, initial):
  out = {}
  for layer, mask in levels(x).items():
    for h in (0, 1):
      z = x[mask & (x["h"] == h)]
      idx = z["id"]
      f, q = family[idx], initial[idx]
      pre = layer + f"_h{h}_"
      for step in (4, 2, 1):
        key = xyzcode(z["xyz"], step)
        out[pre + str(step * 25)] = summary(key, f, q, z, True)
      rot = z["axis"].astype(int) * 12 + z["twist"]
      out[pre + "rot"] = summary(rot, f, q, z, True)
      out[pre + "pose"] = summary(xyzcode(z["xyz"], 4) * 576 + rot, f, q, z, True)
      out[pre + "arm"] = summary(z["arm"], f, q, z, True)
  for layer, mask in levels(combos).items():
    z = combos[mask]
    i = z["id"]
    for name, key in [
      ("both", z["both"] - 2**53),
      ("relative", z["rel"]),
      ("relative_rot", z["rot"]),
      ("arms", z["arms"]),
      ("waist", (z["yaw"].astype(int) + 32) * 3 + z["pitch"]),
    ]:
      out[layer + "_" + name] = summary(key, family[i], initial[i], z, False)
  return out


def indexed(cases):
  fs = {}
  qs = {}
  return (
    np.array([fs.setdefault(c["family_id"], len(fs)) for c in cases]),
    np.array([qs.setdefault(tuple(c["q0"]), len(qs)) for c in cases]),
  )


def reference():
  path = ROOT / "bank/P01.npz.zst"
  if path.exists():
    return
  cs = manifest()
  ps = []
  js = []
  for i, c in enumerate(cs):
    p, w, _ = data(c, True)
    with np.load(CACHE / (c["id"] + ".npz")) as f:
      w["hand"] = f["hand"]
      w["axis"] = f["axis"]
    actual = w["body_state"][: len(p), 38:52].reshape(-1, 2, 7)
    ev = dict(
      own=np.zeros(len(p), bool),
      actual=actual,
      bins=dynamics(p)[1],
      measured=dynamics(actual)[1],
      errors=np.zeros((len(p), 2, 2)),
    )
    x, y = points(i, p, w, ev)
    ps.append(x)
    js.append(y)
  print(
    "P01",
    write(path, reduce_points(np.concatenate(ps), np.concatenate(js), *indexed(cs))),
  )


def partial(task):
  key, i, paths = task
  f = stage(key) / "statistics/marginals" / f"{i:03}.npz.zst"
  if f.exists():
    return f
  z = [load(p / "cells.npz.zst") for p in paths]
  x, y = [np.concatenate([c[n] for c in z]) for n in ("pts", "joint")]
  write(f, reduce_points(x, y, *IDX))
  return f


def extract(key, n):
  global IDX
  root = stage(key)
  path = root / "marginals.npz.zst"
  if path.exists():
    return
  cs = cases_of(key)
  IDX = indexed(cs)
  folders = sorted((root / "statistics/native").glob("[0-9]*"))
  assert sum(len(read(d / "done.json")["ids"]) for d in folders) == len(cs)
  assert all(
    cs[x - 1]["family_id"] != cs[x]["family_id"] for x in range(120, len(cs), 120)
  )
  jobs = [(key, i // 2, folders[i : i + 2]) for i in range(0, len(folders), 2)]
  with mp.get_context("fork").Pool(n) as pool:
    parts = pool.map(partial, jobs)
  grouped = defaultdict(list)
  for f in parts:
    for name, v in load(f).items():
      grouped[name].append(v)
  agg = {name: combine(v) for name, v in grouped.items()}
  assert agg["target_h0_100"][:, 3].sum() == 4000 * len(cs)
  obj = {}
  for h in (0, 1):
    a = agg[f"target_h{h}_100"]
    obj[f"key{h}"] = a[:, 0].astype("i8")
    obj[f"count{h}"] = a[:, 1].astype("i8")
  artifact(root / "family100.npz", **obj)
  print(key, "MARGINALS", write(path, agg))


def compare(key):
  bank = load(ROOT / "bank/cells.npz.zst")
  old = load(ROOT / "bank/P01.npz.zst")
  batches = ["DEV"] if key == "DEV" else BATCHES[: BATCHES.index(key) + 1]
  prev = {}
  first = {}
  reports = []
  for b in batches:
    store = {}
    raw = load(stage(b) / "marginals.npz.zst")
    for name, v in raw.items():
      layer, k = name.split("_", 1)
      last = prev.get(name, v[:0])
      union = combine([last, v])
      if name not in first:
        first[name] = union[:, 0]
      store[name] = union
      u = union[:, 0]
      current = v[:, 0]
      in_bank = np.intersect1d(u, bank[k], assume_unique=True).size
      reports.append(
        dict(
          batch=b,
          layer=layer,
          grid=k,
          batch_cells=len(v),
          cumulative=len(u),
          previous=len(last),
          new=len(u) - len(last),
          new_from_first=len(u) - len(first[name]),
          P01=len(old[name]),
          new_from_P01=len(np.setdiff1d(u, old[name][:, 0], assume_unique=True)),
          bank_intersection=in_bank,
          bank_cells=len(bank[k]),
          outside_bank=len(u) - in_bank,
          outside_prior_batch=len(
            np.setdiff1d(current, last[:, 0], assume_unique=True)
          ),
          ticks=int(union[:, 3].sum()),
          motion_s=union[:, 4].sum() / 200,
          valid=int(union[:, 5].sum()),
          independent3=int((union[:, 1] >= 3).sum()),
          mean_families=float(union[:, 1].mean()) if len(union) else 0,
        )
      )
    for item in reports[-len(store) :]:
      k = str(item["grid"])
      if item["layer"] != "target":
        continue
      v = store["target_" + k]
      hit = store["supervised_" + k][:, 0]
      miss = ~np.isin(v[:, 0], hit, assume_unique=True)
      item.update(no_supervision=int(miss.sum()), hole_ticks=int(v[miss, 3].sum()))
    prev = store
  root = stage(key)
  write(root / "cumulative.npz.zst", prev)
  table(root / "coverage.csv", reports)
  print(
    "GROWTH",
    [
      (r["grid"], r["cumulative"], r["new"])
      for r in reports
      if r["batch"] == key and r["layer"] == "supervised"
    ][:5],
  )


def main(key, n):
  start = monotonic()
  candidate()
  reference()
  extract(key, n)
  compare(key)
  print("COVERAGE", key, round(monotonic() - start, 1))


if __name__ == "__main__":
  main(sys.argv[1], int(sys.argv[2]))
