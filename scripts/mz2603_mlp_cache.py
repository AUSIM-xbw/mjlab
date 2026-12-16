"""Build verified Train-only examples from frozen and freshly executed receipts."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import (
  AUX_POS,
  AUX_VEL,
  TICK,
  measured,
  normalize,
  offline,
  stats,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import (
  BUFFER_VERSION,
  check_feature_cache,
  observer_dir,
)
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def legacy(f, row):
  if str(f["split"]) != "train" or str(f["source_sha256"]) != row["source_sha256"]:
    raise ValueError("Source mismatch")
  obs = f["observation"]
  z = np.column_stack((obs[:, 208:224], obs[:, 272:306], obs[:, 306:354]))
  for col, key in ((50, "command_q"), (66, "command_v"), (82, "applied_acceleration")):
    np.testing.assert_array_equal(z[1:, col : col + 16], f[key][:-1].astype(np.float32))
  mask = f["action_mask"]
  assert (f["mpc_period_ns"][mask] == TICK).all()
  return z, dict(
    a=f["action"],
    mask=mask,
    ik=f["ik_q"],
    elbow=f["ik_elbow"],
    ikmask=f["ik_mask"],
    q=f["reference_q"],
    v=f["reference_v"],
    valid=f["reference_valid"] & f["reference_supervise"][:, None, None],
    applied=f["applied_acceleration"],
    contact=f["self_contact_penetration_mm"],
  )


def fresh(f):
  s, c = f["body_state"], f["receipt"]
  prev = np.zeros_like(c)
  prev[1:] = c[:-1]
  prev[0, 0] = s[0, np.r_[0:2, 3:17]]
  return measured(s[:-1], prev)


def current(f, z, x, flags, s):
  y = f["teacher"]
  n = len(y)
  match = (
    np.isclose(z[:, 50:], y[:, 16:64], rtol=0, atol=1.0e-7).reshape(n, 3, 16).all(1)
  )
  mask = (y[:, 64:80] == 1) & (y[:, 273:274] == 0) & match & np.isfinite(y[:, :16])
  ids = flags[:, 0]
  include = (
    (ids >= 0) & (f["ik_admitted"][ids] != 0) & np.isin(f["ik_result"][ids], [1, 2])
  )
  if not np.array_equal(f["ik_stamp"][ids[include]], s[ids[include]]):
    raise ValueError("IK clock mismatch")
  angles = f["ik_elbow"][ids]
  ik = f["ik_q"][ids]
  hands = x[:, 18:20].astype(bool)
  valid = np.column_stack(
    (np.repeat(hands.any(1)[:, None], 2, axis=1), np.repeat(hands, 7, axis=1))
  )
  return dict(
    a=y[:, :16],
    mask=mask,
    ik=ik,
    ikmask=valid & include[:, None] & np.isfinite(ik),
    elbow=np.stack((np.sin(angles), np.cos(angles)), 2).reshape(n, 4),
    q=y[:, 80:144].reshape(n, 4, 16),
    v=y[:, 144:208].reshape(n, 4, 16),
    valid=((y[:, 208:272] > 0) & (y[:, 272:273] == 0)).reshape(n, 4, 16),
    applied=f["receipt"][:, 3],
    contact=f["contact"],
  )


def encode(x, flags, d, scale):
  n = len(x)
  az = scale["a_scale"]
  q = x[:, 70:86]
  v = x[:, 86:102]
  ikmask = d["ikmask"] & (flags[:, 0:1] >= 0)
  mask = d["mask"]
  valid = d["valid"]
  matrix = [
    normalize(x, scale),
    np.where(mask, d["a"] / az, 0),
    mask,
    np.where(ikmask, (d["ik"] - q) / AUX_POS, 0),
    np.nan_to_num(d["elbow"], nan=0),
    ikmask,
    np.where(valid, (d["q"] - q[:, None]) / AUX_POS, 0),
    np.where(valid, (d["v"] - v[:, None]) / AUX_VEL, 0),
    valid,
    d["applied"] / az,
    flags[:, 2],
    flags[:, 3],
    d["contact"],
    (flags[:, 0] >= 0),
  ]
  arr = np.column_stack([np.asarray(a).reshape(n, -1) for a in matrix]).astype(
    np.float16
  )
  if arr.shape != (n, 792) or not np.isfinite(arr).all():
    raise ValueError("Malformed or nonfinite features or labels")
  return arr


def one(arg):
  root, row, scale, folder = arg
  idx = row["id"]
  key = folder / f"{idx}.json"
  if key.exists():
    e = read(key)
    check_feature_cache([e])
    assert row["sha256"] == e["sha256"] and sha(e["file"]) == e["cache_sha256"]
    return e
  assert (
    row.get("split", "train") == "train"
    and sha(row["pack"]) == row["sha256"]
    and sha(row["input"]) == row["input_sha256"]
  )
  with np.load(row["pack"]) as f, np.load(row["input"]) as inp:
    n = row["ticks"]
    assert np.array_equal(f["decision_ns"], np.arange(n) * TICK)
    origin = inp["target_available_ns"][0]
    s = inp["target_stamp_ns"] - origin
    r = inp["target_available_ns"] - origin
    old = "observation" in f
    if old:
      z, d = legacy(f, row)
    else:
      z = fresh(f)
    x, flags = offline(observer_dir(), z, s, r, inp["poses"])
    if not old:
      d = current(f, z, x, flags, s)
    drift = 0
    if old:
      drift = int(
        (np.max(np.abs(x[:, :20] - f["observation"][:, 140:160]), axis=1) > 1e-5).sum()
      )
      assert int(d["mask"].any(1).sum()) == row["action_ticks"]
    a = encode(x, flags, d, scale)
    path = key.with_suffix(".npy")
    np.save(path, a)
    keep = (d["mask"].any(1)) & (flags[:, 3] == 0)
    action = np.abs(d["a"][keep])
    speed = np.abs(x[keep, 36:52])
    e = dict(
      row,
      file=str(path),
      target_pose_buffer=BUFFER_VERSION,
      cache_sha256=sha(path),
      eligible=int(keep.sum()),
      ik=int(d["ikmask"].any(1).sum()),
      target_drift=drift,
      resets=int(flags[:, 2].sum()),
      guarded=int(flags[:, 3].sum()),
      contacts=int((d["contact"] > 1).sum()),
      v_hist=np.histogram(speed, bins=[0, 0.1, 0.5, 1, 2, 4, 6, np.inf])[0].tolist(),
      a_hist=np.histogram(action, bins=[0, 1, 5, 10, 20, 40, 60, np.inf])[0].tolist(),
    )
    dump(key, e)
    return e


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("mode", choices=("first", "existing", "new"))
  parser.add_argument("--workers", type=int, default=4)
  parser.add_argument("--limit", type=int)
  args = parser.parse_args()
  root = args.root
  scale = stats(root)
  folder = root / "cache"
  folder.mkdir(exist_ok=True)
  if args.mode == "new":
    rows = [read(p) for p in sorted((root / "demos").glob("*.json"))]
    rows = [e for e in rows if "error" not in e]
  else:
    rows = read(root / "freeze/existing.json")
    if args.mode == "first":
      base = Path(read(root / "freeze/protocol.json")["base"])
      first = {
        r["id"]
        for k in ("fixed", "new")
        for r in read(base / "cache" / k / "manifest.json")
      }
      rows = [r for r in rows if r["id"] in first]
      assert len(rows) == 178
  rows = rows[: args.limit]
  print("caching", args.mode, len(rows))
  results = []
  with ProcessPoolExecutor(
    max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
  ) as pool:
    for row in pool.map(one, [(root, e, scale, folder) for e in rows]):
      results.append(row)
      if len(results) % 50 == 0:
        print(len(results), sum(e["eligible"] for e in results))
  if not args.limit:
    dump(root / "freeze" / f"cache_{args.mode}.json", results)
  print(
    "total",
    len(results),
    {
      k: sum(e[k] for e in results)
      for k in ("eligible", "target_drift", "resets", "guarded", "contacts")
    },
  )


if __name__ == "__main__":
  main()
