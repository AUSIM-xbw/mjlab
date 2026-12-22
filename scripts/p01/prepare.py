"""Chronological conversion, one row per original tick. Never resample for statistics."""

import multiprocessing as mp
from collections import Counter
from time import monotonic

import numpy as np
from benchmark_v1.behavior import diff
from benchmark_v1.common import episode, load, save, sha, table
from pilot06.base import ROOT
from pilot06.signals import data, strata

from .base import CACHE, DEPS, JOINTS, OUT, REVIEW, N, manifest, path, roster
from .features import Kinematics, Observer, combine, packets

GROUP = np.r_[0:9, 2:9]
G: Kinematics


def masks(p, w, ok, y, comp):
  v = np.stack([strata(p[:, h])[0] for h in (0, 1)]).max(0)[:N]
  still = (np.arange(N) >= 40) & (v <= 1e-5).all(1)
  slow = (v[:, 0] > 1e-5) & (v[:, 0] < 20) & (v[:, 1] < 5)
  # Backward target increments only, never model inputs.

  dp, dr = diff(p[1:N].reshape(-1, 7), p[: N - 1].reshape(-1, 7))
  u = np.column_stack((dp.reshape(N - 1, 6), dr.reshape(N - 1, 6)))
  rev = np.r_[False, False, (u[1:] * u[:-1]).sum(1) < -1e-11]
  moving = (v > 1e-5).any(1)
  start = moving & ~np.r_[False, moving[:-1]]
  delta = np.where(np.isfinite(y), y - w["pre"][:N, 2], 0)
  return dict(
    still=still,
    slow=slow,
    startup=np.convolve(start.astype(int), np.ones(40), "full")[:N] > 0,
    reversal=np.convolve(rev.astype(int), np.ones(10), "full")[:N] > 0,
    dynamic=moving & ~slow,
    compressed=np.full(N, comp),
    changed=(delta**2).mean(1) >= 1,
    ready=ok,
  )


def squares(x, y, j, m):
  a = np.nansum(y**2, 0)
  n = np.isfinite(y).sum(0)
  task = np.zeros(2)
  vel = np.zeros(2)
  for h, cols in enumerate(DEPS):
    i = m[:, h]
    r = (j[i, h] @ y[i][:, cols, None]).reshape(-1, 2, 3)
    task += np.square(r).sum((0, 2))
    vel += np.square(x[i, 212 + h * 6 : 218 + h * 6].reshape(-1, 2, 3)).sum((0, 2))
  return np.r_[a, n, task, vel, m.sum()]


def convert(c):
  uid = c["id"]
  p, w, _ = data(c)
  flags = load(OUT / "flags" / (uid + ".npz"))
  packet = packets(episode(ROOT, c))
  obs = Observer(G)
  x = np.full((N, 514), np.nan)
  j = np.full((N, 2, 6, 9), np.nan)
  ok = np.zeros(N, bool)
  reasons = []
  start = []
  for k in range(N):
    z, jac = obs.step(packet[k], w["body_state"][k], w["pre"][k])
    reasons.append(obs.window.reason)
    if z is not None:
      ok[k] = True
      x[k], j[k] = z, jac
      if not ok[k - 1]:
        start.append(k)
  got = np.array(reasons) == "accepted"
  assert (got == flags["admitted"]).all(), (
    uid,
    np.where(got != flags["admitted"])[0][:8],
  )
  assert np.isfinite(x[ok]).all() and np.isfinite(j[ok]).all()
  raw = flags["tracking"]
  # No separate evidence of teacher-decided hold/brake in 06.
  active = np.zeros_like(raw)
  train = (raw | active) & ok[:, None]
  y = np.where(train, w["raw"][:N], np.nan)
  m = train[:, DEPS].all(2)
  sel = train.any(1)
  comp = c["kind"] == "compressed"
  more = masks(p, w, ok, y, comp)
  out = path(uid)
  np.save(out, combine(x, y, j))
  np.savez_compressed(
    CACHE / (uid + ".npz"),
    axis=train,
    hand=m,
    active=active,
    gate=np.array(reasons),
    **more,
  )
  full = raw.all(1)
  s = dict(
    target=N,
    tracking=full.sum(),
    exact=flags["exact"].all(1).sum(),
    active_axes=active.sum(),
    no_input=(~ok).sum(),
    no_input_valid=(~ok & full).sum(),
    no_input_missing=(~ok & ~full).sum(),
    no_label_ready=(ok & ~full).sum(),
    axes=train.sum(),
    left=m[:, 0].sum(),
    right=m[:, 1].sum(),
    sample=sel.sum(),
    true_zero_axes=(y == 0).sum(),
    starts=len(start),
    reconnects=sum(k > 5 for k in start),
    initial_reject=(np.array(reasons) == "trusted").sum(),
    zero_cases=int(not sel.any()),
    still_06=(full & more["still"]).sum(),
  )
  for name, f in flags.items():
    if f.ndim == 1:
      s[name + "_total"] = f.sum()
      s[name + "_sample"] = (sel & f).sum()
  for name in (
    "still",
    "slow",
    "startup",
    "reversal",
    "dynamic",
    "compressed",
    "changed",
  ):
    s[name] = (sel & more[name]).sum()
  for code in range(13):
    r = (flags["reason"] == code).any(1)
    s[f"reason{code}_no_input"] = (r & ~ok).sum()
    s[f"reason{code}_ready"] = (r & ok).sum()
  cat = "compressed" if comp else c["suite"]
  idx = dict(
    id=uid,
    split=c["split"],
    part=cat,
    kind=c["kind"],
    start_k=str(start),
    sha256=sha(out),
    mask_sha256=sha(out.with_suffix(".npz")),
  )
  return (
    idx,
    s,
    squares(x, y, j, m),
    np.square((w["raw"][:N] - w["pre"][:N, 2])[full]).sum(0),
  )


def scale(s):
  sq, n = s[:16], s[16:32]
  count = np.bincount(GROUP, weights=n)
  a = np.sqrt(np.bincount(GROUP, weights=sq) / count)
  t = np.sqrt(s[32:34] / s[-1])
  v = np.sqrt(s[34:36] / s[-1])
  return dict(
    axes=JOINTS,
    axis_count=n,
    group_count=count,
    group_raw=a,
    clamped=a < 0.1,
    action=np.maximum(a, 0.1)[GROUP],
    task=t,
    speed_raw=v,
    speed=np.maximum(v, 1e-4),
    hand_count=s[-1],
    floor_action=0.1,
    floor_speed=0.0001,
    units=["rad/s²", "m/s²,rad/s²", "m/s,rad/s"],
  )


def main():
  global G
  begin = monotonic()
  CACHE.mkdir(exist_ok=True)
  G = Kinematics()
  cases = [dict(c, split=r["split"]) for c, r in zip(manifest(), roster(), strict=True)]
  results = []
  with mp.get_context("fork").Pool(12) as pool:
    for row in pool.imap(convert, cases):
      results.append(row)
      if len(results) % 20 == 0:
        print(len(results), row[0]["id"], round(monotonic() - begin, 2))
  table(REVIEW / "samples.csv", [i | s for i, s, *_ in results])
  groups = []
  for split in ["Train", "Val", "All"]:
    rows = [x for x in results if split in ("All", x[0]["split"])]
    for dim in ["total", "part", "kind"]:
      for level in sorted({i.get(dim, "all") for i, *_ in rows}):
        group = [s for i, s, *_ in rows if i.get(dim, "all") == level]
        counts = Counter()
        for s in group:
          counts.update(s)
        groups.append(
          dict(split=split, by=dim, level=level, cases=len(group), **counts)
        )
  table(REVIEW / "denominators.csv", groups)
  train = [x for x in results if x[0]["split"] == "Train"]

  def stats(rows):
    return scale(np.sum([x[2] for x in rows], axis=0))

  sc = stats(train)
  save(REVIEW / "scale.json", sc)
  total = next(row for row in groups if row["split"] == "All" and row["by"] == "total")
  valid_count = sum(int(x["a2_track_valid"]) for x in roster())
  prev = np.sum([x[-1] for x in results], axis=0)
  assert total["tracking"] == valid_count
  save(
    REVIEW / "sensitivity.json",
    dict(
      train_without_compressed=stats(
        [x for x in train if x[0]["part"] != "compressed"]
      ),
      raw_valid_still=total["still_06"],
      raw_zero_rmse=np.sqrt(
        sum(float(x["sum_sq"]) for x in roster()) / valid_count / 16
      ),
      raw_copy_rmse=np.sqrt(prev.sum() / valid_count / 16),
      seconds=monotonic() - begin,
      all=total,
    ),
  )
  print(total["sample"], sc)


if __name__ == "__main__":
  main()
