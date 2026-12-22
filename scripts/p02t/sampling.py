"""Immutable tick orders. Epochs run to exhaustion, even across branch points."""

from collections import Counter
from functools import lru_cache
from time import monotonic

import numpy as np
from benchmark_v1.common import save, sha, table
from p01.dataset import hash_array
from p02.base import BATCHES, cases_of

from .cache import BASE, FORK
from .core import BC, ENDS, OUT, SSD, STEPS, TT

BOUND = 28800 * BASE
ROOT = SSD / "plans"
SIZE = 2048
SEED = 42
PERIOD = 1024
CHUNK = 128
DIAG = OUT / "train"
PRE = OUT / "preflight"


def strata(c):
  return "/".join(c[k] for k in ("suite", "group", "kind"))


def apportion(total, w):
  prod = total[:, None] * w
  q, r = np.divmod(prod, w.sum())
  ranks = np.argsort(np.argsort(-r, axis=1, kind="stable"), axis=1)
  q += ranks < (total - q.sum(1))[:, None]
  return q


def split(w):
  end = np.arange(1, BC + 1, dtype=np.int64) * SIZE
  rec = (end + 10) // 20
  assert rec[-1] == 26843546
  b = apportion(end, w)
  c = apportion(end - rec, w)
  # Round the rare one-seat collision into the next supported cell. Do not
  # change B's quota, the correction count, or any subsequent cumulative goal.
  for i in np.unique(np.flatnonzero((np.diff(b - c, axis=0) < 0).any(1)) + 1):
    limit = c[i - 1] + b[i] - b[i - 1]
    for k in np.flatnonzero(c[i] > limit):
      rank = (end[i] - rec[i]) * w - c[i] * w.sum()
      j = np.argmax(
        np.where((limit > c[i]) & (c[i + 1] - c[i] < b[i + 1] - b[i]), rank, -1000000)
      )
      c[i, k] -= 1
      c[i, j] += 1
  both = [np.diff(x, axis=0, prepend=np.zeros_like(x[:1])) for x in (b, c)]
  assert (both[0] >= both[1]).all() and (both[1] > 0).all()
  assert np.array_equal(c.sum(1), end - rec)
  return both


def halves(w, start):
  n = start + np.arange(1, 32769, dtype="i8") * 1024
  out = np.diff(apportion(n, w), axis=0, prepend=apportion(np.array([start]), w))
  return out[::2], out[1::2]


def mix(pool, rng, width):
  """Shuffle disjoint runs for IO, then shuffle individual ticks within buffers.

  Runs are re-permuted each refill. The cut point and buffer boundaries do
  not depend on the state, target, errors or episode length.
  """
  n = len(pool)
  if n <= width:
    return rng.permutation(pool)
  edges = np.arange(0, n, CHUNK)
  k = rng.integers(n)
  idx = (rng.permutation(edges)[:, None] + np.arange(CHUNK)).ravel()
  a = pool[(idx[idx < n] + k) % n]
  stop = n // width * width
  grid = a[:stop].reshape(-1, width)
  rng.permuted(grid, axis=1, out=grid)
  rng.shuffle(a[stop:])
  return a


def pair_order(pool, pattern, seed, width, first=None):
  """All kept slots match. Finish the smaller stream's open epoch first.

  At a B epoch boundary, remaining C ticks must be consumed before any
  C refill. Select the subsequent shared ticks from the complement in B,
  leaving exactly the unpaired B positions. The same rule pairs BC+ / DA.
  """
  rng = np.random.default_rng([SEED, *seed])
  result = np.empty(len(pattern), "i4")
  left = np.empty(0, "i4")
  j = 0
  while j < len(result):
    here = pool if j or first is None else first
    n = len(here)
    keep = pattern[j : j + n]
    shared = int(keep.sum())
    last = mix(left, rng, width)
    rest = here if not len(left) else here[~np.isin(here, left, kind="table")]
    assert len(rest) + len(left) == n
    fresh = mix(rest, rng, width)
    seq = np.concatenate([last, fresh])
    local = result[j : j + n]
    local[keep] = seq[:shared]
    tail = seq[shared:]
    local[~keep] = tail[: len(local) - shared]
    if len(local) < n:
      break
    left = np.sort(last[shared:] if shared < len(last) else np.r_[last, tail])
    if len(left) == len(pool):
      left = np.empty(0, "i4")
    j += n
  return result


def alone(pool, total, seed, width):
  rng = np.random.default_rng([SEED, *seed])
  a = np.empty(total, "i4")
  for i in range(0, total, len(pool)):
    a[i : i + len(pool)] = mix(pool, rng, width)[: min(len(pool), total - i)]
  return a


def slots(cnt, offset, dim=SIZE):
  # Vectorized ragged scatter into the logical per-step prefix.
  edges = cnt.cumsum(dtype="i8")
  pos = np.arange(len(cnt), dtype="i8") * dim + offset
  pos[1:] -= edges[:-1]
  return np.repeat(pos, cnt) + np.arange(edges[-1], dtype="i8")


def leftover(pool, x):
  m = len(x) % len(pool)
  return pool if not m else pool[~np.isin(pool, x[-m:], kind="table")]


def report(key, arm, tag, x, pool, counts, rows, prior=None):
  cum = np.cumsum(counts, dtype="i8")
  base = tag != "recovery"

  def trajectories(a):
    return a // BASE if base else (a - BOUND) // FORK

  cohort = np.unique(trajectories(pool))
  for t in STEPS if arm == "BC" else ENDS:
    count = int(cum[t - 1 if arm == "BC" else t - BC - 1])
    tail = x[:count]
    full, extra = divmod(count, len(pool))
    unique = (
      min(count, len(pool))
      if prior is None
      else int(tail.size > 0) + np.count_nonzero(np.diff(np.sort(tail)))
    )
    actual = np.bincount(trajectories(tail), minlength=28800 if base else 57600)
    unseen = int((actual[cohort] == 0).sum())
    rows.append(
      dict(
        order=key,
        arm=arm,
        step=t,
        stratum=tag,
        eligible=len(pool),
        positions=count,
        unique=unique,
        revisits=count - unique,
        unseen_eligible=len(pool) - unique,
        full_passes=full,
        extra=extra,
        trajectories=len(cohort),
        unseen_trajectories=unseen,
        min_trajectory=actual[cohort].min(),
        max_trajectory=actual[cohort].max(),
        prior_cursor=0 if prior is None else len(prior),
      )
    )
  # Each cycle consumes every eligible ID exactly once before re-shuffling.
  stream = (
    x
    if prior is None
    else np.r_[
      prior[-(len(prior) % len(pool)) :] if len(prior) % len(pool) else [], x
    ].astype("i4")
  )
  for i in range(0, len(stream), len(pool)):
    v = np.sort(stream[i : i + len(pool)])
    assert (v[1:] > v[:-1]).all()
    if len(v) == len(pool):
      assert np.array_equal(v, pool)
    else:
      assert np.isin(v, pool, kind="table").all()
  return hash_array(x)


def keyname(g):
  return "C" if g == "D" else g


def mapping(g, arm):
  return ROOT / f"{keyname(g)}-{arm}.npy"


def arrange(g, arm, out, seed, permute=True):
  p = mapping(g, arm)
  if permute:
    rng = np.random.default_rng([SEED, 10, seed])
    # DA's demonstration half is the first half of BC+ after permutation.
    grid = out if arm == "BC" else out.reshape(-1, 1024)
    for i in range(0, len(grid), 512):
      rng.permuted(grid[i : i + 512], axis=1, out=grid[i : i + 512])
  assert out.min() >= 40
  np.save(p, out)
  return dict(file=p.name, sha256=sha(p), shape=out.shape, first=hash_array(out[0]))


def prepare(w, names, pools, rec):
  start = monotonic()
  b, c = split(w)
  steps = {"A": b, "B": b, "C": c}
  hit = []
  checkpoint: dict = {}
  orders = {}
  offsets = np.cumsum(b, axis=1) - b
  rescue = np.zeros((BC, SIZE), bool)
  parts = {}
  for key in "ABC":
    plus = halves(w, int(steps[key].sum()))
    parts[key] = plus
    checkpoint[key] = np.column_stack([steps[key], SIZE - steps[key].sum(1)]).astype(
      "i2"
    )
    checkpoint[key + "-BCplus"] = np.column_stack(
      [plus[0] + plus[1], np.zeros(len(plus[0]))]
    ).astype("i2")
    checkpoint[key + "-DA"] = np.column_stack([plus[0], np.zeros(len(plus[0]))]).astype(
      "i2"
    )
  np.savez(ROOT / "quotas.npz", **checkpoint)
  ob = np.zeros((BC, SIZE), dtype="i4")
  oa = np.zeros_like(ob)
  continuations = {k: np.zeros((32768, 1024), "i4") for k in "ABC"}
  sums = {}
  for j, (tag, pool) in enumerate(zip(names, pools, strict=True)):
    dest = slots(b[:, j], offsets[:, j])
    edge = np.cumsum(b[:, j]) - b[:, j]
    selected = np.arange(len(dest)) < np.repeat(edge + c[:, j], b[:, j])
    width = int(PERIOD * SIZE * w[j] // w.sum())
    stream = pair_order(pool, selected, [1, j], width)
    ob.ravel()[dest] = stream
    rescue.ravel()[dest[~selected]] = True
    small = pool[pool < 7200 * BASE]
    narrow = alone(small, len(dest), [2, j], width)
    oa.ravel()[dest] = narrow
    for k, x, ids in [
      ("B", stream, pool),
      ("C", stream[selected], pool),
      ("A", narrow, small),
    ]:
      sums[k + tag] = report(k, "BC", tag, x, ids, steps[k][:, j], hit)
      h0, h1 = parts[k]
      halves_count = np.stack([h0, h1], axis=1).reshape(-1, len(w))
      pos = slots(halves_count[:, j], halves_count[:, :j].sum(1), 1024)
      same = pos // 1024 % 2 == 0
      rem = leftover(ids, x)
      more = pair_order(ids, same, [3, j, "ABC".index(k)], width, rem)
      continuations[k].ravel()[pos] = more
      for a, q, z in [("BCplus", more, h0 + h1), ("DA", more[same], h0)]:
        sums[k + a + tag] = report(k, a, tag, q, ids, z[:, j], hit, x)
    print("STRATUM", j, tag, len(pool), round(monotonic() - start, 2))
  recovery = rescue.sum(axis=1, dtype="i8")
  assert np.all((recovery == 102) | (recovery == 103)) and recovery.sum() == 26843546
  sequence = alone(rec, int(recovery.sum()), [4], 104858)
  sums["recovery"] = report("C", "BC", "recovery", sequence, rec, recovery, hit)
  orders["A-BC"] = arrange("A", "BC", oa, 0)
  del oa
  oc = ob.copy()
  oc[rescue] = sequence
  orders["B-BC"] = arrange("B", "BC", ob, 1)
  orders["C-BC"] = arrange("C", "BC", oc, 1)
  assert np.array_equal((oc >= BOUND).sum(1), recovery)
  for i in range(0, BC, 1024):
    sub = oc[i : i + 1024]
    assert np.all((ob[i : i + 1024] == sub) | (sub >= BOUND))
  for k, v in continuations.items():
    orders[k + "-BCplus"] = arrange(
      k, "BCplus", v.reshape(-1, SIZE), 2 + "ABC".index(k)
    )
    orders[k + "-DA"] = arrange(k, "DA", v[::2].copy(), 0, False)
  table(DIAG / "reuse.csv", hit)
  table(
    PRE / "quotas.csv",
    [
      dict(
        key=k,
        steps=len(v),
        **dict(zip([*names, "recovery"], v.sum(0, dtype="i8"), strict=True)),
      )
      for k, v in checkpoint.items()
    ],
  )
  save(
    PRE / "orders.json",
    dict(
      seed=SEED,
      streams=dict(paired=1, small=2, continued=3, recovery=4, positions=10),
      block=CHUNK,
      tick_shuffle_steps=PERIOD,
      base_pairing=int((oc == ob).sum()),
      c_d_identical=True,
      names=names,
      weights=w,
      positions=4 * BC * SIZE + 8 * 16384 * SIZE,
      hashes=sums,
      files=orders,
      quotas=sha(ROOT / "quotas.npz"),
      seconds=monotonic() - start,
    ),
  )


@lru_cache(maxsize=1)
def roster():
  return [c for key in BATCHES for c in cases_of(key)]


def main():
  ROOT.mkdir(parents=True, exist_ok=True)
  cases = roster()
  dist = Counter(strata(c) for c in cases[:7200])
  for i in range(4):
    assert dist == Counter(strata(c) for c in cases[i * 7200 : i * 7200 + 7200])
  names = list(dist)
  w = np.array(list(dist.values()), "i8")
  labels = np.array([names.index(strata(c)) for c in cases], "i2")
  np.save(ROOT / "kinds.npy", labels)
  ids, rec = [
    np.concatenate([np.load(TT / "index" / k / (part + ".npy")) for k in BATCHES])
    for part in ["base", "fork"]
  ]
  assert len(ids) == 109078972 and len(rec) == 11512012
  gid = labels[ids // BASE]
  pools = [ids[gid == j] for j in range(len(w))]
  prepare(w, names, pools, rec)


if __name__ == "__main__":
  main()
