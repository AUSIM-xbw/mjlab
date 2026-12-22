"""One immutable order for all four demonstrations. Online sample keys use separate pools."""

import numpy as np
from benchmark_v1.common import load, save, sha, table
from p01.base import N, roster
from p01.dataset import hash_array
from pilot06.base import KINDS

from .common import BATCH, CACHE, REPORT, SEED

WEIGHTS = np.array([10, 20, 15, 10, 10, 10, 15, 10])
STRATA = ("D2", *KINDS, "D4")
HALVES = ((307, 615, 102), (307, 614, 103))


def index():
  return {int(c["index"]): c for c in roster()}


def ids_by_type(keys):
  meta = index()

  def group(c):
    return STRATA.index(c["kind"] if c["suite"] == "D3" else c["suite"])

  return np.array([group(meta[j]) for j in range(len(meta))])[keys // N]


def shuffle(n, total, seed):
  assert n > 0
  rng = np.random.default_rng(np.random.SeedSequence([SEED, *seed]))
  result = np.empty(total, np.int32)
  for j in range(0, total, n):
    count = min(n, total - j)
    result[j : j + count] = rng.permutation(n)[:count]
  return result


def plan():
  # Allocate whole-tick quotas by cumulative largest remainder at every batch boundary.
  base = np.tile([614, 1229, 205], (8192, 1))
  halves = np.tile([*HALVES, *HALVES[::-1]], (512, 1))
  grid = np.concatenate([base, halves])
  a = np.cumsum(grid[:, 1])[:, None] * WEIGHTS
  full = a // 100
  extra = a % 100
  rank = np.argsort(np.argsort(-extra, axis=1, kind="stable"), axis=1)
  full += rank < (extra.sum(1) // 100)[:, None]
  assert np.max(abs(100 * full - a)) < 100
  cnt = np.diff(full, axis=0, prepend=np.zeros((1, 8), int))
  return np.column_stack([grid[:, 0], cnt, grid[:, 2]])


def prepare():
  dest = REPORT / "preflight"
  tags = load(CACHE / "Train.npz")
  ids = tags["id"]
  kind = ids_by_type(ids)
  counts = plan()
  grid = np.empty((8192 * BATCH + 1024 * BATCH,), np.int32)
  info = []
  offset = np.zeros(len(counts), int)
  for j, s in enumerate(STRATA):
    pool = np.flatnonzero(kind == j)
    total = int(counts[:, j].sum())
    idx = pool[shuffle(len(pool), total, (1, j))]
    histogram = np.bincount(np.searchsorted(pool, idx), minlength=len(pool))
    assert np.max(histogram) - np.min(histogram) <= 1
    splits = np.cumsum(counts[:, j])
    starts = np.r_[0, splits[:-1]]
    begin = np.cumsum(counts.sum(1)) - counts.sum(1) + offset
    for pos, left, right in zip(begin, starts, splits, strict=True):
      grid[pos : pos + right - left] = idx[left:right]
    offset += counts[:, j]
    info.append(
      dict(
        stratum=s,
        eligible=len(pool),
        positions=total,
        min_reuse=np.min(histogram),
        max_reuse=np.max(histogram),
        order=hash_array(idx),
      )
    )
  rng = np.random.default_rng(np.random.SeedSequence([SEED, 2]))
  for h in (
    grid[: 8192 * BATCH].reshape(-1, BATCH),
    grid[8192 * BATCH :].reshape(-1, 1024),
  ):
    rng.permuted(h, axis=1, out=h)
  grid = grid.reshape(-1, BATCH)
  for h, n in [
    (grid[:8192], counts[:8192]),
    (grid[8192:].reshape(-1, 1024), counts[8192:]),
  ]:
    for k, c in zip(h, n, strict=True):
      np.testing.assert_array_equal(np.bincount(kind[k], minlength=10), c)
  np.save(CACHE / "order.npy", grid)
  np.save(CACHE / "counts.npy", counts)
  table(dest / "strata.csv", info)
  table(
    dest / "first_batch.csv",
    [
      dict(slot=j, train_index=i, case_index=ids[i] // N, k=ids[i] % N)
      for j, i in enumerate(grid[0])
    ],
  )
  # Fixed, disjoint-from-optimization RNG for diagnostic selection, drawn only from Train.
  rng = np.random.default_rng(np.random.SeedSequence([SEED, 3]))
  ordinary = ~tags["compressed"]
  masks = {
    "mixed": np.ones(len(ids), bool),
    "dynamic": ordinary & tags["dynamic"],
    "still_slow": ordinary & (tags["still"] | tags["slow"]),
    "compressed": ~ordinary,
  }
  probes = {
    key: rng.choice(np.flatnonzero(mask), BATCH, replace=False)
    for key, mask in masks.items()
  }
  np.savez(CACHE / "probes.npz", allow_pickle=False, **probes)
  save(
    dest / "sampler.json",
    dict(
      seed=SEED,
      stream_ids=dict(strata=1, permute=2, probe=3, online=4),
      base=grid[:8192].shape,
      continuation=grid[8192:].shape,
      order=sha(CACHE / "order.npy"),
      counts=sha(CACHE / "counts.npy"),
      halves=HALVES,
      weights=WEIGHTS,
      kinds=STRATA,
      probes={k: hash_array(ids[v]) for k, v in probes.items()},
      first=[hash_array(ids[idx]) for idx in grid[:8]],
      continuation_first=[
        hash_array(ids[h]) for h in grid[8192:8194].reshape(-1, 1024)
      ],
    ),
  )
  print("ORDER PASS", grid.shape)


if __name__ == "__main__":
  prepare()
