"""Select before looking at any student. No group-specific task selection."""

from collections import Counter

import numpy as np
from benchmark_v1.common import checked, read, rows, save, sha, table, wavepath
from p01.base import JOINTS, A, benchmark
from p01.plant import assets
from p01b.common import A2, QUICK
from p02.base import OUT as PRIOR
from p02.base import RUNTIME, cases_of, environment

from .core import OUT, VD
from .sampling import apportion, pair_order, split, strata


def tasks():
  cases = cases_of("B01")
  rng = np.random.default_rng([42, 4201])
  assigned = set()
  bands = []
  for fold in range(3):
    records = []
    for level, group in [
      ("D2", "G1"),
      ("D3", "G1"),
      ("D3", "G2"),
      ("D3", "G3"),
      ("D4", "G1"),
    ]:
      source = [
        i for i, c in enumerate(cases) if c["suite"] == level and c["group"] == group
      ]
      bins = Counter(cases[i]["kind"] for i in source)
      perm = rng.permutation(list(bins))
      weights = np.array([bins[k] for k in perm])
      counts = apportion(np.array([len(source) // 40]), weights)[0]
      start = fold
      for kind, amount in zip(perm, counts, strict=True):
        pool = rng.permutation([i for i in source if cases[i]["kind"] == kind])
        for j in range(amount):
          h = (start + j) % 2
          i = next(
            i
            for i in pool
            if cases[i]["family_id"] not in assigned and cases[i]["hand"] == h
          )
          c = cases[i]
          assigned.add(c["family_id"])
          records.append(
            dict(
              index=i,
              id=c["id"],
              family=c["family_id"],
              hand=h,
              group=group,
              suite=level,
              kind=kind,
              pair=c["pair"],
              pool=fold,
              sha256=c["input_sha256"],
              q0=c["q0_digest"],
              target=c["target_digest"],
            )
          )
        start += amount
    assert len(records) == 180
    bands.append(records)
  for k in (1, 2):
    picks = bands[0] + bands[k]
    rng.shuffle(picks)
    assert Counter(r["suite"] for r in picks) == {"D2": 108, "D3": 216, "D4": 36}
    assert Counter(r["group"] for r in picks) == {"G1": 252, "G2": 72, "G3": 36}
    table(OUT / "online" / f"R{k}.csv", picks)
    print("R", k, Counter(r["hand"] for r in picks), Counter(r["kind"] for r in picks))
  assert len(assigned) == 540
  w = np.array(list(Counter(strata(c) for c in cases).values()))
  b, c = split(w)
  for seed, n, ratio in [(0, 500, 0.95), (1, 411, 0.5), (2, 307, 0.5)]:
    all_ids = np.arange(n, dtype="i4")
    first = all_ids[n // 4 :]
    p = np.arange(2785) * ratio // 1 < ((np.arange(2785) + 1) * ratio) // 1
    z = pair_order(all_ids, p, [seed], 59, first)
    for a in [z, z[p]]:
      assert np.array_equal(np.sort(a[: len(first)]), first)
      for j in range(len(first), len(a), n):
        assert len(np.unique(a[j : j + n])) == len(a[j : j + n])
  print("QUOTA", b.sum(), c.sum(), (b - c).sum())


def fixed():
  m = read(PRIOR / "provenance/contract.json")
  for p, h in m["assets"].items():
    checked(p, h)
  so, cfg, tf = assets()
  assert sha(cfg) == m["student"] and m["axis_names"] == JOINTS
  assert m["teacher"] == tf.provenance and RUNTIME["teacher"] == tf.provenance
  np.testing.assert_array_equal(A, [30, 30] + [60, 60, 60, 120, 60, 80, 80] * 2)
  tab = PRIOR / "teacher/fixed/source.csv"
  checked(VD / "review/teacher/fixed/source.csv", sha(tab))
  fixed_rows = rows(tab)
  assert [r["id"] for r in fixed_rows if r["quick"] == "True"] == QUICK
  refs = []
  sources = {r["id"]: r for r in fixed_rows}
  for c in benchmark()["cases"]:
    for name in ("A2", "H50"):
      p = wavepath(A2, name, c)
      r = read(p.with_suffix(".json"))
      assert (
        r["input_sha256"] == sources[c["id"]]["input_sha256"]
        and r["ticks"] == c["ticks"]
        and r["complete"]
      )
      if name == "H50":
        checked(p, r["sha256"])
      else:
        assert r["sha256"] == sources[c["id"]]["A2"]
      refs.append(dict(id=c["id"], controller=name, path=p, sha256=r["sha256"]))
  table(OUT / "preflight" / "refs.csv", refs)
  table(OUT / "preflight" / "fixed.csv", fixed_rows)
  save(
    OUT / "preflight" / "runtime.json",
    dict(
      executor=sha(so),
      student=sha(cfg),
      teacher=tf.provenance,
      env=environment(),
      reference=sha(tab),
      fixed=len(fixed_rows),
      runtime=RUNTIME,
    ),
  )
  print("ASSETS", len(refs))


if __name__ == "__main__":
  tasks()
  fixed()
