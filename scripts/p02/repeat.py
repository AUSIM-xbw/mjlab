"""Capture same-ID native integration snapshots when bitwise GPU replay was unavailable.

Only applies to the first production wave made without inline snapshots. The archived
base, source seed, k, pulse, split and mother hash are immutable. No new pool entries.
"""

import sys
from collections import defaultdict

from benchmark_v1.common import checked, digest, read, save, sha
from benchmark_v1.runtime import configure, teacher_files
from p01.plant import assets

from . import forks, simulate
from .base import ROOT, RUNTIME, cases_of, stage
from .records import branch, wave
from .snapshots import SLOTS


def main(key, nt):
  configure()
  f = stage(key) / "anchors.json"
  parents = {c["id"]: c for c in cases_of(key)}
  requested = sorted(
    {uid for x in f.parent.glob("runs/fork-*-2.json") for uid in read(x)["retry"]}
  )
  cases = read(f)["anchors"]
  selected = [dict(a, repeat=True) for a in cases if a["id"] in requested]
  assert len(selected) == len(requested) and requested
  save(
    f.parent / "repeat.json",
    dict(
      ids=requested,
      reason="nonidentical native GPU prefixes, before pulse",
      sha256=sha(f),
    ),
  )
  tf = teacher_files(revision="A2")
  asset = assets()
  s = digest([RUNTIME, sha(f), "same-input native replay"])
  sig = digest([sha(f), sha(asset[1]), sha(ROOT / "build/fork.so"), RUNTIME])
  pending = []
  for parent in sorted({a["parent"] for a in selected}):
    c = dict(parents[parent], repeat=True)
    p = wave(c)
    if p.with_suffix(".json").exists():
      meta = read(p.with_suffix(".json"))
      assert meta["signature"] == s
      checked(p, meta["sha256"])
    else:
      pending.append(c)
  print("NATIVE PREFIX REPLAY", len(selected), len(pending))
  for i in range(0, len(pending), 240):
    simulate.batch(pending[i : i + 240], tf, nt, s, max(SLOTS) + 220)
  groups = defaultdict(list)
  for a in selected:
    p = branch(a)
    if p.with_suffix(".json").exists():
      meta = read(p.with_suffix(".json"))
      assert meta["signature"] == sig and meta["repeat"]
      checked(p, meta["sha256"])
    else:
      groups[a["k"]].append(a)
  for _, group in sorted(groups.items()):
    for j in range(0, len(group), 120):
      if forks.batch(group[j : j + 120], parents, asset, nt, sig):
        raise ValueError("snapshot replay failure")
  print("RESTORED", key, len(requested))


if __name__ == "__main__":
  main(sys.argv[1], int(sys.argv[2]))
