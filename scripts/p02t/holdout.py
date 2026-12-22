"""Disjoint four-hour holdout. Only the already frozen calibration is reused."""

from collections import Counter

import numpy as np
from benchmark_v1.common import read
from p02.base import BATCHES, stage
from pilot06.base import KINDS
from pilot06.generation import PAIRS


def plan():
  specs = []
  for d, kinds, counts in [
    ("D2", ["random", "sparse", "waypoints", "coordinated"], [87, 43, 54, 32]),
    ("D3", KINDS, [19, 47, 40, 20, 17, 21, 39, 13]),
    (
      "D4",
      ["reach", "orient", "conflict", "compressed", "offset"],
      [15, 15, 14, 14, 14],
    ),
  ]:
    for k, n in zip(kinds, counts, strict=True):
      specs.extend((d, "G1", "", i, [k]) for i in range(n))
  specs.extend(("D3", "G2", "", i, list(KINDS)) for i in range(18))
  for j, a in enumerate(PAIRS, 1):
    for i, k in enumerate(a):
      specs.append(("D3", "G3", f"C{j}", i, [k, k] if isinstance(k, str) else list(k)))
  print("D3", Counter(k for d, _, _, _, ks in specs if d == "D3" for k in ks))
  assert len(specs) == 558 and sum(len(row[-1]) for row in specs) == 720
  return specs


def unused(ids):
  mask = np.ones(len(ids), bool)
  for key in ["DEV", *BATCHES]:
    prev = read(stage(key) / "selection.json")
    for family in prev["families"]:
      mask[family["indices"]] = False
  return mask
