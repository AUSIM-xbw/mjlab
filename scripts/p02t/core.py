"""Frozen P02 training definitions. P02, P01 and PB stay read-only."""

import os
from pathlib import Path

TT = Path(os.environ["TT"])
OUT = TT / "review"
SSD = Path(os.environ["SSD"])
VD = TT / "validation"
BC = 262144
STEPS = (8192, 32768, 65536, 131072, 196608, BC)
ENDS = (270336, 278528)
ORDER = "BCAD"
ARCH = {"A": "N0", "B": "N0", "C": "N0", "D": "N1"}


def name(g, arm, t):
  return f"P02-{g}-{arm}-{t:06d}"


def endpoints():
  return [
    (g, a, t)
    for g in ORDER
    for a, steps in [("BC", STEPS), ("DA", ENDS), ("BCplus", ENDS)]
    for t in steps
  ]


def full(arm, t):
  return t == (BC if arm == "BC" else ENDS[-1])


def checkpoint(g, arm, t):
  base = TT / "models" / g
  if arm != "BC":
    from benchmark_v1.common import read

    parent = read(checkpoint(g, "BC", BC).with_suffix(".json"))["sha256"]
    base = base / parent[:16]
  return base / arm / (name(g, arm, t) + ".pt")
