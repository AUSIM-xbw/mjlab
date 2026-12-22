"""Frozen definitions and names. All writes go to a new P01-B root."""

import os
from pathlib import Path

from benchmark_v1.common import read
from p01.base import REVIEW

PB = Path(os.environ["PB"])
REPORT = PB / "review"
CACHE = PB / "cache"
Z = Path(os.environ["Z"])
SOURCE = Path(os.environ["BENCH"]) / "manifests"
A2 = Z / "benchmark/L2"
GROUPS = ("N0L0", "N0L1", "N1L0", "N1L1")
OFFLINE = (512, 1024, 2048, 4096, 6144, 8192)
ENDS = (8704, 9216)
SEED = 42
LAMBDA = 0.075
BATCH = 2048
SCALE = read(REVIEW / "scale.json")
QUICK = """570000 730000 S01_neutral S02_L50 S03_x_1Hz S04_fast S05_0.5Hz S06_L S07_R S08_20mm
B3_01_base B3_01_workspace B3_01_speed B3_01_posture B4_far_L B4_conflict_R""".split()


def name(group, arm, n):
  return f"{group}-{arm}-{n:04d}"


def ckpt(group, arm, n):
  return PB / "models" / group / arm / (name(group, arm, n) + ".pt")


def endpoints():
  return [
    (g, a, i)
    for g in GROUPS
    for a, steps in [("BC", OFFLINE), ("DA", ENDS), ("BCplus", ENDS)]
    for i in steps
  ]


def full(arm, n):
  return (arm, n) in (("BC", 8192), ("DA", 9216))
