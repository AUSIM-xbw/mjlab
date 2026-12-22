"""Shared indices for the closed-loop pilot. No recorded inputs."""

import os
from pathlib import Path

import numpy as np
from benchmark_v1.common import DT, checked, read, sha

ROOT = Path(os.environ["RUN"])
BV = Path(os.environ["BENCH"])
HERE = Path(__file__).parent
N = 4000
TAIL = 60
SEED = 2603062026
HANDS = ("L", "R")
KINDS = ("hold", "linear", "stop", "turn", "curve", "sine", "rotate", "pose")
COUNTS = (22, 43, 32, 22, 22, 21, 32, 22)
T = np.arange(N) / 200
STAMPS = np.arange(N, dtype=np.int64) * DT
BINS = dict(speed=[5, 20, 100, 300, 800, 1500], spin=[5, 15, 30, 90, 180])


def frozen(root=ROOT):
  p = root / "manifest.json"
  return read(checked(p, read(root / "freeze.json")["sha256"]))["cases"]


def wave(c, root=ROOT):
  return root / "waves/A2" / c["suite"] / (c["id"] + ".npz")


def target(root, c):
  return root / c["input"]


def identity():
  return {
    p.name: sha(p)
    for p in [
      HERE / "base.py",
      HERE / "generation.py",
      HERE / "simulate.py",
      HERE / "labels.py",
      HERE / "space.py",
      HERE / "bank.py",
      HERE / "../a2/build.py",
    ]
  }
