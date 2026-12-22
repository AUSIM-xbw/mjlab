"""Frozen, read-only inputs and separate P01 outputs."""

import os
from pathlib import Path

import numpy as np
from benchmark_v1.common import checked, read, rows
from pilot06.base import BV, ROOT

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ["P01"])
REVIEW = OUT / "review"
PACK = ROOT / "analysis"
CACHE = OUT / "features"
DT = 5_000_000
N = 4000
LOCK = "073edbcccbd0c07ba5f268516ce6f17f146369e03e563d3e4231eff954663135"
CSV_SHA = "ef187bbef1beab0480002f1977ca7e41bb383bab3db5863d94670e330b0d57a0"
LIMITS = read(ROOT / "bank.json")
AX = np.array(LIMITS["axes"])
LO, HI, V, A = (np.array(LIMITS[k]) for k in ("lower", "upper", "vmax", "amax"))
JOINTS = list(read(Path(os.environ["Z"]) / "review/plant.json")["joints"])
DEPS = np.array([[0, 1, *range(2, 9)], [0, 1, *range(9, 16)]])


def manifest():
  return read(checked(ROOT / "manifest.json", LOCK))["cases"]


def indexed(tab):
  return {r["id"]: r for r in rows(PACK / (tab + ".csv"))}


def roster():
  return rows(REVIEW / "MZ2603_P01_roster.csv")


def path(uid):
  return CACHE / (uid + ".npy")


def benchmark():
  p = BV / "manifests"
  return read(checked(p / "manifest.json", read(p / "freeze.json")["sha256"]))
