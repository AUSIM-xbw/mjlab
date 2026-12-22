"""Re-use the fixed development reference only after pinning all clock and array hashes."""

import os
from collections import Counter
from pathlib import Path

import numpy as np
from benchmark_v1.common import (
  checked,
  digest,
  episode,
  read,
  rows,
  save,
  sha,
  table,
  wavepath,
)
from p01.base import benchmark, manifest, roster
from p01.dataset import hash_array
from pilot06.generation import digest_pose

from .base import BENCH, OUT, PRIOR, REFERENCE, RUNTIME, SEED, Z


def main():
  m = benchmark()
  assert m["version"] == "1.0.2"
  src = PRIOR / "review/preflight/benchmark.csv"
  idx = {r["id"]: r for r in rows(src)}
  a2 = read(REFERENCE / "calibration/A2.json")
  assert a2["controller"] == "A2" and len(a2["source"]) == 8
  rt = read(REFERENCE / "runtime/A2.json")
  assert RUNTIME["runtime"] == rt
  native = sha(Z / "native/libmz2603_distillation_native.so")
  report = []
  banned = []
  for c in m["cases"]:
    u = c["id"]
    row = idx[u]
    ep = episode(BENCH, c)
    assert all(
      str(c[key]) == row[key] for key in ("suite", "input_sha256", "ticks", "samples")
    )
    assert (
      hash_array(ep.stamp_ns) == row["clock"] and int(row["origin_ns"]) == ep.origin_ns
    )
    assert hash_array(np.r_[ep.q0, ep.v0]) == row["initial"]
    p = wavepath(REFERENCE, "A2", c)
    meta = read(p.with_suffix(".json"))
    assert (
      meta["input_sha256"] == c["input_sha256"]
      and meta["ticks"] == c["ticks"]
      and meta["complete"]
    )
    assert (
      meta["model_sha256"] == native
      and meta["runtime"] == digest(rt)
      and meta["controller"] == "A2"
    )
    assert meta["signature"] == a2["signature"] and meta["sha256"] == row["A2"]
    if c["suite"] == "Calibration8":
      assert a2["source"][u] == meta["sha256"]
    checked(p, meta["sha256"])
    report.append(
      {k: v for k, v in row.items() if k not in ["A1", "H50"]} | dict(path=p)
    )
    banned.append(
      dict(
        pool="V1",
        id=u,
        q=digest(ep.q0),
        target=digest_pose(ep.poses),
        sha=c["input_sha256"],
      )
    )
  counts = Counter(r["suite"] for r in report)
  assert counts == dict(B1=10, B2=96, B3=40, B4=16, Calibration8=8)
  v = Path(os.environ["T03"]) / "references/P1/validation68/manifest.json"
  for c in read(v)["rows"]:
    with np.load(checked(c["input"], c["input_sha256"])) as f:
      banned.append(
        dict(
          pool="Validation68",
          id=c["id"],
          q=digest(f["q0"]),
          target=digest_pose(f["poses"]),
          sha=c["input_sha256"],
        )
      )
  assert len(banned) == 238
  r = {c["id"]: c for c in roster()}
  for c in manifest():
    banned.append(
      dict(
        pool="P01-" + r[c["id"]]["split"],
        id=c["id"],
        family=c["family_id"],
        q=digest(np.array(c["q0"])),
        target=c["target_digest"],
        sha=c["input_sha256"],
      )
    )
  val = [c for c in banned if c["pool"] == "P01-Val"]
  assert len(val) == 36
  save(
    OUT / "provenance/isolation.json",
    dict(
      excluded=banned,
      closed_test="sealed; no source ingestion",
      new_val=dict(
        domain=[SEED, 99],
        batches=0,
        seconds=20,
        rate_hz=200,
        quota="same generator as train; size deferred",
      ),
      train=[SEED, 1, 2, 3, 4],
      pilot=[SEED, 0],
      validation68=sha(v),
      regression=val,
    ),
  )
  out = OUT / "teacher/fixed"
  save(out / "Calibration8.json", a2)
  table(out / "source.csv", report)
  counts_t = {}
  for f in sorted((PRIOR / "review/benchmark/references/tables").glob("*.csv.gz")):
    rr = [x for x in rows(f) if x.get("controller") == "A2"]
    if rr:
      table(out / f.name, rr)
      counts_t[f.name.split(".")[0]] = len(rr)
  assert counts_t["hands"] > 0 and counts_t["Q1"] > 0
  save(
    out / "check.json",
    dict(
      version=m["version"],
      counts=counts,
      source=REFERENCE,
      input_root=BENCH,
      pinned=sha(src),
      runtime=digest(rt),
      tables=counts_t,
      tau_ms=a2["tau_ms"],
      model=native,
    ),
  )
  print("REFERENCE PASS", counts, a2["tau_ms"], len(banned))


if __name__ == "__main__":
  main()
