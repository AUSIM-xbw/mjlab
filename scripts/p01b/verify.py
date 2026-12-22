"""Verify counted steps, immutable inputs, complete selections and local asset checksums."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from benchmark_v1.common import checked, read, rows, save, sha, table
from p01.base import REVIEW as ORIGINAL
from p01.base import benchmark

from .audit import PINS
from .common import GROUPS, PB, QUICK, REPORT, ckpt, endpoints, full, name
from .score import A2

PATHS = REPORT / "local"


def inventory(part):
  dest = PATHS / (part + ".csv")
  assets = []
  for p in sorted((PB / part).rglob("*")):
    if not p.is_file() or p.suffix not in (".pt", ".npy", ".npz"):
      continue
    key = p.with_suffix(".json")
    meta = read(key) if key.exists() else {}
    expected = meta.get("sha256")
    if part == "online":
      if p.name.endswith(".samples.npz"):
        expected = read(p.with_name(p.name.split(".")[0] + ".json"))["features_hash"]
      if p.name in ("data.npy", "ids.npy"):
        expected = read(p.parent / "index.json")[p.stem]
    if part == "models" and p.parent == PB / "models":
      seq = read(REPORT / "preflight/ready.json")["init"]
      expected = next(x["initial_file"] for x in seq if p.name.startswith(x["arch"]))
    if part == "replays":
      assert expected
    digest = sha(p)
    if expected:
      assert digest == expected, p
    assets.append(
      dict(path=p, bytes=p.stat().st_size, sha256=digest, matched_prior=bool(expected))
    )
  table(dest, assets)
  print("ASSETS", part, len(assets), sum(x["bytes"] for x in assets))
  return len(assets)


def accounting():
  counts = Counter()
  totals = defaultdict(int)
  legs = defaultdict(set)
  for g in GROUPS:
    for a in ["BC", "DA", "BCplus"]:
      records = rows(PB / "logs" / f"{g}-{a}.csv")
      begin, stop = (0, 8192) if a == "BC" else (8192, 9216)
      assert [int(r["step"]) for r in records] == list(range(begin + 1, stop + 1))
      ids = sorted((REPORT / "train/updates").glob(f"{g}-{a}-*.csv"))
      combined = [r for f in ids for r in rows(f)]
      assert combined == records
      totals["steps"] += len(records)
      for row in records:
        counts[g, a, int(row["step"])] += 1
        if a != "DA":
          legs[a, row["step"]].add(row["batch"])
  assert max(counts.values()) == 1 and totals["steps"] == len(counts) == 40960
  assert all(len(x) == 1 for x in legs.values())
  proof = read(REPORT / "train/audit.json")
  assert proof["steps"] == 40960 and proof["positions"] == 83886080
  names = {name(*m) for m in endpoints()}
  assert {x["id"] for x in rows(REPORT / "train/checkpoints.csv")} == names
  for k, h in PINS.items():
    checked(ORIGINAL.parent / k, h)
  labels = rows(REPORT / "preflight/labels.csv")
  val = rows(REPORT / "val/levels.csv")
  control = {r["model"]: r for r in val if r["level"] == "all"}
  assert set(control) == names | {"copy", "zero"}
  assert all(int(x["samples"]) == 129193 for x in control.values())
  assert len(labels) == 360
  for split, n, z in [("Train", 1231156, 11), ("Val", 129193, 3)]:
    sel = [x for x in labels if x["split"] == split]
    assert sum(int(x["valid"]) for x in sel) == n
    assert sum(x["zero_label"] == "True" for x in sel) == z
  by_id = rows(REPORT / "panels/teacher_exceedance.csv")
  by_joint = Counter()
  for r in by_id:
    by_joint[r["joint"]] += int(r["count"])
  assert (
    sum(by_joint.values()) == 5176
    and len(rows(REPORT / "preflight/old_reference.csv")) == 24
  )
  pools = [x for x in rows(REPORT / "online/summary.csv") if x["scope"] == "all"]
  assert len(pools) == 8 and len(rows(REPORT / "online/paired15.csv")) == 240
  online = {
    k: sum(int(r[k]) for r in pools)
    for k in [
      "count",
      "main",
      "tail",
      "valid",
      "partial",
      "complete",
      "axes",
      "left",
      "right",
      "wrong_receipts",
      "commits",
      "shadow_queries",
      "misses",
      "query_errors",
      "resync",
    ]
  }
  assert (
    online["count"] == 240
    and online["main"] + online["tail"] == online["commits"] == online["shadow_queries"]
  )
  assert online["wrong_receipts"] == online["misses"] == 0
  c6 = rows(REPORT / "panels/C6_first.csv")
  assert len(c6) == 72
  fixed = list((REPORT / "train/probes").glob("*.csv"))
  assert len(fixed) == 16
  for f in fixed:
    assert {x["batch"] for x in rows(f)} == {
      "mixed",
      "dynamic",
      "still_slow",
      "compressed",
    }
  return dict(
    training=proof,
    online=online,
    controls={k: float(control[k]["rmse"]) for k in ["zero", "copy"]},
    teacher_command_overrun=dict(by_joint),
    valid_old_reference=24,
    Val_models=len(control) - 2,
    fixed_probes=len(fixed),
    C6_pairs=len(c6),
    C6_without_pure=sum(int(x["pure_n"]) == 0 for x in c6),
  )


def reference():
  comparison = {}
  for pair in ["A2-A1", "A2-H50"]:
    original = Path(read(A2 / "comparisons" / (pair + ".json"))["path"])
    comparison.update(catalog(original / "tables/hands.csv"))
  current = catalog(REPORT / "benchmark/references/tables/hands.csv.gz")
  assert current.keys() == comparison.keys()
  metrics = {}
  for key in ("p_ms", "r_ms", "p_sync", "r_sync", "M2", "M3", "ticks"):
    assert all(bool(current[i][key]) == bool(comparison[i][key]) for i in current)
    metrics[key] = max(
      abs(float(row[key]) - float(comparison[i][key]))
      for i, row in current.items()
      if row[key]
    )
  assert max(metrics.values()) < 1e-9
  save(
    REPORT / "preflight/reference_check.json",
    dict(rows=len(current), maximum_difference=metrics),
  )


def catalog(path):
  return {
    (x["controller"], x["id"], x["hz"], x["hand"], x["domain"]): x
    for x in rows(path)
    if x["domain"] in ("own", "observed")
  }


def closed():
  summary = read(REPORT / "overview/counts.json")
  cases = {c["id"]: c for c in benchmark()["cases"]}
  checked_runs = set()
  lengths = {}
  hold = Counter()
  for spec in endpoints():
    if spec[2] == 512:
      continue
    tag = name(*spec)
    dest = REPORT / "benchmark" / tag
    info = read(dest / "endpoint.json")
    assert info["weights"] == read(ckpt(*spec).with_suffix(".json"))["weights"]
    runs = rows(dest / "runs.csv")
    assert len(runs) == (170 if full(*spec[1:]) else 24)
    lengths[tag] = len(runs)
    selection = {
      c["id"]
      for c in cases.values()
      if c["suite"] == "Calibration8" or c["id"] in QUICK or full(*spec[1:])
    }
    assert {x["id"] for x in runs} == selection
    for r in runs:
      uid = r["id"]
      c = cases[uid]
      assert (
        r["signature"] == info["signature"] and r["input_sha256"] == c["input_sha256"]
      )
      assert int(r["teacher_calls"]) == 0
      assert int(r["planned"]) == c["ticks"]
      if not r["reason"]:
        assert r["complete"] == "True" and int(r["ticks"]) == c["ticks"]
      hold["roundoff_ticks"] += int(r["hold_roundoff"])
      hold["native_recovery_ticks"] += int(r["hold_recovery"])
      checked_runs.add((tag, uid))
    hands = rows(dest / "tables/hands.csv.gz")
    assert len(hands) == (2752 if len(runs) == 170 else 288)
    for r in hands:
      if r["controller"] == "P01" and info["tau_ms"] is None:
        assert not any(r[k] for k in ["M2", "M3", "tau"])
      if r["ticks"] != "0":
        assert r["p_sync"] and r["r_sync"]
    for table_name in [
      "Q1",
      "Q2_Q3",
      "Q4",
      "Q5",
      "Q6",
      "Q7",
      "Q8",
      "Q9",
      "support",
      "M4",
      "P4",
      "actuator",
      "pitch",
    ]:
      assert (dest / "tables" / (table_name + ".csv.gz")).exists(), (tag, table_name)
  assert len(checked_runs) == summary["runs"] == 2032 and summary["teacher_calls"] == 0
  assert sum(u == 170 for u in lengths.values()) == 8
  assert {
    x["id"] for x in rows(REPORT / "overview/runs.csv") if x["suite"] != "Calibration8"
  } == {c["id"] for c in cases.values() if c["suite"] != "Calibration8"}
  counts = read(REPORT / "contrasts/counts.json")
  assert (
    sum(
      p["kind"] == "round2_difference" for p in rows(REPORT / "contrasts/designs.csv")
    )
    == 4
  )
  assert len(rows(REPORT / "panels/windows.csv")) > 0
  return dict(
    benchmark=summary, hold=dict(hold), quick=len(lengths), full=8, contrasts=counts
  )


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--training", action="store_true")
  opts = ap.parse_args()
  if opts.training:
    reference()
    results = accounting()
    save(PATHS / "training.json", results)
    for part in ("cache", "models", "online", "preview"):
      inventory(part)
    print("TRAINING VERIFIED", results)
  else:
    result = read(PATHS / "training.json")
    result.update(closed())
    assert inventory("replays") == 2032
    for k in ["cache", "models", "online", "preview"]:
      assert (PATHS / (k + ".csv")).exists()
    save(PATHS / "checked.json", result)
    print("RESULTS VERIFIED", result)


if __name__ == "__main__":
  main()
