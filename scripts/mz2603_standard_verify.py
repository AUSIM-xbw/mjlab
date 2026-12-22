"""Check portable tables, hashes and, optionally, actual waveforms of two runs."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from mz2603_candidate import verify_binding


def sha(path):
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
  return json.loads(path.read_text())


def table(path):
  with path.open() as f:
    return list(csv.DictReader(f))


def require(condition, source):
  if not condition:
    raise ValueError(f"Evidence mismatch in {source}")


def verify(out, raw=None):
  manifest = read(out / "manifest.json")
  require(
    sha(out / "manifest.json") == (out / "manifest.sha256").read_text().split()[0],
    "manifest",
  )
  for name, digest in manifest["config_sha256"].items():
    require(sha(out / name) == digest, name)
  for name, digest in manifest["source_sha256"].items():
    require(sha(Path(__file__).resolve().parents[1] / name) == digest, name)
  verify = read(out / "verification.json")
  require(sha(out / "manifest.json") == verify["manifest_sha256"], "verification")
  fields = read(out / "b0_recipe.json")["weights"]
  enabled = {k for k, x in fields.items() if x}
  controllers = manifest["controllers"]
  candidate = controllers.get("candidate")
  tags = ("A1", "H50", candidate["name"] if candidate else "Mirror_288")
  require(
    set(tags) == set(controllers["models"]) and len(set(tags)) == 3, "controller names"
  )
  if candidate:
    require(controllers["models"][tags[-1]] == candidate["sha256"], "candidate SHA")
    if raw:
      verify_binding(candidate, verify["policy_frozen"])
  specs = {row["id"]: row for row in manifest["cases"]}
  expected = {(name, m) for name in specs for m in tags}
  matrix = table(out / "matrix.csv")
  require(len(matrix) == len(expected) == manifest["expected"], "inventory")
  require({(r["case"], r["controller"]) for r in matrix} == expected, "identity")
  require(verify["completed"] == len(expected), "incomplete suite")
  cases = {(r["case"], r["controller"]): r for r in table(out / "cases.csv")}
  require(cases.keys() == expected, "cases")
  for name, spec in specs.items():
    runs = [r for r in matrix if r["case"] == name]
    require({r["input_sha256"] for r in runs} == {spec["input_sha256"]}, name)
    require(len({r["first_feedback_sha256"] for r in runs}) == 1, name)
    require({int(r["steps"]) for r in runs} == {spec["ticks"]}, name)
    require(spec["ticks"] == spec["samples"] + 59, name)
    for row in runs:
      require(int(row["dropped"]) + int(row["accepted"]) == spec["samples"], name)
      if raw:
        meta = read((raw / row["raw_path"]).with_suffix(".json"))
        require(
          meta["model"] == row["controller"]
          and meta["model_sha256"] == controllers["models"][row["controller"]],
          name,
        )
        require(sha(raw / row["raw_path"]) == row["raw_sha256"], row["raw_path"])
  groups = defaultdict(list)
  for row in table(out / "reward_terms.csv"):
    groups[row["case"], row["controller"], row["window"]].append(row)
  atol = read(out / "thresholds.json")["b0_atol"]
  for key, terms in groups.items():
    require(len(terms) == len(enabled) and {r["term"] for r in terms} == enabled, key)
    require(
      abs(sum(float(r["weighted_mean"]) for r in terms) - float(terms[0]["total_mean"]))
      < atol,
      key,
    )
    for row in terms:
      require(
        abs(float(row["weighted_sum"]) / int(row["n"]) - float(row["weighted_mean"]))
        < atol,
        key,
      )
      require(
        abs(float(row["raw_mean"]) * fields[row["term"]] - float(row["weighted_mean"]))
        < atol,
        key,
      )
  pairwise = table(out / "pairwise.csv")
  require(
    {(r["case"], r["first"], r["second"]) for r in pairwise}
    == {(name, a, b) for name in specs for a, b in combinations(tags, 2)},
    "pairs",
  )
  for r in pairwise:
    a, b = (cases[r["case"], r[k]] for k in ("first", "second"))
    for k in ("reward", "common_reward", *enabled):
      delta = float(a[k]) - float(b[k])
      require(abs(delta - float(r["delta_" + k])) < atol, r["case"])
  for key, case in cases.items():
    require(
      abs(
        float(groups[(*key, case["window"])][0]["total_mean"]) - float(case["reward"])
      )
      < atol,
      key,
    )
    require(int(groups[(*key, "case")][0]["n"]) == specs[key[0]]["samples"] - 1, key)
  plots = list((out / "waves").glob("*.csv"))
  require({p.name[:3] for p in plots} == {k[:3] for k in specs}, "plot coverage")
  for path in plots:
    require(path.with_suffix(".png").stat().st_size > 0, path)
    rows = table(path)
    times = [[int(r["t_ms"]) for r in rows if r["controller"] == tag] for tag in tags]
    require(times[0] == times[1] == times[2] and np.all(np.diff(times[0]) == 5), path)
    for r in rows:
      if int(r["t_ms"]):
        require(abs(sum(float(r[k]) for k in enabled) - float(r["b0"])) < atol, path)
  if raw:
    for r in table(out / "raw_index.csv"):
      require(sha(raw / r["path"]) == r["sha256"], r["path"])
  print(
    f"Verified {len(matrix)} runs, {len(groups)} reward windows, "
    f"{len(pairwise)} pairs, {len(plots)} synchronized plots"
  )


def compare(original, repeat, out):
  first, next_run = (read(root / "manifest.json") for root in [original, repeat])
  for field in ("cases", "controllers", "config_sha256", "environment"):
    require(first[field] == next_run[field], field)
  rows = []
  for spec in first["cases"]:
    for tag in first["controllers"]["models"]:
      name = Path("waves") / tag / (spec["id"] + ".npz")
      with np.load(original / name) as a, np.load(repeat / name) as b:
        require(set(a.files) == set(b.files), name)
        status = dict(
          case=spec["id"],
          controller=tag,
          first_sha256=sha(original / name),
          repeat_sha256=sha(repeat / name),
        )
        different = []
        for key in a.files:
          x, y = a[key], b[key]
          require(x.shape == y.shape and x.dtype == y.dtype, key)
          if not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
            different.append(key)
          if key in ("body_state", "receipt", "raw_acceleration", "waist_effort_nm"):
            status["max_abs_" + key] = float(np.max(abs(x - y)))
        status["different_arrays"] = "|".join(different)
        rows.append(status)
  with out.open("w", newline="") as stream:
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
  print(
    len(rows),
    "files compared,",
    sum(bool(r["different_arrays"]) for r in rows),
    "differ",
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("report", type=Path)
  parser.add_argument("--raw", type=Path)
  parser.add_argument("--compare", type=Path, help="Optional original raw run")
  args = parser.parse_args()
  verify(args.report, args.raw)
  if args.compare:
    if not args.raw:
      parser.error("--compare needs --raw")
    compare(args.compare, args.raw, args.report / "repeatability.csv")
