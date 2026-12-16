"""Read-only integrity check for the local MZ2603 PPO study. No GPU or ROS needed."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path


def digest(path):
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
  return json.loads(path.read_bytes())


def rows(path):
  with path.open(newline="", encoding="utf-8-sig") as f:
    return list(csv.DictReader(f))


def identity(path):
  s = path.stat()
  return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def require(valid, name):
  if not valid:
    raise ValueError(f"Evidence mismatch at {name}")


def check_bytes(root, manifest, prior):
  """Read all bytes unless a second independent read of the same inode is supplied."""
  names = manifest["files"]
  cache = {}
  if prior:
    source = "analysis/independent-pass.json"
    require(digest(root / source) == names[source]["sha256"], source)
    cache = read(root / source)["files"]
  actual = {}
  for path in root.rglob("*"):
    require(not path.is_symlink(), path)
    if path.is_file() and path != root / "ARTIFACT_MANIFEST.json":
      actual[path.relative_to(root).as_posix()] = identity(path)
  require(set(names) == set(actual), "file list")
  require(len(names) == manifest["file_count"], "file count")
  direct = reused = direct_bytes = reused_bytes = 0
  for name, before in sorted(actual.items(), key=lambda item: item[1][1]):
    path = root / name
    item = names[name]
    require(before[2] == item["bytes"], path)
    require(bool(item["purpose"]) and bool(item["group"]), name)
    if name in cache and before == cache[name][0]:
      current = cache[name][1]
      reused += 1
      reused_bytes += before[2]
    else:
      current = digest(path)
      direct += 1
      direct_bytes += before[2]
    require(item["sha256"] == current and identity(path) == before, path)
    if direct and direct % 1000 == 0 and name not in cache:
      print(f"Re-read {direct} files, {direct_bytes} bytes", file=sys.stderr)
  require(direct_bytes + reused_bytes == manifest["total_bytes"], "total bytes")
  return {
    "files": len(names),
    "bytes": direct_bytes + reused_bytes,
    "read_now": direct,
    "bytes_now": direct_bytes,
    "unchanged_independently_read": reused,
    "unchanged_bytes": reused_bytes,
  }


def check_wave(root, entries, folder, tag, model, row):
  stem = f"{folder}/{tag}/{row['id']}"
  meta = read(root / (stem + ".json"))
  require(meta["complete"] and not meta["failure"] and not meta["dagger"], stem)
  require(meta["model"] == tag and meta["model_sha256"] == model["sha256"], stem)
  require(all(meta[k] == v for k, v in row.items()), stem)
  require(max(meta["integration"][k] for k in ("dq", "dv")) < 1e-10, stem)
  require(meta["pack"].endswith("/" + stem + ".npz"), stem)
  require(entries[stem + ".npz"]["sha256"] == meta["sha256"], stem)
  return meta["ticks"]


def supplementary(root, entries, decision, assets, external):
  """Check frozen actors, input lineage and metadata for every stress replay."""
  train = {int(i["id"]): i for i in external if i["kind"].startswith("train_")}
  validation = {int(i["id"]): i for i in external if i["kind"] == "validation"}
  a0 = {int(i["id"]): i for i in external if i["kind"] == "A0"}
  h50 = next(i["sha256"] for i in external if i["id"] == "H50")
  models = {"H50": h50, **decision["weights"]}
  counts = {
    "endurance/final": 144,
    "endurance/duration": 12,
    "endurance/stops/fixed": 864,
    "endurance/stops/new": 864,
    "endurance/yaw/run": 432,
    "endurance/yaw/control": 432,
    "sparse/balanced": 120,
    "sparse/precision": 120,
  }
  ticks = 0
  for folder, waves in counts.items():
    spec = read(root / folder / "recipe.json")
    frozen = read(root / folder / "frozen.json")
    require(frozen["before"] == frozen["after"], folder)
    require(frozen["after"]["updates"] == 0, folder)
    require(not spec["teacher_calls"] and not spec["test_opened"], folder)
    require(not spec["dagger"] and spec["stress_only"], folder)
    require(spec["assets"] == assets and spec["dt_ns"] == 5_000_000, folder)
    require(spec["envs"] == waves == len(spec["models"]) * len(spec["rows"]), folder)
    require(len({x["id"] for x in spec["rows"]}) == len(spec["rows"]), folder)
    sparse = folder.startswith("sparse/")
    if not sparse:
      require(spec["decision_sha256"] == entries["decision.json"]["sha256"], folder)
      require(set(spec["models"]) == set(models), folder)
    if "design_sha256" in spec:
      design = folder.rsplit("/", 1)[0] + "/design.json"
      require(entries[design]["sha256"] == spec["design_sha256"], folder)
    if folder == "endurance/yaw/control":
      base = entries["endurance/yaw/run/recipe.json"]["sha256"]
      require(base == spec["source_recipe_sha256"], folder)
      require(all(x["yaw_mrad"] == 0 for x in spec["rows"]), folder)
    for row in spec["rows"]:
      rid = row.get("source_id", row["id"])
      if sparse:
        origin = validation[rid]
        require(row["split"] == "validation", folder)
        require(row["canonical_sha256"] == origin["sha256"], folder)
      else:
        origin = train[rid]
        kind = "train_used" if folder == "endurance/duration" else "train_other"
        require(row["split"] == "train" and origin["kind"] == kind, folder)
        original = row.get("original_input_sha256", row["input_sha256"])
        require(original == origin["sha256"], folder)
        if row["input_sha256"] != original:
          rel = row["input"].split("/mz2603_ppo_smooth_20261213/")[-1]
          require(entries[rel]["sha256"] == row["input_sha256"], rel)
      require(row["source_sha256"] == origin["source_sha256"], folder)
    for tag, model in spec["models"].items():
      require(models[tag] == model["sha256"], tag)
      for row in spec["rows"]:
        ticks += check_wave(root, entries, folder, tag, model, row)
  require(ticks == 19_735_610, "stress ticks")

  replay = read(root / "teacher_replay/receipt.json")
  require(not replay["test_opened"] and not replay["teacher_calls"], "torque")
  require(replay["assets"] == assets and replay["dt_ns"] == 5_000_000, "torque")
  require(replay["proof"]["before"] == replay["proof"]["after"], "torque")
  items = replay["records"]
  expected = {(tag, i) for tag in ("Teacher", "H50") for i in validation}
  require(len(items) == len(expected) == 120, "torque replays")
  require({(x["tag"], x["id"]) for x in items} == expected, "torque sources")
  for x in items:
    rel = f"teacher_replay/{x['tag']}-{x['id']}.npz"
    require(x["pack"].endswith("/" + rel), rel)
    require(entries[rel]["sha256"] == x["sha256"], rel)
    if x["tag"] == "Teacher":
      require(a0[x["id"]]["sha256"] == x["source_sha256"], rel)
  return {
    "stress_wave_metadata_cross_checks": sum(counts.values()),
    "stress_ticks": ticks,
    "torque_replays": len(items),
  }


def verify_exposure(root, entries, train, exposure):
  """Count each training source once, excluding extra holds and parallel copies."""
  prefix = "analysis/final_exposure/"
  receipt = read(root / "report" / "exposure.json")
  for name, expected in receipt["logs"].items():
    require(entries[prefix + name]["sha256"] == expected, name)
  require(
    entries["report/exposure.csv"]["sha256"] == receipt["logs"]["stats.csv"], "sampling"
  )
  inventory = {r["id"]: r for r in rows(root / prefix / "inventory.csv")}
  require(len(inventory) == len(train) == 3812, "Train inventory")
  for ref in train:
    rid = ref["id"]
    item = inventory[rid]
    require(item["split"] == "train", rid)
    require(item["source_sha256"] == ref["source_sha256"], rid)
    require(item["input_sha256"] == ref["sha256"], rid)
    require((item["used"] == "True") == (ref["kind"] == "train_used"), rid)
  totals = Counter()
  lengths = Counter()
  episodes = rows(root / prefix / "episodes.csv")
  for sample in episodes:
    name = sample["trial"]
    rid = sample["id"]
    source = inventory[rid]
    require(source["source_sha256"] == sample["source_sha256"], rid)
    require(source["ticks"] == sample["original_ticks"], rid)
    copies = int(sample["copies"])
    require(copies == int(exposure[name]["lane_repetitions"]), name)
    n = int(sample["used_ticks_per_lane"])
    require(n * copies == int(sample["actual_transitions"]), name)
    original = n - int(sample["extra_decisions_used_per_lane"])
    require(0 < original <= min(n, int(source["ticks"])), rid)
    totals[name] += copies * n
    lengths[rid] = max(lengths[rid], original)
  require(totals == {k: int(v["transitions"]) for k, v in exposure.items()}, "episodes")
  union = read(root / "report" / "exposure_union.json")
  require(len(episodes) == 56_267, "episode count")
  require(len(lengths) == union["used"] == 3160, "source count")
  require(sum(lengths.values()) == union["ticks"] == 24_293_685, "source coverage")
  sources = rows(root / "report" / "exposure_by_source.csv")
  require(len(sources) == len({s["id"] for s in sources}) == len(inventory), "sources")
  for source in sources:
    rid = source["id"]
    require(inventory[rid]["source_sha256"] == source["source_sha256"], rid)
    require((rid in lengths) == (inventory[rid]["used"] == "True"), rid)
    require(lengths[rid] == int(source["distinct_original_ticks"]), rid)
  return {
    "episode_starts": len(episodes),
    "train_sources_used": len(lengths),
    "distinct_original_control_ticks": sum(lengths.values()),
  }


def artifacts(root, entries):
  """Check redundant hashes and counts across raw runs, evaluations and exports."""

  def bound(rel, expected):
    require(entries[rel]["sha256"] == expected, rel)

  report = root / "report"
  snapshot = read(report / "review-source.json")
  bound("source/review-source.json", entries["report/review-source.json"]["sha256"])
  bound(snapshot["archive"], snapshot["sha256"])
  bound("source/train_reacquire/observer.so", snapshot["train_observer_sha256"])
  bound("report/replay.sh", read(report / "replay_receipt.json")["script_sha256"])
  decision = read(root / "decision.json")
  require(not decision["promotion"] and not decision["test_opened"], "decision")
  bound("decision.json", entries["report/decision.json"]["sha256"])
  verify = read(report / "verification.json")
  for filename in (
    "benchmark.csv",
    "paired.csv",
    "recordings.csv",
    "training.csv",
    "review.html",
    "verification.json",
  ):
    bound(
      f"analysis/final_catalog/{filename}",
      entries[f"report/{filename}"]["sha256"],
    )
  inventory = read(root / "analysis/inputs_final.json")
  bound("analysis/external_inputs.csv", inventory["sha256"])
  external = rows(root / "analysis/external_inputs.csv")
  require(len(external) == inventory["files"], "external inventory")
  validation = {int(r["id"]): r for r in external if r["kind"] == "validation"}
  origins = {v["source_sha256"] for v in validation.values()}
  all_train = [r for r in external if r["kind"].startswith("train_")]
  require(len(validation) == 60 and len(all_train) == 3812, "inputs")
  require(not origins.intersection(v["source_sha256"] for v in all_train), "split")
  legacy = {r["id"]: r["sha256"] for r in external if r["kind"] == "H50"}
  stats = rows(report / "training.csv")
  exposure = {r["name"]: r for r in rows(report / "exposure.csv")}
  require(len(stats) == len(exposure) == verify["trials"] == 59, "training runs")
  coverage = verify_exposure(root, entries, all_train, exposure)
  samples = iterations = updates = 0
  for trial in stats:
    name = trial["name"]
    rec = exposure[name]
    prefix = f"training/{name}/"
    config = read(root / prefix / "config.json")
    require(config["train_observer_sha256"] == snapshot["train_observer_sha256"], name)
    require(not config["test_opened"] and not config["teacher_calls"], name)
    require(config["assets"] == inventory["common_assets"], name)
    require(trial["log_sha256"] == rec["log_sha256"], name)
    bound(prefix + "metrics.jsonl", trial["log_sha256"])
    bound(prefix + "initial.json", rec["initial_sha256"])
    bound(prefix + "config.json", trial["config_sha256"])
    bound(f"source/{name}.tgz", trial["snapshot_sha256"])
    require(int(rec["transitions"]) == int(trial["samples"]), name)
    require(int(rec["updates"]) == int(trial["iteration"]), name)
    samples += int(trial["samples"])
    iterations += int(trial["iteration"])
    updates += int(trial["updates"])
  require(samples == verify["logged_training_samples"] == 729874432, "samples")
  require(iterations == verify["iterations"] == 11137, "iterations")
  require(updates == verify["optimizer_steps"] == 89096, "optimizer")
  weights = rows(report / "weights.csv")
  wcheck = read(report / "weight_audit.json")
  require(not wcheck["errors"], "checkpoint audit")
  bound("report/weights.csv", wcheck["sha256"])
  folded = 0
  for w in weights:
    bound(w["filename"], w["sha256"])
    require(int(w["bytes"]) == entries[w["filename"]]["bytes"], w["filename"])
    if w["folded_actor_sha256"]:
      bound(w["filename"].replace("step-", "actor-"), w["folded_actor_sha256"])
      folded += 1
  require(len(weights) == wcheck["checkpoints"] == 631, "checkpoints")
  require(folded == wcheck["folded"] == 318, "folded weights")
  runs = verify["runs"]
  require(len(runs) == verify["groups"] == 25, "groups")
  distinct = set()
  waves = ticks = 0
  for group, checks in runs.items():
    base = f"groups/{group}/"
    bound(base + "selection.json", checks["selection_sha256"])
    if group in decision["frozen_selection_sha256"]:
      bound(base + "selection.json", decision["frozen_selection_sha256"][group])
    bound(base + "finalists/freeze.json", checks["frozen_sha256"])
    frozen = read(root / base / "finalists/freeze.json")
    bound(base + "plan.json", frozen["plan_sha256"])
    bound("criteria.md", read(root / base / "plan.json")["criteria_sha256"])
    sel = read(root / base / "selection.json")
    physical = base + "runs/e3/"
    bound(physical + "recipe.json", sel["recipe_sha256"])
    spec = read(root / physical / "recipe.json")
    require(frozen["models"] == spec["models"], group)
    require(spec["assets"] == inventory["common_assets"], group)
    require(not spec["teacher_calls"] and not spec["test_opened"], group)
    require(not spec["dagger"] and spec["dt_ns"] == 5_000_000, group)
    require(len(spec["rows"]) == 60 and len(spec["models"]) == checks["n"], group)
    require({x["id"] for x in spec["rows"]} == set(validation), group)
    for cohort in ("fixed", "new"):
      bound(physical + "scores/" + cohort + ".json", checks["scores"][cohort])
    for tag, model in spec["models"].items():
      path = Path(model["path"])
      if tag in legacy:
        require(legacy[tag] == model["sha256"], tag)
      else:
        # Account for both the /data location and the original artifacts symlink.
        name = path.as_posix().split("/mz2603_ppo_smooth_20261213/")[-1]
        bound(name, model["sha256"])
        if group in decision["frozen_selection_sha256"]:
          require(path.suffix == ".pt", name)
          distinct.add(model["sha256"])
      for row in spec["rows"]:
        rid = row["id"]
        require(row["input_sha256"] == validation[rid]["sha256"], rid)
        require(row["source_sha256"] == validation[rid]["source_sha256"], rid)
        require(row["split"] == "validation", rid)
        ticks += check_wave(root, entries, physical.rstrip("/"), tag, model, row)
        waves += 1
  require(waves == verify["waves"] == 15240, "formal wave count")
  require(ticks == verify["validation_ticks"] == 254 * 591458, "formal ticks")
  require(len(distinct) == decision["checked_distinct_pt"] == 218, "distinct actors")
  bundles = {}
  for choice in decision["long_stress"]:
    group, name = choice.split("/")
    prefix = f"groups/{group}/research_only/{name}/"
    contract = read(root / prefix / "contract.json")
    require(contract["graph_verified"] and contract["research_only"], name)
    require(contract["name"] == name and contract["cases"] == 3840, name)
    require(contract["weights"]["sha256"] == decision["weights"][name], name)
    require(contract["parameters"] == 5568528, name)
    for f, expected in contract["files"].items():
      bound(prefix + f, expected)
    bundles[name] = contract["files"]["policy.onnx"]
  return {
    "verified_runs": len(stats),
    "project_snapshot_sha256": snapshot["sha256"],
    "logged_training_transitions": samples,
    **coverage,
    "optimizer_steps": updates,
    "full_checkpoints": len(weights),
    "folded_actors": folded,
    "distinct_e3_actors": len(distinct),
    "wave_metadata_cross_checks": waves,
    "wave_ticks": ticks,
    **supplementary(root, entries, decision, inventory["common_assets"], external),
    "onnx_sha256": bundles,
    "train_validation_source_overlap": 0,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("study_root", type=Path)
  parser.add_argument("--sha256", help="Expected digest of ARTIFACT_MANIFEST.json")
  parser.add_argument(
    "--reuse-second-pass",
    action="store_true",
    help="Use prior independent reads only when file identity and both timestamps match",
  )
  args = parser.parse_args()
  root = args.study_root.resolve(strict=True)
  path = root / "ARTIFACT_MANIFEST.json"
  expected = digest(path)
  if args.sha256:
    require(expected == args.sha256, path)
  manifest = read(path)
  result = {"manifest_sha256": expected}
  result.update(check_bytes(root, manifest, args.reuse_second_pass))
  result.update(artifacts(root, manifest["files"]))
  require(digest(path) == expected, path)
  result["checked_at"] = datetime.now().astimezone().isoformat()
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
