"""Publish D6 review evidence without storing binaries in Git history."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import mz2603_archive_joint_dagger as pack
from mz2603_collect import digest
from mz2603_dagger_diagnosis_archive import remote_bytes
from mz2603_prepare_corpus import write_json

from mjlab.tasks.mz2603_distillation.unified.joint_dagger_data import COLUMNS

REPO = "AUSIM-xbw/mjlab"
BRANCH = "experiment/unified-dagger-corrected-20261211"
TAG = "mz2603-corrected-d6-20261211"
BASE = "11f9bf0950e48892d5d6cfddd529603864adda69"
URL = f"https://github.com/{REPO}/releases"
API = f"https://api.github.com/repos/{REPO}/releases"
PART_BUDGET = 177_000_000
ROOT = Path("reports/mz2603_corrected_d6")
PREVIOUS = (
  Path("reports/mz2603_unified_joint_dagger/ARTIFACT_MANIFEST.json"),
  Path("reports/mz2603_unified_dagger_diagnosis/ARTIFACT_MANIFEST.json"),
)


def read(path):
  return json.loads(path.read_bytes())


def destination(path):
  if path.is_relative_to("/data") or path.is_relative_to(
    "/home/admins/mjlab_mz2603/artifacts"
  ):
    return path.relative_to("/").as_posix()
  if path.suffix == ".so":
    return f"support/linux-x86_64/{path.name}"
  raise ValueError(f"Unexpected dependency location {path}")


def previous_assets():
  lookup = {}
  for path in PREVIOUS:
    item = read(path)
    assets = {row["name"]: row for row in item["assets"]}
    for row in item["files"]:
      name = row["storage"].get("asset")
      if name in assets:
        lookup[row["sha256"]] = (item["release_tag"], row, assets[name])
  return lookup


def preparation(args, add, reference):
  root, prior = args.study, args.prior
  frozen = read(root / "PREPARATION_MANIFEST.json")
  for item in frozen["files"]:
    if item["root"] != "source":
      source = Path(frozen["roots"][item["root"]]) / item["path"]
      group = item["experiment_group"].split("/")[0]
      if item["root"] != "study":
        reference(source, item["purpose"], item["sha256"])
        continue
      if group not in ("D6-Train", "D6-preflight"):
        group = "execution-" + group.replace("_", "-").lower()
      add(group, source, item["purpose"], item["sha256"])
  audit = read(root / "D6_TRAINING_AUDIT.json")
  for item in audit["checkpoints"].values():
    add(
      "d6-weights",
      Path(item["path"]),
      "Unmodified policy and AdamW checkpoint",
      item["sha256"],
    )
  formal = root / "D6-Corrected-Joint-DAgger"
  for name in (
    "config.yaml",
    "objectives.yaml",
    "mixture.json",
    "recipe.json",
    "result.json",
    "latest.json",
    "training_exposure.json",
    "training_metrics.jsonl",
    "actual_sampling_indexes.npz",
  ):
    add("d6-optimizer-records", formal / name, "Original manual D6 optimizer record")
  selection = read(root / "PARENT_SELECTION.json")
  capture = read(root / "capture/manifest.json")
  for entry in capture["recordings"]:
    raw = entry["source"]
    if raw["split"] != "train":
      raise ValueError("Only Train stimuli may be archived from capture")
    reference(
      Path(raw["input"]), "Original prepared Train stimulus", raw["input_sha256"]
    )
  for path, sha in capture["train_membership"].items():
    reference(Path(path), "Frozen Train split membership metadata", sha)
  current_recipe = read(root / "prepared/recipe.json")
  old_recipe = read(prior / "recipe.json")
  for row in old_recipe["fixed_validation"]:
    reference(Path(row["input"]), "Frozen non-Test Validation stimulus", row["sha256"])
  old_plan = read(prior / "post-training/e3-fixed/plan.json")
  teacher = Path(old_plan["teacher_run"])
  reference(
    teacher / "metrics.json",
    "Independent Teacher Validation metrics",
    old_plan["teacher_metrics_sha256"],
  )
  for row in read(teacher / "metrics.json")["simulated"]:
    lane = teacher / Path(row["input"]).stem
    reference(
      lane / "waveform.npz", "Original independent Teacher physical Validation waveform"
    )
  for path, sha in old_plan["assets"].items():
    source = Path(path)
    if source.suffix == ".so":
      reference(source, "Frozen original native runtime", sha)
  reference(
    Path(old_recipe["arm_angles"]),
    "Frozen measured arm angle library",
    old_recipe["arm_angles_sha256"],
  )
  if audit["parent_sha256"] != selection["parent_sha256"]:
    raise ValueError("Archive would bind a different D6 parent")
  prior_bc = read(Path(current_recipe["bc_manifest"]))
  reference(
    Path(prior_bc["frozen"]),
    "Frozen BC Train split and source hashes",
    prior_bc["frozen_sha256"],
  )
  bc_assets = read(root / "BC_WINDOW_ASSET_CHECK.json")
  for row in bc_assets["records"]:
    folder = Path(row["path"])
    index = folder / "index.json"
    reference(index, "Frozen BC replay cache index", row["array_index_sha256"])
    columns = read(index)["arrays"]
    for key in (*COLUMNS, "state_q", "target_origin_ns"):
      reference(
        folder / f"{key}.npy", "Original BC replay column used by D6", columns[key]
      )


def post_training(args, add, reference):
  root = args.study / "post-training"
  last = read(args.reports / "FINAL_SELECTION.json")
  if not last["winner"] or last["requires_new_validation"] or last["test_episodes"]:
    raise ValueError("A final Validation-only selection is required")
  for folder in ("e3-diagnostic", "e3-fixed", "e3-new", "teacher-new", "onnx"):
    source = root / folder
    if folder in ("e3-diagnostic", "onnx") and not source.is_dir():
      raise ValueError(f"Missing finalized {folder}")
    for path in sorted(source.rglob("*")):
      if path.is_file():
        add(folder, path, "Original post-training Validation or ONNX evidence")
  for path in sorted(root.glob("*.log")):
    add("evaluation-logs", path, "Original evaluation or export run log")
  for name in ("D6_WEIGHTS.json", "D6_DIAGNOSTIC_SELECTION.json"):
    add(
      "evaluation-logs",
      root / name,
      "Physical evaluation input or first-stage selection",
    )
  diagnosis = args.study.with_name("mz2603_unified_dagger_diagnosis_20261211")
  for source in (
    args.prior / "post-training/e3-fixed/D0",
    diagnosis / "full-fixed/B1-000512",
    diagnosis / "sweep/J0-000000",
    diagnosis / "sweep/D1-000256",
  ):
    reference(source / "metrics.json", "Original R0 baseline or Step 256 E3 control")
    for path in sorted(source.glob("*/waveform.npz")):
      reference(path, "Original R0 physical Validation comparison waveform")
  if last["new_validation"]:
    protocol = read(root / "e3-new/protocol.json")
    for row in protocol["inputs"]:
      reference(Path(row["input"]), "Frozen new Validation stimulus", row["sha256"])


def bundle(args):
  groups, links, seen = defaultdict(list), [], set()
  inherited = previous_assets()

  def unique(path):
    name = destination(path)
    if name in seen:
      return None
    seen.add(name)
    return name

  def add(group, path, purpose, sha=None):
    name = unique(path)
    if name is not None:
      groups[group].append(pack.member(path, name, purpose, sha))

  def reference(path, purpose, sha=None):
    actual = digest(path)
    if sha is not None and actual != sha:
      raise ValueError(f"Frozen dependency differs at {path}")
    if actual not in inherited:
      group = "dependencies" if args.phase == "preparation" else "post-dependencies"
      add(group, path, purpose, actual)
      return
    name = unique(path)
    if name is not None:
      tag, original, asset = inherited[actual]
      links.append(
        {
          "path": name,
          "purpose": purpose,
          "bytes": path.stat().st_size,
          "sha256": actual,
          "experiment_group": "inherited-validation-or-bc",
          "storage": {
            "asset": asset["name"],
            "archive_member": original["path"],
            "release_tag": tag,
            "asset_sha256": asset["sha256"],
            "asset_bytes": asset["bytes"],
            "download_url": f"{URL}/download/{tag}/{asset['name']}",
          },
        }
      )

  (preparation if args.phase == "preparation" else post_training)(args, add, reference)
  args.out.mkdir(parents=True, exist_ok=True)
  parts = [
    part
    for group, entries in groups.items()
    for part in pack.chunked(
      group,
      entries,
      max(PART_BUDGET, max(Path(row["source"]).stat().st_size for row in entries)),
    )
  ]
  with ThreadPoolExecutor(max_workers=4) as pool:
    indexes = list(
      pool.map(lambda part: pack.verify_or_write(args.out, *part, prefix=TAG), parts)
    )
  write_json(
    args.out / f"{args.phase}.index.json", {"parts": indexes, "inherited": links}
  )


def manifest(args):
  stages = [read(args.out / f"{key}.index.json") for key in ("preparation", "post")]
  parts = [part for stage in stages for part in stage["parts"]]
  assets = [part["asset"] for part in parts]
  for row in assets:
    row["download_url"] = f"{URL}/download/{TAG}/{row['name']}"
  files = [item for part in parts for item in part["files"]]
  files += [item for stage in stages for item in stage["inherited"]]
  for path in sorted(args.reports.rglob("*")):
    if path.is_file() and path.name != "ARTIFACT_MANIFEST.json":
      files.append(
        {
          "path": path.as_posix(),
          "bytes": path.stat().st_size,
          "sha256": digest(path),
          "purpose": "Original audit or technical report",
          "experiment_group": "D6",
          "storage": {"git": BRANCH},
        }
      )
  if len({row["path"] for row in files}) != len(files):
    raise ValueError("Archive has duplicate file names")
  if len({row["name"] for row in assets}) != len(assets):
    raise ValueError("Archive has duplicate release assets")
  write_json(
    args.reports / "ARTIFACT_MANIFEST.json",
    {
      "schema_version": 1,
      "repository": REPO,
      "experiment_branch": BRANCH,
      "base_commit": BASE,
      "release_tag": TAG,
      "release_url": f"{URL}/tag/{TAG}",
      "files": sorted(files, key=lambda item: item["path"]),
      "assets": assets,
      "file_count": len(files),
      "asset_count": len(assets),
      "availability": {
        "original_real_recordings": "Original MCAP stays with the data owner. Prepared stimuli and frozen source hashes are included.",
        "test": "Test remained sealed. The package contains no new Test data, result or selection.",
        "optimizer": "All 256 update records and four resumable milestone checkpoints are included. Other saved weight snapshots do not exist.",
      },
    },
  )


def fetch(path):
  with urlopen(
    Request(path, headers={"User-Agent": "mz2603-d6-review"}), timeout=35
  ) as stream:
    return json.load(stream)


def assets_for(tag):
  release = fetch(f"{API}/tags/{tag}")
  if release["tag_name"] != tag or release["draft"] or not release["prerelease"]:
    raise ValueError(f"Wrong public release state for {tag}")
  items, page = {}, 1
  while True:
    rows = fetch(f"{API}/{release['id']}/assets?per_page=100&page={page}")
    items.update((row["name"], row) for row in rows)
    if len(rows) < 100:
      return release, items
    page += 1


def verify(args):
  path = args.reports / "ARTIFACT_MANIFEST.json"
  info = read(path)
  current, assets = assets_for(TAG)
  expected = {row["name"]: row for row in info["assets"]}
  expected[path.name] = {
    "name": path.name,
    "bytes": path.stat().st_size,
    "sha256": digest(path),
    "download_url": f"{URL}/download/{TAG}/{path.name}",
  }
  if assets.keys() != expected.keys():
    raise ValueError(f"Remote asset set differs: {assets.keys() ^ expected.keys()}")
  inherited = {}
  for row in info["files"]:
    item = row["storage"]
    tag = item.get("release_tag")
    if tag:
      inherited.setdefault(tag, {})[item["asset"]] = {
        "bytes": item["asset_bytes"],
        "sha256": item["asset_sha256"],
        "download_url": item["download_url"],
      }
  for tag, wanted in inherited.items():
    _, originals = assets_for(tag)
    for name, row in wanted.items():
      verify_metadata(originals[name], row)

  def verify_one(row):
    asset, locator = row["name"], row["download_url"]
    verify_metadata(assets[asset], row)
    if asset == path.name:
      _, payload = remote_bytes(locator)
      if payload != path.read_bytes():
        raise ValueError("Public manifest differs from Git content")
      return {"name": asset, "verified_bytes": len(payload), "sha256": row["sha256"]}
    if asset in {
      f"{TAG}-onnx.tar.zst",
      f"{TAG}-d6-weights-part1.tar.zst",
      f"{TAG}-d6-optimizer-records.tar.zst",
    }:
      total = 0
      hashed = hashlib.sha256()
      request = Request(locator, headers={"User-Agent": "mz2603-d6-review"})
      with urlopen(request, timeout=35) as stream:
        while block := stream.read(1024 * 1024):
          total += len(block)
          hashed.update(block)
      if total != row["bytes"] or hashed.hexdigest() != row["sha256"]:
        raise ValueError(f"Complete public download differs for {asset}")
      return {"name": asset, "verified_bytes": total, "sha256": row["sha256"]}
    with (args.out / asset).open("rb") as stream:
      expected_start = stream.read(4096)
    response, payload = remote_bytes(locator, byte_range="bytes=0-4095")
    if response != 206 or payload != expected_start:
      raise ValueError(f"Download bytes differ for {asset}")
    return {"name": asset, "verified_bytes": len(payload), "sha256": row["sha256"]}

  def retry(row):
    for attempt in range(3):
      try:
        return verify_one(row)
      except (URLError, TimeoutError):
        if attempt == 2:
          raise

  with ThreadPoolExecutor(max_workers=5) as pool:
    verified = list(pool.map(retry, expected.values()))
  write_json(
    args.out / "VERIFIED_RELEASE.json",
    {
      "release": current["html_url"],
      "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
      "assets": verified,
      "inherited_assets_verified": sum(map(len, inherited.values())),
    },
  )
  print(f"Verified {len(verified)} public assets and the exact committed manifest.")


def verify_metadata(actual, wanted):
  if (
    actual["size"] != wanted["bytes"]
    or actual["digest"] != "sha256:" + wanted["sha256"]
    or actual["browser_download_url"] != wanted["download_url"]
    or actual["state"] != "uploaded"
  ):
    raise ValueError(f"Remote metadata differs for {actual['name']}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("mode", choices=("bundle", "manifest", "verify"))
  parser.add_argument("--study", required=True, type=Path)
  parser.add_argument("--prior", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--reports", type=Path, default=ROOT)
  parser.add_argument("--phase", choices=("preparation", "post"))
  args = parser.parse_args()
  {"bundle": bundle, "manifest": manifest, "verify": verify}[args.mode](args)


if __name__ == "__main__":
  main()
