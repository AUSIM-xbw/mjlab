"""Publish verified parts for the causal diagnosis without copying raw real recordings."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import mz2603_archive_joint_dagger as pack
from mz2603_collect import digest
from mz2603_dagger_diagnosis_sweep import PRIOR, model_records, read
from mz2603_prepare_corpus import write_json

TAG = "mz2603-dagger-diagnosis-20261211"
BRANCH = "experiment/unified-dagger-diagnosis-20261211"
REPOSITORY = "AUSIM-xbw/mjlab"
URL = f"https://github.com/{REPOSITORY}/releases"
BASE = "9db28389565e971aea86012ccf84e680b16f784f"

TREES = {
  "historical-e3": ("sweep",),
  "candidate-e3": ("full-fixed", "new-validation", "new-teacher"),
  "historical-e1-response": ("historical", "validation-e1-packs"),
  "zero-update-parity": ("parity", "parity-isolation", "label-history"),
  "capture-audit": ("data-audit", "paired-train", "train-teacher"),
  "physical-cases": (
    "branches-D1",
    "branches-train-J0",
    "branches-B1",
  ),
  "failure-traces": (
    "trace-D1",
    "trace-J0-000000",
    "trace-B1-004687",
    "trace-D4-004687",
  ),
  "gradient": (
    "gradients",
    "gradient-batches",
    "gradient-replay",
    "additional-gradients",
  ),
}
PURPOSE = {
  "historical-e3": "Complete autonomous simulated decisions and same-clock Validation scores",
  "candidate-e3": "Complete fixed and applicable new Validation used for BC selection",
  "historical-e1-response": "Frozen labeled Validation and held Control Response evidence",
  "zero-update-parity": "Observation history, decisions and predictions on the same visits",
  "capture-audit": "Capture QC, realized exposure, Teacher correction and Train comparison",
  "physical-cases": "Same-state causal branches, physical FK and disjoint execution labels",
  "failure-traces": "Full independent chronological prediction and execution traces",
  "gradient": "Raw separated gradients and complete checkpoint-specific zero-update inputs",
  "weights": "Frozen original inference and optimizer tensors, unchanged",
  "stimuli": "Exact resampled inputs and native execution assets",
}


def archive_files(root, category):
  return [
    pack.member(item, item.relative_to(root).as_posix(), PURPOSE[category])
    for name in TREES[category]
    for item in sorted((root / name).rglob("*"))
    if item.is_file()
    and not any(p.startswith(".") for p in item.relative_to(root).parts)
  ]


def checkpoint_members(reports):
  models = model_records(read(PRIOR / "TRAINING_AUDIT.json"))
  sweep = read(reports / "CHECKPOINT_SWEEP.json")
  names = set(sweep["runs"]) | {"J0-000000"}
  gradients = read(reports / "SOURCE_GRADIENT_AUDIT.json")
  names.update(gradients["runs"])
  result = []
  for name in sorted(names):
    row = models[name]
    path = Path(row["path"])
    result.append(
      pack.member(
        path, f"weights/{name}/{path.name}", PURPOSE["weights"], row["sha256"]
      )
    )
  return result


def stimulus_members(root, prior):
  recipe = read(prior / "recipe.json")
  selected = recipe["fixed_validation"]
  if (root / "new-validation" / "protocol.json").is_file():
    selected = [*selected, *recipe["new_validation"]]
  train = read(prior / "capture/manifest.json")
  selected = [
    *selected,
    *(
      {"input": row["input_path"], "sha256": row["input_sha256"]}
      for row in train["episodes"]
      if row["source_id"] in (336, 527, 708, 101024, 101790, 103097)
    ),
  ]
  rows = []
  for row in selected:
    path = Path(row["input"])
    rows.append(
      pack.member(path, f"inputs/{path.name}", PURPOSE["stimuli"], row["sha256"])
    )
  native = read(prior / "post-training/e3-fixed/D0/metrics.json")["asset_sha256"]
  names = {
    "libmz2603_distillation_native.so": read(prior / "capture/manifest.json")[
      "native_provenance"
    ]["sha256"]["libmz2603_distillation_native.so"],
  }
  for path, value in native.items():
    p = Path(path)
    if p.suffix == ".so":
      rows.append(pack.member(p, f"native/{p.name}", PURPOSE["stimuli"], value))
      if "acceleration_executor" in p.name:
        for name, expected in names.items():
          rows.append(
            pack.member(
              p.with_name(name), f"native/{name}", PURPOSE["stimuli"], expected
            )
          )
  return rows


def inherited():
  manifest = read(PRIOR / "ARTIFACT_MANIFEST.json")
  uses = {
    "capture/": "Original J0 actor waveforms and same-visited-state Teacher labels",
    "dagger-data/": "Original joint supervision arrays",
    "post-training/e3-fixed/": "Original independent fixed Validation, with unmodified final checkpoints",
    "training-plan/": "Original sampled contexts and optimization draw",
    "response-bank/": "Frozen held and fitted Control Response derivatives",
    "runs/": "Original checkpoints, training logs, realized sampling and configuration",
  }
  located = {}
  for row in manifest["files"]:
    scope = next((prefix for prefix in uses if row["path"].startswith(prefix)), None)
    asset = row.get("storage", {}).get("asset")
    if asset and scope:
      located.setdefault(asset, {}).setdefault(scope, uses[scope])
  return {
    "archive_manifest": f"{URL}/download/{manifest['release_tag']}/ARTIFACT_MANIFEST.json",
    "commit": BASE,
    "assets": [
      row | {"scopes": located[row["name"]]}
      for row in manifest["assets"]
      if row["name"] in located
    ],
  }


def archive(args):
  args.out.mkdir(parents=True, exist_ok=True)
  pack.PREFIX = TAG
  category = {}
  for name in args.include:
    if name == "weights":
      entries = checkpoint_members(args.reports)
    elif name == "stimuli":
      entries = stimulus_members(args.run, args.prior)
    else:
      entries = archive_files(args.run, name)
    if not entries:
      raise ValueError(f"No finalized results in {name}")
    category[name] = entries
  variants = {
    group: entries
    for name, items in category.items()
    for group, entries in pack.chunked(name, items, args.part_budget)
  }
  with ThreadPoolExecutor(max_workers=args.jobs) as pool:
    futures = {
      name: pool.submit(pack.verify_or_write, args.out, name, entries)
      for name, entries in variants.items()
    }
    for name, task in futures.items():
      task.result()
      print(f"Finalized {name}", flush=True)


def manifest(args):
  part_data = [read(p) for p in sorted(args.out.glob("*.verified.json"))]
  assets = [part["asset"] for part in part_data]
  files = [row for part in part_data for row in part["files"]]
  prefixes = {row["experiment_group"].rsplit("-part", 1)[0] for row in files}
  if not (set(TREES) | {"weights", "stimuli"}) <= prefixes:
    raise ValueError(f"Diagnosis archive groups are incomplete: {sorted(prefixes)}")
  for asset in assets:
    asset["download_url"] = f"{URL}/download/{TAG}/{asset['name']}"
  repo = PRIOR.parent.parent
  code = sorted((repo / "scripts").glob("mz2603_dagger_diagnosis_*.py"))
  code += [repo / "tests/test_mz2603_dagger_diagnosis.py"]
  for path in (*sorted(args.reports.iterdir()), *code):
    if path.is_file() and path.name != "ARTIFACT_MANIFEST.json":
      files.append(
        {
          "path": path.relative_to(repo).as_posix(),
          "bytes": path.stat().st_size,
          "sha256": digest(path),
          "purpose": "Reproduction code"
          if path in code
          else "Technical diagnosis and verified summary",
          "experiment_group": "diagnosis",
          "storage": {"git": BRANCH},
        }
      )
  names = [row["path"] for row in files]
  if len(names) != len(set(names)):
    raise ValueError("Duplicate file paths in the archive")
  write_json(
    args.reports / "ARTIFACT_MANIFEST.json",
    {
      "schema_version": 1,
      "repository": REPOSITORY,
      "branch": BRANCH,
      "parent_commit": BASE,
      "release_tag": TAG,
      "release_page": f"{URL}/tag/{TAG}",
      "asset_count": len(assets),
      "file_count": len(files),
      "assets": assets,
      "files": files,
      "inherited_originals": inherited(),
      "not_archived": {
        "real_mcap": "Source recordings stay with the data owner. This archive includes the exact selected resampled stimuli and their hashes.",
        "sealed_test": "No Test rollout, waveform or selection was opened.",
        "optimizer_updates": "No new optimizer update was started. Existing checkpoints are preserved.",
      },
    },
  )


def remote_bytes(url, *, byte_range=None):
  headers = {"User-Agent": "mz2603 independent archive verifier"}
  if byte_range is not None:
    headers["Range"] = byte_range
  with urlopen(Request(url, headers=headers), timeout=30) as response:
    if byte_range is not None:
      return response.status, response.read(4096)
    return response.status, response.read()


def verify_remote(args):
  manifest_path = args.reports / "ARTIFACT_MANIFEST.json"
  manifest_payload = manifest_path.read_bytes()
  info = read(manifest_path)
  api = f"https://api.github.com/repos/{REPOSITORY}/releases"
  _, data = remote_bytes(f"{api}/tags/{TAG}")
  release = json.loads(data)
  if release["draft"] or not release["prerelease"] or release["tag_name"] != TAG:
    raise ValueError("Remote Release has the wrong visibility or tag")
  actual = []
  for page in range(1, 10):
    _, data = remote_bytes(f"{api}/{release['id']}/assets?per_page=100&page={page}")
    rows = json.loads(data)
    actual += rows
    if len(rows) < 100:
      break
  expected = info["assets"] + [
    {
      "name": manifest_path.name,
      "bytes": len(manifest_payload),
      "sha256": digest(manifest_path),
      "download_url": f"{URL}/download/{TAG}/{manifest_path.name}",
    }
  ]
  by_name = {row["name"]: row for row in actual}
  wanted = {item["name"] for item in expected}
  if by_name.keys() != wanted:
    raise ValueError(
      f"Release assets differ. Missing {sorted(wanted - by_name.keys())}, "
      f"unexpected {sorted(by_name.keys() - wanted)}"
    )

  def verify(item):
    row = by_name[item["name"]]
    if (
      row["state"] != "uploaded"
      or row["size"] != item["bytes"]
      or row["digest"] != f"sha256:{item['sha256']}"
      or row["browser_download_url"] != item["download_url"]
    ):
      raise ValueError(f"Remote size, SHA-256 or URL differs for {item['name']}")
    if item["name"] == manifest_path.name:
      status, payload = remote_bytes(item["download_url"])
      if status != 200 or payload != manifest_payload:
        raise ValueError("Public manifest download differs from the submitted manifest")
      return item | {"public_read": "complete byte match"}
    status, prefix = remote_bytes(item["download_url"], byte_range="bytes=0-4095")
    with (args.out / item["name"]).open("rb") as stream:
      if status != 206 or prefix != stream.read(4096):
        raise ValueError(f"Public asset range differs for {item['name']}")
    return item | {"public_read": "HTTP 206 and matching 4096-byte prefix"}

  with ThreadPoolExecutor(max_workers=args.jobs) as workers:
    checked = list(workers.map(verify, expected))
  write_json(
    args.run / "VERIFIED_RELEASE.json",
    {
      "tag": TAG,
      "release": release["html_url"],
      "server_id": release["id"],
      "manifest_sha256": digest(manifest_path),
      "asset_count": len(checked),
      "assets": checked,
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("pack", "manifest", "verify"))
  for name in ("run", "prior", "out", "reports"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  parser.add_argument(
    "--include", nargs="+", choices=tuple(PURPOSE), default=tuple(PURPOSE)
  )
  parser.add_argument("--part-budget", type=int, default=184_000_000)
  parser.add_argument("--jobs", type=int, default=3)
  args = parser.parse_args()
  args.reports = args.reports.resolve()
  if args.stage == "pack":
    archive(args)
  elif args.stage == "manifest":
    manifest(args)
  else:
    verify_remote(args)


if __name__ == "__main__":
  main()
