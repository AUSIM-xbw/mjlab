"""Pack and verify review evidence for the multi-round Validation-only study."""

import argparse
import hashlib
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import mz2603_archive_joint_dagger as pack
from mz2603_archive_corrected_d6 import (
  API,
  URL,
  assets_for,
  destination,
  verify_metadata,
)
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_dagger_diagnosis_archive import remote_bytes
from mz2603_prepare_corpus import write_json

from mjlab.tasks.mz2603_distillation.unified.joint_dagger_data import COLUMNS

TAG = "mz2603-iterative-dagger-20261211"
PART_BYTES = 245_000_000
REPORTS = Path("reports/mz2603_iterative_dagger")
PUBLISHED = (
  Path("reports/mz2603_unified_joint_dagger/ARTIFACT_MANIFEST.json"),
  Path("reports/mz2603_unified_dagger_diagnosis/ARTIFACT_MANIFEST.json"),
  Path("reports/mz2603_corrected_d6/ARTIFACT_MANIFEST.json"),
)


def external_index():
  lookup = {}
  for manifest in map(read, PUBLISHED):
    assets = {row["name"]: row for row in manifest["assets"]}
    for row in manifest["files"]:
      storage = row["storage"]
      name = storage.get("asset")
      if name not in assets:
        continue
      asset = assets[name]
      tag = manifest["release_tag"]
      lookup[row["sha256"]] = {
        "asset": name,
        "archive_member": storage.get("archive_member", row["path"]),
        "release_tag": tag,
        "asset_sha256": asset["sha256"],
        "asset_bytes": asset["bytes"],
        "download_url": f"{URL}/download/{tag}/{name}",
      }
  return lookup


def regular_files(folder):
  for path in sorted(folder.rglob("*")):
    if path.is_file() and not path.name.startswith("."):
      yield path


def role(path):
  name = path.name
  if name.endswith(".pt"):
    return "Unmodified policy, AdamW and causal history checkpoint"
  if name == "waveform.npz":
    return "Independent physical E3 target, body state, body command, raw and applied action, IK and Reference"
  if path.parent.parent.name == "recordings":
    return "Original Train Student visit, same-state Teacher label or takeover evidence"
  if name.endswith(".onnx"):
    return "Static FP32 Batch-1 policy or conditioned graph"
  if path.suffix == ".npy":
    return "Memory-mapped data column used for exact optimization"
  if "sampling" in name or "sample-plan" in name:
    return "Realized or frozen optimization sample indexes"
  if name == "training_metrics.jsonl":
    return (
      "Actual per-update loss, sampling, learning rates, gradients and parameter delta"
    )
  return (
    "Original stimulus, experiment configuration, selection or versioned run evidence"
  )


def bundle(args):
  root, out = args.study, args.out
  out.mkdir(parents=True, exist_ok=True)
  frozen = read(root / "FROZEN_STUDY.json")
  groups, references, known = defaultdict(list), [], set()
  inherited = external_index()

  def include(group, path, sha=None, *, reuse=False):
    key = destination(path)
    if key in known:
      return
    known.add(key)
    sha = sha or digest(path)
    if reuse and sha in inherited:
      if digest(path) != sha:
        raise ValueError(f"Inherited evidence changed at {path}")
      references.append(
        {
          "path": key,
          "bytes": path.stat().st_size,
          "sha256": sha,
          "purpose": role(path),
          "experiment_group": group,
          "storage": inherited[sha],
        }
      )
    else:
      groups[group].append(pack.member(path, key, role(path), sha))

  kind = args.scope.lower()
  if kind == "phase-a":
    for name in (
      "GOAL.md",
      "FROZEN_STUDY.json",
      "PHASE_A_GENERALIZATION.json",
      "ANCHOR_WEIGHTS.json",
      "NEW_VALIDATION_SOURCES.json",
    ):
      include("phase-a-protocol", root / name)
    for label in ("freeze", "phase-a-teacher", "phase-a-students"):
      for file in (root / "logs").glob(f"{label}.*"):
        include("phase-a-protocol", file)
    for run in ("phase-a-teacher", "phase-a-students"):
      for file in regular_files(root / run):
        actor = file.parent.parent.name if file.name == "waveform.npz" else "metadata"
        include(f"{run}-{actor.lower()}", file)
    for row in [*frozen["new_validation"], *frozen["fixed_validation"]]:
      include("validation-stimuli", Path(row["input"]), row["sha256"], reuse=True)
  elif kind == "original-j0":
    for file in regular_files(root / "phase-a-original-j0"):
      include("phase-a-original-j0", file)
    for file in (root / "logs").glob("phase-a-original-j0.*"):
      include("phase-a-original-j0-log", file)
  elif kind.startswith("dagr-"):
    round_root = root / args.scope.upper()
    source = round_root / "capture/manifest.json"
    capture = read(source)
    pre_staged = (out / f"{kind}.capture.index.json").is_file()
    staged_inputs = (
      {Path(entry["source"]["input"]) for entry in capture["recordings"]}
      if pre_staged
      else set()
    )
    milestones = {}
    if args.capture_only:
      captured = read(round_root / "CAPTURE_AUDIT.json")
      prepared = read(round_root / "logs/prepare.json")
      if (
        not capture["train_ready"]
        or captured["capture_sha256"] != digest(source)
        or prepared["exit_code"] != 0
      ):
        raise ValueError("Capture and training preparation are still in progress")
    else:
      finished = read(round_root / "ROUND_RESULT.json")
      if finished["capture_sha256"] != digest(source):
        raise ValueError("Round and original capture fingerprints disagree")
      audit = read(Path(finished["training_audit"]))
      milestones = {
        Path(row["path"]): row["sha256"] for row in audit["checkpoints"].values()
      }
      if set(round_root.glob("run/step-*.pt")) != milestones.keys():
        raise ValueError("Optimizer milestones differ from the verified round")
    for file in regular_files(round_root):
      if file in staged_inputs:
        continue
      key = file.relative_to(round_root).parts
      group = (
        "weights"
        if file.suffix == ".pt"
        else "capture"
        if key[0] == "capture"
        else "replay"
        if key[:2] == ("prepared", "fixed-observation")
        else "validation"
        if key[0].startswith("through-") and key[1].startswith("e3-")
        else "optimizer"
        if key[0] == "run"
        else "reproduction"
      )
      if args.capture_only and group not in ("capture", "replay"):
        continue
      include(f"{kind}-{group}", file, milestones.get(file))
    for entry in capture["recordings"]:
      row = entry["source"]
      if row["split"] != "train":
        raise ValueError("Capture references an evaluation-only input")
      include(f"{kind}-stimuli", Path(row["input"]), row["input_sha256"], reuse=True)
  elif kind == "dependencies":
    for file in frozen["physics_assets"]:
      path = Path(file)
      if path.suffix == ".so":
        include("runtime", path, frozen["physics_assets"][file], reuse=True)
    base_native = Path(frozen["teacher_native"])
    for file, sha in frozen["teacher"]["sha256"].items():
      if file.endswith(".so"):
        include("runtime", base_native / file, sha, reuse=True)
    for run in (
      args.prior / "post-training/e3-fixed/D0",
      args.d6 / "fixed/R2-0.5mrad/J0-000000",
      args.d6 / "post-training/e3-fixed/D6-000128",
      Path(read(args.prior / "post-training/e3-fixed/plan.json")["teacher_run"]),
    ):
      for file in regular_files(run):
        include("historical-baselines", file, reuse=True)
    for path in (
      args.prior / "recipe.json",
      args.prior / "training-plan/manifest.json",
      args.prior / "training-plan/draws.npz",
      args.prior / "validation-inputs/selection.json",
      args.prior / "post-training/e3-fixed/plan.json",
      args.d6 / "capture/manifest.json",
    ):
      if path.is_file():
        include("dependency-indexes", path, reuse=True)
    for path in regular_files(args.prior / "response-bank"):
      include("response-bank-dependencies", path, reuse=True)
    for path in (
      args.prior / "sources/train_and_fixed_evaluation.json",
      args.prior / "sources/new_frozen.json",
      args.prior / "bc/manifest.json",
    ):
      include("dependency-indexes", path, reuse=True)
    bc = read(args.prior / "bc/manifest.json")
    for key in ("frozen", "normalization", "packs"):
      include("dependency-indexes", Path(bc[key]), bc[key + "_sha256"], reuse=True)
  elif kind == "final":
    for folder in ("onnx", "held-response-final", "post-analysis"):
      for file in regular_files(root / folder):
        include(folder, file)
    for name in (
      "native-ctest.log",
      "native-test-build.log",
      "targeted-pytest.log",
      "D6_BASELINE_AUDIT_RECHECK.json",
      "d6-baseline-recheck.log",
      "frozen-remote-dependencies.log",
      "onnx-environment.log",
      "runtime_versions.json",
      "supervisor.log",
      "final-summary.log",
      "final-onnx.log",
      "final-ctest.log",
      "final-pytest-verified.log",
      "pack-dagr-03.log",
      "pack-dagr-03.retry.log",
    ):
      include("verification-logs", root / "logs" / name)
    include("boundary-coverage", root / "BC_BOUNDARY_SOURCE_COVERAGE.json")
    include("boundary-coverage", root / "IK_BOUNDARY_TRAIN_SOURCE_RANKING.json")
    historic = args.d6 / "post-training/e3-diagnostic/D6-000256"
    include(
      "historical-waist2-trace",
      historic / "0788_202612030637_3A9F5573_0_0/waveform.npz",
      reuse=True,
    )
    include(
      "winner",
      Path(
        read(args.reports / "BEST_MODEL_SELECTION.json")["winner_checkpoint"]["path"]
      ),
    )
    bc = read(args.prior / "bc/manifest.json")
    final_state = read(root / "LIVE_STATE.json")
    if final_state["phase"] != "rounds_finished" or final_state["test_episodes"]:
      raise ValueError(
        "Final archive requires completed research and a sealed Test set"
      )
    for name in ("LIVE_STATE.json", "CURRENT_BEST.json"):
      include("round-closure", root / name)
    used_bc = set()
    for entry in final_state["completed_rounds"]:
      round_root = root / entry["round"]
      recipe = read(round_root / "prepared/recipe.json")
      used_bc.update(recipe["bc_array_indexes"])
      d6_capture = args.d6 / "capture/manifest.json"
      for recording in read(Path(recipe["capture"]))["recordings"]:
        if Path(recording["capture_manifest"]) == d6_capture:
          for item in recording["files"].values():
            include(
              "historical-d6-capture",
              d6_capture.parent / item["path"],
              item["sha256"],
              reuse=True,
            )
    for index in sorted(used_bc):
      row = bc["episodes"][index]
      folder = Path(row["arrays"])
      inventory = folder / "index.json"
      include("bc-replay", inventory, row["array_index_sha256"], reuse=True)
      columns = read(inventory)["arrays"]
      for name in (*COLUMNS, "state_q", "target_origin_ns"):
        include("bc-replay", folder / f"{name}.npy", columns[name], reuse=True)
  else:
    raise ValueError(
      "Choose phase-a, original-j0, dependencies, a finished DAGR-NN round or final"
    )
  parts = [
    item
    for group, entries in groups.items()
    for item in pack.chunked(
      group,
      entries,
      max(PART_BYTES, max(Path(row["source"]).stat().st_size for row in entries)),
    )
  ]
  with ThreadPoolExecutor(max_workers=3) as pool:
    archives = list(
      pool.map(lambda item: pack.verify_or_write(out, *item, prefix=TAG), parts)
    )
  index = f"{kind}.capture.index.json" if args.capture_only else f"{kind}.index.json"
  write_json(out / index, {"parts": archives, "inherited": references})


def build_manifest(args):
  frozen = read(args.study / "FROZEN_STUDY.json")
  state = read(args.study / "LIVE_STATE.json")
  scopes = {
    "phase-a",
    "original-j0",
    "dependencies",
    "final",
    *(entry["round"].lower() for entry in state["completed_rounds"]),
  }
  if state["phase"] != "rounds_finished" or state["test_episodes"]:
    raise ValueError("Archive manifest requires a completed Validation-only study")
  files, assets = {}, {}
  for scope in sorted(scopes):
    path = args.out / f"{scope}.index.json"
    stage = read(path)
    for part in stage["parts"]:
      asset = part["asset"]
      asset["download_url"] = f"{URL}/download/{TAG}/{asset['name']}"
      assets[asset["name"]] = asset
      for row in part["files"]:
        row["storage"] |= {
          "archive_member": row["path"],
          "download_url": asset["download_url"],
        }
    for row in stage["inherited"] + [
      r for part in stage["parts"] for r in part["files"]
    ]:
      if row["path"] in files and files[row["path"]]["sha256"] != row["sha256"]:
        raise ValueError(f"Duplicate file paths with different content: {row['path']}")
      files.setdefault(row["path"], row)
  for path in regular_files(args.reports):
    if path.name == "ARTIFACT_MANIFEST.json":
      continue
    files[str(path)] = {
      "path": str(path),
      "bytes": path.stat().st_size,
      "sha256": digest(path),
      "purpose": role(path),
      "experiment_group": "technical-report",
      "storage": {"git": frozen["branch"]},
    }
  write_json(
    args.reports / "ARTIFACT_MANIFEST.json",
    {
      "schema_version": 1,
      "repository": "AUSIM-xbw/mjlab",
      "experiment_branch": frozen["branch"],
      "base_commit": frozen["base"],
      "release_tag": TAG,
      "release_url": f"{URL}/tag/{TAG}",
      "files": [files[name] for name in sorted(files)],
      "assets": [assets[name] for name in sorted(assets)],
      "file_count": len(files),
      "asset_count": len(assets),
      "original_mcap": "Remains with the source owner. Training/Validation stimuli, source fingerprints and replay evidence are indexed.",
      "test_episodes": 0,
    },
  )


def retry_http(operation, *args, **kwargs):
  for attempt in range(3):
    try:
      return operation(*args, **kwargs)
    except (URLError, TimeoutError):
      if attempt == 2:
        raise
      time.sleep(attempt + 1)
  raise AssertionError("Unreachable")


def verify_inherited(files):
  known = {}
  for row in files:
    storage = row["storage"]
    if "release_tag" in storage:
      known.setdefault(storage["release_tag"], {})[storage["asset"]] = storage
  for tag, assets in known.items():
    _, received = retry_http(assets_for, tag)
    for name, row in assets.items():
      verify_metadata(
        received[name],
        {
          "bytes": row["asset_bytes"],
          "sha256": row["asset_sha256"],
          "download_url": row["download_url"],
        },
      )
      status, payload = retry_http(
        remote_bytes, row["download_url"], byte_range="bytes=0-4095"
      )
      if status != 206 or len(payload) != min(4096, row["asset_bytes"]):
        raise ValueError(f"Inherited release asset is not readable: {name}")
  return sum(map(len, known.values()))


def verify(args):
  manifest_path = args.reports / "ARTIFACT_MANIFEST.json"
  manifest = read(manifest_path)
  release, uploaded = retry_http(assets_for, TAG)
  expected = {row["name"]: row for row in manifest["assets"]}
  expected[manifest_path.name] = {
    "name": manifest_path.name,
    "bytes": manifest_path.stat().st_size,
    "sha256": digest(manifest_path),
    "download_url": f"{URL}/download/{TAG}/{manifest_path.name}",
  }
  if expected.keys() != uploaded.keys():
    raise ValueError(f"Release asset set differs: {expected.keys() ^ uploaded.keys()}")
  inherited_count = verify_inherited(manifest["files"])
  winner_path = read(args.reports / "BEST_MODEL_SELECTION.json")["winner_checkpoint"][
    "path"
  ]
  winner = next(
    row for row in manifest["files"] if row["path"] == destination(Path(winner_path))
  )
  fully_download = {manifest_path.name, winner["storage"].get("asset")}

  def one(row):
    name, link = row["name"], row["download_url"]
    verify_metadata(uploaded[name], row)
    if name in fully_download or "-onnx" in name:
      checksum, length = hashlib.sha256(), 0
      with urlopen(
        Request(link, headers={"User-Agent": "mz2603-iterative-review"}), timeout=35
      ) as stream:
        while data := stream.read(1024 * 1024):
          length += len(data)
          checksum.update(data)
      if length != row["bytes"] or checksum.hexdigest() != row["sha256"]:
        raise ValueError(f"Remote content or digest differs for {name}")
    else:
      status, payload = remote_bytes(link, byte_range="bytes=0-4095")
      with (args.out / name).open("rb") as local:
        if status != 206 or payload != local.read(4096):
          raise ValueError(f"Remote content differs for {name}")
      length = len(payload)
    return {"name": name, "bytes_read": length, "server_sha256": row["sha256"]}

  with ThreadPoolExecutor(max_workers=5) as pool:
    verified = list(pool.map(lambda row: retry_http(one, row), expected.values()))
  write_json(
    args.out / "VERIFIED_RELEASE.json",
    {
      "release": release["html_url"],
      "release_api": API,
      "manifest_sha256": digest(manifest_path),
      "uploaded_assets": verified,
      "inherited_assets_read": inherited_count,
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("mode", choices=("bundle", "manifest", "verify"))
  for name in ("study", "prior", "d6", "out"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  parser.add_argument("--reports", type=Path, default=REPORTS)
  parser.add_argument("--scope")
  parser.add_argument("--capture-only", action="store_true")
  args = parser.parse_args()
  if args.capture_only and (
    args.mode != "bundle" or not (args.scope or "").lower().startswith("dagr-")
  ):
    parser.error("--capture-only requires a DAGR-NN bundle scope")
  {"bundle": bundle, "manifest": build_manifest, "verify": verify}[args.mode](args)


if __name__ == "__main__":
  main()
