"""Package original R3 evidence, link frozen dependencies and verify the release."""

import argparse
import hashlib
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import mz2603_archive_joint_dagger as pack
from mz2603_archive_corrected_d6 import URL, assets_for, destination, verify_metadata
from mz2603_archive_iterative_dagger import PUBLISHED, regular_files, retry_http, role
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_dagger_diagnosis_archive import remote_bytes
from mz2603_prepare_corpus import write_json

from mjlab.tasks.mz2603_distillation.unified.joint_dagger_data import COLUMNS

TAG = "mz2603-no-ik-gate-20261212"
REPORTS = Path("reports/mz2603_no_ik_gate")
FULL = ("compatibility", "complete-fixed", "complete-new")
SCOPES = ("inputs", "baseline", "training", "screen", *FULL, "final")
PART_BYTES = 245_000_000


def inherited_assets():
  lookup = {}
  for file in (
    *PUBLISHED,
    Path("reports/mz2603_iterative_dagger/ARTIFACT_MANIFEST.json"),
  ):
    old = read(file)
    assets = {item["name"]: item for item in old["assets"]}
    for row in old["files"]:
      s = row["storage"]
      if s.get("asset") not in assets:
        continue
      name = s["asset"]
      tag = old["release_tag"]
      lookup[row["sha256"]] = {
        "asset": name,
        "archive_member": s.get("archive_member", row["path"]),
        "release_tag": tag,
        "asset_sha256": assets[name]["sha256"],
        "asset_bytes": assets[name]["bytes"],
        "download_url": f"{URL}/download/{tag}/{name}",
      }
  return lookup


def purpose(path):
  if "shadow" in path.parts:
    return "Per-decision diagnostic R2 replay, FK, joint excursions, geometry, elbow and reference errors"
  if "gradient" in path.parts:
    return "Matched raw observations, Teacher labels and R2/R3 gradient probes"
  if "scored" in path.parts:
    return "Independent endpoint, illegal intervals and health measures from raw physical waves"
  if path.name == "host_trace.npz":
    return "Recorded Train feedback with recurrent ONNX host and native command receipt"
  if path.name == "parity.npz":
    return "Batch-1 PyTorch and CPU ONNX Runtime parity vectors"
  if path.name == "ik.npz":
    return "Time-indexed native Teacher IK for independent comparison"
  if path.suffix == ".so":
    return "Frozen native simulation runtime library"
  if path.suffix in (".sh", ".py"):
    return "Reproduction, assessment or evidence processing code"
  return role(path)


def dependencies(args, add):
  study, prior, previous = args.study, args.prior, args.previous
  anchor = read(study / "FROZEN_STUDY.json")
  weights = read(study / "weights.json") | {"J0": anchor["j0"]}
  # The inherited physical asset verifier checks this historical anchor too.
  joint_audit = read(Path("reports/mz2603_unified_joint_dagger/TRAINING_AUDIT.json"))
  weights["B1"] = joint_audit["groups"]["B1"]["checkpoints"][-1]
  for rec in weights.values():
    add("historical-weights", Path(rec["path"]), rec["sha256"])
  for name, sha in anchor["physics_assets"].items():
    if name.endswith(".so"):
      add("native", Path(name), sha)
  for name, sha in anchor["teacher"]["sha256"].items():
    if name.endswith(".so"):
      add("native", Path(anchor["teacher_native"]) / name, sha)
  for row in anchor["fixed_validation"] + anchor["new_validation"]:
    add("validation-input", Path(row["input"]), row["sha256"])
  for folder in sorted((study / "shadow").iterdir()):
    if not folder.name.startswith(("baseline-", "r2-")):
      continue
    idx = read(folder / "index.json")
    source = Path(idx["source"])
    if source.is_relative_to(study):
      continue
    teacher = Path(idx["teacher_comparison"])
    for root in (teacher, source):
      add("old-metrics", root / "metrics.json")
    for e in read(source / "metrics.json")["episodes"]:
      num = str(int(e["input"].split("_")[0]))
      if num not in idx["rows"]:
        continue
      key = Path(e["input"]).stem
      add(
        "historical-waveforms",
        source / key / "waveform.npz",
        idx["rows"][num]["raw_sha256"],
      )
      for name in ("waveform.npz", "ik.npz"):
        add("teacher-waveforms", teacher / key / name)
  old = previous / "DAGR-02"
  for name in (
    "ROUND_PLAN.json",
    "round.yaml",
    "prepared/recipe.json",
    "prepared/sample-plan.npz",
    "stimuli/TRAIN_INPUTS.json",
    "capture/manifest.json",
  ):
    add("matched-train", old / name)
  for path in read(old / "stimuli/TRAIN_INPUTS.json"):
    assert path["split"] == "train"
    add("matched-train-inputs", Path(path["input"]), path["input_sha256"])
  for recording in read(old / "capture/manifest.json")["recordings"]:
    for key in ("student", "teacher"):
      f = recording["files"][key]
      add("gradient-source", old / "capture" / f["path"], f["sha256"])
  for name in (
    "recipe.json",
    "training-plan/manifest.json",
    "training-plan/draws.npz",
    "validation-inputs/selection.json",
    "post-training/e3-fixed/plan.json",
    "post-training/e3-fixed/D0/metrics.json",
    "sources/train_and_fixed_evaluation.json",
    "sources/new_frozen.json",
    "bc/manifest.json",
  ):
    add("frozen-indexes", prior / name)
  bc = read(prior / "bc/manifest.json")
  for k in ("frozen", "normalization", "packs"):
    add("frozen-indexes", Path(bc[k]), bc[k + "_sha256"])
  for i in read(old / "prepared/recipe.json")["bc_array_indexes"]:
    row = bc["episodes"][i]
    root = Path(row["arrays"])
    add("bc-replay", root / "index.json", row["array_index_sha256"])
    hashes = read(root / "index.json")["arrays"]
    for name in (*COLUMNS, "state_q", "target_origin_ns"):
      add("bc-replay", root / (name + ".npy"), hashes[name])


def bundle(args):
  out, study, scope = args.out, args.study, args.phase
  out.mkdir(exist_ok=True, parents=True)
  groups = defaultdict(list)
  known = {}
  refs = []
  published = inherited_assets() if scope == "inputs" else {}

  def add(group, path, sha=None):
    key = destination(path)
    if key in known:
      if sha and known[key] != sha:
        raise ValueError(f"Conflicting fingerprint at {key}")
      return
    value = digest(path)
    if sha and value != sha:
      raise ValueError(f"Evidence changed at {key}")
    known[key] = value
    if value in published:
      refs.append(
        {
          "path": key,
          "bytes": path.stat().st_size,
          "sha256": value,
          "purpose": purpose(path),
          "experiment_group": group,
          "storage": published[value],
        }
      )
    else:
      groups[group].append(pack.member(path, key, purpose(path), value))

  def tree(folder, group=None):
    if not (study / folder).is_dir():
      raise ValueError(f"Missing output {folder}")
    for file in regular_files(study / folder):
      add(group or folder, file)

  if scope == "inputs":
    dependencies(args, add)
  elif scope == "baseline":
    for group in ("zero-base", "zero-first", "zero-later", "zero-sentinel", "gradient"):
      tree(group)
    for directory in sorted((study / "shadow").iterdir()):
      if directory.name.startswith(("r2-", "zero-", "baseline-")):
        tree("shadow/" + directory.name, "shadow-historical")
  elif scope == "training":
    audit = read(study / "audit/TRAINING_AUDIT.json")
    weights = {Path(x["path"]): x["sha256"] for x in audit["checkpoints"].values()}
    if weights.keys() != set((study / "run").glob("*.pt")) or len(weights) != 4:
      raise ValueError("Expected exactly four verified D7 weights")
    tree("capture")
    tree("shadow/train", "shadow-train")
    for path in regular_files(study / "prepared"):
      add("replay" if "fixed-observation" in path.parts else "preflight", path)
    for path in regular_files(study / "run"):
      add(path.stem if path in weights else "optimizer", path, weights.get(path))
    tree("audit")
  elif scope in FULL:
    result = read(study / scope / "E3_SUMMARY.json")
    for name, item in result.items():
      traces = list((study / scope / name).glob("*/waveform.npz"))
      if len(traces) != item["expected"]:
        raise ValueError("Missing physical trace in release inventory")
    tree(scope)
  elif scope in ("screen", "final"):
    groups_for = ("early", "late") if scope == "screen" else FULL
    for group in groups_for:
      if scope == "screen":
        tree(group)
      for folder in sorted((study / "shadow").glob(group + "-*")):
        tree("shadow/" + folder.name, "shadow-" + group)
    if scope == "final":
      for folder in ("onnx", "scored", "logs"):
        tree(folder)
      for path in sorted(study.iterdir()):
        if path.is_file() and path.name != "stats.py":
          add("protocol", path)
  parts = [
    item
    for group, entries in groups.items()
    for item in pack.chunked(
      group,
      entries,
      max(PART_BYTES, max(Path(x["source"]).stat().st_size for x in entries)),
    )
  ]
  with ThreadPoolExecutor(max_workers=3) as pool:
    assets = list(
      pool.map(lambda args: pack.verify_or_write(out, *args, prefix=TAG), parts)
    )
  write_json(out / f"{scope}.index.json", {"parts": assets, "inherited": refs})
  print(
    scope,
    len(known),
    "files.",
    len(refs),
    "already published.",
    len(assets),
    "new bundles",
  )


def manifest(args):
  study, out = args.study, args.out
  anchor = read(study / "FROZEN_STUDY.json")
  files, assets = {}, {}
  for kind in SCOPES:
    index = read(out / f"{kind}.index.json")
    for part in index["parts"]:
      item = part["asset"]
      name = item["name"]
      assert name not in assets and digest(out / name) == item["sha256"]
      item["download_url"] = f"{URL}/download/{TAG}/{name}"
      assets[name] = item
      for row in part["files"]:
        row["storage"] |= {
          "archive_member": row["path"],
          "download_url": item["download_url"],
        }
    for row in index["inherited"] + [
      x for part in index["parts"] for x in part["files"]
    ]:
      assert row["path"] not in files
      files[row["path"]] = row
  for path in regular_files(study):
    if path.relative_to(study).parts[0] in ("debug", "release-parts", "stats.py"):
      continue
    if digest(path) != files[destination(path)]["sha256"]:
      raise ValueError(f"Local content changed after archive {path}")
  changed = subprocess.check_output(
    [
      "git",
      "diff",
      "--name-only",
      anchor["base"],
      "--",
      "src",
      "scripts",
      "tests",
      "configs",
      "docs",
    ],
    text=True,
  )
  untracked = subprocess.check_output(
    [
      "git",
      "ls-files",
      "--others",
      "--exclude-standard",
      "--",
      "src",
      "scripts",
      "tests",
      "configs",
      "docs",
    ],
    text=True,
  )
  source = {Path(x) for x in changed.splitlines() + untracked.splitlines()}
  source.update(
    Path(file).relative_to(Path.cwd())
    for file in anchor["physics_assets"]
    if not file.endswith(".so")
  )
  source.update(regular_files(REPORTS))
  source.add(Path("src/mjlab/asset_zoo/robots/mz2603/xmls/geometry.json"))
  for path in sorted(source):
    if path.name == "ARTIFACT_MANIFEST.json":
      continue
    files[str(path)] = {
      "path": str(path),
      "bytes": path.stat().st_size,
      "sha256": digest(path),
      "purpose": purpose(path),
      "experiment_group": "research-git",
      "storage": {"git": anchor["branch"]},
    }
  write_json(
    REPORTS / "ARTIFACT_MANIFEST.json",
    {
      "schema_version": 1,
      "repository": "AUSIM-xbw/mjlab",
      "experiment_branch": anchor["branch"],
      "base_commit": anchor["base"],
      "release_tag": TAG,
      "release_url": f"{URL}/tag/{TAG}",
      "file_count": len(files),
      "asset_count": len(assets),
      "files": [files[name] for name in sorted(files)],
      "assets": [assets[name] for name in sorted(assets)],
      "scope": "Includes all new raw evidence. Inherited files are matched by SHA-256 and have explicit archive members and download URLs. Source-owner MCAP files are excluded. The manifest itself is verified separately.",
      "test_episodes": 0,
    },
  )


def verify_old(args):
  sources = read(args.out / "inputs.index.json")["inherited"]
  objects = {r["storage"]["asset"]: r["storage"] for r in sources}
  by_tag = {}
  for tag in sorted({s["release_tag"] for s in objects.values()}):
    _, by_tag[tag] = retry_http(assets_for, tag)

  def check(row):
    name, link = row["asset"], row["download_url"]
    verify_metadata(
      by_tag[row["release_tag"]][name],
      {
        "bytes": row["asset_bytes"],
        "sha256": row["asset_sha256"],
        "download_url": link,
      },
    )
    status, data = retry_http(remote_bytes, link, byte_range="bytes=0-4095")
    if status != 206 or len(data) != min(4096, row["asset_bytes"]):
      raise ValueError(f"Unreadable frozen bundle: {name}")
    return {"name": name, "server_sha256": row["asset_sha256"], "read": len(data)}

  with ThreadPoolExecutor(max_workers=5) as workers:
    result = list(workers.map(check, objects.values()))
  print(len(result), "existing bundles covering", len(sources), "inherited files")
  write_json(
    args.out / "VERIFIED_INPUTS.json", {"assets": result, "inherited": len(sources)}
  )


def verify(args):
  path = REPORTS / "ARTIFACT_MANIFEST.json"
  doc = read(path)
  release, uploaded = retry_http(assets_for, TAG)
  expected = {row["name"]: row for row in doc["assets"]}
  expected[path.name] = {
    "name": path.name,
    "bytes": path.stat().st_size,
    "sha256": digest(path),
    "download_url": f"{URL}/download/{TAG}/{path.name}",
  }
  if expected.keys() != uploaded.keys():
    raise ValueError(f"Release assets differ: {expected.keys() ^ uploaded.keys()}")

  def check(item):
    name, link = item["name"], item["download_url"]
    verify_metadata(uploaded[name], item)
    if name == path.name or "-onnx" in name or "-step-" in name:
      size, sha = 0, hashlib.sha256()
      with urlopen(
        Request(link, headers={"User-Agent": "mz2603-validation-review"}), timeout=60
      ) as stream:
        while block := stream.read(1 << 20):
          size += len(block)
          sha.update(block)
      if size != item["bytes"] or sha.hexdigest() != item["sha256"]:
        raise ValueError(f"Download mismatch for {name}")
    else:
      status, value = remote_bytes(link, byte_range="bytes=0-4095")
      with (args.out / name).open("rb") as src:
        if status != 206 or value != src.read(4096):
          raise ValueError(f"Remote bytes differ for {name}")
      size = len(value)
    return {"name": name, "server_sha256": item["sha256"], "bytes_read": size}

  with ThreadPoolExecutor(max_workers=5) as pool:
    result = list(pool.map(lambda item: retry_http(check, item), expected.values()))
  old = read(args.out / "VERIFIED_INPUTS.json")
  assert (
    len([r for r in doc["files"] if "release_tag" in r["storage"]]) == old["inherited"]
  )
  write_json(
    args.out / "VERIFIED_RELEASE.json",
    {
      "assets": result,
      "release": release["html_url"],
      "manifest_sha256": digest(path),
      "inherited_assets": len(old["assets"]),
    },
  )
  print(release["html_url"], len(result), "new assets verified")


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("phase", choices=[*SCOPES, "manifest", "verify-old", "verify"])
  p.add_argument("--study", type=Path, required=True)
  p.add_argument(
    "--prior", type=Path, default=Path("/data/mz2603_unified_joint_dagger_20261210")
  )
  p.add_argument(
    "--previous",
    type=Path,
    default=Path("/data/mz2603_unified_dagger_iterative_20261211"),
  )
  args = p.parse_args()
  args.out = args.study / "release-parts"
  {"manifest": manifest, "verify-old": verify_old, "verify": verify}.get(
    args.phase, bundle
  )(args)
