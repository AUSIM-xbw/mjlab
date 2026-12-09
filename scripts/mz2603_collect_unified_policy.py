"""Freeze source sessions and produce independently executed 200 Hz demonstrations."""

import argparse
import fcntl
import hashlib
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml
from mz2603_collect import ASSET_URDF, SCENE, digest
from mz2603_prepare_corpus import write_json
from mz2603_resample_200hz import convert
from mz2603_teacher_acceptance import CONFIG, World, simulate, summarize

from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import NativeController
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dataset import (
  CONTRACT,
  DATA_CONTRACT,
  TEACHER_COMMIT,
  effective_bounds,
  fit_normalization,
  load_episode,
  pack_episode,
)
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.runtime import ObservationHistory

SPLITS = ("train", "validation", "test")


def tree_digest(path):
  if path.is_file():
    return digest(path)
  files = sorted(p for p in path.rglob("*") if p.is_file())
  if not files:
    raise ValueError(f"Missing source recording at {path}")
  content = [[str(p.relative_to(path)), digest(p)] for p in files]
  return hashlib.sha256(json.dumps(content).encode()).hexdigest()


def freeze(args):
  prior = json.loads(args.prior_split.read_text())
  plan = json.loads(args.prior_plan.read_text())
  sessions = {s["id"]: s for s in plan["sessions"]}
  records, seen = [], {}
  for split in SPLITS:
    for ident, trace in zip(prior["groups"][split], prior[split], strict=True):
      trace = Path(trace)
      if not trace.is_absolute():
        trace = args.prior_split.parent / trace
      source = Path(json.loads((trace / "meta.json").read_text())["source"])
      session = sessions[ident]
      if session["split"] != split:
        raise ValueError(f"Historically assigned session {ident} changed split")
      parts = []
      for piece in session["sources"]:
        raw = Path(piece)
        checksum = digest(raw)
        if checksum in seen:
          raise ValueError(f"Source recording appears in multiple frozen rows: {raw}")
        seen[checksum] = split
        parts.append({"path": str(raw), "sha256": checksum})
      records.append(
        {
          "id": ident,
          "split": split,
          "source": str(source),
          "source_sha256": tree_digest(source),
          "source_parts": parts,
          "source_duration_ns": session["duration_ns"],
        }
      )
  args.out.parent.mkdir(parents=True, exist_ok=True)
  if args.out.exists():
    raise FileExistsError(args.out)
  write_json(
    args.out,
    {
      "data_contract": DATA_CONTRACT,
      "policy_contract": CONTRACT,
      "source_membership": dict(Counter(row["split"] for row in records)),
      "prior_split_sha256": digest(args.prior_split),
      "prior_plan_sha256": digest(args.prior_plan),
      "episodes": records,
    },
  )


class RecordingTeacher(NativeController):
  """Capture ABI fields absent from the validation waveform's older schema."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.abi_frames = []

  def teacher_tick(self, decision_ns, *args, **kwargs):
    tick = super().teacher_tick(decision_ns, *args, **kwargs)
    self.abi_frames.append(
      (decision_ns, tick.start_ns.copy(), tick.period_ns.copy(), tick.command_valid)
    )
    return tick


def library_paths(native):
  return (
    native / "libmz2603_distillation_native.so",
    native / "libmz2603_acceleration_executor.so",
  )


def origins(native):
  return {
    "teacher_commit": TEACHER_COMMIT,
    "sha256": {
      p.name: digest(p)
      for p in (
        *library_paths(native),
        CONFIG / "analytic_ik_service_node.yaml",
        CONFIG / "controller.yaml",
        ASSET_URDF,
        SCENE,
        SCENE.with_name("geometry.json"),
      )
    },
  }


def frozen_rows(args):
  cohort = json.loads(args.frozen.read_text())
  if cohort.get("data_contract") != DATA_CONTRACT:
    raise ValueError("Expected a new-contract frozen source manifest")
  picked = [r for r in cohort["episodes"] if r["split"] == args.split]
  if args.ids:
    picked = [r for r in picked if r["id"] in args.ids]
    if {r["id"] for r in picked} != set(args.ids):
      raise ValueError("Requested ID is missing or belongs to another split")
  return sorted(picked, key=lambda r: (r["source_duration_ns"], r["id"]))


def prepare_input(record, out, input_dir):
  source = Path(record["source"])
  if tree_digest(source) != record["source_sha256"]:
    raise ValueError("Source hash changed after split freeze")
  target = input_dir / f"{record['id']:04d}_{source.stem}.npz"
  convert(source, target)
  return {
    **record,
    "input": str(target.relative_to(out)),
    "input_sha256": digest(target),
  }


def prepare(args):
  """Resample offline separately from the GPU simulation process."""
  out = args.out.resolve()
  input_dir = out / "inputs" / args.split
  input_dir.mkdir(parents=True)
  rows = []
  for record in frozen_rows(args):
    try:
      rows.append(prepare_input(record, out, input_dir))
    except (OSError, RuntimeError, ValueError) as error:
      rows.append(record | {"input_failure": str(error)})
    write_json(out / "selection.json", rows)
  print(
    f"{args.split}: prepared {sum('input' in row for row in rows)} of {len(rows)}",
    flush=True,
  )


def collect(args):
  picked = frozen_rows(args)
  prepared = (
    {r["id"]: r for r in json.loads((args.prepared / "selection.json").read_text())}
    if args.prepared
    else {}
  )
  out = args.out.resolve()
  out.mkdir(parents=True)
  input_dir = out / "inputs" / args.split
  input_dir.mkdir(parents=True)
  teacher_dir = out / "teacher" / args.split
  teacher_dir.mkdir(parents=True)
  ik_config, controller = (
    CONFIG / "analytic_ik_service_node.yaml",
    CONFIG / "controller.yaml",
  )
  params = yaml.safe_load(controller.read_text())["/**"]["ros__parameters"]
  native, exec_so = library_paths(args.native)
  provenance = origins(args.native)
  write_json(out / "provenance.json", provenance)
  rows = []
  summaries = []
  # Length buckets keep physics alive only as long as the longest active lane.
  for begin in range(0, len(picked), args.batch_size):
    with ExitStack() as stack:
      worlds = []
      recordings = []
      for record in picked[begin : begin + args.batch_size]:
        row = record.copy()
        rows.append(row)
        try:
          if args.prepared:
            cached = prepared.get(record["id"], {})
            if any(cached.get(key) != value for key, value in record.items()):
              raise ValueError("Prepared input does not match frozen source provenance")
            if "input_failure" in cached:
              raise ValueError(cached["input_failure"])
            target = (args.prepared / cached["input"]).resolve()
            if digest(target) != cached["input_sha256"]:
              raise ValueError("Prepared input changed before native collection")
            row.update(input=str(target), input_sha256=cached["input_sha256"])
          else:
            row.update(prepare_input(record, out, input_dir))
            target = out / row["input"]
          episode = read_episode(target)
          teacher = stack.enter_context(
            RecordingTeacher(
              native, ik_config, controller, ASSET_URDF, origin_ns=episode.origin_ns
            )
          )
          executor = stack.enter_context(
            NativeAccelerationExecutor(exec_so, controller, ASSET_URDF)
          )
          worlds.append(World(target, episode, teacher, executor))
          recordings.append(teacher)
        except (KeyError, OSError, RuntimeError, ValueError) as error:
          row["input_failure"] = str(error)
      if worlds:
        limits = simulate(
          stack, worlds, args.device, teacher_workers=args.teacher_workers
        )
        for world, recording in zip(worlds, recordings, strict=True):
          summary = summarize(world, teacher_dir, limits, params)
          summaries.append(summary)
          if world.rows:
            evidence = recording.abi_frames[: len(world.rows)]
            clocks, start, period, valid = zip(*evidence, strict=True)
            if not np.array_equal(clocks, [r["decision_ns"] for r in world.rows]):
              raise ValueError(
                "Recorded native ABI frames are not aligned to waveforms"
              )
            np.savez_compressed(
              teacher_dir / world.path.stem / "native_clock.npz",
              decision_ns=clocks,
              mpc_start_ns=start,
              mpc_period_ns=period,
              native_command_valid=valid,
            )
    write_json(out / "selection.json", rows)
    metrics = {**provenance, "simulated": summaries}
    if args.teacher_workers > 1:
      metrics["collection_runtime"] = {
        "batch_size": args.batch_size,
        "device": args.device,
        "teacher_workers": args.teacher_workers,
      }
    write_json(teacher_dir / "metrics.json", metrics)
    print(
      f"{args.split}: produced {len(summaries)} of {len(picked)} trajectories",
      flush=True,
    )
  if provenance != origins(args.native):
    raise RuntimeError("Teacher artifact changed during collection")


def published_rows(rows, metrics, frozen, split):
  """Join the collector's separately published selection and metrics snapshots."""
  members = [row for row in frozen["episodes"] if row["split"] == split]
  expected = {row["id"]: row for row in members}
  if (
    not expected
    or len(expected) != len(members)
    or len({row["source_sha256"] for row in members}) != len(members)
  ):
    raise ValueError(f"Expected unique frozen {split} source IDs and recordings")
  ready = {}
  seen = set()
  for row in rows:
    ident = row["id"]
    if (
      ident in seen
      or ident not in expected
      or any(row.get(key) != value for key, value in expected[ident].items())
    ):
      raise ValueError(f"Publication contains duplicate or unfrozen {split} ID {ident}")
    seen.add(ident)
    # Collector writes selection.json before metrics.json. The newest selection
    # can therefore expose rows whose raw data already exist but are not published.
    if "input_failure" in row:
      ready[ident] = row
      continue
    result = metrics.get(Path(row["input"]).name)
    if result is not None:
      if result["input_sha256"] != row["input_sha256"]:
        raise ValueError(f"Published Teacher input hash differs for {split} ID {ident}")
      ready[ident] = row
  return expected, ready


def write_pack(destination, fields, *, incremental):
  if not incremental:
    with destination.open("xb") as store:
      np.savez_compressed(store, **fields)
    return digest(destination)

  # A stopped process may have written a pack before publishing its manifest row.
  # Permit an identical replay, and leave conflicting evidence untouched.
  with NamedTemporaryFile(dir=destination.parent, delete=False) as store:
    path = Path(store.name)
    try:
      np.savez_compressed(store, **fields)
      store.flush()
      checksum = digest(path)
      if destination.exists():
        if digest(destination) != checksum:
          raise FileExistsError(
            f"Existing unpublished pack conflicts with {destination}"
          )
      else:
        path.replace(destination)
      return checksum
    finally:
      path.unlink(missing_ok=True)


def pack_row(row, result, *, args, out, base, selection_sha):
  split = row["split"]
  incremental = args.incremental_frozen is not None
  entry = {k: row[k] for k in ("id", "split", "source", "source_sha256")}
  if incremental:
    entry.update(
      selection_sha256=selection_sha,
      collection=str(args.teacher_dir.resolve()),
      input_sha256=row.get("input_sha256"),
    )
  angle = MeasuredArmAngles(args.arm_angle, CONFIG / "analytic_ik_service_node.yaml")
  try:
    if "input_failure" in row:
      raise ValueError(row["input_failure"])
    source = Path(row["input"])
    if not source.is_file():
      source = base / source
    if digest(source) != row["input_sha256"]:
      failure = "Resampled source has changed since collection"
      if incremental:
        raise RuntimeError(failure)
      raise ValueError(failure)
    episode = read_episode(source)
    if result is None:
      raise KeyError(source.name)
    if result["input_sha256"] != row["input_sha256"]:
      raise ValueError("Teacher output was executed on another resampled input")
    if result.get("failure") or result["ticks"] != result["expected_ticks"]:
      raise ValueError(f"Incomplete physical Teacher episode: {result.get('failure')}")
    raw = args.teacher_dir / split / source.stem
    with np.load(raw / "waveform.npz", allow_pickle=False) as traces:
      wave = dict(traces)
    extra = raw / "native_clock.npz"
    if incremental and not extra.is_file():
      raise FileNotFoundError(extra)
    if extra.is_file():
      with np.load(extra, allow_pickle=False) as traces:
        if not np.array_equal(traces["decision_ns"], wave["decision_ns"]):
          raise ValueError("Native clock sidecar does not match the waveform")
        wave.update(dict(traces))
    with np.load(raw / "ik.npz", allow_pickle=False) as traces:
      arrays, audit = pack_episode(
        episode, wave, dict(traces), ObservationHistory, angle
      )
    with np.load(source, allow_pickle=False) as stamps:
      audit.update(
        original_target_events=len(stamps["original_target_stamp_ns"]),
        original_valid_by_pose=stamps["original_target_valid"].sum(0).tolist(),
        replay_target_events=len(stamps["target_stamp_ns"]),
        replay_valid_by_pose=stamps["target_valid"].sum(0).tolist(),
      )
    if not all(audit["action_samples_per_axis"]):
      raise ValueError("Episode has no matched tracking labels for one or more axes")
    destination = out / split / (source.stem + ".npz")
    destination.parent.mkdir(exist_ok=True)
    if incremental:
      entry["raw_sha256"] = {
        filename: digest(raw / filename)
        for filename in ("waveform.npz", "ik.npz", "native_clock.npz")
      }
    checksum = write_pack(
      destination,
      arrays
      | dict(
        data_contract=DATA_CONTRACT,
        teacher_commit=TEACHER_COMMIT,
        joint_names=JOINT_NAMES,
        split=split,
        source_sha256=row["source_sha256"],
      ),
      incremental=incremental,
    )
    entry.update(
      status="accepted",
      path=str(destination.relative_to(out)),
      sha256=checksum,
      input_sha256=row["input_sha256"],
      audit=audit,
      source_input=str(source.resolve()),
      waveform=str(raw.resolve()),
      teacher_metrics=result,
    )
  except (KeyError, OSError, RuntimeError, ValueError) as error:
    # Published-evidence I/O and contract failures must be retried or fixed
    # explicitly. Do not make them permanent quality rejections.
    if incremental and not isinstance(error, ValueError):
      raise
    entry.update(status="rejected", error=str(error))
  finally:
    angle.close()
  return entry


def pack(args):
  out = args.out.resolve()
  if args.incremental_frozen is not None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".pack.lock").open("a") as lock:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
      pack_snapshot(args, out)
    return
  if not args.append:
    out.mkdir(parents=True, exist_ok=False)
  pack_snapshot(args, out)


def pack_snapshot(args, out):
  incremental = args.incremental_frozen is not None
  if incremental and not args.selection.exists():
    if args.finalize:
      raise ValueError("No selection published for the frozen cohort")
    print("No collection batch published yet", flush=True)
    return
  selection = args.selection.read_bytes()
  rows = json.loads(selection)
  base = args.selection.resolve().parent
  provenance = origins(args.native)
  metrics = {}
  for split in (args.split,) if args.split is not None else SPLITS:
    path = args.teacher_dir / split / "metrics.json"
    if not path.is_file():
      continue
    report = json.loads(path.read_text())
    recorded_hashes = report.get("sha256", {})
    if report.get("teacher_commit", TEACHER_COMMIT) != TEACHER_COMMIT or any(
      recorded_hashes.get(name) != checksum
      for name, checksum in provenance["sha256"].items()
      if name in recorded_hashes or name not in ("scene.xml", "geometry.json")
    ):
      raise ValueError(
        f"Teacher evidence has incompatible native/config hashes: {path}"
      )
    metrics.update((r["input"], r) for r in report["simulated"])
  selection_sha = hashlib.sha256(selection).hexdigest()
  manifest = {
    "data_contract": DATA_CONTRACT,
    "policy_contract": CONTRACT,
    "joint_names": JOINT_NAMES,
    "control_period_ns": TICKS_NS,
    "provenance": provenance | {"measured_arm_angles_sha256": digest(args.arm_angle)},
    "selection_sha256": selection_sha,
    "episodes": [],
  }
  expected_rows, ready = {}, {}
  if incremental:
    frozen = args.incremental_frozen.read_bytes()
    cohort = json.loads(frozen)
    if (
      cohort.get("data_contract") != DATA_CONTRACT
      or cohort.get("policy_contract") != CONTRACT
    ):
      raise ValueError("Expected a new-contract frozen source manifest")
    expected_rows, ready = published_rows(rows, metrics, cohort, args.split)
    rows = list(ready.values())
    manifest.update(
      frozen_sha256=hashlib.sha256(frozen).hexdigest(),
      frozen_split=args.split,
      expected_episodes=len(expected_rows),
      finalized=False,
    )
  if args.append or (incremental and (out / "manifest.json").is_file()):
    prior = json.loads((out / "manifest.json").read_text())
    ignore = {"episodes"}
    if incremental:
      ignore.update(("selection_sha256", "finalized"))
    expected = json.loads(
      json.dumps({k: v for k, v in manifest.items() if k not in ignore})
    )
    if any(prior.get(k) != v for k, v in expected.items()):
      raise ValueError("Existing packs came from different inputs or native artifacts")
    manifest["episodes"] = prior["episodes"]
    if incremental:
      for entry in prior["episodes"]:
        ident = entry["id"]
        if ident not in expected_rows or any(
          entry[k] != expected_rows[ident][k]
          for k in ("split", "source", "source_sha256")
        ):
          raise ValueError(f"Packed row {ident} differs from frozen source membership")
        if ident in ready and (
          entry.get("input_sha256") != ready[ident].get("input_sha256")
          or entry.get("collection") != str(args.teacher_dir.resolve())
        ):
          raise ValueError(
            f"Published source conflicts with previously packed ID {ident}"
          )
      if prior["finalized"] and not args.finalize:
        print("Frozen cohort is already finalized", flush=True)
        return
  done = {e["id"] for e in manifest["episodes"]}
  if len(done) != len(manifest["episodes"]):
    raise ValueError("Duplicate packed episode IDs")
  if args.finalize and set(expected_rows) != done | set(ready):
    missing = sorted(expected_rows.keys() - done - set(ready))
    raise ValueError(f"Frozen cohort still has unpublished IDs: {missing}")
  train = [
    out / e["path"]
    for e in manifest["episodes"]
    if e["split"] == "train" and e["status"] == "accepted"
  ]
  pending = [
    row
    for row in rows
    if row["id"] not in done
    and (args.split is None or row["split"] == args.split)
    and (row["split"] != "test" or args.include_test)
  ]
  with ExitStack() as stack:
    worker = partial(
      pack_row, args=args, out=out, base=base, selection_sha=selection_sha
    )
    run = partial(map, worker)
    count = min(args.pack_workers, len(pending))
    if count > 1:
      files = [
        (row["split"], Path(row["input"]).stem)
        for row in pending
        if "input_failure" not in row
      ]
      if len(set(files)) != len(files):
        raise ValueError("Multiple episodes have the same destination pack")
      pool = stack.enter_context(
        ProcessPoolExecutor(
          max_workers=count, mp_context=multiprocessing.get_context("spawn")
        )
      )
      run = partial(pool.map, worker)
      print(
        f"Packing {len(pending)} published episodes with {count} workers", flush=True
      )
    results = (metrics.get(Path(row.get("input", "")).name) for row in pending)
    # A single writer preserves source order and publishes complete rows atomically.
    for entry in run(pending, results):
      manifest["episodes"].append(entry)
      if entry["split"] == "train" and entry["status"] == "accepted":
        train.append(out / entry["path"])
      # Make completed episodes discoverable even when one pack fails.
      write_json(out / "manifest.json", manifest)
      print(
        f"{entry['split']}/{entry['id']}: {entry['status']} {entry.get('error', '')}",
        flush=True,
      )
  if args.finalize:
    for entry in manifest["episodes"]:
      if entry["status"] != "accepted":
        continue
      fingerprints = {
        out / entry["path"]: entry["sha256"],
        Path(entry["source_input"]): entry["input_sha256"],
      } | {
        Path(entry["waveform"]) / name: checksum
        for name, checksum in entry["raw_sha256"].items()
      }
      if any(digest(path) != checksum for path, checksum in fingerprints.items()):
        raise ValueError(f"Published evidence changed for episode {entry['id']}")
    if args.split == "train" and not train:
      raise ValueError("Finalized Train requires accepted episodes")
  if train and (not incremental or args.finalize):
    bounds = effective_bounds(
      CONFIG / "controller.yaml", CONFIG / "analytic_ik_service_node.yaml", ASSET_URDF
    )
    stats = fit_normalization((load_episode(path) for path in train), bounds)
    write_json(out / "normalization.json", {k: v.tolist() for k, v in stats.items()})
  if incremental:
    if provenance != origins(args.native):
      raise RuntimeError("Native/config artifacts changed during packing")
    if digest(args.incremental_frozen) != manifest["frozen_sha256"]:
      raise RuntimeError("Frozen source membership changed during packing")
    manifest["finalized"] = args.finalize
    if args.finalize and train:
      manifest["normalization_sha256"] = digest(out / "normalization.json")
  manifest["counts"] = dict(
    Counter(f"{e['split']}:{e['status']}" for e in manifest["episodes"])
  )
  manifest["train_action_ticks"] = sum(
    e.get("audit", {}).get("action_ticks", 0)
    for e in manifest["episodes"]
    if e["split"] == "train"
  )
  write_json(out / "manifest.json", manifest)


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  commands = cli.add_subparsers(dest="command", required=True)
  split = commands.add_parser("freeze")
  split.add_argument("--prior-split", type=Path, required=True)
  split.add_argument("--prior-plan", type=Path, required=True)
  split.add_argument("--out", type=Path, required=True)
  presample = commands.add_parser("prepare")
  generate = commands.add_parser("collect")
  for source_cmd in (presample, generate):
    source_cmd.add_argument("--frozen", type=Path, required=True)
    source_cmd.add_argument("--split", choices=SPLITS, required=True)
    source_cmd.add_argument("--ids", type=int, nargs="+")
    source_cmd.add_argument("--out", type=Path, required=True)
  generate.add_argument("--prepared", type=Path)
  generate.add_argument("--native", type=Path, required=True)
  generate.add_argument("--batch-size", type=int, default=8)
  generate.add_argument("--device", default="cuda:0")
  generate.add_argument(
    "--teacher-workers",
    type=int,
    default=1,
    help="CPU workers over independent native Teacher lanes before each physics step",
  )
  labels = commands.add_parser("pack")
  labels.add_argument("--selection", type=Path, required=True)
  labels.add_argument("--teacher-dir", type=Path, required=True)
  labels.add_argument("--native", type=Path, required=True)
  labels.add_argument("--arm-angle", type=Path, required=True)
  labels.add_argument("--out", type=Path, required=True)
  labels.add_argument("--include-test", action="store_true")
  labels.add_argument("--split", choices=SPLITS)
  labels.add_argument("--append", action="store_true")
  labels.add_argument(
    "--incremental-frozen",
    type=Path,
    help="Pack only published rows and resume against this immutable source manifest",
  )
  labels.add_argument(
    "--finalize",
    action="store_true",
    help="Require the entire incremental cohort, verify hashes and fit Train scales",
  )
  labels.add_argument(
    "--pack-workers",
    type=int,
    help="Independent CPU packers (default: 3 for incremental Train, 1 otherwise)",
  )
  args = cli.parse_args()
  if args.command == "collect":
    if args.batch_size < 1 or args.teacher_workers < 1:
      cli.error("--batch-size and --teacher-workers must be positive")
  if args.command == "pack":
    if args.pack_workers is None:
      args.pack_workers = 3 if args.incremental_frozen and args.split == "train" else 1
    if args.pack_workers < 1:
      cli.error("--pack-workers must be positive")
    if args.finalize and not args.incremental_frozen:
      cli.error("--finalize requires --incremental-frozen")
    if args.incremental_frozen and (
      not args.split or args.append or (args.split == "test" and not args.include_test)
    ):
      cli.error("Incremental packing needs --split and manages append itself")
  {"freeze": freeze, "prepare": prepare, "collect": collect, "pack": pack}[
    args.command
  ](args)


if __name__ == "__main__":
  main()
