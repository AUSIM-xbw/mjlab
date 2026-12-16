"""Freeze the two Train inventories and create time-aware arrays after collection."""

import argparse
import random
from pathlib import Path

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import build, dump, read, sha


def freeze(study, phase, bc, visits):
  seed = 26031215
  info = read(phase / "inputs.json")
  model = info["model"]
  if (
    sha(model["path"]) != model["sha256"]
    or info["dt_ns"] != 5_000_000
    or info["test_episodes"]
  ):
    raise ValueError("Unexpected Phase 0 source")
  held = {r["source_sha256"] for c in info["cohorts"].values() for r in c}
  current = []
  for i in range(1, 4):
    file = visits / f"DAGR-{i:02d}" / "capture/manifest.json"
    for capture in read(file)["recordings"]:
      row = capture["source"]
      if row["id"] >= 100000 and row["source_duration_ns"] <= 41_000_000_000:
        if row["split"] != "train" or sha(row["input"]) != row["input_sha256"]:
          raise ValueError("Wrong event stream")
        current.append(
          {
            k: row[k]
            for k in (
              "id",
              "split",
              "source",
              "source_sha256",
              "input",
              "input_sha256",
              "source_duration_ns",
            )
          }
        )
  old = [
    {
      k: r[k]
      for k in ("id", "source_sha256", "source_input", "path", "sha256", "split")
    }
    for r in read(bc / "packs-train/manifest.json")["episodes"]
    if r["status"] == "accepted" and r["split"] == "train"
  ]
  random.Random(seed).shuffle(old)
  sources = {r["source_sha256"] for r in old + current}
  if (
    len(sources) != len(old) + len(current)
    or sources & held
    or (len(old), len(current)) != (975, 34)
  ):
    raise ValueError("Duplicate or unexpected identities")
  dest = study / "stimuli"
  if (study / "protocol.json").exists():
    raise FileExistsError(study)
  dest.mkdir(parents=True, exist_ok=False)
  dump(dest / "selection.json", current)
  dump(
    dest / "new-train.json",
    dict(episodes=current, data_contract="unified_teacher_200hz_v1"),
  )
  dump(dest / "fixed-train.json", old)
  dump(
    study / "protocol.json",
    dict(
      parent=model,
      phase0=str(phase),
      baseline=info["base"],
      experiment="Timed unified 200 Hz",
      test=0,
      tick_ns=5_000_000,
      playback_ns=25_000_000,
      horizon_ns=15_000_000,
      targets=dict(fixed_mm=23, new_mm=22, new_deg=2.6),
      report="original timestamps with all holds, brakes, hand-weighted, no fit",
      eval_sets={k: [r["id"] for r in v] for k, v in info["cohorts"].items()},
      seed=seed,
    ),
  )


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("study", type=Path)
  parser.add_argument("stage", choices=("freeze", "cache"))
  parser.add_argument("--phase", type=Path)
  parser.add_argument("--visits", type=Path)
  parser.add_argument("--bc", type=Path, required=True)
  args = parser.parse_args()
  root = args.study.resolve()
  if args.stage == "freeze":
    if not args.phase or not args.visits:
      parser.error("Specify --phase and --visits for freeze")
    freeze(root, args.phase.resolve(), args.bc.resolve(), args.visits.resolve())
  else:
    if (root / "cache").exists():
      raise FileExistsError(root / "cache")
    build(root, args.bc.resolve() / "packs-train", "fixed", 144, 4)
    build(root, root / "packs", "new", None, 3)


if __name__ == "__main__":
  main()
