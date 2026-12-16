"""Select challenging Train sources for label queries without reading Validation scores."""

import argparse
from pathlib import Path

import numpy as np

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import (
  COLUMNS,
  dump,
  read,
  sha,
)


def select(root):
  output = root / "stimuli/dagger.json"
  if output.exists():
    raise FileExistsError(output)
  selected = []
  for label, total in (("new", 8), ("fixed", 3)):
    candidates = []
    for row in read(root / "cache" / label / "manifest.json"):
      if row["split"] != "train" or sha(row["file"]) != row["sha256"]:
        raise ValueError(row["file"])
      if row["ticks"] > 7000:
        continue
      data = np.load(row["file"], mmap_mode="r")
      speed = np.abs(data[:, 322:338]).max(1)
      action = np.abs(data[:, COLUMNS["applied"]]).max(1)
      motion = float((speed > 1.25).mean() + (action > 30).mean())
      candidates.append(
        dict(
          id=row["id"],
          split="train",
          input=row["input"],
          sha256=row["input_sha256"],
          group=label,
          source_sha256=row["source_sha256"],
          ticks=row["ticks"],
          motion=motion,
        )
      )
    selected.extend(sorted(candidates, key=lambda x: -float(x["motion"]))[:total])
  dump(output, selected)


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("study", type=Path)
  select(p.parse_args().study.resolve())
