"""Compare the new IK to the original A1 using identical archived feedback."""

import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from mz2603_mlp_collect import WIDTH, Parallel

from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_distillation.teacher import ik_diagnostics, teacher_files
from mjlab.tasks.mz2603_teleop.commands import checked, h50_root

root = Path(os.environ["Z"])
previous = Path(os.environ["H"]) / "mz2603_teacher_a1_20261214/validation68/A1"
old = json.load(open(previous / "recipe.json"))
r = next(r for r in old["rows"] if r["id"] == 790000)
pack = previous / "Teacher/790000.npz"
wave = np.load(checked(pack, json.load(open(pack.with_suffix(".json")))["sha256"]))
inputs = read_npz(checked(r["input"], r["input_sha256"]))
states = wave["body_state"]
n = r["samples"]
files = teacher_files(revision="A2")
checked(
  h50_root() / "lanes.so",
  json.loads((h50_root() / "freeze/abi.json").read_text())["library"],
)
with ExitStack() as stack:
  batch = Parallel(h50_root(), stack, [inputs], 1, files=files)
  batch.start(states[:1])
  y = np.empty((n, 1, WIDTH), np.float32)
  for i in range(n):
    batch.tick(states[i : i + 1], y[i])
    if batch.lanes[0].error:
      raise ValueError(batch.lanes[0].error)
  labels = batch.labels(0)
  assert batch.lanes[0].next == n
  np.testing.assert_array_equal(labels["ik_stamp"], wave["ik_stamp"])
  ev = labels["ik_result"]
  info = ik_diagnostics(labels, n)
  info.update(
    input_sha256=r["input_sha256"],
    feedback_path=str(pack),
    feedback_sha256=json.loads(pack.with_suffix(".json").read_text())["sha256"],
    old_no_solution=int((wave["ik_result"] == 3).sum()),
    at_60_695=int(ev[12139]),
    old_at_60_695=int(wave["ik_result"][12139]),
    no_solution_in_interval=int((ev[12139:12497] == 3).sum()),
    source=files.provenance["ik_source_commit"],
    type="fixed feedback, not independent physics",
  )
  print(json.dumps(info, indent=2))
  (root / "review/790000-fixed.json").write_text(json.dumps(info, indent=2) + "\n")
  np.savez_compressed(root / "review/790000-fixed.npz", teacher=y[:, 0], **labels)
