"""Increasing a label budget must preserve existing recordings and batch IDs."""

import json
import runpy
from argparse import Namespace
from pathlib import Path

import pytest

pytest.importorskip("rosbags")
PLANNER = runpy.run_path(
  str(Path(__file__).parents[1] / "scripts/mz2603_prepare_corpus.py")
)


def test_stage_extension_only_appends_new_recordings(tmp_path):
  sessions = [
    {
      "id": i,
      "split": ("train", "validation", "test")[i % 3],
      "sources": [f"source_{i}.mcap"],
      "status": "reused",
      "trace": "old_teacher_labels",
      "duration_ns": 1_000_000_000,
      "target_messages": 50,
    }
    for i in range(12)
  ]
  (tmp_path / "plan.json").write_text(json.dumps({"sessions": sessions}))
  opts = Namespace(
    plan=tmp_path,
    out=tmp_path / "stage",
    extend=False,
    seed=12,
    batch_size=2,
    train_hours=1 / 3600,
    validation_hours=1 / 3600,
    test_hours=1 / 3600,
  )
  PLANNER["select_stage"](opts)
  path = opts.out / "plan.json"
  previous = json.loads(path.read_text())
  opts.extend = True
  opts.train_hours = 3 / 3600
  PLANNER["select_stage"](opts)
  plan = json.loads(path.read_text())
  current = plan["batches"]
  assert current[: len(previous["batches"])] == previous["batches"]
  added = [i for batch in current[len(previous["batches"]) :] for i in batch]
  all_ids = [i for batch in current for i in batch]
  assert len(all_ids) == len(set(all_ids)) == 5
  assert len(added) == 2
  assert all(sessions[i]["split"] == "train" for i in added)
  assert all("trace" not in row for row in plan["sessions"])
