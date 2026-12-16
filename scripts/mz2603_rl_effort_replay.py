"""Supplement missing Teacher motor feedback by recorded-command physics replay.

This never supplies any labels or trajectories to a trainable model. Keep the
original A0 state for all scores. Only trust feedback that reproduces that state.
"""

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mz2603_rl_phase0 import metadata, session

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop.commands import checked, h50_root, validation_rows
from mjlab.tasks.mz2603_teleop.vecenv import feedback


def run(reference, dest):
  dest.mkdir(exist_ok=False, parents=True)
  rows = validation_rows(h50_root(), legacy=True)
  assert read(reference / "recipe.json")["rows"] == rows
  plan = read(h50_root() / "freeze/protocol.json")
  a0 = {r["id"]: r["A0"] for g in plan["validation"].values() for r in g}
  n = len(rows)
  ticks = max(r["ticks"] for r in rows)
  commands = np.empty((ticks, 2 * n, 4, 16), np.float32)
  actual = np.empty((ticks + 1, 2 * n, 59), np.float32)
  motor = np.empty((ticks, 2 * n, 5), np.float32)
  sources = []
  for i, row in enumerate(rows):
    idx = row["id"]
    h = read(reference / "H50" / f"{idx}.json")
    a = a0[idx]
    length = row["ticks"]
    for j, src in [(i, a), (n + i, h)]:
      path = checked(src.get("path", src.get("pack")), src["sha256"])
      with np.load(path) as f:
        np.testing.assert_array_equal(
          f["body_state_ns"], np.arange(length + 1) * 5_000_000
        )
        if j == i:
          commands[:length, j, :3] = f["body_cmd"].transpose(0, 2, 1)
          commands[:length, j, 3] = f["applied_acceleration"]
        else:
          commands[:length, j] = f["receipt"]
        commands[length:, j] = commands[length - 1, j]
        sources.append((j, idx, length, path, src["sha256"]))
  with session(2 * n, rows * 2) as (env, runner, proof), torch.inference_mode():
    actual[0] = env.state
    targets = torch.as_tensor(commands, device=env.device)
    start = time.monotonic()
    for k, step in enumerate(targets):
      env.term.queue_batch(step)
      obs, _, term, trunc, _ = env.env.step(step[:, 3])
      actual[k + 1] = feedback(obs)
      motor[k] = env._waist_feedback()
      if torch.any(term | trunc):
        raise RuntimeError(f"Invalid replay at {k}")
      if (k + 1) % 2000 == 0:
        print(k + 1, round(time.monotonic() - start, 2))
  records: list[dict[str, Any]] = []
  for j, idx, length, path, digest in sources:
    state = actual[: length + 1, j]
    torque = motor[:length, j]
    assert np.isfinite(state).all() and np.isfinite(torque).all()
    with np.load(path) as f:
      delta = abs(state - f["body_state"])
      hdiff = None if j < n else float(abs(torque - f["waist_effort_nm"]).max())
    tag = "Teacher" if j < n else "H50"
    pack = dest / f"{tag}-{idx}.npz"
    np.savez(
      pack,
      waist_effort_nm=torque,
      body_state=state,
      body_state_ns=np.arange(length + 1) * 5_000_000,
    )
    records.append(
      dict(
        id=idx,
        ticks=length,
        tag=tag,
        source=str(path),
        source_sha256=digest,
        pack=str(pack),
        sha256=sha(pack),
        state_max=float(delta.max()),
        q_max=float(delta[:, :19].max()),
        v_max=float(delta[:, 19:38].max()),
        fk_max=float(delta[:, 38:].max()),
        torque_max=hdiff,
      )
    )
  summary = {
    tag: max(r["state_max"] for r in records if r["tag"] == tag)
    for tag in ("Teacher", "H50")
  }
  summary["h50_torque_max"] = max(r["torque_max"] for r in records if r["tag"] == "H50")
  print(summary)
  dump(
    dest / "receipt.json",
    dict(metadata(), summary=summary, records=records, proof=proof),
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("reference", type=Path)
  parser.add_argument("dest", type=Path)
  args = parser.parse_args()
  run(args.reference, args.dest)
