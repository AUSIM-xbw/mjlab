"""Replay the frozen policy on recorded Train feedback, including each whole causal prefix."""

import argparse
from pathlib import Path

import numpy as np
import torch
from mz2603_root_cause_training import R8_SHA256, STAGE, STUDY, digest, read, write

from mjlab.tasks.mz2603_distillation.losses import policy_tick
from mjlab.tasks.mz2603_distillation.sequence_dataset import TraceEpisode, pack
from mjlab.tasks.mz2603_distillation.training import load_policy


def predict(policy, rows, device):
  policy.eval()
  traces = [TraceEpisode(r["path"]) for r in rows]
  result = [np.empty((r["end"] - r["start"], 16), np.float32) for r in rows]
  state = None
  with torch.inference_mode():
    for offset in range(0, max(ep.ticks for ep in traces), 128):
      chunks = [
        ep.chunk(offset, min(offset + 128, ep.ticks), context_only=True)
        if offset < ep.ticks
        else None
        for ep in traces
      ]
      batch = pack(chunks, device)
      if state is None:
        state = policy.initial_state(batch["control"][:, 0, 48:64])
      output = []
      for t in range(batch["control"].shape[1]):
        out, state = policy_tick(policy, batch, t, state)
        output.append(out.acceleration)
      values = torch.stack(output, dim=1).cpu().numpy()
      for i, r in enumerate(rows):
        start = max(offset, r["start"])
        end = min(offset + len(output), r["end"])
        if start < end:
          result[i][start - r["start"] : end - r["start"]] = values[
            i, start - offset : end - offset
          ]
  return result


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--study", type=Path, default=STUDY)
  ap.add_argument("--worker", type=int, default=0)
  ap.add_argument("--workers", type=int, default=1)
  ap.add_argument("--batch-size", type=int, default=48)
  ap.add_argument("--parity", action="store_true")
  a = ap.parse_args()
  torch.set_num_threads(1)
  data = read(a.study / "catalog.json")
  out = a.study / "r8_raw_action"
  out.mkdir(exist_ok=True)
  if a.parity:
    # R7 generated the round-eight on-policy traces, storing its raw proposal.
    cp = STAGE / "training/round7/latest.pt"
    model, _ = load_policy(cp, "cpu")
    rows = sorted(
      [r for r in data if r["origin"] == "8" and r["end"] - r["start"] >= 100],
      key=lambda r: r["end"],
    )[:4]
    predicted = predict(model, rows, "cpu")
    checks = []
    for r, arr in zip(rows, predicted, strict=True):
      path = Path(r["path"])
      parts = []
      for shard in sorted(path.glob("trace_*.npz")):
        with np.load(shard) as tr:
          parts.append(tr["student_acceleration"])
      expected = np.concatenate(parts)[r["start"] :]
      err = arr - expected
      assert np.isfinite(arr).all() and np.max(np.abs(err)) < 0.002, (
        r["id"],
        np.nanmax(np.abs(err)),
      )
      checks.append(
        {
          "window_id": r["id"],
          "ticks": len(arr),
          "max_absolute": float(np.max(abs(err))),
          "rms": float(np.mean(err.astype(float) ** 2) ** 0.5),
        }
      )
    write(
      out / "parity.json",
      {"actual_collecting_actor_sha256": digest(cp), "windows": checks},
    )
    return
  cp = STAGE / "training/round8/latest.pt"
  assert digest(cp) == R8_SHA256
  model, _ = load_policy(cp, "cpu")
  # Complete every window. A deterministic pilot covering every source is written
  # first so partial progress is distinguishable from the final full enumeration.
  rng = np.random.default_rng(5270925)
  groups = []
  others = []
  for origin in ["bc", *map(str, range(1, 9))]:
    subset = [r for r in data if r["origin"] == origin]
    ids = rng.permutation(len(subset))
    part = [subset[i] for i in ids[:24]]
    others.extend(subset[i] for i in ids[24:])
    groups.append(part)
  others.sort(key=lambda r: r["end"])
  groups.extend(
    others[k : k + a.batch_size] for k in range(0, len(others), a.batch_size)
  )
  for i, group in enumerate(groups):
    if i % a.workers != a.worker:
      continue
    if all((out / f"{r['id']:04}.npy").exists() for r in group):
      continue
    for r, action in zip(group, predict(model, group, "cpu"), strict=True):
      assert np.isfinite(action).all()
      path = out / f"{r['id']:04}.npy"
      tmp = path.with_suffix(".tmp")
      with tmp.open("wb") as f:
        np.save(f, action)
      tmp.replace(path)
    print(i, len(group), sum(r["end"] for r in group), flush=True)


if __name__ == "__main__":
  main()
