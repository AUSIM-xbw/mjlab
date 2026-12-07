"""Adapt only R8's downstream control modules under exact explicit IK/preview."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mz2603_root_cause_baseline import FIXED
from mz2603_root_cause_feedback import action_comparison
from torch.nn import functional as F

from mjlab.tasks.mz2603_distillation.oracle import OracleValues
from mjlab.tasks.mz2603_distillation.sequence_dataset import TraceEpisode, group_chunks
from mjlab.tasks.mz2603_distillation.training import load_policy

STAGE = Path("artifacts/mz2603_distillation/stage2")
SOURCE = STAGE / "training/round8/latest.pt"
MODULES = ("fusion", "control_encoder", "control_gru", "decoder")
SEED = 26040834
STEPS = 32
UPDATES = 120


def draw_groups(catalog):
  train = json.loads(catalog.read_text())
  generator = np.random.default_rng(SEED)
  bc = [r["id"] for r in train if r["origin"] == "bc" and r["end"] >= 1280]
  on_policy = [
    r["id"]
    for r in train
    if r["origin"] != "bc" and 100 <= r["start"] <= 768 and r["end"] >= 1280
  ]
  bc = generator.choice(bc, size=(3, 4), replace=False)
  dagger = generator.choice(on_policy, size=(3, 4), replace=False)
  for group in np.concatenate((bc, dagger), axis=-1):
    yield group.tolist(), [TraceEpisode(train[i]["path"]) for i in group]


def oracle_chunk(model, batch, state):
  rows = []
  for t in range(batch["control"].shape[1]):
    values = OracleValues.from_batch("B3", batch, t)
    result, state = values.forward(
      model,
      batch["control"][:, t],
      batch["events"][:, t],
      batch["stamps"][:, t],
      batch["arrivals"][:, t],
      batch["event_mask"][:, t],
      batch["decision"][:, t],
      state,
      batch["active"][:, t],
    )
    rows.append(result.acceleration)
  return torch.stack(rows, dim=1), state


def fit(catalog, out, device):
  model, src = load_policy(SOURCE, device)
  model.eval()  # Network uses no stochastic dropout, including in the adaptation.
  model.requires_grad_(False)
  for name in MODULES:
    getattr(model, name).requires_grad_(True)
  trainable = [p for p in model.parameters() if p.requires_grad]
  optimizer = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=0)
  logs, groups = [], []
  for ids, episodes in draw_groups(catalog):
    groups.append(ids)
    state = None
    for batch in group_chunks(episodes, STEPS, device):
      offset = batch["tick_offset"]
      if offset >= UPDATES // 3 * STEPS:
        break
      if state is None:
        state = model.initial_state(batch["control"][:, 0, 48:64])
      optimizer.zero_grad(set_to_none=True)
      a, state = oracle_chunk(model, batch, state)
      mask = batch["action_mask"]
      label = batch["action"]
      scale = model.normalizer.a_scale
      error = (a - label) / scale
      loss = F.huber_loss(error[mask], torch.zeros_like(error[mask]))
      if not loss.isfinite():
        raise RuntimeError("Nonfinite adaptation loss or empty action supervision")
      loss.backward()
      norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
      optimizer.step()
      logs.append(
        {
          "update": len(logs) + 1,
          "offset": offset,
          "loss": float(loss.detach()),
          "grad_norm": float(norm),
          "label_axes": int(mask.sum()),
          "dagger_label_axes": int(mask[4:].sum()),
        }
      )
      state = state.detach()
  if len(logs) != UPDATES:
    raise RuntimeError("Did not use the predeclared adaptation budget")
  frozen = [
    name
    for name, tensor in model.state_dict().items()
    if name.split(".", 1)[0] not in MODULES
    and not torch.equal(tensor, src["model"][name])
  ]
  if frozen:
    raise RuntimeError(f"Adaptation changed frozen weights: {frozen}")
  out.mkdir(exist_ok=True, parents=True)
  torch.save(
    {"config": src["config"], "model": model.state_dict()}, out / "diagnostic.pt"
  )
  (out / "training.json").write_text(
    json.dumps(
      {
        "seed": SEED,
        "mode": "B3",
        "updates": UPDATES,
        "bptt": STEPS,
        "optimized_modules": MODULES,
        "training_catalog_ids": groups,
        "steps": logs,
      },
      indent=2,
      allow_nan=False,
    )
    + "\n"
  )


def score_proposals(label, valid, proposals):
  return {
    role: action_comparison(a, label, valid)
    for role, a in zip(("R8", "B3", "F1"), proposals, strict=True)
  }


def score(root):
  # All three recurrent histories receive the same measured feedback and
  # actual B0 execution receipts throughout the recording.
  data = []
  by_recording = {}
  output = root / "control_adaptation"
  for i in FIXED:
    ep = TraceEpisode(root / "oracle/B0" / str(i))
    d = ep.read(0, ep.ticks, ("acceleration", "label_valid", "student_acceleration"))
    with np.load(root / "oracle/same_state/R8/B3" / f"{i}.npz") as baseline:
      with np.load(output / "same_state" / f"{i}.npz") as adapted:
        proposals = np.stack(
          (d["student_acceleration"], baseline["policy_a"], adapted["policy_a"])
        )
    result = d["acceleration"], d["label_valid"], proposals
    data.append(result)
    by_recording[str(i)] = score_proposals(*result)
  y, valid = (np.concatenate([r[k] for r in data]) for k in (0, 1))
  proposals = np.concatenate([r[2] for r in data], axis=1)
  (output / "same_state.json").write_text(
    json.dumps(
      {"pooled": score_proposals(y, valid, proposals), "recordings": by_recording},
      indent=2,
      allow_nan=False,
    )
    + "\n"
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=STAGE / "root_cause")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--score", action="store_true")
  args = parser.parse_args()
  torch.set_num_threads(1)
  torch.manual_seed(SEED)
  if args.score:
    score(args.root)
  else:
    fit(
      args.root / "training/catalog.json", args.root / "control_adaptation", args.device
    )


if __name__ == "__main__":
  main()
