"""Robust supervised fit of the shared 1/2/3-interval action head."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, sha
from mjlab.tasks.mz2603_distillation.unified.timed.model import load, save
from mjlab.tasks.mz2603_distillation.unified.timed.response import (
  AxisResponse,
  response_features,
)
from mjlab.tasks.mz2603_distillation.unified.timed.training import Sources, unpack


def fields(rows):
  batch = unpack(rows)
  obs = batch["obs"]
  position = batch["ref"].view(-1, 4, 16)
  velocity = batch["vel"].view(-1, 4, 16)
  valid = batch["valid"].view(-1, 4, 16)
  target = batch["a"]
  mask = batch["a_mask"] > 0
  return obs, position, velocity, valid, target, mask


def robust_linear(model, data):
  axis = model.axis
  coeff = []
  for n in (1, 2, 3):
    X, Y = [], []
    for chunk in data.split(8192):
      obs, q, v, valid, a, mask = fields(chunk)
      mask &= (valid.sum(1) == n + 1) & (a.abs() < 0.98 * axis.maximum)
      mask &= obs[:, 322:338].abs() < 0.80 * model.base.v_max
      if n == 3:
        mask &= torch.arange(len(chunk), device=chunk.device)[:, None] % 17 == 0
      x = response_features(obs[:, 306:322], obs[:, 322:338], obs[:, 338:354], q, v)
      X.append(x[mask])
      Y.append(a[mask])
    x = torch.cat(X).double()
    y = torch.cat(Y).double()
    if len(y) < 50:
      raise ValueError("Insufficient examples for a response head")
    active = list(range(n)) + list(range(3, 3 + n)) + [6]
    x = x[:, active]
    w = torch.ones_like(y)
    for _ in range(6):
      wx = x.T * w
      coef = torch.linalg.solve(
        wx @ x + 1.0e-7 * torch.eye(len(active), device=x.device), wx @ y
      )
      residual = x @ coef - y
      w = 0.001 / residual.abs().clamp_min(0.001)
    full = torch.zeros(7, dtype=x.dtype, device=x.device)
    full[active] = coef
    axis.coefficients[n - 1].copy_(full)
    row = dict(
      horizon=n,
      ticks=len(y),
      values=full.tolist(),
      rmse=residual.square().mean().sqrt().item(),
    )
    print(row, flush=True)
    coeff.append(row)
  return coeff


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("study", type=Path)
  parser.add_argument("--name", default="shared")
  parser.add_argument("--parent", default="geometric")
  parser.add_argument("--updates", type=int, default=800)
  parser.add_argument("--mix", type=float, default=1.0)
  args = parser.parse_args()
  torch.set_num_threads(2)
  seed = 26031215
  torch.manual_seed(seed)
  root = args.study
  src = Sources(root)
  parent = root / "models" / (args.parent + ".pt")
  model = load(parent)
  model.requires_grad_(False)
  model.config = replace(model.config, response=args.mix)
  model.axis = AxisResponse()
  model.cuda()
  out = root / "training" / args.name
  out.mkdir(parents=True)
  n = args.updates
  batch = 2048
  rng = np.random.default_rng(seed)
  indices = np.stack([src.draw(rng, batch) for i in range(n)])
  np.save(out / "indices.npy", indices)
  with torch.no_grad():
    coeff = robust_linear(model, src.data)
  model.axis.coefficients.requires_grad_(False)
  dump(
    out / "config.json",
    dict(
      parent=str(parent),
      parent_sha=sha(parent),
      seed=seed,
      coefficients=coeff,
      sources=src.rows,
      updates=n,
      batch=batch,
      parameters=vars(model.config),
      lr=0.001,
      indices=sha(out / "indices.npy"),
    ),
  )
  opt = torch.optim.AdamW(
    model.axis.net.parameters(), lr=0.001, weight_decay=1.0e-4, fused=True
  )
  schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n)
  with (out / "training_metrics.jsonl").open("x") as stream:
    for i, index in enumerate(torch.as_tensor(indices, device="cuda")):
      obs, q, v, valid, a, mask = fields(src.data[index])
      pred = model.axis(obs, q, v, valid, model.base.v_max)
      diff = (pred - a) * mask
      loss = ((1 + (diff / 0.3).square()).sqrt() - 1).sum() / mask.sum()
      opt.zero_grad(set_to_none=True)
      loss.backward()
      params = list(model.axis.net.parameters())
      norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
      before = [t.detach().clone() for t in params]
      opt.step()
      delta = (
        torch.stack(
          [
            (a0 - b0.detach()).square().sum()
            for a0, b0 in zip(params, before, strict=True)
          ]
        )
        .sum()
        .sqrt()
      )
      rec = dict(
        update=i + 1,
        norm=norm.item(),
        loss=loss.item(),
        supervised=mask.sum().item(),
        lr=opt.param_groups[0]["lr"],
        update_l2=delta.item(),
        action_rmse=(diff.square().sum() / mask.sum()).sqrt().item(),
      )
      stream.write(json.dumps(rec, allow_nan=False) + "\n")
      schedule.step()
      if i in (0, n // 2, n - 1):
        print(rec, flush=True)
        save(
          model,
          out / f"step-{i + 1:05d}.pt",
          stage="axis_response",
          updates=i + 1,
          optim=opt.state_dict(),
          schedule=schedule.state_dict(),
        )
  dest = root / "models" / (args.name + ".pt")
  save(model, dest, stage="axis_response", updates=n, parent=sha(parent))
  dump(out / "result.json", dict(last=rec, checkpoint=str(dest), sha256=sha(dest)))


if __name__ == "__main__":
  main()
