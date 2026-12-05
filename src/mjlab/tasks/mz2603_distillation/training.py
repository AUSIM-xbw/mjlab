"""Offline multi-task BC and differentiable command-space distillation."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from .differentiable_executor import DifferentiableExecutor
from .losses import DEFAULT_WEIGHTS, LossAccumulator, policy_tick, rollout_loss
from .policy import RecurrentPreviewPolicy
from .sequence_dataset import episode_groups, fit_normalizer, group_chunks


def make_policy(config):
  return RecurrentPreviewPolicy(**config["model"])


def checkpoint(path, model, optimizer, scheduler, config, epoch, updates, manifest,
               *, epoch_complete):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  payload = {
    "schema_version": 1, "model": model.state_dict(),
    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
    "config": config, "epoch": epoch, "updates": updates,
    "manifest": str(Path(manifest).resolve()), "epoch_complete": epoch_complete,
  }
  tmp = path.with_suffix(".tmp")
  torch.save(payload, tmp)
  tmp.replace(path)


def load_policy(path, device):
  payload = torch.load(path, map_location=device, weights_only=True)
  model = make_policy(payload["config"]).to(device)
  model.load_state_dict(payload["model"])
  return model, payload


def choose_rollout(batch, steps, rng):
  if steps <= 0 or steps > batch["rollout_mask"].shape[1]:
    return None
  windows = np.lib.stride_tricks.sliding_window_view(batch["rollout_mask"], steps, axis=1)
  valid = windows.all(axis=-1)
  starts = np.flatnonzero(valid.any(axis=0))
  if not len(starts):
    return None
  start = int(rng.choice(starts))
  return start, valid[:, start]


def train_chunk(model, executor, batch, state, optimizer, weights, steps, rng,
                gradient_clip):
  accumulator = LossAccumulator()
  selected = choose_rollout(batch, steps, rng) if weights["rollout"] else None
  seed = None
  optimizer.zero_grad(set_to_none=True)
  for t in range(batch["control"].shape[1]):
    if selected is not None and t == selected[0]:
      seed = state.detach()
    out, state = policy_tick(model, batch, t, state)
    accumulator.supervised(out, batch, t, model.normalizer)
  means = accumulator.means()
  if selected is not None and seed is not None:
    start, lanes = selected
    means["rollout"] = rollout_loss(model, executor, batch, seed, start, steps, lanes)
  loss = sum(weights[name] * value for name, value in means.items())
  loss.backward()
  grad = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
  if not torch.isfinite(grad):
    raise RuntimeError("Nonfinite training gradient")
  optimizer.step()
  values = {name: float(value.detach()) for name, value in means.items()}
  values.update(total=float(loss.detach()), grad_norm=float(grad))
  return state.detach(), values


def fit(config, episodes, manifest, output, device, controller_config, *,
        resume=None, stage="bc", epochs=None, max_updates=None):
  output = Path(output)
  output.mkdir(parents=True, exist_ok=True)
  settings = config["training"]
  seed = settings["seed"]
  torch.manual_seed(seed)
  model = make_policy(config).to(device)
  executor = DifferentiableExecutor(controller_config).to(device)
  optimizer = torch.optim.AdamW(
    model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
  )
  warmup = settings["warmup_updates"]
  total = settings["schedule_updates"]

  def factor(step):
    if step < warmup:
      return max(1e-3, (step + 1) / max(warmup, 1))
    phase = min(1.0, (step-warmup)/max(1, total-warmup))
    return 0.1 + 0.9*0.5*(1+math.cos(math.pi*phase))

  scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
  epoch0, updates = 0, 0
  if resume is not None:
    payload = torch.load(resume, map_location=device, weights_only=True)
    model.load_state_dict(payload["model"])
    # Continue optimization at epoch boundaries, or restart the schedule for
    # a new curriculum/configuration while retaining the trained policy.
    if not config["training"].get("restart_optimizer", False):
      optimizer.load_state_dict(payload["optimizer"])
      scheduler.load_state_dict(payload["scheduler"])
    epoch0 = payload["epoch"] + int(payload["epoch_complete"])
    updates = payload["updates"]
  else:
    fit_normalizer(model, episodes)

  weights = DEFAULT_WEIGHTS | config["loss"][stage]
  steps = config["integration"]["steps"] if stage == "integration" else 0
  weights["rollout"] = weights["rollout"] if steps else 0.0
  epochs = settings["epochs"] if epochs is None else epochs
  if max_updates is not None and updates >= max_updates:
    raise ValueError("max-updates is an absolute optimizer-update budget")
  model.train()
  with (output / "training_metrics.jsonl").open("a") as log:
    for epoch in range(epoch0, epoch0 + epochs):
      rng = np.random.default_rng(seed + epoch)
      for group in episode_groups(episodes, settings["batch_size"], rng):
        state = None
        for batch in group_chunks(group, settings["bptt_steps"], device):
          if state is None:
            state = model.initial_state(batch["control"][:, 0, 48:64])
          state, metrics = train_chunk(
            model, executor, batch, state, optimizer, weights, steps, rng,
            settings["gradient_clip"],
          )
          scheduler.step()
          updates += 1
          row = dict(epoch=epoch, updates=updates, stage=stage,
                     lr=optimizer.param_groups[0]["lr"], **metrics)
          log.write(json.dumps(row) + "\n")
          log.flush()
          if updates % settings["log_every"] == 0:
            print(json.dumps(row), flush=True)
          if max_updates is not None and updates >= max_updates:
            checkpoint(output / "latest.pt", model, optimizer, scheduler, config,
                       epoch, updates, manifest, epoch_complete=False)
            return
      checkpoint(output / "latest.pt", model, optimizer, scheduler, config,
                 epoch, updates, manifest, epoch_complete=True)
      checkpoint(output / f"epoch_{epoch:04d}.pt", model, optimizer, scheduler, config,
                 epoch, updates, manifest, epoch_complete=True)
