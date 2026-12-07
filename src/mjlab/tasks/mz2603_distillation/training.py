"""Offline multi-task BC and differentiable command-space distillation."""

import json
import math
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from .differentiable_executor import DifferentiableExecutor
from .losses import DEFAULT_WEIGHTS, LossAccumulator, policy_tick, rollout_loss
from .policy import PolicyOutput, PolicyState, RecurrentPreviewPolicy
from .sequence_dataset import episode_groups, fit_normalizer, group_chunks


def make_policy(config):
  return RecurrentPreviewPolicy(**config["model"])


def checkpoint(
  path,
  model,
  optimizer,
  scheduler,
  config,
  epoch,
  updates,
  manifest,
  *,
  epoch_complete,
  cursor=None,
):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  payload = {
    "schema_version": 2,
    "cursor": cursor,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "config": config,
    "epoch": epoch,
    "updates": updates,
    "manifest": str(Path(manifest).resolve()),
    "epoch_complete": epoch_complete,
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
  windows = np.lib.stride_tricks.sliding_window_view(
    batch["rollout_mask"], steps, axis=1
  )
  valid = windows.all(axis=-1)
  starts = np.flatnonzero(valid.any(axis=0))
  if not len(starts):
    return None
  start = int(rng.choice(starts))
  return start, valid[:, start]


def train_chunk(
  model,
  executor,
  batch,
  state,
  optimizer,
  weights,
  steps,
  rng,
  gradient_clip,
  *,
  quadratic_action=False,
  measure_update=False,
):
  if "delayed_resets" in batch:
    # Pure left padding carries no history. Preserve the initial encoder's
    # gradient when a lane first becomes active inside a supervised segment.
    lanes, q0 = batch["delayed_resets"]
    initial = model.initial_state(q0).kinematic
    state.kinematic = state.kinematic.index_copy(
      0, torch.as_tensor(lanes, device=q0.device), initial
    )
  accumulator = LossAccumulator(quadratic_action=quadratic_action)
  selected = choose_rollout(batch, steps, rng) if weights["rollout"] else None
  seed = None
  optimizer.zero_grad(set_to_none=True)
  predictions = []
  for t in range(batch["control"].shape[1]):
    if selected is not None and t == selected[0]:
      seed = state.detach()
    out, state = policy_tick(model, batch, t, state)
    predictions.append(out)
  outputs = PolicyOutput(
    **{
      field: torch.stack([getattr(row, field) for row in predictions], dim=1)
      for field in PolicyOutput.__dataclass_fields__
    }
  )
  accumulator.supervised(outputs, batch, slice(None), model.normalizer)
  means = accumulator.means()
  if selected is not None and seed is not None:
    start, lanes = selected
    means["rollout"] = rollout_loss(model, executor, batch, seed, start, steps, lanes)
  loss = sum(weights[name] * value for name, value in means.items())
  loss.backward()
  grad = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
  if not torch.isfinite(grad):
    raise RuntimeError("Nonfinite training gradient")
  if measure_update:
    before = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
  optimizer.step()
  values = {name: float(value.detach()) for name, value in means.items()}
  values.update(total=float(loss.detach()), grad_norm=float(grad))
  if measure_update:
    with torch.no_grad():
      after = torch.nn.utils.parameters_to_vector(model.parameters())
      values["parameter_step_l2"] = float(torch.linalg.vector_norm(after - before))
  return state.detach(), values


def restore_state(saved, device):
  return PolicyState(
    *(saved[key].to(device) for key in ("kinematic", "control", "nodes")),
    *(
      saved[key].cpu().numpy()
      for key in ("stamps", "arrivals", "occupied", "last_arrival")
    ),
  )


def standard_batches(episodes, batch_size, steps, device, rng, *, skip=0):
  for group in episode_groups(episodes, batch_size, rng):
    count = (max(e.ticks for e in group) + steps - 1) // steps
    if skip >= count:
      skip -= count
      continue
    for offset, batch in enumerate(
      group_chunks(group, steps, device, start=skip * steps), skip
    ):
      yield "bc", offset == 0, batch
    skip = 0


class TrainingExposure:
  """Count unique and repeated supervised decision rows, by source and episode."""

  def __init__(self, saved=None):
    self.sources = {} if saved is None else saved

  def observe(self, stream, batch):
    stat = self.sources.setdefault(
      stream,
      {
        "updates": 0,
        "supervised_ticks": 0,
        "context_ticks": 0,
        "valid_action_axis_labels": 0,
        "ranges": {},
        "recordings": {},
      },
    )
    learning = batch["learning"]
    ticks = int(learning.sum())
    stat["context_ticks"] += int(batch["active"].sum()) - ticks
    stat["supervised_ticks"] += ticks
    stat["updates"] += int(ticks > 0)
    label_count = int(batch["action_mask"].sum().item()) if ticks else 0
    stat["valid_action_axis_labels"] += label_count
    for lane, name in enumerate(batch["episode_names"]):
      local = np.flatnonzero(learning[lane])
      if local.size:
        # A BC episode or a contiguous Student takeover interval is always
        # replayed from its start; repeated visits can extend the seen prefix.
        stat["recordings"][batch["recording_sources"][lane]] = True
        offset = (
          batch["episode_offsets"][lane]
          if "episode_offsets" in batch
          else batch["tick_offset"]
        )
        begin = offset + int(local[0])
        end = offset + int(local[-1]) + 1
        old = stat["ranges"].get(name)
        stat["ranges"][name] = (
          (begin, end) if old is None else (min(begin, old[0]), max(end, old[1]))
        )
    return ticks, label_count

  def summary(self):
    totals = {}
    for name, stat in self.sources.items():
      unique = sum(b - a for a, b in stat["ranges"].values())
      shown = stat["supervised_ticks"]
      totals[name] = {
        k: v for k, v in stat.items() if k not in ("ranges", "recordings")
      }
      totals[name].update(
        unique_episodes=len(stat["ranges"]),
        unique_recording_sessions=len(stat["recordings"]),
        unique_supervised_ticks=unique,
        repeated_fraction=(shown - unique) / max(1, shown),
      )
    return totals


def fit(
  config,
  episodes,
  manifest,
  output,
  device,
  controller_config,
  *,
  resume=None,
  stage="bc",
  epochs=None,
  max_updates=None,
  batches_fn=None,
  start_new_epoch=False,
):
  output = Path(output)
  output.mkdir(parents=True, exist_ok=True)
  settings = config["training"]
  sampling = {
    "batch_size": settings["batch_size"],
    "bptt_steps": settings["bptt_steps"],
    "seed": settings["seed"],
    "episodes": [(str(ep.directory.resolve()), ep.ticks) for ep in episodes],
  }
  seed = settings["seed"]
  torch.manual_seed(seed)
  model = make_policy(config).to(device)
  executor = DifferentiableExecutor(controller_config).to(device)
  optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=settings["learning_rate"],
    weight_decay=settings["weight_decay"],
  )
  warmup = settings["warmup_updates"]
  total = settings["schedule_updates"]

  def factor(step):
    if step < warmup:
      return max(1e-3, (step + 1) / max(warmup, 1))
    phase = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * phase))

  scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
  epoch0, updates = 0, 0
  cursor = None
  if resume is not None:
    payload = torch.load(resume, map_location=device, weights_only=True)
    model.load_state_dict(payload["model"])
    # Continue optimization at epoch boundaries, or restart the schedule for
    # a new curriculum/configuration while retaining the trained policy.
    same_run = Path(resume).resolve().parent == output.resolve() and not start_new_epoch
    if same_run or not settings.get("restart_optimizer", False):
      optimizer.load_state_dict(payload["optimizer"])
      if same_run or not settings.get("restart_schedule", False):
        scheduler.load_state_dict(payload["scheduler"])
      else:
        # Preserve Adam moments but start this round at its configured LR.
        for group, base_lr, lr in zip(
          optimizer.param_groups,
          scheduler.base_lrs,
          scheduler.get_last_lr(),
          strict=True,
        ):
          group["initial_lr"], group["lr"] = base_lr, lr
    epoch0 = payload["epoch"] + int(payload["epoch_complete"] or start_new_epoch)
    updates = payload["updates"]
    if not payload["epoch_complete"] and not start_new_epoch:
      cursor = payload.get("cursor")
      if cursor is None or "next_batch" not in cursor:
        raise ValueError(
          "Partial legacy checkpoint has no sequence cursor; use an epoch checkpoint"
        )
      if (
        cursor["stage"] != stage
        or payload["manifest"] != str(Path(manifest).resolve())
        or cursor["sampling"] != sampling
      ):
        raise ValueError(
          "Pass --start-new-epoch to change the curriculum or the training split"
        )
  else:
    fit_normalizer(model, episodes)
    checkpoint(
      output / "untrained.pt",
      model,
      optimizer,
      scheduler,
      config,
      -1,
      0,
      manifest,
      epoch_complete=True,
    )

  weights = DEFAULT_WEIGHTS | config["loss"][stage]
  steps = config["integration"]["steps"] if stage == "integration" else 0
  weights["rollout"] = weights["rollout"] if steps else 0.0
  epochs = settings["epochs"] if epochs is None else epochs
  if max_updates is not None and updates >= max_updates:
    raise ValueError("max-updates is an absolute optimizer-update budget")
  model.train()
  device = torch.device(device)
  if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats(device)
  started = time.monotonic()
  run_ticks = 0
  start_updates = updates
  save_every = settings.get("save_every_updates", 0)
  exposure = TrainingExposure(cursor.get("exposure") if cursor is not None else None)
  with (output / "training_metrics.jsonl").open("a") as log:
    for epoch in range(epoch0, epoch0 + epochs):
      data_rng = np.random.default_rng(seed + epoch)
      rollout_rng = np.random.default_rng(seed + epoch)
      states = {}
      skip = 0
      if cursor is not None:
        skip = cursor["next_batch"]
        rollout_rng.bit_generator.state = cursor["rng"]
        states = {
          key: restore_state(state, device) for key, state in cursor["states"].items()
        }
        cursor = None
      args = (
        episodes,
        settings["batch_size"],
        settings["bptt_steps"],
        device,
        data_rng,
      )
      if batches_fn is None:
        batches = standard_batches(*args, skip=skip)
      else:
        # The mixed sampler is deterministic from the epoch seed. Replaying its
        # iterator advances only the input cursor, never the policy or optimizer.
        batches = islice(batches_fn(*args), skip, None)
      for index, (stream, first, batch) in enumerate(batches, skip):
        state = (
          model.initial_state(batch.get("initial_q", batch["control"][:, 0, 48:64]))
          if first
          else states[stream]
        )
        batch_ticks, valid_labels = exposure.observe(stream, batch)
        if not batch_ticks:
          with torch.no_grad():
            for t in range(batch["control"].shape[1]):
              _, state = policy_tick(model, batch, t, state)
          states[stream] = state.detach()
          continue
        lr_used = optimizer.param_groups[0]["lr"]
        state, metrics = train_chunk(
          model,
          executor,
          batch,
          state,
          optimizer,
          weights,
          steps,
          rollout_rng,
          settings["gradient_clip"],
          quadratic_action=settings.get("quadratic_action", False),
          measure_update=settings.get("measure_parameter_step", False),
        )
        states[stream] = state
        scheduler.step()
        updates += 1
        run_ticks += batch_ticks
        elapsed = time.monotonic() - started
        row = dict(
          epoch=epoch,
          updates=updates,
          stage=stage,
          source=stream,
          batch_ticks=batch_ticks,
          valid_action_axis_labels=valid_labels,
          group_sha256=batch["group_sha256"],
          tick_offset=batch["tick_offset"],
          run_ticks=run_ticks,
          seconds=elapsed,
          ticks_per_second=run_ticks / elapsed,
          peak_gpu_mib=(
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else 0
          ),
          lr=optimizer.param_groups[0]["lr"],
          lr_used=lr_used,
          **metrics,
        )
        log.write(json.dumps(row) + "\n")
        log.flush()
        if updates % settings["log_every"] == 0:
          print(json.dumps(row), flush=True)
        finished = max_updates is not None and updates >= max_updates
        periodic = save_every and (updates - start_updates) % save_every == 0
        if finished or periodic:
          if finished and next(batches, None) is None:
            break
          saved_cursor = {
            "stage": stage,
            "sampling": sampling,
            "next_batch": index + 1,
            "rng": rollout_rng.bit_generator.state,
            "exposure": exposure.sources,
            "states": {
              key: {
                name: torch.as_tensor(v).detach().cpu()
                for name, v in vars(value).items()
              }
              for key, value in states.items()
            },
          }
          checkpoint(
            output / ("latest.pt" if finished else f"update_{updates:05d}.pt"),
            model,
            optimizer,
            scheduler,
            config,
            epoch,
            updates,
            manifest,
            epoch_complete=False,
            cursor=saved_cursor,
          )
          if finished:
            (output / "training_exposure.json").write_text(
              json.dumps(exposure.summary(), indent=2) + "\n"
            )
            return
      (output / "training_exposure.json").write_text(
        json.dumps(exposure.summary(), indent=2) + "\n"
      )
      checkpoint(
        output / "latest.pt",
        model,
        optimizer,
        scheduler,
        config,
        epoch,
        updates,
        manifest,
        epoch_complete=True,
      )
      checkpoint(
        output / f"epoch_{epoch:04d}.pt",
        model,
        optimizer,
        scheduler,
        config,
        epoch,
        updates,
        manifest,
        epoch_complete=True,
      )
      if max_updates is not None and updates >= max_updates:
        return
