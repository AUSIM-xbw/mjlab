"""Reproducible Train batches and local losses for the 200 Hz timed policy."""

import json
from pathlib import Path

import numpy as np
import torch

from .corpus import COLUMNS as S
from .corpus import dump, offset, read, sha
from .model import save


class Sources:
  def __init__(self, study, device="cuda", fixed_count=144):
    fixed = read(study / "cache/fixed/manifest.json")[:fixed_count]
    business = read(study / "cache/new/manifest.json")
    self.rows = fixed + business
    self.split = len(fixed)
    info = read(Path(read(study / "protocol.json")["phase0"]) / "inputs.json")
    held = {r["source_sha256"] for rows in info["cohorts"].values() for r in rows}
    seen = set()
    sizes = np.array([r["ticks"] for r in self.rows])
    ends = sizes.cumsum()
    self.starts = ends - sizes
    self.size = sizes
    self.data = torch.empty((int(ends[-1]), offset), device=device)
    for i, row in enumerate(self.rows):
      if row["source_sha256"] in seen | held or row["split"] != "train":
        raise ValueError("Training split or identity violation")
      seen.add(row["source_sha256"])
      if sha(row["file"]) != row["sha256"]:
        raise ValueError("Invalid cached episode")
      data = np.load(row["file"])
      self.data[self.starts[i] : ends[i]].copy_(torch.from_numpy(data))
    self.first = int(ends[self.split - 1])
    print(
      "Loaded Train",
      self.first,
      len(self.data) - self.first,
      len(self.rows),
      flush=True,
    )

  def draw(self, rng, n, sequence=1):
    # Keep contiguous training windows inside an episode, reserve one prior
    # sample for the causal reference seed. Never concatenate independent IDs.
    item = np.where(
      rng.random(n) < 0.40,
      rng.integers(self.split, len(self.rows), n),
      rng.integers(0, self.split, n),
    )
    index = self.starts[item] + rng.integers(1, self.size[item] - sequence + 1)
    return index


def unpack(rows):
  return {k: rows[..., v] for k, v in S.items()}


def prior_plan(prev, reset):
  q = prev["ref"].reshape(-1, 4, 16)[:, 1:]
  v = prev["vel"].reshape(-1, 4, 16)[:, 1:]
  valid = prev["valid"].reshape(-1, 4, 16)[:, 1:].amin(2, keepdim=True)
  start = torch.cat((q, v, valid), 2) * (1 - reset[:, :, None])
  return torch.cat((start, torch.zeros_like(start[:, :2])), dim=1)


def robust(error, mask, scale=1.0):
  delta = error / scale
  return (((1 + delta.square()).sqrt() - 1) * mask).sum() / mask.sum().clamp_min(1)


def k_loss(model, batch):
  x = batch["obs"]
  ik, elbow, _ = model.kinematics(x)
  error = ik - batch["ik"]
  mask = batch["ik_mask"]
  left = mask[:, 2:3]
  right = mask[:, 9:10]
  sided = torch.cat((left, right), 1)
  e = robust(elbow - batch["elbow"], sided.repeat_interleave(2, 1), 0.03)
  k = robust(error, mask, model.step_scale)
  v = robust(
    error,
    mask * (1 - x[:, 481:482]),
    model.step_scale * (x[:, 479:480] / 0.005).clamp(1, 4),
  )
  return dict(ik=k, increment=v, elbow=e)


def ref_loss(model, batch, previous):
  obs = batch["obs"]
  out = model.after_ik(
    obs, batch["clock"], previous, batch["ik"], batch["elbow"], batch["admit"]
  )
  valid = batch["valid"].reshape(-1, 4, 16)
  q = batch["ref"].reshape_as(valid)
  v = batch["vel"].reshape_as(valid)
  weight = valid * torch.tensor([0.2, 1, 1, 1], device=q.device)[None, :, None]
  prob = out.probability
  return dict(
    position=robust(out.q_ref - q, valid, 0.01),
    velocity=robust(out.v_ref - v, weight, 0.20),
    action=robust(out.acceleration - batch["a"], batch["a_mask"], 2.5),
    validity=(prob - valid).square().mean(),
    boundary=robust(
      out.v_ref[:, 0] - previous[:, 0, 16:32], valid[:, 0] * previous[:, 0, 32:33], 0.15
    ),
  )


def fit(
  model,
  source,
  stage,
  tag,
  study,
  updates,
  batch,
  lr,
  seed,
  parent,
  window=1,
  visitor=None,
  weight=1.0,
):
  out = study / "training" / tag
  out.mkdir(parents=True, exist_ok=False)
  (study / "models").mkdir(exist_ok=True)
  model.requires_grad_(False)
  model.train()
  rates = {
    "ref": {"refinement": 1.0},
    "ik": {"delta": 1.0},
    "joint": {"delta": 0.6, "refinement": 1.0},
    "rollout": {"delta": 0.4, "refinement": 1.0, "base.control": 0.025},
    "dagger": {"delta": 0.4, "refinement": 1.0, "base.control": 0.025},
  }
  if model.axis is not None and stage in ("rollout", "dagger"):
    rates[stage]["axis.net"] = 0.08
    if model.config.direct_response:
      rates[stage].pop("base.control")
  groups = []
  for key, mult in rates[stage].items():
    module = model.get_submodule(key)
    module.requires_grad_(True)
    groups.append(dict(params=list(module.parameters()), lr=lr * mult, name=key))
  trainable = [p for p in model.parameters() if p.requires_grad]
  optim = torch.optim.AdamW(groups, weight_decay=1e-4, fused=True)
  schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, updates)
  rng = np.random.default_rng(seed)
  samples = np.stack([source.draw(rng, batch, window) for _ in range(updates)])
  np.save(out / "sample_starts.npy", samples)
  rows = np.searchsorted(source.starts, samples, side="right") - 1
  exposure = np.bincount(rows.ravel(), minlength=len(source.rows))
  dump(
    out / "config.json",
    dict(
      stage=stage,
      model=vars(model.config),
      updates=updates,
      batch=batch,
      window=window,
      lr=lr,
      rates=rates[stage],
      seed=seed,
      weight=weight,
      parent=str(parent),
      parent_sha256=sha(parent),
      indices_sha=sha(out / "sample_starts.npy"),
      samples=[
        dict(**r, offset=int(start), draws=int(count))
        for r, start, count in zip(source.rows, source.starts, exposure, strict=True)
      ],
    ),
  )
  device = source.data.device
  ids = torch.as_tensor(samples, device=device)
  grad_parameters = [p for p in trainable]
  sequence_loss = None
  if stage in ("rollout", "joint", "dagger"):
    from .rollout import SequenceLoss

    sequence_loss = SequenceLoss(model).to(device)
  with (out / "training_metrics.jsonl").open("x") as stream:
    for step in range(updates):
      i = ids[step]
      prev = unpack(source.data[i - 1])
      if stage in ("ik", "ref"):
        x = unpack(source.data[i])
        if stage == "ref":
          losses = ref_loss(model, x, prior_plan(prev, x["reset"]))
          loss = (
            0.25 * losses["position"]
            + losses["velocity"]
            + 0.5 * losses["action"]
            + 0.3 * losses["validity"]
            + 0.1 * losses["boundary"]
          )
          count = x["valid"].sum()
        else:
          losses = k_loss(model, x)
          loss = losses["ik"] + 0.3 * losses["increment"] + 0.15 * losses["elbow"]
          count = x["ik_mask"].sum()
      else:
        if sequence_loss is None:
          raise RuntimeError("Need sequence executor")
        loss, losses, count = sequence_loss(source.data, i, window, prev, stage)
        if visitor is not None:
          extra, diagnostic = visitor(model, step)
          losses.update(diagnostic)
          loss = loss + extra * weight
      optim.zero_grad(set_to_none=True)
      loss.backward()
      norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
      before = [v.detach().clone() for v in grad_parameters]
      optim.step()
      delta = (
        torch.stack(
          [
            (a - p.detach()).square().sum()
            for a, p in zip(before, grad_parameters, strict=True)
          ]
        )
        .sum()
        .sqrt()
      )
      row = dict(loss=loss, supervised=count, norm=norm, update_l2=delta, **losses)
      vals = torch.stack([t.detach().float() for t in row.values()]).cpu().tolist()
      record = dict(
        update=step + 1,
        lr={g["name"]: g["lr"] for g in optim.param_groups},
        **dict(zip(row, vals, strict=True)),
      )
      stream.write(json.dumps(record, allow_nan=False) + "\n")
      if (step + 1) % 100 == 0 or step in (0, updates - 1):
        stream.flush()
        print(
          tag,
          step + 1,
          round(float(loss.detach().item()), 6),
          record["norm"],
          record["update_l2"],
          flush=True,
        )
      schedule.step()
      if step + 1 in {updates // 2, updates}:
        save(
          model,
          out / f"step-{step + 1:05d}.pt",
          stage=stage,
          updates=step + 1,
          optim=optim.state_dict(),
          schedule=schedule.state_dict(),
        )
  if visitor is not None:
    visitor.save(out)
  name = study / "models" / f"{tag}.pt"
  save(model.eval(), name, stage=stage, updates=updates, parent=sha(parent))
  dump(
    out / "result.json",
    dict(
      checkpoint=str(name),
      sha256=sha(name),
      last=record,
      count=len(samples) * batch,
      distinct=int(np.unique(samples).size),
    ),
  )
  return name
