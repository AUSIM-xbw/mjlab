"""Train a two-parameter action residual on Train-only Student visits.

Use V8 reference predictions on recorded inputs. The command integration state
is recurrent and the exogenous sensor and reference observations remain fixed.
The auxiliary supervision compares commanded FK with the original timestamp
of each observed packet and is not an E3 metric.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep
from mjlab.tasks.mz2603_distillation.unified.timed.model import load, save
from mjlab.tasks.mz2603_distillation.unified.timed.response import MotionResidual
from mjlab.tasks.mz2603_distillation.unified.timed.training import robust
from mjlab.tasks.mz2603_distillation.unified.timed.visits import labels


@torch.no_grad()
def inputs(study, model, length):
  audit = read(study / "training/V8/visits.json")
  file = Path(audit["protocol"])
  if sha(file) != audit["protocol_sha"]:
    raise ValueError("Unverified DAgger evidence")
  rows = read(file)
  if rows["split"] != "train" or not rows["teacher_queries"]:
    raise ValueError("Expected Train queries")
  data = []
  starts = []
  identities = []
  offset = 0
  for episode, evidence in zip(rows["inputs"], audit["supervision"], strict=True):
    wave = file.parent / str(episode["id"]) / "waveform.npz"
    if episode["split"] != "train" or sha(wave) != evidence["sha256"]:
      raise ValueError("Wrong episode identity")
    with np.load(wave) as f:
      w = dict(f)
    sample, ticks, _ = labels(w)
    n = len(w["observation"])
    teacher = np.zeros((n, 32), np.float32)
    teacher[ticks] = sample[:, -32:]
    x = torch.as_tensor(w["observation"], device="cuda")
    out = model(x)
    packed = torch.cat(
      (
        x[:, 306:354],
        out.q_ref.flatten(1),
        out.v_ref.flatten(1),
        out.probability.flatten(1),
        x[:, 140:160],
        x[:, 503:504],
        torch.as_tensor(teacher, device=x.device),
      ),
      1,
    )
    data.append(packed)
    use = (
      np.all(w["tracking"], 1) & (out.ready[:, 0].cpu().numpy() > 0) & ~w["ik_reseed"]
    )
    allowed = np.lib.stride_tricks.sliding_window_view(use, length + 1).all(1)
    starts.append(offset + np.flatnonzero(allowed))
    identities.append(np.column_stack((np.full(n, episode["id"]), np.arange(n))))
    offset += n
  return torch.cat(data), np.concatenate(starts), np.vstack(identities)


def command_loss(model, integral, x):
  horizon = x.shape[1] - 1
  axis = model.axis
  q, v, a = x[:, 0, :48].double().split(16, 1)
  active = torch.ones_like(q[:, :1], dtype=torch.bool)
  history = []
  for j in range(horizon):
    ref = x[:, j, 48:240].reshape(-1, 3, 4, 16)
    obs = torch.cat((x.new_zeros((len(x), 306)), q.float(), v.float(), a.float()), 1)
    raw = axis(obs, ref[:, 0], ref[:, 1], ref[:, 2], model.base.v_max)
    y = model.motion(raw, ref[:, 1], ref[:, 2], axis.maximum)
    q1, v, a, ok = integral(q, v, y)
    active = active & ok.all(1, keepdim=True)
    age = x[:, j + 1, 260:261]
    sampled = q + (q1 - q) * (1 - age).clamp(0, 1)
    history.append((sampled.float(), y, (y - raw), active))
    q = q1
  command, action, correction, ok = [
    torch.stack(h, 1) for h in zip(*history, strict=True)
  ]
  pose = x[:, 1:, 240:258].reshape(-1, 2, 9)
  age = x[:, 1:, 260:261]
  use = ok & (age >= 0) & (age <= 1)
  valid = (x[:, 1:, 258:260] * use).reshape(-1, 2, 1)
  p, r = model.geometry(command.reshape(-1, 16))
  rot = r.transpose(-1, -2)[:, :, :2].flatten(-2)
  position = robust(p - pose[:, :, :3], valid.expand_as(p), 0.010)
  orientation = robust(rot - pose[:, :, 3:], valid.expand_as(rot), 0.020)
  mask = x[:, :-1, -16:] * ok
  teacher = robust(action - x[:, :-1, -32:-16], mask, 3.0)
  deviation = robust(correction, ok.expand_as(action), 1.0)
  objective = position + 0.4 * orientation + 0.05 * teacher + 0.25 * deviation
  return dict(
    loss=objective,
    command_pose=position,
    command_orientation=orientation,
    compatible_action=teacher,
    deviation=deviation,
    supervised=valid.sum(),
    label_axes=mask.sum(),
    invalid=(~ok).sum().float(),
  )


def train(study):
  torch.set_num_threads(2)
  seed = 26031218
  torch.manual_seed(seed)
  parent = study / "models/V8.pt"
  model = load(parent, "cuda")
  model.requires_grad_(False)
  integral = ConstrainedStep().cuda()
  length, batch, updates = 32, 384, 80
  dest = study / "training/C32"
  dest.mkdir()
  data, starts, identity = inputs(study, model, length)
  model.motion = MotionResidual().cuda()
  model.config = replace(model.config, motion=True)
  ids = np.random.default_rng(seed).choice(starts, (updates, batch))
  np.save(dest / "sample_id_tick.npy", identity[ids])
  dump(
    dest / "config.json",
    dict(
      parent=str(parent),
      parent_sha=sha(parent),
      seed=seed,
      updates=updates,
      window=length,
      batch=batch,
      lr=0.065,
      candidates=len(starts),
      distinct=int(np.unique(ids).size),
      visits=sha(study / "training/V8/visits.json"),
      indices=sha(dest / "sample_id_tick.npy"),
      parameters=vars(model.config),
    ),
  )
  gain = model.motion.gain
  opt = torch.optim.AdamW([gain], lr=0.065, weight_decay=0.0)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates)
  with (dest / "training_metrics.jsonl").open("x") as stream:
    for i, idx in enumerate(torch.as_tensor(ids, device="cuda")):
      rows = data[idx[:, None] + torch.arange(length + 1, device=data.device)]
      obj = command_loss(model, integral, rows)
      opt.zero_grad(set_to_none=True)
      obj["loss"].backward()
      norm = torch.nn.utils.clip_grad_norm_([gain], 1.0, error_if_nonfinite=True)
      before = gain.detach().clone()
      opt.step()
      with torch.no_grad():
        gain.clamp_(-1, 1)
      row = {k: v.item() for k, v in obj.items()}
      row.update(
        update=i + 1,
        lr=opt.param_groups[0]["lr"],
        norm=norm.item(),
        update_l2=torch.linalg.vector_norm(gain - before).item(),
        gain=gain.tolist(),
      )
      stream.write(json.dumps(row, allow_nan=False) + "\n")
      scheduler.step()
      if i in (0, updates // 2 - 1, updates - 1):
        print(row, flush=True)
        save(
          model,
          dest / f"step-{i + 1:05d}.pt",
          stage="motion",
          updates=i + 1,
          optim=opt.state_dict(),
          schedule=scheduler.state_dict(),
        )
  file = study / "models/C32.pt"
  save(model, file, stage="motion", updates=updates, parent=sha(parent))
  dump(dest / "result.json", dict(last=row, checkpoint=str(file), sha256=sha(file)))


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("study", type=Path)
  train(parser.parse_args().study.resolve())
