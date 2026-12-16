"""Paired sampling, supervision and per-update evidence for MZ2603 MLPs."""

import json
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from ...holdout import reject_validation
from ..timed.corpus import dump, read, sha
from .model import save
from .observer_build import check_feature_cache
from .packed import WIDTH, expand
from .response import LocalResponse, MotionResponse

NAMES = (
  "loss",
  "action",
  "ik",
  "elbow",
  "reference_q",
  "reference_v",
  "mask",
  "mae_rad_s2",
  "rmse_rad_s2",
  "supervised_axes",
  "ik_axes",
  "reference_nodes",
  "gradient_norm",
  "parameter_step",
)


def robust(diff, mask):
  delta = diff.square()
  return (((delta + 1).sqrt() - 1 + 0.04 * delta) * mask).sum() / mask.sum().clamp_min(
    1
  )


def supervised(pred, label, scale, weights):
  a, ik, ref = (t.float() for t in pred)
  m = label[:, 16:32]
  # Training-only targets. No reference, IK prediction or validity enters the policy.
  d = a - label[:, :16]
  action = robust(d, m)
  im = label[:, 52:68]
  loss_ik = robust(ik[:, :16] - label[:, 32:48], im)
  loss_elbow = robust(
    ik[:, 16:] - label[:, 48:52],
    torch.cat((im[:, 2:3], im[:, 2:3], im[:, 9:10], im[:, 9:10]), 1),
  )
  valid = label[:, 196:260]
  err = ref[:, :128] - label[:, 68:196]
  q = robust(err[:, :64], valid)
  v = robust(err[:, 64:], valid)
  probability = F.binary_cross_entropy_with_logits(ref[:, 128:], valid)
  loss = (
    weights["acceleration"] * action
    + weights["ik"] * loss_ik
    + weights["elbow"] * loss_elbow
    + weights["reference_q"] * q
    + weights["reference_v"] * v
    + weights["reference_mask"] * probability
  )
  physical = (d.detach() * scale) * m
  n = m.sum().clamp_min(1)
  metrics = torch.stack(
    (
      loss,
      action,
      loss_ik,
      loss_elbow,
      q,
      v,
      probability,
      physical.abs().sum() / n,
      (physical.square().sum() / n).sqrt(),
      m.sum(),
      im.sum(),
      valid.sum(),
    )
  )
  return loss, metrics.detach()


def verify(rows, root):
  train = {e["id"]: e["source_sha256"] for e in read(root / "freeze/sources.json")}
  seen = set()
  for e in rows:
    reject_validation(e)
    if (
      train.get(e["id"]) != e["source_sha256"]
      or e["id"] in seen
      or e.get("split", "train") != "train"
    ):
      raise ValueError("Non-Train, unknown or duplicate recording")
    seen.add(e["id"])


def ingest(rows, dim=512):
  check_feature_cache(rows)
  ends = np.cumsum([e["ticks"] for e in rows])
  data = torch.empty((int(ends[-1]), dim + 280), device="cuda", dtype=torch.float16)
  offset = 0
  for e in rows:
    reject_validation(e)
    if sha(e["file"]) != e["cache_sha256"]:
      raise ValueError("Cache changed after preprocessing")
    src = np.load(e["file"])
    if src.shape != (e["ticks"], 792):
      raise ValueError("Invalid input shape")
    arr = src if dim == 512 else np.column_stack((src[:, :dim], src[:, 512:]))
    data[offset : offset + len(src)].copy_(torch.from_numpy(arr))
    offset += len(src)
  print(
    "Loaded",
    len(rows),
    "recordings",
    len(data),
    "ticks",
    round(data.nbytes / 1e9, 2),
    "GB",
  )
  return data, ends


def eligible(data):
  # Clock masks on original samples, never erase guard episodes from reporting.
  return (data[:, -264:-248].amax(1) > 0) & (data[:, -3] == 0)


def schedule(num, maximum, warmup, minimum=0.08):
  step = np.arange(1, num + 1)
  progress = np.maximum(0, step - warmup) / max(num - warmup, 1)
  return (
    maximum
    * np.minimum(
      step / warmup, minimum + (1 - minimum) * 0.5 * (1 + np.cos(np.pi * progress))
    )
  ).astype(np.float32)


def optimizer(model, ratio):
  fast = [p for k, p in model.named_parameters() if not k.startswith("policy.spatial.")]
  lr = torch.tensor(1e-6, device="cuda")
  slow = lr * ratio
  opt = torch.optim.AdamW(
    [dict(params=fast, lr=lr), dict(params=model.policy.spatial.parameters(), lr=slow)],
    lr=lr,
    betas=(0.9, 0.99),
    weight_decay=0.01,
    capturable=True,
    fused=True,
  )
  return opt, lr, slow


def update(loss, model, opt, clip, shadow):
  opt.zero_grad(set_to_none=True)
  loss.backward()
  params = list(model.parameters())
  g = torch.nn.utils.clip_grad_norm_(params, clip, foreach=True)
  with torch.no_grad():
    torch._foreach_copy_(shadow, params)
    opt.step()
    torch._foreach_sub_(shadow, params)
    delta = torch.stack(torch._foreach_norm(shadow)).norm()
  return g, delta


def log_rows(stream, start, values, lrs, names=NAMES, **extra):
  if not np.isfinite(values).all():
    raise FloatingPointError("Nonfinite optimizer metrics")
  for j, v in enumerate(values):
    i = start + j
    entry = dict(
      step=i + 1,
      lr=float(lrs[i]),
      index_row=i,
      **extra,
      **dict(zip(names, v.tolist(), strict=True)),
    )
    stream.write(json.dumps(entry, allow_nan=False) + "\n")
  stream.flush()
  print(
    "step",
    start + len(values),
    "loss & components",
    np.round(values.mean(0), 5).tolist(),
    flush=True,
  )


@torch.no_grad()
def evaluate(model, scale, data, indices):
  result = []
  for keys in indices.split(4096):
    samples = data[keys].float()
    out = model.policy(samples[:, : model.policy.layout.dim])
    label = samples[:, -280:]
    mask = label[:, 16:32]
    delta = (out - label[:, :16]) * scale
    result.append(
      torch.stack(
        (mask.sum(0), (mask * delta.abs()).sum(0), (mask * delta.square()).sum(0))
      )
    )
  n, abs_sum, sq = torch.stack(result).sum(0).cpu().numpy()
  return dict(
    supervised=int(n.sum()),
    mae=float(abs_sum.sum() / n.sum()),
    rmse=float(np.sqrt(sq.sum() / n.sum())),
    per_axis=(abs_sum / n.clip(1)).tolist(),
  )


def clearance_loss(estimate, anchors, scale):
  """One-sided regularizer on the action residual along a redundant direction."""
  diff = (estimate - anchors[:, 384:400]) * scale
  dot = (diff * anchors[:, 400:416]).sum(1)
  return ((anchors[:, 416] - dot).relu() / 1.5).square().mean()


def train_bc(
  model,
  stats,
  data,
  indices,
  folder,
  config,
  *,
  check=None,
  save_steps=(),
  steady=None,
  clearance=None,
):
  params = config["optimizer"]
  steps, batch = indices.shape
  scale = torch.as_tensor(stats["a_scale"], device="cuda")
  ratio = params["spatial_lr_multiplier"]
  opt, lr, slow = optimizer(model, ratio)
  lrs = schedule(steps, params["lr"], params["warmup"])
  rates = torch.from_numpy(lrs).cuda()
  dim = model.policy.layout.dim
  key = torch.empty(batch, dtype=torch.int32, device="cuda")
  shadow = [torch.empty_like(p) for p in model.parameters()]
  source = torch.as_tensor(indices, device="cuda")
  hist = torch.empty(
    (
      steps,
      len(NAMES)
      + int(bool(config.get("response")))
      + int(steady is not None)
      + len(clearance or {}),
    ),
    device="cuda",
  )
  bits = 1 << torch.arange(8, dtype=torch.int32, device="cuda")
  packed = data.shape[1] == WIDTH
  response = (
    (MotionResponse if config.get("coherent") else LocalResponse)(
      stats, config["response"]
    )
    if config.get("response")
    else None
  )
  names = NAMES if response is None else NAMES[:-2] + ("response",) + NAMES[-2:]

  if steady is not None:
    anchors, picks = steady
    extra = torch.empty(picks.shape[1], dtype=torch.int32, device="cuda")
    names = names[:-2] + ("steady",) + names[-2:]

  penalties = {}
  for label, (rows, samples) in (clearance or {}).items():
    pick_buffer = torch.empty(samples.shape[1], dtype=torch.int32, device="cuda")
    penalties[label] = (rows, samples, pick_buffer)
    names = names[:-2] + (label,) + names[-2:]

  def compute():
    rows = data.index_select(0, key).float()
    if packed:
      rows = expand(rows, bits)
    inputs = rows[:, :dim]
    if response is not None:
      inputs, delta = response.augment(inputs)
    with torch.autocast("cuda", dtype=torch.bfloat16):
      out = model(inputs)
    loss, met = supervised(
      [a[:batch] for a in out], rows[:, -280:], scale, config["objective"]
    )
    if response is not None:
      penalty = response.loss(out[0], delta, rows[:, -280:])
      loss = loss + config["response"]["weight"] * penalty
      met = torch.cat((loss.detach()[None], met[1:], penalty.detach()[None]))
    if steady is not None:
      points = anchors.index_select(0, extra)
      with torch.autocast("cuda", dtype=torch.bfloat16):
        estimate = model.policy(points[:, :dim])
      error = (estimate.float() * scale - points[:, dim:]) / 0.6
      penalty = ((error.square() + 1).sqrt() - 1).mean()
      loss = loss + config["steady"]["weight"] * penalty
      met = torch.cat((loss.detach()[None], met[1:], penalty.detach()[None]))
    for label, (guard_rows, _, guard_key) in penalties.items():
      points = guard_rows.index_select(0, guard_key)
      with torch.autocast("cuda", dtype=torch.bfloat16):
        estimate = model.policy(points[:, :dim])
      penalty = clearance_loss(estimate.float(), points, scale)
      loss = loss + config[label]["weight"] * penalty
      met = torch.cat((loss.detach()[None], met[1:], penalty.detach()[None]))
    g, delta = update(loss, model, opt, params["clip"], shadow)
    return torch.cat((met, g[None], delta[None]))

  graph = torch.cuda.CUDAGraph()
  model.train()
  start = monotonic()
  at = 0
  output = {}
  dump(folder / "config.json", config)
  with (folder / "training_metrics.jsonl").open("x") as stream:
    for i in range(steps):
      lr.copy_(rates[i])
      slow.copy_(lr * ratio)
      key.copy_(source[i])
      if steady is not None:
        extra.copy_(picks[i])
      for _, guard_indices, guard_key in penalties.values():
        guard_key.copy_(guard_indices[i])
      if i < 6:
        values = compute()
      else:
        if i == 6:
          with torch.cuda.graph(graph):
            captured = compute()
        graph.replay()
        values = captured
      hist[i].copy_(values)
      step = i + 1
      if step % 512 == 0 or step in (64, steps) or step in save_steps:
        log_rows(stream, at, hist[at:step].cpu().numpy(), lrs, names=names, batch=batch)
        at = step
        print(folder.name, "elapsed", round(monotonic() - start, 2), "s")
      if step in save_steps or step == steps:
        step_count = int(next(iter(opt.state.values()))["step"].item())
        if step_count != step:
          raise RuntimeError(f"Optimizer count {step_count} != {step}")
        result = evaluate(model, scale, data, check) if check is not None else None
        name = f"step-{step:06d}.pt"
        save(folder / name, model, stats, opt, step, config=config)
        output[str(step)] = dict(
          path=name,
          sha256=sha(folder / name),
          calibration=result,
          elapsed=monotonic() - start,
        )
        dump(folder / "checkpoints.json", output)
        print("checkpoint", step, (result or {}).get("mae"))
  dump(
    folder / "result.json",
    dict(
      config=sha(folder / "config.json"),
      checkpoints=output,
      updates=steps,
      sampled=int(indices.size),
      metrics=sha(folder / "training_metrics.jsonl"),
    ),
  )
