"""Nominal-command curriculum with explicit receipt history and training-only FK."""

import argparse
import gc
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import yaml

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import load, save
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.packed import expand, load_compact
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.response import (
  LocalResponse,
  MotionResponse,
  estimate,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.rollout import (
  CommandLoss,
  WindowLoss,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.training import (
  NAMES,
  log_rows,
  optimizer,
  schedule,
  supervised,
  update,
  verify,
)
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha

FIELDS = (
  NAMES[:-2]
  + (
    "response",
    "command",
    "roll_action",
    "roll_v",
    "roll_q",
    "fk_pos",
    "fk_rotation",
    "valid_fraction",
    "q_mae",
    "v_mae",
  )
  + NAMES[-2:]
)


def windows(data, rows, h):
  valid = (
    (
      (data[:, 568:570] == 255).all(1)
      & (data[:, 564] == 0)
      & (data[:, 565] == 0)
      & (data[:, 70:118].abs().amax(1) < 12.0)
    )
    .cpu()
    .numpy()
  )
  ends = np.cumsum([e["ticks"] for e in rows])
  valid[ends[:-1]] = False
  prefix = np.r_[0, (~valid).cumsum()]
  return np.flatnonzero(prefix[h:] == prefix[:-h]).astype(np.int32)


def curriculum(
  h,
  net,
  opt,
  lr,
  slow,
  data,
  indices,
  folder,
  cfg,
  training,
  command,
  scale,
  stage,
  start,
):
  steps = indices.shape[0]
  fixed = cfg["anchor_batch"]
  n = indices.shape[1] - fixed
  pairs = (MotionResponse if cfg["bias"] else LocalResponse)(scale, cfg["response"])
  lrs = schedule(steps, cfg["lr"], max(1, min(40, steps // 8)), 0.20)
  rates = torch.from_numpy(lrs).cuda()
  bits = 1 << torch.arange(8, dtype=torch.int32, device="cuda")
  key = torch.zeros((n + fixed,), dtype=torch.int32, device="cuda")
  offsets = torch.arange(h, device="cuda", dtype=torch.int32)[:, None]
  sample = torch.from_numpy(indices).cuda()
  hist = torch.empty((steps, len(FIELDS)), device="cuda")
  shadow = [torch.empty_like(p) for p in net.parameters()]

  def compute():
    row = expand(data.index_select(0, key[:fixed]).float(), bits)
    x, noise = pairs.augment(row[:, :384])
    with torch.autocast("cuda", dtype=torch.bfloat16):
      out = net(x)
    loss, met = supervised(
      [t[:fixed] for t in out], row[:, 384:], command.a_scale, training["objective"]
    )
    penalty = pairs.loss(out[0], noise, row[:, 384:])
    trace = (
      data.index_select(0, (key[fixed:] + offsets).flatten()).view(h, n, -1).float()
    )
    rollout, parts = command(net.policy, trace)
    total = loss + cfg["response"]["weight"] * penalty + cfg["factor"] * rollout
    g, delta = update(total, net, opt, 1.0, shadow)
    return torch.cat(
      (
        total.detach()[None],
        met[1:],
        penalty.detach()[None],
        rollout.detach()[None],
        parts,
        g[None],
        delta[None],
      )
    )

  graph = torch.cuda.CUDAGraph()
  at = 0
  with (folder / f"h{h:02d}.jsonl").open("x") as log:
    for i in range(steps):
      lr.copy_(rates[i])
      slow.copy_(lr * 0.30)
      key.copy_(sample[i])
      if i < 4:
        value = compute()
      else:
        if i == 4:
          with torch.cuda.graph(graph):
            captured = compute()
        graph.replay()
        value = captured
      hist[i].copy_(value)
      if i == 7 or i + 1 == steps or (i + 1) % 128 == 0:
        values = hist[at : i + 1].cpu().numpy()
        log_rows(
          log,
          at,
          values,
          lrs,
          names=FIELDS,
          horizon=h,
          batch=n,
          anchor_batch=fixed,
          prior_updates=stage,
        )
        at = i + 1
        print(
          "H",
          h,
          "elapsed",
          round(monotonic() - start, 2),
          "q/v MAE",
          values[:, -4:-2].mean(0),
        )
  if int(next(iter(opt.state.values()))["step"].item()) != stage + steps:
    raise ValueError("Step mismatch")


def main():
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("stage", type=Path)
  p.add_argument("name")
  p.add_argument("parent", type=Path)
  p.add_argument("--data", default="old")
  p.add_argument("--steps", type=int, default=512)
  p.add_argument("--horizons", type=int, nargs="+", default=[4, 8, 16, 32, 64])
  p.add_argument("--lr", type=float, default=0.000054)
  p.add_argument("--batch", type=int, default=96)
  p.add_argument("--factor", type=float, default=0.22)
  p.add_argument("--probe", action="store_true")
  p.add_argument("--truncate", type=int, default=0)
  p.add_argument("--bias", action="store_true")
  p.add_argument("--response-weight", type=float, default=0.06)
  args = p.parse_args()
  root = args.root
  plan = yaml.safe_load((root / "freeze/plan.yaml").read_text())
  folder = root / "training" / args.name
  folder.mkdir()
  rows = read(root / "freeze" / f"compact_{args.data}.json")
  if args.probe:
    rows = rows[:8]
  verify(rows, root)
  seed = 26121227
  torch.manual_seed(seed)
  torch.backends.cuda.matmul.allow_tf32 = False
  rng = np.random.default_rng(seed)
  net, scale = load(args.parent, "cuda")
  cfg: dict = dict(
    seed=seed,
    parent=str(args.parent),
    parent_sha256=sha(args.parent),
    lr=args.lr,
    factor=args.factor,
    truncate=args.truncate,
    bias=args.bias,
    anchor_batch=1024,
    batch=args.batch,
    steps=args.steps,
    horizons=args.horizons,
    response=dict(
      **estimate(root / "freeze/perturbations.npz"),
      pairs=576,
      weight=args.response_weight,
    ),
    objective=plan["objective"],
  )
  dump(folder / "config.json", cfg)
  dump(folder / "records.json", rows)
  data = load_compact(rows, args.stage)
  if args.bias and (len(args.horizons) != 1 or args.horizons[0] < 8):
    raise ValueError("One response window of at least eight steps required")
  command = (
    WindowLoss(scale, cfg["response"]["slopes"], args.horizons[0])
    if args.bias
    else CommandLoss(scale, truncate=args.truncate)
  ).cuda()
  opt, lr, slow = optimizer(net, 0.3)
  candidates = np.flatnonzero(
    ((data[:, 568:570].amax(1) > 0) & (data[:, 565] == 0)).cpu().numpy()
  ).astype(np.int32)
  results = {}
  start = monotonic()
  previous = 0
  for h in args.horizons:
    valid = windows(data, rows, h)
    print("H", h, "eligible sequences", len(valid))
    indices = np.column_stack(
      (
        rng.choice(candidates, size=(args.steps, cfg["anchor_batch"])),
        rng.choice(valid, size=(args.steps, args.batch)),
      )
    )
    file = folder / f"h{h:02d}.npy"
    np.save(file, indices)
    curriculum(
      h,
      net,
      opt,
      lr,
      slow,
      data,
      indices,
      folder,
      cfg,
      plan,
      command,
      scale,
      previous,
      start,
    )
    previous += args.steps
    path = folder / f"h{h:02d}.pt"
    save(path, net, scale, opt, previous, config=cfg)
    results[h] = dict(
      path=path.name,
      sha256=sha(path),
      prior_updates=previous - args.steps,
      total_updates=previous,
      indices=sha(file),
      metrics=sha(folder / f"h{h:02d}.jsonl"),
      elapsed=monotonic() - start,
    )
    dump(folder / "checkpoints.json", results)
    gc.collect()
    torch.cuda.empty_cache()
  dump(folder / "result.json", results)


if __name__ == "__main__":
  main()
