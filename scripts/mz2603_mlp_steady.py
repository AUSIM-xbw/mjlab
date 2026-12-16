"""Train-only local steady motion constraints. These are not IK demonstrations.

Use poses from FK on short constant-velocity joint paths sampled around Train
configurations. Query the frozen native MPC on the prescribed joint reference.
The held portion checks drift on this constructed task, never the real E3 gate.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mz2603_mlp_collect import ASSET_URDF, CFG, paths

from mjlab.tasks.mz2603_distillation.diagnostic_native import NativeMpcProbe
from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import normalize, stats
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import load
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.training import verify
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep


def native_labels(root, q, v, a, ref, speed):
  # Four native reference knots at playback time, +5, +10, and +15 ms.
  clock = 1_000_000_000
  grid = np.zeros((16, 13), np.int64)
  grid[:, :4] = clock + np.arange(4) * 5_000_000
  point = SimpleNamespace(
    start_ns=np.full(16, clock, np.int64),
    period_ns=np.full(16, 5_000_000, np.int64),
    reference_stamp_ns=grid,
    reference_count=np.full(16, 4, np.int32),
    reference_position=np.zeros((16, 13)),
    reference_velocity=np.zeros((16, 13)),
  )
  y = np.empty(q.shape)
  valid = np.zeros(q.shape, dtype=bool)
  with NativeMpcProbe(paths(root)[0], CFG, ASSET_URDF) as probe:
    for i in range(len(q)):
      point.position_start = q[i]
      point.velocity_start = v[i]
      point.previous_acceleration = a[i]
      point.reference_position[:, :4] = (
        ref[i, :, None] + speed[i, :, None] * np.arange(4) * 0.005
      )
      point.reference_velocity[:, :4] = speed[i, :, None]
      solution = probe.solve(point)
      y[i] = solution["acceleration"]
      valid[i] = (solution["status"] == 0) & np.isfinite(y[i])
      if (i + 1) % 16384 == 0:
        print("native", i + 1)
  return y, valid


@torch.no_grad()
def make(root, folder, num):
  seed = 26121274
  rng = np.random.default_rng(seed)
  rows = read(root / "freeze/compact_wave2.json")
  verify(rows, root)
  samples = []
  selections = []
  for row in rng.choice([e for e in rows if e["eligible"] > 500], num, replace=False):
    file = folder / f"{row['id']}.npy"
    if sha(file) != row["compact_sha256"]:
      raise ValueError("Unexpected sample")
    part = np.load(file)
    valid = np.flatnonzero(
      (part[:, 568:570] == 255).all(1) & (part[:, 565] == 0) & (part[:, 566] == 0)
    )
    if not len(valid):
      continue
    take = rng.choice(valid, 128, replace=len(valid) < 128)
    samples.append(part[take, 20:52].astype("f"))
    selections.append(
      dict(
        id=row["id"],
        compact_sha256=row["compact_sha256"],
        ticks=take.tolist(),
        reserved=len(selections) < 32,
      )
    )
  measured = np.concatenate(samples)
  n = len(measured)
  sc = stats(root)
  fk = HandKinematics().float()

  def hand(pos):
    result = []
    for batch in torch.tensor(pos, dtype=torch.float32).split(4096):
      p, r = fk(batch)
      result.append(torch.cat((p, r[:, :, :, 0], r[:, :, :, 1]), 2).flatten(1))
    return torch.cat(result).numpy()

  # Keep all paths in the joint interior. The perturbations below are
  # diagnostic, not measured hardware noise or frozen Teacher visits.
  limits = ConstrainedStep()
  base = measured[:, :16] * sc["q_scale"] + sc["q_mean"]
  mode = np.arange(n) % 4
  stationary = mode == 0
  q = base.clip(limits.lower.numpy() + 0.035, limits.upper.numpy() - 0.035)
  v = measured[:, 16:32] * sc["v_scale"] * rng.uniform(0.04, 0.60, (n, 1))
  v = np.clip(v, -0.9, 0.9)
  v[mode < 2] = 0
  a = np.zeros_like(v)
  delta = rng.normal(size=q.shape) * np.array([0.002] * 2 + [0.009] * 14)
  delta[stationary] = 0
  ref = np.clip(q + delta, limits.lower.numpy() + 0.025, limits.upper.numpy() - 0.025)
  speed = v.copy()
  adjust = mode == 3
  speed[adjust] += rng.normal(size=speed[adjust].shape) * np.array(
    [0.008] * 2 + [0.057] * 14
  )
  speed = np.clip(speed, -0.98, 0.98)
  # Approximate relationship of nominal and measured q at steady speed,
  # obtained on Train from the recorded residual vs measured velocity.
  lag = np.array([0.0114, 0.0286] + [0.0117] * 14)
  actual = q - v * lag
  packet_age = np.ones(n)
  received = rng.uniform(0.05, 0.65, n)
  raw = np.zeros((n, 512), np.float32)
  raw[:, 18:20] = 1
  raw[:, 20:36] = actual
  raw[:, 36:52] = v
  raw[:, 52:70] = hand(actual)
  raw[:, 70:86] = q
  raw[:, 86:102] = v
  raw[:, 102:118] = a
  raw[:, 118] = packet_age
  raw[:, 119] = received
  raw[:, :18] = hand(ref + speed * 0.020)
  for i, age in enumerate((2, 3, 4, 5, 0, 6)):
    start = 120 + i * 22
    if age:
      raw[:, start : start + 18] = hand(ref + speed * (0.025 - 0.005 * age))
      raw[:, start + 18 : start + 20] = 1
      raw[:, start + 20] = age
      raw[:, start + 21] = received
    else:
      raw[:, start : start + 18] = raw[:, :18]
      raw[:, start + 20] = -1
  raw[:, 252] = 1
  raw[:, 255] = 40
  for i, age in ((256, 1), (304, 4), (352, 12), (368, 40)):
    raw[:, i : i + 16] = actual - 0.005 * age * v
    if age <= 4:
      raw[:, i + 16 : i + 32] = v
  x = normalize(raw, sc)[:, :384]
  y, mask = native_labels(root, q, v, a, ref, speed)
  good = mask.all(1)
  if not good[stationary].any() or np.max(abs(y[stationary & good])) > 1e-5:
    raise ValueError("Native equilibrium check failed")
  path = root / "freeze/steady.npz"
  with path.open("xb") as out:
    np.savez(
      out,
      x=x,
      q=q,
      v=v,
      a=a,
      reference=ref,
      reference_v=speed,
      labels=y,
      valid=mask,
      mode=mode,
      reserved=np.arange(n) < 32 * 128,
    )
  description = dict(
    seed=seed,
    source="synthetic Train FK / native MPC probe, no IK solve or physics",
    sha256=sha(path),
    total=n,
    accepted=int(good.sum()),
    native_static_max=float(abs(y[stationary & good]).max()),
    selections=selections,
  )
  dump(root / "freeze/steady.json", description)
  print(
    "anchors", n, "valid", int(good.sum()), "static", description["native_static_max"]
  )


@torch.no_grad()
def assess(root, tag, path):
  model, sc = load(path)
  net = model.policy.export_model(sc["a_scale"]).eval()
  stats = {}
  with np.load(root / "freeze/steady.npz") as f:
    for j in range(4):
      mask = f["reserved"] & (f["mode"] == j) & f["valid"].all(1)
      output = net(torch.from_numpy(f["x"][mask])).numpy()
      y = f["labels"][mask]
      err = abs(output - y)
      stats[j] = dict(
        n=len(err),
        mae=float(err.mean()),
        p95=float(np.percentile(err, 95)),
        native_abs=float(abs(y).mean()),
      )
  print(tag, [round(v["mae"], 4) for v in stats.values()])
  dump(root / "reports" / (tag + "-steady.json"), dict(model=sha(path), results=stats))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("stage", type=Path)
  p.add_argument("models", nargs="*")
  p.add_argument("--count", type=int, default=1024)
  args = p.parse_args()
  if not (args.root / "freeze/steady.npz").exists():
    make(args.root, args.stage, args.count)
  for arg in args.models:
    tag, path = arg.split("=", 1)
    assess(args.root, tag, path)
