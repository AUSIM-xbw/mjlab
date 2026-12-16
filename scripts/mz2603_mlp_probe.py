"""Independent finite perturbations of real Train MPC inputs and pure-MLP outputs."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mz2603_mlp_collect import ASSET_URDF, CFG, paths

from mjlab.tasks.mz2603_distillation.diagnostic_native import NativeMpcProbe
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import (
  Q_GAP,
  V_GAP,
  stats,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import load
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def examples(root, rows, num):
  rng = np.random.default_rng(26121217)
  scale = stats(root)
  result = []
  with NativeMpcProbe(paths(root)[0], CFG, ASSET_URDF) as probe:
    for e in rows:
      if sha(e["pack"]) != e["sha256"] or sha(e["file"]) != e["cache_sha256"]:
        raise ValueError("Changed Train input")
      with np.load(e["pack"]) as f:
        assert str(f["split"]) == "train"
        match = (
          f["action_mask"].all(1)
          & f["reference_valid"].all((1, 2))
          & f["reference_supervise"]
        )
        lookup = {
          k: f[v]
          for k, v in (
            ("position_start", "mpc_start_q"),
            ("velocity_start", "mpc_start_v"),
            ("previous_acceleration", "mpc_previous_a"),
            ("start_ns", "mpc_start_ns"),
            ("period_ns", "mpc_period_ns"),
            ("reference_stamp_ns", "reference_ns"),
            ("reference_count", "reference_count"),
          )
        }
        q, v = f["reference_q"], f["reference_v"]
        a = f["raw_acceleration"]
        data = np.load(e["file"], mmap_mode="r")
        choose = rng.choice(np.flatnonzero(match), min(num, match.sum()), replace=False)
        for i in choose:
          tick = SimpleNamespace(**{k: arr[i].copy() for k, arr in lookup.items()})
          tick.reference_position = np.zeros((16, 13))
          tick.reference_velocity = np.zeros((16, 13))
          tick.reference_position[:, :4] = q[i].T
          tick.reference_velocity[:, :4] = v[i].T
          baseline = probe.solve(tick)
          keep = (baseline["status"] == 0) & (
            abs(baseline["acceleration"] - a[i]) < 0.01
          )
          if not keep.any():
            continue
          for j, (key, unit) in enumerate(
            (
              ("position_start", Q_GAP),
              ("velocity_start", V_GAP),
              ("previous_acceleration", scale["a_scale"]),
            )
          ):
            nominal = getattr(tick, key)
            delta = rng.choice([-1.0, 1.0], 16) * unit * 0.6
            setattr(tick, key, nominal + delta)
            plus = probe.solve(tick)
            setattr(tick, key, nominal - delta)
            minus = probe.solve(tick)
            setattr(tick, key, nominal)
            valid = keep & (plus["status"] == 0) & (minus["status"] == 0)
            result.append(
              (
                e["id"],
                i,
                j,
                data[i, :384].astype(np.float32),
                delta,
                baseline["acceleration"],
                plus["acceleration"],
                minus["acceleration"],
                valid,
              )
            )
      print("pairs", len(result))
  keys = (
    "recording",
    "step",
    "feature",
    "x",
    "delta",
    "baseline",
    "plus",
    "minus",
    "mask",
  )
  return {
    k: np.array(values)
    for k, values in zip(keys, zip(*result, strict=True), strict=True)
  }


@torch.no_grad()
def inspect(root, tag, path, out):
  model, sc = load(path)
  net = model.policy.export_model(sc["a_scale"]).eval().cuda()
  stats = {}
  for j, (name, unit) in enumerate((("q", Q_GAP), ("v", V_GAP), ("a", sc["a_scale"]))):
    use = (out["feature"] == j) & np.isin(
      out["recording"], np.unique(out["recording"])[10:]
    )
    mask = out["mask"][use]
    x = out["x"][use].copy()
    delta = out["delta"][use]
    dx = np.zeros_like(x)
    dx[:, 70 + 16 * j : 86 + 16 * j] = delta / unit
    y1, y2 = (
      net(torch.tensor(a, device="cuda")).cpu().numpy() for a in (x + dx, x - dx)
    )
    desired = (out["plus"][use] - out["minus"][use]) / 2
    pred = (y1 - y2) / 2
    stats[name] = dict(
      supervised=int(mask.sum()),
      target_median=float(np.median((desired / delta)[mask])),
      pred_median=float(np.median((pred / delta)[mask])),
      mae=float(abs(pred - desired)[mask].mean()),
      correlation=float(np.corrcoef(desired[mask], pred[mask])[0, 1]),
    )
    print(tag, name, stats[name])
  dump(
    root / "reports" / (tag + "-response.json"),
    dict(
      checkpoint=sha(path),
      audit_ids=np.unique(out["recording"])[10:].tolist(),
      results=stats,
    ),
  )


def main():
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("models", nargs="+")
  args = p.parse_args()
  root = args.root
  source = root / "freeze/perturbations.npz"
  if not source.exists():
    train_ids = {
      r["id"]
      for r in read(root / "training/screen/training_exposure.json")
      if not r["calibration"]
    }
    rows = [r for r in read(root / "freeze/cache_first.json") if r["id"] in train_ids]
    data = examples(root, rows[::12], 128)
    np.savez(source, **data)
  with np.load(source) as cache:
    for v in args.models:
      tag, path = v.split("=", 1)
      inspect(root, tag, path, dict(cache))


if __name__ == "__main__":
  main()
