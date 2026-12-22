"""Identical causal validation rows for every checkpoint and both memory controls."""

import argparse
from time import monotonic

import numpy as np
import torch
from benchmark_v1.common import checked, read, table
from p01.base import JOINTS, N, roster
from p01.model import Policy, weights

from .common import CACHE, LAMBDA, REPORT, ckpt, endpoints, name
from .learning import Terms, load_state


@torch.no_grad()
def measure(tag, net, b, masks, group):
  if tag == "copy":
    y = b[:, 256:272]
  elif tag == "zero":
    y = torch.zeros_like(b[:, 514:530])
  else:
    y = torch.cat([net(part[:, :514]) for part in b.split(4096)])
  assert torch.isfinite(y).all()
  err = (y - b[:, 514:530]).double()
  t = Terms(net, y, b)
  moments = torch.cat(
    [err.square(), err.abs(), t.act[:, None], t.lj.flatten(1)], 1
  ).numpy()
  assert np.isfinite(moments).all()
  rows = []
  axes = []
  for level, ix in masks.items():
    n = int(ix.sum())
    part = dict(model=tag, level=level, samples=n, axes=16 * n)
    if not n:
      rows.append(part)
      continue
    u = moments[ix].mean(0)
    rmse = u[:16].mean() ** 0.5
    mae = u[16:32].mean()
    a = u[32] / 16
    p, r = u[33:].reshape(2, 2).mean(0)
    j = (p + r) * 0.5 * LAMBDA
    rows.append(
      dict(
        part,
        rmse=rmse,
        mae=mae,
        L0=a,
        LJp=p,
        LJw=r,
        weighted=j,
        L1=a + j,
        objective=(a + j if group.endswith("L1") else a) if group else None,
      )
    )
    for i, axis in enumerate(JOINTS):
      axes.append(dict(part, axis=axis, rmse=u[i] ** 0.5, mae=u[16 + i]))
  if tag in ("zero", "copy"):
    expected = read(REPORT / "preflight/ready.json")[tag + "_rmse"]
    assert abs(rows[0]["rmse"] - expected) < 1e-5
  print(tag, len(b), rows[0]["rmse"], flush=True)
  return rows, axes


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--available", action="store_true")
  args = parser.parse_args()
  torch.set_num_threads(6)
  torch.manual_seed(4202)
  t = monotonic()
  b = torch.from_numpy(np.load(CACHE / "Val.npy", mmap_mode="c"))
  ids = dict(np.load(CACHE / "Val.npz"))
  key = ids.pop("id") // N
  masks = {"all": np.ones(len(key), bool), "regular": ~ids["compressed"], **ids}
  val = [r for r in roster() if r["split"] == "Val"]
  for r in val:
    masks[r["id"]] = key == int(r["index"])
  assert len(b) == 129193 == sum(masks[r["id"]].sum() for r in val)
  np.testing.assert_array_equal(masks["compressed"], masks["D4_027"])
  assert np.isfinite(b[:, 514:530].numpy()).all()
  metrics = []
  axis = []
  net = Policy("N0")
  base = REPORT / "val"
  for tag, spec in [("zero", None), ("copy", None)] + [
    (name(*x), x) for x in endpoints()
  ]:
    group = ""
    if spec:
      group = spec[0]
      f = ckpt(*spec)
      if args.available and not f.with_suffix(".json").exists():
        continue
      meta = read(f.with_suffix(".json"))
      s = load_state(checked(f, meta["sha256"]))
      net = Policy(group[:2])
      net.load_state_dict(s["network"])
      assert weights(net) == meta["weights"] and s["steps"] == spec[2]
      del s
    summary, by_axis = measure(tag, net.eval(), b, masks, group)
    metrics.extend(summary)
    axis.extend(by_axis)
  table(base / "levels.csv", metrics)
  table(base / "axes.csv", axis)
  print("VAL DONE", len(metrics) // len(masks), monotonic() - t)


if __name__ == "__main__":
  main()
