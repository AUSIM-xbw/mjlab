"""Audit the actual optimizer history, sampler and losses without executing updates."""

import argparse
from collections import defaultdict

import numpy as np
import torch
from benchmark_v1.common import checked, digest, read, save, sha, table
from p01.base import DEPS, N, roster
from p01.dataset import hash_array
from p01.model import Policy, weights

from .common import BATCH, CACHE, GROUPS, LAMBDA, PB, REPORT, ckpt, endpoints
from .learning import load_state, rate, sampler_state
from .train import COMPONENTS, PARTS

ROOT = REPORT / "train"
META = {int(c["index"]): c for c in roster()}


def audit(tag, source):
  path = ckpt(*tag)
  g, a, t = tag
  meta = read(path.with_suffix(".json"))
  assert meta == read(ROOT / "endpoints" / (path.stem + ".json"))
  state = load_state(checked(path, meta["sha256"]))
  assert state["config"] == digest(read(REPORT / "config/formal.json"))
  net = Policy(g[:2])
  net.load_state_dict(state["network"])
  assert state["origin"] == meta["origin"] == source
  assert state["weights"] == meta["weights"] == weights(net)
  assert state["steps"] == t and state["arm"] == a and state["group"] == g
  assert len(state["rng"]) == 4 and len(state["rng"][-1]) >= 1
  opt = state["optimizer"]
  adam = opt["state"]
  assert len(adam) == len(list(net.parameters()))
  assert all(
    int(u["step"]) == t
    and torch.isfinite(u["exp_avg"]).all()
    and torch.isfinite(u["exp_avg_sq"]).all()
    for u in adam.values()
  )
  assert len(opt["param_groups"]) == 1
  group = opt["param_groups"][0]
  assert (
    group["betas"] == (0.9, 0.99)
    and group["weight_decay"] == 0.01
    and group["eps"] == 1.0e-8
  )
  assert rate(t) == meta["lr"] == group["lr"] == state["scheduler"]["lr"]
  assert state["scheduler"]["step"] == t and state["scheduler"]["next_lr"] == (
    rate(t + 1) if t < 9216 else None
  )
  sampler = state["sampler"]
  assert sampler == sampler_state(t, a, sampler["pools"])
  assert len(state["updates"]) == t - (8192 if a != "BC" else 0)
  assert meta["source"] == sha(
    ckpt(g, "BC", 8192) if a != "BC" else PB / "models" / (g[:2] + "-seed42.pt")
  )
  return dict(
    meta,
    rng=True,
    adam_entries=len(adam),
    r1_cursor=sampler["r1"],
    r2_cursor=sampler["r2"],
    next_lr=state["scheduler"]["next_lr"],
    order_hash=sampler["order"],
    saved_updates=len(state["updates"]),
  ), state


def pool(g, r):
  if not r:
    codes = np.load(CACHE / "Train.npz")["id"]
    den = np.broadcast_to([16, 1, 1], (len(codes), 3))
    return codes, None, den
  root = PB / "online" / g / f"round{r}"
  ix = read(root / "index.json")
  codes = np.load(checked(root / "ids.npy", ix["ids"]))
  order = np.load(root / "order.npy")
  x = np.load(checked(root / "data.npy", ix["data"]), mmap_mode="r")
  mask = np.isfinite(x[:, 514:530])
  hands = mask[:, DEPS].all(2) & np.isfinite(x[:, 530:].reshape(-1, 2, 6, 9)).all(
    (2, 3)
  )
  den = np.column_stack([mask.sum(1), hands])
  assert len(codes) == len(den) == ix["samples"]
  for i in range(0, len(order), len(codes)):
    z = order[i : i + len(codes)]
    assert len(np.unique(z)) == len(z)
  return codes, order, den


def block_sums(values, arm, loss):
  # Rows contain *numerators*. Reduce using the actual participating axes and hands.
  den = values[:3]
  h = max(1, int((den[1:] > 0).sum()))
  a = values[3] / max(1, den[0])
  p, w = (values[4:].reshape(2, 2) / np.maximum(1, den[1:, None])).sum(0) / h
  j = LAMBDA * (p + w) * 0.5
  return (
    dict(
      axes=int(den[0]),
      left=int(den[1]),
      right=int(den[2]),
      L0=a,
      LJp=p,
      LJw=w,
      weighted=j,
      objective=a + (j if loss == "L1" else 0),
    )
    if den[0]
    else dict(axes=0, left=0, right=0)
  )


def loss_tables(t, u, g, a, stop):
  base = dict(group=g, arm=a, end=stop, begin=u[0]["step"], updates=len(u))
  sums = {
    k: np.array([[row[k + "_" + m] for m in COMPONENTS] for row in u]) for k in PARTS
  }
  sums["all"] = sums["regular"] + sums["compressed"]
  sums["no_D4_030"] = sums["all"] - sums["D4_030"]
  sums["online"] = sums["round1"] + sums["round2"]
  np.testing.assert_allclose(
    sums["all"][:, :3], sums["demo"][:, :3] + sums["online"][:, :3]
  )
  full = sums["all"][:, :3]
  for k, v in sums.items():
    x = block_sums(v.sum(0), a, g[2:])
    d = np.maximum(1, full)
    gj = (v[:, 4:].reshape(-1, 2, 2) / d[:, 1:, None]).sum(1) / np.maximum(
      1, (full[:, 1:] > 0).sum(1)
    )[:, None]
    contrib = np.column_stack([v[:, 3] / d[:, 0], gj])
    if k == "all":
      np.testing.assert_allclose(
        contrib,
        [[row[m] for m in ("L0", "LJp", "LJw")] for row in u],
        rtol=1.0e-5,
        atol=1.0e-6,
      )
    y, jp, jw = contrib.mean(0)
    t["loss"].append(
      dict(
        base,
        partition=k,
        **x,
        batch_L0=y,
        batch_LJp=jp,
        batch_LJw=jw,
        batch_objective=y + (0.5 * LAMBDA * (jp + jw) if g.endswith("L1") else 0),
      )
    )
  for j in range(0, len(u), 128):
    chunk = u[j : j + 128]
    t["curves"].append(
      dict(
        group=g,
        arm=a,
        start=chunk[0]["step"],
        end=chunk[-1]["step"],
        lr=chunk[-1]["lr"],
        clip=sum(x["norm"] > 1 for x in chunk),
        peak=max(x["norm"] for x in chunk),
        **{
          k: np.mean([x[k] for x in chunk])
          for k in ("L0", "LJp", "LJw", "total", "norm")
        },
      )
    )


def reuse(t, key, codes, idx, den):
  freq = np.bincount(idx.ravel(), minlength=len(codes))
  used = freq > 0
  distinct = int(used.sum())
  n = idx.size
  info = dict(
    key,
    positions=n,
    unique=distinct,
    draws_after_first=n - distinct,
    eligible=len(freq),
    reuse=n / distinct,
    min_draws=int(np.min(freq)),
    max_draws=int(np.max(freq)),
    order=hash_array(idx),
    source_fraction=n / (key["steps"] * BATCH),
  )
  t["reuse"].append(
    dict(info, **dict(zip(["axes", "left", "right"], freq @ den, strict=True)))
  )
  for k, total in enumerate(np.bincount(freq)):
    if total:
      t["multiplicity"].append(dict(key, total_draws=k, keys=total))
  ids = codes // N
  amount = np.bincount(ids, weights=freq, minlength=len(META))
  available = np.bincount(ids, minlength=len(META))
  unique = np.bincount(ids[used], minlength=len(META))
  for j in np.flatnonzero(available):
    c = META[j]
    t["source_cases"].append(
      dict(
        key,
        id=c["id"],
        suite=c["suite"],
        kind=c["kind"],
        positions=int(amount[j]),
        unique=unique[j],
        eligible=available[j],
        reuse=amount[j] / unique[j] if unique[j] else None,
      )
    )
  return codes[idx]


def batches(t, g, a, updates, seq, demo, pools):
  lo = 0 if a == "BC" else 8192
  assert len(updates) == (8192 if a == "BC" else 1024)
  for start in [0] if a == "BC" else [0, 512]:
    part = updates[start : start + (8192 if a == "BC" else 512)]
    batchkey = dict(
      group=g, arm=a, begin=lo + start + 1, end=part[-1]["step"], steps=len(part)
    )
    sources = [(0, seq[lo + start : part[-1]["step"], : 1024 if a == "DA" else BATCH])]
    if a == "DA":
      r1 = pools[1][1]
      sources += (
        [(2, pools[2][1].reshape(512, 768)), (1, r1[512 * 1024 :].reshape(512, 256))]
        if start
        else [(1, r1[: 512 * 1024].reshape(512, 1024))]
      )
    ids = []
    origins = []
    for r, ix in sources:
      codes, _, den = demo if not r else pools[r]
      label = ("demo", "round1", "round2")[r]
      key = dict(batchkey, source=label)
      ids.append(reuse(t, key, codes, ix, den))
      origins.append(np.full(ix.shape, r, np.int64))
      expected = np.array(
        [[row[label + "_" + k] for k in ("axes", "left", "right")] for row in part], int
      )
      if not r:
        np.testing.assert_array_equal(
          expected, np.broadcast_to(np.array([16, 1, 1]) * ix.shape[1], expected.shape)
        )
      else:
        np.testing.assert_array_equal(expected, den[ix].sum(1))
    actual = np.concatenate(ids, 1)
    src = np.concatenate(origins, 1)
    assert actual.shape == (len(part), BATCH)
    for i, row in enumerate(part):
      assert row["step"] == lo + start + i + 1 and row["lr"] == rate(row["step"])
      assert row["batch"] == hash_array(np.stack((actual[i], src[i])))
      assert row["bc_index"] == hash_array(sources[0][1][i])
      value = row["L0"] + (
        LAMBDA * (row["LJp"] + row["LJw"]) * 0.5 if g.endswith("L1") else 0.0
      )
      assert np.isclose(value, row["total"], rtol=2e-6, atol=1e-8)
    t["schedule"].append(
      dict(
        batchkey,
        all_hash=hash_array(actual),
        bc_hash=hash_array(sources[0][1]),
        sources=hash_array(src),
        first_lr=part[0]["lr"],
        last_lr=part[-1]["lr"],
        positions=actual.size,
      )
    )
    loss_tables(t, part, g, a, part[-1]["step"])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--bc", action="store_true")
  opts = ap.parse_args()
  torch.set_num_threads(2)
  init = read(REPORT / "preflight/ready.json")["init"]
  seq = np.load(CACHE / "order.npy")
  demo = pool(None, 0)
  t = defaultdict(list)
  for item in init:
    raw = load_state(
      checked(PB / "models" / (item["arch"] + "-seed42.pt"), item["initial_file"])
    )
    assert raw["steps"] == 0 and raw["weights"] == item["initial"]
  for g in GROUPS:
    pools = {}
    if not opts.bc:
      pools = {r: pool(g, r) for r in (1, 2)}
    for spec in endpoints():
      if g != spec[0] or (opts.bc and spec[1] == "DA"):
        continue
      _, a, step = spec
      source = (
        init[int(g[1])]["initial"]
        if a == "BC"
        else read(ckpt(g, "BC", 8192).with_suffix(".json"))["weights"]
      )
      meta, state = audit(spec, source)
      t["checkpoints"].append(meta)
      if a == "DA":
        for r, proof in state["sampler"]["pools"].items():
          assert proof["order"] == hash_array(pools[r][1])
      if step == (8192 if a == "BC" else 9216):
        batches(t, g, a, state["updates"], seq, demo, pools)
        print("VERIFIED", g, a, step)
      del state
  total = sum(x["steps"] for x in t["schedule"])
  assert total == (36864 if opts.bc else 40960)
  for tab, items in t.items():
    table(ROOT / (tab + ".csv"), items)
  save(
    ROOT / "audit.json",
    dict(
      steps=total,
      positions=BATCH * total,
      checkpoints=len(t["checkpoints"]),
      population_hashes_verified=True,
      order=sha(CACHE / "order.npy"),
      denominators_verified=True,
      fork_8192=True,
      clocks=True,
      lr=True,
      seed=42,
    ),
  )
  print("PROOF COMPLETE", total)


if __name__ == "__main__":
  main()
