"""Frozen population probes, terminal validation and same-state preview switches."""

import sys
from collections import defaultdict

import numpy as np
import torch
from benchmark_v1.common import checked, load, read, rows, save, table
from p01.base import DEPS
from p01.dataset import hash_array
from p01b.common import CACHE as PRIOR_CACHE
from p01b.common import REPORT as PRIOR
from p01b.learning import Terms, setup

from .cache import BASE, FORK, gather, source
from .core import BC, ENDS, OUT, TT, VD, checkpoint, name
from .engine import load_net, policy

SEGMENTS = ["0-50", "50-200", "200-500", "500-1000"]
BINS = ["D2", "D3", "D4", *SEGMENTS]
VAL = OUT / "val"
BOUND = 720 * BASE


def val_ids(part):
  return np.load(TT / "index/V99" / (part + ".npy"))


def fork_index(ids):
  rem = ids - BOUND
  k = rem % FORK - 40
  assert (k >= 0).all() and (k < 200).all()
  return rem // (3 * FORK) * 2 + rem // FORK % 3, np.searchsorted(
    [10, 40, 100], k, side="right"
  )


def fixed_ids():
  base = val_ids("base")
  rec = val_ids("fork")
  suite = np.array([int(c["suite"][1]) - 2 for c in rows(OUT / "data/V99-base.csv.gz")])
  rng = np.random.default_rng([42, 99, 2])
  groups = np.r_[suite[base // BASE], 3 + fork_index(rec)[1]]
  ids = np.r_[base, rec]
  fixed = np.stack(
    [np.sort(rng.choice(ids[groups == i], 4096, replace=False)) for i in range(7)]
  )
  np.save(TT / "validation/fixed.npy", fixed)
  save(
    VAL / "fixed.json",
    dict(ids=hash_array(fixed), seed=[42, 99, 2], bins=BINS, per_bin=fixed.shape[1]),
  )
  prior = read(PRIOR / "preflight/data.json")["splits"]["Val"]
  for file, field in [("Val.npy", "sha256"), ("Val.npz", "tags")]:
    checked(PRIOR_CACHE / file, prior[field])
  save(VAL / "regression.json", prior)


def fixed_data():
  ids = np.load(TT / "validation/fixed.npy")
  assert hash_array(ids) == read(VAL / "fixed.json")["ids"]
  return torch.from_numpy(gather(source(True), ids.ravel(), nt=6)).cuda()


def predict(net, b, mode):
  if mode == "zero":
    return torch.zeros_like(b[:, 514:530])
  if mode == "copy":
    return b[:, 256:272]
  return torch.cat([net(x[:, :514]) for x in b.split(4096)])


@torch.no_grad()
def fixed(net, b, tag, mode="student"):
  pred = predict(net, b, mode)
  assert torch.isfinite(pred).all()
  t = Terms(net, pred, b)
  y = b[:, 514:530]
  ok = y.isfinite()
  sq = torch.where(ok, (pred - y).square(), 0)
  q = torch.cat([t.den, t.act[:, None], t.lj.flatten(1), sq.sum(1, keepdim=True)], 1)
  a = q.view(len(BINS), -1, 9).sum(1, dtype=torch.float64).cpu().numpy()
  return [
    dict(endpoint=tag, subset=k, **reduce(row))
    for k, row in zip(
      [*BINS, "base", "recovery", "balanced"],
      [*a, a[:3].sum(0), a[3:].sum(0), a.sum(0)],
      strict=True,
    )
  ]


def reduce(v):
  den = v[:3]
  if den[0] == 0:
    return dict(axes=0)
  act = v[3] / den[0]
  geo = (v[4:8].reshape(2, 2) / np.maximum(den[1:, None], 1)).sum(0) / max(
    (den[1:] > 0).sum(), 1
  )
  weighted = 0.075 * geo.mean()
  d = dict(
    axes=int(den[0]),
    left=int(den[1]),
    right=int(den[2]),
    action_sum=v[3],
    L_p=v[4],
    L_w=v[5],
    R_p=v[6],
    R_w=v[7],
    sq=v[8],
    rmse=np.sqrt(v[8] / den[0]),
    L0=act,
    LJp=geo[0],
    LJw=geo[1],
    weighted=weighted,
    total=act + weighted,
  )
  if len(v) > 9:
    for j, h in enumerate(["left", "right"]):
      i = 9 + j * 4
      if den[1 + j]:
        for k, field in enumerate(["rmse", "copy", "zero"]):
          d[h + "_" + field] = np.sqrt(v[i + k] / (9 * den[j + 1]))
      d[h + "_ticks"] = int(v[i + 3])
    if len(v) > 17:
      for j, h in enumerate(["left", "right"]):
        i = 17 + j * 4
        n = v[i + 3]
        if n:
          for k, field in enumerate(
            ["delta_prediction", "delta_teacher", "delta_error"]
          ):
            d[h + "_" + field] = np.sqrt(v[i + k] / (9 * n))
        d[h + "_delta_support"] = int(n)
  return d


def moments(net, b, mode, control=None):
  y = predict(net, b, mode)
  assert torch.isfinite(y).all()
  t = Terms(net, y, b)
  target = b[:, 514:530]
  err = y - target
  stats = [t.den, t.act[:, None], t.lj.flatten(1), err.square().nansum(1, keepdim=True)]
  for cols in DEPS.tolist():
    keep = target[:, cols].isfinite().all(1)
    stats.append(
      torch.stack(
        [
          *(
            torch.where(keep, v[:, cols].square().sum(1), 0)
            for v in (err, b[:, 256:272] - target, target)
          ),
          keep,
        ],
        1,
      )
    )
  if control is not None:
    yp = y - predict(net, control, mode)
    yt = target - control[:, 514:530]
    for cols in DEPS.tolist():
      keep = yt[:, cols].isfinite().all(1)
      stats.append(
        torch.stack(
          [
            *(
              torch.where(keep, v[:, cols].square().sum(1), 0)
              for v in (yp, yt, yp - yt)
            ),
            keep,
          ],
          1,
        )
      )
  return torch.cat(stats, 1).cpu().numpy()


def evaluate(tag, net, mode, part, src):
  meta = read(VD / "formal/V99/manifest.json")["cases"]
  if part == "regression":
    old = load(PRIOR_CACHE / "Val.npz")
    ids = old["id"]
    all_data = np.load(PRIOR_CACHE / "Val.npy", mmap_mode="c")
    bin_id = ids // 4000
    ticks = ids % 4000
    labels = [dict(stratum="P01-Val", index=i) for i in range(int(bin_id.max()) + 1)]
  elif part == "base":
    ids = val_ids(part)
    bin_id = ids // BASE
    ticks = ids % BASE - 40
    labels = [
      dict(
        id=c["id"],
        stratum=c["suite"] + "-" + c["difficulty"],
        suite=c["suite"],
        kind=c["kind"],
        group=c["group"],
        pair=c["pair"],
      )
      for c in meta
    ]
  else:
    ids = val_ids(part)
    j, k = fork_index(ids)
    ticks = ids % FORK - 40
    bin_id = 4 * j + k
    windows = rows(OUT / "data/V99-branches.csv.gz")
    anchors = read(VD / "formal/V99/anchors.json")["anchors"]
    by_id = {(u["id"], u["sign"]): u for u in windows}
    labels = []
    for a in anchors:
      for sign in ["plus", "minus"]:
        u = by_id[a["id"], sign]
        for ts in SEGMENTS:
          labels.append(
            dict(
              id=u["id"],
              sign=sign,
              stratum=ts,
              **{
                field: u[field]
                for field in (
                  "part",
                  "grade",
                  "kind",
                  "event",
                  "status",
                  "parent",
                  "suite",
                  "group",
                )
              },
            )
          )
  assert np.all(ticks >= 0)
  totals = np.zeros((len(labels), 25 if part == "fork" else 17))
  for ix0 in range(0, len(ids), 65536):
    s = slice(ix0, ix0 + 65536)
    block = ids[s]
    data = all_data[s] if part == "regression" else gather(src, block, nt=6)
    zero = None
    if part == "fork":
      local = block - BOUND
      zid = block + (2 - (local // FORK) % 3) * FORK
      zero = torch.from_numpy(gather(src, zid, nt=4)).cuda()
    m = moments(net, torch.from_numpy(data).cuda(), mode, zero)
    i = bin_id[s]
    change = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
    np.add.at(totals, i[change], np.add.reduceat(m.astype("f8"), change, axis=0))
  assert np.isfinite(totals).all()
  result = []

  def add(group_key, level, sums):
    result.append(
      dict(endpoint=tag, pool=part, dimension=group_key, category=level, **reduce(sums))
    )

  add("all", "all", totals.sum(0))
  detail = [
    dict(endpoint=tag, pool=part, **key, **reduce(v))
    for key, v in zip(labels, totals, strict=True)
  ]
  for key in (
    "suite",
    "group",
    "stratum",
    "kind",
    "event",
    "grade",
    "part",
    "sign",
    "status",
  ):
    if key not in labels[0]:
      continue
    groups = defaultdict(list)
    for i, d in enumerate(labels):
      groups[d[key]].append(i)
      if part == "fork" and key != "stratum":
        groups[str(d["stratum"]) + "/" + str(d[key])].append(i)
    for label, ix in groups.items():
      add(key, label, totals[ix].sum(0))
  if part == "fork":
    hand = rows(OUT / "data/V99-stability.csv.gz")
    lookup = {(r["id"], r["sign"], r["hand"]): r for r in hand}
    for h in ["left", "right"]:
      seen = defaultdict(list)
      for i, z in enumerate(labels):
        entry = lookup[z["id"], z["sign"], h]
        seen[(entry["hold"], z["stratum"])].append(i)
      for (hold, ts), ix in seen.items():
        add(h + "_hold", hold + "/" + ts, totals[ix].sum(0))
  return detail, result


def preview(tag, net, src, mode):
  val = read(VD / "formal/V99/manifest.json")["cases"]
  pairs = defaultdict(list)
  for i, c in enumerate(val):
    if c["pair"] == "C6":
      pairs[c["family_id"]].append(i)
  assert len(pairs) == 6
  result = []
  for key, pair in pairs.items():
    for i, j in (pair, pair[::-1]):
      ticks = np.arange(529, 534)
      a = gather(src, i * BASE + 40 + ticks)
      other = gather(src, j * BASE + 40 + ticks)
      alt = a.copy()
      alt[:, 72:162] = other[:, 72:162]
      np.testing.assert_array_equal(a[:, :72], other[:, :72])
      delta = alt[:, :514] - a[:, :514]
      pred = predict(net, torch.from_numpy(np.r_[a, alt]).cuda(), mode)
      act = (pred[5:] - pred[:5]).cpu().numpy()
      for ix0, k in enumerate(ticks):
        result.append(
          dict(
            endpoint=tag,
            family=key,
            source=val[i]["id"],
            alternate=val[j]["id"],
            k=k,
            common_past=True,
            state_frozen=True,
            same_recorded_history=np.array_equal(a[ix0, 162:514], other[ix0, 162:514]),
            common_supervision=np.isfinite(a[ix0, 514:530] + other[ix0, 514:530]).all(),
            x_norm=float(np.linalg.norm(delta[ix0])),
            changed_inputs=np.count_nonzero(delta[ix0]),
            action_norm=np.linalg.norm(act[ix0]),
            **{f"da{z}": v for z, v in enumerate(act[ix0])},
          )
        )
  return result


@torch.no_grad()
def full(tag, net, src, mode="student"):
  folder = VAL / tag
  detail = []
  summary = []
  for part in ("base", "fork", "regression"):
    d, r = evaluate(tag, net, mode, part, src)
    detail.extend(d)
    summary.extend(r)
    print(tag, part, r[0]["axes"], r[0].get("rmse"))
  table(folder / "windows.csv.gz", detail)
  table(folder / "preview.csv", preview(tag, net, src, mode))
  table(folder / "summary.csv", summary)


def main():
  setup()
  src = source(True)
  if sys.argv[1] == "prepare":
    fixed_ids()
    net = policy("N0", read(OUT / "preflight/trial-scale.json")).eval()
    b = fixed_data()
    table(
      VAL / "baseline.csv", [x for m in ("zero", "copy") for x in fixed(net, b, m, m)]
    )
    for mode in ("zero", "copy"):
      full(mode, net, src, mode)
    return
  for g in sys.argv[1:]:
    for a, n in (("BC", BC), ("DA", ENDS[-1]), ("BCplus", ENDS[-1])):
      tag = name(g, a, n)
      if not (VAL / tag / "summary.csv").exists():
        net, _ = load_net(checkpoint(g, a, n))
        full(tag, net, src)


if __name__ == "__main__":
  main()
