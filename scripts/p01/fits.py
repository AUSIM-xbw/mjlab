"""P01-A only. No optimizer or trained network is serialized here."""

from time import monotonic

import numpy as np
import torch
from benchmark_v1.common import save, table
from benchmark_v1.runtime import configure

from .base import JOINTS, REVIEW
from .dataset import MASKS, PARTS, dataset, hash_array
from .model import DIMS, LAMBDA, SEED, components, init, update, weights

BATCH = 2048
LR = 0.0003


def fixed(tags):
  rng = np.random.default_rng(SEED)
  ordinary = ~tags["compressed"]
  tests = {
    "mixed": np.ones(len(ordinary), bool),
    "dynamic": ordinary & tags["dynamic"],
    "still_slow": ordinary & (tags["still"] | tags["slow"]),
    "compressed": ~ordinary,
  }
  return {
    k: rng.choice(np.flatnonzero(v), BATCH, replace=False) for k, v in tests.items()
  }


def grad(net, x, parts, kind, rows):
  modules = [net.trunk, net.head]
  params = [list(m.parameters()) for m in modules]

  def gradients(e):
    q = torch.autograd.grad(
      e, [p for group in params for p in group], retain_graph=True
    )
    return torch.cat([g.flatten() for g in q[: len(params[0])]]), torch.cat(
      [g.flatten() for g in q[len(params[0]) :]]
    )

  pred = net(x[:, :514])

  def entry(name, b, out, subset=None):
    values = components(net, out, b, True, subset=subset)
    assert values is not None
    act, task, hands = values
    ga = gradients(act)
    gj = gradients(task.mean() * LAMBDA)
    for block, g0, g1 in zip(["trunk", "head"], ga, gj, strict=True):
      a = torch.linalg.vector_norm(g0)
      j = torch.linalg.vector_norm(g1)
      rows.append(
        dict(
          arch=net.arch,
          batch=kind,
          denominator=name,
          block=block,
          n=len(b) if subset is None else int(subset.sum()),
          hands=hands,
          L0=act.item(),
          LJp=task[0].item(),
          LJw=task[1].item(),
          g0=a.item(),
          g1=j.item(),
          ratio=(j / a).item(),
          cosine=torch.nn.functional.cosine_similarity(g0, g1, dim=0).item(),
        )
      )
    return ga + gj

  whole = entry("mean", x, pred)
  if kind == "mixed":
    sums = [torch.zeros_like(g) for g in whole]
    for i, part in enumerate(PARTS):
      mask = torch.as_tensor(parts == i, device=x.device)
      v = entry("contribution_" + part, x, pred, mask)
      for total, g in zip(sums, v, strict=True):
        total += g
      entry("mean_" + part, x[mask], pred[mask])
    for s, g in zip(sums, whole, strict=True):
      torch.testing.assert_close(s, g, atol=2e-6, rtol=5e-4)


@torch.no_grad()
def strata(net, train, tags):
  values = []
  n = len(train)
  for j, _part in enumerate(PARTS):
    ix = torch.as_tensor(np.flatnonzero(tags["part"] == j), device=train.device)
    sums = np.zeros(3)
    for ids in ix.split(8192):
      b = train[ids]
      assert torch.isfinite(b[:, 514:530]).all()
      terms = components(net, net(b[:, :514]), b)
      assert terms is not None
      a, t, _ = terms
      sums += torch.cat((a[None], t)).cpu().double().numpy() * len(ids)
    values.append(sums)
  total = np.sum(values, 0)
  for i, part in enumerate(PARTS):
    count = int((tags["part"] == i).sum())
    item = {"arch": net.arch, "stratum": part, "n": count, "fraction": count / n}
    for k, v, t in zip(
      ["action", "p", "omega", "task"],
      [*values[i], values[i][1:].mean()],
      [*total, total[1:].mean()],
      strict=True,
    ):
      item[k + "_mean"] = v / count
      item[k + "_contribution"] = v / n
      item[k + "_fraction"] = v / t
    yield item


@torch.no_grad()
def validation(key, net, x, tags):
  rows = []
  y = x[:, 514:530]
  if net is not None:
    p = torch.cat([net(b[:, :514]) for b in x.split(4096)])
  elif key == "zero":
    p = torch.zeros_like(y)
  else:
    p = x[:, 256:272]
  m = torch.isfinite(y)
  assert torch.isfinite(p).all()
  for kind in ["all", *MASKS]:
    use = (
      m if kind == "all" else m & torch.as_tensor(tags[kind], device=x.device)[:, None]
    )
    row = dict(model=key, kind=kind, ticks=int(use.any(1).sum()), axes=int(use.sum()))
    if row["ticks"]:
      row["rmse"] = float((p[use] - y[use]).double().square().mean().sqrt())
      row["mae"] = float((p[use] - y[use]).double().abs().mean())
      for i, name in enumerate(JOINTS):
        sel = use[:, i]
        row[name] = (
          float((p[sel, i] - y[sel, i]).double().square().mean().sqrt())
          if sel.any()
          else None
        )
    rows.append(row)
  return rows


def fit(net, loss, b, steps=64, lr=LR):
  opt = torch.optim.AdamW(net.parameters(), lr=lr)
  curve = []
  t = monotonic()
  for k in range(steps):
    item = update(net, b, opt, loss)
    assert item
    curve.append(
      dict(arch=net.arch, loss=loss, step=k + 1, elapsed=monotonic() - t, **item)
    )
  assert np.isfinite([list(row.values())[2:] for row in curve]).all()
  assert curve[-1]["total"] < curve[0]["total"]
  return curve


def main():
  configure()
  t = monotonic()
  train, tags = dataset("Train")
  val, test = dataset("Val")
  batches = fixed(tags)
  table(
    REVIEW / "fixed.csv.gz",
    [
      dict(batch=k, order=j, tick_id=tick)
      for k, ix in batches.items()
      for j, tick in enumerate(tags["id"][ix])
    ],
  )
  track = []
  gradients = []
  grouped = []
  paired = []
  for key in ["zero", "copy_previous"]:
    paired += validation(key, None, val, test)
  for arch in DIMS:
    net = init(arch)
    for k, ix in batches.items():
      grad(net, train[ix], tags["part"][ix], k, gradients)
    grouped.extend(strata(net, train, tags))
    origin = weights(net)
    for loss in ["L0", "L1"]:
      net = init(arch)
      assert weights(net) == origin
      curve = fit(net, loss, train[batches["mixed"]])
      end = weights(net)
      assert origin != end
      print(
        arch, loss, curve[0]["total"], curve[-1]["total"], round(monotonic() - t, 2)
      )
      track += curve
      paired += validation(arch + loss, net, val, test)
      table(
        REVIEW / (arch + loss + ".csv"),
        [
          dict(
            step=64,
            arch=arch,
            loss=loss,
            parameters=DIMS[arch],
            start=origin,
            end=end,
            seconds=curve[-1]["elapsed"],
            ticks_s=BATCH * 64 / curve[-1]["elapsed"],
          )
        ],
      )
  for name, rows in [
    ("curves", track),
    ("gradients", gradients),
    ("strata", grouped),
    ("val", paired),
  ]:
    table(REVIEW / (name + ".csv"), rows)
  save(
    REVIEW / "fits.json",
    dict(
      seed=SEED,
      batch=BATCH,
      train=len(train),
      val=len(val),
      order=hash_array(tags["id"]),
      lr=LR,
      weight_decay=0.01,
      lambda_J=LAMBDA,
      steps=64,
      peak_bytes=torch.cuda.max_memory_allocated(),
      elapsed=monotonic() - t,
    ),
  )


if __name__ == "__main__":
  main()
