"""Offline action distributions. Temporary scratch is removed at the end of this stage."""

import argparse
import multiprocessing as mp
import tempfile
from pathlib import Path

import numpy as np
from benchmark_v1.behavior import rms
from benchmark_v1.common import read, save, sha, table

from mjlab.tasks.mz2603_distillation.commands import AXES, JOINT_NAMES

from .base import ROOT, N, frozen
from .signals import OUT, data, strata

scratch: Path
corpus: list
valid: np.ndarray
exact: np.ndarray
groups: dict


def load_one(pair):
  i, c = pair
  p, w, _ = data(c)
  n = min(N, len(w["main"]))
  v = np.stack([strata(p[:, h])[0] for h in (0, 1)]).max(0)[:n]
  stationary = (v <= 1.0e-5).all(1)
  slow = (v[:, 0] > 1.0e-5) & (v[:, 0] < 20) & (v[:, 1] < 5)
  still = (np.arange(n) >= 40) & stationary
  valid = w["valid"][:n]
  req = w["raw"][:n]
  app = w["receipt"][:n, 3]
  prev = w["pre"][:n, 2]
  phys = np.diff(w["body_state"][: n + 1, 19 + AXES], axis=0) * 200
  buf = np.memmap(scratch, mode="r+", dtype="f8", shape=(16, 4, len(corpus), N))
  buf[:, :, i, :n] = np.stack([req, app, prev, phys], 1).transpose(2, 1, 0)
  buf[:, :, i, n:] = np.nan
  masks = np.packbits(np.stack([valid, w["exact"][:n]], 2), axis=0)
  hot = []
  for j, axis in enumerate(JOINT_NAMES):
    for what, vals, use in [
      ("absolute", np.abs(req[:, j]), valid[:, j]),
      ("correction", np.abs(app[:, j] - req[:, j]), valid[:, j]),
      (
        "change",
        np.r_[0, np.abs(np.diff(req[:, j]))],
        np.r_[False, valid[1:, j] & valid[:-1, j]],
      ),
    ]:
      if use.any():
        peak = int(np.argmax(np.where(use, vals, -1)))
        hot.append(
          dict(
            id=c["id"],
            suite=c["suite"],
            task=c["kind"],
            axis=axis,
            event=what,
            tick=peak,
            start=max(0, peak - 10),
            end=min(n, peak + 11),
            peak=vals[peak],
            req=req[peak, j],
            app=app[peak, j],
            prev_app=prev[peak, j],
            measured_accel=phys[peak, j],
            valid=use.sum(),
          )
        )
  return i, n, masks, still, slow, hot


def stats(v, t, cap):
  if not v.size:
    return dict(n=0)
  z = np.abs(v)
  q = np.percentile(z, [50, 90, 95, 99])
  top = max(1, int(np.ceil(0.01 * len(v))))
  sumsq = v @ v
  return dict(
    n=len(v),
    mean=v.mean(),
    rms=np.sqrt(sumsq / len(v)),
    abs_p50=q[0],
    abs_p90=q[1],
    abs_p95=q[2],
    abs_p99=q[3],
    abs_max=z.max(),
    cap=cap,
    near_cap=(z >= 0.95 * cap).mean(),
    nonzero=(z > 1.0e-6).mean(),
    sum_sq=sumsq,
    top1_n=top,
    top1_sq_fraction=(np.partition(z, len(z) - top)[-top:] ** 2).sum() / sumsq
    if sumsq
    else None,
    adjacent_n=len(t),
    adjacent_rms=rms(t),
    adjacent_max=np.abs(t).max() if len(t) else None,
    adjacent_abs_p99=np.percentile(np.abs(t), 99) if len(t) else None,
  )


def report(ix):
  caps = read(ROOT / "bank.json")["amax"]
  name, j = ix
  group = "axis" if isinstance(j, int) else "scale"
  if isinstance(j, int):
    j = [j]
  bound = caps[j[0]]
  assert all(caps[k] == bound for k in j)
  result = []
  base = []
  buf = np.memmap(scratch, mode="r", dtype="f8", shape=(16, 4, len(corpus), N))
  req, app, prev, phys = (buf[j, k] for k in range(4))
  for mode in ("valid", "exact"):
    good = (valid if mode == "valid" else exact)[j]
    for split, tag in groups.items():
      if mode == "exact" and split not in ("all", "D2", "D3", "D4", "still", "slow"):
        continue
      mask = good & tag
      key = dict(scope=split, mode=mode, unit=group, axis=name)
      if not mask.any():
        result.append(dict(key, signal="request", n=0))
        continue
      adj = mask[:, :, 1:] & mask[:, :, :-1]

      def delta(z, adj=adj):
        return z[:, :, 1:][adj] - z[:, :, :-1][adj]

      x, y = req[mask], app[mask]
      m, n = delta(req), delta(app)
      for signal, u, t in [
        ("request", x, m),
        ("applied", y, n),
        ("applied_minus_request", y - x, n - m),
      ]:
        result.append(dict(key, signal=signal, **stats(u, t, bound)))
      pred = prev[mask]
      ok = np.isfinite(pred)
      a = phys[mask]
      finite = np.isfinite(a)
      base.append(
        dict(
          key,
          valid=len(x),
          n=ok.sum(),
          zero_rms=rms(x[ok]),
          zero_mae=np.abs(x[ok]).mean(),
          continue_rms=rms(pred[ok] - x[ok]),
          continue_mae=np.abs(pred[ok] - x[ok]).mean(),
          mean_request=x.mean(),
          measured_n=finite.sum(),
          measured_rms=rms(a[finite]),
          measured_minus_app_rms=rms(a[finite] - y[finite]),
          measured_minus_req_rms=rms(a[finite] - x[finite]),
        )
      )
  return result, base


def main():
  global scratch, corpus, valid, exact, groups
  arg = argparse.ArgumentParser()
  arg.add_argument("--workers", default=4, type=int)
  opts = arg.parse_args()
  OUT.mkdir(exist_ok=True)
  corpus = frozen()
  m = len(corpus)
  hot = []
  valid = np.zeros((16, m, N), bool)
  exact = np.zeros_like(valid)
  still = np.zeros((m, N), bool)
  slow = np.zeros_like(still)
  units = (
    list(zip(JOINT_NAMES, range(16), strict=True))
    + [("yaw", [0]), ("pitch", [1])]
    + [(f"arm{j + 1}", [j + 2, j + 9]) for j in range(7)]
  )
  with tempfile.TemporaryDirectory(dir=ROOT) as d:
    scratch = Path(d) / "working.bin"
    with scratch.open("wb") as file:
      file.truncate(16 * 4 * m * N * 8)
    with mp.get_context("fork").Pool(opts.workers) as pool:
      for k, (i, n, p, a, b, c) in enumerate(
        pool.imap_unordered(load_one, enumerate(corpus))
      ):
        mask = np.unpackbits(p, count=n, axis=0).astype(bool)
        valid[:, i, :n] = mask[:, :, 0].T
        exact[:, i, :n] = mask[:, :, 1].T
        still[i, :n] = a
        slow[i, :n] = b
        hot.extend(c)
        if (k + 1) % 30 == 0:
          print("read", k + 1, flush=True)

    def subset(field, val):
      return np.array([x[field] == val for x in corpus])[:, None]

    groups = {"all": np.ones((m, 1), bool), "still": still, "slow": slow}
    for field in ("suite", "kind", "difficulty"):
      groups.update({v: subset(field, v) for v in sorted({x[field] for x in corpus})})
    rows = []
    baseline = []
    with mp.get_context("fork").Pool(opts.workers) as pool:
      for result, control in pool.imap(report, units):
        print("stats", result[0]["axis"], flush=True)
        rows.extend(result)
        baseline.extend(control)
    table(OUT / "action_stats.csv", rows)
    table(OUT / "baselines.csv", baseline)
    table(
      OUT / "action_peaks.csv.gz",
      sorted(hot, key=lambda x: (x["id"], x["axis"], x["event"])),
    )
    save(
      OUT / "action_check.json",
      dict(
        full=int(valid.all(0).sum()),
        axis_ticks=int(valid.sum()),
        exact=int(exact.sum()),
        basis="overlapping diagnostic subsets",
        source=sha(ROOT / "manifest.json"),
      ),
    )


if __name__ == "__main__":
  main()
