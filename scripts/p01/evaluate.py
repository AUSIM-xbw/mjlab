"""Use the frozen V1.0.2 inputs, P2 physics, eligibility, lag and scoring implementation."""

import argparse
import os
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from benchmark_v1.behavior import diff, mean
from benchmark_v1.common import (
  checked,
  digest,
  episode,
  load,
  norm,
  read,
  save,
  sha,
  table,
  wavepath,
)
from benchmark_v1.delay import combine, costs, fit, interp, support
from benchmark_v1.runtime import configure, fk_check
from benchmark_v1.score import health, one_case, reduce_scores

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule

from .base import BV, OUT, REVIEW, benchmark
from .features import Kinematics, packets
from .model import init, weights
from .runner import run

QUICK = """570000 730000 S01_neutral S02_L50 S03_x_1Hz S04_fast S05_0.5Hz S06_L S07_R S08_20mm
B3_01_base B3_01_workspace B3_01_speed B3_01_posture B4_far_L B4_conflict_R""".split()
SOURCE = BV / "manifests"
MODEL = "P01"


RESULTS = Path(os.environ["Z"]) / "benchmark"


def plan(m):
  assert m["version"] == "1.0.2"
  rows = []
  for c in m["cases"]:
    ep = episode(SOURCE, c)
    assert len(packets(ep)) == c["samples"]
    rows.append(
      {k: c[k] for k in ("id", "suite", "samples", "ticks", "input_sha256")}
      | dict(quick=c["id"] in QUICK, calibration=c["suite"] == "Calibration8")
    )
  assert (
    len(rows) == 170
    and sum(r["quick"] for r in rows) == 16
    and sum(r["calibration"] for r in rows) == 8
  )
  table(REVIEW / "benchmark.csv", rows)
  return digest(rows)


def record(folder, c, lane, key, g):
  w = lane.w
  # Never pass unqueried, empty IK fields to A2-specific support tests.
  fields = "body_state receipt failed request flags admitted outer_reason host bypass guard contact_mm shoulders waist_nm pre ready source"
  w = {k: w[k] for k in fields.split()}
  p = wavepath(folder, MODEL, c)
  p.parent.mkdir(exist_ok=True, parents=True)
  np.savez_compressed(p, **w)
  m = len(w["request"])
  fk = (
    fk_check(g, w)
    if np.isfinite(w["body_state"]).all()
    else dict(fk_mm=None, fk_deg=None)
  )
  save(
    p.with_suffix(".json"),
    dict(
      ticks=m,
      complete=(m == c["ticks"] and not lane.reason),
      reason=lane.reason,
      teacher_calls=0,
      input_sha256=c["input_sha256"],
      signature=key,
      sha256=sha(p),
      **fk,
    ),
  )


def wave(folder, name, c):
  p = wavepath(folder, name, c)
  z = read(p.with_suffix(".json"))
  assert z["input_sha256"] == c["input_sha256"]
  return load(checked(p, z["sha256"])), z


def calibration(folder, cases, dev):
  fits = []
  complete = True
  for c in cases:
    w, z = wave(folder, MODEL, c)
    complete &= z["complete"]
    valid = support(w, c["samples"])
    if not len(valid):
      continue
    ep = episode(SOURCE, c)
    for j, hand in enumerate(("left", "right")):
      ref = ep.poses[: len(valid), j]
      fk = w["body_state"][:, 38:52].reshape(-1, 2, 7)[:, j]
      loss = costs(ref, fk)
      for i, axis in enumerate(("p", "r")):
        item, _ = fit(loss, ref, valid, i)
        fits.append(dict(id=c["id"], hand=hand, channel=axis, **item))
  table(folder / "fits.csv", fits)
  if not complete or dev:
    return None
  try:
    return combine(fits)["tau_ms"]
  except ValueError:
    return None


def paired(folder, c, limits, tau, dev, tables):
  w, z = wave(folder, MODEL, c)
  a, orig = wave(RESULTS / "L2", "A2", c)
  rule = DetachmentRule.from_config()
  n = c["samples"]
  key = dict(suite=c["suite"], id=c["id"])
  mask, _ = health(w, dict(key, controller=MODEL), limits, n, rule, tables)
  am, _ = health(
    a,
    dict(key, controller="A2"),
    read(RESULTS.parent / "review/limits.json"),
    n,
    rule,
    defaultdict(list),
  )
  m = min(len(am), len(mask))
  use = am[:m] & mask[:m]
  if c["suite"] == "B1":
    use &= np.arange(m) % 4 == 0
  ep = episode(SOURCE, c)
  for j, h in enumerate(["left", "right"]):
    row = dict(
      key,
      hand=h,
      mode="smoke" if dev else "formal",
      planned=n,
      executed=z["ticks"],
      failed=bool(z["reason"]),
      status=z["reason"] or ("short" if dev else "complete"),
      A2_status=orig["reason"] or "complete",
      common=use.sum(),
      tau_student_ms=tau[MODEL],
      aligned="NA" if tau[MODEL] is None or not use.any() else "ok",
    )
    r = ep.poses[:m, j]
    for name, u in [("A2", a), (MODEL, w)]:
      y = u["body_state"][:, 38:52].reshape(-1, 2, 7)[:, j]
      for domain, dt in [("sync", 0), ("aligned", tau[name])]:
        for ch in ["mm", "deg"]:
          row[f"{name}_{domain}_{ch}"] = None
        if not use.any() or dt is None or (domain == "aligned" and tau[MODEL] is None):
          continue
        e = diff(interp(y, m, dt), r)
        for ch, values in zip(["mm", "deg"], e, strict=True):
          row[f"{name}_{domain}_{ch}"] = mean(norm(values[use]))
    yield row


def main():
  p = argparse.ArgumentParser()
  p.add_argument("plan", choices=["smoke", "quick", "full"])
  p.add_argument("--checkpoint", type=Path)
  args = p.parse_args()
  configure()
  t = monotonic()
  m = benchmark()
  fingerprint = plan(m)
  dev = args.plan == "smoke"
  if dev:
    net = init("N1")
  else:
    if not args.checkpoint:
      p.error("Formal evaluation requires --checkpoint")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    assert ck["config"]["scale"] == sha(REVIEW / "scale.json")
    net = init(ck["config"]["group"][:2])
    net.load_state_dict(ck["network"])
  net.eval()
  cal = [c for c in m["cases"] if c["suite"] == "Calibration8"]
  tests = [
    c
    for c in m["cases"]
    if c["suite"] != "Calibration8" and (args.plan == "full" or c["id"] in QUICK)
  ]
  seq = cal + tests
  key = digest([weights(net), fingerprint, args.plan, sha(REVIEW / "scale.json")])
  dest = OUT / "benchmark" / key
  dest.mkdir(exist_ok=True, parents=True)
  g = Kinematics().g
  batch = 24 if dev else 8
  for i in range(0, len(seq), batch):
    chunk = seq[i : i + batch]
    result = run(SOURCE, chunk, net, steps=152 if dev else None)
    for c, lane in zip(chunk, result, strict=True):
      record(dest, c, lane, key, g)
  tau = {
    MODEL: calibration(dest, cal, dev),
    "A2": read(RESULTS / "L2/calibration/A2.json")["tau_ms"],
  }
  limits = dict(
    read(RESULTS.parent / "review/limits.json"), acceleration_rad_s2=[120.0] * 16
  )
  tables = defaultdict(list)
  pairs = [row for c in tests for row in paired(dest, c, limits, tau, dev, tables)]
  folder = REVIEW / "benchmark_smoke" if dev else dest
  table(folder / "paired.csv", pairs)
  table(
    folder / "calibration.csv",
    [
      dict(id=c["id"], **read(wavepath(dest, MODEL, c).with_suffix(".json")))
      for c in cal
    ],
  )
  table(folder / "health.csv", tables["P0_P1"])
  if dev:
    (folder / "delay_fit.csv").write_bytes((dest / "fits.csv").read_bytes())
  if not dev and tau[MODEL] is not None:
    # The A2 wave directory is only read. Teacher and student use separate execution limits.
    link = dest / "waves/A2"
    if not link.exists():
      link.symlink_to(RESULTS / "L2/waves/A2", target_is_directory=True)
    scores = defaultdict(list)
    for c in tests:
      one_case(
        c,
        SOURCE,
        dest,
        ["A2", MODEL],
        tau,
        scores,
        limits,
        DetachmentRule.from_config(),
      )
    reduce_scores(scores, ["A2", MODEL])
    for tab, rows in scores.items():
      table(dest / "scores" / (tab + ".csv.gz"), rows)
  save(
    folder / "endpoint.json",
    dict(
      plan=args.plan,
      version=m["version"],
      tau=tau,
      signature=key,
      roster=fingerprint,
      model=weights(net),
      tests=len(tests),
      calibration=len(cal),
      failed=sum(row["failed"] for row in pairs[::2]),
      seconds=monotonic() - t,
      formal=not dev,
    ),
  )
  print(args.plan, len(pairs), tau)


if __name__ == "__main__":
  main()
