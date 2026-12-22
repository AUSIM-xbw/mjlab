"""Reconstruct one contiguous P01-style input segment and its native supervision."""

import argparse

import numpy as np
from benchmark_v1.common import read
from p01.features import Kinematics

from .base import DT, ROOT, N, cases_of, packed, stage
from .forks import extract
from .records import branch, history_case, load, pre, wave
from .validate import features, trajectory


def segment(uid, sign, start, stop):
  key = uid.split("-")[0]
  root = stage(key)
  records = cases_of(key)
  d = {c["id"]: (c, i) for i, c in enumerate(records)}
  aid = None
  if uid in d:
    c, index = d[uid]
    start_k = 0
  else:
    aid = next(a for a in read(root / "anchors.json")["anchors"] if a["id"] == uid)
    c, index = d[aid["parent"]]
    start_k = aid["k"]
  base = load(wave(history_case(c, aid)), check=True)
  body, receipt = trajectory(base, aid, sign)
  stage_wave = base if aid is None else extract(load(branch(aid), check=True), sign)
  lo = start_k + start
  hi = min(start_k + stop, N, len(receipt))
  if not 0 <= start or lo >= hi:
    raise ValueError("empty window")
  ticks = np.arange(lo, hi)
  local = ticks - start_k
  axis = stage_wave["axis"][local]
  x = np.full((len(ticks), 514), np.nan, "f4")
  jac = np.full((len(ticks), 2, 6, 9), np.nan, "f4")
  for i, feature, j in features(c, body, receipt, set(ticks), Kinematics()):
    if feature is not None:
      x[i - lo], jac[i - lo] = feature, j
  assert np.isfinite(x[axis.any(1)]).all()
  raw = stage_wave["raw"][local]
  w = dict(
    x=x,
    jacobian=jac,
    axis=axis,
    hand=stage_wave["hand"][local],
    raw=raw,
    label=np.where(axis, raw, np.nan),
    pre=pre(dict(receipt=receipt, body_state=body))[ticks],
    receipt=receipt[ticks],
    body_state=body[lo : hi + 1],
    physical_ns=np.arange(lo, hi + 1) * DT,
    start_ns=(ticks - 5) * DT,
    endpoint_ns=(ticks - 4) * DT,
    source_tick=ticks,
    packets=np.maximum(ticks[:, None] - np.arange(8, -1, -1), 0),
    local_tick=local,
  )
  for f in [
    "reason",
    "ready",
    "admitted",
    "ik_admitted",
    "ik_result",
    "ik_reason",
    "ik_stamp",
    "command_valid",
    "bypass",
    "status",
    "reference_count",
    "reference_position",
    "reference_velocity",
    "reference_stamp_ns",
    "ref_class",
    "drive",
    "flags",
  ]:
    if f in stage_wave:
      a = stage_wave[f][local]
      if f in ("reference_count", "reference_stamp_ns"):
        a = np.broadcast_to(a, (len(a), 16, *a.shape[2:]))
      w[f] = a
  if aid is not None:
    w.update(
      injection=local < aid["length"], direction=aid["direction"], strength=aid["r"]
    )
    assert not axis[w["injection"]].any()
  else:
    p = root / "statistics/native" / f"{index // 60:04}" / "support.npz.zst"
    w.update(evaluable=load(p)["own"][index % 60, ticks])
  return w


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("uid")
  ap.add_argument("--sign", choices=["zero", "plus", "minus"], default="plus")
  ap.add_argument("--start", type=int, default=0)
  ap.add_argument("--stop", type=int, default=N)
  args = ap.parse_args()
  w = segment(args.uid, args.sign, args.start, args.stop)
  path = ROOT / "extract" / f"{args.uid}-{args.sign}-{args.start}-{args.stop}.npz"
  print(path, packed(path, **w), w["x"].shape, w["axis"].sum())


if __name__ == "__main__":
  main()
