"""Clock, recovery and dual-limit counts from raw records. Index k starts at zero."""

import os
import sys
from pathlib import Path

import numpy as np
from benchmark_v1.common import DT, read, rows, save, sha, table

Z = Path(os.environ["Z"])
P = Z / "review"
root = Z / "pilot06"
bank = read(root / "bank.json")
ax = bank["axes"]
defs = [
  read(Path(os.environ["BENCH"]) / "manifests/manifest.json")["limits"],
  read(P / "limits.json"),
]
limits = [tuple(np.array(d[k]) for k in ("q_lower_rad", "q_upper_rad")) for d in defs]
axes = ["yaw", "pitch", *[f"{s}arm{k}" for s in ("L", "R") for k in range(1, 8)]]
focus = (
  {r["id"] for r in rows(Z / "p01/review/no_labels.csv")}
  | {
    "D3_047",
    "D2_055",
    "D2_073",
    "790000",
    "1320000",
    "S08_60mm",
    "S08_100mm",
    "S08_rot_L",
    "S08_rot_R",
    "S08_pose_L",
    "S08_pose_R",
    "B4_initial_L",
    "B4_initial_R",
  }
  | {f"D4_{i:03}" for i in range(31, 37)}
)


def first(a):
  i = np.flatnonzero(a)
  return int(i[0]) if len(i) else None


def sources(tag):
  if tag == "pilot":
    return [("06", f) for f in sorted((root / "waves/A2").glob("*/*.npz"))]
  if tag == "legacy":
    return [
      (s, f)
      for s in ["validation68", "train68", "standard"]
      for f in sorted((Z / s / "waves").glob("*/*.npz"))
    ]
  return [
    (s, f)
    for s in ["L1", "L2"]
    for f in sorted((Z / "benchmark" / s / "waves").glob("*/*/*.npz"))
  ]


def inspect(group, f):
  meta = read(f.with_suffix(".json"))
  assert meta["sha256"] == sha(f)
  with np.load(f) as stream:
    w = {
      k: stream[k]
      for k in stream.files
      if k
      in (
        "ik_stamp",
        "ik_result",
        "ik_admitted",
        "ik_reason",
        "receipt",
        "body_state",
        "decision_ns",
        "body_state_ns",
        "sequence",
        "feedback_stamp_ns",
        "reference_ns",
        "bypass",
        "reference_count",
        "status",
        "timing_ns",
        "valid",
        "admitted",
        "outer_reason",
        "pre",
        "reference_stamp_ns",
      )
    }
  n = len(w["receipt"])
  assert n == meta["ticks"]
  np.testing.assert_array_equal(w["decision_ns"], np.arange(n) * DT)
  np.testing.assert_array_equal(w["body_state_ns"], np.arange(n + 1) * DT)
  c = w["receipt"]
  assert np.isfinite(c).all() and np.isfinite(w["body_state"]).all()
  key = f.stem
  r = dict(
    group=group,
    suite=meta.get("suite", group),
    id=key,
    model=meta.get("controller", meta.get("model")),
    focus=key in focus or key.startswith("C6_"),
    ticks=n,
    complete=meta["complete"],
    failure=meta.get("failure", meta.get("reason")),
    file=f.relative_to(Z),
    sha256=meta["sha256"],
    input_sha256=meta["input_sha256"],
  )
  if "sequence" in w:
    np.testing.assert_array_equal(np.diff(w["sequence"]), np.ones(n - 1))
    assert (w["feedback_stamp_ns"] == w["decision_ns"][:, None]).all()
  for field in ("reference_ns", "reference_stamp_ns"):
    if field in w:
      times = w[field].reshape(n, -1)
      assert (times <= w["decision_ns"][:, None]).all()
  if "reference_count" in w:
    r["four_node_all"] = int((w["reference_count"] == 4).all(1).sum())
  if "outer_reason" in w:
    r["outer_reject"] = int(np.count_nonzero(w["outer_reason"]))
  if "ik_admitted" in w:
    a = w["ik_admitted"].astype(bool)
    received = w["ik_stamp"] >= 0
    rejected = received & ~a
    j = first(rejected)
    r.update(
      ik_offered=int(received.sum()),
      ik_accepted=int(a.sum()),
      ik_rejected=int(rejected.sum()),
      first_accepted=first(a),
      first_rejected=j,
      recovered_after_first_reject=first(a & (np.arange(len(a)) > j))
      if j is not None
      else None,
      ik3=int((w["ik_result"] == 3).sum()),
    )
    if "ik_reason" in w and j is not None:
      reason = w["ik_reason"][j]
      r["reason"] = reason.decode() if isinstance(reason, bytes) else reason
    if "status" in w:
      r["first_full_tracking"] = first((w["status"] == 1).all(1))
  if "valid" in w:
    r["first_valid_label"] = first(w["valid"].all(1))
    r["main_label_axes"] = int(w["valid"][:4000].sum())
  if "bypass" in w:
    mask = w["bypass"]
    r["bypass"] = int(mask.sum())
    r["hold_q_peak"] = float(np.abs(c[mask, 0] - w["pre"][mask, 0]).max(initial=0))
    r["hold_v_peak"] = float(np.abs(c[mask, 1]).max(initial=0))
    r["hold_a_peak"] = float(np.abs(c[mask, 3]).max(initial=0))
  by = []
  for label, q in (("cmd", c[:, 0]), ("post", w["body_state"][1:, ax])):
    pitch = q[:, 1]
    for field, mask in [
      ("negative", pitch < 0),
      ("low", (pitch >= 0) & (pitch < 0.025)),
      ("over_08", pitch > 0.8),
    ]:
      r[label + "_" + field] = int(mask.sum())
    r[label + "_min_pitch"] = float(pitch.min())
    r[label + "_max_pitch"] = float(pitch.max())
    for layer, (lo, hi) in zip(["P1", "P2"], limits, strict=True):
      gap = np.maximum(lo - q, q - hi)
      breach = gap > 1e-6
      r[label + "_" + layer + "_ticks"] = int(breach.any(1).sum())
      for i in np.flatnonzero(breach.any(0)):
        mask = breach[:, i]
        by.append(
          dict(
            group=group,
            model=r["model"],
            id=key,
            signal=label,
            limits=layer,
            joint=axes[i],
            ticks=int(mask.sum()),
            first=first(mask),
            last=int(np.flatnonzero(mask)[-1]),
            peak_k=int(gap[:, i].argmax()),
            excess_rad=float(gap[:, i].max()),
            min_q=float(q[:, i].min()),
            max_q=float(q[:, i].max()),
          )
        )
  return r, by, w.get("timing_ns")


def main(tag):
  inputs = sources(tag)
  records = []
  events = []
  costs = []
  for group, f in inputs:
    r, e, c = inspect(group, f)
    records.append(r)
    events.extend(e)
    if c is not None:
      costs.append(c)
    if len(records) % 60 == 0:
      print(tag, len(records))
  assert len(records) == dict(pilot=360, legacy=161, benchmark=576)[tag]
  table(P / (tag + "-ledger.csv"), records)
  table(P / (tag + "-focus.csv"), [r for r in records if r["focus"]])
  if events:
    table(P / (tag + "-excess.csv"), events)
  if costs:
    c = np.concatenate(costs, axis=0)
    save(
      P / "pilot-cost.json",
      {
        key: dict(
          n=len(x),
          unit="us",
          mean=x.mean() / 1e3,
          p50=np.median(x) / 1e3,
          p95=np.quantile(x, 0.95) / 1e3,
          p99=np.quantile(x, 0.99) / 1e3,
          max=x.max() / 1e3,
          over_5ms=int((x > DT).sum()),
        )
        for key, x in [
          ("teacher", c[:, 0]),
          ("executor_commit", c[:, 1]),
          ("lane_total", c.sum(1)),
        ]
      },
    )
  print("verified", tag, len(records), sum(r["ticks"] for r in records))


if __name__ == "__main__":
  main(sys.argv[1])
