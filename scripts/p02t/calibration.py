"""Read calibration waves again and retain the 151-point identifiability evidence."""

import sys
from collections import Counter

import numpy as np
from benchmark_v1.common import (
  HANDS,
  checked,
  episode,
  load,
  read,
  rows,
  save,
  table,
  wavepath,
)
from benchmark_v1.delay import combine, costs, fit, support
from p01.base import benchmark
from p01.evaluate import MODEL
from p01b.common import A2, SOURCE

from .core import OUT, TT, endpoints, full, name

DEST = OUT / "benchmark"


def check(tag, cases):
  ref = tag in ("A2", "H50")
  base = A2 if ref else TT / "replays" / tag
  folder = base / "calibration" if ref else DEST / tag
  fits = rows(folder / (tag + "-fits.csv" if ref else "calibration.csv"))
  declared = read(folder / (tag + ".json" if ref else "endpoint.json"))["tau_ms"]
  records = {(m["id"], m["hand"], m["channel"]): m for m in fits}
  raw = []
  details = []
  complete = True
  for c in cases:
    p = wavepath(base, tag if ref else MODEL, c)
    m = read(p.with_suffix(".json"))
    complete &= m["complete"]
    z = load(checked(p, m["sha256"]))
    mask = support(z, c["samples"])
    ep = episode(SOURCE, c)
    for h, hand in enumerate(HANDS):
      goal = ep.poses[: len(mask), h]
      fk = z["body_state"][:, 38:52].reshape(-1, 2, 7)[:, h]
      loss = costs(goal, fk) if len(mask) else None
      for j, channel in enumerate(("p", "r")):
        key = c["id"], hand, channel
        a = {} if not len(mask) else records[key]
        if loss is None:
          result, curve = dict(status="no_support", ms=None, n=0), None
        else:
          result, curve = fit(loss, goal, mask, j)
          assert result["status"] == a["status"] and result["n"] == int(a["n"])
          assert result["ms"] == (float(a["ms"]) if a["ms"] else None)
          if result["loss"] is not None:
            np.testing.assert_allclose(
              result["loss"], float(a["loss"]), rtol=1e-9, atol=1e-10
            )
        raw.append(dict(id=c["id"], hand=hand, channel=channel, **result))
        details.append(
          dict(
            endpoint=tag,
            **raw[-1],
            grid_min=int(curve.argmin()) if curve is not None else None,
            **(
              {f"lag_{k}": v for k, v in enumerate(curve)} if curve is not None else {}
            ),
          )
        )
  try:
    actual = combine(raw)["tau_ms"] if complete else None
  except ValueError:
    actual = None
  assert declared == actual
  missing = [
    hand + "_" + channel
    for hand in HANDS
    for channel in ("p", "r")
    if not any(
      x["hand"] == hand and x["channel"] == channel and x["ms"] is not None for x in raw
    )
  ]
  result = dict(
    endpoint=tag,
    complete=complete,
    tau_ms=actual,
    missing=" ".join(missing),
    edge_zero=sum(d["grid_min"] == 0 and d["status"] == "edge" for d in details),
    edge_150=sum(d["grid_min"] == 150 and d["status"] == "edge" for d in details),
    **Counter(str(x["status"]) for x in raw),
  )
  print("GRID", tag, actual, missing)
  return result, details


def main():
  scope = sys.argv[1]
  assert scope in ("quick", "full")
  tags = [name(*s) for s in endpoints() if full(*s[1:]) == (scope == "full")]
  if scope == "quick":
    tags = ["A2", "H50", *tags]
  cases = [c for c in benchmark()["cases"] if c["suite"] == "Calibration8"]
  summaries = []
  curves = []
  for tag in tags:
    status, each = check(tag, cases)
    summaries.append(status)
    curves.extend(each)
  assert len(curves) == 32 * len(tags)
  table(DEST / f"{scope}-lag-grid.csv.gz", curves)
  table(DEST / f"{scope}-lag-status.csv", summaries)
  save(
    DEST / f"{scope}-lag-recheck.json",
    dict(
      verified=tags,
      grid_ms=[0, 150, 1],
      statuses=Counter(
        x["status"] for x in curves if x["endpoint"] not in ("A2", "H50")
      ),
    ),
  )


if __name__ == "__main__":
  main()
