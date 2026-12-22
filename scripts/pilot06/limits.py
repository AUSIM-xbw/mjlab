"""Locate limit and boundary events against the signed P2 configuration."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from benchmark_v1.behavior import spans
from benchmark_v1.common import read, table

from .base import BV, ROOT, N, frozen, wave
from .signals import OUT


def inspect(c):
  bounds = read(ROOT / "bank.json")
  axes = read(BV / "manifests/manifest.json")["axes"]
  ix = np.asarray(bounds["axes"])
  with np.load(wave(c)) as w:
    body = w["body_state"]
    n = min(N, len(body) - 1)
    post = body[1 : n + 1, ix]
    command = w["receipt"][:n, 0]
    low = (post[:, 1] >= 0) & (post[:, 1] < 0.025)
    received = w["admitted"][:n]
    bypass = w["bypass"][:n]
    label = w["valid"][:n].all(1)
    contact = w["contact_mm"][:n] > 0
    ik = w["ik_q"][:n]
    guard = w["guard"][:n]
    yaw = np.where(np.isfinite(ik[:, 0]), abs(ik[:, 0]), 0.0)
    key = dict(id=c["id"], suite=c["suite"], task=c["kind"], difficulty=c["difficulty"])
    bursts = []
    hist = dict(
      key,
      yaw_ik_max=yaw.max(),
      q_ik_finite=np.isfinite(ik).all(1).sum(),
      yaw_above_05=(yaw > 0.500001).sum(),
      main=n,
      received=received.sum(),
      contact=contact.sum(),
      bypass=bypass.sum(),
      guard=guard.sum(),
    )
    for origin, q in [("command", command), ("actual", post)]:
      err = np.maximum(q - bounds["upper"], bounds["lower"] - q)
      mask = err > 1.0e-6
      hit = mask.any(1)
      hist.update(
        {
          origin + "_limit_ticks": hit.sum(),
          origin + "_peak_rad": np.maximum(err.max(), 0),
          origin + "_over_1mrad": (err > 0.001).any(1).sum(),
          origin + "_labelled": (hit & label).sum(),
        }
      )
      for j in np.flatnonzero(mask.any(0)):
        for a, b in spans(mask[:, j]):
          k = int(a + np.argmax(err[a:b, j]))
          face = "lower" if q[k, j] < bounds["lower"][j] else "upper"
          bursts.append(
            dict(
              key,
              signal=origin,
              axis=axes[j],
              start=a,
              end=b,
              peak_tick=k,
              side=face,
              limit=bounds[face][j],
              q=q[k, j],
              excess_rad=err[k, j],
              ms=(b - a) * 5,
              contacts=contact[a:b].sum(),
              low_pitch=low[a:b].sum(),
              braking=guard[a:b].sum(),
              labelled=label[a:b].sum(),
              bypass=bypass[a:b].sum(),
            )
          )
    return hist, bursts


def main():
  with ThreadPoolExecutor(5) as pool:
    results = list(pool.map(inspect, frozen()))
  records = [row for row, events in results]
  events = [e for row, events in results for e in events]
  table(OUT / "limits.csv", records)
  table(OUT / "limit_events.csv", events)
  for side in ("command", "actual"):
    peak = max(records, key=lambda r: r[side + "_peak_rad"])
    print(
      side,
      sum(r[side + "_limit_ticks"] for r in records),
      peak["id"],
      peak[side + "_peak_rad"],
      sorted({e["axis"] for e in events if e["signal"] == side}),
    )


if __name__ == "__main__":
  main()
