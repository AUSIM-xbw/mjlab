"""Select short, inspectable source-time windows without changing the evaluations."""

from urllib.parse import urlencode

import numpy as np
from benchmark_v1.common import HANDS, episode, load, rows, table, wavepath
from p01.base import AX, benchmark
from p01.evaluate import MODEL
from p01b.common import A2, SOURCE

from .core import BC, ENDS, ORDER, OUT, TT, name

DEST = OUT / "clips"


def frame(tag, uid):
  return load(TT / "scores" / tag / "frames" / (uid + ".npz"))


def compare(tag, ref, cases):
  records = []
  for uid, c in cases.items():
    hz = 4 if c["suite"] == "B1" else 1
    x, y = frame(tag, uid), frame(ref, uid)
    valid = x["ok"] & y["ok"]
    source = np.arange(0, len(valid), hz)
    good = valid[source]
    width = 100 // hz
    if len(good) < width:
      continue
    sel = np.flatnonzero(
      np.convolve(good.astype("i4"), np.ones(width, "i4"), "valid") == width
    )
    # A final B1 phase can be complete while the 200 Hz tail is short.
    sel = sel[source[sel] + 100 <= len(valid)]
    if not len(sel):
      continue
    for h, hand in enumerate(HANDS):
      diff = x["sync"][source, h, 0] - y["sync"][source, h, 0]
      avg = np.convolve(diff, np.ones(width) / width, "valid")[sel]
      assert np.isfinite(avg).all()
      for k in np.unique(
        [np.argmin(avg), np.argmax(avg), np.argmin(abs(avg - np.median(avg)))]
      ):
        records.append(
          dict(
            id=uid,
            hand=hand,
            start=int(source[sel[k]]),
            end=int(source[sel[k]]) + 100,
            primary_hz=200 // hz,
            delta_mm=float(avg[k]),
            tag=tag,
            other=ref,
          )
        )
  return records


def failure(tags, cases):
  options = []
  for tag in tags:
    for c in rows(OUT / "benchmark" / tag / "runs.csv"):
      uid = c["id"]
      if uid not in cases:
        continue
      reason = c["reason"]
      priority = 0
      tick = None
      if reason:
        tick = int(c["termination_k"])
      else:
        f = wavepath(TT / "replays" / tag, MODEL, c)
        with np.load(f) as z:
          a = z["admitted"][: cases[uid]["samples"]]
          rejected = np.flatnonzero(~a)
          if not len(rejected):
            continue
          tick = int(rejected[0])
          reason = "no_admission" if not a.any() else "packet_rejected"
          priority = 1 if not a.any() else 2
      options.append((priority, tick, uid, tag, reason))
  if not options:
    return []
  _, k, uid, tag, reason = min(options)
  x = frame(tag, uid)
  pivot = min(k, int(x["observed"].sum()) - 1)
  h = int(np.argmax(x["sync"][pivot, :, 0]))
  return [
    dict(
      rule="failure",
      id=uid,
      hand=HANDS[h],
      start=max(0, pivot - 80),
      end=min(cases[uid]["samples"], max(100, pivot + 20)),
      primary_hz=50 if cases[uid]["suite"] == "B1" else 200,
      tag=tag,
      other=next(t for t in tags if t != tag),
      event=reason,
      event_k=k,
    )
  ]


def vector(label, x):
  return {label + str(i): float(z) for i, z in enumerate(x)}


def export(meta, c):
  uid = meta["id"]
  h = HANDS.index(meta["hand"])
  lo, hi = meta["start"], meta["end"]
  ep = episode(SOURCE, c)
  results = []
  for tag in [meta["tag"], meta["other"], "A2"]:
    a = frame(tag, uid)
    file = wavepath(
      A2 if tag == "A2" else TT / "replays" / tag, "A2" if tag == "A2" else MODEL, c
    )
    with np.load(file) as z:
      arr = {
        k: z[k][lo:hi]
        for k in ("admitted", "bypass", "guard", "body_state", "receipt", "request")
      }
    for i, k in enumerate(range(lo, hi)):
      item = dict(
        id=uid,
        model=tag,
        k=k,
        ms=k * 5,
        hand=meta["hand"],
        primary=(c["suite"] != "B1" or not k % 4),
        own=bool(a["ok"][k]),
        observed=bool(a["observed"][k]),
        **vector("target", ep.poses[k, h]),
      )
      if i < len(arr["request"]) and a["observed"][k]:
        item.update(
          admitted=arr["admitted"][i],
          bypass=arr["bypass"][i],
          guard=arr["guard"][i],
          sync_mm=a["sync"][k, h, 0],
          sync_deg=a["sync"][k, h, 1],
          **vector("fk", a["fk"][k, h]),
          **vector("q", arr["body_state"][i, AX]),
          **vector("req", arr["request"][i]),
          **vector("applied", arr["receipt"][i, 3]),
        )
      results.append(item)
  return results


def main():
  cases = {c["id"]: c for c in benchmark()["cases"] if c["suite"] != "Calibration8"}
  picks = []
  for group in ORDER:
    tags = [
      name(group, "DA", ENDS[-1]),
      name(group, "BCplus", ENDS[-1]),
      name(group, "BC", BC),
    ]
    records = compare(*tags[:2], cases)
    median = np.median([r["delta_mm"] for r in records])
    low = min(records, key=lambda v: v["delta_mm"])
    high = max(records, key=lambda v: v["delta_mm"])
    chosen = [
      dict(min(records, key=lambda v: abs(v["delta_mm"] - median)), rule="typical")
    ]
    if low["delta_mm"] < 0:
      chosen.append(dict(low, rule="improved"))
    if high["delta_mm"] > 0:
      chosen.append(dict(high, rule="degraded"))
    chosen.extend(failure(tags, cases))
    for m in chosen:
      k = (int(m["start"]) + int(m["end"])) // 2
      key = group + "-" + m["rule"] + ".csv.gz"
      query = urlencode({i: m[i] for i in ("id", "tag", "other")} | {"k": k})
      table(DEST / key, export(m, cases[m["id"]]))
      picks.append(
        dict(group=group, **m, table=key, viewer="http://127.0.0.1:8767/?" + query)
      )
    print("CLIPS", group, len(chosen))
  table(DEST / "index.csv", picks)


if __name__ == "__main__":
  main()
