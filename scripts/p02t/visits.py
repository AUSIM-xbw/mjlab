"""Audit executed ticks and actual round draws. Compare on common hand support."""

import sys
from collections import defaultdict

import numpy as np
from benchmark_v1.behavior import first, mean, rms
from benchmark_v1.common import checked, read, rows, save, table
from p01.base import DEPS
from p01.dataset import hash_array
from p01b import online
from p02.base import cases_of, stage

from .core import BC, ENDS, OUT, TT, checkpoint

DST = OUT / "online"


def compare(t, g, uid, x, y):
  n = min(len(x["label"]), len(y["label"]))
  axis = x["axis"][:n] & y["axis"][:n]
  for j, hand in enumerate(("left", "right")):
    cols = DEPS[j]
    both = axis[:, cols].all(1)
    for r, z in enumerate((x, y), 1):
      own = z["axis"][:, cols].all(1)
      entry = dict(
        group=g,
        id=uid,
        hand=hand,
        round=r,
        ticks=len(own),
        overlap=n,
        own=own.sum(),
        common=both.sum(),
        lost=own.sum() - both.sum(),
        common_axes=axis[:, cols].sum(),
        first_action=first(z["ready"]),
        first_label=first(own),
      )
      for unit in ("mm", "deg"):
        v = z[hand + "_" + unit]
        entry["observed_" + unit] = mean(v)
        entry["own_" + unit] = mean(v[own])
        entry["common_" + unit] = mean(v[:n][both])
        entry["common_late_" + unit] = mean(v[:n][2000:][both[2000:]])
      entry["common_axis_rmse"] = rms(z["error"][:n, cols][axis[:, cols]])
      entry["common_applied_rms"] = rms(z["cmd"][:n, cols][both])
      t["paired180"].append(entry)


def audit(g):
  online.PB = TT
  rounds = [TT / "online" / g / f"round{r}" for r in (1, 2)]
  frozen = read(checkpoint(g, "DA", ENDS[1]).with_suffix(".json"))["online"]
  cases = cases_of("B01")
  common = set.intersection(
    *[{m["id"] for m in rows(DST / f"R{r}.csv")} for r in (1, 2)]
  )
  assert len(common) == 180
  seen = {}
  t = defaultdict(list)
  for r, root in enumerate(rounds, 1):
    src = frozen[str(r)]
    doc = read(checked(root / "index.json", src["source"]))
    a, k = ("BC", BC) if r == 1 else ("DA", ENDS[0])
    assert doc["model"] == read(checkpoint(g, a, k).with_suffix(".json"))["sha256"]
    ids = np.load(checked(root / "ids.npy", doc["ids"]))
    order = np.load(root / "order.npy")
    assert hash_array(order) == src["order"] and len(ids) == doc["samples"]
    assert len(order) == 8192 * (1280 if r == 1 else 768)
    consumed = 0
    subsets = (
      [(1, order[: 8192 * 1024]), (2, order[8192 * 1024 :])] if r == 1 else [(2, order)]
    )
    for segment, seq in [*subsets, ("total", order)]:
      repeats = np.bincount(seq, minlength=len(ids))
      assert len(repeats) == len(ids) and np.ptp(repeats) <= (
        2 if r == 1 and segment == 2 else 1
      )
      t["exposure"].append(
        dict(
          group=g,
          pool=r,
          segment=segment,
          valid=len(ids),
          draws=len(seq),
          unique=np.count_nonzero(repeats),
          unseen=(repeats == 0).sum(),
          revisited=len(seq) - np.count_nonzero(repeats),
          minimum=np.min(repeats),
          maximum=np.max(repeats),
          late_draws=(ids[seq] % 4000 >= 2000).sum(),
          order=hash_array(seq),
        )
      )
    for m in doc["cases"]:
      uid = m["id"]
      i = m["index"]
      c = cases[i]
      assert uid == c["id"] and m["q0_digest"] == c["q0_digest"]
      assert m["shadow_queries"] == m["commits"] and not m["wrong_receipts"]
      record = dict(c, index=i, input=str(stage("B01") / c["input"]))
      z = online.process(g, r, record, m, t)
      valid = z["label"]
      n = int(valid.sum())
      np.testing.assert_array_equal(
        ids[consumed : consumed + n], 4000 * i + np.flatnonzero(valid)
      )
      consumed += n
      t["events"].append(
        dict(
          group=g,
          round=r,
          id=uid,
          shared=uid in common,
          first_unlabelled=first(~valid),
          first_ready_unlabelled=first(z["ready"] & ~valid),
          first_reject=first(~z["accepted"]),
          first_bypass=first(z["bypass"]),
          valid_first=valid[:2000].sum(),
          valid_last=valid[2000:].sum(),
          executed_last=len(valid[2000:]),
          termination=m["termination"],
          terminal_k=m["terminal_k"],
          resync=m["resync"],
        )
      )
      if uid in common:
        if r == 1:
          seen[uid] = z
        else:
          compare(t, g, uid, seen.pop(uid), z)
    assert consumed == len(ids)
    print("AUDIT", g, r, consumed)
  assert not seen and len(t["paired180"]) == 720
  for label, data in t.items():
    if data:
      table(DST / g / (label + ".csv.gz"), data)
  save(DST / g / "audit.json", {k: len(d) for k, d in t.items()})


if __name__ == "__main__":
  for group in sys.argv[1:]:
    audit(group)
