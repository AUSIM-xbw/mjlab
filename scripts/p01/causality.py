"""Compare cached FP32 samples to a stream reconstructed solely from past receipts."""

import numpy as np
from benchmark_v1.common import episode, table
from pilot06.base import ROOT
from pilot06.signals import data

from .base import AX, REVIEW, manifest, path
from .features import Kinematics, Observer, packets

SLOTS = {
  "target": (0, 162),
  "actual": (162, 224),
  "command": (224, 290),
  "short": (290, 482),
  "long": (482, 514),
}


def first(x):
  i = np.flatnonzero(x)
  return int(i[0]) if len(i) else None


def replay(g, c, stop, save_slots):
  p, w, _ = data(c)
  ep = episode(ROOT, c)
  ref = packets(ep)
  check = np.load(path(c["id"]), mmap_mode="r")
  obs = Observer(g)
  xs = np.full((stop, 514), np.nan)
  for k in range(stop):
    prev = (
      w["receipt"][k - 1, [0, 1, 3]]
      if k
      else np.stack((w["body_state"][0, AX], np.zeros(16), np.zeros(16)))
    )
    x, j = obs.step(ref[k], w["body_state"][k], prev)
    if x is not None:
      xs[k] = x
      np.testing.assert_array_equal(j.astype("f4").ravel(), check[k, 530:])
      np.testing.assert_array_equal(x[:162], ref[obs.window.sources].ravel())
      for i in (1, 2, 3, 4):
        j0 = max(0, k - i)
        old = w["body_state"][j0]
        a = w["receipt"][j0 - 1, 3] if j0 else np.zeros(16)
        np.testing.assert_array_equal(
          x[290 + 48 * (i - 1) : 290 + 48 * i], np.r_[old[AX], old[19 + AX], a]
        )
      for i, off in [(12, 482), (40, 498)]:
        np.testing.assert_array_equal(
          x[off : off + 16], w["body_state"][max(0, k - i), AX]
        )
    if (
      k < 10
      or k in (12, 39, 40, 41)
      or 524 <= k < 538
      or (c["id"] == "D4_036" and stop - 48 <= k < stop - 24)
    ):
      src = obs.window.sources if x is not None else np.full(9, -1)
      save_slots.append(
        dict(
          id=c["id"],
          k=k,
          gate=obs.window.reason,
          ready=x is not None,
          bypass=obs.window.bypass(k),
          source=" ".join(map(str, src)),
          qv_indices=str([max(0, k - i) for i in (0, 1, 2, 3, 4, 12, 40)]),
          receipt_indices=str([max(-1, k - i - 1) for i in range(5)]),
          prev_a=prev[2].tolist(),
          raw_A2=w["raw"][k].tolist(),
          app=w["receipt"][k, 3].tolist(),
        )
      )
  np.testing.assert_array_equal(xs.astype("f4"), check[:stop, :514])
  rows = []
  for name, (a, b) in SLOTS.items():
    valid = np.isfinite(xs[:, a])
    diff = abs(xs[valid, a:b] - check[:stop, :514][valid, a:b])
    rows.append(
      dict(
        id=c["id"],
        group=name,
        n=stop,
        ready=valid.sum(),
        start=first(valid),
        fp64_to_fp32=diff.max(),
        abs_max_fp32=0,
        first_mismatch=None,
      )
    )
  return xs, p, w, rows


def mutations(g, c, cut):
  _, w, _ = data(c)
  rows = []
  for kind in ("future_target", "current_receipt", "next_feedback", "future_all"):
    q = w["body_state"].copy()
    a = w["receipt"].copy()
    ep = episode(ROOT, c)
    if kind in ("future_target", "future_all"):
      ep.poses[cut + 1 :, :2, 1] += 0.001
    if kind in ("current_receipt", "future_all"):
      a[cut, 3] += 0.125
    if kind in ("next_feedback", "future_all"):
      q[cut + 1, AX] += 0.0001
    observer = Observer(g)
    ref = packets(ep)
    check = np.load(path(c["id"]), mmap_mode="r")
    difference = []
    for k in range(cut + 2):
      pre = a[k - 1, [0, 1, 3]] if k else w["pre"][0]
      x, _ = observer.step(ref[k], q[k], pre)
      expected = check[k, :514]
      if x is None:
        assert np.isnan(expected).all()
        difference.append(0.0)
      else:
        difference.append(float(abs(x.astype("f4") - expected).max()))
    assert max(difference[:-1]) == 0 and difference[-1] > 0, (kind, c["id"], cut)
    rows.append(
      dict(
        id=c["id"],
        k=cut,
        kind=kind,
        max_through_k=max(difference[:-1]),
        first=first(difference),
        next_max=difference[-1],
      )
    )
  return rows


def gap(g, c):
  _, w, _ = data(c)
  p = packets(episode(ROOT, c))
  states = w["body_state"]
  rows = []
  stream = Observer(g)
  for k in range(67):
    a = p[k].copy()
    if k < 13:
      a[0] = np.nan
    if k == 18:
      a[1] = np.nan
    if k == 20:
      a[0, 0] += 0.023
    x, _ = stream.step(None if 26 <= k <= 57 else a, states[k], w["pre"][k])
    b = stream.window
    rows.append(
      dict(
        k=k,
        ready=x is not None,
        reason=b.reason,
        bypass=b.bypass(k),
        indices=str(b.sources.tolist()) if x is not None else None,
      )
    )
    if k == 5:
      assert b.initial is not None
      np.testing.assert_array_equal(x[144:153], b.initial[0])
    if k == 18:
      np.testing.assert_array_equal(x[153:162], p[17, 1])
  assert rows[20]["reason"] == rows[21]["reason"] == "adjacent"
  assert all(x["bypass"] for x in rows[30:58])
  assert not any(x["ready"] for x in rows[20:63]) and rows[63]["ready"]
  assert rows[63]["indices"] == str([58, 58, 58, 58, 59, 60, 61, 62, 63])
  table(REVIEW / "gap.csv", rows)


def main():
  g = Kinematics()
  cases = {c["id"]: c for c in manifest()}
  slots = []
  groups = []
  changes = []
  forks = []
  trace = []
  gap(g, cases["D2_001"])
  w36 = data(cases["D4_036"])[1]
  reconnect = int(np.flatnonzero(w36["admitted"])[0]) + 5
  for uid, end, cuts in [
    ("D2_001", 120, [5, 8, 40]),
    ("D4_036", reconnect + 37, [reconnect]),
    ("D3_047", 248, [234]),
  ]:
    c = cases[uid]
    groups.extend(replay(g, c, end, slots)[3])
    for k in cuts:
      changes.extend(mutations(g, c, k))
  for i in range(1, 7):
    key = f"C6_{i:02}"
    (x, p, w, ra), (y, q, z, rb) = [
      replay(g, cases[key + "_" + hand], 540, slots) for hand in "AB"
    ]
    groups += ra + rb
    changes.extend(mutations(g, cases[key + "_A"], 528))

    def d(a, b):
      return abs(a[:540] - b[:540]).reshape(540, -1).max(1)

    fields = dict(
      source=d(p, q),
      command=d(w["pre"], z["pre"]),
      feedback=d(w["body_state"], z["body_state"]),
      request=d(w["raw"], z["raw"]),
      receipt=d(w["receipt"], z["receipt"]),
      target=d(x[:, :162], y[:, :162]),
      state=d(x[:, 162:], y[:, 162:]),
      fp32=d(x.astype("f4"), y.astype("f4")),
    )
    for k in range(522, 538):
      trace.append(
        dict(
          pair=key,
          k=k,
          **{name: v[k] for name, v in fields.items()},
          slots=[
            float(np.max(abs(x[k, j : j + 18] - y[k, j : j + 18])))
            for j in range(0, 162, 18)
          ],
        )
      )
    f = {
      name: first(v > (1e-5 if name == "request" else 1e-10))
      for name, v in fields.items()
    }
    assert f["source"] == f["target"] == 529 and f["request"] in (530, 531)
    assert not np.any(fields["state"][5 : f["request"] + 1] > 1e-10)
    forks.append(dict(pair=key, **f, mixed531=fields["state"][531] > 1e-10))
  assert len(forks) == 6
  for name, record in [
    ("slots.csv.gz", slots),
    ("online.csv", groups),
    ("mutation.csv", changes),
    ("C6.csv", forks),
    ("C6_trace.csv", trace),
  ]:
    table(REVIEW / name, record)
  print("matched", len(groups), len(changes), len(forks))


if __name__ == "__main__":
  main()
