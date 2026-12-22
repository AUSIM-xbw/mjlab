"""Independent reconstruction checks and corrected per-batch cumulative scales."""

import sys
import time
from collections import Counter

import numpy as np
from benchmark_v1.common import checked, load, read, rows, save, sha, table
from p01.prepare import scale
from p02.base import BATCHES, ROOT, cases_of, stage
from p02.extract import segment
from p02.review import records

from .cache import gather, source
from .core import OUT, TT

DATA = OUT / "data"
PRE = OUT / "preflight"
IN = ROOT / "review"


def slices(key, part):
  return sorted((TT / "index" / key / part).glob("*.json"))


def sample(r, offset=0):
  uid = r["id"]
  sign = r["sign"]
  start = offset
  if sign != "base":
    a = next(
      x for x in read(stage(uid[:3]) / "anchors.json")["anchors"] if x["id"] == uid
    )
    start += a["length"]
  stop = min(start + 9, r["n"] + start - offset)
  w = segment(uid, sign, start, stop)
  m = np.isfinite(w["x"]).all(1)
  ticks = w["local_tick"][m] - start + offset
  ix = r["offset"] + ticks
  cache = gather(source(uid[:3] == "V99"), ix)
  np.testing.assert_array_equal(cache[:, :514], w["x"][m])
  np.testing.assert_array_equal(cache[:, 514:530], w["label"][m].astype("f4"))
  np.testing.assert_array_equal(cache[:, 530:], w["jacobian"][m].reshape(-1, 108))
  np.testing.assert_array_equal(
    cache[:, 224:272], w["pre"][m].reshape(-1, 48).astype("f4")
  )
  assert not np.any(w["axis"][~m]) and len(ticks)
  return dict(
    id=uid,
    sign=sign,
    start=start,
    stop=stop,
    ready=len(ticks),
    valid=w["axis"].any(1).sum(),
    repeat=r["repeat"],
    exact_fp32=True,
  )


def index(keys):
  val = keys == ["V99"]
  den: list[dict] = []
  snaps = {}
  allrows = []
  direct = []
  defects = []
  history = {} if val else {r["id"]: r for r in rows(IN / "manifests/history.csv.gz")}
  for part, src, counts in [
    ("base", "native", [27221071, 54456843, 81745981, 109078972]),
    ("fork", "forks", [2877772, 5756620, 8634112, 11512012]),
  ]:
    snapshots = []
    total = np.zeros(37)
    by_id = (
      {}
      if val
      else {
        r["id"]: r
        for r in rows(
          IN / ("manifests/" + ("base" if part == "base" else "anchors") + ".csv.gz")
        )
      }
    )
    for i, key in enumerate(keys):
      if "--watch" in sys.argv:
        while len(slices(key, part)) < 120:
          time.sleep(15)
      paths = slices(key, part)
      assert len(paths) == (12 if val else 120)
      expected = (
        cases_of(key)
        if part == "base"
        else read(stage(key) / "anchors.json")["anchors"]
      )
      rs = []
      ss = []
      ids = []
      for f in paths:
        d = read(f)
        x = load(checked(f.with_suffix(".npz"), d["sha256"]))
        rs.extend(d["rows"])
        ids.append(x["ids"])
        ss.append(x["moments"])
      signs = (
        ["base"] if part == "base" else ["plus", "minus"] + (["zero"] if val else [])
      )
      assert [(r["id"], r["sign"]) for r in rs] == [
        (c["id"], s) for c in expected for s in signs
      ]
      for r in rs:
        if not val:
          orig = by_id[r["id"]]
          assert r["source"] == orig["sha256"]
          if part == "base":
            assert r["valid"] == int(orig["valid"]) and r["axes"] == int(orig["axis"])
          else:
            x = history[r["id"]]
            assert r["repeat"] == (x["repeat"] == "True") and r["source"] == x["sha256"]
            assert int(x["start"]) == int(orig["k"]) + int(orig["length"])
        if r["sign"] != "zero" and (r["valid"] == 0 or r["reason"]):
          defects.append(r)
      v = [r for r in rs if r["sign"] != "zero"]
      pos = np.concatenate(ids)
      assert np.all(pos[:-1] < pos[1:]) and len(pos) == sum(r["valid"] for r in v)
      np.save(TT / "index" / key / (part + ".npy"), pos)
      a = np.sum(ss, axis=0)
      total += a
      d = dict(
        pool=src,
        batch=key,
        records=len(v),
        zero=sum(r["valid"] == 0 for r in v),
        early=sum(bool(r["reason"]) for r in v),
        repeated=sum(r["repeat"] for r in v) // 2,
        **{
          k: sum(r[k] for r in v)
          for k in ("n", "valid", "axes", "hands", "partial", "old", "approx", "zeros")
        },
      )
      d.update(
        cumulative=int(total[16]), id_sha256=sha(TT / "index" / key / (part + ".npy"))
      )
      den.append(d)
      if not val:
        assert (total[16:32] == counts[i]).all()
        old = read(IN / f"coverage/{src}-scales.json")["cumulative"][i]
        actual = scale(total.copy())
        for k in ("group_count", "group_raw", "task", "speed"):
          np.testing.assert_allclose(actual[k], old[k], rtol=2e-11)
        snapshots.append(dict(batch=key, **actual))
        if part == "base" and key == "B01":
          save(DATA / "scale.json", actual)
      allrows.extend(rs)
      print("DEN", d)
      if part == "base":
        probes = [(rs[0], 0), (rs[59], 3991), (rs[60], 4)]
        if key in ("B01", "V99"):
          probes.append(
            (
              rs[next(j for j, c in enumerate(expected) if c.get("initial_override"))],
              8,
            )
          )
        u = next((r for r in rs if r["old"]), None)
        if u:
          probes.append((u, u["old_tick"]))
        probes.extend((r, r["n"] - 9) for r in rs if r["reason"] and r["n"] >= 9)
      else:
        probes = [(rs[0], 0), (rs[1], 191)]
        if key == "B01":
          u = next(r for r in rs if r["repeat"])
          probes.extend((r, o) for r in rs if r["id"] == u["id"] for o in [0, 38])
      for r, o in probes:
        direct.append(sample(r, o))
      print("DIRECT", len(direct), flush=True)
    snaps[src] = snapshots
  label = "val" if val else "train"
  if not val:
    assert sum(x["repeated"] for x in den) == 79
    assert Counter(x["sign"] == "base" for x in defects if x["valid"] == 0) == {
      True: 1246,
      False: 2,
    }
    assert [(x["id"], x["n"], x["valid"]) for x in defects if x["reason"]] == [
      ("B04-F2510-1", 34, 29)
    ]
    save(DATA / "corrected.json", snaps)
  else:
    for part in ("native", "forks"):
      for field in (
        ["base", "validity", "P0_P1"]
        if part == "native"
        else ["branches", "stability", "instants"]
      ):
        rec = list(records(stage("V99"), part, field))
        if rec:
          table(DATA / f"V99-{field}.csv.gz", rec)
    stats = Counter((c["suite"], c["group"]) for c in cases_of("V99"))
    assert stats == {
      ("D2", "G1"): 216,
      ("D3", "G1"): 216,
      ("D4", "G1"): 72,
      ("D3", "G2"): 144,
      ("D3", "G3"): 72,
    }
    save(
      DATA / "V99.json",
      dict(
        freeze=read(stage("V99") / "freeze.json"),
        design={str(k): v for k, v in stats.items()},
        anchors=read(stage("V99") / "anchors.json")["summary"],
        isolation=read(stage("V99") / "manifest.json")["collisions"],
      ),
    )
  table(DATA / f"{label}-exceptions.csv", defects)
  table(DATA / f"{label}-index.csv.gz", allrows)
  table(DATA / f"{label}-counts.csv", den)
  table(PRE / f"{label}-direct.csv", direct)
  save(
    PRE / f"{label}-audit.json",
    dict(
      direct=len(direct),
      records=len(allrows),
      valid=sum(x["valid"] for x in den),
      index=sha(DATA / f"{label}-index.csv.gz"),
    ),
  )


if __name__ == "__main__":
  if sys.argv[1] == "sample":
    print(sample(read(slices("B01", "base")[0])["rows"][0], 0))
    print(sample(read(slices("B01", "base")[0])["rows"][-1], 3991))
  else:
    index(["V99"] if sys.argv[1] == "val" else BATCHES)
