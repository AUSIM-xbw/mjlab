"""Rebuild the split and independently count every main tick against the signed 06 evidence."""

import hashlib
import json
import multiprocessing as mp
import zipfile
from collections import Counter, defaultdict

import numpy as np
from benchmark_v1.common import checked, load, read, rows, save, sha, table
from benchmark_v1.score import AXES, JOINT_NAMES, DetachmentRule, health
from pilot06 import labels
from pilot06.base import identity, wave

from .base import (
  AX,
  CSV_SHA,
  DT,
  HERE,
  HI,
  JOINTS,
  LO,
  LOCK,
  OUT,
  PACK,
  REVIEW,
  ROOT,
  N,
  benchmark,
  indexed,
  manifest,
)


def sources():
  run = read(PACK / "run.json")
  assert run["base"] == "26b1866aa272048fa2160056e7e5af44855584f9"
  assert (
    LOCK
    == run["source_manifest"]
    == read(ROOT / "freeze.json")["sha256"]
    == read(PACK / "verification.json")["manifest_sha256"]
  )
  checked(ROOT / "pilot06.patch", run["patch_sha256"])
  checked(PACK / "manifest.csv", CSV_SHA)
  assert "pilot06.sh" in (ROOT / "env.sh").read_text()
  assert identity() == run["freeze"]["code"]
  assert labels.__file__ == str(ROOT / "recorded/pilot06/labels.py")
  assert list(JOINT_NAMES) == JOINTS and list(AXES) == list(AX) == [0, 1, *range(3, 17)]
  with zipfile.ZipFile(ROOT / "MZ2603-06-A1-2h-Analysis.zip") as z:
    items = z.read("SHA256SUMS").decode().splitlines()
    assert len(items) == 53
    for line in items:
      h, k = line.split("  ", 1)
      assert sha(PACK / k) == h == hashlib.sha256(z.read(k)).hexdigest()
  return dict(
    base=run["base"],
    files=53,
    manifest_csv=CSV_SHA,
    batch=LOCK,
    assets=identity(),
    patch=run["patch_sha256"],
    env=sha(ROOT / "env.sh"),
    run=sha(PACK / "run.json"),
    verification=sha(PACK / "verification.json"),
  )


def partition(cases):
  ids = [c["id"] for c in cases]
  groups = read(HERE / "split.json")
  val, both, r1, r2 = [set(groups[k]) for k in ("Val", "both", "round1", "round2")]
  assert len(val | both | r1 | r2) == 81 and (val | both | r1 | r2) <= set(ids)
  split = {}
  keys = ["family_id", "target_digest", "bank_index", "q0"]
  for i, c in enumerate(cases):
    uid = c["id"]
    group = "Val" if uid in val else "Train"
    for key in keys:
      tag = (key, json.dumps(c[key]))
      assert split.setdefault(tag, group) == group, tag
    c.update(split=group, index=i, r1=int(uid in both | r1), r2=int(uid in both | r2))
  assert len(ids) == len(set(ids)) == 360
  assert Counter(c["suite"] for c in cases if c["split"] == "Val") == dict(
    D2=10, D3=21, D4=5
  )
  assert (
    len({c["kind"] for c in cases if c["split"] == "Val" and c["suite"] == "D4"}) == 5
  )


def audit(c):
  uid = c["id"]
  x = run[uid]
  t = teacher[uid]
  lim = limits[uid]
  m = source[uid]
  assert x["target_sha256"] == c["input_sha256"] == m["input_sha256"]
  assert (
    m["target_digest"] == c["target_digest"]
    and m["family_id"] == c["family_id"]
    and int(m["bank_index"]) == c["bank_index"]
  )
  y = load(checked(ROOT / c["input"], c["input_sha256"]))
  np.testing.assert_array_equal(y["q0"], c["q0"])
  np.testing.assert_array_equal(y["stamp_ns"], np.arange(N) * DT)
  np.testing.assert_array_equal(y["available_ns"], y["stamp_ns"])
  assert len(y["poses"]) == N
  fn = wave(c)
  assert x["wave_sha256"] == read(fn.with_suffix(".json"))["sha256"]
  w = load(checked(fn, x["wave_sha256"]))
  np.testing.assert_array_equal(w["decision_ns"], np.arange(N + 60) * DT)
  np.testing.assert_array_equal(w["main"], np.arange(N + 60) < N)
  np.testing.assert_array_equal(w["pre"][1:], w["receipt"][:-1, [0, 1, 3]])
  np.testing.assert_array_equal(w["body_state_ns"], np.arange(N + 61) * DT)
  for key, v in labels.classify(w).items():
    np.testing.assert_array_equal(w[key], v)
  valid = w["valid"][:N]
  full = valid.all(1)
  exact = w["exact"][:N].all(1)
  cmd = w["receipt"][:N, 0]
  post = w["body_state"][1 : N + 1, AX]

  def bad(z):
    return ((z < LO - 1e-6) | (z > HI + 1e-6)).any(1)

  bc, bs = bad(cmd), bad(post)
  w.update(
    request=w["raw"], flags=w["ordinary"], ik_reason=w["ik_reason"].astype("U160")
  )
  ok, _ = health(
    w,
    dict(suite=c["suite"], id=uid),
    config,
    N,
    DetachmentRule.from_config(),
    defaultdict(list),
  )
  ik = w["ik_result"][:N]
  lost = ik == 3
  hold = (w["status"][:N] == 2).all(1)
  for k, a in [
    ("command_limit", bc),
    ("state_limit", bs),
    ("hole_valid", ~full),
    ("hole_exact", ~exact),
    ("ik_failed", lost),
    ("bypass", w["bypass"][:N]),
  ]:
    vec = np.zeros(N, bool)
    for a0, b0 in intervals[uid, k]:
      vec[a0:b0] = True
    np.testing.assert_array_equal(vec, a, err_msg=uid + k)
  for label, mask in [("command", bc), ("actual", bs)]:
    assert mask.sum() == int(lim[label + "_limit_ticks"]) and (
      mask & full
    ).sum() == int(lim[label + "_labelled"])
  for k in range(4):
    assert int(t[f"IK_{k}"]) == (ik == k).sum()
  assert x["termination"] == "full" and int(x["tail"]) == 60
  for k, z in [
    ("eligible", ok),
    ("received", w["admitted"][:N]),
    ("full", full),
    ("none", ~valid.any(1)),
  ]:
    assert int(x[k]) == z.sum(), (uid, k)
  if c["r1"] or c["r2"]:
    assert c["split"] == "Train" and full.any()
  flags = dict(
    tracking=valid,
    exact=w["exact"][:N],
    reason=w["reason"][:N],
    benchmark=ok,
    cmd_limit=bc,
    state_limit=bs,
    low_pitch=(post[:, 1] >= 0) & (post[:, 1] < 0.025),
    contact=w["contact_mm"][:N] > 0,
    admitted=w["admitted"][:N],
    bypass=w["bypass"][:N],
    approx=ik == 2,
    reuse=w["status"][:N] == 4,
    invalid=w["status"][:N] == 0,
    passive=hold,
    brake=w["status"][:N] == 3,
    no_solution=lost,
    ordinary=w["ordinary"][:N],
  )
  np.savez_compressed(OUT / "flags" / (uid + ".npz"), **flags)
  sq = np.where(valid, w["raw"][:N] ** 2, 0.0).sum()
  return dict(
    id=uid,
    index=c["index"],
    suite=c["suite"],
    kind=c["kind"],
    family_id=c["family_id"],
    split=c["split"],
    r1=c["r1"],
    r2=c["r2"],
    target_digest=c["target_digest"],
    bank_index=c["bank_index"],
    target_sha256=c["input_sha256"],
    wave_sha256=x["wave_sha256"],
    a1_track_valid=full.sum(),
    a1_exact=exact.sum(),
    planned=N,
    zero=int(not full.any()),
    unlabelled=(~valid.any(1)).sum(),
    partial=(valid.any(1) & ~full).sum(),
    eligible=ok.sum(),
    received=flags["admitted"].sum(),
    lost=lost.sum(),
    lost_admitted=(lost & w["ik_admitted"][:N]).sum(),
    old_valid=(lost & full).sum(),
    cmd=bc.sum(),
    state=bs.sum(),
    cmd_valid=(bc & full).sum(),
    state_valid=(bs & full).sum(),
    overlap=(bc & bs).sum(),
    union_valid=((bc | bs) & full).sum(),
    low=flags["low_pitch"].sum(),
    contact=flags["contact"].sum(),
    braking=flags["brake"].any(1).sum(),
    hold=hold.sum(),
    bypass=flags["bypass"].sum(),
    ordinary=flags["ordinary"].any(1).sum(),
    sum_sq=sq,
  )


source: dict
run: dict
teacher: dict
limits: dict
config: dict
intervals: dict


def main():
  global source, run, teacher, limits, config, intervals
  proof = sources()
  source, run, teacher, limits = [
    indexed(k) for k in ["manifest", "execution", "teacher_status", "limits"]
  ]
  config = benchmark()["limits"]
  intervals = defaultdict(list)
  for e in rows(PACK / "events.csv"):
    intervals[e["id"], e["event"]].append((int(e["start"]), int(e["end"])))
  cases = manifest()
  partition(cases)
  assert (
    set(source) == set(teacher) == set(run) == set(limits) == {c["id"] for c in cases}
  )
  (OUT / "flags").mkdir(exist_ok=True)
  result = []
  with mp.get_context("fork").Pool(8) as pool:
    for i, r in enumerate(pool.imap(audit, cases), 1):
      result.append(r)
      if i % 40 == 0:
        print("audited", i, flush=True)
  table(REVIEW / "MZ2603_P01_roster.csv", result)
  stats = []
  for group in ["Train", "Val", "All", "compressed"]:
    g = [
      x
      for x in result
      if x["split"] == group
      or group == "All"
      or group == "compressed"
      and x["kind"] == "compressed"
    ]
    s = {k: sum(y[k] for y in g) for k in list(result[0])[12:]}
    stats.append(dict(split=group, cases=len(g), **s))
  for r, exp in zip(
    stats[:3],
    [
      (324, 1296000, 998419, 1240334, 11),
      (36, 144000, 103548, 130912, 3),
      (360, 1440000, 1101967, 1371246, 14),
    ],
    strict=True,
  ):
    assert (
      tuple(r[k] for k in ("cases", "planned", "a1_exact", "a1_track_valid", "zero"))
      == exp
    ), r
  for k, n in dict(
    received=1438112,
    eligible=1358954,
    partial=0,
    unlabelled=68754,
    lost=67021,
    lost_admitted=65133,
    old_valid=32,
    cmd=13572,
    state=2837,
    cmd_valid=13393,
    state_valid=2837,
    overlap=2209,
    union_valid=14021,
  ).items():
    assert stats[2][k] == n, (k, stats[2][k])
  print(stats, flush=True)
  table(REVIEW / "audit.csv", stats)
  save(
    REVIEW / "identity.json",
    dict(
      **proof,
      roster=sha(REVIEW / "MZ2603_P01_roster.csv"),
      split=sha(HERE / "split.json"),
      disjoint=["q0", "family_id", "target_digest", "bank_index"],
    ),
  )


if __name__ == "__main__":
  main()
