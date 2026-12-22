"""Check accepted arrays, labels, clocks, development splits and full V1.0.2 inputs."""

import platform
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from benchmark_v1.common import (
  checked,
  episode,
  load,
  read,
  rows,
  save,
  sha,
  table,
  wavepath,
)
from p01 import audit
from p01.base import (
  AX,
  DEPS,
  DT,
  HI,
  LO,
  OUT,
  REVIEW,
  ROOT,
  N,
  benchmark,
  manifest,
  path,
  roster,
)
from p01.dataset import MASKS, hash_array
from p01.features import packets
from p01.prepare import scale, squares
from pilot06.base import KINDS, wave

from .common import A2, CACHE, PB, QUICK, REPORT, SCALE, SOURCE

D = REPORT / "preflight"
PINS = {
  "review/MZ2603_P01_roster.csv": "0ee29443a7307fd32067ba026d129976b0b4a1a318b515d5394c9c230375cd76",
  "review/samples.csv": "445509fd014c6b9df98bf92573ae30756f4fa8ad4ee5b733c777c32e32921ec9",
  "review/scale.json": "052b073f9a6153ac1f66083c130963cd4d6328faaa58751465a74e0b716051d0",
  "review/benchmark.csv": "b73b7118d46750203fcb1827a30bb7b773af3657571a52e3f693715515395e35",
  "assets/student.yaml": "1b64195f704859ff7cec1504c340881365e488f70a2ccf226ff99859470d376a",
}


def bench():
  m = benchmark()
  assert m["version"] == "1.0.2"
  roster_b = {r["id"]: r for r in rows(REVIEW / "benchmark.csv")}
  assert len(m["cases"]) == len(roster_b) == 170
  assert [k for k, r in roster_b.items() if r["quick"] == "True"] == QUICK
  stat = []
  for c in m["cases"]:
    uid = c["id"]
    a = roster_b[uid]
    assert all(
      str(c[k]) == a[k] for k in ("id", "suite", "input_sha256", "ticks", "samples")
    )
    assert (a["calibration"] == "True") == (c["suite"] == "Calibration8")
    ep = episode(SOURCE, c)
    assert len(packets(ep)) == c["samples"] == c["ticks"] - 59
    for k in ("q0", "v0"):
      if k in c:
        np.testing.assert_allclose(getattr(ep, k), c[k], atol=1e-9, rtol=0)
    z = dict(
      a,
      clock=hash_array(ep.stamp_ns),
      origin_ns=ep.origin_ns,
      initial=hash_array(np.r_[ep.q0, ep.v0]),
    )
    for ref in ("A2", "A1", "H50"):
      p = wavepath(A2, ref, c)
      meta = read(p.with_suffix(".json"))
      assert (
        meta["input_sha256"] == a["input_sha256"]
        and meta["complete"]
        and meta["ticks"] == c["ticks"]
      )
      z[ref] = meta["sha256"]
    stat.append(z)
  counts = Counter(r["suite"] for r in stat)
  assert counts == dict(B1=10, B2=96, B3=40, B4=16, Calibration8=8)
  table(D / "benchmark.csv", stat)
  return counts


def inspect(args):
  c, r, entry = args
  uid = c["id"]
  assert all(
    str(c[k]) == r[k]
    for k in (
      "index",
      "suite",
      "kind",
      "split",
      "family_id",
      "target_digest",
      "bank_index",
      "r1",
      "r2",
    )
  )
  assert r["split"] == entry["split"] and c["input_sha256"] == r["target_sha256"]
  ep = episode(ROOT, c)
  assert len(ep.poses) == N and np.array_equal(ep.q0, c["q0"])
  assert np.array_equal(ep.available_ns, ep.stamp_ns) and np.array_equal(
    ep.stamp_ns, np.arange(N) * DT
  )
  f = path(uid)
  data = np.load(checked(f, entry["sha256"]))
  masks = load(checked(f.with_suffix(".npz"), entry["mask_sha256"]))
  flags = load(OUT / "flags" / (uid + ".npz"))
  ok = masks["axis"]
  use = ok.any(1)
  assert data.shape == (N, 638) and data.dtype == np.float32
  assert np.array_equal(ok, flags["tracking"] & masks["ready"][:, None])
  assert np.array_equal(np.isfinite(data[:, 514:530]), ok) and np.array_equal(
    ok[:, DEPS].all(2), masks["hand"]
  )
  assert (
    use.sum() == int(entry["sample"]) == int(r["a2_track_valid"])
    and not (use != ok.all(1)).any()
  )
  assert np.isfinite(data[use]).all()
  p = wave(c)
  assert read(p.with_suffix(".json"))["sha256"] == r["wave_sha256"]
  with np.load(checked(p, r["wave_sha256"])) as w:
    assert np.array_equal(w["main"], np.arange(N + 60) < N)
    assert np.array_equal(w["decision_ns"], np.arange(N + 60) * DT)
    assert np.array_equal(w["valid"][:N], flags["tracking"])
    raw = w["raw"][:N]
    pre = w["pre"][:N]
    receipt = w["receipt"]
    np.testing.assert_array_equal(data[use, 514:530], raw[use].astype("f4"))
    np.testing.assert_array_equal(
      data[use, 224:272], pre[use].reshape(-1, 48).astype("f4")
    )
    np.testing.assert_array_equal(pre[1:, 2], receipt[: N - 1, 3])
    actual = w["body_state"][1 : N + 1, AX]
    cmd = receipt[:N, 0]
    exceed = (cmd > HI + 1e-6) | (cmd < LO - 1e-6)
    assert np.array_equal(exceed.any(1), flags["cmd_limit"])
    metric = dict(
      id=uid,
      split=r["split"],
      kind=r["kind"],
      valid=use.sum(),
      missing=(~use).sum(),
      zero_label=not use.any(),
      true_zero_axes=(raw[ok] == 0).sum(),
      no_solution=flags["no_solution"].sum(),
      old_reference=(flags["no_solution"] & use).sum(),
      left=masks["hand"][:, 0].sum(),
      right=masks["hand"][:, 1].sum(),
      accepted=flags["admitted"].sum(),
      ready=masks["ready"].sum(),
      exact=flags["exact"].all(1).sum(),
      cmd=exceed.any(1).sum(),
      waist_yaw=exceed[:, 0].sum(),
      Rarm7=exceed[:, 15].sum(),
      actual=flags["state_limit"].sum(),
      negative=(actual[:, 1] < 0).sum(),
      low=flags["low_pitch"].sum(),
      contact=flags["contact"].sum(),
      bypass=flags["bypass"].sum(),
      flag_sha256=sha(OUT / "flags" / (uid + ".npz")),
      wave_sha256=r["wave_sha256"],
    )
    special = [
      dict(
        id=uid,
        k=int(k),
        admitted=flags["admitted"][k],
        attempted=w["ik_admitted"][k],
        earliest_reference_ns=w["reference_stamp_ns"][k, :, 0].min(),
        request_norm=np.linalg.norm(raw[k]),
      )
      for k in np.where(flags["no_solution"] & use)[0]
    ]
    sq = squares(
      data[:, :514].astype("f8"),
      np.where(ok, raw, np.nan),
      data[:, 530:].astype("f8").reshape(N, 2, 6, 9),
      masks["hand"],
    )
  return (
    metric,
    special,
    sq,
    data[use],
    dict(id=c["index"] * N + np.flatnonzero(use), **{k: masks[k][use] for k in MASKS}),
  )


def main():
  for file, h in PINS.items():
    checked(OUT / file, h)
  info = audit.sources()
  assert info["run"] == sha(REVIEW / "p2_runtime.json")
  cases = manifest()
  audit.partition(cases)
  rr = {x["id"]: x for x in roster()}
  ss = {x["id"]: x for x in rows(REVIEW / "samples.csv")}
  assert set(rr) == set(ss) == {c["id"] for c in cases}
  rosters = []
  for key in ("r1", "r2"):
    pick = [r for r in rr.values() if r[key] == "1"]
    assert Counter(r["suite"] for r in pick) == dict(D2=9, D3=18, D4=3)
    assert set(r["kind"] for r in pick if r["suite"] == "D3") == set(KINDS) and all(
      r["split"] == "Train" for r in pick
    )
    rosters.append({r["id"] for r in pick})
  assert (
    len(set.intersection(*rosters)) == 15
    and "D4_030" in set.intersection(*rosters)
    and "D4_032" in rosters[1]
  )
  print("frozen files and split OK")
  counts = bench()
  print("benchmark OK", counts)
  save(
    REPORT / "config/environment.json",
    dict(
      os=platform.platform(),
      python=sys.version,
      interpreter=sys.executable,
      torch=torch.__version__,
      cuda=torch.version.cuda,
      gpu=torch.cuda.get_device_name(),
      numpy=np.__version__,
      disk=__import__("shutil").disk_usage(PB),
      input=info,
      git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    ),
  )
  summary = []
  special = []
  cache = {}
  for split, n, m, z in [("Train", 324, 1231156, 11), ("Val", 36, 129193, 3)]:
    seq = [(c, rr[c["id"]], ss[c["id"]]) for c in cases if c["split"] == split]
    assert len(seq) == n
    matrix = np.lib.format.open_memmap(
      CACHE / f"{split}.npy", mode="w+", dtype=np.float32, shape=(m, 638)
    )
    tags = []
    acc = []
    offset = 0
    with ThreadPoolExecutor(4) as pool:
      for row, old, sq, data, tag in pool.map(inspect, seq):
        summary.append(row)
        special.extend(old)
        tags.append(tag)
        acc.append(sq)
        matrix[offset : offset + len(data)] = data
        offset += len(data)
        if len(tags) % 40 == 0:
          print(split, len(tags), offset)
    matrix.flush()
    assert offset == m and sum(len(t["id"]) == 0 for t in tags) == z
    tag = {key: np.concatenate([t[key] for t in tags]) for key in tags[0]}
    assert len(np.unique(tag["id"])) == m
    np.savez(CACHE / f"{split}.npz", allow_pickle=False, **tag)
    if split == "Train":
      s = scale(np.sum(acc, 0))
      for key in ("action", "task", "speed", "axis_count", "group_count"):
        np.testing.assert_allclose(s[key], SCALE[key], rtol=1e-6)
      assert not any(SCALE["clamped"])
      save(D / "scale_check.json", s)
    cache[split] = dict(
      trajectories=n,
      samples=offset,
      zero=z,
      sha256=sha(CACHE / f"{split}.npy"),
      tags=sha(CACHE / f"{split}.npz"),
    )
  table(D / "labels.csv", summary)
  table(D / "old_reference.csv", special)
  table(
    D / "focus.csv",
    [
      r
      for r in summary
      if r["zero_label"]
      or r["id"] == "D3_047"
      or r["id"] in {f"D4_{v:03d}" for v in range(31, 37)}
    ],
  )
  assert sum(r["cmd"] for r in summary) == 5176 and len(special) == 24
  assert sum(r["missing"] for r in summary) == 79651
  save(
    D / "data.json",
    dict(
      checked=PINS,
      splits=cache,
      partial=0,
      missing=79651,
      old=24,
      cmd=5176,
      benchmark=counts,
      quick=QUICK,
      calibration=8,
      shared=sorted(rosters[0] & rosters[1]),
    ),
  )
  print("DATA PASS", cache)


if __name__ == "__main__":
  main()
