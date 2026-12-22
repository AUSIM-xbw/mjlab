"""Sequential single-pass lossless cache. One FP32 row per real timestamp.

The 9-packet target and 6 feedback histories are views of the same stream.
Only a 40-frame overlap is needed at the start of an independent window.
"""

import ctypes as ct
import hashlib
import multiprocessing as mp
import resource
import sys
import time

import numpy as np
from benchmark_v1.common import checked, read, save, sha
from benchmark_v1.runtime import configure
from p01.base import DEPS
from p01.features import Kinematics, packets
from p02.base import AX, BATCHES, N, cases_of, stage, target
from p02.forks import extract
from p02.records import branch, history_case, load, pre, wave

from .core import SSD, TT

BASE = 4040
FORK = 240
WIDTH = 270
FIELDS = "body_state receipt axis hand raw ik_result reason ready valid bypass".split()
lib = ct.CDLL(str(TT / "build/frames.so"))
P = ct.c_void_p
lib.convert.argtypes = [P, P, ct.c_int] + [P] * 9
lib.convert.restype = None
lib.gather.argtypes = [P, P, P, ct.c_long, P, ct.c_int]
lib.gather.restype = None
G: Kinematics
CASES: dict
STORE: np.ndarray
VAL = False


def source(val=False, write=False):
  size = 720 * (BASE + 3 * FORK) if val else 28800 * (BASE + 2 * FORK)
  path = SSD / ("val.f32" if val else "train.f32")
  return np.memmap(
    path,
    mode=("r+" if path.exists() else "w+") if write else "r",
    dtype=np.float32,
    shape=(size, WIDTH),
  )


def gather(data, ix, out=None, slots=None, nt=1):
  ix = np.ascontiguousarray(ix, "i4")
  if out is None:
    out = np.empty((ix.size, 638), "f4")
  lib.gather(
    data.ctypes.data,
    ix.ctypes.data,
    slots.ctypes.data if slots is not None else None,
    ix.size,
    out.ctypes.data,
    nt,
  )
  return out


def fill(w, target18, n, first=None):
  state = np.ascontiguousarray(w["body_state"][:n, np.r_[AX, AX + 19]], "f8")
  nom = np.ascontiguousarray(pre(w, first)[:n], "f8")
  raw = np.ascontiguousarray(w["raw"][:n], "f8")
  axis = w["axis"][:n]
  hand = w["hand"][:n]
  np.testing.assert_array_equal(axis[:, DEPS].all(2), hand)
  assert np.isfinite(raw[axis]).all() and not axis[~w["ready"][:n]].any()
  assert not (axis.any(1) & w["bypass"][:n]).any()
  out = np.empty((n, WIDTH), "f4")
  out[:, :18] = target18[:n]
  out[:, 18:50] = state
  out[:, 80:128] = nom.reshape(n, 48)
  out[:, 146:162] = np.where(axis, raw, np.nan)
  ptr = [np.ascontiguousarray(x, "i4") for x in (G.pos, G.cols, G.ids)]
  sums = np.zeros(4)
  ptr.extend([state, nom, raw, np.ascontiguousarray(hand, "u1"), out, sums])
  lib.convert(G.g.model._address, G.g.data._address, n, *[a.ctypes.data for a in ptr])
  assert np.isfinite(out[:, :146]).all() and np.isfinite(out[:, 162:]).all()
  y = np.where(axis, raw, 0)
  return out, np.r_[np.square(y).sum(0), axis.sum(0), sums, hand.sum()]


def audit(w, section, pos, uid, sign, sums, repeat, hash_, buf, why):
  x = w["axis"][section]
  mask = x.any(1)
  selected = np.flatnonzero(mask)
  old = np.flatnonzero(mask & (w["ik_result"][section] == 3))
  STORE[pos : pos + len(buf)] = buf
  r = dict(
    id=uid,
    sign=sign,
    offset=pos + 40,
    n=len(mask),
    valid=len(selected),
    axes=x.sum(),
    hands=w["hand"][section].sum(),
    partial=(mask & ~x.all(1)).sum(),
    old=len(old),
    old_tick=int(old[0]) if len(old) else None,
    approx=((w["reason"][section] == 12) & x).sum(),
    zeros=((w["raw"][section] == 0) & x).sum(),
    repeat=repeat,
    reason=why,
    source=hash_,
    cache=hashlib.sha256(buf).hexdigest(),
  )
  return r, selected.astype("i4") + np.int32(pos + 40), sums


def native(i, c):
  f = wave(c)
  m = read(f.with_suffix(".json"))
  assert m["id"] == c["id"] and m["input"] == c["input_sha256"]
  w = load(checked(f, m["sha256"]), FIELDS)
  n = m["main"]
  assert n == min(N, len(w["raw"])) and not w["axis"][n:].any()
  ep = target(c)
  p = packets(ep).reshape(N, 18)
  b, s = fill(w, p, n)
  buf = np.concatenate([np.repeat(b[:1], 40, axis=0), b])
  rec = audit(
    w, slice(n), i * BASE, c["id"], "base", s, False, m["sha256"], buf, m["reason"]
  )
  assert rec[0]["valid"] == m["valid"]
  return [rec]


def fork(i, a):
  f = branch(a)
  m = read(f.with_suffix(".json"))
  assert m["id"] == a["id"] and m["k"] == a["k"]
  names = ["plus", "minus"] + (["zero"] if VAL else [])
  z = load(checked(f, m["sha256"]), [s + "_" + k for s in names for k in FIELDS])
  j, c = CASES[a["parent"]]
  k = a["k"]
  length = a["length"]
  h = history_case(c, a)
  repeat = bool(h.get("repeat"))
  assert sha_meta(h) == m.get("history_sha256", m["mother"])
  offset = BASE * j + 40 + k
  before = STORE[offset - 40 : offset]
  start = STORE[offset, 80:128].astype("f8").reshape(3, 16)
  if repeat:
    hist = load(wave(h), FIELDS, check=True)
    before = fill(hist, STORE[j * BASE + 40 : offset, :18], k)[0][-40:]
    start = hist["receipt"][k - 1, [0, 1, 3]]
  ret = []
  for lane, sign in enumerate(names):
    w = extract(z, sign)
    n = len(w["raw"])
    assert n <= length + 200 and not w["axis"][:length].any()
    b, s = fill(w, STORE[offset : offset + n, :18], n, start)
    if sign == "zero":
      assert not w["axis"].any()
      b[:, 146:162] = np.where(w["valid"], w["raw"], np.nan)
    buf = np.concatenate([before[length:], b])
    pos = BASE * (720 if VAL else 28800) + (i * len(names) + lane) * FORK
    info = m["results"][sign]
    rec = audit(
      w,
      slice(length, None),
      pos,
      a["id"],
      sign,
      s,
      repeat,
      m["sha256"],
      buf,
      info["reason"],
    )
    assert rec[0]["valid"] == info["valid"]
    ret.append(rec)
  return ret


def sha_meta(c):
  return read(wave(c).with_suffix(".json"))["sha256"]


def slice_job(arg):
  key, part, j, items = arg
  folder = TT / "index" / key / part
  stamp = folder / f"{j:03d}.json"
  path = stamp.with_suffix(".npz")
  if stamp.exists():
    checked(path, read(stamp)["sha256"])
    return j, 0
  t = time.monotonic()
  fn = native if part == "base" else fork
  data = [item for i, c in items for item in fn(i, c)]
  rows, idx, sums = zip(*data, strict=True)
  np.savez(path, ids=np.concatenate(idx), moments=np.sum(sums, axis=0))
  save(
    stamp,
    dict(
      rows=rows,
      sha256=sha(path),
      seconds=time.monotonic() - t,
      peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    ),
  )
  return j, sum(len(a) for a in idx)


def run(key, nt, parts, limit=0):
  global G, CASES, STORE, VAL
  configure()
  VAL = key == "V99"
  G = Kinematics()
  STORE = source(VAL, True)
  base = cases_of(key)
  start = 0 if VAL else BATCHES.index(key) * 7200
  CASES = {c["id"]: (j, c) for j, c in enumerate(base, start)}
  for part in parts:
    begin = time.monotonic()
    items = base if part == "base" else read(stage(key) / "anchors.json")["anchors"]
    (TT / "index" / key / part).mkdir(parents=True, exist_ok=True)
    args = [
      (key, part, i // 60, list(enumerate(items[i : i + 60], start + i)))
      for i in range(0, limit or len(items), 60)
    ]
    with mp.get_context("fork").Pool(nt, maxtasksperchild=6) as pool:
      for n, (j, count) in enumerate(pool.imap_unordered(slice_job, args), 1):
        if count and (n <= 4 or n % 6 == 0):
          print(
            "INDEX",
            key,
            part,
            n,
            len(args),
            j,
            count,
            round(time.monotonic() - begin, 2),
          )
    STORE.flush()
    print("DONE", key, part, round(time.monotonic() - begin, 2))


if __name__ == "__main__":
  run(
    sys.argv[1],
    int(sys.argv[2]),
    sys.argv[3].split(","),
    int(sys.argv[4]) if len(sys.argv) > 4 else 0,
  )
