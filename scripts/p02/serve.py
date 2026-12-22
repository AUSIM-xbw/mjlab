"""Local read-only browser for the completed synthetic pools. No filesystem browsing."""

import argparse
import base64
import json
import mimetypes
from collections import defaultdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qsl, urlsplit

import numpy as np
from benchmark_v1.common import checked, clean, read
from p01.base import JOINTS

from .base import LIBRARY, ROOT, N, Z, cases_of, stage, target, xyzcode
from .cells import cfg
from .coverage import combine, indexed, summary
from .forks import extract
from .records import branch, load, read_wave, wave
from .review import groups

BATCH_KEYS: list[str]
SUMMARY: dict
LISTS: dict
CASES: dict
AL: dict
FAMILIES: dict
CASES_BY_BATCH: dict
IDS: dict
FORKS_BY_ID: dict
AXES: np.ndarray
HERE = Path(__file__).parent
WEB = HERE / "web"
SHARED = HERE.parent / "review68/web"
MESH = Z / "viewer/Pilot06"
sources = {
  "/": WEB / "index.html",
  "/style.css": WEB / "style.css",
  "/app.js": WEB / "app.js",
  "/spatial.js": SHARED / "spatial.js",
  "/robot-view.js": SHARED / "robot-view.js",
  "/targets.js": HERE.parent / "benchmark_v1/targets.js",
  "/robot.js": MESH / "robot.js",
}
LABELS = ["zero", "plus", "minus"]


def encoded(a):
  b = np.ascontiguousarray(a, "<f4")
  return base64.b64encode(b.tobytes()).decode()


def layer(name, w, p):
  n = min(len(w["body_state"]), len(p))
  t = min(n, len(w["receipt"]))
  raw = w["raw"][:t]
  drive = w.get("drive", w["raw"])[:t]
  flags = w.get("flags")
  if flags is None:
    flags = abs(w["receipt"][:, 3] - w["raw"]) > 1e-5
  command = np.column_stack(
    [
      raw,
      drive,
      w["receipt"][:t, 3],
      w["axis"][:t],
      flags[:t],
      w["admitted"][:t],
      w["bypass"][:t],
      w["ik_result"][:t],
    ]
  )
  return dict(
    key=name,
    n=n,
    feedback=encoded(w["body_state"][:n]),
    commands=encoded(command),
    poses=encoded(p[:n]),
    ticks=t,
  )


def replay(uid):
  key = uid.split("-")[0]
  if uid in AL:
    a, i = AL[uid]
    c = CASES[a["parent"]]
    p = target(c).poses[a["k"] : a["k"] + a["length"] + 201, :2]
    w = load(branch(a))
    f = stage(key) / "statistics/forks" / f"{i // 60:04}" / "deltas.npz.zst"
    m = load(f)
    rows = [r for r in FORKS_BY_ID[uid]]
    return dict(
      id=uid,
      caption=c["kind"],
      start=a["k"],
      pulse=a["length"],
      part=a["part"],
      parent=a["parent"],
      members=[],
      n=len(p),
      layers=[layer(s, extract(w, s), p) for s in LABELS if s + "_raw" in w],
      diagnostics=rows,
      phase=m["phase"][2 * (i % 60) : 2 * (i % 60) + 2].tolist(),
      source=c["suite"] + " · " + c["group"],
    )
  c = CASES[uid]
  meta = read(wave(c).with_suffix(".json"))
  members = FAMILIES[c["family_id"]]
  pair = [c] + [u for u in members if u["id"] != uid][:1]
  return dict(
    id=uid,
    caption=c["kind"],
    source=" · ".join(v for v in [c["suite"], c["group"], c["pair"]] if v),
    start=0,
    pulse=0,
    windows=c["windows"],
    members=[dict(id=v["id"], kind=v["kind"]) for v in members],
    n=min(N, meta["ticks"] + 1),
    termination=meta["reason"],
    missing=max(0, N - meta["main"]),
    layers=[layer(v["id"], read_wave(v), target(v).poses[:, :2]) for v in pair],
  )


def selection(key, filters):
  sub = CASES_BY_BATCH[key]
  ok = np.ones(len(sub), bool)
  for k in ["suite", "group", "difficulty", "kind"]:
    if filters.get(k):
      ok &= np.array([c[k] == filters[k] for c in sub])
  return ok


def bank_cloud(h, step, f):
  acc = []
  for path in sorted(LIBRARY.glob("block*.npz")):
    with np.load(path) as a:
      good = a["reason"] == 0
      b = a["bin"][:, h]
      if f.get("pitch"):
        good &= cfg(a["q"][:, AXES])[0] == int(f["pitch"])
      if f.get("axis"):
        good &= b[:, 3] == int(f["axis"])
      if f.get("twist"):
        good &= b[:, 4] == int(f["twist"])
      acc.append(xyzcode(b[good], step))
  ids, n = np.unique(np.concatenate(acc), return_counts=True)
  return np.column_stack([ids, n, n, np.zeros((len(ids), 7))])


def cloud_table(key, kind, h, step, f):
  if kind == "bank":
    return bank_cloud(h, step, f)
  parts = []
  ok = selection(key, f)
  fs, qs = IDS[key]
  for d in groups(stage(key), "native"):
    i = int(d.name)
    if not ok[i * 60 : i * 60 + 60].any():
      continue
    z = load(d / "cells.npz.zst", keys=["pts"])["pts"]
    mask = (z["h"] == h) & (z["fk"] == int(kind == "FK")) & ok[z["id"]]
    for k in ("axis", "twist", "pitch", "linear", "spin", "arm", "yaw"):
      if f.get(k):
        mask &= z[k] == int(f[k])
    if kind == "accepted":
      mask &= z["accepted"]
    if kind == "supervised":
      mask &= z["valid"]
    if kind == "error":
      mask &= z["own"]
    if mask.any():
      parts.append(z[mask])
  if not parts:
    return np.zeros((0, 10))
  z = np.concatenate(parts)
  return summary(xyzcode(z["xyz"], step), fs[z["id"]], qs[z["id"]], z, True)


@lru_cache(maxsize=16)
def grid_cached(options):
  f = dict(options)
  step = int(f.pop("mm", "100")) // 25
  h = int(f.pop("h", "0"))
  kind = f.pop("layer", "target")
  last = BATCH_KEYS.index(f.pop("batch", BATCH_KEYS[-1]))
  if kind == "bank":
    a = bank_cloud(h, step, f)
    gain = len(a)
  else:
    parts = []
    for key in BATCH_KEYS[: last + 1]:
      if not f and kind in ("target", "accepted", "FK", "supervised", "error", "holes"):
        label = "target" if kind in ("error", "holes") else kind
        a = load(stage(key) / "marginals.npz.zst", keys=[f"{label}_h{h}_{step * 25}"])[
          f"{label}_h{h}_{step * 25}"
        ]
      else:
        a = cloud_table(key, kind, h, step, f)
      parts.append(a)
    a = combine(parts)
    if kind == "holes":
      a = a[a[:, 5] == 0]
    if kind == "error":
      a = a[a[:, 7] > 0]
    gain = len(a)
    if last:
      prior = combine(parts[:-1])
      if kind == "error":
        prior = prior[prior[:, 7] > 0]
      if kind == "holes":
        prior = prior[prior[:, 5] == 0]
      gain = len(np.setdiff1d(a[:, 0], prior[:, 0]))
  total = len(a)
  max_count = int(a[:, 1].max(initial=0))
  if total > 50000:
    a = a[np.random.default_rng(7).choice(total, 50000, replace=False)]
  v = a[:, 0].astype("i8")
  xyz = np.column_stack([v // 512**2, (v // 512) % 512, v % 512]) - 256
  e = a[:, 8:10] / np.maximum(a[:, 7, None], 1)
  return dict(
    total=total,
    max_count=max_count,
    new=gain,
    rows=np.round(np.c_[(xyz + 0.5) * step * 25, a[:, 1:8], e], 4).tolist(),
  )


def listing(q):
  pool = q.get("pool", "native")
  if pool not in ("native", "forks"):
    raise ValueError
  records = LISTS[pool]
  for k in (
    "suite",
    "group",
    "kind",
    "pair",
    "difficulty",
    "part",
    "grade",
    "batch",
    "status",
    "sign",
  ):
    if q.get(k):
      records = [x for x in records if x.get(k) == q[k]]
  if q.get("query"):
    phrase = q["query"].strip().upper()
    records = [x for x in records if phrase in x["id"] or phrase in x.get("parent", "")]
  if q.get("sort"):
    field = q["sort"]
    records = sorted(
      records,
      key=lambda x: (
        x.get(field) is None,
        x.get(field) if q.get("asc") == "1" else -(x.get(field) or 0),
      ),
    )
  start = int(q.get("offset", "0"))
  return dict(n=len(records), rows=records[start : start + 40])


LOCK = Lock()


class Handler(BaseHTTPRequestHandler):
  def do_GET(self):
    url = urlsplit(self.path)
    q = dict(parse_qsl(url.query))
    try:
      if url.path in sources:
        f = sources[url.path]
        data = f.read_bytes()
        mime = mimetypes.guess_type(f)[0]
      else:
        if url.path == "/api/summary":
          z = SUMMARY
        elif url.path == "/api/list":
          z = listing(q)
        elif url.path == "/api/replay":
          z = replay(q["id"])
        elif url.path == "/api/cloud":
          with LOCK:
            z = grid_cached(tuple(sorted(q.items())))
        else:
          return self.send_error(404)
        data = json.dumps(
          z, default=clean, allow_nan=False, separators=(",", ":")
        ).encode()
        mime = "application/json"
      self.send_response(200)
      self.send_header(
        "Content-Type", (mime or "application/octet-stream") + "; charset=utf-8"
      )
      self.send_header("Content-Length", str(len(data)))
      self.end_headers()
      self.wfile.write(data)
    except (KeyError, ValueError, IndexError):
      self.send_error(404)
    except (BrokenPipeError, ConnectionResetError):
      pass


def main():
  global \
    BATCH_KEYS, \
    SUMMARY, \
    LISTS, \
    CASES, \
    AL, \
    FAMILIES, \
    CASES_BY_BATCH, \
    IDS, \
    FORKS_BY_ID, \
    AXES
  from .base import AX

  AXES = AX
  parser = argparse.ArgumentParser()
  parser.add_argument("--port", type=int, default=8766)
  parser.add_argument("--dev", action="store_true")
  args = parser.parse_args()
  folder = ROOT / ("dev/dashboard" if args.dev else "dashboard")
  checked(sources["/robot.js"], read(MESH / "manifest.json")["files"]["robot.js"])
  SUMMARY = read(folder / "summary.json")
  SUMMARY["axes"] = JOINTS
  BATCH_KEYS = SUMMARY["batches"]
  LISTS = {k: read(folder / (k + ".json")) for k in ("native", "forks")}
  FORKS_BY_ID = defaultdict(list)
  for row in LISTS["forks"]:
    FORKS_BY_ID[row["id"]].append(row)
  CASES_BY_BATCH = {key: cases_of(key) for key in BATCH_KEYS}
  IDS = {k: indexed(cs) for k, cs in CASES_BY_BATCH.items()}
  CASES = {c["id"]: c for cs in CASES_BY_BATCH.values() for c in cs}
  FAMILIES = defaultdict(list)
  for c in CASES.values():
    FAMILIES[c["family_id"]].append(c)
  AL = {
    a["id"]: (a, i)
    for batch in BATCH_KEYS
    for i, a in enumerate(read(stage(batch) / "anchors.json")["anchors"])
  }
  server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
  print("READY", server.server_address, len(CASES), len(AL))
  server.serve_forever()


if __name__ == "__main__":
  main()
