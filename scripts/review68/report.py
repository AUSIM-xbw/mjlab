"""Publish a file:// site. The Git edition retains full resolution on selected clips."""

import argparse
import base64
import csv
import gzip
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import mesh
from .shared import (
  HERE,
  ROLES,
  SIDES,
  check,
  encode,
  input_data,
  load,
  read,
  read_table,
  save,
  seal,
  sealed,
  sha,
  verify_record,
  wave_path,
)

AXES = np.r_[0:2, 3:17]
WEB = HERE / "web"


def binary(x, zip_it):
  data = np.ascontiguousarray(x)
  raw = data.tobytes()
  if zip_it:
    raw = gzip.compress(raw, compresslevel=5, mtime=0)
  return [data.dtype.str, data.shape, base64.b64encode(raw).decode("ascii")]


def wave_arrays(run, m, row, d):
  a = {
    "target": input_data(row)["poses"],
    "common": d["common"],
    "trusted": d["trusted"],
  }
  for j, role in enumerate(ROLES):
    verify_record(run / "waves", m, role, row)
    w = load(wave_path(run / "waves", role, row))
    state = w["body_state"]
    cutoff = np.flatnonzero(w["failed"] | ~np.isfinite(state[1:]).all(1))
    n = int(cutoff[0]) if cutoff.size else len(state) - 1
    s = state[: n + 1]
    fields = dict(
      pose=s[:, 38:52],
      q=s[:, AXES],
      aux=s[:, [2, 17, 18]],
      v=s[:, 19 + AXES],
      cmd=w["receipt"][:n].reshape(n, 64),
      pre=w["pre"][:n],
      raw=w["raw_acceleration"][:n],
      selected=w["selected_acceleration"][:n],
      waist=w["waist_effort_nm"][:n],
      contact=w["contact"][:n],
      valid=d[role + "_valid"][: n + 1],
    )
    if n:
      fields.update(
        reward=d[role + "_weighted"],
        applicable=d[role + "_mask"],
        flags=d[role + "_flags"],
      )
    if j == 0:
      fields.update(
        status=w["teacher"][:n, 64:80].astype("i1"),
        ik=w["ik_result"],
        admit=w["ik_admitted"],
      )
    else:
      fields.update(host=w["host"][:n], constraint=w["constraint_flags"][:n])
    for key, x in fields.items():
      a[f"{j}_{key}"] = x
  return a


def overview(arrays):
  """Keep shared display knots plus extremes. The sample reader is disabled."""
  n = len(arrays["target"])
  paths = [arrays["target"].reshape(n, 14)]
  keep = {0, n - 1}
  for j in range(3):
    paths.append(arrays[f"{j}_pose"][:n])
  for path in paths:
    for i in (0, 7):
      pos = path[:, i : i + 3]
      keep.add(len(path) - 1)
      keep.update(pos.argmax(0))
      keep.update(pos.argmin(0))
      if len(pos) > 2:
        bend = np.linalg.norm(np.diff(pos, n=2, axis=0), axis=1)
        keep.update(bend.argsort()[-12:] + 1)
        dist = np.linalg.norm(pos - paths[0][: len(pos), i : i + 3], axis=1)
        keep.add(dist.argmax())
  keep.update(np.linspace(0, n - 1, 145, dtype=int))
  keep.update(range(0, n, 20))
  indices = np.array(sorted(keep))
  joints = []
  for j in range(3):
    v = np.column_stack((arrays[f"{j}_q"], arrays[f"{j}_aux"]))
    joints.append(binary(v[indices[indices < len(v)]], False))
  return dict(
    ticks=indices,
    joints=joints,
    xyz=[
      binary(p[indices[indices < len(p)]][:, [0, 1, 2, 7, 8, 9]].astype("<f4"), False)
      for p in paths
    ],
  )


def packet(folder, key, arrays, labels, d, start, end, lite):
  fields = {}
  for name, x in arrays.items():
    stop = end + 31 if name.endswith("_pose") or name.endswith("_valid") else end + 1
    fields[name] = binary(x[start:stop], lite)
  packet = dict(
    key=str(key), offset=start, end=end, compressed=lite, fields=fields, groups=labels
  )
  for side in (0, 1):
    fields[f"labels{side}"] = binary(d[f"labels{side}"][start : end + 1], lite)
  (folder / f"{key}.js").write_text("window.accept68(" + encode(packet) + ")\n")


def snippets(folder, key, row, arrays, start, end, review):
  """Portable CSVs preserve all available axes. A decision is at t, feedback at t+5."""
  file = folder / f"{key}.csv.gz"
  channels = ["x", "y", "z", "qx", "qy", "qz", "qw"]
  columns = [
    "session",
    "id",
    "event_id",
    "t_ms",
    "source_50hz",
    "controller",
    "left_common",
    "right_common",
  ]
  columns.extend(f"{side}_{ch}" for side in SIDES for ch in channels)
  groups = [
    ("q", 16),
    ("aux", 3),
    ("v", 16),
    ("pre", 48),
    ("raw", 16),
    ("selected", 16),
    ("cmd", 64),
    ("waist", 5),
    ("contact", 1),
    ("ik", 1),
    ("admit", 1),
    ("status", 16),
    ("host", 4),
    ("constraint", 16),
    ("valid", 1),
    ("flags", len(review["flags"])),
    ("reward", len(review["terms"])),
    ("applicable", len(review["terms"]) - 2),
  ]
  columns.extend(f"{signal}_{i}" for signal, count in groups for i in range(count))
  with (
    file.open("wb") as raw,
    gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=4) as stream,
  ):
    stream.write((",".join(columns) + "\n").encode())
    for t in range(start, end + 1):
      head = [
        row["session"],
        row["id"],
        key,
        t * 5,
        t // 4 + row["first_frame"] if t % 4 == 0 else "",
      ]
      for j, name in enumerate(["Target", *review["models"]]):
        p = arrays["target" if j == 0 else f"{j - 1}_pose"]
        pose = p[t].ravel().tolist() if t < len(p) else [""] * 14
        values = [*head, name, *arrays["common"][t].tolist(), *pose]
        for channel, width in groups:
          item = arrays.get(f"{j - 1}_{channel}")
          data = (
            np.atleast_1d(item[t]).tolist()
            if item is not None and t < len(item)
            else [""] * width
          )
          if len(data) != width:
            raise ValueError(f"Unexpected channel width: {channel}")
          values.extend(data)
        stream.write((",".join(map(str, values)) + "\n").encode())


def catalog(out, review, lite):
  obj = dict(review, lite=lite)
  obj["tracks"] = [
    {
      k: v
      for k, v in r.items()
      if k not in ("input_sha256",) and not k.startswith(("p95", "p99"))
    }
    for r in obj["tracks"]
  ]
  obj["matrix"] = [
    {
      k: r.get(k)
      for k in (
        "id",
        "controller",
        "complete",
        "failure",
        "corrected_ticks",
        "accepted",
        "packets",
      )
    }
    for r in obj["matrix"]
  ]
  obj["joints"] = read_table(out / "joints.csv")
  obj["behavior_pairs"] = read_table(out / "behavior_pairs.csv")
  save_site = out / "catalog.js"
  save_site.write_text("window.REVIEW68=" + encode(obj) + "\n")


def build(run, out, dest, lite):
  m = sealed(run / "manifest.json")
  products = sealed(out / "products.json")
  for name, digest in products["files"].items():
    check(out / name, digest)
  check(run / "manifest.json", read(out / "analysis.json")["manifest"])
  review = read(out / "review.json")
  examples = {x["event_id"]: x for x in review["clips"] if x["preview"]}
  if lite:
    verification = read(out / "verification.json")
    if verification["products"] != sha(out / "products.json") or verification[
      "site"
    ] != sha(out / "site.json"):
      raise ValueError("Verify the full report before exporting a preview")
    dest.mkdir(parents=True, exist_ok=False)
    for key in [
      *products["files"],
      "history.csv",
      "verification.json",
      "products.json",
      "products.sha256",
    ]:
      shutil.copyfile(out / key, dest / key)
    (dest / "samples").mkdir()
  folder = dest / "data"
  folder.mkdir(exist_ok=True)
  hashes = {int(r["id"]): r["sha256"] for r in read_table(out / "derived.csv")}
  per_track = defaultdict(list)
  if not lite:
    with gzip.open(out / "events.csv.gz", "rt") as f:
      for r in csv.DictReader(f):
        per_track[int(r["id"])].append(r)
  overview_index = {}
  for row in m["rows"]:
    idx = row["id"]
    if idx not in hashes:
      continue
    d = load(check(out / f"derived/{idx}.npz", hashes[idx]))
    arrays = wave_arrays(run, m, row, d)
    labels = d["label_names"].tolist()
    if lite:
      overview_index[idx] = overview(arrays)
      for key, x in examples.items():
        if x["id"] == idx:
          a, b = x["context_start_ms"] // 5, x["context_end_ms"] // 5
          packet(folder, key, arrays, labels, d, a, b, True)
          snippets(dest / "samples", key, row, arrays, a, b, review)
    else:
      packet(folder, idx, arrays, labels, d, 0, row["samples"] - 1, False)
      (folder / f"{idx}-events.js").write_text(
        "window.events68(" + str(idx) + "," + encode(per_track.pop(idx, [])) + ")\n"
      )
    print("Packaged", idx, flush=True)
  if lite:
    for idx, x in overview_index.items():
      (folder / f"{idx}-overview.js").write_text(
        f"window.overview68({idx}," + encode(x) + ")\n"
      )
  catalog(dest, review, lite)
  refresh(dest)


def refresh(out):
  """Re-render independently from the immutable wave and analysis stages."""
  for p in WEB.iterdir():
    if p.is_file():
      shutil.copyfile(p, out / p.name)
  mesh.pack(out)
  site = (
    [out / "robot.js"]
    + [out / p.name for p in WEB.iterdir() if p.is_file()]
    + [out / "catalog.js"]
  )
  site.extend(sorted((out / "data").glob("*.js")))
  site.extend(sorted((out / "samples").glob("*.csv.gz")))
  save(
    out / "site.json",
    dict(schema=2, files={str(p.relative_to(out)): sha(p) for p in site}),
  )
  seal(out / "site.json")


def report(run, out):
  if (out / "site.json").exists() and sealed(out / "site.json").get("schema") == 2:
    if (out / "samples").exists():
      raise ValueError("Rebuild a preview in a new directory from the full analysis")
    for k, v in sealed(out / "site.json")["files"].items():
      if k.startswith("data/"):
        check(out / k, v)
    review = read(
      check(out / "review.json", sealed(out / "products.json")["files"]["review.json"])
    )
    check(run / "manifest.json", read(out / "analysis.json")["manifest"])
    catalog(out, review, False)
    refresh(out)
  else:
    build(run, out, out, False)
  print((out / "index.html").as_uri())


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("run", type=Path)
  p.add_argument("dest", type=Path)
  args = p.parse_args()
  build(args.run, args.run / "report", args.dest, True)
