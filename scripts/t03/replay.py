"""Small offline STL comparator with synchronized measured joints, no input recordings."""

import base64
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from review68.shared import check, read, read_table, save, seal, sealed, sha, table

from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_teleop.standard_motion.inputs import load_synthetic
from mjlab.tasks.mz2603_teleop.standard_motion.metrics import angle, norm

from .effects import index
from .layout import DONOR, REF, location
from .pairs import all_models, label
from .poses import WARM_MS

HERE = Path(__file__).resolve().parent
FIELDS = [
  *(f"q{i}" for i in range(19)),
  "left_mm",
  "right_mm",
  "left_deg",
  "right_deg",
  "correction_rms",
  "contact_mm",
]


def clips(rows):
  picked = {}
  for r in rows:
    if r["source"] == "fixed":
      picked[r["window"]] = r
  found = set()
  for r in sorted(rows, key=lambda r: int(r["rank"] or 0)):
    if (
      r["category"] not in ("better", "worse", "typical")
      or r["metric"] != "position_mm"
    ):
      continue
    key = r["source"], r["category"], r["hand"]
    if key in found:
      continue
    found.add(key)
    picked.setdefault(r["window"], r)
  return list(picked.values())


def motion(w, ep):
  # Error at the displayed feedback timestamp. Executed correction from the
  # preceding 5-ms interval. Never use a replay action as a source of q.
  state = w["body_state"]
  fail = np.flatnonzero(w["failed"] | ~np.isfinite(state[1:]).all(1))
  n = min(len(ep.poses), int(fail[0]) + 1 if fail.size else len(state))
  fk = state[:n, 38:52].reshape(-1, 2, 7).astype(float)
  ref = ep.poses[:n, :2]
  mm = norm(fk[:, :, :3] - ref[:, :, :3]) * 1000
  deg = np.column_stack([angle(fk[:, h, 3:], ref[:, h, 3:]) for h in range(2)])
  difference = w["receipt"][: n - 1, 3] - w["raw_acceleration"][: n - 1]
  rms = np.r_[0, np.sqrt((difference**2).mean(1))]
  contact = np.r_[0, w["contact"][: n - 1]]
  a = np.column_stack((state[:n, :19], mm, deg, rms, contact)).astype("<f4")
  if a.shape != (n, len(FIELDS)) or not np.isfinite(a).all():
    raise ValueError("Invalid feedback")
  return a, fk


def bundle(dest, entry, traces):
  block = {}
  index_rows = []
  key = entry["key"]
  i, j = entry["first_ms"] // 5, entry["last_ms"] // 5 + 1
  for model, (data, fk, proof) in traces.items():
    arr = data[i:j]
    if proof["input_sha256"] != entry["input_sha256"]:
      raise ValueError("Unpaired clips")
    block[model] = base64.b64encode(arr.tobytes()).decode()
    for t in sorted({0, len(arr) // 2, len(arr) - 1}) if len(arr) else []:
      index_rows.append(
        dict(
          clip=key,
          model=model,
          frame=t,
          ms=(i + t) * 5,
          frames=len(arr),
          q19=arr[t, :19].tolist(),
          wrists=fk[t + i].tolist(),
          input_sha256=entry["input_sha256"],
          wave_sha256=proof.get("wave_sha256", proof.get("sha256")),
        )
      )
  path = dest / "data" / (key + ".js")
  path.write_text(
    "attachMotion("
    + json.dumps(key)
    + ","
    + json.dumps(block, separators=(",", ":"))
    + ")\n"
  )
  entry.update(
    sha256=sha(path),
    frames=j - i,
    models=list(block),
    width=len(FIELDS),
    complete=sum(len(x[0][i:j]) == j - i for x in traces.values()),
  )
  return index_rows


def prepare(run, dest, keys, win, special=True):
  key0 = ("P1", REF) if ("P1", REF) in keys else ("P0", REF)
  robot = location(run, *key0, "validation68") / "report/robot.js"
  (dest / "data").mkdir(parents=True, exist_ok=True)
  shutil.copyfile(robot, dest / "robot.js")
  for file in ("robot-view.js", "spatial.js"):
    shutil.copyfile(HERE.parent / "review68/web" / file, dest / file)
  for file in ("index.html", "player.js", "style.css"):
    shutil.copyfile(HERE / "web" / file, dest / file)
  items = []
  samples = []
  selected = clips(read_table(win / "attribution.csv"))
  specs = defaultdict(list)
  anchor = sealed(DONOR / "validation68/manifest.json")
  for rec in selected:
    idx = int(rec["id"])
    old = next(r for r in anchor["rows"] if r["id"] == idx)
    if rec["input_sha256"] != old["input_sha256"]:
      raise ValueError(idx)
    entry = dict(
      key=rec["window"],
      kind="V68",
      category=rec["category"],
      source=rec["source"],
      hand=rec["hand"],
      first_ms=int(rec["context_start_ms"]),
      last_ms=int(rec["context_end_ms"]),
      from_ms=int(rec["start_ms"]),
      to_ms=int(rec["end_ms"]),
      id=str(idx),
      input_sha256=old["input_sha256"],
      session=old["session"],
    )
    specs["validation68", str(idx)].append((entry, old))
    items.append(entry)
  standard = DONOR / "standard"
  cfg = read(standard / "thresholds.json")
  for row in sealed(standard / "manifest.json")["cases"]:
    idx = row["id"]
    name = cfg["primary_window"][row["scenario"]]
    a, b = row["windows"][name]
    entry = dict(
      key=idx,
      id=idx,
      kind="S01–S08",
      category=name,
      first_ms=0,
      last_ms=(row["samples"] - 1) * 5,
      from_ms=a * 5,
      to_ms=b * 5,
      input_sha256=row["input_sha256"],
    )
    specs["standard", idx].append((entry, row))
    items.append(entry)
  src = index(run, keys)
  for (suite, idx), group in specs.items():
    row = group[0][1]
    ep = (read_npz if suite == "validation68" else load_synthetic)(
      check(DONOR / suite / row["input"], row["input_sha256"])
    )
    traces = {}
    for key in keys:
      meta = src[key, suite, idx]
      with np.load(check(Path(meta["wave"]), meta["wave_sha256"])) as w:
        traces[label(key)] = (*motion(w, ep), meta)
    for entry, _ in group:
      samples.extend(bundle(dest, entry, traces))
    print("Clips", suite, idx, len(samples), flush=True)
  if special:
    for kind in ("E1", "E3-G"):
      root = run / "special" / kind
      m = sealed(root / "physical.json")
      for r in m["cases"]:
        idx = r["id"]
        ep = (load_synthetic if kind == "E1" else read_npz)(
          check(r["input"], r["input_sha256"])
        )
        traces = {}
        for name in m["models"]:
          meta = next(x for x in m["matrix"] if x["id"] == idx and x["model"] == name)
          with np.load(
            check(root / "waves" / name / (idx + ".npz"), meta["sha256"])
          ) as w:
            traces[label(("P1", name))] = (*motion(w, ep), meta)
        entry = dict(
          key=idx,
          id=idx,
          kind=kind,
          category=r.get("side", "static"),
          hand=r.get("hand", "left"),
          first_ms=0,
          last_ms=(r["samples"] - 1) * 5,
          from_ms=WARM_MS if kind == "E3-G" else 0,
          to_ms=WARM_MS + 500 if kind == "E3-G" else (r["samples"] - 1) * 5,
          input_sha256=r["input_sha256"],
        )
        samples.extend(bundle(dest, entry, traces))
        items.append(entry)
  table(dest / "clips.csv", items)
  save(dest / "probes.json", samples)
  (dest / "catalog.js").write_text(
    "window.PLAYLIST=" + json.dumps(items, ensure_ascii=False) + "\n"
  )
  report = dest / "catalog.json"
  save(
    report,
    dict(
      models=[label(k) for k in keys],
      fields=FIELDS,
      episodes=len(items),
      profiles=sorted({key[0] for key in keys}),
      clips=items,
      timing="feedback at source t; correction over (t-5 ms,t]. Initial correction undefined",
      hashes={
        p.name: sha(p)
        for p in sorted(dest.iterdir())
        if p.is_file() and p.name not in ("catalog.json", "catalog.sha256")
      },
    ),
  )
  seal(report)


if __name__ == "__main__":
  run = Path(sys.argv[1])
  prepare(run, run / "viewer", all_models(run), run / "tables/windows")
