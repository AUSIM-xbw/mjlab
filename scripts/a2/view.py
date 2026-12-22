"""Offline STL timelines, rendered from measured 19-joint feedback. One file per trial."""

import base64
import json
import multiprocessing
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from benchmark_v1.common import (
  HERE,
  SOURCE,
  checked,
  episode,
  read,
  save,
  sha,
  table,
  wavepath,
)
from pilot06.base import ROOT, frozen, wave
from review68.mesh import pack
from t03.replay import bundle, motion

from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_teleop.standard_motion.inputs import load_synthetic

Z = Path(os.environ["Z"])
BV = Path(os.environ["BENCH"])
PREV = Path(os.environ["O6"])
OUT = Z / "viewer"
JS = """
let TARGETS=[];
function acceptReplay(key,packed,encoded){
 if(key!==pending)return;
 const bytes=Uint8Array.fromBase64?Uint8Array.fromBase64(encoded):Uint8Array.from(atob(encoded),k=>k.charCodeAt(0));
 const p=new Float32Array(bytes.buffer);
 TARGETS=Array.from({length:p.length/14},(_,i)=>[p.subarray(i*14,i*14+7),p.subarray(i*14+7,i*14+14)]);
 attachMotion(key,packed);
}
"""


def assets(dest):
  (dest / "data").mkdir(parents=True, exist_ok=True)
  for name in ["robot-view.js", "spatial.js"]:
    shutil.copy2(HERE.parent / "review68/web" / name, dest)
  src = HERE.parent / "t03/web"
  shutil.copy2(src / "style.css", dest)
  html = (
    (src / "index.html")
    .read_text()
    .replace("T03", "A2 · P2")
    .replace("三台机器人三维叠加回放", "机器人三维叠加回放")
    .replace(
      "勾选图层叠加查看。全部使用实测关节反馈。",
      "每帧 5 ms，采用仿真关节反馈。P1 图层为历史对照。",
    )
    .replace("均方根，A1", "均方根，教师")
    .replace(
      '<div id="layers">',
      '<label><input id="targets" type="checkbox" checked /> 双手目标 · 紫色圆心和姿态轴</label><div id="layers">',
    )
  )
  (dest / "index.html").write_text(html)
  s = (src / "player.js").read_text()
  s = (
    s[: s.index("  const standard =")]
    + """  const standard = c.models;
  layers.forEach(({ box }, i) => { box.style.display = i < c.models.length ? "" : "none"; });
"""
    + s[s.index("  layers.forEach") :]
  )
  s = s.replace(
    "select.value = c.models.includes(value)",
    'select.value = i>=standard.length ? "" : c.models.includes(value)',
  )
  s = s.replace(
    '  $("rig").textContent =',
    '  if ($("targets").checked) drawTargets(camera, cursor);\n  $("rig").textContent =',
    1,
  )
  targets = (HERE / "targets.js").read_text()
  if dest.name == "Train68":
    for j in [19, 20]:
      s = s.replace(f"v[{j}].toFixed(2)", f'v[{j}]<0 ? "—" : v[{j}].toFixed(2)')
    targets = targets.replace(
      "const center =", "if (!pose.slice(3).some(Boolean)) return; const center ="
    ).replace(
      "const p = project(TARGETS",
      "if (!TARGETS[k][i].slice(3).some(Boolean)) break; const p = project(TARGETS",
    )
  (dest / "player.js").write_text(s + JS + targets)
  save(dest / "manifest.json", read(Z / "validation68/manifest.json"))
  pack(dest)


def timed_targets(ep, c):
  from dataclasses import replace

  from benchmark_v1.common import DT

  time = np.arange(int(ep.stamp_ns.max() // DT) + 1) * DT
  assert np.all(np.diff(ep.stamp_ns) > 0)
  i = np.searchsorted(ep.stamp_ns, time, side="right") - 1
  with np.load(c["input"]) as z:
    ok = z["target_valid"][i, :2].astype(bool)
  x = ep.poses[i].copy()
  ok &= ((i >= 0) & (time - ep.stamp_ns[i] < DT))[:, None]
  ok &= np.isfinite(x[:, :2]).all(2) & (np.linalg.norm(x[:, :2, 3:], axis=2) > 1.0e-8)
  x[:, :2][~ok] = [0, 0, 0, 0, 0, 0, 1]
  return replace(ep, poses=x), ok


def one(job):
  dest, tag, c = job
  uid = str(c["id"])
  name = uid + ".npz"
  f = BV / "manifests"
  if tag == "Pilot06":
    sources = {"A2@P2": wave(c), "A1@P1": PREV / "waves/A1" / c["suite"] / name}
    ep = episode(ROOT, c)
    group = "06 · " + c["suite"]
  elif tag in ("L2", "L1"):
    sources = {
      k + "@P2": wavepath(Z / "benchmark" / tag, k, c) for k in ["A2", "A1", "H50"]
    }
    sources.update({k + "@P1": wavepath(BV / "L2", k, c) for k in ["A1", "H50"]})
    ep = episode(f, c)
    group = "V1 · " + c["suite"]
  elif tag == "standard":
    sources = {
      "A2@P2": Z / tag / "waves/A2" / name,
      "A1@P1": SOURCE / tag / "waves/A1" / name,
      "H50@P1": SOURCE / tag / "waves/H50" / name,
    }
    ep = load_synthetic(checked(c["input"], c["input_sha256"]))
    group = "标准动作"
  else:
    if tag == "train68":
      sources = {
        "A2@P2": Z / tag / "waves/teacher" / name,
        "A1@P1": Path(os.environ["T05"]) / "replay/A1/train68/waves/teacher" / name,
        "H50@P1": Path(os.environ["T04"]) / "replay/H50/train68/waves" / name,
      }
    else:
      sources = {
        "A2@P2": Z / tag / "waves/teacher" / name,
        "A1@P1": SOURCE / tag / "waves/teacher" / name,
        "H50@P1": SOURCE / tag / "waves/baseline" / name,
      }
    ep = read_npz(checked(c["input"], c["input_sha256"]))
    group = "Train68" if tag == "train68" else "Validation68"
  if tag == "train68":
    ep, visible = timed_targets(ep, c)
  key = tag + "_" + uid
  last = (len(ep.poses) - 1) * 5
  rec = dict(
    key=key,
    id=uid,
    kind=group,
    category=c.get("scenario", c.get("kind", tag)),
    input_sha256=c["input_sha256"],
    first_ms=0,
    last_ms=last,
    from_ms=0,
    to_ms=last,
    session=c.get("session"),
  )
  traces = {}
  for k, p in sources.items():
    meta = read(p.with_suffix(".json"))
    with np.load(checked(p, meta["sha256"])) as raw:
      w = {a: raw[a] for a in ["body_state", "failed", "receipt"]}
      w["contact"] = raw["contact_mm" if "contact_mm" in raw else "contact"]
      w["raw_acceleration"] = (
        raw["request"]
        if "request" in raw
        else raw["raw"]
        if "raw" in raw
        else raw["raw_acceleration"]
      )
      if "bypass" in raw:
        w["raw_acceleration"][raw["bypass"]] = 0
      frame, fk = motion(w, ep)
      if tag == "train68":
        frame[:, 19:21][~visible[: len(frame)]] = -1
        frame[:, 21:23][~visible[: len(frame)]] = -1
      traces[k] = (frame, fk, meta)
  checks = bundle(dest, rec, traces)
  p = dest / "data" / (key + ".js")
  arr = ep.poses[:, :2].astype("<f4")
  if tag == "train68":
    arr[~visible] = 0
  r = p.read_text().strip().replace("attachMotion(", "acceptReplay(", 1)
  p.write_text(r[:-1] + ',"' + base64.b64encode(arr.tobytes()).decode() + '")\n')
  rec["sha256"] = sha(p)
  return rec, checks


def manifest(dest, recs):
  (dest / "README.txt").write_text(
    "请完整解压，在 Chrome 中打开 index.html。各图层可单独开关并切换模型。以仿真关节反馈驱动 STL 网格，紫色为手部目标。时间按 5 ms 对齐。Train68 只显示对应 5 ms 内有有效源戳的手部目标，缺失时该手的误差显示为横线。回放仅含目标主窗，尾段及数值真值见对应逐拍包。\n"
  )
  save(
    dest / "manifest.json",
    dict(
      collection=dest.name,
      dt_ns=5_000_000,
      frame_zero=0,
      poses="measured sim joint state",
      clips=len(recs),
      frames=sum(x["frames"] for x in recs),
      files={
        f.name: sha(f)
        for f in sorted(dest.iterdir())
        if f.is_file() and f.name != "manifest.json"
      },
      index="clips.csv",
    ),
  )


def main():
  kind = sys.argv[1]
  dest = OUT / kind
  assets(dest)
  if kind == "Pilot06":
    tasks = [(dest, kind, c) for c in frozen()]
  elif kind == "Train68":
    tasks = [(dest, "train68", c) for c in read(Z / "train68/manifest.json")["rows"]]
  elif kind == "Legacy":
    tasks = [
      (dest, tag, c)
      for tag, k in [("standard", "cases"), ("validation68", "rows")]
      for c in read(Z / tag / "manifest.json")[k]
    ]
  else:
    level = "L1" if kind == "test" else "L2"
    cases = read(BV / "manifests/manifest.json")["cases"]
    tasks = [
      (dest, level, c) for c in cases if level == "L2" or c["id"] == "S05_1.25Hz"
    ]
    tasks.sort(key=lambda x: x[2]["id"] != "S05_1.25Hz")
  if kind == "Train68":
    tasks.sort(key=lambda row: row[2]["id"] != 102416)
  with multiprocessing.get_context("fork").Pool(5) as pool:
    results = list(pool.imap(one, tasks))
  recs = [r for r, _ in results]
  save(dest / "checks.json", results[0][1][:9])
  save(dest / "all_checks.json", [c for _, checks in results for c in checks])
  table(dest / "clips.csv", recs)
  (dest / "catalog.js").write_text(
    "window.PLAYLIST=" + json.dumps(recs, ensure_ascii=False) + ";\n"
  )
  manifest(dest, recs)
  print(kind, len(results), sum(x["frames"] for x in recs))


if __name__ == "__main__":
  main()
