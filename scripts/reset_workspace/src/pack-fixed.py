import base64
import csv
import gzip
import json
import os
import subprocess
from pathlib import Path

import numpy as np

B = Path(os.environ["MV"])
d = B / "src"
w = B / "work"
dst = w / "waist-ellipse"
doc = json.loads((dst / "input.json").read_text())
report = json.loads((dst / "summary.json").read_text())
m = json.loads((w / "live-meta.json").read_text())
m["limits"] = doc["settings"]["limits"][0]
q = json.loads((w / "ellipse-locked.json").read_text())
n = 49 * 57 * 43
raw = (w / "ellipse-locked.bin").read_bytes()
states = raw[2 * len(q["hips"]) : 2 * len(q["hips"]) + 2 * n]
assert len(states) == n * 2
m["stats"] = report["combined"]
m["examples"] = []
for side in (0, 1):
  hip = [float(np.degrees(v)) for v in [(-0.5 if side == 0 else 0.5), 0.5]]
  off = (340, 120, -100)
  body = subprocess.check_output(
    [w / "reach", os.environ["IK"]],
    input=json.dumps({**q, "hips": [hip]}).encode(),
    env={**os.environ, "OMP_NUM_THREADS": "12"},
  )
  cells = np.frombuffer(body, "u1", count=2 * n, offset=2)
  idx = (
    side * n + off[0] // 20 + 16 + 49 * (18 + off[1] // 20 + 57 * (17 + off[2] // 20))
  )
  assert cells[idx] == 1
  row = np.frombuffer(
    body, "<f4", offset=2 + 2 * n + int((cells[:idx] == 1).sum()) * 80, count=20
  )
  assert row[5] >= 3
  m["examples"].append(
    dict(arms=row[6:].reshape(2, 7).tolist(), hip=hip, gap=float(row[5]))
  )
html = (d / "fixed-view.html").read_text()
stats = ""
for s, c in enumerate(["L", "R"]):
  v = m["stats"]["any"][s]
  pct = v / report["positions_per_arm"] * 100
  stats += f'<div class="stats {c}"><div class="row"><span class="key"><i></i>{"左手动" if s == 0 else "右手动"}</span><small>{"右" if s == 0 else "左"}手固定</small><strong>{v:,}</strong><span class="pct">{pct:.1f}%</span></div><div class="track"><div style="width:{pct}%"></div></div></div>'
angles = {
  (round(float(t["yaw_rad"]) * 10), round(float(t["pitch_rad"]) * 10)): t
  for t in csv.DictReader((dst / "waist-coverage.csv").open())
  if t["regular"] == "1"
}
grid = ""
for k in range(8, -1, -1):
  grid += f'<span class="y">{k / 10:.1f}</span>'
  for j in range(-5, 6):
    t = angles[(j, k)]
    left, right = int(t["left_kept"]), int(t["right_kept"])
    col = "both" if left and right else "L" if left else "R" if right else "zero"
    tip = f"Pitch {k / 10:.1f} rad · Yaw {j / 10:.1f} rad　左手 {left:,} 点，右手 {right:,} 点"
    grid += f'<span class="cell {col}" title="{tip}" aria-label="{tip}"></span>'
grid += "<span></span>" + "".join(
  f'<span class="x">{t}</span>'
  for t in ["−0.5", "", "", "", "", "0", "", "", "", "", "0.5"]
)


def embed(name, data):
  return '<script type="application/json" id="' + name + '">' + data + "</script>"


code = (w / "fixed.bundle.js").read_text()
assert "</script" not in code.lower()
bundle = (
  embed("data", json.dumps(m, separators=(",", ":")))
  + embed("mesh", base64.b64encode((w / "mesh.gz").read_bytes()).decode())
  + embed("status", base64.b64encode(gzip.compress(states, mtime=0)).decode())
  + "<script>"
  + code
  + "</script>\n<!--\n"
  + (Path(os.environ["JSROOT"]) / "three/LICENSE").read_text()
  + "\n-->"
)
out = dst / "MZ2603-Waist-Fixed.html"
out.write_text(
  html.replace("<!--STATS-->", stats)
  .replace("<!--MAP-->", grid)
  .replace("<!--BUNDLE-->", bundle)
)
print(out.stat().st_size, "bytes")
config = dict(
  schema="mz2603.fixed-ellipsoid/1",
  settings=json.loads((w / "ellipse-profile.json").read_text()),
  query=q,
  source=doc["source"],
  frame=doc["frame"],
  reset=doc["reset"],
  extentOrder=doc["arm_extent_order"],
  policy={
    **doc["policy"],
    "other_arm": "TCP held at reset position and orientation in base_link, arm joints may move",
  },
  fingerprints=doc["fingerprints"],
  yaw_rad=[-0.5, 0.5],
  pitch_rad=[0, 0.8],
  roll_rad=0,
  examples=m["examples"],
  audit=report,
)
(dst / "fixed-parameters.json").write_text(
  json.dumps(config, indent=2, ensure_ascii=False)
)
