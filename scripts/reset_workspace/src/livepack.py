import base64
import hashlib
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np

B = Path(os.environ["MV"])
P = Path(os.environ["MZ"])
src = B / "src"
w = B / "work"
meta = json.loads((w / "asset.json").read_text())
meta["engineHash"] = hashlib.sha256((w / "reach").read_bytes()).hexdigest()
m = mj.MjModel.from_xml_path(str(P / "scene.xml"))
d = mj.MjData(m)
mj.mj_forward(m, d)


def T(n):
  b = d.body(n)
  t = np.eye(4)
  t[:3, :3] = b.xmat.reshape(3, 3)
  t[:3, 3] = b.xpos
  return t.tolist()


meta["waist"] = dict(
  yawFrame=T("waist01_link"),
  rollFrame=T("waist03_link"),
  pivot=d.xanchor[m.joint("Waist2_Joint").id].tolist(),
  sides=json.loads((P / "geometry.json").read_text())["sides"],
)
(w / "live-meta.json").write_text(json.dumps(meta, separators=(",", ":")))
if not (w / "live.bundle.js").exists():
  quit()


def data(tag, content):
  return '<script id="mw-' + tag + '" type="application/json">' + content + "</script>"


code = (w / "live.bundle.js").read_text()
assert "</script" not in code.lower()
html = (
  """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MZ2603 · 腰臂工作空间 | A2 @ P2</title>
<style>body{margin:0;background:#f3f5f7}
"""
  + (src / "style.css").read_text()
  + (src / "live.css").read_text()
  + """</style></head><body>
"""
  + (src / "live.html").read_text()
  + data("data", (w / "live-meta.json").read_text())
  + data("mesh", base64.b64encode((w / "mesh.gz").read_bytes()).decode("ascii"))
  + "<script>"
  + code
  + "</script>\n<!--\n"
  + (Path(os.environ["JSROOT"]) / "three/LICENSE").read_text()
  + "\n--></body></html>"
)
(w / "live.tmp").write_text(html)
(w / "live.tmp").replace(w / "live.html")

(B / "MZ2603-Reset-Workspace.html").write_bytes((src / "launcher.html").read_bytes())
