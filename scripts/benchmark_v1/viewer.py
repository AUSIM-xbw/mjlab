"""On-demand, original STL feedback replay for two real controllers and target frames."""

import json
import shutil

from t03.replay import bundle, motion

from .common import (
  HERE,
  MODELS,
  SOURCE,
  checked,
  episode,
  load,
  read,
  save,
  sha,
  wavepath,
)


def render(folder, dest, c, start, end):
  source = HERE.parent / "t03/web"
  web = HERE.parent / "review68/web"
  a = round(200 * start)
  b = min(c["samples"] - 1, round(200 * end))
  if not 0 <= a < b:
    raise ValueError("Select a non-empty span inside the case")
  target = dest / "viewer" / f"{c['id']}_{a}_{b}"
  (target / "data").mkdir(parents=True, exist_ok=True)
  ep = episode(folder, c)
  rec = dict(
    key="comparison",
    id=c["id"],
    kind=c["suite"],
    category=c["scenario"],
    input_sha256=c["input_sha256"],
    first_ms=a * 5,
    last_ms=b * 5,
    from_ms=a * 5,
    to_ms=b * 5,
    session=c.get("session"),
  )
  traces = {}
  for m in MODELS:
    f = wavepath(dest, m, c)
    meta = read(f.with_suffix(".json"))
    w = load(checked(f, meta["sha256"]))
    w.update(raw_acceleration=w["request"], contact=w["contact_mm"])
    traces["P1/" + m] = (*motion(w, ep), meta)
  samples = bundle(target, rec, traces)
  save(target / "checks.json", samples)
  robots = SOURCE / "validation68/report/robot.js"
  shutil.copyfile(robots, target / "robot.js")
  rec.update(mesh_sha256=sha(robots))
  for asset in ["robot-view.js", "spatial.js"]:
    shutil.copyfile(web / asset, target / asset)
  shutil.copyfile(source / "style.css", target / "style.css")
  html = (
    (source / "index.html")
    .read_text()
    .replace("T03", "Benchmark V1")
    .replace("三台机器人", "A1 和 H50 整机")
  )
  html = html.replace(
    '<div id="layers">',
    '<label><input id="targets" type="checkbox" checked /> 双手目标 · 紫色圆心和姿态轴</label><div id="layers">',
  )
  (target / "index.html").write_text(html)
  player = (source / "player.js").read_text()
  player = player.replace("for (let i = 0; i < 3; i++)", "for (let i = 0; i < 2; i++)")
  player = (
    player[: player.index("  const standard =")]
    + """  const standard = ["P1/A1","P1/H50"];\n"""
    + player[player.index("  layers.forEach") :]
  )
  player = player.replace(
    '  $("rig").textContent =',
    """  if ($("targets").checked) drawTargets(camera, cursor);
  $("rig").textContent =""",
    1,
  )
  (target / "player.js").write_text(player + "\n" + (HERE / "targets.js").read_text())
  (target / "catalog.js").write_text(
    "window.PLAYLIST="
    + json.dumps([rec])
    + ";\nwindow.TARGETS="
    + json.dumps(ep.poses[a : b + 1, :2].round(8).tolist(), separators=(",", ":"))
    + ";\n"
  )
  print(target / "index.html", flush=True)
  return target
