"""Replay historical protocols in fresh contexts with the original inputs and initial states."""

import os
import sys
from pathlib import Path

from benchmark_v1.common import SOURCE, checked, read, save, sha
from benchmark_v1.runtime import configure, h50_root, teacher_files
from mz2603_standard_replay import teacher_replay
from review68 import replay
from review68.shared import seal, sealed


def main():
  configure()
  t = teacher_files(revision="A2")
  model = replay.model("A2", t.native)
  tag = sys.argv[1]
  base = (
    Path(os.environ["T05"]) / "replay/A1/train68" if tag == "train68" else SOURCE / tag
  )
  z = Path(os.environ["Z"])
  dst = z / tag
  dst.mkdir(exist_ok=True)
  source = base / "manifest.json"
  m = sealed(source)
  m.update(
    parent_manifest=str(source),
    parent_sha256=sha(source),
    physics="P2",
    current_roles=["teacher"],
    historical_roles_only=["baseline", "candidate"],
  )
  if tag in ("validation68", "train68"):
    m["use_manifest_initial_state"] = tag == "train68"
    m["models"]["teacher"] = model
    bridge = checked(
      h50_root() / "lanes.so", read(h50_root() / "freeze/abi.json")["library"]
    )
    m["contract"]["assets"].update(
      teacher=t.provenance,
      solver_files={
        x.name: sha(x)
        for x in (t.native, t.executor, t.controller, t.ik, t.urdf, bridge)
      },
    )
    m.setdefault("locations", {})["native"] = str(t.native.parent)
    m["contract"]["sources"] = replay.sources()
    m["command"] = sys.argv
    m["checkout"] = "9ee4619f + A2 patch"
    save(dst / "manifest.json", m)
    seal(dst / "manifest.json")
    rows = [
      r for r in m["rows"] if not (dst / "waves/teacher" / f"{r['id']}.json").exists()
    ]
    if rows:
      replay.teacher(dst / "waves", m, rows)
  else:
    b = read(z / "pilot06/bank.json")
    for k, name in zip(
      ("velocity_rad_s", "acceleration_rad_s2", "q_lower_rad", "q_upper_rad"),
      ("vmax", "amax", "lower", "upper"),
      strict=True,
    ):
      m[k] = b[name]
    m["controllers"]["teacher"] = t.provenance
    m["controllers"]["models"] = {"A2": model["sha256"]}
    for c in m["cases"]:
      c["input"] = str(base / c["input"])
    save(dst / "manifest.json", m)
    seal(dst / "manifest.json")
    rows = [
      r for r in m["cases"] if not (dst / "waves/A2" / (r["id"] + ".json")).exists()
    ]
    if rows:
      teacher_replay(rows, dst / "waves", m["controllers"]["models"], "A2")


if __name__ == "__main__":
  main()
