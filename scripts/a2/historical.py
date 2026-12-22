"""Pair A2 on P2 with the frozen P1 references, retaining each source's limit definitions."""

import os
import shutil
import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from benchmark_v1.common import SOURCE, checked
from review68 import analysis
from review68.shared import load, save, seal, sealed, sha, verify_record, wave_path

from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep

Z = Path(os.environ["Z"])


@lru_cache(maxsize=1)
def original():
  rule, _ = analysis.parameters()
  old = sealed(SOURCE / "standard/manifest.json")
  return replace(
    rule, lower=np.array(old["q_lower_rad"]), upper=np.array(old["q_upper_rad"])
  ), ConstrainedStep(Z / "assets/P1/controller.yaml")


def record(m, role, row):
  folder, key, p = m["source_roles"][role]
  path = Path(folder)
  src = sealed(path / "manifest.json")
  info = verify_record(path / "waves", src, key, row)
  wp = wave_path(path / "waves", key, row)
  info.update(role=role, path=str(wp), origin_role=key, plant=p)
  return info, load(wp), original() if p == "P1" else analysis.parameters()


def validation(tag, src, root, dest, old, cur):
  out = dest / "report"
  out.mkdir(exist_ok=True)
  shutil.copy2(src / "report/thresholds.json", out)
  cur["models"].update(
    baseline=old["models"]["teacher"], candidate=old["models"]["baseline"]
  )
  cur["source_roles"] = {
    "teacher": [str(root), "teacher", "P2"],
    "baseline": [str(src), "teacher", "P1"],
    "candidate": [str(src), "baseline", "P1"],
  }
  cur["historical_roles_only"] = ["baseline", "candidate"]
  assert cur["rows"] == old["rows"]
  save(dest / "manifest.json", cur)
  seal(dest / "manifest.json")
  physical = {}
  for role, (folder, key, _) in cur["source_roles"].items():
    path = Path(folder)
    p = sealed(path / "manifest.json")
    physical[role] = [
      verify_record(path / "waves", p, key, r)["sha256"] for r in cur["rows"]
    ]
  save(
    dest / "physical.json", dict(manifest=sha(dest / "manifest.json"), waves=physical)
  )
  seal(dest / "physical.json")
  analysis.analyze(dest, out)


def standard(tag, src, root, dest, old, cur):
  from mz2603_standard_analysis import analyze

  for name, h in old["config_sha256"].items():
    shutil.copy2(checked(src / name, h), dest / name)
  cur["controllers"]["candidate"] = dict(
    name="A2", sha256=cur["controllers"]["models"]["A2"]
  )
  cur["reference_P1"] = ["A1", "H50"]
  (dest / "waves").mkdir(exist_ok=True)
  for k in ["A1", "H50", "A2", "policy_frozen.json"]:
    if k in ["A1", "H50"]:
      cur["controllers"]["models"][k] = old["controllers"]["models"][k]
    p = dest / "waves" / k
    if not p.is_symlink():
      p.symlink_to((root if k == "A2" else src) / "waves" / k)
  save(dest / "manifest.json", cur)
  seal(dest / "manifest.json")
  analyze(dest, dest / "report", "analysis")


def main():
  tag = sys.argv[1]
  src = SOURCE / tag
  root = Z / tag
  dest = root / "paired"
  dest.mkdir(exist_ok=True)
  old = sealed(src / "manifest.json")
  cur = sealed(root / "manifest.json")
  (standard if tag == "standard" else validation)(tag, src, root, dest, old, cur)


if __name__ == "__main__":
  main()
