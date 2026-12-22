"""Bind the user-authorized Anchor amendment to the original gate and source snapshot."""

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from b0_track.pipeline import timestamp
from review68.shared import ROOT, check, save, seal, sealed, sha

CHANGED = (
  "scripts/b0_track/training.py",
  "scripts/b0_track/endpoint.py",
  "scripts/t03/job.py",
)
NEW = ("scripts/t03/revision.py", "scripts/t03/anchor.py", "scripts/t03/recovery.py")
POLICY: dict[str, Any] = dict(
  version=2,
  scope="T03 P1 only",
  anchor_mode="monitor",
  anchor_warning=1.0,
  stop_kl=0.1,
  physical=True,
  nonfinite=True,
  continuation="B",
  eligible_original=["B0-P1", "E2", "E3-0", "E3-A", "E3-W"],
  new_training=["E3-B", "E3-C", "E3-D"],
)
REVISION = "anchor/revision.json"


def enabled(run):
  return (run / REVISION).is_file()


RESET = "anchor/reset_check.json"
RESET_FILES = (
  "scripts/b0_track/training.py",
  "scripts/t03/recovery.py",
  "scripts/t03/revision.py",
  "scripts/t03/amended_queue.py",
)


def reset_revision(run, name):
  if (run / RESET).exists() and name in sealed(run / RESET)["groups"]:
    return sha(run / RESET)
  return None


def verify_sources(run):
  gate = sealed(run / "engineering/accepted.json")
  prior = sealed(check(run / "source.json", gate["source"]))
  replacement = {}
  if enabled(run):
    rev = sealed(run / REVISION)
    if (
      rev["policy"] != POLICY
      or rev["original"] != gate["source"]
      or rev["protocol"] != gate["protocol"]
    ):
      raise ValueError("Amendment or original approval mismatch")
    replacement = rev["overrides"]
    if set(replacement) != set(CHANGED + NEW):
      raise ValueError("Only the signed T03 change set may override the initial gate")
    for f, h in replacement.items():
      check(run / "anchor/source" / f, h)
    active = dict(replacement)
    if (run / RESET).is_file():
      fix = sealed(run / RESET)
      if (
        fix["parent"] != sha(run / REVISION)
        or set(fix["overrides"]) != set(RESET_FILES)
        or not set(fix["groups"]) <= set(POLICY["eligible_original"])
      ):
        raise ValueError("Invalid reset verifier revision")
      for f, h in fix["overrides"].items():
        check(run / "anchor/reset-source" / f, h)
      active.update(fix["overrides"])
    for f, h in active.items():
      check(ROOT / f, h)
  for f, h in prior["frozen"].items():
    check((run / "source" if f in replacement else ROOT) / f, h)
  return sha(run / REVISION) if replacement else None


def authorize(run):
  if enabled(run):
    print("Already sealed", verify_sources(run))
    return
  dest = run / "anchor"
  dest.mkdir(exist_ok=True)
  gate = sealed(run / "engineering/accepted.json")
  src = sealed(check(run / "source.json", gate["source"]))
  check(run / "protocol.json", gate["protocol"])
  for f, h in src["frozen"].items():
    check(run / "source" / f, h)
    if f not in CHANGED:
      check(ROOT / f, h)
  for name in POLICY["new_training"]:
    if (run / "groups" / name / "train").exists():
      raise ValueError("A pending group has started: " + name)
  for name in POLICY["eligible_original"][:4]:
    proof = sealed(run / "anchor/inspection" / (name + ".json"))
    if proof["category"] != "B" or proof["trigger"] != ["anchor_rms"]:
      raise ValueError(name)
  changes = {}
  for f in CHANGED + NEW:
    q = dest / "source" / f
    q.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / f, q)
    changes[f] = sha(check(q, sha(ROOT / f)))
  head = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
  ).strip()
  subprocess.run(
    ["git", "diff", "--exit-code", "HEAD", "--", *changes], cwd=ROOT, check=True
  )
  p = run / REVISION
  save(
    p,
    dict(
      policy=POLICY,
      created=timestamp(),
      head=head,
      original=gate["source"],
      protocol=gate["protocol"],
      overrides=changes,
      initial_code=src["head"],
      approved="T03 supplemental instructions, after the fourth stop, E3-W already running",
    ),
  )
  seal(p)
  print("Verified supplemental training sources", verify_sources(run))


if __name__ == "__main__":
  if sys.argv[2:] != ["seal-monitor"]:
    raise ValueError("RUN seal-monitor")
  authorize(Path(sys.argv[1]))
