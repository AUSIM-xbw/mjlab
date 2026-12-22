"""Names and point identities. E0 endpoints share physical observations only."""

import os
from pathlib import Path

from review68.shared import check, read, sealed

from .pipeline import ORDER

DONOR = Path(os.environ.get("T02", "artifacts/T02"))
WORK = Path(os.environ.get("T02WORK", "artifacts/T02/source"))
REF = "RL_B0_0512"
STEPS = (64, 128, 256, 384)
HISTORY = tuple(f"E0-H-{k:04}" for k in STEPS)
LEARNING = tuple(f"E0-N-{k:04}" for k in STEPS)
PRE = {f"PRE-{k:04}-{name}": (name, k) for name in ORDER[1:] for k in STEPS}
SUITES = ("validation68", "standard")
ROLES = ("A1", "H50")
MAIN = (*ROLES, REF, *ORDER)


def parent(run, name):
  if name in ROLES or name == REF:
    return run / "references/P1"
  if name in HISTORY + LEARNING or name in PRE:
    return run / "diagnostics" / name
  if name not in ORDER:
    raise ValueError(name)
  recovery = run / "continued" / name
  if (recovery / "train/resume.sha256").is_file():
    return recovery
  return run / "groups" / name


def checkpoint(run, name):
  if name in PRE:
    group, k = PRE[name]
    link = sealed(run / "anchor/fair_plan.json")
    if link["mapping"][group] != name or link["step"] != k:
      raise ValueError("Unregistered pre-resume diagnostic")
    original = run / "groups" / group / "train"
    result = sealed(check(original / "result.json", link["results"][group]))
    snaps = read(check(original / "checkpoints.json", result["checkpoints_sha256"]))
    rec = next(x for x in snaps if x["step"] == k)
    if (
      rec["path"] != f"step-{k:04}.pt"
      or rec["adam_steps"] != 8 * k
      or rec["sha256"] != link["checkpoints"][group]
    ):
      raise ValueError("Unexpected original diagnostic")
    return check(original / rec["path"], rec["sha256"]), rec
  if name == REF or name in HISTORY:
    group = DONOR
  elif name in LEARNING:
    group = parent(run, "B0-P1")
  else:
    group = parent(run, name)
  point = 512 if name == REF or name in ORDER else int(name[-4:])
  result = sealed(group / "train/result.json")
  endpoint = sealed(group / "endpoint.json")
  if (
    result["iterations"],
    result["samples"],
    result["optimizer_steps"],
    result["reason"],
  ) != (512, 33554432, 4096, "budget"):
    raise ValueError("Diagnostics require completed training")
  check(group / "train/result.json", endpoint["training_result_sha256"])
  snaps = read(check(group / "train/checkpoints.json", result["checkpoints_sha256"]))
  rec = next(x for x in snaps if x["step"] == point)
  if point == 512 and (endpoint["candidate"] != name or rec != result["final"]):
    raise ValueError(name)
  p = check(group / "train" / rec["path"], rec["sha256"])
  if p.name != f"step-{point:04}.pt" or rec["adam_steps"] != 8 * point:
    raise ValueError(p)
  return p, rec


def location(run, physics, name, suite):
  if physics == "P0":
    if name not in (*ROLES, REF, *HISTORY):
      raise ValueError((physics, name))
    root = parent(run, name) if name in HISTORY else DONOR
  else:
    if physics != "P1" or name in HISTORY:
      raise ValueError((physics, name))
    root = parent(run, name)
  return root / suite


def wave_path(run, physics, name, suite, idx):
  role = (
    {"A1": "teacher", "H50": "baseline"}.get(name, "candidate")
    if suite == "validation68"
    else name
  )
  return location(run, physics, name, suite) / "waves" / role / f"{idx}.npz"


def wave(run, physics, name, suite, idx):
  p = wave_path(run, physics, name, suite, idx)
  meta = read(p.with_suffix(".json"))
  if meta.get("controller", meta.get("model")) != name or meta["id"] != idx:
    raise ValueError(p)
  return check(p, meta["sha256"]), meta


def historical_env():
  home = Path(os.environ["MZ2603_LAB_HOME"]) / "artifacts"
  code = Path(__file__).resolve().parents[1]
  return dict(
    MZ2603_PHYSICS="P0",
    MZ2603_VALIDATION_CACHE=str(home / "mz2603_validation_68_slerp"),
    MZ2603_OBSERVER_CACHE=str(home / "mz2603_observers"),
    PYTHONPATH=os.pathsep.join(
      str(x)
      for x in (
        WORK / "src",
        WORK / "scripts",
        code,
        home / "mz2603_distillation/cuda-local",
      )
    ),
  )
