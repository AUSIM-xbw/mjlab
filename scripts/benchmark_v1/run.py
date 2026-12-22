"""Staged runner. Only the current run root, manifest, level and signed controller are resumable."""

import argparse
import os
import shlex
import sys
import time
from pathlib import Path

from .common import HERE, MODELS, SUITES, checked, digest, read, save, sha, wavepath


def manifest(folder):
  f = read(folder / "freeze.json")
  m = read(checked(folder / "manifest.json", f["sha256"]))
  if m["protocol"] != read(HERE / "protocol.json") or m["isolation"]["Test_opened"]:
    raise ValueError("Protocol or split mismatch")
  return m


def select(m, level, ids):
  cases = [
    c
    for c in m["cases"]
    if c["suite"] != "Calibration8" and (level == "L2" or c["id"] in m["L1"])
  ]
  if ids:
    todo = set(ids)
    cases = [c for c in cases if c["id"] in todo]
    if {c["id"] for c in cases} != todo:
      raise ValueError("Requested ID outside frozen selection")
  return cases


def h50_runtime(dest, model):
  if model == "H50" and dest.name == "L2" and os.getenv("MZ2603_PHYSICS") == "P2":
    return Path(os.environ["Z"]) / "runtime/h50_hold.py"
  return None


def signature(folder, dest, model):
  from .runtime import (
    A1,
    H50,
    MLP,
    NORM,
    P1,
    assets,
    bridge_path,
    h50_root,
    observer_dir,
  )

  for p, h in read(P1)["paths"].items():
    checked(p, h)
  from mjlab.asset_zoo.robots.mz2603 import profile
  from mjlab.tasks.mz2603_distillation.teacher import teacher_files

  code = {p: sha(HERE / p) for p in ["common.py", "runtime.py", "protocol.json"]}
  if path := h50_runtime(dest, model):
    code["h50_hold.py"] = sha(path)
  libs = {
    str(p): sha(p)
    for p in (bridge_path(), *assets(h50_root()), observer_dir() / "observer.so", P1)
  }
  if profile.PHYSICS == "P2":
    libs["P2"] = digest(profile.NEW)
    if model != "H50":
      libs[model] = digest(teacher_files(revision=model).provenance)
  return digest(
    [
      str(dest.resolve()),
      read(folder / "freeze.json"),
      model,
      [H50, MLP, NORM] if model == "H50" else A1,
      code,
      libs,
    ]
  )


def validate(folder, dest, model, c, sig):
  p = wavepath(dest, model, c)
  if not p.with_suffix(".json").is_file():
    return False
  x = read(p.with_suffix(".json"))
  if (
    x["signature"] != sig
    or x["input_sha256"] != c["input_sha256"]
    or x["id"] != c["id"]
  ):
    raise ValueError("Different run signature; choose new --out")
  checked(folder / c["input"], c["input_sha256"])
  checked(p, x["sha256"])
  return True


def rollout(folder, dest, model, cases, resume):
  from .runtime import batch, configure

  configure()
  sig = signature(folder, dest, model)
  todo = []
  for c in cases:
    if validate(folder, dest, model, c, sig):
      if not resume:
        raise ValueError("Results exist; use --resume")
    else:
      todo.append(c)
  if todo:
    start = time.time()
    print("begin", model, dest, todo[0]["suite"], len(todo), sig, flush=True)
    if path := h50_runtime(dest, model):
      from importlib.util import module_from_spec, spec_from_file_location

      spec = spec_from_file_location("benchmark_v1.h50_hold", path)
      assert spec is not None and spec.loader is not None
      runtime = module_from_spec(spec)
      spec.loader.exec_module(runtime)
      batch = runtime.batch
    config = batch(folder, dest, model, todo, sig)
    save(dest / "runtime" / f"{model}.json", config)
    print("elapsed", time.time() - start, flush=True)


def result_dir(dest, models, cases, m):
  if set(models) == set(MODELS) and len(cases) == len(select(m, dest.name, None)):
    return dest
  return dest / "selections" / digest([models, [c["id"] for c in cases]])[:16]


def main():
  p = argparse.ArgumentParser()
  p.add_argument(
    "stage",
    choices=[
      "generate",
      "probe",
      "verify",
      "simulate",
      "calibrate",
      "score",
      "view",
      "package",
      "all",
    ],
  )
  p.add_argument("--out", type=Path, default=Path(os.environ["RUN"]))
  p.add_argument("--manifest", type=Path)
  p.add_argument(
    "--level", choices=["L1", "L2"], default="L2", help="L3 isolated; no loader in V1"
  )
  p.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
  p.add_argument("--cases", nargs="+")
  p.add_argument("--start", type=float, default=0.0)
  p.add_argument("--end", type=float, default=4.0)
  p.add_argument("--resume", action="store_true")
  args = p.parse_args()
  root = args.out.resolve()
  folder = (args.manifest or root / "manifests").resolve()
  if folder.is_file():
    folder = folder.parent
  root.mkdir(exist_ok=True, parents=True)
  with (root / "commands.log").open("a") as f:
    print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), shlex.join(sys.orig_argv), file=f)
  stages = (
    ["generate", "probe", "verify", "calibrate", "simulate", "score", "view", "package"]
    if args.stage == "all"
    else [args.stage]
  )
  for stage in stages:
    if stage == "generate":
      if (folder / "freeze.json").exists() and (args.resume or args.manifest):
        manifest(folder)
        continue
      from .generate import generate

      generate(folder)
      continue
    if stage == "probe":
      from .probe import run

      run(root / "verification" / "startup")
      continue
    if stage == "verify":
      from .checks import exercise
      from .test_protocol import run_checks

      run_checks(root / "verification")
      exercise(root / "verification/stream")
      continue
    m = manifest(folder)
    cases = select(m, args.level, args.cases)
    dest = root / args.level
    if stage == "calibrate":
      from .delay import calibrate

      cal = [c for c in m["cases"] if c["suite"] == "Calibration8"]
      for model in args.models:
        rollout(folder, dest, model, cal, args.resume)
        calibrate(folder, dest, model, cal)
    elif stage == "simulate":
      for model in args.models:
        if args.level == "L2":
          lock = read(dest / "calibration" / f"{model}.json")
          assert lock["signature"] == signature(folder, dest, model)
        for key in SUITES[1:] if args.level == "L2" else [None]:
          subset = [c for c in cases if not key or c["suite"] == key]
          if subset:
            rollout(folder, dest, model, subset, args.resume)
    elif stage == "score":
      from .score import score

      score(folder, dest, args.models, cases)
    elif stage == "view":
      from .viewer import render

      if len(args.models) == 2:
        render(folder, dest, cases[0], args.start, args.end)
    elif stage == "package":
      from .report import deliver

      deliver(folder, dest, args.models, cases)


if __name__ == "__main__":
  main()
