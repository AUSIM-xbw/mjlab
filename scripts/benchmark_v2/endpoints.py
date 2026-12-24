"""Use the A2/P2 evaluation batch unchanged in private, per-student modules."""

import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from shutil import copyfile
from typing import Any

import numpy as np
from benchmark_v1 import runtime
from benchmark_v1.common import (
  checked,
  digest,
  episode,
  load,
  read,
  save,
  sha,
  table,
  wavepath,
)
from benchmark_v1.delay import costs, fit, support
from benchmark_v1.run import signature, validate

H25 = Path("/data/mz2603_a2_research_20261223_2207/models/H25-008192.pt")
HOST = Path(os.environ["Z"]) / "runtime/h50_hold.py"


def role(model):
  return "A2" if model == "A2" else "H50"


def checkpoint(model, custom=None):
  if model == "A2":
    return None
  if model == "H50":
    return checked(runtime.RELEASE / "selected.pt", runtime.H50)
  if model == "H25":
    return checked(
      H25, "b9d252bfc86ab2aa9e329408e65864e8e9d359e588d890ca90e59851ffd92606"
    )
  if model == "candidate" and custom:
    return Path(custom).resolve(strict=True)
  raise ValueError("Specify --checkpoint for candidate")


def runner_source(dest, model):
  # Sign the exact module used by each endpoint. Analysis of an older run reads
  # the digest of the saved module; it never imports or executes that snapshot.
  return dest / "runtime" / model / "endpoints.py"


def identity(folder, dest, model, custom=None):
  path = checkpoint(model, custom)
  version = signature(folder, dest, role(model))
  return digest(
    [
      version,
      model,
      sha(path) if path else None,
      sha(HOST) if path else None,
      sha(runner_source(dest, model)),
      dest.name,
    ]
  )


def student(dest, tag, path):
  # Same P2 hold receipt tolerance as the frozen H50 run. The private module
  # lets the native host and observer stay identical for any H50 checkpoint.
  spec = spec_from_file_location("benchmark_v1.workspace_policy", HOST)
  if spec is None or spec.loader is None:
    raise ImportError(HOST)
  mod: Any = module_from_spec(spec)
  spec.loader.exec_module(mod)
  if tag == "H50":
    return mod.batch
  net, stats = runtime.load_mlp(path)
  mod.MLP = runtime.actor_digest(net.policy.export_model(stats["a_scale"]))
  mod.H50 = sha(path)
  mod.RELEASE = dest / "runtime" / tag
  mod.RELEASE.mkdir(parents=True, exist_ok=True)
  link = mod.RELEASE / "selected.pt"
  if not link.exists():
    link.symlink_to(path)
  checked(link, mod.H50)
  mod.wavepath = lambda d, model, c: wavepath(d, tag, c)

  def record(p, meta):
    save(p, dict(meta, controller=tag, actor_sha256=mod.MLP))

  mod.save = record
  return mod.batch


def calibrate(folder, dest, model, cal, sig):
  """No rotational excitation in this workspace. Identify translation only."""
  fits: list[dict[str, Any]] = []
  source = {}
  for c in cal:
    f = wavepath(dest, model, c)
    meta = read(f.with_suffix(".json"))
    w = load(checked(f, meta["sha256"]))
    source[c["id"]] = meta["sha256"]
    i = c["side"]
    valid = support(w, c["samples"])
    n = len(valid)
    ref = episode(folder, c).poses[:n, i]
    fk = w["body_state"][:, 38:52].reshape(-1, 2, 7)[:, i]
    if not n or not meta["complete"]:
      r = dict(status="incomplete", ms=None, n=n)
    else:
      r, _ = fit(costs(ref, fk), ref, valid, 0)
    fits.append(dict(id=c["id"], hand=c["hand_roles"].index("moving"), **r))
  sides: list[list[int]] = [
    [r["ms"] for r in fits if r["ms"] is not None and r["hand"] == i] for i in (0, 1)
  ]
  tau = float(np.mean([np.mean(x) for x in sides])) if all(sides) else None
  lock = dict(
    controller=model,
    signature=sig,
    source=source,
    translation_ms=sides,
    tau_ms=tau,
    rotation="unexcited",
  )
  p = dest / "calibration"
  table(p / f"{model}-fits.csv", fits)
  save(p / f"{model}.json", lock)
  print("Calibration8", model, sides, tau, flush=True)
  return lock


def simulate(folder, dest, model, cal, cases, custom):
  runtime.configure()
  source = runner_source(dest, model)
  if not source.exists():
    source.parent.mkdir(exist_ok=True, parents=True)
    copyfile(__file__, source)
  sig = identity(folder, dest, model, custom)
  path = checkpoint(model, custom)
  batch = student(dest, model, path) if path else runtime.batch
  groups = [cal, sorted(cases, key=lambda c: c["ticks"])]
  if dest.name == "L2":
    groups = [
      cal,
      [c for c in groups[1] if c["suite"] != "B5"],
      [c for c in groups[1] if c["suite"] == "B5"],
    ]
  for i, group in enumerate(groups):
    if not group:
      continue
    done = [validate(folder, dest, model, c, sig) for c in group]
    if not all(done):
      checked(source, sha(Path(__file__)))
      print("P2", model, "batch", i, len(group), flush=True)
      config = batch(folder, dest, role(model), group, sig)
      save(
        dest / "runtime" / f"{model}-{i}.json",
        dict(
          plant=config,
          model=model,
          checkpoint=path,
          signature=sig,
          lanes=[c["id"] for c in group],
        ),
      )
    if not i and (
      not all(done) or not (dest / "calibration" / f"{model}.json").exists()
    ):
      checked(source, sha(Path(__file__)))
      calibrate(folder, dest, model, cal, sig)
