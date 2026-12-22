"""Single-GPU T03 dispatch. Sealed stages are verified, never blindly resumed."""

import fcntl
import os
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from b0_track.pipeline import PY, Pipeline, timestamp
from review68.shared import check, read, save, sealed, sha

from .revision import verify_sources

ORDER = ("B0-P1", "E2", "E3-0", "E3-A", "E3-W", "E3-B", "E3-C", "E3-D")


class Queue(Pipeline):
  def __init__(self, run):
    self.run = run
    self.records = run / "stages"
    self.records.mkdir(exist_ok=True)
    gate = run / "engineering/accepted.json"
    data = sealed(gate)
    for rel, h in data["evidence"].items():
      check(run / rel, h)
    self.amendment = verify_sources(run)
    protocol = sealed(check(run / "protocol.json", data["protocol"]))
    check(run / "assets/order.npy", protocol["order"])
    check(run / "MZ2603-T03-Plan.md", protocol["plan"])
    if tuple(protocol["recipes"]) != ORDER:
      raise ValueError("T03 order")
    for path, h in sealed(run / "engineering/P1/physics.json")["paths"].items():
      check(path, h)
    self.common = dict(gate=sha(gate), source=data["source"], protocol=data["protocol"])
    self.errors = []

  def train_one(self, name):
    root = self.run / "groups" / name
    folder = root / "train"
    key = name + "-train"
    self.inputs = dict(self.common, recipe=name)
    if folder.exists():
      prior = self.records / (key + ".json")
      if not prior.exists() or read(prior)["status"] != "complete":
        raise RuntimeError(
          f"Preserving attempt {name}. No optimizer or environment resume"
        )
      if read(prior)["dependencies"] != self.inputs:
        raise ValueError("Changed frozen inputs")
    base = [*PY, "-m", "t03.job", self.run, name]
    self.stage(
      key,
      [*base, "train"],
      [
        folder / p
        for p in (
          "result.json",
          "result.sha256",
          "config.json",
          "initial.json",
          "metrics.jsonl",
          "checkpoints.json",
          "parameters.json",
          "final_parameters.json",
          "metrics.csv",
          "fixed_probe.npz",
          "b0_track_recipe.json",
          "step-0512.pt",
        )
      ],
    )
    result = sealed(folder / "result.json")
    if (
      result["reason"],
      result["iterations"],
      result["samples"],
      result["optimizer_steps"],
    ) != ("budget", 512, 33554432, 4096):
      raise RuntimeError(f"Insufficient budget {name}")
    self.inputs = dict(self.inputs, result=sha(folder / "result.json"))
    self.stage(
      name + "-endpoint",
      [*base, "endpoint"],
      [root / "endpoint.json", root / "endpoint.sha256"],
    )
    ep = sealed(root / "endpoint.json")
    check(folder / "step-0512.pt", ep["final"]["sha256"])
    if ep["candidate"] != name or ep["final"]["step"] != 512:
      raise ValueError(name)

  def run_phase(self, mode, name):
    cmd = [*PY, "-m", "t03.stages", str(self.run), mode, name]
    print(timestamp(), mode, name, flush=True)
    subprocess.run(cmd, check=True)

  def record(self, tag, exc):
    self.errors.append(dict(phase=tag, when=timestamp(), error=repr(exc)))
    traceback.print_exc()
    save(self.run / "queue_errors.json", self.errors)

  def execute(self):
    from .stops import is_guarded, register

    if self.amendment:
      from .amended_queue import execute

      return execute(self)
    waiting = []
    with ThreadPoolExecutor(max_workers=2) as pool:
      for name in ORDER:
        root = self.run / "groups" / name
        try:
          if not is_guarded(root):
            self.train_one(name)
        except Exception as exc:
          if not is_guarded(root):
            self.record(name + "-train-or-endpoint", exc)
            continue
        if is_guarded(root):
          decision = register(root)
          print(
            timestamp(), name, "preserved guard stop", decision["iteration"], flush=True
          )
          waiting.append((name + "-audit", pool.submit(self.run_phase, "audit", name)))
          continue
        waiting.append((name + "-audit", pool.submit(self.run_phase, "audit", name)))
        try:
          self.run_phase("replay", name)
        except Exception as exc:
          self.record(name + "-replay", exc)
        waiting.append(
          (name + "-analysis", pool.submit(self.run_phase, "analysis", name))
        )
      for mode in ("diagnostics", "special"):
        try:
          self.run_phase(mode, "all")
        except Exception as exc:
          self.record(mode, exc)
      for label, job in waiting:
        try:
          job.result()
        except Exception as exc:
          self.record(label, exc)
    self.run_phase("delivery", "all")
    if self.errors:
      raise RuntimeError(self.errors)
    print(timestamp(), "Queue complete", flush=True)


def main():
  run = Path(sys.argv[1]).resolve(strict=True)
  if os.environ.get("MZ2603_PHYSICS") != "P1" or not Path(
    os.environ["MZ2603_P1_ASSETS"]
  ).samefile(run / "assets/P1"):
    raise ValueError("Use scripts/mz2603_rl.sh t03-run ABS_RUN")
  with (run / "queue.lock").open("a") as f:
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    Queue(run).execute()


if __name__ == "__main__":
  main()
