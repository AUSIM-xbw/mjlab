"""One locked RUN, exactly one successful training run, independently verified stages."""

import argparse
import fcntl
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from review68.shared import ROOT, check, fingerprint, read, save, seal, sealed, sha

PY = ["uv", "run", "--offline", "--no-sync", "--with", "rosbags", "python", "-u"]
CLI = "scripts/mz2603_rl.sh"
T = "src/mjlab/tasks/mz2603_teleop"
BASE = "72df24886256ea4bbbc6febdf95e6e68c007e41f"
NAME = "MZ2603-RL-B0-Analysis.zip"


def timestamp():
  return datetime.now(timezone.utc).isoformat()


def snapshot(run):
  files = [
    ROOT / f
    for f in (
      CLI,
      "scripts/mz2603_rl_train.py",
      "scripts/mz2603_rl_phase0.py",
      "scripts/mz2603_rl_pairs.py",
      "scripts/mz2603_rl_batch.cpp",
      "scripts/mz2603_mlp_observer.cpp",
      "scripts/mz2603_candidate.py",
      "scripts/mz2603_standard_replay.py",
      "src/mjlab/tasks/mz2603_distillation/unified/pure_mlp/model.py",
    )
  ]
  files.extend((ROOT / T).glob("*.py"))
  files.extend((ROOT / T).glob("*.json"))
  files.extend(
    ROOT / "scripts/b0_track" / x
    for x in ("training.py", "ppo.py", "prepare.py", "checks.sh")
  )
  hashes = {str(p.relative_to(ROOT)): sha(p) for p in files}
  path = run / "source.json"
  if path.exists():
    prior = sealed(path)
    if prior["frozen"] != hashes:
      if (run / "train").exists():
        raise RuntimeError("Train source has changed since freezing")
      path.rename(run / f"source-before-fix-{time.time_ns()}.json")
    else:
      return fingerprint(hashes)
  src = run / "source"
  for p in files:
    dest = src / p.relative_to(ROOT)
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(p, dest)

  def git(*cmd):
    return subprocess.check_output(["git", *cmd], text=True).strip()

  save(
    path,
    dict(
      base=BASE,
      head=git("rev-parse", "HEAD"),
      branch=git("branch", "--show-current"),
      frozen=hashes,
      checkout=str(ROOT),
      created=timestamp(),
      run=str(run),
    ),
  )
  seal(path)
  return fingerprint(hashes)


class Pipeline:
  def __init__(self, run):
    self.run = run
    self.records = run / "stages"
    self.records.mkdir(exist_ok=True)
    self.stamp = snapshot(run)
    self.inputs = {}

  def stage(self, key, command, outputs, *, source=(), env=None):
    run = self.run
    path = self.records / f"{key}.json"
    cmd = list(map(str, command))
    tags = {str(p): sha(p) for p in source}
    request = dict(argv=cmd, dependencies=self.inputs, sources=tags, env=env or {})
    signature = fingerprint(request)
    if path.exists():
      old = read(path)
      if old["status"] == "complete" and old["signature"] == signature:
        for rel, h in old["outputs"].items():
          check(run / rel, h)
        print("Verified prior stage", key, flush=True)
        return old
      if key == "train" and (run / "train").exists():
        raise RuntimeError(
          "Preserving an existing training attempt. No automatic restart."
        )
      path.rename(self.records / f"{key}-{time.time_ns()}.json")
    if key == "train" and (run / "train").exists():
      raise RuntimeError("Training output already exists")
    log = run / "logs" / f"{key}-{time.time_ns()}.log"
    state = dict(
      request,
      signature=signature,
      key=key,
      status="running",
      start=timestamp(),
      log=str(log),
      host_pid=os.getpid(),
      free_bytes=shutil.disk_usage(run).free,
    )
    save(path, state)
    print(timestamp(), key, log, flush=True)
    t = time.monotonic()
    try:
      with log.open("x") as f:
        with subprocess.Popen(
          cmd, stdout=f, stderr=subprocess.STDOUT, env=os.environ | (env or {})
        ) as proc:
          state["pid"] = proc.pid
          save(path, state)
          state["exit_code"] = proc.wait()
      if state["exit_code"]:
        raise RuntimeError(f"Failed {key}, see {log}")
      out = {str(p.relative_to(run)): sha(p) for p in outputs}
      if key == "train":
        x = sealed(run / "train/result.json")
        if (x["reason"], x["iterations"], x["samples"], x["optimizer_steps"]) != (
          "budget",
          512,
          33554432,
          4096,
        ):
          raise RuntimeError("T02 endpoint not reached")
        for rec in read(check(run / "train/checkpoints.json", x["checkpoints_sha256"])):
          check(run / "train" / rec["path"], rec["sha256"])
          out["train/" + rec["path"]] = rec["sha256"]
      state.update(status="complete", outputs=out)
    except BaseException as exc:
      state.update(status="failed", error=str(exc))
      raise
    finally:
      state.update(end=timestamp(), elapsed_s=time.monotonic() - t)
      save(path, state)
    return state

  def execute(self):
    run = self.run
    eng = run / "engineering"
    train = run / "train"
    s = self.stage
    s(
      "prepare",
      [*PY, "-m", "b0_track.prepare", run],
      [run / "inventory.json", run / "inventory.sha256"],
      source=["scripts/b0_track/prepare.py"],
    )
    inputs = sealed(run / "inventory.json")
    for name, h in inputs["source_lists"].items():
      check(Path(os.environ["MZ2603_H50_ROOT"]) / name, h)
    self.inputs = {"train_source": self.stamp, "inventory": sha(run / "inventory.json")}
    if not train.exists():
      s(
        "engineering",
        ["bash", "scripts/b0_track/checks.sh", run],
        [eng / (name + ".json") for name in ("B0", "K00", "B0_TRACK")],
        source=["tests/test_mz2603_b0_track.py", "scripts/b0_track/endpoint.py"],
      )
      s(
        "smoke",
        [*PY, "-m", "b0_track.endpoint", run, "smoke"],
        [eng / "smoke.json"],
        source=["scripts/b0_track/endpoint.py"],
      )
    else:
      for key in ("engineering", "smoke"):
        previous = read(self.records / f"{key}.json")
        if previous["status"] != "complete" or previous["dependencies"] != self.inputs:
          raise ValueError("Missing pre-training engineering evidence")
        for rel, h in previous["outputs"].items():
          check(run / rel, h)
    s(
      "train",
      [
        *PY,
        "scripts/mz2603_rl_train.py",
        train,
        "--iterations",
        "512",
        "--reward-recipe",
        "B0_TRACK",
      ],
      [
        train / name
        for name in (
          "config.json",
          "parameters.json",
          "initial.json",
          "metrics.jsonl",
          "metrics.csv",
          "checkpoints.json",
          "result.json",
          "final_parameters.json",
          "fixed_probe.npz",
          "step-0512.pt",
        )
      ],
    )
    self.inputs = {"training_result": sha(train / "result.json")}
    s(
      "endpoint",
      [*PY, "-m", "b0_track.endpoint", run],
      [run / "endpoint.json", run / "endpoint.sha256"],
      source=["scripts/b0_track/endpoint.py"],
    )
    endpoint = sealed(run / "endpoint.json")
    if endpoint["candidate"] != "RL_B0_0512":
      raise ValueError("Wrong endpoint")
    digest = endpoint["final"]["sha256"]
    ckpt = check(train / "step-0512.pt", digest)
    self.inputs = {"endpoint": sha(run / "endpoint.json")}
    flags = ["--candidate", f"RL_B0_0512={ckpt}", "--candidate-sha256", digest]
    problems = []
    for suite in ("validation68", "standard"):
      try:
        getattr(self, suite)(flags, inputs)
      except Exception as exc:
        print(suite, repr(exc), flush=True)
        problems.append(str(exc))
    if problems:
      raise RuntimeError(problems)
    self.inputs = {
      "endpoint": sha(run / "endpoint.json"),
      **{
        name: sha(run / name / "report/reward_reconciliation.json")
        for name in ("validation68", "standard")
      },
    }
    s(
      "delivery",
      [*PY, "-m", "b0_track.delivery", run],
      [run / "delivery" / NAME, run / "delivery/verification.json"],
      source=["scripts/b0_track/delivery.py"],
    )
    print("T02 complete", run, flush=True)

  def validation68(self, flags, inputs):
    run = self.run
    v = run / "validation68"
    site = v / "report"
    lite = run / "validation68-preview"
    qa = site / "qa"
    s = self.stage
    cli = [CLI, "review68"]
    s(
      "v68-replay",
      [
        *cli,
        "replay",
        v,
        "--teacher",
        "A1",
        "--baseline",
        "H50=" + inputs["H50"],
        *flags,
        "--fresh",
      ],
      [v / "manifest.json", v / "physical.json", v / "waves/frozen.json"],
    )
    s(
      "v68-analyze",
      [*cli, "analyze", v],
      [site / "products.json", site / "matrix.csv", site / "review.json"],
    )
    s("v68-report", [*cli, "report", v], [site / "index.html", site / "site.json"])
    s("v68-verify", [*cli, "verify", v], [site / "verification.json"])
    s(
      "v68-preview",
      [*cli, "preview", v, "--out", lite],
      [lite / "site.json", lite / "index.html"],
    )
    s(
      "v68-reconcile",
      [*PY, "-m", "b0_track.reconcile", run, "validation68"],
      [
        site / name
        for name in (
          "reward_terms_b0_track.csv",
          "reward_reconciliation.json",
          "matched_windows/index.csv",
        )
      ],
      source=["scripts/b0_track/reconcile.py"],
    )
    qa.mkdir(exist_ok=True)
    s(
      "preview-data",
      [*PY, "-m", "review68.check_preview", lite, "--signals", qa / "clip_signals.csv"],
      [qa / "clip_signals.csv"],
    )
    browser = "scripts/review68/check_browser.cjs"
    for tag, root in (("full", site), ("preview", lite)):
      s(
        f"browser-{tag}",
        ["node", browser, root, qa, "all"],
        [qa / (tag + ".json"), qa / (tag + "-four.png")],
        source=[browser],
      )
    s(
      "software",
      ["node", browser, lite, qa / "soft", "smoke"],
      [qa / "soft/preview-renderer.json"],
      source=[browser],
      env={"NO_GL": "1"},
    )
    s(
      "readbacks",
      [
        *PY,
        "-m",
        "review68.check_display",
        v,
        qa,
        qa / "full.json",
        qa / "preview.json",
      ],
      [qa / "readbacks.csv", qa / "browser.json"],
    )
    shutil.copytree(qa, lite / "qa", dirs_exist_ok=True)

  def standard(self, flags, inputs):
    run = self.run
    std = run / "standard"
    out = std / "report"
    s = self.stage
    cli = [CLI, "standard"]
    s("std-generate", [*cli, "generate", std, *flags], [std / "manifest.json"])
    s("std-smoke", [*cli, "smoke", std], [std / "smoke/policy_frozen.json"])
    s("std-replay", [*cli, "replay", std], [std / "waves/policy_frozen.json"])
    s(
      "std-report",
      [*cli, "report", std],
      [out / "matrix.csv", out / "verification.json", out / "summary.md"],
    )
    s(
      "std-verify",
      [*PY, "scripts/mz2603_standard_verify.py", out, "--raw", std],
      [out / "raw_index.csv"],
      source=["scripts/mz2603_standard_verify.py"],
    )
    s(
      "std-reconcile",
      [*PY, "-m", "b0_track.reconcile", run, "standard"],
      [out / "reward_terms_b0_track.csv", out / "reward_reconciliation.json"],
      source=["scripts/b0_track/reconcile.py"],
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path)
  run = parser.parse_args().run.resolve()
  run.mkdir(parents=True, exist_ok=True)
  for part in ("logs", "engineering"):
    (run / part).mkdir(exist_ok=True)
  node = (
    Path.home()
    / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
  )
  os.environ.setdefault("NODE_PATH", str(node))
  with (run / ".lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    Pipeline(run).execute()


if __name__ == "__main__":
  main()
