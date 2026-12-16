"""Copy only the selected simulation controller and replay its full public endpoint."""

import argparse
import shutil
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.runtime import TICKS_NS, ArrivalQueue
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_distillation.unified.timed.deploy import ASSETS, open_policy


def bundle(study, tag, root):
  export = study / "exports" / tag
  contract = read(export / "contract.json")
  info = read(Path(read(study / "protocol.json")["phase0"]) / "inputs.json")
  model = study / "models" / (tag + ".pt")
  if not contract["passed"] or sha(model) != contract["sha256"]:
    raise ValueError("Unverified policy")
  root.mkdir(parents=True, exist_ok=False)
  shutil.copyfile(model, root / "selected.pt")
  shutil.copyfile(export / "policy.onnx", root / "policy.onnx")
  dump(root / "contract.json", dict(contract, model="selected.pt"))
  for fn, digest in info["assets"].items():
    src = Path(fn)
    if sha(src) != digest:
      raise ValueError("Asset mismatch")
    if src.suffix in (".urdf", ".so", ".yaml"):
      shutil.copyfile(src, root / ("robot.urdf" if src.suffix == ".urdf" else src.name))
  limits = DetachmentRule.from_config()
  dump(
    root / "execution.json",
    dict(
      model=tag,
      platform="linux-x86_64",
      recovery_limit_rad=0.030,
      effective_limits=np.column_stack((limits.lower, limits.upper)).tolist(),
    ),
  )
  for item in ("examples.json", "cases.npz"):
    shutil.copyfile(export / item, root / item)
  dump(
    root / "SHA256.json",
    {k: sha(root / k) for k in (*ASSETS, "examples.json", "cases.npz")},
  )


def verify(study, root, tag):
  replay = study / "rollouts" / ("onnx-" + tag) / "new" / tag
  protocol = read(replay / "protocol.json")
  assert protocol["onnx_sha256"] == sha(root / "policy.onnx")
  records = []
  timing = []
  first = protocol["inputs"][0]
  with np.load(replay / str(first["id"]) / "waveform.npz") as f:
    initial = f["body_state"][0]
  with open_policy(root, initial) as controller:
    for ep in protocol["inputs"]:
      path = replay / str(ep["id"]) / "waveform.npz"
      if (
        sha(ep["input"]) != ep["sha256"]
        or sha(path) != read(path.parent / "done.json")["sha256"]
      ):
        raise ValueError("Unexpected stimulus or waveform")
      queue = ArrivalQueue(read_episode(Path(ep["input"])))
      with np.load(path) as f:
        body = f["body_state"]
        command = f["body_cmd"]
        actual = f["applied_acceleration"]
      controller.reset(body[0])
      result = []
      actions = []
      for i in range(ep["ticks"]):
        t = i * TICKS_NS
        batch = queue.advance(t)
        start = perf_counter_ns()
        step = controller.step(t, body[i], batch, feedback_stamp_ns=t)
        timing.append((perf_counter_ns() - start) / 1e6)
        receipt = step.receipt
        result.append(np.stack((receipt.position, receipt.velocity, receipt.effort), 1))
        actions.append(receipt.acceleration)
      np.testing.assert_allclose(result, command, atol=1.0e-9, rtol=0)
      np.testing.assert_allclose(actions, actual, atol=1.0e-9, rtol=0)
      records.append(
        dict(
          id=ep["id"],
          ticks=ep["ticks"],
          max_command=float(np.abs(np.asarray(result) - command).max()),
          max_action=float(np.abs(np.asarray(actions) - actual).max()),
        )
      )
  times = np.asarray(timing)
  np.save(root / "host_ms.npy", times)
  report = dict(
    name=tag,
    graph=protocol["onnx_sha256"],
    cases=records,
    ticks=len(times),
    threads=1,
    over_5ms=int((times > 5.0).sum()),
    p50_p95_p99_max_ms=np.percentile(times, [50, 95, 99, 100]).tolist(),
  )
  dump(root / "replay.json", report)
  print(report, flush=True)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("study", type=Path)
  args = p.parse_args()
  torch.set_num_threads(1)
  study = args.study.resolve()
  rank = read(study / "selection.json")
  tag = rank["selected"]
  if (
    not tag
    or not rank["candidates"][tag]["eligible"]
    or rank["candidates"][tag]["checkpoint"] != sha(study / "models" / (tag + ".pt"))
  ):
    raise ValueError("No verified selection")
  root = study / "release.pending"
  if (study / "release").exists():
    raise FileExistsError(study / "release")
  bundle(study, tag, root)
  verify(study, root, tag)
  shutil.copyfile(study / "selection.json", root / "selection.json")
  shutil.copyfile("reports/mz2603_timed_policy/HOST.md", root / "HOST.md")
  dump(
    root / "SHA256.json",
    {f.name: sha(f) for f in sorted(root.iterdir()) if f.name != "SHA256.json"},
  )
  root.rename(study / "release")


if __name__ == "__main__":
  main()
