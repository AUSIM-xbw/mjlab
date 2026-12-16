"""Freeze one FP32 batch-one graph and compare every output on recorded visits."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort
import torch

from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_distillation.unified.timed.host import cpu_session
from mjlab.tasks.mz2603_distillation.unified.timed.model import (
  CONTRACT,
  INPUT_DIM,
  OUTPUTS,
  load,
)


def inputs(study, run, model, cohorts):
  rows = []
  waves = []
  trials = []
  for group in cohorts:
    root = study / "rollouts" / run / group / model
    protocol = read(root / "protocol.json")
    if protocol["teacher_queries"] or protocol["sha256"] != sha(
      study / "models" / (model + ".pt")
    ):
      raise ValueError("Only matched autonomous trajectories can serve as evidence")
    for entry in protocol["inputs"]:
      directory = root / str(entry["id"])
      path = directory / "waveform.npz"
      done = read(directory / "done.json")
      if done["failure"] or sha(path) != done["sha256"]:
        raise ValueError(f"Unverified trajectory {path}")
      with np.load(path) as data:
        a = data["raw_acceleration"]
        ids = np.unique(
          np.r_[
            0:7,
            np.linspace(7, len(a) - 1, 36).astype(int),
            np.argmax(abs(a).max(1)),
            np.argmax(data["penetration_mm"]),
            np.flatnonzero(data["ik_reseed"])[:4],
          ]
        )
        rows.append(data["observation"][ids])
        waves.append(a[ids])
        trials.append(
          dict(
            id=entry["id"],
            source=str(path),
            sha256=done["sha256"],
            indices=ids.tolist(),
          )
        )
  return np.vstack(rows), np.vstack(waves), trials


@torch.no_grad()
def export(args):
  study = args.study.resolve()
  torch.set_num_threads(1)
  name = args.tag
  path = study / "models" / (name + ".pt")
  policy = load(path).eval()
  dest = study / "exports" / (args.output or name)
  dest.mkdir(parents=True, exist_ok=False)
  graph = dest / "policy.onnx"
  x, recorded, trials = inputs(study, args.run, name, args.cohorts)
  torch.onnx.export(
    policy,
    (torch.from_numpy(x[:1]),),
    str(graph),
    input_names=["observation"],
    output_names=list(OUTPUTS),
    opset_version=17,
    dynamo=False,
    do_constant_folding=True,
  )
  onnx.checker.check_model(str(graph), full_check=True)
  sess = cpu_session(graph)
  shape = sess.get_inputs()[0].shape
  if shape != [1, INPUT_DIM] or [o.name for o in sess.get_outputs()] != list(OUTPUTS):
    raise ValueError("Unexpected public ONNX interface")
  y = []
  elapsed = []
  for _ in range(32):
    sess.run(None, {"observation": x[:1]})
  for row in x:
    start = perf_counter_ns()
    y.append(sess.run(None, {"observation": row[None]}))
    elapsed.append((perf_counter_ns() - start) / 1e6)
  reference = policy(torch.from_numpy(x))
  values = [np.concatenate(t) for t in zip(*y, strict=True)]
  errors = {}
  # Velocities amplify small rounding differences in short float32 intervals.
  thresholds = [0.1, 0.001, 0.001, 0.001, 0.03, 0.001, 0.03, 0.0]
  for field, got, expected, tol in zip(
    OUTPUTS, values, reference, thresholds, strict=True
  ):
    delta = abs(got - expected.numpy())
    errors[field] = dict(max=float(delta.max()), mean=float(delta.mean()), limit=tol)
  action = abs(values[0] - recorded)
  checked = (
    all(e["max"] <= e["limit"] for e in errors.values()) and float(action.max()) <= 0.1
  )
  np.savez(
    dest / "cases.npz",
    observation=x,
    recorded_acceleration=recorded,
    runtime_ms=elapsed,
    acceleration=values[0],
    ik=values[1],
    elbow=values[2],
    q_ref=values[3],
    v_ref=values[4],
    probability=values[5],
    next_reference=values[6],
    ready=values[7],
  )
  dump(dest / "examples.json", trials)
  evidence = dict(
    contract=CONTRACT,
    joints=JOINT_NAMES,
    dt_ns=TICKS_NS,
    model=str(path),
    sha256=sha(path),
    configuration=vars(policy.config),
    onnx=graph.name,
    graph_sha256=sha(graph),
    opset=17,
    torch=torch.__version__,
    ort=ort.__version__,
    providers=sess.get_providers(),
    threads=1,
    input=shape,
    outputs={o.name: o.shape for o in sess.get_outputs()},
    count=len(x),
    max_mean_vs_torch=errors,
    recorded_a_max=float(action.max()),
    recorded_a_mean=float(action.mean()),
    latency_ms_p50_p95_p99_max=np.percentile(elapsed, [50, 95, 99, 100]).tolist(),
    cases_sha256=sha(dest / "cases.npz"),
    passed=checked,
  )
  dump(dest / "contract.json", evidence)
  print(evidence, flush=True)
  if not checked:
    raise ValueError("ONNX mismatch")


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("study", type=Path)
  p.add_argument("run")
  p.add_argument("tag")
  p.add_argument(
    "--cohorts", choices=["fixed", "new"], nargs="+", default=["fixed", "new"]
  )
  p.add_argument("--output")
  export(p.parse_args())
