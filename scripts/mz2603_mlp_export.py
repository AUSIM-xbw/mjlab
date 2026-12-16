"""Export just the MLP, and verify it against independent physical waveforms."""

import argparse
import shutil
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort
import torch

from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import (
  TICK,
  measured,
  normalize,
  offline,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import load
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import (
  BUFFER_VERSION,
  observer_dir,
)
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def inputs(folder, tag, dim, num):
  recipe = read(folder / "recipe.json")
  observer_root = observer_dir()
  digest = recipe.get("assets", {}).get("observer.so", recipe.get("host"))
  if sha(observer_root / "observer.so") != digest:
    raise ValueError("The E3 rollout used a different observer. Replay before export.")
  if recipe["dagger"] or recipe["teacher_only"] or recipe["limit"]:
    raise ValueError("Require independent validation")
  xs = []
  stored = []
  notes = []
  for row in recipe["rows"]:
    meta = read(folder / tag / f"{row['id']}.json")
    if (
      not meta["complete"]
      or meta["failure"]
      or meta["model_sha256"] != recipe["models"][tag]["sha256"]
    ):
      raise ValueError("Invalid closed loop")
    if sha(row["input"]) != row["input_sha256"] or sha(meta["pack"]) != meta["sha256"]:
      raise ValueError("Replay data changed")
    with np.load(meta["pack"]) as wave, np.load(row["input"]) as data:
      if "teacher" in wave:
        raise ValueError("Unexpected oracle")
      state = wave["body_state"][:-1]
      cmd = wave["receipt"]
      prev = np.zeros_like(cmd)
      prev[1:] = cmd[:-1]
      prev[0, 0] = state[0, np.r_[0:2, 3:17]]
      origin = data["target_available_ns"][0]
      raw, flags = offline(
        observer_root,
        measured(state, prev),
        data["target_stamp_ns"] - origin,
        data["target_available_ns"] - origin,
        data["poses"],
      )
      np.testing.assert_array_equal(flags, wave["host"])
      idx = np.linspace(0, len(raw) - 1, num, dtype=int)
      xs.append(raw[idx])
      stored.append(wave["raw_acceleration"][idx])
      notes.append(dict(id=row["id"], ticks=idx.tolist(), sha256=meta["sha256"]))
  return np.concatenate(xs), np.concatenate(stored), notes


@torch.inference_mode()
def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("run")
  parser.add_argument("tag")
  parser.add_argument("--per-record", type=int, default=64)
  args = parser.parse_args()
  root = args.root
  run = root / "runs" / args.run
  ckpt = read(run / "recipe.json")["models"][args.tag]
  if sha(ckpt["path"]) != ckpt["sha256"]:
    raise ValueError("Checkpoint changed")
  out = root / "exports" / args.run / args.tag
  out.mkdir(parents=True)
  net, scale = load(ckpt["path"])
  model = net.policy.export_model(scale["a_scale"])
  dim = model.layout.dim
  original, executed, notes = inputs(run, args.tag, dim, args.per_record)
  x = np.ascontiguousarray(normalize(original, scale)[:, :dim])
  raw = torch.from_numpy(x)
  np.testing.assert_allclose(
    model(raw).numpy(),
    net.policy(raw).numpy() * scale["a_scale"],
    atol=0.0002,
    rtol=1e-5,
  )
  publish(model, x, executed, notes, ckpt, out, scale, args.tag)


@torch.inference_mode()
def publish(model, x, executed, notes, ckpt, out, scale, tag):
  """Verify a stateless physical-unit actor against its own physical rollout."""
  dim = model.layout.dim
  raw = torch.from_numpy(x)
  graph = out / "policy.onnx"
  torch.onnx.export(
    model,
    (raw[:1],),
    graph,
    input_names=["observation"],
    output_names=["acceleration"],
    opset_version=17,
    dynamo=False,
    do_constant_folding=True,
  )
  onnx.checker.check_model(str(graph), full_check=True)
  graph_info = onnx.load(str(graph)).graph
  ops = Counter(n.op_type for n in graph_info.node)
  size = sum(int(np.prod(p.dims)) for p in graph_info.initializer)
  if size != model.layout.size or set(ops) - {
    "Identity",
    "Constant",
    "Gemm",
    "MatMul",
    "Add",
    "Relu",
    "Slice",
    "Concat",
  }:
    raise ValueError((size, ops))
  config = ort.SessionOptions()
  config.intra_op_num_threads = 1
  config.inter_op_num_threads = 1
  sess = ort.InferenceSession(
    str(graph), sess_options=config, providers=["CPUExecutionProvider"]
  )
  assert [i.shape for i in sess.get_inputs()] == [[1, dim]]
  assert [i.shape for i in sess.get_outputs()] == [[1, 16]]
  expected = model(raw).numpy()
  for _ in range(40):
    sess.run(None, {"observation": x[:1]})
  begin = perf_counter_ns()
  outputs = []
  ms = []
  for item in x:
    start = perf_counter_ns()
    outputs.append(sess.run(None, {"observation": item[None]})[0])
    ms.append((perf_counter_ns() - start) * 1e-6)
  elapsed = (perf_counter_ns() - begin) * 1e-9
  onnx_a = np.concatenate(outputs)
  err_pt = np.abs(expected - onnx_a)
  err_ph = np.abs(executed - onnx_a)
  if not (np.max(err_pt) < 0.001 and np.max(err_ph) < 0.003):
    raise ValueError((err_pt.max(), err_ph.max()))
  np.savez(out / "normalization.npz", **scale)
  np.savez(
    out / "parity.npz", x=x, physical=executed, torch=expected, ort=onnx_a, ms=ms
  )
  dump(out / "samples.json", notes)
  shutil.copy2(observer_dir() / "observer.so", out / "observer.so")
  report = dict(
    name=tag,
    input=[1, dim],
    output=[1, 16],
    units="rad/s^2",
    dt_ns=TICK,
    weights=ckpt,
    ops=dict(ops),
    parameters=size,
    joints=JOINT_NAMES,
    graph_verified=True,
    target_pose_buffer=BUFFER_VERSION,
    cases=len(x),
    max_onnx_torch=float(err_pt.max()),
    max_onnx_waveform=float(err_ph.max()),
    mean_onnx_waveform=float(err_ph.mean()),
    cpu_latency_ms_p50_p95_p99=np.percentile(ms, [50, 95, 99]).tolist(),
    elapsed_s=elapsed,
    files={p.name: sha(p) for p in out.iterdir() if p.is_file()},
  )
  dump(out / "contract.json", report)
  print(report)


if __name__ == "__main__":
  main()
