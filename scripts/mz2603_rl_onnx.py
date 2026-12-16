"""Run an exported, static FP32 ONNX actor directly in a fresh physical E3."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from mz2603_rl_pairs import actor_for
from tensordict import TensorDict

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import observer_dir
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import read, sha
from mjlab.tasks.mz2603_teleop.commands import checked, h50_root


class StaticActor:
  """Use the distributed graph unmodified, one independent observation per call."""

  def __init__(self, path: Path):
    folder = path.parent
    manifest = read(folder / "contract.json")
    for name in ("observer.so", "normalization.npz", "controller.yaml"):
      # The original H50 release tracks the controller in its bundle manifest.
      host = observer_dir() if name == "observer.so" else h50_root() / "release"
      digest = sha(host / name)
      checked(folder / name, digest)
      if name in manifest["files"] and manifest["files"][name] != digest:
        raise ValueError(f"Incompatible evaluation host asset: {name}")
    checked(path, manifest["files"]["policy.onnx"])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    for nodes, key, size in (
      (self.session.get_inputs(), "observation", 384),
      (self.session.get_outputs(), "acceleration", 16),
    ):
      if len(nodes) != 1 or (nodes[0].name, nodes[0].type, nodes[0].shape) != (
        key,
        "tensor(float)",
        [1, size],
      ):
        raise ValueError(f"Invalid ONNX {key} interface")

  def __call__(self, obs):
    features = obs["actor"]
    x = features.detach().contiguous().cpu().numpy()
    if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 384:
      raise ValueError("Expected the 384-channel H50 observation")
    y = np.empty((len(x), 16), dtype=np.float32)
    for j in range(len(x)):
      value = self.session.run(["acceleration"], {"observation": x[j : j + 1]})[0]
      if not isinstance(value, np.ndarray) or value.shape != (1, 16):
        raise ValueError("Unexpected ONNX action")
      y[j] = value[0]
    if not np.isfinite(y).all():
      raise ValueError("Non-finite ONNX action")
    return torch.from_numpy(y).to(features.device)


class ReplayGroup:
  """CPU ONNX cannot be captured by the CUDA graph used for all-torch E3."""

  def __init__(self, base, paths, lanes):
    self.lanes = lanes
    self.actors = [
      StaticActor(p) if p.suffix == ".onnx" else actor_for(base, p) for p in paths
    ]

  def __call__(self, obs):
    parts = obs["actor"].split(self.lanes)
    return torch.cat(
      [
        actor(TensorDict({"actor": x}, batch_size=[self.lanes]))
        for actor, x in zip(self.actors, parts, strict=True)
      ]
    )
