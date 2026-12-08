"""Explicit new-policy checkpoint and static ONNX export contract."""

from pathlib import Path

import torch
from torch import nn

from .model import PARAMETER_COUNT, UnifiedPolicy
from .observation import JOINT_NAMES, OBS_DIM

CONTRACT = "unified_markov_200hz_v1"
STAT_KEYS = (
  "pose_mean", "pose_scale", "q_mean", "q_scale", "v_scale", "a_scale",
  "q_min", "q_max", "v_max",
)
OUTPUT_NAMES = (
  "acceleration", "ik_position", "elbow", "reference_position",
  "reference_velocity", "reference_logits",
)


def load_policy(path: Path, device="cpu"):
  """Require an explicit new-contract checkpoint; reject legacy/R8 weights."""
  checkpoint = torch.load(path, map_location="cpu", weights_only=True)
  if (
    checkpoint.get("policy_contract") != CONTRACT or
    tuple(checkpoint.get("joint_names", ())) != JOINT_NAMES
  ):
    raise ValueError("Expected new 200 Hz Unified Policy checkpoint and joint order")
  state = checkpoint["policy_state_dict"]
  model = UnifiedPolicy(**{name: state[name] for name in STAT_KEYS})
  model.load_state_dict(state, strict=True)
  if sum(p.numel() for p in model.parameters()) != PARAMETER_COUNT:
    raise ValueError("Unexpected model size")
  return model.to(device).eval()


class StaticForward(nn.Module):
  """Export only the fixed-shape normal forward; clocks/safety remain host-side."""

  def __init__(self, policy):
    super().__init__()
    self.policy = policy

  def forward(self, observation):
    return tuple(self.policy(observation))


def export_onnx(policy, path: Path, *, opset=17):
  """Static batch-1 FP32 graph; RKNN conversion/FP16 accuracy need local checks."""
  wrapper = StaticForward(policy.cpu().float().eval())
  # This is a shape/graph example, not an admissible physical command.
  example = torch.zeros((1, OBS_DIM), dtype=torch.float32)
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with torch.no_grad():
    torch.onnx.export(
      wrapper, (example,), str(path), input_names=["observation"],
      output_names=list(OUTPUT_NAMES), opset_version=opset,
      dynamo=False, do_constant_folding=True,
    )
