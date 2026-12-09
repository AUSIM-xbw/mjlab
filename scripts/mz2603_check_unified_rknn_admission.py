"""Compare host IK admissions after a verified host-simulator RKNN conversion."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.unified.export import OUTPUT_NAMES
from mjlab.tasks.mz2603_distillation.unified.static_runtime import (
  load_host_bounds,
  static_admission,
)


def check_file(path, expected):
  with path.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
      raise ValueError(f"Verified binary or parity archive changed: {path}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--onnx-evidence", type=Path, required=True)
  parser.add_argument("--rknn-evidence", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  onnx = json.loads((args.onnx_evidence / "onnx_metrics.json").read_text())
  rknn = json.loads((args.rknn_evidence / "rknn_metrics.json").read_text())
  identity = ("host_profile", "checkpoint_sha256", "onnx_sha256", "parity_sha256")
  if (
    not rknn["compile_passed"]
    or not rknn.get("rknn_outputs_sha256")
    or onnx["host_ik_admission"]["mismatched_cases"]
    or any(onnx[key] != rknn[key] for key in identity)
  ):
    raise ValueError("Expected matched ONNX and compiled RKNN output evidence")

  parity = args.onnx_evidence / "parity.npz"
  outputs = args.rknn_evidence / "rknn_outputs.npz"
  name = "test_only_policy" if rknn["test_only"] else "policy"
  check_file(args.rknn_evidence / f"{name}.rknn", rknn["rknn_sha256"])
  check_file(parity, rknn["parity_sha256"])
  check_file(outputs, rknn["rknn_outputs_sha256"])
  bounds = load_host_bounds(onnx["host_profile"])
  with (
    np.load(parity, allow_pickle=False) as cases,
    np.load(outputs, allow_pickle=False) as raw,
  ):
    observations = torch.from_numpy(cases["observations"])
    expected = cases["onnx_ik_admitted"]
    measured = static_admission(
      observations,
      *(torch.from_numpy(raw[key].astype(np.float32)) for key in OUTPUT_NAMES[:3]),
      bounds,
    ).numpy()
    if expected.shape != measured.shape:
      raise ValueError("RKNN admission rows differ from the verified ONNX case count")
    mismatch = cases["names"][measured != expected].tolist()
    report = {
      "scope": "Host IK admission on compiled RKNN simulator outputs",
      "test_only": rknn["test_only"],
      "checkpoint_sha256": rknn["checkpoint_sha256"],
      "rknn_sha256": rknn["rknn_sha256"],
      "rknn_outputs_sha256": rknn["rknn_outputs_sha256"],
      "tested_cases": len(expected),
      "onnx_admitted": int(expected.sum()),
      "rknn_admitted": int(measured.sum()),
      "mismatched_cases": mismatch,
      "tensor_parity_passed": rknn["passed"],
      "admission_parity_passed": not mismatch,
    }
  with args.out.open("x") as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
    stream.write("\n")
  if mismatch:
    raise SystemExit("RKNN changed the host IK decision on recorded cases")
  if not rknn["passed"]:
    raise SystemExit("RKNN failed tensor parity on recorded cases")


if __name__ == "__main__":
  main()
