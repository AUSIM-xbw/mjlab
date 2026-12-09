"""Compile a verified Unified Policy ONNX graph for RK3588 without a board."""

import argparse
import hashlib
import json
from contextlib import chdir
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnx


def sha256(path):
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def check(label, result):
  if result:
    raise RuntimeError(f"RKNN {label} returned {result}")


def convert(evidence, output, *, atol, rtol, diagnose_source_parity=False):
  toolkit = import_module("rknn.api")
  previous = json.loads((evidence / "onnx_metrics.json").read_text())
  name = "test_only_policy" if previous["test_only"] else "policy"
  src = evidence / f"{name}.onnx"
  compiled = output / f"{name}.rknn"
  parity_path = evidence / "parity.npz"
  source_cpu_parity = all(item["passed"] for item in previous["onnx_cpu"].values())
  if not source_cpu_parity and not diagnose_source_parity:
    raise ValueError("The source ONNX failed its PyTorch parity check")
  if sha256(src) != previous["onnx_sha256"]:
    raise ValueError("The source ONNX differs from the parity-tested graph")
  if sha256(parity_path) != previous["parity_sha256"]:
    raise ValueError("The parity inputs or outputs differ from the verified archive")
  names = tuple(value.name for value in onnx.load(str(src)).graph.output)
  config = {
    "test_only": previous["test_only"],
    "policy_contract": previous["policy_contract"],
    "onnx_sha256": previous["onnx_sha256"],
    "parity_sha256": previous["parity_sha256"],
    "checkpoint_sha256": previous["checkpoint_sha256"],
    "toolkit_version": version("rknn-toolkit2"),
    "target_platform": "rk3588",
    "runtime": "host_simulator",
    "quantized": False,
    "source_onnx_cpu_parity_passed": source_cpu_parity,
    "tolerance": {"atol": atol, "rtol": rtol},
  }
  if "observation_evidence" in previous:
    config["observation_evidence"] = previous["observation_evidence"]
  if "host_profile" in previous:
    if previous["host_ik_admission"]["mismatched_cases"]:
      raise ValueError("The source ONNX differs in host IK admission")
    config["host_profile"] = previous["host_profile"]
  rknn = toolkit.RKNN(verbose=True, verbose_file=str(output / "toolkit_verbose.log"))
  try:
    check("config", rknn.config(target_platform="rk3588"))
    check("load_onnx", rknn.load_onnx(model=str(src)))
    check("build", rknn.build(do_quantization=False))
    check("export", rknn.export_rknn(str(compiled)))
    config["rknn_sha256"] = sha256(compiled)
    # Toolkit2's simulator accepts the in-memory build graph. Its load_rknn
    # API requires a board target and cannot be used for simulator inference.
    config["compile_passed"] = True
    check("init_runtime", rknn.init_runtime())
    with np.load(parity_path, allow_pickle=False) as data:
      rows = [[] for _ in names]
      for i, row in enumerate(data["observations"]):
        result = rknn.inference(inputs=[row[None]])
        if result is None:
          raise RuntimeError(f"RKNN inference failed for case {i}")
        for dst, value in zip(rows, result, strict=True):
          dst.append(np.asarray(value))
      predictions = {
        name: np.concatenate(out) for name, out in zip(names, rows, strict=True)
      }
      metrics = {}
      for name, actual in predictions.items():
        expected = data[f"onnx_{name}"]
        if actual.shape != expected.shape or not np.isfinite(actual).all():
          raise ValueError(f"Invalid RKNN output for {name}: {actual.shape}")
        differences = actual - expected
        metrics[name] = {
          "shape": list(actual.shape),
          "max_abs": float(np.abs(differences).max()),
          "rmse": float(np.sqrt(np.mean(np.square(differences)))),
          "passed": bool(np.allclose(actual, expected, atol=atol, rtol=rtol)),
        }
      predictions_path = output / "rknn_outputs.npz"
      np.savez_compressed(
        predictions_path,
        acceleration=predictions["acceleration"],
        ik_position=predictions["ik_position"],
        elbow=predictions["elbow"],
        reference_position=predictions["reference_position"],
        reference_velocity=predictions["reference_velocity"],
        reference_logits=predictions["reference_logits"],
      )
      config["rknn_outputs_sha256"] = sha256(predictions_path)
      config["case_names"] = data["names"].tolist()
      config["rknn_simulator"] = metrics
      config["passed"] = all(item["passed"] for item in metrics.values())
  except (RuntimeError, ValueError, TypeError, OSError) as error:
    config["passed"] = False
    config["error"] = str(error)
    raise
  finally:
    rknn.release()
    config["export_qualification_passed"] = source_cpu_parity and config.get(
      "passed", False
    )
    (output / "rknn_metrics.json").write_text(json.dumps(config, indent=2) + "\n")
  if not config["passed"]:
    raise SystemExit("RKNN parity failed. See rknn_metrics.json.")
  if not source_cpu_parity:
    raise SystemExit("RKNN diagnosis complete. The source ONNX failed CPU parity.")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("onnx_evidence", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--atol", type=float, default=0.003)
  parser.add_argument("--rtol", type=float, default=0.015)
  parser.add_argument(
    "--diagnose-source-parity",
    action="store_true",
    help="Measure host compilation and outputs even when source ONNX CPU parity failed",
  )
  args = parser.parse_args()
  evidence, output = args.onnx_evidence.resolve(), args.out.resolve()
  output.mkdir(parents=True)
  # Verbose Toolkit2 creates intermediate graphs in the process directory.
  with chdir(output):
    convert(
      evidence,
      output,
      atol=args.atol,
      rtol=args.rtol,
      diagnose_source_parity=args.diagnose_source_parity,
    )


if __name__ == "__main__":
  main()
