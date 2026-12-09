"""Profile Joint BC forward/backward on contiguous frozen Train prefixes."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_unified_joint import exposure, prepare_group
from mz2603_train_unified_policy import sha256, weighted

from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dataset import load_episode
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.joint import joint_chunk, joint_objectives

MIB = 1024**2


def dimensions(value):
  try:
    width, bptt = map(int, value.split("x"))
  except ValueError as error:
    raise argparse.ArgumentTypeError(
      "Expected episode-width x BPTT, e.g. 8x64"
    ) from error
  if min(width, bptt) < 1:
    raise argparse.ArgumentTypeError("Episode width and BPTT must be positive")
  return width, bptt


def train_prefixes(pack_manifest, frozen, width, prefix_ticks):
  manifest_bytes = pack_manifest.read_bytes()
  manifest = json.loads(manifest_bytes)
  members = {e["id"]: e for e in json.loads(frozen.read_bytes())["episodes"]}
  if manifest.get("frozen_split") != "train" or manifest.get("frozen_sha256") != sha256(
    frozen
  ):
    raise ValueError(
      "Expected an incremental pack manifest bound to this frozen Train split"
    )
  chosen = [e for e in manifest["episodes"] if e["status"] == "accepted"][:width]
  if len(chosen) != width or len({e["id"] for e in chosen}) != width:
    raise ValueError(
      "The manifest must contain enough distinct accepted Train episodes"
    )
  prefixes, sources = [], []
  for row in chosen:
    source = members[row["id"]]
    if source["split"] != "train" or row["source_sha256"] != source["source_sha256"]:
      raise ValueError(f"Unexpected frozen source for accepted episode {row['id']}")
    path = (pack_manifest.parent / row["path"]).resolve()
    if sha256(path) != row["sha256"]:
      raise ValueError(f"Pack hash differs for episode {row['id']}")
    episode = load_episode(path)
    if episode.split != "train" or episode.source_sha256 != row["source_sha256"]:
      raise ValueError(f"Pack metadata differs for episode {row['id']}")
    if len(episode) < prefix_ticks:
      raise ValueError(f"Episode {row['id']} is shorter than the profile prefix")
    arrays = {
      k: value[:prefix_ticks].copy()
      if value.shape[:1] == (len(episode),)
      else value.copy()
      for k, value in episode.arrays.items()
    }
    prefixes.append(replace(episode, arrays=arrays))
    sources.append(
      {"id": row["id"], "sha256": row["sha256"], "recorded_ticks": len(episode)}
    )
  return prefixes, sources, hashlib.sha256(manifest_bytes).hexdigest()


def parameter_digest(policy):
  digest = hashlib.sha256()
  for param in policy.parameters():
    digest.update(param.detach().cpu().numpy().tobytes())
  return digest.hexdigest()


def window(batch, start, stop):
  return {key: values[:, start:stop] for key, values in batch.items()}


def backward_chunk(policy, kin, data, state, weights, clip, kinematic_bptt):
  policy.zero_grad(set_to_none=True)
  output, state, _, _, _, _ = joint_chunk(
    policy, data, state, kinematic_bptt=kinematic_bptt
  )
  objective = weighted(joint_objectives(policy, kin, output, data), weights)
  objective.backward()
  grad = torch.nn.utils.clip_grad_norm_(
    policy.parameters(), clip, error_if_nonfinite=True
  )
  return state.detach(), exposure(data), float(objective.detach()), float(grad)


def profile(
  policy,
  kin,
  data,
  state,
  *,
  device,
  weights,
  clip,
  kinematic_bptt,
  start,
  bptt,
  repeats,
):
  warmup = start - bptt
  with torch.no_grad():
    if warmup:
      _, state, _, _, _, _ = joint_chunk(policy, window(data, 0, warmup), state)
  state, _, _, _ = backward_chunk(
    policy, kin, window(data, warmup, start), state, weights, clip, kinematic_bptt
  )
  samples = []
  for begin in range(start, start + repeats * bptt, bptt):
    policy.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    resident = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = perf_counter()
    state, counts, loss, grad = backward_chunk(
      policy,
      kin,
      window(data, begin, begin + bptt),
      state,
      weights,
      clip,
      kinematic_bptt,
    )
    torch.cuda.synchronize(device)
    duration = perf_counter() - before
    samples.append(
      {
        "ticks": [begin, begin + bptt],
        "wall_ms": duration * 1_000,
        "decisions_per_second": counts["decisions"] / duration,
        "supervised_decisions_per_second": counts["directly_supervised_decisions"]
        / duration,
        "exposure": counts,
        "loss": loss,
        "preclip_gradient_norm": grad,
        "resident_mib": resident / MIB,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB,
      }
    )
  return samples


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("--manifest", type=Path, required=True)
  cli.add_argument("--frozen", type=Path, required=True)
  cli.add_argument("--checkpoint", type=Path, required=True)
  cli.add_argument("--arm-angle-library", type=Path, required=True)
  cli.add_argument("--device", default="cuda:0")
  cli.add_argument(
    "--sizes",
    nargs="+",
    type=dimensions,
    default=[(4, 64), (8, 32), (8, 64), (8, 128), (16, 64)],
  )
  cli.add_argument("--repeats", type=int, default=3)
  cli.add_argument("--out", type=Path, required=True)
  args = cli.parse_args()
  if args.repeats < 2:
    cli.error("At least two timed chunks are required")
  device = torch.device(args.device)
  if device.type != "cuda" or not torch.cuda.is_available():
    cli.error("An available CUDA device is required for CUDA memory measurement")
  if args.out.exists():
    cli.error("Use a new report path")

  checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
  if checkpoint["stage"] != "joint_bc":
    cli.error("Use a joint_bc checkpoint to profile the matching train configuration")
  cfg = checkpoint["expanded_config"]
  torch.set_float32_matmul_precision(cfg.get("float32_matmul_precision", "high"))
  weights = cfg["loss"]["base"] | {"ref_consistency": cfg["loss"]["ref_consistency"]}
  clip = cfg["training"]["gradient_clip"]
  kinematic_bptt = cfg["kinematic_bptt"]
  start = max(bptt for _, bptt in args.sizes)
  prefixes, sources, manifest_hash = train_prefixes(
    args.manifest,
    args.frozen,
    max(width for width, _ in args.sizes),
    start * (args.repeats + 1),
  )
  policy = load_policy(args.checkpoint, args.device).train().requires_grad_(True)
  kin = HandKinematics().to(device)
  initial_hash = parameter_digest(policy)
  results = []
  with MeasuredArmAngles(
    args.arm_angle_library, CONFIG / "analytic_ik_service_node.yaml"
  ) as angle:
    for width, bptt in args.sizes:
      policy.zero_grad(set_to_none=True)
      torch.cuda.empty_cache()
      before = perf_counter()
      data, state = prepare_group(prefixes[:width], angle, device)
      torch.cuda.synchronize(device)
      prep_ms = (perf_counter() - before) * 1_000
      samples = profile(
        policy,
        kin,
        data,
        state,
        device=device,
        weights=weights,
        clip=clip,
        kinematic_bptt=kinematic_bptt,
        start=start,
        bptt=bptt,
        repeats=args.repeats,
      )
      result = {
        "episode_width": width,
        "bptt": bptt,
        "group_prepare_ms": prep_ms,
        "resident_input_mib": sum(x.numel() * x.element_size() for x in data.values())
        / MIB,
        "median_wall_ms": median(sample["wall_ms"] for sample in samples),
        "median_decisions_per_second": median(
          sample["decisions_per_second"] for sample in samples
        ),
        "peak_allocated_mib": max(sample["peak_allocated_mib"] for sample in samples),
        "samples": samples,
      }
      results.append(result)
      print(json.dumps(result, allow_nan=False), flush=True)
      del data, state
  if parameter_digest(policy) != initial_hash:
    raise RuntimeError("A no-update profiling run changed model parameters")
  report = {
    "scope": "Joint BC, finite loss forward/backward and gradient clipping without optimizer updates",
    "timing_conditions": "shared GPU; synchronized wall time, group preparation and warmup excluded",
    "device": torch.cuda.get_device_name(device),
    "device_memory_mib": torch.cuda.get_device_properties(device).total_memory / MIB,
    "torch_version": torch.__version__,
    "float32_matmul_precision": torch.get_float32_matmul_precision(),
    "checkpoint_sha256": sha256(args.checkpoint),
    "parameters_sha256_unchanged": initial_hash,
    "pack_manifest_sha256": manifest_hash,
    "frozen_sha256": sha256(args.frozen),
    "arm_angle_library_sha256": sha256(args.arm_angle_library),
    "prefix_ticks": len(prefixes[0]),
    "kinematic_bptt": kinematic_bptt,
    "gradient_clip": clip,
    "sources": sources,
    "results": results,
  }
  with args.out.open("x") as handle:
    json.dump(report, handle, indent=2, allow_nan=False)
    handle.write("\n")


if __name__ == "__main__":
  main()
