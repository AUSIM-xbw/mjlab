"""Measure the local Control response to the previous applied acceleration."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mz2603_cache_unified_response import (
  load_inputs,
  read_sources,
  recorded_tick,
  summarize_pair,
)
from mz2603_collect import ASSET_URDF, digest
from mz2603_compare_unified_eval import parse_run, require
from mz2603_teacher_acceptance import CONFIG
from mz2603_unified_acceptance import fingerprint, json_read, record

from mjlab.tasks.mz2603_distillation.diagnostic_native import NativeMpcProbe
from mjlab.tasks.mz2603_distillation.unified.dataset import load_episode
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, SLICES, N
from mjlab.tasks.mz2603_distillation.unified.pretraining import (
  Pretraining,
  oracle_ik,
  oracle_reference,
)
from mjlab.tasks.mz2603_distillation.unified.response import finite_differences


def native_rows(probe, data, q, v, ticks, args):
  rows = []
  for i in ticks:
    tick = recorded_tick(data, q, v, i)
    base = probe.solve(tick)
    for axis, offset in enumerate(np.eye(N) * args.delta):
      plus = probe.solve(
        SimpleNamespace(
          **(
            vars(tick) | {"previous_acceleration": tick.previous_acceleration + offset}
          )
        )
      )
      minus = probe.solve(
        SimpleNamespace(
          **(
            vars(tick) | {"previous_acceleration": tick.previous_acceleration - offset}
          )
        )
      )
      rows.append(
        summarize_pair(
          base, plus, minus, data["raw_acceleration"][i], axis, args.delta, args
        )
      )
  return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


@torch.inference_mode()
def student_rows(checkpoint, data, ticks, delta):
  policy = load_policy(checkpoint, "cpu")
  batch = {
    name: torch.from_numpy(data[name][ticks])
    for name in ("observation", *Pretraining.INPUTS["control"])
  }
  obs = batch["observation"]
  ik, elbow, _ = oracle_ik(obs, batch)
  q, v, valid = oracle_reference(batch, ik)
  offset = obs.new_zeros((N, obs.shape[-1]))
  offset[:, SLICES["previous_a"]] = torch.eye(N, dtype=obs.dtype) * delta
  fixed = [x.repeat_interleave(N, dim=0) for x in (ik, elbow, q, v, valid)]
  plus = policy.predict_control((obs[:, None] + offset).flatten(0, 1), *fixed)
  minus = policy.predict_control((obs[:, None] - offset).flatten(0, 1), *fixed)
  baseline = policy.predict_control(obs, ik, elbow, q, v, valid)
  return baseline.numpy(), ((plus - minus) / (2 * delta)).numpy()


def scores(predicted, teacher, masks):
  result = {}
  for name, mask in masks.items():
    if not mask.any():
      result[name] = {"channels": 0}
      continue
    p, t = predicted[mask], teacher[mask]
    result[name] = {
      "channels": len(p),
      "predicted_mean_signed": float(p.mean()),
      "native_mean_signed": float(t.mean()),
      "error_rmse": float(np.sqrt(np.mean((p - t) ** 2))),
    }
  return result


def audit(args):
  config = CONFIG / "controller.yaml"
  entries, assets, version = read_sources(args.packs, args.native, config, ASSET_URDF)
  (source,) = [row for row in entries if row["source_sha256"] == args.held_source]
  cache = json_read(args.cache)
  require(cache["pack_manifest_sha256"] == version, "Response pack manifest differs")
  (cached,) = [
    row for row in cache["episodes"] if row["source_sha256"] == args.held_source
  ]
  require(cached["pack_sha256"] == source["sha256"], "Held Train pack differs")
  raw_cache = args.cache.parent / cached["path"]
  require(digest(raw_cache) == cached["sha256"], "Recorded q/v cache differs")
  root = args.packs.resolve().parent
  data, q, v, eligible, waveform, sidecar, clock_source = load_inputs(root, source)
  ticks, _, _ = finite_differences(raw_cache, load_episode(root / source["path"]))
  ticks = np.unique(ticks)
  require(
    len(ticks) > 0
    and np.isin(ticks, eligible).all()
    and np.all(ticks > 0)
    and np.allclose(
      data["mpc_previous_a"][ticks],
      data["applied_acceleration"][ticks - 1],
      rtol=0,
      atol=1e-9,
    ),
    "Held ticks must have the matched previous native receipt",
  )
  with NativeMpcProbe(args.native, config, ASSET_URDF) as probe:
    probes = native_rows(probe, data, q, v, ticks, args)

  finite = np.isfinite(probes["derivative"])
  parity = probes["cold_warm_parity_mask"].all(axis=1)
  paired = np.stack((probes["plus_status"], probes["minus_status"])) == 0
  constrained = probes["constrained_mask"] & finite & parity[:, None] & paired.all(0)
  diagonal = np.arange(N) == probes["column"][:, None]
  masks = {
    "smooth_unconstrained_same_axis": probes["train_mask"] & diagonal,
    "smooth_unconstrained_cross_axis": probes["train_mask"] & ~diagonal,
    "constrained_same_axis": constrained & diagonal,
    "constrained_cross_axis": constrained & ~diagonal,
  }
  require(masks["smooth_unconstrained_same_axis"].any(), "No valid native comparison")
  paths = dict(args.checkpoint)
  require(len(paths) == len(args.checkpoint), "Duplicate checkpoint labels")
  models, predictions = {}, {}
  for index, (name, checkpoint) in enumerate(paths.items()):
    action, derivative = student_rows(checkpoint, data, ticks, args.delta)
    require(np.isfinite(action).all() and np.isfinite(derivative).all(), name)
    key = f"student_{index}"
    predictions[f"{key}_action"] = action
    predictions[f"{key}_derivative"] = derivative
    models[name] = {
      "checkpoint": fingerprint(checkpoint),
      "npz_field_prefix": key,
      "action_rmse_rad_s2": float(
        np.sqrt(np.mean((action - data["raw_acceleration"][ticks]) ** 2))
      ),
      **scores(derivative, probes["derivative"], masks),
    }
  with args.out.with_suffix(".npz").open("xb") as out:
    np.savez_compressed(
      out,
      tick_index=ticks,
      decision_ns=data["decision_ns"][ticks],
      **probes,
      **predictions,
    )
  record(
    args.out,
    {
      "scope": "Diagnostic on recorded Train states held from derivative fitting",
      "intervention": "Only previous applied acceleration changes. Nominal q/v, "
      "measured feedback, Teacher IK and Teacher Reference are fixed.",
      "delta_rad_s2": args.delta,
      "cold_warm_tolerance_rad_s2": args.cold_warm_tolerance_rad_s2,
      "slope_atol": args.slope_atol,
      "slope_rtol": args.slope_rtol,
      "axes": JOINT_NAMES,
      "assets": assets,
      "pack_manifest": fingerprint(args.packs),
      "held_source_sha256": args.held_source,
      "pack_sha256": source["sha256"],
      "waveform": fingerprint(waveform),
      "clock_source": clock_source,
      "native_clock": fingerprint(sidecar) if sidecar.is_file() else None,
      "qv_response_cache": fingerprint(raw_cache),
      "tick_count": len(ticks),
      "perturbations_with_native_parity": int(parity.sum()),
      "models": models,
      "raw_evidence": fingerprint(args.out.with_suffix(".npz")),
    },
    exclusive=True,
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--packs", type=Path, required=True)
  parser.add_argument("--native", type=Path, required=True)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--held-source", required=True)
  parser.add_argument("--checkpoint", type=parse_run, action="append", required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.delta = 0.05
  args.cold_warm_tolerance_rad_s2 = 0.01
  args.slope_atol, args.slope_rtol = 0.02, 0.10
  require(
    args.out.suffix == ".json"
    and not args.out.exists()
    and not args.out.with_suffix(".npz").exists(),
    "Expected new, separate JSON and NPZ paths",
  )
  torch.set_num_threads(1)
  audit(args)


if __name__ == "__main__":
  main()
