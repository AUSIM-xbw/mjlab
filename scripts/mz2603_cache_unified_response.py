"""Cache full native MPC response vectors on audited 200 Hz Train ticks.

Each NPZ row identifies a decision and a nominal q/v coordinate. Derivatives
are dense 16-axis vectors in physical units and `train_mask` gates the
supervised elements. Solver statuses, constraint flags and one-sided slopes
remain available for diagnosis, including rows excluded from supervision.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mz2603_collect import ASSET_URDF, digest
from mz2603_teacher_acceptance import CONFIG

from mjlab.tasks.mz2603_distillation.diagnostic_native import NativeMpcProbe
from mjlab.tasks.mz2603_distillation.native import REFERENCE_NODES, Status
from mjlab.tasks.mz2603_distillation.unified.dataset import (
  CONTRACT,
  DATA_CONTRACT,
  TEACHER_COMMIT,
  load_episode,
)
from mjlab.tasks.mz2603_distillation.unified.labels import TEACHER_PLAYBACK_NS
from mjlab.tasks.mz2603_distillation.unified.observation import (
  JOINT_NAMES,
  REF_NODES,
  SLICES,
  TICKS_NS,
  N,
)
from mjlab.tasks.mz2603_distillation.unified.response import (
  CACHE_CONTRACT,
  EMPTY_RESPONSE_COUNTS,
  NO_ELIGIBLE_RESPONSE_TICKS,
)

WAVE_FIELDS = {
  "decision_ns": "decision_ns",
  "raw_acceleration": "raw_acceleration",
  "status": "status",
  "reference_ns": "reference_ns",
  "reference_count": "reference_count",
  "reference_playback_ns": "reference_playback_ns",
  "body_cmd_reference_endpoint_ns": "mpc_endpoint_ns",
  "nominal_start_q": "mpc_start_q",
  "nominal_start_v": "mpc_start_v",
  "previous_acceleration": "mpc_previous_a",
}


def read_sources(path, native, config, urdf):
  manifest_bytes = path.read_bytes()
  data = json.loads(manifest_bytes)
  if (
    data.get("data_contract") != DATA_CONTRACT
    or data.get("policy_contract") != CONTRACT
    or tuple(data.get("joint_names", ())) != JOINT_NAMES
    or data.get("control_period_ns") != TICKS_NS
    or data.get("provenance", {}).get("teacher_commit") != TEACHER_COMMIT
  ):
    raise ValueError("Expected the frozen unified 200 Hz Teacher pack manifest")
  actual = {p.name: digest(p) for p in (native, config, urdf)}
  expected = data["provenance"]["sha256"]
  if any(expected.get(name) != sha for name, sha in actual.items()):
    raise ValueError("Probe library, controller configuration or URDF SHA differs")
  entries = [
    row
    for row in data["episodes"]
    if row["split"] == "train" and row["status"] == "accepted"
  ]
  if not entries or any(
    len({row[key] for row in entries}) != len(entries)
    for key in ("id", "path", "source_sha256")
  ):
    raise ValueError("Expected unique accepted Train recordings in manifest")
  return (
    sorted(entries, key=lambda row: row["id"]),
    actual,
    hashlib.sha256(manifest_bytes).hexdigest(),
  )


def load_inputs(pack_root, row):
  pack = (pack_root / row["path"]).resolve()
  if not pack.is_relative_to(pack_root / "train") or digest(pack) != row["sha256"]:
    raise ValueError(f"Train pack path or digest differs for episode {row['id']}")
  episode = load_episode(pack)
  if episode.split != "train" or episode.source_sha256 != row["source_sha256"]:
    raise ValueError(f"Train membership or source SHA differs for {pack}")
  data = episode.arrays
  waveform = Path(row["waveform"]) / "waveform.npz"
  with np.load(waveform, allow_pickle=False) as source:
    for raw_key, packed_key in WAVE_FIELDS.items():
      if not np.array_equal(source[raw_key], data[packed_key], equal_nan=True):
        raise ValueError(f"{waveform}: {raw_key} does not match audited pack")
    q, v = source["reference_q"], source["reference_v"]
  clock_source = "native_abi"
  sidecar = waveform.with_name("native_clock.npz")
  recorded_native = not row["audit"]["reference_clocks_reconstructed"]
  if recorded_native:
    with np.load(sidecar, allow_pickle=False) as native:
      for key in ("decision_ns", "mpc_start_ns", "mpc_period_ns"):
        if not np.array_equal(native[key], data[key]):
          raise ValueError(f"{sidecar}: recorded {key} does not match audited pack")
      command_valid = native["native_command_valid"].astype(bool)
    if command_valid.shape != data["decision_ns"].shape:
      raise ValueError(f"{sidecar}: invalid native command validity shape")
  else:
    # The old waveform stored both reference start and command endpoint.
    # Require both clocks to agree on every candidate below.
    clock_source = "recorded_reference_start_and_endpoint"
    command_valid = np.ones(len(episode), dtype=bool)
  shape = (len(episode), N, REFERENCE_NODES)
  if any(x.shape != shape for x in (q, v, data["reference_ns"])):
    raise ValueError(f"{waveform}: invalid native reference array shape")

  start = data["decision_ns"][:, None] - TEACHER_PLAYBACK_NS
  grid = start[..., None] + TICKS_NS * np.arange(REF_NODES, dtype=np.int64)
  valid = command_valid & data["reference_supervise"]
  valid &= data["reference_valid"].all(axis=(1, 2)) & data["action_mask"].all(axis=1)
  valid &= (data["status"] == int(Status.TRACKING)).all(axis=1)
  valid &= (data["reference_count"] == REF_NODES).all(axis=1)
  valid &= (data["reference_ns"][..., :REF_NODES] == grid).all(axis=(1, 2))
  valid &= (data["reference_playback_ns"] == start).all(axis=1)
  valid &= (data["mpc_start_ns"] == start).all(axis=1)
  valid &= (data["mpc_period_ns"] == TICKS_NS).all(axis=1)
  valid &= (data["mpc_endpoint_ns"] == start + TICKS_NS).all(axis=1)
  for value, key in ((q, "reference_q"), (v, "reference_v")):
    knots = value[..., :REF_NODES].transpose(0, 2, 1)
    valid &= np.isfinite(knots).all(axis=(1, 2))
    if not np.array_equal(knots[valid].astype(np.float32), data[key][valid]):
      raise ValueError(f"{pack}: precise waveform disagrees with packed {key}")
  for key, feature in (
    ("mpc_start_q", "command_q"),
    ("mpc_start_v", "command_v"),
    ("mpc_previous_a", "previous_a"),
  ):
    nominal = data[key]
    valid &= np.isfinite(nominal).all(axis=1)
    # Pack admission already requires native and executed states within 1e-9
    # in float64. The graph ABI stores the same observation in float32.
    observed = data["observation"][:, SLICES[feature]]
    valid &= np.isclose(observed, nominal, rtol=1e-7, atol=1e-9).all(axis=1)
  return data, q, v, np.flatnonzero(valid), waveform, sidecar, clock_source


def sample_coordinates(valid, count, columns, seed, source_sha):
  ident = hashlib.sha256(f"{seed}:{source_sha}".encode()).hexdigest()
  rng = np.random.default_rng(int(ident[:16], 16))
  if not len(valid):
    return
  ordering = rng.permutation(2 * N)
  for step, bin_indices in enumerate(np.array_split(valid, min(count, len(valid)))):
    index = int(rng.choice(bin_indices))
    chosen = ordering[(step * columns + np.arange(columns)) % len(ordering)]
    yield index, chosen


def solved(row):
  return (row["status"] == 0) & np.isfinite(row["acceleration"])


def recorded_tick(data, q_ref, v_ref, index):
  return SimpleNamespace(
    start_ns=data["mpc_start_ns"][index],
    period_ns=data["mpc_period_ns"][index],
    previous_acceleration=data["mpc_previous_a"][index],
    position_start=data["mpc_start_q"][index],
    velocity_start=data["mpc_start_v"][index],
    reference_stamp_ns=data["reference_ns"][index],
    reference_count=data["reference_count"][index],
    reference_position=q_ref[index],
    reference_velocity=v_ref[index],
  )


def response(probe, tick, base, recorded, column, delta, args):
  offset = np.zeros(N, dtype=np.float64)
  axis = column % N
  offset[axis] = delta
  feature, nominal = (
    ("q", tick.position_start) if column < N else ("v", tick.velocity_start)
  )
  positive, negative = nominal + offset, nominal - offset
  high, center, low = np.asarray(
    (positive[axis], nominal[axis], negative[axis]), dtype=np.float32
  )
  if not (np.isfinite([high, center, low]).all() and high > center > low):
    raise ValueError(
      f"Delta {delta:g} does not produce two finite float32 perturbations for {feature}[{axis}]"
    )
  plus = probe.solve(tick, **{feature: positive})
  minus = probe.solve(tick, **{feature: negative})
  return summarize_pair(base, plus, minus, recorded, column, delta, args)


def summarize_pair(base, plus, minus, recorded, column, delta, args):
  axis = column % N
  a, p, m = (row["acceleration"] for row in (base, plus, minus))
  parity = solved(base) & (np.abs(a - recorded) <= args.cold_warm_tolerance_rad_s2)
  flags = (
    base["active_constraints"]
    | plus["active_constraints"]
    | minus["active_constraints"]
  )
  base_ok = parity & (base["active_constraints"] == 0)
  plus_ok = solved(plus) & (plus["active_constraints"] == 0)
  minus_ok = solved(minus) & (minus["active_constraints"] == 0)
  forward, backward = (p - a) / delta, (a - m) / delta
  central = (p - m) / (2 * delta)
  finite = np.isfinite(central) & np.isfinite(forward) & np.isfinite(backward)
  smooth = np.abs(forward - backward) <= (
    args.slope_atol + args.slope_rtol * np.abs(central)
  )
  two_sided = base_ok & plus_ok & minus_ok & finite
  train = two_sided & smooth
  train &= bool(parity.all() and train[axis])
  return {
    "column": np.int8(column),
    "delta": np.float64(delta),
    "derivative": central,
    "train_mask": train,
    "recorded_acceleration": recorded,
    "cold_acceleration": a,
    "plus_acceleration": p,
    "minus_acceleration": m,
    "forward_derivative": forward,
    "backward_derivative": backward,
    "cold_warm_parity_mask": parity,
    "constrained_mask": flags != 0,
    "one_sided_mask": base_ok
    & ((plus_ok & np.isfinite(forward)) ^ (minus_ok & np.isfinite(backward))),
    "nonsmooth_mask": two_sided & ~smooth,
    **{
      f"{key}_{field}": row[field]
      for key, row in (("cold", base), ("plus", plus), ("minus", minus))
      for field in ("status", "active_constraints")
    },
  }


def make_cache(probe, inputs, source_sha, args):
  data, q_ref, v_ref, valid, *_ = inputs
  rows = []
  for i, columns in sample_coordinates(
    valid, args.ticks_per_episode, args.columns_per_tick, args.seed, source_sha
  ):
    tick = recorded_tick(data, q_ref, v_ref, i)
    base = probe.solve(tick)
    for column in columns:
      delta = args.position_delta_rad if column < N else args.velocity_delta_rad_s
      rows.append(
        {
          "tick_index": i,
          "decision_ns": data["decision_ns"][i],
          **response(
            probe, tick, base, data["raw_acceleration"][i], column, delta, args
          ),
        }
      )
  if not rows:
    return {}
  return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def summarize(arrays):
  error = np.abs(arrays["cold_acceleration"] - arrays["recorded_acceleration"])
  error = error[np.isfinite(error)]
  columns, train = arrays["column"], arrays["train_mask"]
  return {
    "sampled_ticks": int(np.unique(arrays["tick_index"]).size),
    "perturbations": len(columns),
    "cold_warm_rejected_perturbations": int(
      (~arrays["cold_warm_parity_mask"].all(axis=1)).sum()
    ),
    "cold_warm_max_abs_rad_s2": float(error.max()) if error.size else None,
    "cold_warm_p95_abs_rad_s2": float(np.quantile(error, 0.95)) if error.size else None,
    "train_vectors": int(train.any(axis=1).sum()),
    "train_vectors_by_column": np.bincount(
      columns[train.any(axis=1)], minlength=2 * N
    ).tolist(),
    "train_channels": int(train.sum()),
    "constrained_channels": int(arrays["constrained_mask"].sum()),
    "one_sided_channels": int(arrays["one_sided_mask"].sum()),
    "nonsmooth_channels": int(arrays["nonsmooth_mask"].sum()),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--packs", type=Path, required=True, help="Unified packs/manifest.json"
  )
  parser.add_argument(
    "--native", type=Path, required=True, help="Frozen libmz2603_distillation_native.so"
  )
  parser.add_argument("--out", type=Path, required=True, help="New cache directory")
  parser.add_argument(
    "--ids", type=int, nargs="+", help="Restrict to these accepted Train episode IDs"
  )
  parser.add_argument("--seed", type=int, default=26031208)
  parser.add_argument("--ticks-per-episode", type=int, default=256)
  parser.add_argument("--columns-per-tick", type=int, default=2)
  parser.add_argument("--position-delta-rad", type=float, default=0.001)
  parser.add_argument("--velocity-delta-rad-s", type=float, default=0.01)
  parser.add_argument("--cold-warm-tolerance-rad-s2", type=float, default=0.01)
  parser.add_argument("--slope-atol", type=float, default=0.2)
  parser.add_argument("--slope-rtol", type=float, default=0.1)
  args = parser.parse_args()
  parameters = {
    key: value for key, value in vars(args).items() if not isinstance(value, Path)
  }
  deltas = (
    args.position_delta_rad,
    args.velocity_delta_rad_s,
    args.cold_warm_tolerance_rad_s2,
    args.slope_atol,
    args.slope_rtol,
  )
  if (
    not all(np.isfinite(x) and x > 0 for x in deltas)
    or not 1 <= args.columns_per_tick <= 2 * N
    or args.ticks_per_episode < 1
  ):
    parser.error(
      "Require finite positive tolerances/deltas, at least one tick and 1..32 columns"
    )

  config = CONFIG / "controller.yaml"
  entries, provenance, pack_manifest_sha = read_sources(
    args.packs, args.native, config, ASSET_URDF
  )
  if args.ids:
    available = {row["id"] for row in entries}
    if missing := set(args.ids) - available:
      parser.error(f"Requested IDs without accepted Train packs: {sorted(missing)}")
    entries = [row for row in entries if row["id"] in args.ids]
  args.out.mkdir(parents=True, exist_ok=False)
  manifest = {
    "cache_contract": CACHE_CONTRACT,
    "data_contract": DATA_CONTRACT,
    "policy_contract": CONTRACT,
    "teacher_commit": TEACHER_COMMIT,
    "joint_names": JOINT_NAMES,
    "split": "train",
    "pack_manifest_sha256": pack_manifest_sha,
    "source_sha256": provenance | {Path(__file__).name: digest(Path(__file__))},
    "parameters": parameters,
    "episodes": [],
  }
  counts = Counter()
  with NativeMpcProbe(args.native, config, ASSET_URDF) as probe:
    for row in entries:
      inputs = load_inputs(args.packs.resolve().parent, row)
      arrays = make_cache(probe, inputs, row["source_sha256"], args)
      _, _, _, valid, waveform, sidecar, clock_source = inputs
      entry = {
        "id": row["id"],
        "source_sha256": row["source_sha256"],
        "pack_sha256": row["sha256"],
        "pack_path": row["path"],
        "waveform_sha256": digest(waveform),
        "clock_source": clock_source,
        "native_clock_sha256": digest(sidecar)
        if clock_source == "native_abi"
        else None,
        "eligible_ticks": len(valid),
      }
      if arrays:
        path = args.out / (Path(row["path"]).stem + ".npz")
        summary = summarize(arrays)
        np.savez_compressed(path, **arrays)
        entry.update(path=path.name, sha256=digest(path), **summary)
        counts.update(
          {key: value for key, value in summary.items() if isinstance(value, int)}
        )
        if not summary["train_vectors"]:
          counts["sources_without_valid_response_vectors"] += 1
      else:
        if len(valid):
          raise RuntimeError(
            f"No perturbations were saved for eligible Train {row['id']}"
          )
        entry.update(
          dict.fromkeys(EMPTY_RESPONSE_COUNTS, 0),
          response_exclusion=NO_ELIGIBLE_RESPONSE_TICKS,
          train_vectors_by_column=[0] * (2 * N),
        )
        counts["sources_without_eligible_response_ticks"] += 1
      manifest["episodes"].append(entry)
      print(
        f"Train {row['id']}: {len(valid)} eligible ticks, {entry.get('train_vectors', 0)} valid vectors",
        flush=True,
      )
  manifest["counts"] = dict(counts)
  with (args.out / "manifest.json").open("x") as f:
    json.dump(manifest, f, indent=2, allow_nan=False)
    f.write("\n")
  if not counts["train_vectors"]:
    raise SystemExit("No valid response labels; inspect the cache manifest")


if __name__ == "__main__":
  main()
