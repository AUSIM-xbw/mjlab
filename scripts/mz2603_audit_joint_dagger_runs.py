"""Check actual paired optimization, archived weights and sampling before E3."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_build_joint_dagger_data import verify_j0
from mz2603_collect import digest
from mz2603_prepare_corpus import write_json

from mjlab.tasks.mz2603_distillation.unified.joint_dagger_losses import (
  STUDY_GROUPS,
  component_weights,
)

MODULES = ("kinematic", "reference", "control")
RATES = dict(zip(MODULES, (3e-6, 9e-6, 3e-6), strict=True))


def read(path):
  return json.loads(path.read_bytes())


def check(condition, message):
  if not condition:
    raise ValueError(message)


def finite(value):
  if isinstance(value, dict):
    return all(map(finite, value.values()))
  if isinstance(value, list):
    return all(map(finite, value))
  return not isinstance(value, float) or math.isfinite(value)


def stats(values):
  a = np.asarray(values)
  return {
    "count": len(a),
    "mean": float(a.mean()),
    "median": float(np.median(a)),
    "min": float(a.min()),
    "max": float(a.max()),
  }


def gradients(rows):
  norms, cosines = defaultdict(list), defaultdict(list)
  for row in rows:
    for module, terms in row["weighted_norm"].items():
      for name, value in terms.items():
        norms[module, name].append(value)
    for module, terms in row["cosine"].items():
      for pair, value in terms.items():
        cosines[module, pair].append(value)
  return {
    module: {
      "weighted_norm": {
        name: stats(values) for (m, name), values in norms.items() if m == module
      },
      "cosine": {
        pair: stats(values)
        | {
          "negative_fraction": sum(value < 0 for value in values) / len(values),
          "below_minus_0_2_fraction": sum(value < -0.2 for value in values)
          / len(values),
        }
        for (m, pair), values in cosines.items()
        if m == module
      },
    }
    for module in MODULES
  }


def exposure(windows, masks, records):
  visits = [np.zeros(row["ticks"], dtype=bool) for row in records]
  for rows, chosen in zip(windows, masks, strict=True):
    for (source, start, count), mask in zip(rows, chosen, strict=True):
      visits[source][start : start + count] |= mask[:count]
  return {
    kind: {
      "recordings": sum(
        bool(mask.any())
        for row, mask in zip(records, visits, strict=True)
        if row["kind"] == kind
      ),
      "decisions": sum(
        int(mask.sum())
        for row, mask in zip(records, visits, strict=True)
        if row["kind"] == kind
      ),
    }
    for kind in ("bc", "dagger")
  }


def checkpoint_audit(
  path, step, cursor, group, recipe_sha, recipe, parent, parameter_names, log
):
  saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
  state = saved["policy_state_dict"]
  check(
    saved["step"] == step
    and saved["cursor"] == cursor
    and saved["group"] == group
    and saved["recipe_sha256"] == recipe_sha
    and saved["expanded_config"] == recipe
    and saved.get("test_only") is False
    and state.keys() == parent.keys(),
    f"Checkpoint identity differs at {path}",
  )
  length = saved["log_length"]
  check(
    hashlib.sha256(log[:length]).hexdigest() == saved["log_sha256"],
    f"Checkpoint does not bind the original log prefix at {path}",
  )
  check(
    log[:length].count(b"\n") == step, f"Log prefix has wrong update count at {path}"
  )
  for name, before in parent.items():
    after = state[name]
    check(
      after.shape == before.shape
      and after.dtype == before.dtype
      and bool(torch.isfinite(after).all()),
      f"Bad tensor {name} at {path}",
    )
    if name not in parameter_names:
      check(torch.equal(after, before), f"Frozen buffer {name} changed at {path}")
  optimizer = saved["optimizer_state_dict"]
  check(
    {row["name"]: row["lr"] for row in optimizer["param_groups"]} == RATES,
    f"Optimizer has different module rates at {path}",
  )
  indexed = [ident for row in optimizer["param_groups"] for ident in row["params"]]
  check(
    len(indexed) == len(parameter_names) and set(indexed) == optimizer["state"].keys(),
    f"Optimizer has missing or duplicate parameters at {path}",
  )
  for slot in optimizer["state"].values():
    check(
      int(slot["step"]) == step
      and bool(torch.isfinite(slot["exp_avg"]).all())
      and bool(torch.isfinite(slot["exp_avg_sq"]).all()),
      f"Optimizer has invalid AdamW history at {path}",
    )
  shifts = {}
  for module in MODULES:
    names = [name for name in parameter_names if name.startswith(module + ".")]
    ratio = math.sqrt(
      sum(float((state[name].double() - parent[name]).square().sum()) for name in names)
    ) / math.sqrt(sum(float(parent[name].double().square().sum()) for name in names))
    check(ratio > 0, f"Expected an updated {module} in {path}")
    shifts[module] = ratio
  info = {
    "path": str(path.resolve()),
    "bytes": path.stat().st_size,
    "sha256": digest(path),
    "step": step,
  }
  return info | {"relative_parameter_shift": shifts, "adamw_tensors": len(indexed)}


def audit(args):
  recipe = read(args.recipe)
  recipe_sha = digest(args.recipe)
  plan_path = Path(recipe["plan"])
  plan = read(plan_path)
  draw_path = plan_path.with_name("draws.npz")
  check(
    digest(plan_path) == recipe["plan_sha256"]
    and digest(draw_path) == plan["draws_sha256"],
    "Frozen sample plan changed",
  )
  bc_path, dagger_path = Path(plan["bc_manifest"]), Path(plan["dagger_manifest"])
  check(
    digest(bc_path) == plan["bc_sha256"]
    and digest(dagger_path) == plan["dagger_sha256"],
    "Frozen training source manifests changed",
  )
  bc = read(bc_path)
  records = bc["episodes"] + read(dagger_path)["episodes"]
  policy = verify_j0(Path(recipe["j0"]), Path(bc["normalization"]))
  parent, parameter_names = policy.state_dict(), tuple(dict(policy.named_parameters()))
  with np.load(draw_path, allow_pickle=False) as file:
    draw = dict(file)
  cursors = np.flatnonzero(draw["paired_dagger_counts"])
  counts = draw["paired_dagger_counts"][cursors]
  updates = recipe["planned_updates"]
  check(len(cursors) == updates, "Frozen step count differs")
  bank_path = Path(recipe["response"])
  bank = read(bank_path)
  check(
    digest(bank_path) == recipe["response_sha256"], "Response bank manifest changed"
  )
  for name, fingerprint in bank["files"].items():
    check(
      digest(bank_path.parent / name) == fingerprint,
      f"Response bank column changed {name}",
    )
  labels = np.load(bank_path.parent / "column.npy", allow_pickle=False)
  held = np.load(bank_path.parent / "held.npy", allow_pickle=False)
  fit = (np.flatnonzero(~held & (labels < 16)), np.flatnonzero(~held & (labels >= 16)))
  response = []
  for step in range(1, updates + 1):
    rng = np.random.default_rng(np.random.SeedSequence([plan["seed"], step, 425]))
    response.append(
      rng.permutation(
        np.concatenate([rng.choice(pool, 64, replace=False) for pool in fit])
      )
    )
  output = {
    "recipe_sha256": recipe_sha,
    "plan_sha256": recipe["plan_sha256"],
    "draws_sha256": plan["draws_sha256"],
    "updates_per_group": updates,
    "paired_groups": list(STUDY_GROUPS)[1:],
    "j0": {"path": recipe["j0"], "sha256": recipe["j0_sha256"]},
    "groups": {},
  }
  for group in output["paired_groups"]:
    folder = Path(recipe["run_root"]) / group
    marker, result = read(folder / "DONE.json"), read(folder / "result.json")
    signature = read(folder / "recipe.json")
    mixture = read(folder / "mixture.json")
    weights = component_weights(group, recipe["calibration"])
    objectives = yaml.safe_load((folder / "objectives.yaml").read_bytes())
    expanded = yaml.safe_load((folder / "config.yaml").read_bytes())
    check(
      marker["group"] == group
      and marker["updates"] == updates
      and marker["recipe_sha256"] == recipe_sha
      and digest(folder / "result.json") == marker["result_sha256"]
      and result["complete"]
      and result["group"] == group
      and result["updates"] == updates
      and signature == {"sha256": recipe_sha, "recipe": recipe, "group": group}
      and expanded == recipe | {"group": group}
      and objectives
      == {"active_losses": weights, "task_weighted_action_dagger": group == "D5"}
      and mixture["frozen_sampling"] == plan
      and mixture["effective_bc_fraction"] == (1 if group == "B1" else 0.75)
      and mixture["effective_dagger_fraction"] == (0 if group == "B1" else 0.25),
      f"Expanded run settings differ for {group}",
    )
    log_path = folder / "training_metrics.jsonl"
    log = log_path.read_bytes()
    rows = [json.loads(line) for line in log.splitlines()]
    check(len(rows) == updates and all(map(finite, rows)), f"Invalid log for {group}")
    diag, used = [], {"bc": Counter(), "dagger": Counter()}
    difficulty = {"bc": Counter(), "dagger": Counter()}
    clip_count = 0
    for i, (row, cursor, n) in enumerate(
      zip(rows, cursors, counts, strict=True), start=1
    ):
      check(
        row["update"] == i
        and row["context_batch_index"] == cursor
        and row["lr"] == RATES,
        f"Nonmatching update identity in {group}:{i}",
      )
      check(
        math.isclose(
          row["objective"],
          sum(row["loss"][key] * weight for key, weight in weights.items()),
          rel_tol=3e-6,
          abs_tol=1e-9,
        ),
        f"Invalid objective on {group}:{i}",
      )
      got = row["sampled"]["bc"]["ticks"], row["sampled"]["dagger"]["ticks"]
      check(
        got == ((4 * n, 0) if group == "B1" else (3 * n, n)),
        f"Bad exposure on {group}:{i}",
      )
      check(
        row["clipped"] == (row["gradient_norm"] > 1), f"Bad clip flag on {group}:{i}"
      )
      clip_count += row["clipped"]
      expected_response = response[i - 1].tolist() if group == "D4" else []
      check(
        row["response_rows"] == expected_response,
        f"Bad response selection on {group}:{i}",
      )
      for kind in used:
        sampled = dict(row["sampled"][kind])
        difficulty[kind].update(sampled.pop("visit_categories"))
        used[kind].update(sampled)
      audit_row = row["loss_gradient_audit"]
      check(
        (audit_row is not None) == ((i - 1) % recipe["gradient_audit_period"] == 0),
        f"Missing gradient diagnostic on {group}:{i}",
      )
      if audit_row is not None:
        diag.append({"update": i, **audit_row})
    audit_path = folder / "gradient_diagnostics.jsonl"
    check(
      [json.loads(line) for line in audit_path.read_bytes().splitlines()] == diag,
      f"Gradient diagnostic records differ for {group}",
    )
    check(
      result["gradient_diagnostics_sha256"] == digest(audit_path),
      f"Gradient diagnostic file digest differs for {group}",
    )
    index = folder / "optimization_index.npz"
    check(digest(index) == result["index_sha256"], f"Index digest differs for {group}")
    mix = "bc" if group == "B1" else "mixed"
    windows, masks = (
      draw[f"{mix}_{suffix}"][cursors] for suffix in ("windows", "mask")
    )
    with np.load(index, allow_pickle=False) as actual:
      check(
        np.array_equal(actual["context_batch_index"], cursors)
        and np.array_equal(actual["windows"], windows)
        and np.array_equal(actual["supervision_mask"], masks)
        and np.array_equal(
          actual["response_rows"],
          response if group == "D4" else np.empty((updates, 0), dtype=np.int32),
        ),
        f"Persisted actual sampling differs from the frozen draw for {group}",
      )
    unique = exposure(windows, masks, records)
    reported = read(folder / "training_exposure.json")
    check(
      reported["unique"] == unique
      and reported["clip_count"] == clip_count
      and reported["sampling_manifest_sha256"] == digest(plan_path)
      and reported["sampling_draws_sha256"] == digest(draw_path)
      and all(reported[kind] == used[kind]["ticks"] for kind in ("bc", "dagger"))
      and all(
        math.isclose(
          reported["repeat_fraction"][kind],
          1 - unique[kind]["decisions"] / reported[kind] if reported[kind] else 0,
        )
        for kind in ("bc", "dagger")
      ),
      f"Recomputed coverage differs for {group}",
    )
    checkpoints = {}
    for path in sorted(folder.glob("*.pt")):
      step = int(path.name.split("-")[1])
      check(step not in checkpoints, f"Ambiguous checkpoint step at {path}")
      checkpoints[step] = checkpoint_audit(
        path,
        step,
        int(cursors[step - 1]) + 1,
        group,
        recipe_sha,
        recipe,
        parent,
        parameter_names,
        log,
      )
    check(
      set(checkpoints)
      == {
        *range(recipe["checkpoint_period"], updates, recipe["checkpoint_period"]),
        updates,
      },
      f"Missing intermediate checkpoint for {group}",
    )
    top = checkpoints[updates]
    check(
      Path(top["path"]).name == marker["checkpoint"]
      and top["sha256"] == marker["checkpoint_sha256"],
      f"Final weight fingerprint differs for {group}",
    )
    for name in MODULES:
      check(
        math.isclose(
          top["relative_parameter_shift"][name],
          rows[-1]["relative_parameter_shift_from_j0"][name],
          rel_tol=3e-5,
        ),
        f"Final parameter shift differs for {group}:{name}",
      )
    output["groups"][group] = {
      "final": top,
      "checkpoints": list(checkpoints.values()),
      "realized_exposure": reported,
      "sampled_by_source": used,
      "difficulty_exposure": difficulty,
      "gradient_probe_steps": len(diag),
      "gradient_contributions": gradients(diag),
      "first_losses": rows[0]["loss"],
      "last_losses": rows[-1]["loss"],
      "gradient_norm": stats([r["gradient_norm"] for r in rows]),
      "update_norm_by_module": {
        m: stats([r["module_parameter_update_norm"][m] for r in rows]) for m in MODULES
      },
      "compute_s": result["measured_optimization_s"],
      "data_load_s": result["measured_data_load_s"],
      "training_metrics_sha256": digest(log_path),
      "response_visits": updates * 128 if group == "D4" else 0,
      "response_unique_vectors": len(np.unique(response)) if group == "D4" else 0,
    }
    print(
      f"{group}: {updates} admissible updates, {len(checkpoints)} verified checkpoints",
      flush=True,
    )
  output["same_bc_core_B1_and_D1_to_D5"] = bool(
    np.array_equal(draw["bc_windows"][:, :24], draw["mixed_windows"][:, :24])
    and np.array_equal(draw["bc_mask"][:, :24], draw["mixed_mask"][:, :24])
  )
  check(
    output["same_bc_core_B1_and_D1_to_D5"],
    "Pairing diverges across the BC and DAgger runs",
  )
  write_json(args.out, output)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("recipe", "out"):
    parser.add_argument(f"--{name}", required=True, type=Path)
  args = parser.parse_args()
  if args.out.exists():
    raise FileExistsError(args.out)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  audit(args)


if __name__ == "__main__":
  main()
