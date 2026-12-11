"""Attribute gradients on the actual mixed draw without changing any model."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_dagger_diagnosis_parity import HistoryTap, policy_and_stats
from mz2603_dagger_diagnosis_sweep import PRIOR, model_records, read
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_joint_dagger import (
  KINEMATIC_BPTT,
  ResponseBank,
  StudyPlan,
  restore_history,
)
from torch.nn import functional as F

from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.joint import joint_chunk, joint_objectives
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_data import (
  SequenceStore,
  reset_new_lanes,
)
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_losses import (
  BASE_WEIGHTS,
  component_weights,
  supervised_terms,
)
from mjlab.tasks.mz2603_distillation.unified.model import PolicyOutput
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES as S
from mjlab.tasks.mz2603_distillation.unified.observation import history_from_observation
from mjlab.tasks.mz2603_distillation.unified.response import response_objectives
from mjlab.tasks.mz2603_distillation.unified.runtime import candidate_admissible
from mjlab.tasks.mz2603_distillation.unified.student_history import CausalHistory

MODELS = ("J0-000000", "D1-000256", "D1-004687", "B1-004687", "D4-004687")
MODULES = ("kinematic", "reference", "control")
LABELS = (
  "action_mask",
  "ik_mask",
  "elbow_mask",
  "reference_valid",
  "reference_supervise",
)


def trained_rows(root, group):
  with (root / f"runs/{group}/training_metrics.jsonl").open() as stream:
    return [json.loads(line) for line in stream]


def sample_real_windows(rows):
  selected = {
    r["update"]: "checkpoint boundary"
    for r in (rows[0], rows[256], rows[512], rows[1024], rows[2048], rows[-1])
  }
  lookups = {
    "most reject exposure": lambda r: r["sampled"]["dagger"]["visit_categories"][
      "ik_rejection"
    ],
    "most nominal outside exposure": lambda r: r["sampled"]["dagger"][
      "visit_categories"
    ]["nominal_limit"],
    "most normal actor exposure": lambda r: (
      r["sampled"]["dagger"]["ticks"]
      - r["sampled"]["dagger"]["visit_categories"]["braking_or_hold"]
    ),
    "peak original mixed gradient": lambda r: r["gradient_norm"],
  }
  for label, key in lookups.items():
    selected[max(rows, key=key)["update"]] = label
  return selected


def fixed_forward(policy, batch):
  obs = batch["observation"].flatten(0, 1)
  q, elbow = policy.predict_ik(obs)
  admit = batch["event_present"].flatten() & batch["active"].flatten()
  state = history_from_observation(obs)
  admit = admit & candidate_admissible(
    q,
    elbow,
    state.q[:, -1],
    policy.q_min,
    policy.q_max,
    policy.v_max,
    obs[:, S["ik_dt"]][:, 0],
    initializing=state.initializing,
  )
  values = policy.from_ik(obs, q, elbow, admitted=admit)
  b, t = batch["active"].shape
  return PolicyOutput(*(x.reshape(b, t, *x.shape[1:]) for x in values))


def gradient(loss, parameters):
  outputs = torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=True)
  return torch.cat(
    [
      torch.zeros_like(value).flatten() if g is None else g.detach().flatten()
      for value, g in zip(parameters, outputs, strict=True)
    ]
  )


def norm(x):
  return float(x.norm())


def cosine(x, y):
  den = norm(x) * norm(y)
  return float((x @ y) / den) if den else None


def per_module(var, spans, baseline=None):
  return {
    name: {
      "norm": norm(var[span]),
      "cosine_vs_formal": cosine(var[span], baseline[span])
      if baseline is not None
      else None,
    }
    for name, span in spans.items()
  }


def label_counts(batch, mask):
  return {"ticks": int(mask.sum())} | {
    key: int(
      (batch[key] & mask.reshape(mask.shape + (1,) * (batch[key].ndim - 2))).sum()
    )
    for key in LABELS
  }


def compatible_flags(lookup, plan, windows, device, steps):
  names = (
    "state_tracking",
    "state_nominal_limit",
    "state_long_hold_ge_250ms",
    "state_ik_rejected",
    "state_braking",
    "state_hold",
    "teacher_incompatible_with_actor_history",
  )
  grids = {
    name: np.zeros((len(windows), steps), bool)
    for name in (*names, "new_source", "near_limit")
  }
  for i, (index, start, count) in enumerate(windows):
    record = plan.records[index]
    if record["kind"] == "dagger":
      arrays = lookup(record["id"])
      section = slice(start, start + count)
      for name in names:
        grids[name][i, :count] = arrays[name][section]
      grids["new_source"][i, :count] = record["id"] >= 100000
      grids["near_limit"][i, :count] = (
        arrays["nominal_margin_rad"][section] <= 0.03
      ).any(1)
  return {name: torch.from_numpy(values).to(device) for name, values in grids.items()}


def filtered_gradient(outputs, slopes, mask, parameters):
  pairs = [(v, d) for v, d in zip(outputs, slopes, strict=True) if d is not None]
  result = torch.autograd.grad(
    [value for value, _ in pairs],
    parameters,
    retain_graph=True,
    allow_unused=True,
    grad_outputs=[
      slope * mask.reshape(mask.shape + (1,) * (slope.ndim - 2)) for _, slope in pairs
    ],
  )
  return torch.cat(
    [
      (torch.zeros_like(p) if d is None else d).detach().flatten()
      for p, d in zip(parameters, result, strict=True)
    ]
  )


def sample_gradients(policy, fk, batch, history, flags, cfg, *, response=None):
  modules = {name: list(getattr(policy, name).parameters()) for name in MODULES}
  parameters = tuple(p for group in modules.values() for p in group)
  start = 0
  spans = {}
  for key, values in modules.items():
    stop = start + sum(p.numel() for p in values)
    spans[key] = slice(start, stop)
    start = stop
  tap = HistoryTap(policy)
  outputs, next_history, _, admissible, can_track, _ = joint_chunk(
    tap, batch, history, kinematic_bptt=KINEMATIC_BPTT
  )
  combined, parts, _ = supervised_terms(
    policy,
    fk,
    outputs,
    batch,
    mixture=cfg != "B1",
    task_weighted=False,
    temporal=False,
  )
  weights = BASE_WEIGHTS
  losses = {
    part: sum(terms[key] * value for key, value in weights.items())
    for part, terms in parts.items()
  }
  actual_loss = sum(combined[key] * value for key, value in weights.items())
  raw = {name: gradient(loss, parameters) for name, loss in losses.items()}
  if response:
    response_batch, response_weights = response
    terms, _ = response_objectives(policy, response_batch)
    auxiliary = sum(
      terms[k] * response_weights[k] for k in ("response_q", "response_v")
    )
    actual_loss = actual_loss + auxiliary
    raw["response"] = gradient(auxiliary, parameters)
  all_gradient = gradient(actual_loss, parameters)
  cap = min(1.0, 1 / (norm(all_gradient) + 1e-6))
  stats = {
    "real_terms": {key: float(loss.detach()) for key, loss in losses.items()},
    "actual_loss": float(actual_loss.detach()),
    "gradient_before_clip": norm(all_gradient),
    "gradient_after_clip": norm(all_gradient * cap),
    "clip_factor": cap,
    "actual_modules": per_module(all_gradient, spans),
    "sources": {name: per_module(g, spans, all_gradient) for name, g in raw.items()},
    "source_raw_norms": {name: norm(vector) for name, vector in raw.items()},
    "before_after_by_module": per_module(all_gradient * cap, spans, all_gradient),
    "admitted": int(admissible.sum()),
    "can_track": int(can_track.sum()),
  }
  raw |= {"formal": all_gradient, "formal_clipped": all_gradient * cap}
  if cfg == "B1":
    return stats, raw, next_history
  g_bc, g_d = raw["bc"], raw["dagger"]
  expected = g_bc * 0.75 + g_d * 0.25
  if response:
    expected += raw["response"]
  stats["gradient_sum_reconciliation"] = norm(all_gradient - expected)
  stats["sources_after_mixture"] = {
    "bc": per_module(g_bc * 0.75, spans, all_gradient),
    "dagger": per_module(g_d * 0.25, spans, all_gradient),
  }
  stats["cosine_bc_dagger"] = {
    key: cosine(g_bc[index], g_d[index]) for key, index in spans.items()
  } | {"global": cosine(g_bc, g_d)}
  keep = batch["active"] & batch["loss_mask"]
  active_d = keep & batch["dagger"]
  stats["source_label_counts"] = {
    "bc": label_counts(batch, keep & ~batch["dagger"]),
    "dagger": label_counts(batch, active_d),
  }
  ik_valid = batch["ik_mask"].any(-1)
  label_compatible = ~flags["teacher_incompatible_with_actor_history"]
  masks = {
    "normal_track": flags["state_tracking"] & ~flags["near_limit"] & label_compatible,
    "near_limits": flags["near_limit"],
    "outside_nominal": flags["state_nominal_limit"],
    "ik_rejected": flags["state_ik_rejected"],
    "brake_or_hold": flags["state_braking"] | flags["state_hold"],
    "long_hold": flags["state_long_hold_ge_250ms"],
    "prior_targets": ~flags["new_source"],
    "new_targets": flags["new_source"],
    "ik_label_valid": ik_valid,
    "ik_label_invalid": ~ik_valid,
    "history_label_incompatible": ~label_compatible,
    "history_label_compatible": label_compatible,
  }
  slopes = torch.autograd.grad(
    losses["dagger"], tuple(outputs), allow_unused=True, retain_graph=True
  )
  stats["state_attributions"] = {}
  for name, mask in masks.items():
    mask = mask & active_d
    vector = filtered_gradient(outputs, slopes, mask, parameters)
    remainder = all_gradient - 0.25 * vector
    stats["state_attributions"][name] = {
      "counts": label_counts(batch, mask),
      "weighted": per_module(0.25 * vector, spans, all_gradient),
      "unweighted_norm": norm(vector),
      "actual_total_excluding_these_derivatives_without_renormalization": norm(
        remainder
      ),
      "cosine_with_source_bc": cosine(vector, g_bc),
    }
  # Compare on the same output graph and exactly the same physical recordings.
  union = joint_objectives(policy, fk, outputs, batch | {"active": keep})
  common = sum(union[key] * fraction for key, fraction in weights.items())
  # Also refactor the common action term to an individual-label sum divided by
  # the total valid action labels, separating that effect from source mixing.
  action_mask = batch["action_mask"] & keep[..., None]
  target = torch.where(action_mask, batch["action"], outputs.acceleration.detach())
  error = (outputs.acceleration - target) / policy.a_scale
  element = F.huber_loss(error, torch.zeros_like(error), reduction="none")
  common_element = (
    common
    - union["action"]
    + (element * action_mask).sum() / action_mask.sum().clamp_min(1)
  )
  action_only = parts["dagger"]["action"]
  matched = joint_objectives(
    policy, fk, outputs, batch | {"active": active_d & ik_valid & label_compatible}
  )
  with_matched = action_only + sum(
    matched[k] * fraction for k, fraction in weights.items() if k != "action"
  )
  recorded = fixed_forward(policy, batch)
  fixed, _, _ = supervised_terms(
    policy, fk, recorded, batch, mixture=True, task_weighted=False, temporal=False
  )
  fixed_loss = sum(fixed[k] * value for k, value in weights.items())
  alt = {
    "common_per_channel_labels": gradient(common, parameters),
    "common_with_action_pooled_labels": gradient(common_element, parameters),
    "dagger_action_only": gradient(action_only, parameters),
    "dagger_action_plus_matched_intermediate": gradient(with_matched, parameters),
    "recorded_observation_75_25": gradient(fixed_loss, parameters),
  }
  mixed_module = g_bc.clone()
  for key, fraction in (("kinematic", 0.0), ("reference", 0.10), ("control", 0.25)):
    section = spans[key]
    mixed_module[section] = (1 - fraction) * g_bc[section] + fraction * g_d[section]
  alt["module_specific_dagger_0_10_25_pct"] = mixed_module
  stats["alternatives"] = {
    name: {
      "norm": norm(vec),
      "clipped_norm": min(norm(vec), 1),
      "cosine_vs_formal": cosine(vec, all_gradient),
      "modules": per_module(vec, spans, all_gradient),
    }
    for name, vec in alt.items()
  }
  stats["admission_and_padding"] = {
    "inactive_tail": int((~batch["active"]).sum()),
    "inactive_admitted": int((admissible & ~batch["active"]).sum()),
    "inactive_tracks": int((can_track & ~batch["active"]).sum()),
    "reseed_active": int((batch["reseed"] & batch["active"]).sum()),
  }
  # The local hard gate cuts current candidate gradients on rejected events.
  flat = batch["active"].flatten()
  og = torch.stack(tap.observations, 1).flatten(0, 1).detach()
  actual_admit = admissible.flatten()
  direct_ik, direct_elbow = policy.predict_ik(og)
  local = policy.from_ik(og, direct_ik, direct_elbow, admitted=actual_admit)
  local_loss = (
    local.acceleration.sum()
    + local.reference_position.sum()
    + local.reference_velocity.sum()
  )
  dx, de = torch.autograd.grad(local_loss, (direct_ik, direct_elbow))
  rejected = flat & batch["event_present"].flatten() & ~actual_admit
  stats["local_reference_action_gradient_to_current_ik"] = {
    "rejected_event_count": int(rejected.sum()),
    "max_abs_ik_when_rejected": float(dx[rejected].abs().max())
    if rejected.any()
    else None,
    "max_abs_elbow_when_rejected": float(de[rejected].abs().max())
    if rejected.any()
    else None,
    "admitted_event_count": int(actual_admit.sum()),
    "max_abs_ik_when_admitted": float(dx[actual_admit].abs().max())
    if actual_admit.any()
    else None,
  }
  raw.update(alt)
  return stats, raw, next_history


def bootstrap_from_saved_obs(batch, store, windows, device):
  """Hold the saved first tick context fixed for matched-weight comparisons."""
  obs = batch["observation"][:, 0]
  state = history_from_observation(obs)
  source = np.full(len(windows), -1, dtype=np.int64)
  arrival = source.copy()
  for i, ((index, start, _), initializing) in enumerate(
    zip(windows, state.initializing.cpu().numpy().ravel(), strict=True)
  ):
    if start and not initializing:
      data = store.columns(int(index))
      accepted = data["observation"][1 : start + 1, S["ik_valid"].stop - 1].astype(bool)
      eligible = np.flatnonzero(accepted & data["event_present"][:start])
      if not len(eligible):
        raise ValueError("A held valid history lacks a recorded predecessor")
      k = eligible[-1]
      source[i], arrival[i] = data["source_ns"][k], data["target_arrival_ns"][k]
  return CausalHistory(
    state, torch.from_numpy(source).to(device), torch.from_numpy(arrival).to(device)
  )


def audit(args):
  prior = args.prior
  recipe = read(prior / "recipe.json")
  previous = read(PRIOR / "TRAINING_AUDIT.json")
  if digest(prior / "recipe.json") != previous["recipe_sha256"]:
    raise ValueError("Training audit and recipe differ")
  plan = StudyPlan(recipe["plan"])
  arm = Path(recipe["arm_angles"])
  normalization = Path(plan.bc["normalization"])
  if (
    digest(normalization) != recipe["normalization_sha256"]
    or digest(arm) != recipe["arm_angles_sha256"]
  ):
    raise ValueError("Frozen assets differ")
  models = model_records(previous)
  rows = {group: trained_rows(prior, group) for group in ("B1", "D1", "D4")}
  draws = {
    group: np.load(prior / f"runs/{group}/optimization_index.npz", allow_pickle=False)
    for group in rows
  }
  updates = sample_real_windows(rows["D1"])
  if args.updates:
    updates = {
      x: updates.get(x, "explicit observed historical draw") for x in args.updates
    }
  response = ResponseBank(recipe["response"], plan.meta["bc_sha256"], "cpu")
  if digest(Path(recipe["response"])) != recipe["response_sha256"]:
    raise ValueError("Response bank changed")

  def state_flags(ident):
    with np.load(args.data_audit / f"{ident}.npz", allow_pickle=False) as file:
      return {
        key: file[key]
        for key in file.files
        if key.startswith("state_")
        or key in ("teacher_incompatible_with_actor_history", "nominal_margin_rad")
      }

  lookup = lru_cache(maxsize=65)(state_flags)
  args.out.mkdir(parents=True, exist_ok=False)
  report = {
    "frozen_plan_sha256": digest(plan.path),
    "sampled_updates": updates,
    "source_scope": "Actual optimizer windows and masks. Boundary audit restores archived trainer causal state. Matched alternative uses a common saved observation seed.",
    "gradient_clip_limit": 1.0,
    "optimizer_updates": 0,
    "runs": {},
  }
  fk = HandKinematics().to(args.device)
  with MeasuredArmAngles(arm, CONFIG / "analytic_ik_service_node.yaml") as geometry:
    store = SequenceStore(plan.records, geometry)
    for name in args.models:
      model = models[name]
      policy = policy_and_stats(model, read(normalization), args.device)
      version = name.split("-")[0]
      cases = [("D1", step, "matched") for step in updates]
      if name == "J0-000000":
        cases.append(("D1", 1, "restored"))
      elif model["step"] == 256:
        cases.append((version, 257, "restored"))
      if name in ("B1-004687", "D4-004687"):
        cases.append((version, 4687, "matching_recipe"))
      result = {}
      for group, update, kind in cases:
        row = rows[group][update - 1]
        cursor = int(draws[group]["context_batch_index"][update - 1])
        windows = draws[group]["windows"][update - 1]
        selected = draws[group]["supervision_mask"][update - 1]
        expected_window, expected_mask = plan.selection(group, cursor)
        if (
          row["context_batch_index"] != cursor
          or not np.array_equal(windows, expected_window)
          or not np.array_equal(selected, expected_mask)
        ):
          raise ValueError("Training index does not match the saved update")
        batch = store.window(windows, selected, args.device, plan.meta["bptt_steps"])
        if kind == "restored":
          if model["step"] == 0:
            history = reset_new_lanes(None, batch, windows[:, 1] == 0)
          else:
            checkpoint = torch.load(
              model["path"], weights_only=True, map_location="cpu"
            )
            history = restore_history(checkpoint["causal_history"], args.device)
            with torch.no_grad():
              for n in range(checkpoint["cursor"], cursor):
                w, m = plan.selection(group, n)
                window = store.window(w, m, args.device, plan.meta["bptt_steps"])
                history = reset_new_lanes(history, window, w[:, 1] == 0)
                _, history, *_ = joint_chunk(
                  policy, window, history, kinematic_bptt=KINEMATIC_BPTT
                )
            history = reset_new_lanes(history, batch, windows[:, 1] == 0)
        else:
          history = reset_new_lanes(
            bootstrap_from_saved_obs(batch, store, windows, args.device),
            batch,
            windows[:, 1] == 0,
          )
        flags = compatible_flags(
          lookup, plan, windows, args.device, plan.meta["bptt_steps"]
        )
        extra = None
        if group == "D4":
          picked = draws[group]["response_rows"][update - 1]
          payload = {k: v.to(args.device) for k, v in response.batch(picked).items()}
          extra = payload, component_weights("D4", recipe["calibration"])
        metrics, raw, _ = sample_gradients(
          policy, fk, batch, history, flags, group, response=extra
        )
        key = f"{group}-{update:06d}-{kind}"
        p = args.out / f"{name}-{key}.npz"
        # Original per-source and actual applied-clip vectors retained for every draw.
        core = ("bc", "dagger", "formal", "formal_clipped", "response")
        np.savez_compressed(
          p,
          **{
            k: g.cpu().numpy()
            for k, g in raw.items()
            if k in core or update in (1, 257)
          },
          windows=windows,
          loss_mask=selected,
        )
        result[key] = metrics | {
          "raw_sha256": digest(p),
          "original_logged_gradient_norm": row["gradient_norm"],
          "original_logged_module_norms": row["module_gradient_norm"],
          "checkpoint_condition": kind,
          "context_batch_index": cursor,
          "new_lanes": int((windows[:, 1] == 0).sum()),
        }
        print(
          f"Zero-update gradients {name}/{key}, norm {metrics['gradient_before_clip']:.4f}",
          flush=True,
        )
      if digest(Path(model["path"])) != model["sha256"] or any(
        p.grad is not None for p in policy.parameters()
      ):
        raise ValueError("No-update invariant violated")
      report["runs"][name] = {"checkpoint": model, "actual_batches": result}
      write_json(args.out / "SOURCE_GRADIENT_AUDIT.json", report)
  for stream in draws.values():
    stream.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("prior", "out", "data-audit"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  parser.add_argument("--models", nargs="+", default=MODELS)
  parser.add_argument("--updates", type=int, nargs="+")
  parser.add_argument("--device", default="cuda:0")
  audit(parser.parse_args())


if __name__ == "__main__":
  main()
