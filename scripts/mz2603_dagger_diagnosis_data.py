"""Audit the joint DAgger visits, label filters, and realized optimizer exposure."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from mz2603_build_joint_dagger_data import train_targets, verify_j0
from mz2603_collect import ASSET_URDF, digest
from mz2603_dagger_diagnosis_parity import file_in
from mz2603_dagger_diagnosis_sweep import PRIOR, read, verify_assets
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import Status
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import archive
from mjlab.tasks.mz2603_distillation.unified.observation import DT, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES as S
from mjlab.tasks.mz2603_distillation.unified.runtime import AXES, BODY_AXES


def runs(mask):
  return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def exposure(prior, records):
  first = archive(prior / "runs/D1/optimization_index.npz")
  for group in ("D2", "D3", "D4", "D5"):
    other = archive(prior / f"runs/{group}/optimization_index.npz")
    for key in ("context_batch_index", "windows", "supervision_mask"):
      if not np.array_equal(first[key], other[key]):
        raise ValueError(f"{group} mixed schedule differs from D1")
  plan = archive(prior / "training-plan/draws.npz")
  actual = first["context_batch_index"]
  for a, b in (("windows", "mixed_windows"), ("supervision_mask", "mixed_mask")):
    if not np.array_equal(first[a], plan[b][actual]):
      raise ValueError(f"Executed mixed optimizer {a} differs from the frozen draw")
  by_id = {}
  for i, record in enumerate(records):
    if record["kind"] != "dagger":
      continue
    lane = first["windows"][..., 0] == i
    update, _ = np.where(lane)
    draw = first["windows"][lane]
    mask = first["supervision_mask"][lane]
    slots = np.arange(mask.shape[-1])
    if (mask & (slots >= draw[:, 2, None])).any():
      raise ValueError("The actual index includes padded ticks")
    positions = draw[:, 1, None] + slots
    eligible = np.load(record["eligible"], allow_pickle=False)
    if not eligible[positions[mask]].all():
      raise ValueError(f"An optimizer visit bypassed eligibility for {record['id']}")
    counts = np.bincount(positions[mask], minlength=record["ticks"])
    joint = np.unique(
      np.stack(
        (np.broadcast_to(update[:, None], mask.shape)[mask], positions[mask]), -1
      ),
      axis=0,
    )
    by_id[record["id"]] = (counts, np.bincount(joint[:, 1], minlength=len(counts)))
  return by_id


def gates(obs, teacher_q, teacher_elbow, ik_mask, elbow_mask, policy):
  last = obs[:, S["ik_q"]][:, -N:]
  last_elbow = obs[:, S["elbow"]]
  q = np.where(ik_mask, teacher_q, last)
  elbow = np.where(elbow_mask, teacher_elbow, last_elbow)
  low, high, speed = (getattr(policy, x).numpy() for x in ("q_min", "q_max", "v_max"))
  interval = obs[:, S["ik_dt"]][:, :1]
  initializing = obs[:, S["initializing"]].astype(bool)
  jump = np.maximum(speed * interval, np.where(initializing, 0.60, 0.15))
  position_bad = (q < low - 1e-6) | (q > high + 1e-6) | ~np.isfinite(q)
  continuity_bad = np.abs(q - last) > jump
  pair, previous_pair = elbow.reshape(-1, 2, 2), last_elbow.reshape(-1, 2, 2)
  theta = teacher_elbow.reshape(-1, 2, 2)
  size = np.linalg.norm(theta, axis=2) * np.linalg.norm(previous_pair, axis=2)
  cosine = (theta * previous_pair).sum(2) / np.maximum(size, 1e-8)
  branch = (elbow_mask.reshape(-1, 2, 2).all(2) & (cosine < 0.5)).any(1)
  arm_bad = ((pair**2).sum(2) <= 1e-8).any(1) | ~np.isfinite(elbow).all(1)
  feasible = ~(position_bad.any(1) | continuity_bad.any(1) | arm_bad)
  return feasible, branch, position_bad, continuity_bad, arm_bad


def signature_counts(flags):
  names = tuple(flags)
  encoded = sum(mask.astype(np.uint32) << j for j, mask in enumerate(flags.values()))
  unique, counts = np.unique(encoded, return_counts=True)
  return {
    "+".join(name for j, name in enumerate(names) if key & (1 << j)) or "none": int(n)
    for key, n in zip(unique.tolist(), counts.tolist(), strict=True)
  }


def event_quality(actor, events, expert):
  raw = actor["raw_target_valid"]
  actor_event = actor["target_available"]
  lookup = {
    (t, k): i
    for i, (t, k) in enumerate(
      zip(events["decision_ns"], events["event_id"], strict=True)
    )
  }
  index = np.asarray(
    [
      lookup.get((t, k), -1)
      for t, k in zip(actor["decision_ns"], actor["target_index"], strict=True)
    ]
  )
  joined = index >= 0
  match = joined & (events["stamp_ns"][index] == actor["target_stamp_ns"])
  result_ok = np.isin(events["result"][index], (1, 2))
  reason = events["reason"][index]
  admission = events["admitted"][index]
  return {
    "no_student_target_event": ~actor_event,
    "both_hands_missing_packet": actor["guard_reason"] == "all_hands_missing",
    "one_target_hand_missing": actor_event & ~raw.all(1),
    "native_event_absent": actor_event & ~joined,
    "timestamp_mismatch": joined & ~match,
    "native_no_successful_ik_result": match & ~result_ok,
    "native_ik_rejected": match & ~admission,
    "nonfinite_teacher_result_on_expected_axis": (
      match
      & admission
      & result_ok
      & ~(
        np.isfinite(events["position"][index])
        | ~np.c_[raw.any(1), raw.any(1), raw[:, [0] * 7 + [1] * 7]]
      ).all(1)
    ),
    "no_raw_teacher_ik_label": ~expert["teacher_ik_mask"].any(1),
  }, Counter(reason[match & ~admission].tolist())


def state_summary(keep, actor, expert, packed, visits, update_visits):
  proc = Counter()
  proc["visit_ticks"] = int(keep.sum())
  proc["supervised_unique"] = int(packed["eligible"][keep].sum())
  proc["optimizer_distinct"] = int((visits[keep] > 0).sum())
  proc["optimizer_visits"] = int(visits[keep].sum())
  proc["distinct_update_tick_pairs"] = int(update_visits[keep].sum())
  proc["repeat_optimizer_visits"] = (
    proc["optimizer_visits"] - proc["optimizer_distinct"]
  )
  for name in ("action_mask", "ik_mask", "reference_valid", "reference_supervise"):
    label = packed[name][keep].reshape(
      int(keep.sum()), int(np.prod(packed[name].shape[1:]))
    )
    proc[f"{name}_elements"] = int(label.sum())
    proc[f"{name}_optimizer_elements"] = int(visits[keep] @ label.sum(1))
  valid = actor["source_clock_task_valid"][keep]
  err = actor["source_clock_task_position_m"][keep]
  proc["position_error_mm_sum"] = float(np.where(valid, err * 1000, 0).sum())
  proc["position_error_hand_samples"] = int(valid.sum())
  mask = expert["teacher_counterfactual_a_mask"][keep]
  for name in ("raw_acceleration", "selected_acceleration", "applied_acceleration"):
    delta = actor[name][keep] - expert["teacher_counterfactual_a"][keep]
    proc[f"{name}_minus_teacher_squared"] = float(np.square(delta[mask]).sum())
  proc["raw_teacher_action_elements"] = int(mask.sum())
  return proc


def correction(actor, expert, bounds, caps, native, output):
  q, v = expert["teacher_nominal_start_q"], expert["teacher_nominal_start_v"]
  request = expert["teacher_counterfactual_a"]
  next_q = actor["body_cmd"][..., 0]
  low_gap, high_gap = q - bounds.lower, bounds.upper - q
  direction = np.where(low_gap < high_gap, -1, 1)
  margin = np.minimum(low_gap, high_gap)
  valid = (
    expert["teacher_command_valid"][:, None]
    & (expert["teacher_integration_period_ns"] == TICKS_NS)
    & np.isfinite(request)
  )
  active = valid & np.isin(expert["teacher_status"], [Status.TRACKING, Status.BRAKING])
  v_max, a_max = caps
  lower = np.maximum(-a_max, (-v_max - v) / DT)
  upper = np.minimum(a_max, (v_max - v) / DT)
  applied = np.clip(request, lower, upper)
  actor_applied = np.clip(actor["selected_acceleration"], lower, upper)
  if not np.allclose(actor_applied, actor["applied_acceleration"], atol=1e-10, rtol=0):
    raise ValueError("Native Student receipts falsify the proposed saturation formula")
  predicted = q + DT * v + 0.5 * DT**2 * applied
  axis_rows = (active & (margin <= 0.03)).any(1)
  probe_rows = np.flatnonzero(axis_rows)
  spread = np.linspace(0, len(probe_rows) - 1, min(len(probe_rows), 48), dtype=int)
  samples = probe_rows[spread]
  real = [
    native.integrate(
      request[k], q[k], v[k], int(actor["decision_ns"][k]), sequence=int(k + 1)
    )
    for k in samples
  ]
  observed = np.stack([r.position for r in real]) if real else predicted[samples]
  observed_a = np.stack([r.acceleration for r in real]) if real else applied[samples]
  if not np.allclose(
    observed, predicted[samples], atol=1e-10, rtol=0
  ) or not np.allclose(observed_a, applied[samples], atol=1e-10, rtol=0):
    raise ValueError("Frozen executor does not match the independently sampled probe")
  output.update(
    nominal_margin_rad=margin.astype(np.float32),
    teacher_executable_counterfactual_a=applied.astype(np.float32),
    teacher_counterfactual_q_next=predicted.astype(np.float32),
    native_probe_ticks=samples,
    native_probe_q_next=observed,
    native_probe_a=observed_a,
  )
  result = {"native_receipt_probes": len(samples)}
  for label, selection in (
    ("outside_gt_1_mrad", margin < -0.001),
    ("inside_within_30_mrad", (margin >= 0) & (margin <= 0.03)),
    ("outside_and_nominal_stopped", (margin < -0.001) & (np.abs(v) <= 1e-7)),
  ):
    cohort = selection & valid
    motion = cohort & active
    inward = direction * applied < -1e-8
    shrink = direction * (predicted - q) < -1e-10
    before = (-margin).clip(0)
    after = np.maximum(bounds.lower - predicted, predicted - bounds.upper).clip(0)
    student_after = np.maximum(bounds.lower - next_q, next_q - bounds.upper).clip(0)
    result[label] = {
      "axes": int(cohort.sum()),
      "teacher_tracking_axes": int(
        (cohort & (expert["teacher_status"] == Status.TRACKING)).sum()
      ),
      "teacher_braking_axes": int(
        (cohort & (expert["teacher_status"] == Status.BRAKING)).sum()
      ),
      "teacher_hold_or_reuse_axes": int((cohort & ~active).sum()),
      "inward_applied_a": int((motion & inward).sum()),
      "outward_applied_a": int((motion & (direction * applied > 1e-8)).sum()),
      "a_clipped": int((motion & (np.abs(applied - request) > 1e-9)).sum()),
      "velocity_braked_to_rest": int(
        (motion & (np.abs(v) > 1e-7) & (np.abs(v + DT * applied) <= 1e-7)).sum()
      ),
      "inward_a_but_not_inward_displacement": int((motion & inward & ~shrink).sum()),
      "next_q_reduces_excursion": int((motion & (before - after > 1e-10)).sum()),
      "next_q_creates_or_worsens_excursion": int(
        (motion & (after - before > 1e-10)).sum()
      ),
      "next_q_less_excursion_than_student": int(
        (motion & (student_after - after > 1e-10)).sum()
      ),
      "with_action_supervision": int(
        (cohort & expert["teacher_counterfactual_a_mask"]).sum()
      ),
    }
  return result


def audit_one(
  actor, expert, events, packed, visits, updates, policy, bounds, caps, native
):
  q, v = actor["body_cmd"][..., 0], actor["body_cmd"][..., 1]
  measured = actor["body_state"][1:, AXES]
  outside = (np.maximum(bounds.lower - q, q - bounds.upper) > 0.001).any(1)
  outward = bounds.axis_mask(q, v, measured)
  severe = bounds.sustained(outward).any(1)
  rejected = actor["target_available"] & ~actor["ik_admitted"]
  limited_period = runs(outside)
  hold_period = runs(actor["mode"] == "hold")
  long_hold = np.zeros(len(q), dtype=bool)
  for since, until in hold_period:
    if until - since >= 50:
      long_hold[since:until] = True
  recover = np.zeros_like(outside)
  for _, until in runs(outside | rejected | long_hold):
    if until + 20 <= len(q) and (actor["mode"][until : until + 20] == "tracking").all():
      recover[until : until + 20] = True
  first = int(limited_period[0, 0]) if len(limited_period) else len(q)
  physically_outside = (
    np.maximum(bounds.lower - measured, measured - bounds.upper) > 0.001
  ).any(1)
  modes = {
    "all": np.ones(len(q), bool),
    "tracking": actor["mode"] == "tracking",
    "before_first_nominal_limit": np.arange(len(q)) < first,
    "nominal_limit": outside,
    "nominal_limit_tracking": outside & (actor["mode"] == "tracking"),
    "nominal_limit_hold": outside & (actor["mode"] == "hold"),
    "braking": actor["mode"] == "braking",
    "hold": actor["mode"] == "hold",
    "long_hold_ge_250ms": long_hold,
    "long_hold_with_arriving_rejected_event": long_hold & rejected,
    "ik_rejected": rejected,
    "old_rule_instantaneous": outward.any(1),
    "old_rule_confirmed": severe,
    "physical_limit": physically_outside,
    "self_recovered_100ms_following": recover,
  }
  flags, native_reasons = event_quality(actor, events, expert)
  obs = actor["observation_482"]
  feasible, branch, pos, jump, arm = gates(
    obs,
    expert["teacher_ik_q"],
    expert["teacher_ik_elbow"],
    expert["teacher_ik_mask"],
    expert["teacher_elbow_mask"],
    policy,
  )
  tagged = expert["teacher_ik_mask"].any(1)
  flags |= {
    "policy_position_gate": tagged & pos.any(1),
    "policy_continuity_gate": tagged & jump.any(1),
    "policy_elbow_gate": tagged & arm,
    "elbow_branch_gt_60deg": tagged & branch,
    "measured_position_outside_gt_1mrad": physically_outside,
    "old_rule_confirmed": severe,
    "self_contact_gt_1mm": actor["penetration_mm"] > 1,
  }
  incompatible = tagged & (~feasible | branch)
  filtered = tagged & ~packed["ik_mask"].any(1)
  compatible = {
    "raw_teacher_ik": tagged,
    "kinematic_history_incompatible": incompatible,
    "ik_filtered_any_reason": filtered,
    "incompatible_with_downstream_supervision": incompatible
    & (packed["action_mask"].any(1) | packed["reference_valid"].any((1, 2))),
    "ik_missing_with_downstream_supervision": ~packed["ik_mask"].any(1)
    & (packed["action_mask"].any(1) | packed["reference_valid"].any((1, 2))),
    "filtered_without_identified_reason": filtered
    & ~np.logical_or.reduce(list(flags.values())),
  }
  masks = {"optimizer_visits": visits, "optimizer_distinct_updates": updates}
  masks |= {f"state_{name}": value for name, value in modes.items()}
  masks |= {f"ik_reason_{name}": value for name, value in flags.items()}
  masks["teacher_incompatible_with_actor_history"] = incompatible
  decision = {
    "states": {
      name: state_summary(mask, actor, expert, packed, visits, updates)
      for name, mask in modes.items()
    },
    "longest_nominal_limit_ticks": int(np.diff(limited_period, axis=1).max(initial=0)),
    "longest_hold_ticks": int(np.diff(hold_period, axis=1).max(initial=0)),
    "nominal_limit_peak_rad": float(
      np.maximum(bounds.lower - q, q - bounds.upper).max(initial=0)
    ),
    "first_old_termination_tick": int(np.argmax(severe)) if severe.any() else None,
    "rows_strictly_after_old_rule_trigger": len(q) - int(np.argmax(severe)) - 1
    if severe.any()
    else 0,
    "teacher_correction": correction(actor, expert, bounds, caps, native, masks),
  }
  label = {
    "independent_reasons": {
      key: {
        "rows": int(value.sum()),
        "optimizer_visits": int(visits[value].sum()),
        "raw_ik_axes_affected": int(expert["teacher_ik_mask"][value].sum()),
        "omitted_ik_axes": int((~packed["ik_mask"][value]).sum()),
      }
      for key, value in flags.items()
    },
    "reason_intersections": signature_counts(flags),
    "native_rejection_reasons": dict(native_reasons),
    "compatibility": {
      name: state_summary(mask, actor, expert, packed, visits, updates)
      for name, mask in compatible.items()
    },
  }
  return decision, label, masks


def audit(args):
  prior = args.prior
  recipe = read(prior / "recipe.json")
  audit = read(PRIOR / "TRAINING_AUDIT.json")
  if digest(prior / "recipe.json") != audit["recipe_sha256"]:
    raise ValueError("Study recipe fingerprint changed")
  plan = read(Path(recipe["plan"]))
  bc_path, dagger_path = Path(plan["bc_manifest"]), Path(plan["dagger_manifest"])
  if (
    digest(bc_path) != plan["bc_sha256"] or digest(dagger_path) != plan["dagger_sha256"]
  ):
    raise ValueError("Original training corpus fingerprints changed")
  bc, dagger = read(bc_path), read(dagger_path)
  retained = {row["id"]: row for row in dagger["episodes"]}
  train = {
    row["id"]: row
    for row in read(prior / "sources/train_and_fixed_evaluation.json")["episodes"]
  }
  capture = prior / "capture"
  manifest = read(capture / "manifest.json")
  counts = exposure(prior, bc["episodes"] + dagger["episodes"])
  frozen = prior / "post-training/e3-fixed"
  executor = verify_assets(
    recipe,
    audit,
    read(frozen / "plan.json"),
    Path(
      next(
        p
        for p in read(frozen / "D0/metrics.json")["asset_sha256"]
        if p.endswith("/libmz2603_acceleration_executor.so")
      )
    ).parent,
  )
  cfg = CONFIG / "controller.yaml"
  limit = DifferentiableExecutor(cfg)
  caps = tuple(x.numpy().astype(np.float64) for x in (limit.v_max, limit.a_max))
  policy = verify_j0(Path(recipe["j0"]), Path(bc["normalization"]))
  bounds = DetachmentRule.from_config()
  args.out.mkdir(parents=True, exist_ok=False)
  results, labels = {}, {}
  totals = defaultdict(Counter)
  strata = defaultdict(Counter)
  compat = defaultdict(Counter)
  intersections, native_reasons = Counter(), Counter()
  with NativeAccelerationExecutor(executor, cfg, ASSET_URDF) as native:
    for row in manifest["episodes"]:
      ident = row["source_id"]
      actor, teacher, native_events = (
        archive(file_in(capture, row["files"][key]))
        for key in ("student_execution", "teacher_counterfactual", "teacher_ik_events")
      )
      rebuilt, eligible, _ = train_targets(
        actor, teacher, native_events, policy, bounds
      )
      names = ("ik_mask", "action_mask", "reference_valid", "reference_supervise")
      if ident in retained:
        cached = Path(retained[ident]["arrays"])
        index_path = cached / "index.json"
        if digest(index_path) != retained[ident]["array_index_sha256"]:
          raise ValueError("The retained training label manifest has changed")
        index = read(index_path)
        packed = {}
        for name in (*names, "eligible"):
          file = cached / f"{name}.npy"
          if digest(file) != index[file.name]:
            raise ValueError(f"Frozen optimization mask changed for {ident}")
          packed[name] = np.load(file, allow_pickle=False)
          expected = eligible if name == "eligible" else rebuilt[name]
          if not np.array_equal(expected, packed[name]):
            raise ValueError(f"Original QC does not reproduce {name} of {ident}")
        visits, updates = counts[ident]
      else:
        packed = {name: np.zeros_like(rebuilt[name]) for name in names}
        packed["eligible"] = np.zeros_like(eligible)
        visits, updates = (np.zeros(len(eligible), dtype=np.int64) for _ in range(2))
      summary, label, tensors = audit_one(
        actor,
        teacher,
        native_events,
        packed,
        visits,
        updates,
        policy,
        bounds,
        caps,
        native,
      )
      tensors["decision_ns"] = actor["decision_ns"]
      path = args.out / f"{ident}.npz"
      np.savez_compressed(path, **tensors)
      source = train[ident]
      device = source.get(
        "device",
        next(
          (
            part
            for part in Path(source["source"]).parts
            if part.startswith("TEST-") and len(part) == 8
          ),
          "unspecified",
        ),
      )
      tag = "new" if ident >= 100000 else "prior"
      initial = actor["body_state"][0]
      vmax = np.abs(actor["body_state"][:-1, BODY_AXES + AXES]).max(1)
      amax = np.max(np.abs(teacher["teacher_counterfactual_a"]), axis=1)
      results[str(ident)] = summary | {
        "source_sha256": source["source_sha256"],
        "tensor_sha256": digest(path),
        "optimization_episode_retained": ident in retained,
        "origin": tag,
        "device": device,
        "initial_q": initial[AXES].tolist(),
        "initial_v": initial[BODY_AXES + AXES].tolist(),
        "measured_speed_max_axis_p50_p95": np.quantile(vmax, [0.5, 0.95]).tolist(),
        "teacher_request_max_axis_p50_p95": np.quantile(amax, [0.5, 0.95]).tolist(),
        "nominal_repeated_stationary_ticks": int(
          (np.abs(np.diff(actor["body_cmd"][..., 0], axis=0)) < 1e-10).all(1).sum()
        ),
      }
      labels[str(ident)] = label
      for key, value in summary["states"].items():
        totals[key].update(value)
      for key in (tag, f"device/{device}", f"{tag}/{device}"):
        strata[key].update(summary["states"]["all"])
      for key, value in label["compatibility"].items():
        compat[key].update(value)
      intersections.update(label["reason_intersections"])
      native_reasons.update(label["native_rejection_reasons"])
      if len(results) % 10 == 0:
        print(
          f"Verified visit, masks and optimizer exposure {len(results)}/{len(manifest['episodes'])}",
          flush=True,
        )
  if totals["all"]["supervised_unique"] != dagger["totals"]["supervised_ticks"]:
    raise ValueError("Recomputed supervised total does not match frozen QC")
  write_json(
    args.out / "DAGGER_DATA_AUDIT.json",
    {
      "source_manifest_sha256": digest(capture / "manifest.json"),
      "quality_manifest_sha256": digest(dagger_path),
      "original_optimizer_index_sha256": digest(
        prior / "runs/D1/optimization_index.npz"
      ),
      "same_realized_dagger_exposure": ["D1", "D2", "D3", "D4", "D5"],
      "physical_period_ns": 1_000_000,
      "period_ns": TICKS_NS,
      "optimizer_updates": 0,
      "n_collected": len(results),
      "n_retained": len(retained),
      "totals": totals,
      "source_device_strata": strata,
      "episodes": results,
    },
  )
  write_json(
    args.out / "TEACHER_LABEL_COMPATIBILITY.json",
    {
      "clock": "Equal measured and nominal q/v/a across actor and Teacher; Teacher Reference knots at decision t + [-25,-20,-15,-10] ms",
      "n_collected": len(results),
      "optimizer_updates": 0,
      "native_rejection_reasons": native_reasons,
      "inheritance": "Teacher maintains independent analytic IK and spline histories",
      "compatibility": compat,
      "reason_intersections": intersections,
      "episodes": labels,
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--prior", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  audit(parser.parse_args())


if __name__ == "__main__":
  main()
