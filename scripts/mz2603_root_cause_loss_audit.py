"""Measure frozen R8 residuals and normalized Action-loss sensitivity on actual Train histories."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from mz2603_root_cause_training import R8_SHA256, STAGE, STUDY, digest, read, write
from mz2603_root_cause_training_audit import correction_masks

from mjlab.tasks.mz2603_distillation.commands import AXES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule

WEIGHTS = [
  "eligible",
  "selected_lineage_unique",
  "selected_lineage_exposures",
  "actual_action_objective_weight",
]
CATEGORIES = [
  "all",
  "normal_tick",
  "correction_tick",
  "correction_axis",
  "large_teacher_axis",
  "nominal_actual_pos_discrepancy",
  "large_reference_pos_discrepancy",
  "near_lower",
  "near_upper",
  "hold_lower",
  "hold_upper",
  "ref_inward_lower",
  "ref_inward_upper",
  "release_lower",
  "release_upper",
  "huber_linear",
  "huber_quadratic",
]
FIELDS = [
  "mass",
  "teacher_sq",
  "pred_sq",
  "product",
  "raw_error_sq",
  "abs_r",
  "huber",
  "quadratic",
  "abs_huber_grad_r",
  "abs_square_grad_r",
  "abs_huber_grad_a",
  "abs_square_grad_a",
  "linear",
  "toward_target_magnitude_bias",
  "direction_count",
  "direction_matches",
  "qgap_sq",
  "vgap_sq",
  "ref_count",
  "ref_qgap_sq",
  "ref_vgap_sq",
]
BINS = {
  "abs_teacher_action": [0, 0.5, 1, 2, 4, 8, 15, 25, 40, 60],
  "abs_normalized_error": [0, 0.25, 0.5, 1, 2, 4, 8, 16, 32],
  "abs_nominal_actual_position": [0, 0.005, 0.01, 0.025, 0.05, 0.10, 0.20, 0.5, 1],
  "abs_reference_nominal_position": [0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1],
  "abs_reference_nominal_velocity": [0, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 4],
}


def state_masks(
  valid, correct, high, qgap, ref_q, ref_valid, thresholds, boundary, linear
):
  near, hold, inward, release = boundary
  tick = correct.any(-1)[:, None]
  groups = (
    True,
    ~tick,
    tick,
    correct,
    high,
    np.abs(qgap) >= thresholds["q_gap"],
    ref_valid & (np.abs(ref_q) >= thresholds["ref_q_gap"]),
    near == -1,
    near == 1,
    hold == -1,
    hold == 1,
    inward == -1,
    inward == 1,
    release == -1,
    release == 1,
    linear,
    ~linear,
  )
  return np.stack([valid & m for m in groups], axis=-1)


def one_window(
  row, study, thresholds, scale, exposures, coefficient_folder="objective_coefficients"
):
  rid = f"{row['id']:04}"
  n = row["end"] - row["start"]
  f = np.load(study / "train_features" / f"{rid}.npz")
  a = f["a"]
  valid = f["valid"] & np.isfinite(a)
  a = np.where(valid, a, 0.0)
  pred = np.load(study / "r8_raw_action" / f"{rid}.npy")
  assert pred.shape == a.shape
  high, correct = correction_masks(f, thresholds)
  qgap = f["q_gap"]
  vgap = f["v_gap"]
  ref_q = f["ref_q_gap"]
  ref_v = f["ref_v_gap"]
  ref_valid = np.isfinite(ref_q) & np.isfinite(ref_v)
  ref_q = np.where(ref_valid, ref_q, 0.0)
  ref_v = np.where(ref_valid, ref_v, 0.0)
  err = pred - a
  r = err / scale
  ar = np.abs(r)
  linear = ar > 1
  h = np.where(linear, ar - 0.5, 0.5 * r * r)
  hg = np.minimum(ar, 1.0)
  direction = (np.abs(a) > 1e-3) & (np.abs(pred) > 1e-3)
  one = np.ones_like(r)
  tick = correct.any(-1)[:, None]
  near, hold, inward, release = [
    f[k] for k in ("near", "hold", "ref_inward", "release")
  ]
  f.close()
  masks = state_masks(
    valid,
    correct,
    high,
    qgap,
    ref_q,
    ref_valid,
    thresholds,
    (near, hold, inward, release),
    linear,
  )
  features = np.stack(
    [
      one,
      a * a,
      pred * pred,
      pred * a,
      err * err,
      ar,
      h,
      0.5 * r * r,
      hg,
      ar,
      hg / scale,
      ar / scale,
      linear,
      err * np.sign(a),
      direction,
      direction & (pred * a > 0),
      qgap * qgap,
      vgap * vgap,
      ref_valid,
      ref_q * ref_q,
      ref_v * ref_v,
    ],
    axis=-1,
  ).astype(np.float64, copy=False)
  coefficients = np.load(study / coefficient_folder / f"{rid}.npz")["weight"]
  weights = [one, exposures[:, None] > 0, exposures[:, None], coefficients]
  totals = np.empty((len(weights), len(CATEGORIES), 16, len(FIELDS)), dtype=np.float64)
  hists = {k: np.zeros((len(weights), 16, len(v)), float) for k, v in BINS.items()}
  by_bin = [
    np.digitize(np.abs(x), edges[1:])
    for x, edges in zip((a, r, qgap, ref_q, ref_v), BINS.values(), strict=True)
  ]
  for wi, wt in enumerate(weights):
    actual = valid * wt
    weighted_masks = (
      (masks * wt[..., None]).transpose(1, 2, 0).astype(np.float64, copy=False)
    )
    # Independent small BLAS reductions per joint avoid a dense time×axis×category×metric tensor.
    totals[wi] = np.matmul(
      np.ascontiguousarray(weighted_masks),
      np.ascontiguousarray(features.transpose(1, 0, 2)),
    ).transpose(1, 0, 2)
    for name, ids in zip(BINS, by_bin, strict=True):
      w = actual * ref_valid if "reference" in name else actual
      index = ids + len(BINS[name]) * np.arange(16)[None, :]
      hists[name][wi] = np.bincount(
        index.ravel(), weights=w.ravel(), minlength=16 * len(BINS[name])
      ).reshape(16, -1)
  trace = [
    np.ones(n, bool),
    tick[:, 0],
    high.any(-1),
    (near != 0).any(-1),
    (hold != 0).any(-1),
    (inward != 0).any(-1),
    (release != 0).any(-1),
  ]
  tick_counts = np.array(
    [[w[m].sum() for m in trace] for w in (np.ones(n, int), exposures > 0, exposures)]
  )
  return row["origin"], totals, hists, tick_counts


def summary(values):
  x = dict(zip(FIELDS, map(float, values), strict=True))
  c = x["mass"]
  rc = x["ref_count"]
  if c <= 0:
    return {"mass": 0}
  return {
    "mass": c,
    "teacher_rms": (x["teacher_sq"] / c) ** 0.5,
    "prediction_rms": (x["pred_sq"] / c) ** 0.5,
    "action_rmse": (x["raw_error_sq"] / c) ** 0.5,
    "normalized_mae": x["abs_r"] / c,
    "linear_fraction": x["linear"] / c,
    "radial_bias": x["toward_target_magnitude_bias"] / c,
    "projection_gain": x["product"] / x["teacher_sq"] if x["teacher_sq"] else None,
    "direction_agreement": x["direction_matches"] / x["direction_count"]
    if x["direction_count"]
    else None,
    "huber_loss_mass": x["huber"],
    "half_squared_loss_mass": x["quadratic"],
    "abs_huber_grad_r_mass": x["abs_huber_grad_r"],
    "abs_squared_grad_r_mass": x["abs_square_grad_r"],
    "abs_huber_grad_a_mass": x["abs_huber_grad_a"],
    "abs_squared_grad_a_mass": x["abs_square_grad_a"],
    "q_nominal_actual_rmse": (x["qgap_sq"] / c) ** 0.5,
    "v_nominal_actual_rmse": (x["vgap_sq"] / c) ** 0.5,
    "ref_available_mass": rc,
    "ref_nominal_q_rmse": (x["ref_qgap_sq"] / rc) ** 0.5 if rc else None,
    "ref_nominal_v_rmse": (x["ref_vgap_sq"] / rc) ** 0.5 if rc else None,
  }


def report(study, workers, pilot, full_lineage=False):
  catalog = read(study / "catalog.json")
  data = catalog
  if pilot:
    rng = np.random.default_rng(5270925)
    data = []
    for origin in ["bc", *map(str, range(1, 9))]:
      subset = [r for r in catalog if r["origin"] == origin]
      data.extend(subset[i] for i in rng.permutation(len(subset))[:24])
  counts = study / "lineage_exposure.npz"
  thresholds = {
    k: np.array(v, dtype="f4")
    for k, v in read(study / "correction_thresholds.json")["thresholds"].items()
  }
  p = STAGE / "training/round8/latest.pt"
  assert digest(p) == R8_SHA256
  scale = torch.load(p, map_location="cpu", weights_only=True)["model"][
    "normalizer.a_scale"
  ].numpy()
  total = {}
  hist = {}
  tick_counts = {}
  s = study / "loss_parts"
  s.mkdir(exist_ok=True)

  def part(row):
    fname = s / f"{row['id']:04}.npz"
    pred = study / "r8_raw_action" / f"{row['id']:04}.npy"
    if not pred.exists():
      raise FileNotFoundError(pred)
    if not fname.exists():
      with np.load(counts) as exp:
        origin, stats, h, ct = one_window(
          row, study, thresholds, scale, exp[str(row["id"])]
        )
      tmp = fname.with_suffix(".tmp")
      with tmp.open("wb") as fd:
        np.savez_compressed(fd, total=stats, ticks=ct, **h)
      tmp.replace(fname)
    with np.load(fname) as fd:
      return row["origin"], fd["total"], {k: fd[k] for k in BINS}, fd["ticks"]

  # Write per-window results as soon as their recurrent predictions are ready.
  pending = data.copy()
  with ThreadPoolExecutor(workers) as pool:
    while pending:
      ready = [
        r
        for r in pending
        if (study / "r8_raw_action" / f"{r['id']:04}.npy").exists()
        and (study / "objective_coefficients" / f"{r['id']:04}.npz").exists()
      ]
      ready_ids = {r["id"] for r in ready}
      pending = [r for r in pending if r["id"] not in ready_ids]
      if not ready:
        time.sleep(5)
        continue
      for origin, stats, h, ct in pool.map(part, ready):
        if origin not in total:
          total[origin] = stats.copy()
          hist[origin] = h
          tick_counts[origin] = ct.copy()
        else:
          total[origin] += stats
          tick_counts[origin] += ct
          for name in BINS:
            hist[origin][name] += h[name]
  if full_lineage:
    if pilot:
      raise ValueError("Full lineage includes all formal BC windows")

    # The two full pure-BC epochs selected before the Group B mixed fit add
    # exposures and objective mass, but do not create distinct new Train rows.
    def bc_increment(row):
      return one_window(
        row,
        study,
        thresholds,
        scale,
        np.full(row["end"], 2, dtype=np.int16),
        coefficient_folder="earlier_bc_coefficients",
      )

    with ThreadPoolExecutor(workers) as pool:
      for _, stats, h, ct in pool.map(
        bc_increment, (r for r in data if r["origin"] == "bc")
      ):
        total["bc"][2:] += stats[2:]
        for name in BINS:
          hist["bc"][name][2:] += h[name][2:]
        tick_counts["bc"][2] += ct[2]
  origins = list(total)
  total["all_dagger"] = sum(total[k] for k in origins if k != "bc")
  total["overall"] = sum(total[k] for k in origins)
  hist["overall"] = {key: sum(hist[k][key] for k in origins) for key in BINS}
  tick_counts["overall"] = sum(tick_counts.values())
  result = {
    "checkpoint_sha256": R8_SHA256,
    "scope": "predeclared 24 whole windows per origin"
    if pilot
    else "exhaustive all 4025 accepted training windows",
    "n_episodes": len(data),
    "action_scales": scale.tolist(),
    "joint_names": list(JOINT_NAMES),
    "weights": WEIGHTS,
    "categories": CATEGORIES,
    "tick_count_categories": [
      "eligible",
      "any_corrective_axis",
      "any_high_teacher_axis",
      "any_near",
      "any_hold",
      "any_reference_inward_at_boundary",
      "any_measured_release",
    ],
    "tick_counts": [
      {"origin": k, "unweighted_unique_exposure": v.tolist()}
      for k, v in tick_counts.items()
    ],
    "by_origin": {},
    "by_joint_by_state": {},
    "distributions": {},
    "correction_rule_sha256": digest(study / "correction_thresholds.json"),
    "lineage_definition": "The Group B mixed fit and the selected R2,R3,R5,R6,R7,R8 ancestor fits; rows with invalid axis labels ignored. Explicit per-update objective coefficients reconstruct the represented-axis average in the native loss. Absolute gradients are direct output derivatives at the frozen R8 model, not optimizer parameter-gradient shares.",
  }
  if full_lineage:
    result["earlier_ancestry"] = read(study / "earlier_bc_ancestry.json")
    result["lineage_definition"] = (
      "Includes both selected formal Stage 1a pure-BC epochs, Group B mixed fit, and R2,R3,R5,R6,R7,R8. The prior pilot on separate physical traces is reported separately. Objective rows use original per-update normalizations; direct derivative mass is evaluated at frozen R8."
    )
  for origin, t in total.items():
    result["by_origin"][origin] = {
      weight: {cat: summary(t[w, c].sum(0)) for c, cat in enumerate(CATEGORIES)}
      for w, weight in enumerate(WEIGHTS)
    }
  for wi in (0, 2, 3):
    result["by_joint_by_state"][WEIGHTS[wi]] = {
      cat: [summary(x) for x in total["overall"][wi, ci]]
      for ci, cat in enumerate(CATEGORIES)
    }
  for k, bins in BINS.items():
    result["distributions"][k] = {
      "inclusive_lower_edges": bins,
      "by_weight_and_joint": {
        weight: hist["overall"][k][w].tolist() for w, weight in enumerate(WEIGHTS)
      },
    }
  output = study / (
    "loss_audit_pilot.json"
    if pilot
    else "loss_audit_full_lineage.json"
    if full_lineage
    else "loss_audit.json"
  )
  write(output, result)
  print(
    output,
    result["by_origin"]["overall"]["actual_action_objective_weight"]["all"],
    flush=True,
  )


def clipping_by_state(study):
  """Count label occurrences inside total-loss optimizer updates that clipped globally."""
  catalogue = read(study / "catalog.json")
  thresholds = {
    k: np.array(v, dtype="f4")
    for k, v in read(study / "correction_thresholds.json")["thresholds"].items()
  }
  model = STAGE / "training/round8/latest.pt"
  assert digest(model) == R8_SHA256
  scale = torch.load(model, map_location="cpu", weights_only=True)["model"][
    "normalizer.a_scale"
  ].numpy()
  counts = {
    origin: np.zeros((2, len(CATEGORIES), len(JOINT_NAMES)), dtype=np.int64)
    for origin in {row["origin"] for row in catalogue}
  }
  with (
    np.load(study / "lineage_exposure.npz") as exposure,
    np.load(study / "lineage_clipped_exposure.npz") as clipped,
    np.load(study / "earlier_bc_clipped_exposure.npz") as early,
  ):
    for row in catalogue:
      key = str(row["id"])
      name = f"{row['id']:04}"
      all_count = exposure[key].astype(np.int32)
      clip_count = clipped[key].astype(np.int32)
      if row["origin"] == "bc":
        all_count += 2
        clip_count += early[key]
      assert np.all((0 <= clip_count) & (clip_count <= all_count))
      action_path = study / "r8_raw_action" / (name + ".npy")
      while not action_path.exists():
        time.sleep(3)
      pred = np.load(action_path)
      with np.load(study / "train_features" / (name + ".npz")) as f:
        high, correct = correction_masks(f, thresholds)
        ref_q = f["ref_q_gap"]
        valid = f["valid"] & np.isfinite(f["a"])
        masks = state_masks(
          valid,
          correct,
          high,
          f["q_gap"],
          ref_q,
          np.isfinite(ref_q) & np.isfinite(f["ref_v_gap"]),
          thresholds,
          [f[k] for k in ("near", "hold", "ref_inward", "release")],
          np.abs((pred - f["a"]) / scale) > 1,
        )
      for output, weights in zip(
        counts[row["origin"]], [all_count, clip_count], strict=True
      ):
        output += np.einsum("t,tac->ca", weights, masks, dtype=np.int64)
  counts["overall"] = np.sum(list(counts.values()), axis=0)
  mixed = read(study / "gradient_history_mixed.json")["rounds"]
  earlier = read(study / "gradient_history_formal_bc.json")
  expected = sum(x["updates"] for x in mixed) + earlier["formal"]["updates"]
  triggered = (
    sum(y["clipped_updates"] for x in mixed for y in x["gradient_clip"].values())
    + earlier["formal"]["clipped_updates"]
  )
  assert expected == 8660
  output = {
    "checkpoint_sha256": R8_SHA256,
    "meaning": "Clip threshold applied to one global parameter-gradient norm over action plus all auxiliary losses. Conditional per-axis rates below count historical label appearances within those optimizer updates. A participating axis did not necessarily cause clipping. Hard/Huber states are measured on frozen R8 residuals.",
    "formal_optimizer_updates": expected,
    "globally_clipped_updates": triggered,
    "formal_update_clip_fraction": triggered / expected,
    "by_formal_stage": {"stage1a": earlier["formal"], "mixed": mixed},
    "old_pilot_separate": earlier["pilot_outside_formal_dataset"],
    "joint_names": list(JOINT_NAMES),
    "by_origin": {},
  }
  for origin, (all_count, clip_count) in counts.items():
    output["by_origin"][origin] = {
      category: {
        "valid_label_exposures": all_labels.tolist(),
        "exposures_in_global_clip": clipped_labels.tolist(),
        "fraction_by_joint": [
          int(c) / int(v) if v else None
          for c, v in zip(clipped_labels, all_labels, strict=True)
        ],
        "all_joints_fraction": int(clipped_labels.sum()) / int(all_labels.sum())
        if all_labels.sum()
        else None,
      }
      for category, all_labels, clipped_labels in zip(
        CATEGORIES, all_count, clip_count, strict=True
      )
    }
  write(study / "gradient_clipping_by_state.json", output)


SEVERITY_STATES = (
  "large_nominal_position_gap_0p15",
  "predecision_outward_at_limit",
  "predecision_severe_confirmed",
  "poststep_severe_confirmed",
  "last_500ms_before_poststep_severe_onset",
  "first_500ms_after_poststep_severe_end",
)


def severity_states(row, rule):
  """Classify native physical severity before slicing to the accepted Student suffix."""
  masks = [[], [], []]
  for p in sorted(Path(row["path"]).glob("trace_*.npz")):
    with np.load(p, allow_pickle=False) as data:
      q, v = data["position_start"], data["velocity_start"]
      actual = data["body_state"][:, AXES]
      command = data["body_cmd"]
      masks[0].append(np.abs(q - actual) > 0.15)
      masks[1].append(rule.axis_mask(q, v, actual))
      masks[2].append(
        rule.axis_mask(
          command[:, :, 0], command[:, :, 1], data["body_state_next"][:, AXES]
        )
      )
  gap, raw, after = map(np.concatenate, masks)
  confirmed = rule.sustained(after)
  before = np.zeros_like(confirmed)
  released = np.zeros_like(confirmed)
  for j in range(len(JOINT_NAMES)):
    starts = np.flatnonzero(confirmed[:, j] & ~np.r_[False, confirmed[:-1, j]])
    ends = np.flatnonzero(~confirmed[:, j] & np.r_[False, confirmed[:-1, j]])
    for tick in starts:
      before[max(0, tick - 100) : tick, j] = True
    for tick in ends:
      released[tick : tick + 100, j] = True
  before &= ~confirmed
  released &= ~confirmed
  return tuple(
    m[row["start"] : row["end"]]
    for m in (gap, raw, rule.sustained(raw), confirmed, before, released)
  )


def severe_exposure(study, workers, *, fit=False):
  """Measure learned high-error states, including accepted pre-truncation prefixes."""
  rows = read(study / "catalog.json")
  rule = DetachmentRule.from_config()
  thresholds = {
    k: np.asarray(v, dtype="f4")
    for k, v in read(study / "correction_thresholds.json")["thresholds"].items()
  }
  with np.load(study / "lineage_exposure.npz") as file:
    appearances = {row["id"]: file[str(row["id"])] for row in rows}
  names = SEVERITY_STATES
  if fit:
    model = STAGE / "training/round8/latest.pt"
    assert digest(model) == R8_SHA256
    scale = torch.load(model, map_location="cpu", weights_only=True)["model"][
      "normalizer.a_scale"
    ].numpy()
  scores = (
    "mass",
    "teacher_sq",
    "proposal_sq",
    "product",
    "error_sq",
    "linear",
    "huber",
    "square",
    "huber_grad",
    "square_grad",
  )
  fit_weights = (
    "eligible_rows",
    "optimizer_label_exposures",
    "actual_action_objective_weight",
  )
  weights = ["eligible_rows", "optimizer_unique_rows", "optimizer_label_exposures"]
  fields = [
    "ticks_any_axis",
    "valid_affected_axis_labels",
    "affected_corrective_axis_labels",
  ]

  def one(row):
    visit = appearances[row["id"]].copy()
    if row["origin"] == "bc":
      visit += 2
    tc = np.zeros((len(names), len(weights), len(fields)), np.int64)
    joints = np.zeros((len(names), len(weights), len(JOINT_NAMES)), np.int64)
    with np.load(study / "train_features" / f"{row['id']:04}.npz") as f:
      valid = f["valid"]
      _, hard = correction_masks(f, thresholds)
      measured = np.where(valid, f["a"], 0.0) if fit else None
    totals = np.zeros((len(names), len(fit_weights), 16, len(scores)))
    if fit:
      assert measured is not None
      key = f"{row['id']:04}"
      proposal = np.load(study / "r8_raw_action" / f"{key}.npy")
      with np.load(study / "objective_coefficients" / f"{key}.npz") as coeff:
        objective = coeff["weight"]
      if row["origin"] == "bc":
        with np.load(study / "earlier_bc_coefficients" / f"{key}.npz") as before_bc:
          objective += before_bc["weight"]
      error = proposal - measured
      r = abs(error / scale)
      values = np.stack(
        (
          np.ones_like(error),
          measured**2,
          proposal**2,
          measured * proposal,
          error**2,
          r > 1,
          np.where(r > 1, r - 0.5, 0.5 * r * r),
          0.5 * r * r,
          np.minimum(r, 1),
          r,
        ),
        axis=-1,
      )
    for i, mask in enumerate(severity_states(row, rule)):
      eligible = mask & valid
      for k, w in enumerate((np.ones(len(visit), np.int16), visit > 0, visit)):
        tc[i, k] = [
          np.dot(w.astype(np.int64), m)
          for m in (mask.any(1), eligible.sum(1), (mask & hard).sum(1))
        ]
        joints[i, k] = np.einsum("t,ta->a", w, eligible, dtype=np.int64)
      if fit and eligible.any():
        for k, weight in enumerate((1.0, visit[:, None], objective)):
          w = (eligible * weight).astype(np.float64)
          totals[i, k] = np.einsum("ta,taf->af", w, values, dtype=np.float64)
    return row["origin"], tc, joints, totals

  counts, axis, fit_totals = {}, {}, {}
  with ThreadPoolExecutor(workers) as pool:
    for origin, tc, joints, totals in pool.map(one, rows):
      if origin not in counts:
        counts[origin] = np.zeros_like(tc)
        axis[origin] = np.zeros_like(joints)
        fit_totals[origin] = np.zeros_like(totals)
      counts[origin] += tc
      axis[origin] += joints
      fit_totals[origin] += totals
  for target in (counts, axis, fit_totals):
    target["all_dagger"] = sum(v for k, v in target.items() if k != "bc")
    target["overall"] = target["all_dagger"] + target["bc"]
  if fit:

    def metrics(values):
      mass, teacher, pred, prod, err, lin, hub, square, grad, square_grad = map(
        float, values
      )
      if mass == 0:
        return {"mass": 0.0}
      return {
        "mass": mass,
        "teacher_rms": (teacher / mass) ** 0.5,
        "proposal_rms": (pred / mass) ** 0.5,
        "projection_gain": prod / teacher if teacher else None,
        "action_rmse": (err / mass) ** 0.5,
        "linear_fraction": lin / mass,
        "huber_loss_mass": hub,
        "half_square_loss_mass": square,
        "abs_grad_huber_r_mass": grad,
        "abs_grad_square_r_mass": square_grad,
      }

    result = {
      "checkpoint_sha256": R8_SHA256,
      "weights": fit_weights,
      "joint_names": list(JOINT_NAMES),
      "by_origin": {
        k: {
          n: {w: metrics(fit_totals[k][i, j].sum(0)) for j, w in enumerate(fit_weights)}
          for i, n in enumerate(names)
        }
        for k in fit_totals
      },
      "per_axis_accepted_training_objective": {
        name: [metrics(x) for x in fit_totals["overall"][i, 2]]
        for i, name in enumerate(names)
      },
    }
    write(study / "severe_action_fit.json", result)
    return
  write(
    study / "severe_training_exposure.json",
    {
      "checkpoint_sha256": R8_SHA256,
      "windows": len(rows),
      "categories": names,
      "weights": weights,
      "columns": fields,
      "joint_names": list(JOINT_NAMES),
      "states": "Predecision confirmed uses causal position_start/velocity_start/actual measured feed at row t. Poststep confirmed uses actual accepted command and its subsequent measured feedback. Both use the unchanged physical native DetachmentRule with complete warmup history. Before/after windows cover only observed accepted rows inside the same trajectory; no invented data beyond truncation. Pre-onset strata are retrospective analysis and were not fed into training.",
      "by_origin": {
        k: {
          n: {
            w: dict(zip(fields, map(int, counts[k][i, j]), strict=True))
            | {"affected_valid_labels_by_joint": axis[k][i, j].tolist()}
            for j, w in enumerate(weights)
          }
          for i, n in enumerate(names)
        }
        for k in counts
      },
    },
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--study", type=Path, default=STUDY)
  p.add_argument("--workers", type=int, default=3)
  p.add_argument("--pilot", action="store_true")
  p.add_argument("--full-lineage", action="store_true")
  p.add_argument("--clip-audit", action="store_true")
  p.add_argument("--severe-exposure", action="store_true")
  p.add_argument("--severe-fit", action="store_true")
  a = p.parse_args()
  if a.severe_fit:
    severe_exposure(a.study, a.workers, fit=True)
  elif a.severe_exposure:
    severe_exposure(a.study, a.workers)
  elif a.clip_audit:
    clipping_by_state(a.study)
  else:
    report(a.study, a.workers, a.pilot, a.full_lineage)
