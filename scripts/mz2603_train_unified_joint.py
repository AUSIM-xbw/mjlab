"""Train joint supervised BC over complete, causally replayed recordings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_measure_unified_history import prepare
from mz2603_retrain_unified_kinematic import source_records
from mz2603_teacher_acceptance import ASSET_URDF, CONFIG
from mz2603_train_unified_policy import (
  PENDING_CHECKPOINT,
  PENDING_VALIDATION,
  Rows,
  atomic_write,
  checkpoint_state,
  load_split,
  sha256,
  validation_lock,
  weighted,
  write_json,
)

from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dataset import (
  effective_bounds,
  fit_normalization,
)
from mjlab.tasks.mz2603_distillation.unified.export import STAT_KEYS, load_policy
from mjlab.tasks.mz2603_distillation.unified.joint import (
  NominalState,
  joint_chunk,
  joint_objectives,
)
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES as S
from mjlab.tasks.mz2603_distillation.unified.observation import N
from mjlab.tasks.mz2603_distillation.unified.pretraining import (
  Metrics,
  control_objectives,
)
from mjlab.tasks.mz2603_distillation.unified.response import (
  CachedResponses,
  calibrate_response,
  evaluate_response,
  gradient_norm,
  response_objectives,
)
from mjlab.tasks.mz2603_distillation.unified.rollout_objectives import (
  ROLLOUT_HORIZONS,
  TeacherRolloutLabels,
  rollout_objectives,
)
from mjlab.tasks.mz2603_distillation.unified.student_history import CausalHistory

LABELS = (
  "ik_elbow",
  "elbow_mask",
  "reference_q",
  "reference_v",
  "reference_valid",
  "reference_supervise",
  "action",
  "action_mask",
)
FORCED_HOLD = ("target_jump", "all_hands_missing", "malformed_target")
MODULES = ("kinematic", "reference", "control")


def prepare_group(episodes, arm_angle, device, rollout_labels=None):
  batch = prepare(episodes, arm_angle, device)
  ticks = batch["active"].shape[1]
  for key in (*LABELS, "guard_reason"):
    rows = [
      ep.arrays[key][np.minimum(np.arange(ticks), len(ep) - 1)] for ep in episodes
    ]
    data = np.stack(rows)
    if key == "guard_reason":
      key, data = "forced_hold", np.isin(data, FORCED_HOLD)
    batch[key] = torch.from_numpy(data).to(device)
  batch["now_ns"] = batch.pop("decision_ns")
  if rollout_labels is not None:
    labels = [rollout_labels.for_episode(ep) for ep in episodes]
    for key in labels[0]:
      rows = [
        data[key][np.minimum(np.arange(ticks), len(data[key]) - 1)] for data in labels
      ]
      batch[key] = torch.from_numpy(np.stack(rows)).to(device)
  # A training segment starts at the first measured tick of each recording.
  obs = batch["observation"][:, 0]
  state = CausalHistory.reset(
    obs[:, S["state_q"]].reshape(-1, 4, N)[:, -1], batch["measured_elbow"][:, 0]
  )
  return batch, state


def exposure(batch):
  active = batch["active"]
  ref = active & batch["reference_supervise"]
  supervised = active & (
    batch["action_mask"].any(-1)
    | batch["ik_mask"].any(-1)
    | batch["elbow_mask"].any(-1)
    | ref
  )
  return {
    "decisions": int(active.sum()),
    "directly_supervised_decisions": int(supervised.sum()),
    "history_context_decisions": int((active & ~supervised).sum()),
    "action_elements": int((batch["action_mask"] & active[..., None]).sum()),
    "kinematic_elements": int((batch["ik_mask"] & active[..., None]).sum()),
    "elbow_elements": int((batch["elbow_mask"] & active[..., None]).sum()),
    "valid_reference_elements": int(
      (batch["reference_valid"] & ref[..., None, None]).sum()
    ),
    "reference_validity_elements": int(ref.sum()) * 4 * N,
  }


def batches(episodes, indexes, args, arm_angle, rollout_labels=None):
  for i in range(0, len(indexes), args.episode_batch):
    group = indexes[i : i + args.episode_batch]
    data, state = prepare_group(
      [episodes[q] for q in group], arm_angle, args.device, rollout_labels
    )
    yield group, data, state


def split_chunks(batch, window):
  for start in range(0, batch["active"].shape[1], window):
    yield start, {key: array[:, start : start + window] for key, array in batch.items()}


def matched_fit_indices(path, train_sources):
  plan = json.loads(path.read_text())
  keys = ("source_sha256", "pack_sha256", "decisions")
  if plan["full_train"] != [{key: row[key] for key in keys} for row in train_sources]:
    raise ValueError("Joint fit plan must bind the full ordered Train cohort")
  included = set(plan["optimizer_source_sha256"])
  indices = np.flatnonzero([row["source_sha256"] in included for row in train_sources])
  if len(indices) != len(included) or not len(indices):
    raise ValueError("Joint fit plan contains unknown or empty Train membership")
  return indices


def tensor_group_norm(values):
  norms = [value.detach().norm() for value in values if value is not None]
  return float(torch.stack(norms).norm()) if norms else 0.0


def objective_gradients(terms, modules, parameters):
  output = {}
  for loss, term in terms.items():
    if not term.requires_grad:
      continue
    gradients = dict(
      zip(
        map(id, parameters),
        torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True),
        strict=True,
      )
    )
    output[loss] = {
      name: tensor_group_norm(gradients.get(id(p)) for p in group)
      for name, group in modules.items()
    }
  return output


class RolloutWeights:
  """Set each active auxiliary family's weight using its first usable Train batch."""

  def __init__(self, ratios):
    self.ratios = ratios
    self.calibrated = {}

  def combine(self, base, terms, counts, parameters, step):
    groups = {
      "rollout": tuple(
        f"rollout_{axis}_{horizon}"
        for horizon in ROLLOUT_HORIZONS
        if counts[f"rollout_windows_{horizon}"]
        for axis in ("q", "v")
      ),
      "command_fk": ("command_fk_position", "command_fk_rotation")
      if counts["command_fk_receipts"]
      else (),
      "delay_aware": ("delay_aware_position", "delay_aware_rotation")
      if counts["delay_aware_hands"]
      else (),
    }
    combined = base
    for family, keys in groups.items():
      if not keys or not self.ratios[family]:
        continue
      objective = torch.stack([terms[key] for key in keys]).mean()
      if family not in self.calibrated:
        base_norm = gradient_norm(base, parameters)
        auxiliary_norm = gradient_norm(objective, parameters)
        if not np.isfinite([base_norm, auxiliary_norm]).all():
          raise RuntimeError("Nonfinite rollout calibration gradients")
        if min(base_norm, auxiliary_norm) <= 0:
          continue
        self.calibrated[family] = {
          "step": step,
          "base_norm": base_norm,
          "auxiliary_norm": auxiliary_norm,
          "weight": self.ratios[family] * base_norm / auxiliary_norm,
          "requested_gradient_ratio": self.ratios[family],
        }
      combined = combined + self.calibrated[family]["weight"] * objective
    return combined


class JointResponses:
  """Retain Control derivatives on the audited Train receipts in both paired arms."""

  def __init__(self, args, policy, train, sources, seed):
    self.policy, self.device = policy, args.device
    self.ratio, self.batch_size = args.response_gradient_ratio, args.response_batch_size
    self.rows = Rows(train, "control", storage_root=args.storage_root)
    self.cache = CachedResponses(
      args.response_cache,
      sources,
      train,
      self.rows.offsets,
      args.response_held_source,
    )
    held = self.cache.held_episode
    self.optimizer_episodes = np.arange(len(train))
    if not args.keep_response_holdout_actions:
      self.optimizer_episodes = self.optimizer_episodes[self.optimizer_episodes != held]
      low, high = self.rows.offsets[held : held + 2]
      eligible = self.rows.eligible
      self.rows.eligible = eligible[(eligible < low) | (eligible >= high)]
    if not len(self.rows.eligible):
      raise ValueError("No action labels remain after reserving the response holdout")

    # Calibrate against supervised same-state Control gradients without freezing
    # Kinematic/Reference or depending on the primary BPTT model trajectory.
    self.stage = argparse.Namespace(
      policy=policy,
      parameters=list(policy.control.parameters()),
      losses=lambda batch: control_objectives(policy, batch),
    )
    self.rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    self.weights = dict.fromkeys(("response_q", "response_v"), 0.0)
    calibration = None
    if self.ratio:
      calibration_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
      self.weights, calibration = calibrate_response(
        self.stage,
        self.rows,
        self.cache,
        calibration_rng,
        self.device,
        self.ratio,
      )
    self.config = {
      "cache_manifest": str(args.response_cache.resolve()),
      "cache_manifest_sha256": self.cache.manifest_sha256,
      "cache_files": self.cache.files,
      "response_fitting_enabled": bool(self.ratio),
      "target_gradient_ratio_per_mode": self.ratio,
      "batch_size_requested": self.batch_size,
      "weights": self.weights,
      "calibration": calibration,
      "calibration_reference": "same_state_action_gradient_control_only",
      "held_source_sha256": self.cache.reserved_source,
      "held_source_scope": (
        "excluded_from_response_optimization_only"
        if args.keep_response_holdout_actions
        else "excluded_from_primary_and_response_optimization"
      ),
      "normalization_scope": "frozen_all_train_including_held_source",
      "response_decision_clock": "source_relative_integer_nanoseconds",
      "sample_indices_file": "response_training_indices.npz",
    }
    self.visits = np.zeros(len(self.cache.data_rows), dtype=np.int64)
    self.optimized_visits = np.zeros_like(self.visits)
    self.batches = []
    relative_clock = np.concatenate([ep.arrays["decision_ns"] for ep in train])
    self.decision_ns = relative_clock[self.cache.data_rows]

  def add(self, objective):
    indices = self.cache.sample(self.batch_size, self.rng)
    batch = self.cache.batch(self.rows, indices, self.device)
    with torch.set_grad_enabled(bool(self.ratio)):
      terms, _ = response_objectives(self.policy, batch)
    if not all(bool(torch.isfinite(term)) for term in terms.values()):
      raise RuntimeError("Nonfinite Control Response supervision")
    self.visits[indices] += 1
    self.batches.append(indices)
    if self.ratio:
      objective = objective + weighted(terms, self.weights)
    return objective, terms, indices

  def record_update(self, indices):
    scored = self.cache.coverage(indices)
    if self.ratio:
      self.optimized_visits[indices] += 1
    return {
      "scored": scored,
      "optimized": scored if self.ratio else dict.fromkeys(scored, 0),
    }

  def held_metrics(self, batch_size):
    return evaluate_response(self.stage, self.rows, self.cache, batch_size, self.device)

  def exposure(self):
    return self.cache.exposure(self.optimized_visits) | {
      "unique_scored": self.cache.coverage(np.flatnonzero(self.visits)),
      "scored_samples": self.cache.coverage(
        np.repeat(np.arange(len(self.visits)), self.visits)
      ),
    }

  def save_indices(self, out):
    indices = np.concatenate(self.batches)
    offsets = np.cumsum([0, *(len(batch) for batch in self.batches)])
    schedule = hashlib.sha256(self.cache.manifest_sha256.encode())
    for array in (
      offsets,
      self.cache.episode_rows[indices],
      self.cache.cache_rows[indices],
      self.decision_ns[indices],
    ):
      schedule.update(np.asarray(array, dtype="<i8").tobytes())
    atomic_write(
      out / "response_training_indices.npz",
      lambda path: np.savez_compressed(
        path,
        response_rows=indices,
        response_batch_offsets=offsets,
        response_scored_visits=self.visits,
        response_optimized_visits=self.optimized_visits,
        response_episode_rows=self.cache.episode_rows,
        response_cache_rows=self.cache.cache_rows,
        response_data_rows=self.cache.data_rows,
        response_decision_ns=self.decision_ns,
        response_joint_columns=self.cache.arrays["column"],
        response_held_rows=self.cache.held,
      ),
    )
    return schedule.hexdigest()


@torch.no_grad()
def validate(policy, episodes, args, arm_angle):
  metrics = Metrics()
  admitted = 0
  for _, group, state in batches(episodes, np.arange(len(episodes)), args, arm_angle):
    for _, chunk in split_chunks(group, args.bptt):
      out, state, _, accepts, _, _ = joint_chunk(policy, chunk, state)
      active = chunk["active"][..., None]
      metrics.add("ik_rad", out.ik_position - chunk["ik_q"], chunk["ik_mask"] & active)
      valid = (
        chunk["reference_valid"]
        & (active & chunk["reference_supervise"][..., None])[..., None]
      )
      metrics.add("ref_q_rad", out.reference_position - chunk["reference_q"], valid)
      metrics.add("ref_v_rad_s", out.reference_velocity - chunk["reference_v"], valid)
      metrics.add(
        "action_rad_s2",
        out.acceleration - chunk["action"],
        chunk["action_mask"] & active,
      )
      admitted += int(accepts.sum())
  return {
    "kind": "recorded_feedback_and_nominal_receipts_student_ik_e1",
    "student_admitted": admitted,
    "physical_units": metrics.summary(),
  }


def publish_validation(out, state, scores, history, response_history):
  checkpoint = out / f"checkpoint_{state['step']:07d}.pt"
  atomic_write(
    checkpoint, lambda path: torch.save(state | {"validation_e1": scores}, path)
  )
  if "held_response" in scores:
    response_history.append(
      {key: scores[key] for key in ("step", "epoch", "held_response")}
    )
    write_json(out / "held_response.json", response_history)
  report = scores | {
    "checkpoint": checkpoint.name,
    "checkpoint_sha256": sha256(checkpoint),
  }
  history.append(report)
  write_json(out / "validation_e1.json", history)
  print(json.dumps(report, allow_nan=False), flush=True)


def remove_pending(out):
  (out / PENDING_VALIDATION).unlink()
  (out / PENDING_CHECKPOINT).unlink()


def save_pending_validation(out, state, epoch, history, response_history, storage_root):
  atomic_write(out / PENDING_CHECKPOINT, lambda path: torch.save(state, path))
  files = [
    PENDING_CHECKPOINT,
    "config.yaml",
    "training_metrics.jsonl",
    "training_indices.json",
    "training_exposure.json",
  ]
  if state["expanded_config"].get("control_response"):
    files.append("response_training_indices.npz")
  write_json(
    out / PENDING_VALIDATION,
    {
      "step": state["step"],
      "epoch": epoch,
      "prior_validation": history,
      "prior_response": response_history,
      "storage_root": str(storage_root.resolve()) if storage_root else None,
      "files": {name: sha256(out / name) for name in files},
    },
  )


def retry_validation(out, storage_root):
  with validation_lock(out):
    pending = json.loads((out / PENDING_VALIDATION).read_text())
    for filename, checksum in pending["files"].items():
      if sha256(out / filename) != checksum:
        raise ValueError(f"Pending Joint evidence changed: {filename}")
    state = torch.load(out / PENDING_CHECKPOINT, map_location="cpu", weights_only=True)
    config = state["expanded_config"]
    if (
      state["stage"] not in ("joint_bc", "joint_rollout")
      or state["step"] != pending["step"]
      or state["validation_e1"] is not None
      or config["epochs"] != pending["epoch"]
    ):
      raise ValueError("Pending Joint checkpoint does not match its final epoch")
    history = pending["prior_validation"]
    path = out / "validation_e1.json"
    written = json.loads(path.read_text()) if path.exists() else []
    if written != history:
      name = f"checkpoint_{state['step']:07d}.pt"
      if (
        len(written) != len(history) + 1
        or written[:-1] != history
        or written[-1]["step"] != state["step"]
        or written[-1]["checkpoint"] != name
        or written[-1]["checkpoint_sha256"] != sha256(out / name)
      ):
        raise ValueError("Pending Joint validation history changed")
      remove_pending(out)
      return
    for filename, checksum in state["source_hashes"].items():
      if sha256(Path(filename)) != checksum:
        raise ValueError(f"Pending Joint validation input changed: {filename}")
    if storage_root is None and pending["storage_root"] is not None:
      storage_root = Path(pending["storage_root"])
    device = config["device"]
    torch.set_float32_matmul_precision(config["float32_matmul_precision"])
    validation, _ = load_split(
      [Path(row["pack"]) for row in config["validation_sources"]],
      "validation",
      storage_root,
    )
    policy = load_policy(out / PENDING_CHECKPOINT, device, test_only=False)
    with MeasuredArmAngles(
      Path(config["arm_angle_library"]), CONFIG / "analytic_ik_service_node.yaml"
    ) as angle:
      scores = validate(policy, validation, argparse.Namespace(**config), angle)
    scores.update(step=state["step"], epoch=pending["epoch"])
    if settings := config.get("control_response"):
      sources = config["train_sources"]
      train, _ = load_split(
        [Path(row["pack"]) for row in sources], "train", storage_root
      )
      rows = Rows(train, "control", storage_root=storage_root)
      cache = CachedResponses(
        Path(settings["cache_manifest"]),
        sources,
        train,
        rows.offsets,
        settings["held_source_sha256"],
      )
      scores["held_response"] = evaluate_response(
        argparse.Namespace(policy=policy),
        rows,
        cache,
        settings["batch_size_requested"],
        device,
      )
    publish_validation(out, state, scores, history, pending["prior_response"])
    remove_pending(out)


def fit(args, train, validation, arm_angle):
  prior = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  source_hashes = {ep.source_sha256 for ep in train}
  if {x["source_sha256"] for x in prior["split"]["train"]} != source_hashes:
    raise ValueError(
      "Joint BC initialization and Train sources must share frozen normalization"
    )
  policy = load_policy(args.checkpoint, args.device)
  reference_digest = None
  if args.reference_checkpoint:
    reference_prior = torch.load(
      args.reference_checkpoint, map_location="cpu", weights_only=True
    )
    reference = load_policy(args.reference_checkpoint, args.device)
    if (
      reference_prior["stage"] != "reference"
      or {x["source_sha256"] for x in reference_prior["split"]["train"]}
      != source_hashes
      or any(
        not torch.equal(getattr(policy, key), getattr(reference, key))
        for key in STAT_KEYS
      )
      or any(
        not torch.equal(weight, reference.kinematic.state_dict()[key])
        for key, weight in policy.kinematic.state_dict().items()
      )
    ):
      raise ValueError(
        "Reference override must share the frozen normalization, Train sources and Kinematic weights"
      )
    policy.reference.load_state_dict(reference.reference.state_dict())
    reference_digest = sha256(args.reference_checkpoint)
  for name in MODULES:
    # Frozen parameters leave input gradients available for earlier modules.
    getattr(policy, name).requires_grad_(name in args.train_modules)
  labels = (
    TeacherRolloutLabels(args.rollout_pack_manifest)
    if args.rollout_pack_manifest
    else None
  )
  stage = argparse.Namespace(
    stage="joint_rollout" if labels else "joint_bc", policy=policy
  )
  executor = (
    DifferentiableExecutor(CONFIG / "controller.yaml").to(args.device)
    if labels
    else None
  )
  fk = HandKinematics().to(args.device)
  cfg = yaml.safe_load(args.config.read_text())
  train_sources, validation_sources = source_records(train), source_records(validation)
  config = {
    **cfg,
    "train_sources": train_sources,
    "validation_sources": validation_sources,
    "bptt": args.bptt,
    "kinematic_bptt": args.kinematic_bptt,
    "episode_batch": args.episode_batch,
    "nominal_context": "carried_student_receipts"
    if labels
    else "recorded_teacher_receipts_same_state_bc",
    "epochs": args.epochs,
    "device": args.device,
    "storage_backend": "memory" if args.storage_root is None else "verified_mmap",
    "float32_matmul_precision": torch.get_float32_matmul_precision(),
    "initial_checkpoint_sha256": sha256(args.checkpoint),
    "reference_override_sha256": reference_digest,
    "arm_angle_library": str(args.arm_angle_library.resolve()),
    "arm_angle_library_sha256": sha256(args.arm_angle_library),
  }
  fingerprints = {
    x["pack"]: x["pack_sha256"] for x in train_sources + validation_sources
  }
  for path in (
    args.checkpoint,
    args.reference_checkpoint,
    args.arm_angle_library,
    args.rollout_pack_manifest,
    args.fit_plan,
    CONFIG / "analytic_ik_service_node.yaml",
    CONFIG / "controller.yaml",
  ):
    if path is not None:
      fingerprints[str(path.resolve())] = sha256(path)
  training = cfg["training"]
  weights = cfg["loss"]["base"] | {"ref_consistency": cfg["loss"]["ref_consistency"]}
  response = None
  optimizer_episodes = np.arange(len(train))
  if args.fit_plan:
    optimizer_episodes = matched_fit_indices(args.fit_plan, train_sources)
    config["fit_plan_sha256"] = sha256(args.fit_plan)
  if args.response_cache:
    bounds = effective_bounds(
      CONFIG / "controller.yaml",
      CONFIG / "analytic_ik_service_node.yaml",
      ASSET_URDF,
    )
    normal = fit_normalization(train, bounds)
    for key in STAT_KEYS:
      np.testing.assert_allclose(
        getattr(policy, key).detach().cpu().numpy(),
        normal[key],
        rtol=1e-6,
        atol=1e-8,
        err_msg=f"Full Train cannot reproduce checkpoint normalization for {key}",
      )
    response = JointResponses(args, policy, train, train_sources, training["seed"])
    optimizer_episodes = np.intersect1d(optimizer_episodes, response.optimizer_episodes)
    config["control_response"] = response.config
    config["normalization_train_sources"] = [dict(record) for record in train_sources]
    fingerprints[str(args.response_cache.resolve())] = response.cache.manifest_sha256
    fingerprints.update({item["path"]: item["sha256"] for item in response.cache.files})
  modules = {name: list(getattr(policy, name).parameters()) for name in MODULES}
  active_modules = {
    name: group for name, group in modules.items() if name in args.train_modules
  }
  lr_scales = {
    "kinematic": args.kinematic_lr_scale,
    "reference": args.reference_lr_scale,
    "control": args.control_lr_scale,
  }
  learning_rates = {
    name: training["learning_rate"] * lr_scales[name] if name in active_modules else 0.0
    for name in modules
  }
  if not len(optimizer_episodes):
    raise ValueError("No eligible Train sources for this Joint arm")
  config["optimizer_train_sources"] = [
    dict(train_sources[i]) for i in optimizer_episodes
  ]
  config["train_modules"] = list(active_modules)
  config["gradient_audit_period_updates"] = args.gradient_audit_period
  config["learning_rate_by_module"] = learning_rates
  rollout_weights = RolloutWeights(
    {
      "rollout": cfg["loss"]["rollout_total"],
      "command_fk": args.command_fk_gradient_ratio,
      "delay_aware": args.delay_aware_gradient_ratio,
    }
  )
  if labels:
    config["rollout"] = {
      "manifest_sha256": labels.manifest_sha256,
      "horizons": ROLLOUT_HORIZONS,
      "objective_gradient_ratios": rollout_weights.ratios,
      "horizon_schedule": "first_tick_of_each_contiguous_bptt_chunk",
    }
  parameters = [parameter for group in active_modules.values() for parameter in group]
  starting_weights = {
    name: [p.detach().clone() for p in group] for name, group in modules.items()
  }
  optimizer = torch.optim.AdamW(
    [
      {"params": group, "lr": learning_rates[name]}
      for name, group in active_modules.items()
    ],
    weight_decay=training["weight_decay"],
  )
  rng = np.random.default_rng(training["seed"])
  args.out.mkdir(parents=True, exist_ok=False)
  (args.out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
  optimizer_chunks, epochs = [], []
  response_history = []
  if response is not None:
    policy.eval()
    response_history.append(
      {"step": 0, "held_response": response.held_metrics(args.response_batch_size)}
    )
  counts = {
    name: 0
    for name in (
      "decisions",
      "directly_supervised_decisions",
      "history_context_decisions",
      "action_elements",
      "kinematic_elements",
      "elbow_elements",
      "valid_reference_elements",
      "reference_validity_elements",
    )
  }
  visits = [np.zeros(len(episode), dtype=np.int32) for episode in train]
  with (
    validation_lock(args.out),
    (args.out / "training_metrics.jsonl").open("x", buffering=1) as log,
  ):
    for epoch in range(1, args.epochs + 1):
      policy.train()
      for group, batch, state in batches(
        train, rng.permutation(optimizer_episodes), args, arm_angle, labels
      ):
        nominal = None
        if executor is not None:
          q = state.state.q[:, -1]
          nominal = NominalState(q, torch.zeros_like(q), torch.zeros_like(q))
        for start, chunk in split_chunks(batch, args.bptt):
          optimizer.zero_grad(set_to_none=True)
          out, state, nominal, accepts, _, receipts = joint_chunk(
            policy,
            chunk,
            state,
            executor=executor,
            nominal=nominal,
            kinematic_bptt=args.kinematic_bptt,
          )
          masses = exposure(chunk)
          state = state.detach()
          if nominal is not None:
            nominal = nominal.detach()
          if not masses["directly_supervised_decisions"]:
            continue
          terms = joint_objectives(policy, fk, out, chunk)
          objective = weighted(terms, weights)
          rollout_counts = {}
          if receipts is not None:
            auxiliary, rollout_counts = rollout_objectives(policy, fk, receipts, chunk)
            objective = rollout_weights.combine(
              objective,
              auxiliary,
              rollout_counts,
              parameters,
              len(optimizer_chunks) + 1,
            )
            terms.update(auxiliary)
          response_indices = None
          if response is not None:
            objective, response_terms, response_indices = response.add(objective)
            terms.update(response_terms)
          if not bool(torch.isfinite(objective)):
            raise RuntimeError("Nonfinite joint objective")
          gradient_audit = None
          if (
            args.gradient_audit_period
            and len(optimizer_chunks) % args.gradient_audit_period == 0
          ):
            gradient_audit = objective_gradients(terms, modules, parameters)
          objective.backward()
          module_gradients = {
            name: tensor_group_norm(p.grad for p in group)
            for name, group in modules.items()
          }
          grad = torch.nn.utils.clip_grad_norm_(
            parameters, training["gradient_clip"], error_if_nonfinite=True
          )
          with torch.no_grad():
            old_parameters = {
              name: [p.detach().clone() for p in group]
              for name, group in modules.items()
            }
            optimizer.step()
            module_updates = {
              name: torch.stack(
                [
                  (p - old).norm()
                  for p, old in zip(group, old_parameters[name], strict=True)
                ]
              ).norm()
              for name, group in modules.items()
            }
            update = torch.stack(list(module_updates.values())).norm()
          response_samples = (
            response.record_update(response_indices)
            if response is not None and response_indices is not None
            else None
          )
          for key, value in masses.items():
            counts[key] += value
          for key, value in rollout_counts.items():
            counts[key] = counts.get(key, 0) + value
          windows = [
            [int(index), start, min(start + args.bptt, len(train[index]))]
            for index in group
            if start < len(train[index])
          ]
          for index, first, last in windows:
            visits[index][first:last] += 1
          optimizer_chunks.append(windows)
          log.write(
            json.dumps(
              {
                "epoch": epoch,
                "step": len(optimizer_chunks),
                "source_windows": windows,
                "supervised": masses,
                "rollout_labels": rollout_counts,
                "response_samples": response_samples,
                "student_admits": int(accepts.sum()),
                "gradient_norm": float(grad),
                "parameter_step_norm": float(update),
                "gradient_norm_by_module": {
                  name: float(value) for name, value in module_gradients.items()
                },
                "gradient_norm_by_objective_and_module": gradient_audit,
                "parameter_step_norm_by_module": {
                  name: float(value) for name, value in module_updates.items()
                },
                "learning_rate_by_module": learning_rates,
                "total": float(objective.detach()),
                "losses": {
                  name: float(value.detach()) for name, value in terms.items()
                },
              },
              allow_nan=False,
            )
            + "\n"
          )
      if labels:
        config["rollout_calibration"] = rollout_weights.calibrated
        atomic_write(
          args.out / "config.yaml",
          lambda path: path.write_text(yaml.safe_dump(config, sort_keys=False)),
        )
      actual_exposure = {
        "total": counts,
        "sources": [
          {
            "source_sha256": ep.source_sha256,
            "unique_optimizer_context_decisions": int(np.count_nonzero(seen)),
            "total_optimizer_context_decisions": int(seen.sum()),
          }
          for ep, seen in zip(train, visits, strict=True)
        ],
      }
      with torch.no_grad():
        parameter_changes = {
          name: {
            "initial_norm": tensor_group_norm(starting_weights[name]),
            "change_norm": tensor_group_norm(
              p - old for p, old in zip(group, starting_weights[name], strict=True)
            ),
          }
          for name, group in modules.items()
        }
        if any(
          parameter_changes[name]["change_norm"]
          for name in modules
          if name not in active_modules
        ):
          raise RuntimeError("Frozen Joint module parameters changed")
        actual_exposure["parameters"] = parameter_changes
      if response is not None:
        actual_exposure["control_response"] = response.exposure()
      finished = epoch == args.epochs
      if finished:
        indices_path = args.out / "training_indices.json"
        atomic_write(
          indices_path,
          lambda path: path.write_text(json.dumps(optimizer_chunks) + "\n"),
        )
        if response is not None:
          decisions = hashlib.sha256(
            json.dumps(
              [[item["pack_sha256"] for item in train_sources], optimizer_chunks],
              separators=(",", ":"),
            ).encode()
          ).hexdigest()
          actual_exposure["paired_schedule"] = {
            "primary_source_windows_sha256": decisions,
            "primary_indices_file_sha256": sha256(indices_path),
            "response_sampled_decisions_sha256": response.save_indices(args.out),
          }
        write_json(args.out / "training_exposure.json", actual_exposure)
      state_dict = checkpoint_state(
        stage,
        optimizer,
        config,
        actual_exposure,
        None,
        len(optimizer_chunks),
        fingerprints,
      )
      if finished:
        log.flush()
        save_pending_validation(
          args.out, state_dict, epoch, epochs, response_history, args.storage_root
        )
      policy.eval()
      scores = validate(policy, validation, args, arm_angle)
      scores.update(step=state_dict["step"], epoch=epoch)
      if response is not None:
        scores["held_response"] = response.held_metrics(args.response_batch_size)
      publish_validation(args.out, state_dict, scores, epochs, response_history)
      if finished:
        remove_pending(args.out)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--storage-root", type=Path, help="Verified disk-backed array cache")
  p.add_argument("--train", nargs="+", type=Path)
  p.add_argument("--validation", nargs="+", type=Path)
  p.add_argument("--checkpoint", type=Path)
  p.add_argument(
    "--reference-checkpoint",
    type=Path,
    help="Use a paired Reference-only checkpoint with the same Kinematic state.",
  )
  p.add_argument("--arm-angle-library", type=Path)
  p.add_argument(
    "--config", type=Path, default=Path("configs/mz2603_unified_policy.yaml")
  )
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--epochs", type=int)
  p.add_argument(
    "--retry-validation",
    action="store_true",
    help="Score a saved final epoch in --out without optimizer updates",
  )
  p.add_argument("--bptt", type=int, default=64)
  p.add_argument(
    "--kinematic-bptt",
    type=int,
    default=4,
    help="Truncate the IK-history gradient, carrying its values across boundaries.",
  )
  p.add_argument("--episode-batch", type=int, default=8)
  p.add_argument("--train-modules", nargs="+", choices=MODULES, default=MODULES)
  p.add_argument("--fit-plan", type=Path)
  p.add_argument("--gradient-audit-period", type=int, default=0)
  p.add_argument("--kinematic-lr-scale", type=float, default=1.0)
  p.add_argument("--reference-lr-scale", type=float, default=1.0)
  p.add_argument("--control-lr-scale", type=float, default=1.0)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--rollout-pack-manifest", type=Path)
  p.add_argument("--command-fk-gradient-ratio", type=float, default=0.10)
  p.add_argument("--delay-aware-gradient-ratio", type=float, default=0.05)
  p.add_argument("--response-cache", type=Path, help="Audited Train response manifest")
  p.add_argument(
    "--response-gradient-ratio",
    type=float,
    default=0.0,
    help="Control gradient ratio per q/v mode. Zero enables paired scoring only.",
  )
  p.add_argument("--response-batch-size", type=int, default=128)
  p.add_argument(
    "--response-held-source", help="SHA-256 of a complete Train source to reserve"
  )
  p.add_argument(
    "--keep-response-holdout-actions",
    action="store_true",
    help="Reserve the held source's perturbations while retaining its primary labels",
  )
  args = p.parse_args()
  required = (
    args.train,
    args.validation,
    args.checkpoint,
    args.arm_angle_library,
    args.epochs,
  )
  if args.retry_validation:
    if any(value is not None for value in required):
      p.error(
        "Retry validation uses the original training configuration saved in --out"
      )
    retry_validation(args.out, args.storage_root)
    return
  if any(value is None for value in required):
    p.error(
      "Training requires --train, --validation, --checkpoint, --arm-angle-library and --epochs"
    )
  if min(args.epochs, args.bptt, args.kinematic_bptt, args.episode_batch) < 1:
    p.error("Positive epoch, BPTT and batch sizes are required")
  lr_scales = (args.kinematic_lr_scale, args.reference_lr_scale, args.control_lr_scale)
  if not np.isfinite(lr_scales).all() or min(lr_scales) <= 0:
    p.error("All module learning rate scales must be finite and positive")
  if (
    len(args.train_modules) != len(set(args.train_modules))
    or args.gradient_audit_period < 0
  ):
    p.error("Specify distinct trainable modules and a nonnegative audit period")
  if args.rollout_pack_manifest and args.bptt < max(ROLLOUT_HORIZONS):
    p.error("Rollout chunks must support all four frozen horizons")
  ratios = (args.command_fk_gradient_ratio, args.delay_aware_gradient_ratio)
  if not np.isfinite(ratios).all() or min(ratios) < 0:
    p.error("Rollout gradient ratios must be finite and non-negative")
  if not np.isfinite(args.response_gradient_ratio) or args.response_gradient_ratio < 0:
    p.error("Response gradient ratio must be finite and nonnegative")
  if args.response_gradient_ratio and "control" not in args.train_modules:
    p.error("Control Response fitting requires trainable Control parameters")
  if args.response_gradient_ratio and args.fit_plan:
    p.error("A scoped Joint fit supports response scoring with zero response gradient")
  if args.response_batch_size < 2:
    p.error("Response batch size must cover both q and v")
  if not args.response_cache and (
    args.response_gradient_ratio
    or args.response_held_source
    or args.keep_response_holdout_actions
  ):
    p.error("Response gradient ratio and held source require --response-cache")
  train, train_hashes = load_split(args.train, "train", args.storage_root)
  validation, val_hashes = load_split(args.validation, "validation", args.storage_root)
  if train_hashes & val_hashes:
    raise ValueError("Train and Validation recordings overlap")
  torch.set_float32_matmul_precision("highest" if args.response_cache else "high")
  with MeasuredArmAngles(
    args.arm_angle_library, CONFIG / "analytic_ik_service_node.yaml"
  ) as angle:
    fit(args, train, validation, angle)


if __name__ == "__main__":
  main()
