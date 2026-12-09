"""Supervised module pretraining on audited 200 Hz Teacher data."""

import argparse
import fcntl
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import yaml
from mz2603_collect import REPO
from mz2603_teacher_acceptance import ASSET_URDF, CONFIG

from mjlab.tasks.mz2603_distillation.unified.dataset import (
  effective_bounds,
  fit_normalization,
  load_episode,
)
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, STAT_KEYS
from mjlab.tasks.mz2603_distillation.unified.model import (
  PARAMETER_COUNT,
  REF_NODES,
  UnifiedPolicy,
)
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES
from mjlab.tasks.mz2603_distillation.unified.pretraining import (
  Metrics,
  Pretraining,
  kinematic_increment,
)
from mjlab.tasks.mz2603_distillation.unified.response import (
  CachedResponses,
  calibrate_response,
  evaluate_response,
  gradient_norm,
  response_objectives,
)
from mjlab.tasks.mz2603_distillation.unified.storage import (
  MappedEpisode,
  load_mapped_episode,
  mapped_columns,
)


def sha256(path):
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def load_split(paths, split, storage_root=None):
  episodes = (
    [load_episode(path) for path in paths]
    if storage_root is None
    else [load_mapped_episode(path, storage_root) for path in paths]
  )
  hashes = {ep.source_sha256 for ep in episodes}
  if len(episodes) != len(hashes) or any(ep.split != split for ep in episodes):
    raise ValueError(f"Expected unique {split} source recordings")
  return episodes, hashes


def verified_normalization(
  path, train_eps, train_sources, normalization_train=None, *, excluded_source=None
):
  """Reproduce a supplied statistics file from exact, already loaded Train packs."""
  indexed = list(zip(train_eps, train_sources, strict=True))
  if any(
    ep.split != "train" or ep.source_sha256 != info["source_sha256"]
    for ep, info in indexed
  ):
    raise ValueError("Normalization must be bound to audited optimizer Train packs")
  selected = indexed
  if normalization_train is not None:
    available = {
      info["pack_sha256"]
      for _, info in indexed
      if info["source_sha256"] != excluded_source
    }
    seen = set()
    for candidate in normalization_train:
      checksum = sha256(candidate)
      if checksum not in available:
        raise ValueError(
          f"Normalization anchor is outside the optimizer Train pack hashes: {candidate}"
        )
      if checksum in seen:
        raise ValueError(f"Duplicate normalization anchor Train pack: {candidate}")
      seen.add(checksum)
    selected = [(ep, info) for ep, info in indexed if info["pack_sha256"] in seen]
    if not selected:
      raise ValueError(
        "Normalization anchor must contain at least one optimizer Train pack"
      )
  options = path.read_bytes()
  supplied = json.loads(options)
  bounds = effective_bounds(
    CONFIG / "controller.yaml", CONFIG / "analytic_ik_service_node.yaml", ASSET_URDF
  )
  recomputed = fit_normalization((episode for episode, _ in selected), bounds)
  for key in STAT_KEYS:
    np.testing.assert_allclose(
      supplied[key],
      recomputed[key],
      rtol=1e-6,
      atol=1e-8,
      err_msg=f"Normalization Train sources cannot reproduce {key}",
    )
  return supplied, {
    "normalization_sha256": hashlib.sha256(options).hexdigest(),
    "normalization_fit_scope": "all_train"
    if normalization_train is None
    else "optimizer_train_subset",
    "normalization_train_sources": [dict(info) for _, info in selected],
  }


class Rows:
  """Store complete recordings, track exposure by actual optimizer input."""

  def __init__(self, episodes, stage, storage_root=None):
    columns = ("observation", *Pretraining.INPUTS[stage])
    if storage_root is None:
      self.arrays = {
        k: np.concatenate([ep.arrays[k] for ep in episodes]) for k in columns
      }
    else:
      mapped = [ep for ep in episodes if isinstance(ep, MappedEpisode)]
      if len(mapped) != len(episodes):
        raise ValueError("Disk-backed row storage requires mapped source episodes")
      self.arrays = mapped_columns(mapped, columns, storage_root)
    self.offsets = np.cumsum([0, *(len(ep) for ep in episodes)])
    supervision = Pretraining.SUPERVISION[stage]
    self.row_masks = {}
    for key in supervision:
      mask = self.arrays[key].astype(bool)
      if key == "reference_valid":
        mask &= self.arrays["reference_supervise"][:, None, None]
      self.row_masks[key] = mask
    self.eligible = np.flatnonzero(
      np.stack(
        [mask.reshape(len(mask), -1).any(1) for mask in self.row_masks.values()]
      ).any(0)
    )
    if not len(self.eligible):
      raise ValueError(f"No usable {stage} labels in the split")

  def batch(self, rows, device):
    return {
      k: torch.from_numpy(value[rows]).to(device) for k, value in self.arrays.items()
    }

  def preceding(self, rows):
    lane = np.searchsorted(self.offsets[1:], rows, side="right")
    adjacent = rows > self.offsets[lane]
    return np.where(adjacent, rows - 1, rows), adjacent

  def exposure(self, visits):
    eligible_counts = np.diff(np.searchsorted(self.eligible, self.offsets))
    return {
      "eligible_decisions": int(len(self.eligible)),
      "unique_optimized_decisions": int(np.count_nonzero(visits)),
      "total_optimized_decisions": int(visits.sum()),
      "by_episode": [
        {
          "eligible": int(eligible),
          "unique": int(np.count_nonzero(visits[begin:end])),
          "visits": int(visits[begin:end].sum()),
        }
        for begin, end, eligible in zip(
          self.offsets[:-1], self.offsets[1:], eligible_counts, strict=True
        )
      ],
      "supervised_elements": {
        k: {
          "unique": int(mask[visits > 0].sum()),
          "visits": int((mask.reshape(len(mask), -1).sum(1) * visits).sum()),
        }
        for k, mask in self.row_masks.items()
      },
    }


def weighted(terms, weights):
  return sum(terms[k] * weights[k] for k in terms)


def open_student_reference(root, split, evidence, sources):
  keys = ("source_sha256", "pack_sha256", "decisions")
  if evidence["sources"] != [{key: row[key] for key in keys} for row in sources]:
    raise ValueError(f"Student Reference rows differ from the {split} pack order")
  field_hashes = evidence["replay"]["field_sha256"]
  if set(field_hashes) != {"q", "v", "probability", "episode_offsets"}:
    raise ValueError(f"Incomplete Student Reference cache fingerprints for {split}")
  files = {
    str((root / split / (key + ".npy")).resolve()): checksum
    for key, checksum in field_hashes.items()
  }
  for path, checksum in files.items():
    if sha256(Path(path)) != checksum:
      raise ValueError(f"Student Reference cache hash changed at {path}")
  offsets = np.cumsum([0, *(row["decisions"] for row in sources)])
  np.testing.assert_array_equal(np.load(root / split / "episode_offsets.npy"), offsets)
  values = tuple(
    np.load(root / split / (key + ".npy"), mmap_mode="r", allow_pickle=False)
    for key in ("q", "v", "probability")
  )
  shape = (offsets[-1], REF_NODES, len(JOINT_NAMES))
  if any(x.shape != shape or x.dtype != np.float32 for x in values):
    raise ValueError(f"Malformed Student Reference tensor in {split} cache")
  return values, files


def reference_substitution(values, rows, index, device):
  reference = tuple(torch.from_numpy(field[rows[index]]).to(device) for field in values)
  return index, reference


@torch.inference_mode()
def evaluate(stage, data, weights, batch_size, device, *, student_reference=None):
  scores = Metrics()
  sums = {}
  for rows in np.array_split(
    data.eligible, (len(data.eligible) + batch_size - 1) // batch_size
  ):
    substitute = (
      None
      if student_reference is None
      else reference_substitution(student_reference, rows, slice(None), device)
    )
    terms = stage.losses(
      data.batch(rows, device), scores, substitute_reference=substitute
    )
    for k, v in terms.items():
      sums[k] = sums.get(k, 0.0) + float(v.cpu()) * len(rows)
  means = {k: v / len(data.eligible) for k, v in sums.items()}
  return {
    "teacher_forced_objective": sum(v * weights[k] for k, v in means.items()),
    "losses": means,
    "physical_units": scores.summary(),
  }


def checkpoint_state(
  stage, optimizer, config, exposure, validation, step, source_hashes
):
  return {
    "policy_contract": CONTRACT,
    "joint_names": JOINT_NAMES,
    "policy_state_dict": stage.policy.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "stage": stage.stage,
    "step": step,
    "expanded_config": config,
    "source_hashes": source_hashes,
    "split": {
      "train": config["train_sources"],
      "validation": config["validation_sources"],
    },
    "training_exposure": exposure,
    "validation_e1": validation,
  }


def save_checkpoint(
  path, stage, optimizer, config, exposure, validation, step, source_hashes
):
  torch.save(
    checkpoint_state(
      stage, optimizer, config, exposure, validation, step, source_hashes
    ),
    path,
  )


PENDING_CHECKPOINT = ".validation_pending.pt"
PENDING_VALIDATION = "validation_pending.json"


def atomic_write(path, write):
  with TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as folder:
    temporary = Path(folder) / path.name
    write(temporary)
    temporary.replace(path)


def write_json(path, payload):
  atomic_write(
    path,
    lambda temporary: temporary.write_text(
      json.dumps(payload, indent=2, allow_nan=False) + "\n"
    ),
  )


@contextmanager
def validation_lock(out):
  with (out / ".validation.lock").open("a") as file:
    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    yield


def score_epoch(
  stage, train_rows, validation, response, config, step, epoch, student_reference=None
):
  batch_size, device = config["batch_size"], config["device"]
  report = {
    "step": step,
    "epoch": epoch,
    **evaluate(stage, validation, config["effective_loss_weights"], batch_size, device),
  }
  if response is not None:
    report["held_response"] = evaluate_response(
      stage, train_rows, response, batch_size, device
    )
  if student_reference is not None:
    report["student_reference_e1"] = evaluate(
      stage,
      validation,
      config["effective_loss_weights"],
      batch_size,
      device,
      student_reference=student_reference,
    )
  return report


def publish_epoch(out, state, history, report, *, finished, started):
  step = report["step"]
  path = out / f"checkpoint_{step:07d}.pt"
  atomic_write(
    path, lambda temporary: torch.save(state | {"validation_e1": report}, temporary)
  )
  report = report | {"checkpoint": path.name, "checkpoint_sha256": sha256(path)}
  history = [*history, report]
  write_json(out / "validation.json", history)
  if finished:
    selected = min(history[1:], key=lambda row: row["teacher_forced_objective"])
    write_json(
      out / "result.json",
      {
        "stage": state["stage"],
        "updates": step,
        "selected_pretraining_checkpoint": selected["checkpoint"],
        "selection_scope": "teacher_forced_validation_e1",
        "elapsed_s": perf_counter() - started,
      },
    )
  (out / PENDING_VALIDATION).unlink()
  (out / PENDING_CHECKPOINT).unlink()
  print(json.dumps({"stage": state["stage"], **report}, allow_nan=False), flush=True)
  return history


def retry_validation(out, storage_root):
  with validation_lock(out):
    if (out / "result.json").exists():
      raise ValueError("This run already has a final result")
    pending = json.loads((out / PENDING_VALIDATION).read_text())
    prior_history = pending["prior_validation"]
    history_path = out / "validation.json"
    if history_path.exists():
      previous = json.loads(history_path.read_text())
      if [
        row for row in previous if row["step"] < pending["step"]
      ] != prior_history or any(row["step"] > pending["step"] for row in previous):
        raise ValueError("Pending validation history changed")
    elif pending["epoch"] != 1:
      raise ValueError("Previous validation report is missing")
    for name, digest in pending["files"].items():
      if sha256(out / name) != digest:
        raise ValueError(f"Pending validation evidence changed: {name}")
    state = torch.load(out / PENDING_CHECKPOINT, map_location="cpu", weights_only=True)
    if state["step"] != pending["step"] or state["validation_e1"] is not None:
      raise ValueError("Pending validation checkpoint does not match its receipt")
    for filename, digest in state["source_hashes"].items():
      if sha256(Path(filename)) != digest:
        raise ValueError(f"Pending validation source changed: {filename}")
    config, stage_name = state["expanded_config"], state["stage"]
    device = config["device"]
    if storage_root is None and pending["storage_root"] is not None:
      storage_root = Path(pending["storage_root"])
    torch.set_float32_matmul_precision(config["float32_matmul_precision"])
    eps, _ = load_split(
      [Path(row["pack"]) for row in config["validation_sources"]],
      "validation",
      storage_root,
    )
    validation = Rows(eps, stage_name, storage_root)
    response, train_rows = None, None
    if settings := config["control_response"]:
      sources = config["train_sources"]
      train_eps, _ = load_split(
        [Path(row["pack"]) for row in sources], "train", storage_root
      )
      train_rows = Rows(train_eps, stage_name, storage_root)
      response = CachedResponses(
        Path(settings["cache_manifest"]),
        sources,
        train_eps,
        train_rows.offsets,
        settings["held_source_sha256"],
      )
    params = state["policy_state_dict"]
    policy = UnifiedPolicy(**{key: params[key] for key in STAT_KEYS})
    policy.load_state_dict(params)
    stage = Pretraining(stage_name, policy.to(device), device)
    student_reference = None
    if adaptation := config.get("control_reference_adaptation"):
      student_reference, _ = open_student_reference(
        Path(adaptation["root"]),
        "validation",
        adaptation["splits"]["validation"],
        config["validation_sources"],
      )
    started = perf_counter() - pending["elapsed_s"]
    report = score_epoch(
      stage,
      train_rows,
      validation,
      response,
      config,
      pending["step"],
      pending["epoch"],
      student_reference,
    )
    publish_epoch(
      out,
      state,
      prior_history,
      report,
      finished=pending["finished"],
      started=started,
    )


def train(args):
  cfg = yaml.safe_load(args.config.read_text())
  options = cfg["training"]
  seed = args.seed if args.seed is not None else int(options["seed"])
  torch.manual_seed(seed)
  precision = "highest" if args.response_cache else "high"
  torch.set_float32_matmul_precision(precision)
  rng = np.random.default_rng(seed)
  response_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
  calibration_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
  adaptation_rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
  train_eps, train_hashes = load_split(args.train, "train", args.storage_root)
  val_eps, val_hashes = load_split(args.validation, "validation", args.storage_root)
  if train_hashes & val_hashes:
    raise ValueError("Train and Validation overlap by original recording SHA-256")
  sources = {
    f"{name}_sources": [
      {
        "pack": str(ep.path.resolve()),
        "source_sha256": ep.source_sha256,
        "pack_sha256": sha256(ep.path),
        "decisions": len(ep),
      }
      for ep in episodes
    ]
    for name, episodes in zip(
      ("train", "validation"), (train_eps, val_eps), strict=True
    )
  }
  train_rows = Rows(train_eps, args.stage, args.storage_root)
  validation = Rows(val_eps, args.stage, args.storage_root)
  response = None
  if args.response_cache:
    response = CachedResponses(
      args.response_cache,
      sources["train_sources"],
      train_eps,
      train_rows.offsets,
      args.response_held_source,
    )
    if not args.keep_response_holdout_actions:
      low, high = train_rows.offsets[response.held_episode : response.held_episode + 2]
      eligible = train_rows.eligible
      train_rows.eligible = eligible[(eligible < low) | (eligible >= high)]
      if not len(train_rows.eligible):
        raise ValueError(
          "No action labels remain after reserving a complete Train source"
        )
  normal, normalization_record = verified_normalization(
    args.normalization,
    train_eps,
    sources["train_sources"],
    args.normalization_train,
    excluded_source=response.reserved_source if response is not None else None,
  )
  policy = UnifiedPolicy(**{key: normal[key] for key in STAT_KEYS})
  saved = None
  if args.initial_checkpoint:
    saved = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=True)
    if (
      saved["policy_contract"] != CONTRACT or tuple(saved["joint_names"]) != JOINT_NAMES
    ):
      raise ValueError(
        "Pretraining requires a checkpoint from the frozen Unified Policy"
      )
    state = saved["policy_state_dict"]
    if any(not torch.equal(getattr(policy, key), state[key]) for key in STAT_KEYS):
      raise ValueError(
        "The initialization checkpoint uses different normalization/bounds"
      )
    policy.load_state_dict(state)
  if sum(p.numel() for p in policy.parameters()) != PARAMETER_COUNT:
    raise RuntimeError("Frozen parameter count changed")
  stage = Pretraining(args.stage, policy.to(args.device), args.device)
  lr = (
    args.learning_rate
    if args.learning_rate is not None
    else float(options["learning_rate"])
  )
  clip = float(options["gradient_clip"])
  optimizer = torch.optim.AdamW(
    stage.parameters, lr=lr, weight_decay=options["weight_decay"]
  )
  if args.resume_optimizer:
    if saved is None or saved["stage"] != args.stage:
      raise ValueError("Optimizer continuation requires the same isolated module")
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    for group in optimizer.param_groups:
      group.update(lr=lr, weight_decay=options["weight_decay"])
  weights = cfg["loss"]["base"] | {
    "ref_consistency": float(cfg["loss"]["ref_consistency"])
  }
  adaptation = train_reference = validation_reference = None
  reference_files = {}
  if args.student_reference_cache:
    if args.initial_checkpoint is None:
      raise ValueError("Reference adaptation must originate from a C1 checkpoint")
    root = args.student_reference_cache.resolve()
    evidence_path = root / "manifest.json"
    evidence = json.loads(evidence_path.read_text())
    if evidence[
      "control_reference_contract"
    ] != "unified_student_reference_v1" or evidence[
      "initial_checkpoint_sha256"
    ] != sha256(args.initial_checkpoint):
      raise ValueError("C2 cache must originate from this run's C1 checkpoint")
    train_reference, train_files = open_student_reference(
      root, "train", evidence["splits"]["train"], sources["train_sources"]
    )
    validation_reference, validation_files = open_student_reference(
      root,
      "validation",
      evidence["splits"]["validation"],
      sources["validation_sources"],
    )
    reference_files = (
      {str(evidence_path): sha256(evidence_path)} | train_files | validation_files
    )
    adaptation = evidence | {
      "root": str(root),
      "student_fraction": args.student_reference_fraction,
      "supervision": "same_teacher_state_action_with_only_reference_substituted",
      "response_input_scope": "clean_teacher_reference_only",
      "row_mask_in": "student_reference_indices.npy",
    }
  response_settings = None
  if response is not None:
    response_weights = dict.fromkeys(("response_q", "response_v"), 0.0)
    calibration = None
    if args.response_gradient_ratio:
      response_weights, calibration = calibrate_response(
        stage,
        train_rows,
        response,
        calibration_rng,
        args.device,
        args.response_gradient_ratio,
      )
    weights.update(response_weights)
    response_settings = {
      "cache_manifest": str(args.response_cache.resolve()),
      "cache_manifest_sha256": response.manifest_sha256,
      "cache_files": response.files,
      "response_fitting_enabled": bool(args.response_gradient_ratio),
      "batch_size_requested": args.response_batch_size,
      "response_gradient_ratio_per_mode": args.response_gradient_ratio,
      "weights": response_weights,
      "calibration": calibration,
      "held_source_sha256": response.reserved_source,
      "held_source_scope": (
        "excluded_from_response_optimizer_samples_only"
        if args.keep_response_holdout_actions
        else "excluded_from_action_and_response_optimizer_samples"
      ),
      "normalization_scope": "frozen_all_train_including_held_source"
      if args.normalization_train is None
      else normalization_record["normalization_fit_scope"],
      "held_scoring_scope": "diagnostic_only_never_model_selection",
      "sample_indices_file": "response_training_indices.npz",
    }
  expanded = (
    cfg
    | sources
    | normalization_record
    | {
      "effective_stage": args.stage,
      "seed": seed,
      "batch_size": args.batch_size,
      "epochs": args.epochs,
      "max_updates": args.max_updates,
      "learning_rate": lr,
      "optimizer_resumed": args.resume_optimizer,
      "device": args.device,
      "storage_backend": "memory" if args.storage_root is None else "verified_mmap",
      "float32_matmul_precision": precision,
      "effective_loss_weights": weights,
      "control_response": response_settings,
      "control_reference_adaptation": adaptation,
      "fk_position_scale_m": 0.05,
      "fk_rotation_scale_rad": 0.25,
      "initial_checkpoint_sha256": sha256(args.initial_checkpoint)
      if args.initial_checkpoint
      else None,
    }
  )
  args.out.mkdir(parents=True, exist_ok=False)
  (args.out / "config.yaml").write_text(yaml.safe_dump(expanded, sort_keys=False))
  history = [
    {"step": 0, **evaluate(stage, validation, weights, args.batch_size, args.device)}
  ]
  if response is not None:
    history[0]["held_response"] = evaluate_response(
      stage, train_rows, response, args.batch_size, args.device
    )
  if validation_reference is not None:
    history[0]["student_reference_e1"] = evaluate(
      stage,
      validation,
      weights,
      args.batch_size,
      args.device,
      student_reference=validation_reference,
    )
  exposure = np.zeros(int(train_rows.offsets[-1]), dtype=np.int32)
  selections, step = [], 0
  temporal_weight = None
  total_temporal_elements = 0
  adaptation_selections = []
  adaptation_visits = np.zeros_like(exposure) if adaptation else None
  response_selections = []
  response_exposure = np.zeros(
    len(response.data_rows) if response is not None else 0, dtype=np.int32
  )
  source_hashes = {
    x["pack"]: x["pack_sha256"]
    for x in sources["train_sources"] + sources["validation_sources"]
  }
  source_hashes.update(reference_files)
  if response is not None:
    source_hashes[str(args.response_cache.resolve())] = response.manifest_sha256
    source_hashes.update({item["path"]: item["sha256"] for item in response.files})
  started = perf_counter()
  with (
    validation_lock(args.out),
    (args.out / "training_metrics.jsonl").open("x", buffering=1) as log,
  ):
    for epoch in range(1, args.epochs + 1):
      order = rng.permutation(train_rows.eligible)
      for begin in range(0, len(order), args.batch_size):
        rows = order[begin : begin + args.batch_size]
        batch = train_rows.batch(rows, args.device)
        optimizer.zero_grad(set_to_none=True)
        substitute, reference_rows = None, None
        if train_reference is not None:
          reference_rows = np.zeros(len(rows), dtype=bool)
          count = int(len(rows) * args.student_reference_fraction)
          reference_rows[adaptation_rng.permutation(len(rows))[:count]] = True
          if count:
            substitute = reference_substitution(
              train_reference, rows, reference_rows, args.device
            )
        terms = stage.losses(batch, substitute_reference=substitute)
        response_indices = np.empty(0, dtype=np.int64)
        if response is not None and args.response_gradient_ratio:
          response_indices = response.sample(args.response_batch_size, response_rng)
          response_batch = response.batch(train_rows, response_indices, args.device)
          derivative_terms, _ = response_objectives(stage.policy, response_batch)
          terms.update(derivative_terms)
        total = weighted(terms, weights)
        temporal_elements = 0
        if args.kinematic_temporal_gradient_ratio:
          previous_rows, adjacent = train_rows.preceding(rows)
          previous = train_rows.batch(previous_rows, args.device)
          temporal, temporal_elements = kinematic_increment(
            policy, batch, previous, torch.as_tensor(adjacent, device=args.device)
          )
          if temporal_elements and temporal_weight is None:
            base_norm = gradient_norm(total, stage.parameters)
            temporal_norm = gradient_norm(temporal, stage.parameters)
            if (
              not np.isfinite([base_norm, temporal_norm]).all()
              or min(base_norm, temporal_norm) <= 0
            ):
              raise RuntimeError("Invalid IK increment gradients at calibration")
            temporal_weight = (
              args.kinematic_temporal_gradient_ratio * base_norm / temporal_norm
            )
            expanded["temporal"] = {
              "weight": temporal_weight,
              "gradient_ratio": args.kinematic_temporal_gradient_ratio,
              "base_norm": base_norm,
              "temporal_norm": temporal_norm,
              "normalized_by": "v_max * 5 ms",
            }
            (args.out / "config.yaml").write_text(
              yaml.safe_dump(expanded, sort_keys=False)
            )
          if temporal_weight is not None:
            terms["temporal"] = temporal
            total = total + temporal_weight * temporal
            total_temporal_elements += temporal_elements
        if not bool(torch.isfinite(total)):
          raise RuntimeError(f"Nonfinite loss before optimizer step {step + 1}")
        total.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
          stage.parameters, clip, error_if_nonfinite=True
        )
        with torch.no_grad():
          before = [p.detach().clone() for p in stage.parameters]
          optimizer.step()
          update = sum(
            (p - old).square().sum()
            for p, old in zip(stage.parameters, before, strict=True)
          ).sqrt()
        step += 1
        exposure[rows] += 1
        selections.append(rows.copy())
        if reference_rows is not None and adaptation_visits is not None:
          adaptation_visits[rows[reference_rows]] += 1
          adaptation_selections.append(reference_rows)
        response_record = None
        if response is not None:
          response_selections.append(response_indices)
          response_exposure[response_indices] += 1
          response_record = response.coverage(response_indices)
        log.write(
          json.dumps(
            {
              "step": step,
              "epoch": epoch,
              "rows": len(rows),
              "lr": lr,
              "gradient_norm": float(gradient),
              "parameter_step_norm": float(update),
              "total": float(total.detach()),
              "losses": {k: float(v.detach()) for k, v in terms.items()},
              "supervised_elements": {
                k: int(m[rows].sum()) for k, m in train_rows.row_masks.items()
              },
              "response_samples": response_record,
              "temporal_pair_elements": temporal_elements,
              "student_reference_rows": int(reference_rows.sum())
              if reference_rows is not None
              else 0,
              "student_reference_action_axis_elements": (
                int(train_rows.row_masks["action_mask"][rows[reference_rows]].sum())
                if reference_rows is not None
                else 0
              ),
            },
            allow_nan=False,
          )
          + "\n"
        )
        if args.max_updates is not None and step >= args.max_updates:
          break
      budget = train_rows.exposure(exposure)
      if args.kinematic_temporal_gradient_ratio:
        budget["total_temporal_pair_elements"] = total_temporal_elements
      if adaptation_visits is not None:
        budget["student_reference_supervision"] = train_rows.exposure(adaptation_visits)
        budget["teacher_reference_supervision"] = train_rows.exposure(
          exposure - adaptation_visits
        )
      files = [
        PENDING_CHECKPOINT,
        "config.yaml",
        "training_metrics.jsonl",
        "training_indices.npz",
        "training_exposure.json",
      ]
      if adaptation_visits is not None:
        files.append("student_reference_indices.npy")
        atomic_write(
          args.out / files[-1],
          lambda path: np.save(
            path, np.concatenate(adaptation_selections), allow_pickle=False
          ),
        )
      atomic_write(
        args.out / "training_indices.npz",
        lambda path: np.savez_compressed(
          path,
          rows=np.concatenate(selections),
          batch_offsets=np.cumsum([0, *(len(x) for x in selections)]),
          episode_offsets=train_rows.offsets,
          visits=exposure,
        ),
      )
      if response is not None:
        budget["control_response"] = response.exposure(response_exposure)
        files.append("response_training_indices.npz")
        atomic_write(
          args.out / "response_training_indices.npz",
          lambda path: np.savez_compressed(
            path,
            response_rows=np.concatenate(response_selections),
            response_batch_offsets=np.cumsum(
              [0, *(len(x) for x in response_selections)]
            ),
            response_visits=response_exposure,
            response_episode_rows=response.episode_rows,
            response_cache_rows=response.cache_rows,
            response_data_rows=response.data_rows,
            response_held_rows=response.held,
          ),
        )
      write_json(args.out / "training_exposure.json", budget)
      state = checkpoint_state(
        stage, optimizer, expanded, budget, None, step, source_hashes
      )
      atomic_write(
        args.out / PENDING_CHECKPOINT, lambda path, state=state: torch.save(state, path)
      )
      log.flush()
      finished = epoch == args.epochs or (
        args.max_updates is not None and step >= args.max_updates
      )
      write_json(
        args.out / PENDING_VALIDATION,
        {
          "step": step,
          "epoch": epoch,
          "finished": finished,
          "elapsed_s": perf_counter() - started,
          "prior_validation": history,
          "storage_root": str(args.storage_root.resolve())
          if args.storage_root is not None
          else None,
          "files": {name: sha256(args.out / name) for name in files},
        },
      )
      report = score_epoch(
        stage,
        train_rows,
        validation,
        response,
        expanded,
        step,
        epoch,
        validation_reference,
      )
      history = publish_epoch(
        args.out, state, history, report, finished=finished, started=started
      )
      if finished:
        break


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", choices=tuple(Pretraining.INPUTS))
  parser.add_argument(
    "--storage-root", type=Path, help="Verified disk-backed array cache"
  )
  parser.add_argument("--train", type=Path, nargs="+")
  parser.add_argument("--validation", type=Path, nargs="+")
  parser.add_argument("--normalization", type=Path)
  parser.add_argument(
    "--normalization-train",
    type=Path,
    nargs="+",
    help="Exact optimizer Train packs used for normalization; defaults to all --train packs",
  )
  parser.add_argument("--initial-checkpoint", type=Path)
  parser.add_argument("--resume-optimizer", action="store_true")
  parser.add_argument("--kinematic-temporal-gradient-ratio", default=0.0, type=float)
  parser.add_argument("--student-reference-cache", type=Path)
  parser.add_argument("--student-reference-fraction", default=0.5, type=float)
  parser.add_argument(
    "--config", type=Path, default=REPO / "configs/mz2603_unified_policy.yaml"
  )
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument(
    "--retry-validation",
    action="store_true",
    help="Score the pending epoch in --out without optimizer updates",
  )
  parser.add_argument("--batch-size", type=int, default=1024)
  parser.add_argument("--epochs", type=int)
  parser.add_argument(
    "--max-updates", type=int, help="Limit the nominal optimizer update budget"
  )
  parser.add_argument("--learning-rate", type=float)
  parser.add_argument("--seed", type=int)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument(
    "--response-cache", type=Path, help="Train-only response cache manifest"
  )
  parser.add_argument(
    "--response-gradient-ratio",
    type=float,
    default=0.0,
    help="Positive value enables calibrated q/v response fitting; zero scores only",
  )
  parser.add_argument("--response-batch-size", type=int, default=128)
  parser.add_argument(
    "--response-held-source",
    help="SHA-256 of the Train source reserved for held scoring",
  )
  parser.add_argument(
    "--keep-response-holdout-actions",
    action="store_true",
    help="Hold out perturbation labels while retaining the source's ordinary action rows",
  )
  args = parser.parse_args()
  training_inputs = (
    args.stage,
    args.train,
    args.validation,
    args.normalization,
    args.epochs,
  )
  if args.retry_validation:
    if any(value is not None for value in training_inputs):
      parser.error("Retry uses the saved stage, packs, normalization and epoch")
    retry_validation(args.out, args.storage_root)
    return
  if any(value is None for value in training_inputs):
    parser.error(
      "Training requires --stage, --train, --validation, --normalization and --epochs"
    )
  if args.epochs < 1 or args.batch_size < 1:
    parser.error("Positive epoch and batch counts are required")
  if args.max_updates is not None and args.max_updates < 1:
    parser.error("Require a positive update budget")
  if not np.isfinite(args.kinematic_temporal_gradient_ratio) or (
    args.kinematic_temporal_gradient_ratio < 0
    or args.kinematic_temporal_gradient_ratio
    and args.stage != "kinematic"
  ):
    parser.error("IK increment supervision requires Kinematic and a finite ratio >= 0")
  if args.resume_optimizer and not args.initial_checkpoint:
    parser.error("Optimizer continuation requires --initial-checkpoint")
  if args.student_reference_cache and (
    args.stage != "control"
    or not args.initial_checkpoint
    or not (0 <= args.student_reference_fraction <= 1)
  ):
    parser.error(
      "Reference adaptation requires a Control checkpoint and fraction in [0, 1]"
    )
  if not np.isfinite(args.response_gradient_ratio) or args.response_gradient_ratio < 0:
    parser.error("Response gradient ratio must be finite and nonnegative")
  if args.response_batch_size < 2:
    parser.error("Response batch size must cover both q and v")
  if args.response_cache and args.stage != "control":
    parser.error("Response cache is only supported in Control pretraining")
  if not args.response_cache and (
    args.response_gradient_ratio
    or args.response_held_source
    or args.keep_response_holdout_actions
  ):
    parser.error("Response gradient ratio and held source require --response-cache")
  train(args)


if __name__ == "__main__":
  main()
