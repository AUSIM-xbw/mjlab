"""Audit D6 without updates, or run the sole explicitly authorized manual job."""

import argparse
import fcntl
import hashlib
import json
import os
import signal
from collections import Counter
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
import yaml
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import check_file
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_joint_dagger import (
  record_history,
  restore_history,
  retain_log_prefix,
  torch_save,
)
from mz2603_train_unified_policy import atomic_write

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.corrected_training import (
  dagger_terms,
  fixed_observation_forward,
  gradient_norm,
  ik_limit_loss,
  losses,
  parameter_groups,
  protect,
)
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, load_policy
from mjlab.tasks.mz2603_distillation.unified.ik_constraints import (
  ExecutionMechanism,
)
from mjlab.tasks.mz2603_distillation.unified.joint import joint_chunk
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_data import (
  SequenceStore,
  reset_new_lanes,
)
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, SLICES
from mjlab.tasks.mz2603_distillation.unified.storage import MappedArrays

GROUP = "D6-Corrected-Joint-DAgger"
ITERATIVE_CONTRACT = "mz2603-iterative-dagger-v1"
DAGGER_COLUMNS = (
  "observation",
  "action",
  "action_mask",
  "ik_q",
  "ik_mask",
  "ik_elbow",
  "elbow_mask",
  "reference_q",
  "reference_v",
  "reference_valid",
  "validity_mask",
)


def weight_fingerprint(policy):
  hashed = hashlib.sha256()
  for name, value in policy.state_dict().items():
    hashed.update(name.encode())
    hashed.update(value.detach().cpu().contiguous().numpy().tobytes())
  return hashed.hexdigest()


class Study:
  def __init__(self, path, device):
    self.root, self.recipe, self.device = path.parent, read(path), device
    self.settings = self.recipe["settings"]
    iterative = self.recipe.get("study_contract") == ITERATIVE_CONTRACT
    expected = (
      (("checkpoint_period", 32),)
      if iterative
      else (("group", GROUP), ("updates", 256), ("checkpoint_period", 64))
    )
    if (
      any(
        self.settings[key] != expected
        for key, expected in (
          *expected,
          ("bc_bptt", 64),
          ("kinematic_bptt", 4),
        )
      )
      or iterative
      and (
        self.settings["updates"] not in (32, 64, 96, 128, 160, 192)
        or not (
          self.settings["group"].startswith("DAGR-")
          or (
            self.settings["group"] == "D7-NoIKGate-Joint"
            and self.settings["updates"] == 128
            and self.recipe["mechanism"] == "R3-NoIKGate"
          )
        )
        or self.recipe["optimizer_initialization"] != "fresh_adamw_per_round"
      )
    ):
      raise ValueError("Unexpected D6 recipe or budget")
    for key in (
      "capture",
      "parent_selection",
      "profiles",
      "config",
      "bc_manifest",
      "normalization",
    ):
      check_file(Path(self.recipe[key]), self.recipe[key + "_sha256"])
    ckpt = self.recipe["checkpoint"]
    self.checkpoint = check_file(Path(ckpt["path"]), ckpt["sha256"])
    self.policy = load_policy(self.checkpoint, device, test_only=False).train()
    mechanism = ExecutionMechanism.load(
      Path(self.recipe["profiles"]), self.recipe["mechanism"]
    )
    self.projection = mechanism.event_rule(DetachmentRule.from_config())
    if (
      self.projection is None
      or not mechanism.stopping_constraints
      or mechanism.raw_history != (self.settings["group"] == "D7-NoIKGate-Joint")
    ):
      raise ValueError("Unexpected execution mechanism for the training group")
    self.fk = HandKinematics().to(device)
    self.modules = parameter_groups(self.policy)
    self.trainable = tuple(p for values in self.modules.values() for p in values)
    sample_plan = check_file(
      self.root / "sample-plan.npz", self.recipe["sample_plan_sha256"]
    )
    with np.load(sample_plan, allow_pickle=False) as rows:
      self.draw = dict(rows)
    self.dagger = MappedArrays(self.root / "fixed-observation", DAGGER_COLUMNS)
    for key, sha in self.recipe["dagger_files"].items():
      check_file(self.dagger.root / (key + ".npy"), sha)
    self.records = read(Path(self.recipe["bc_manifest"]))["episodes"]
    for i in self.recipe["bc_array_indexes"]:
      row = self.records[i]
      check_file(Path(row["arrays"]) / "index.json", row["array_index_sha256"])
    angle = self.recipe["arm_angles"]
    self.angle_path = check_file(Path(angle["path"]), angle["sha256"])

  def window(self, step, store, history):
    windows, mask = self.draw["bc_windows"][step], self.draw["bc_mask"][step]
    begin, end = self.draw["dagger_offsets"][step : step + 2]
    indices = self.draw["dagger_rows"][begin:end]
    d = {
      k: torch.from_numpy(self.dagger[k][indices]).to(self.device)
      for k in DAGGER_COLUMNS
    }
    bc = store.window(windows, mask, self.device, self.settings["bc_bptt"])
    ready = reset_new_lanes(history, bc, windows[:, 1] == 0)
    return bc, d, ready

  def forward(self, step, store, history):
    bc, dagger, seeded = self.window(step, store, history)
    bc_out, following, _, admitted, tracking, _ = joint_chunk(
      self.policy,
      bc,
      seeded,
      kinematic_bptt=self.settings["kinematic_bptt"],
      projection=self.projection,
    )
    dagger_out, candidate = fixed_observation_forward(
      self.policy,
      dagger["observation"],
      self.projection,
    )
    objectives, info = losses(
      self.policy,
      self.fk,
      bc_out,
      bc,
      dagger_out,
      dagger,
      self.projection,
      self.settings,
    )
    if not all(bool(torch.isfinite(value)) for value in objectives):
      raise FloatingPointError(f"Nonfinite D6 objective at update {step + 1}")
    info |= {
      "bc_admitted": int((admitted & bc["loss_mask"]).sum()),
      "bc_tracking": int((tracking & bc["loss_mask"]).sum()),
      "dagger_admitted": int(candidate.admitted.sum()),
      "dagger_projection_decisions": dict(
        Counter(map(int, candidate.reason.cpu().tolist()))
      ),
    }
    return objectives, info, following.detach()

  def sampling(self, step):
    lo, hi = self.draw["dagger_offsets"][step : step + 2]
    return {
      "bc_windows": self.draw["bc_windows"][step].tolist(),
      "bc_mask_packbits_hex": np.packbits(self.draw["bc_mask"][step], axis=-1)
      .tobytes()
      .hex(),
      "dagger_recording_tick": np.column_stack(
        (
          self.draw["dagger_recording_id"][lo:hi],
          self.draw["dagger_tick"][lo:hi],
        )
      ).tolist(),
    }


def verify_paths(study, store):
  """Confirm invalid labels have zero derivative and a rejected IK is trainable."""
  origin = study.policy
  bc, d, _ = study.window(0, store, None)
  obs = d["observation"].detach().clone()
  original = obs.detach().clone()
  output, _ = fixed_observation_forward(origin, obs, study.projection)
  tensor = output.ik_position
  adjusted = tensor.clone()
  axis = 1
  # This preflight probes a known out-of-bounds input without an optimizer.
  # R3 uses a constant translation with its ordinary analytic derivative.
  raw_history = study.projection.raw_history
  if raw_history:
    adjusted[:, axis] -= origin.q_max[axis] - origin.q_min[axis] + 0.04
    if not (adjusted[:, axis] < origin.q_min[axis] - 0.0399).all():
      raise ValueError("The R3 preflight did not produce an overrun")
  else:
    adjusted[:, axis] += ((origin.q_min[axis] - 0.04) - tensor[:, axis]).detach()
  probe_obs = obs.clone()
  probe_obs[:, SLICES["targets"]][:, -2:] = 1
  result = study.projection.assess(
    adjusted,
    output.elbow,
    obs[:, SLICES["ik_q"]][:, -16:],
    origin.q_min,
    origin.q_max,
    origin.v_max,
    obs[:, SLICES["ik_dt"]][:, 0],
    initializing=obs[:, SLICES["initializing"]][:, 0].bool(),
    incoming=torch.ones(len(obs), dtype=torch.bool, device=obs.device),
  )
  if raw_history:
    if not result.admitted.all() or result.projected is not adjusted:
      raise ValueError("R3 changed a raw event")
  elif result.admitted.any():
    raise ValueError("Large IK violation bypassed host admission")
  only = torch.zeros_like(adjusted, dtype=torch.bool)
  only[:, axis] = True
  limit, _ = ik_limit_loss(
    adjusted, origin.q_min, origin.q_max, only, study.settings["ik_limit_scale_rad"]
  )
  closed = origin.from_ik(
    probe_obs, result.projected, output.elbow, admitted=result.admitted
  )
  action_path = torch.autograd.grad(
    closed.acceleration.sum(), tensor, retain_graph=True
  )[0]
  limit_path = torch.autograd.grad(limit, study.modules["kinematic"], retain_graph=True)
  if (
    bool(torch.count_nonzero(action_path)) != raw_history
    or gradient_norm(limit_path) <= 0
  ):
    raise ValueError("Unexpected action or limit gradient in the IK path probe")
  # Reference and validity are masked, even when the stored native labels exist.
  inactive = dict(d)
  for key in ("reference_q", "reference_v"):
    inactive[key] = torch.full_like(d[key], float("nan"))
  terms, _ = dagger_terms(
    origin, study.fk, output, inactive, len(obs) + int(bc["loss_mask"].sum())
  )
  no_reference = torch.autograd.grad(
    terms["ref_q"] + terms["ref_v"] + terms["validity"],
    study.trainable,
    allow_unused=True,
  )
  if gradient_norm(no_reference) != 0 or not torch.equal(d["observation"], original):
    raise ValueError("Masked supervision or captured observations changed a gradient")
  return {
    "all_forced_40_mrad_candidates_rejected": not raw_history,
    "test_rows": len(obs),
    ("raw" if raw_history else "rejected")
    + "_ik_action_local_gradient_norm": gradient_norm((action_path,)),
    ("raw" if raw_history else "rejected")
    + "_ik_limit_kinematic_gradient_norm": gradient_norm(limit_path),
    "masked_dagger_reference_gradient_norm": gradient_norm(no_reference),
    "unchanged_fixed_observation": True,
  }


def gradient_audit(study, store, n):
  history, measured = None, []
  for i in range(n):
    terms, info, history = study.forward(i, store, history)
    gradients = protect(*terms, study.modules, study.settings, assign=False)
    for name, stats in gradients.items():
      if (
        stats["bc_norm"] <= 0
        or stats["weighted_dagger_before_cap_norm"] <= 0
        or stats["weighted_dagger_after_cap_norm"]
        > stats["dagger_max_allowed_norm"] + 1e-7
      ):
        raise ValueError(f"Unexpected source gradient in {name} at real batch {i + 1}")
    measured.append({"batch": i + 1, "losses": info, "gradient": gradients})
    print(f"No-update data and gradient audit batch {i + 1}/{n}", flush=True)
  return measured


def audit(args):
  root = args.recipe.parent
  formal = root / "recipe.json"
  uncalibrated_sha = digest(args.recipe)
  if formal.is_file():
    frozen = read(formal)
    if frozen["uncalibrated_recipe_sha256"] != uncalibrated_sha:
      raise ValueError("A different D6 calibration has already been frozen here")
    check_file(root / "GRADIENT_PREFLIGHT.json", frozen["gradient_preflight_sha256"])
    print(f"Verified existing frozen D6 recipe {formal}", flush=True)
    return
  study = Study(args.recipe, args.device)
  before = weight_fingerprint(study.policy)
  if "ik_limit_weight" in study.settings:
    raise ValueError(
      "Audit uses the uncalibrated recipe to freeze the only formal recipe"
    )
  study.settings["ik_limit_weight"] = 0.0
  with MeasuredArmAngles(
    study.angle_path, CONFIG / "analytic_ik_service_node.yaml"
  ) as arm:
    store = SequenceStore(study.records, arm)
    paths = verify_paths(study, store)
    initial = gradient_audit(study, store, 4)
    ratios = [
      item["gradient"]["kinematic"]["bc_norm"]
      / item["gradient"]["kinematic"]["ik_limit_raw_norm"]
      for item in initial
      if item["gradient"]["kinematic"]["ik_limit_raw_norm"] > 1e-10
    ]
    if not ratios:
      raise ValueError(
        "No real-batch raw IK-limit gradients were available to calibrate"
      )
    weight = min(
      1.0, float(np.median(ratios)) * study.settings["ik_limit_calibration_fraction"]
    )
    study.settings["ik_limit_weight"] = weight
    after = gradient_audit(study, store, 4)
    objectives, _, _ = study.forward(0, store, None)
    stress_factor = 100.0
    stress = protect(
      objectives[0],
      objectives[1] * stress_factor,
      objectives[2],
      study.modules,
      study.settings,
      assign=False,
    )
    if not any(0 < entry["dagger_scale"] < 1 for entry in stress.values()) or any(
      entry["weighted_dagger_after_cap_norm"] > entry["dagger_max_allowed_norm"] + 1e-7
      for entry in stress.values()
    ):
      raise ValueError("The gradient guard did not cap the amplified real DAgger batch")
  if (
    weight_fingerprint(study.policy) != before
    or digest(study.checkpoint) != study.recipe["checkpoint"]["sha256"]
  ):
    raise ValueError("Audit changed the frozen parent")
  result = {
    "optimizer_updates": 0,
    "parent_sha256_before_and_after": study.recipe["checkpoint"]["sha256"],
    "parent_parameter_fingerprint_before_and_after": before,
    "paths": paths,
    "ik_limit_calibration": {
      "median_bc_to_limit_norm": float(np.median(ratios)),
      "weight": weight,
    },
    "calibrated_batches": after,
    "uncalibrated_batches": initial,
    "engineered_cap_stress": {
      "dagger_gradient_multiplier_for_this_probe_only": stress_factor,
      "gradient": stress,
    },
  }
  write_json(root / "GRADIENT_PREFLIGHT.json", result)
  recipe = study.recipe | {
    "uncalibrated_recipe_sha256": uncalibrated_sha,
    "gradient_preflight_sha256": digest(root / "GRADIENT_PREFLIGHT.json"),
  }
  write_json(formal, recipe)
  print(json.dumps(result["ik_limit_calibration"]), flush=True)


def atomic_checkpoint(out, state, label):
  path = out / f"{label}-{state['step']:06d}.pt"
  if path.exists():
    path = path.with_stem(f"{path.stem}-{uuid4().hex[:8]}")
  torch_save(path, state)
  pointer = {"path": path.name, "sha256": digest(path), "step": state["step"]}
  write_json(out / "latest.json", pointer)
  return pointer


def materialize_run(out, study, recipe_sha):
  expanded = out / "recipe.json"
  if expanded.is_file():
    if read(expanded) != study.recipe:
      raise ValueError("Output already contains a different recipe")
    return
  permitted = {".D6.lock", "config.yaml", "objectives.yaml", "mixture.json"}
  if any(path.name not in permitted for path in out.iterdir()):
    raise ValueError("Select an empty D6 output directory")
  for filename, payload in (
    ("config.yaml", study.settings),
    (
      "objectives.yaml",
      {
        "bc_and_dagger_base_weights": study.settings["base_weights"],
        "ik_limit_weight": study.settings["ik_limit_weight"],
        "ik_limit_scale_rad": study.settings["ik_limit_scale_rad"],
        "dagger_reference_and_validity_masks": "disabled",
      },
    ),
  ):
    (out / filename).write_text(yaml.safe_dump(payload, sort_keys=False))
  write_json(
    out / "mixture.json",
    read(study.root / "PLANNED_EXPOSURE.json")
    | {
      "recipe_sha256": recipe_sha,
      "dagger_module_gradient_cap": study.settings["dagger_module_gradient_cap"],
    },
  )
  write_json(expanded, study.recipe)


def execute(args, study):
  out = args.out
  settings = study.settings
  group_name = settings.get("group", GROUP)
  through = getattr(args, "through", None)
  if through is None:
    through = settings["updates"]
  if (
    through < 1
    or through > settings["updates"]
    or through % settings["checkpoint_period"]
  ):
    raise ValueError("Requested stop must be a milestone within the frozen budget")
  recipe_sha = digest(args.recipe)
  materialize_run(out, study, recipe_sha)
  optimizer = torch.optim.AdamW(
    [
      {"params": values, "lr": settings["learning_rates"][name], "name": name}
      for name, values in study.modules.items()
    ],
    weight_decay=settings["weight_decay"],
  )
  log, latest = out / "training_metrics.jsonl", out / "latest.json"
  current, history = 0, None
  totals = {"bc_samples": 0, "dagger_samples": 0}
  staged = []
  if args.resume and latest.is_file():
    pointer = read(latest)
    checkpoint = check_file(out / pointer["path"], pointer["sha256"])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
      saved["recipe_sha256"] != recipe_sha
      or saved["group"] != group_name
      or saved["step"] != pointer["step"]
    ):
      raise ValueError("Checkpoint belongs to a different D6 execution")
    current, totals = saved["step"], saved["training_exposure"]
    if current > through:
      raise ValueError("Requested stop is earlier than the recoverable checkpoint")
    study.policy.load_state_dict(saved["policy_state_dict"])
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    history = restore_history(saved["causal_history"], args.device)
    staged = saved["published_checkpoints"]
    if pointer["path"].startswith("step-"):
      staged.append(pointer)
    for published in staged:
      check_file(out / published["path"], published["sha256"])
    if [row["step"] for row in staged] != list(
      range(settings["checkpoint_period"], current + 1, settings["checkpoint_period"])
    ):
      raise ValueError("Checkpoint resume is missing a committed earlier milestone")
    retain_log_prefix(
      log, saved["log_length"], saved["log_sha256"], out, uuid4().hex[:8]
    )
  elif args.resume and log.is_file():
    retain_log_prefix(log, 0, hashlib.sha256(b"").hexdigest(), out, uuid4().hex[:8])
  elif not args.resume and (latest.exists() or log.exists()):
    raise ValueError("Use the explicit resume command for an existing D6 job")

  def checkpoint_state(step, history):
    data = log.read_bytes()
    return {
      "policy_contract": CONTRACT,
      "joint_names": JOINT_NAMES,
      "policy_state_dict": study.policy.state_dict(),
      "optimizer_state_dict": optimizer.state_dict(),
      "group": group_name,
      "stage": "dagger_supervised",
      "test_only": False,
      "expanded_config": study.recipe,
      "recipe_sha256": recipe_sha,
      "step": step,
      "causal_history": record_history(history),
      "training_exposure": dict(totals),
      "published_checkpoints": staged.copy(),
      "log_length": len(data),
      "log_sha256": hashlib.sha256(data).hexdigest(),
    }

  stopped = False
  measure_cuda = (
    study.recipe.get("study_contract") == ITERATIVE_CONTRACT
    and torch.device(args.device).type == "cuda"
  )
  if measure_cuda:
    frame_start, frame_end, step_start, step_end = (
      torch.cuda.Event(enable_timing=True) for _ in range(4)
    )

  def stop(signum, frame):
    nonlocal stopped
    stopped = True

  handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
  try:
    with (
      log.open("ab", buffering=0) as stream,
      MeasuredArmAngles(
        study.angle_path, CONFIG / "analytic_ik_service_node.yaml"
      ) as arm,
    ):
      store = SequenceStore(study.records, arm)
      for update in range(current, through):
        started = perf_counter()
        number = update + 1
        if measure_cuda:
          frame_start.record()
        objectives, info, history = study.forward(update, store, history)
        gradient = protect(*objectives, study.modules, settings, assign=True)
        for key, evidence in gradient.items():
          bound = evidence["dagger_max_allowed_norm"]
          if evidence["weighted_dagger_after_cap_norm"] > bound + 1e-7 * max(1, bound):
            raise RuntimeError(f"DAgger gradient cap violated by {key}")
        preclip = float(
          torch.nn.utils.clip_grad_norm_(
            study.trainable,
            settings["gradient_clip"],
            error_if_nonfinite=True,
          )
        )
        before = {
          key: [p.detach().clone() for p in group]
          for key, group in study.modules.items()
        }
        clipped = {
          key: gradient_norm(p.grad for p in group)
          for key, group in study.modules.items()
        }
        if measure_cuda:
          step_start.record()
        optimizer.step()
        if measure_cuda:
          step_end.record()
          frame_end.record()
        for key, group in study.modules.items():
          gradient[key] |= {
            "after_global_clip": clipped[key],
            "actual_parameter_update_norm": gradient_norm(
              p.detach() - old for p, old in zip(group, before[key], strict=True)
            ),
          }
        for key in totals:
          totals[key] += info[key]
        row = {
          "update": number,
          "losses": info,
          "gradient": gradient,
          "global_gradient_norm_before_clip": preclip,
          "global_gradient_norm_after_clip": gradient_norm(
            p.grad for p in study.trainable
          ),
          "learning_rates": {
            group["name"]: group["lr"] for group in optimizer.param_groups
          },
          "sampled": study.sampling(update),
          "wall_s": perf_counter() - started,
        }
        if measure_cuda:
          frame_end.synchronize()
          row.update(
            cuda_training_stream_ms=frame_start.elapsed_time(frame_end),
            cuda_adamw_stream_ms=step_start.elapsed_time(step_end),
          )
        stream.write((json.dumps(row, allow_nan=False) + "\n").encode())
        print(
          f"{group_name} update {number}/{settings['updates']} BC {info['bc_samples']} DAgger {info['dagger_samples']}",
          flush=True,
        )
        if number % settings["checkpoint_period"] == 0 or stopped:
          os.fsync(stream.fileno())
          saved = atomic_checkpoint(
            out,
            checkpoint_state(number, history),
            "step" if number % settings["checkpoint_period"] == 0 else "interrupted",
          )
          if number % settings["checkpoint_period"] == 0:
            staged.append(saved)
        if stopped and number < settings["updates"]:
          return
  finally:
    for sig, handler in handlers.items():
      signal.signal(sig, handler)
  if through < settings["updates"]:
    return
  expected = list(
    range(
      settings["checkpoint_period"],
      settings["updates"] + 1,
      settings["checkpoint_period"],
    )
  )
  if sorted(row["step"] for row in staged) != expected:
    raise ValueError("Incomplete or duplicate D6 checkpoints")
  plan = read(study.root / "PLANNED_EXPOSURE.json")
  if (totals["bc_samples"], totals["dagger_samples"]) != (
    plan["planned_bc_presentation"],
    plan["planned_dagger_presentation"],
  ):
    raise ValueError("Executed D6 exposures differ from the frozen plan")
  keys = (
    "bc_index",
    "dagger_rows",
    "dagger_recording_id",
    "dagger_tick",
    "dagger_offsets",
  )
  index_path = out / "actual_sampling_indexes.npz"

  def write_indices(path):
    with path.open("wb") as stream:
      np.savez_compressed(stream, **{key: study.draw[key] for key in keys})

  if index_path.exists():
    with np.load(index_path, allow_pickle=False) as saved:
      if set(saved.files) != set(keys) or any(
        not np.array_equal(saved[key], study.draw[key]) for key in keys
      ):
        raise ValueError("Existing D6 sampling evidence differs from the executed plan")
  else:
    atomic_write(index_path, write_indices)
  write_json(
    out / "training_exposure.json",
    plan
    | totals
    | {
      "actual_sampling_sha256": digest(out / "actual_sampling_indexes.npz"),
    },
  )
  write_json(
    out / "result.json",
    {
      "group": group_name,
      "updates": settings["updates"],
      "checkpoints": staged,
      "training_metrics_sha256": digest(log),
      "initial_checkpoint_sha256": digest(study.checkpoint),
      "recipe_sha256": recipe_sha,
      "status": "complete",
    },
  )


def train(args):
  if not args.manual:
    raise ValueError("D6 optimization must be explicitly started by the user")
  study = Study(args.recipe, args.device)
  check_file(
    args.recipe.parent / "GRADIENT_PREFLIGHT.json",
    study.recipe["gradient_preflight_sha256"],
  )
  args.out.mkdir(parents=True, exist_ok=True)
  with (args.out / ".D6.lock").open("a") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.out / "result.json").is_file():
      raise FileExistsError("D6 already completed; retain its single formal run")
    execute(args, study)


def train_round(args):
  study = Study(args.recipe, args.device)
  if study.recipe.get("study_contract") != ITERATIVE_CONTRACT:
    raise ValueError("Autonomous training requires a frozen iterative-round recipe")
  check_file(
    study.root / "GRADIENT_PREFLIGHT.json", study.recipe["gradient_preflight_sha256"]
  )
  args.out.mkdir(parents=True, exist_ok=True)
  with (args.out / ".D6.lock").open("a") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.out / "result.json").exists():
      raise FileExistsError("This round already completed its planned updates")
    execute(args, study)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  command = parser.add_subparsers(dest="command", required=True)
  for name in ("audit", "train"):
    run = command.add_parser(name)
    run.add_argument("--recipe", required=True, type=Path)
    run.add_argument("--device", default="cuda:0")
    if name == "train":
      run.add_argument("--out", required=True, type=Path)
      run.add_argument("--manual", action="store_true")
      run.add_argument("--resume", action="store_true")
    run.set_defaults(function=audit if name == "audit" else train)
  round_run = command.add_parser("train-round")
  round_run.add_argument("--recipe", required=True, type=Path)
  round_run.add_argument("--out", required=True, type=Path)
  round_run.add_argument("--device", default="cuda:0")
  round_run.add_argument("--through", type=int)
  round_run.add_argument("--resume", action="store_true")
  round_run.set_defaults(function=train_round)
  args = parser.parse_args()
  args.function(args)


if __name__ == "__main__":
  main()
