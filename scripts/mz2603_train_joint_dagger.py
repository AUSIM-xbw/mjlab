"""Prepare, inspect, or manually train the paired joint DAgger study."""

import argparse
import fcntl
import hashlib
import json
import os
import signal
from dataclasses import fields
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
import yaml
from mz2603_build_joint_dagger_data import J0_SHA256, verify_j0
from mz2603_collect import digest
from mz2603_plan_joint_dagger import write_plan
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_unified_policy import atomic_write

from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, STAT_KEYS
from mjlab.tasks.mz2603_distillation.unified.joint import joint_chunk
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_data import (
  DIFFICULTY,
  SequenceStore,
  reset_new_lanes,
)
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_losses import (
  STUDY_GROUPS,
  component_weights,
  dagger_action,
  supervised_terms,
)
from mjlab.tasks.mz2603_distillation.unified.model import UnifiedPolicy
from mjlab.tasks.mz2603_distillation.unified.observation import (
  JOINT_NAMES,
  IKHistory,
  N,
)
from mjlab.tasks.mz2603_distillation.unified.response import response_objectives
from mjlab.tasks.mz2603_distillation.unified.student_history import CausalHistory

MODULES = ("kinematic", "reference", "control")
LEARNING_RATES = dict(zip(MODULES, (3e-6, 9e-6, 3e-6), strict=True))
KINEMATIC_BPTT = 4
GRADIENT_CLIP = 1.0
WEIGHT_DECAY = 1e-4
RESPONSE_BATCH = 128


def read(path, sha=None):
  path = Path(path)
  if sha is not None and digest(path) != sha:
    raise ValueError(f"Frozen file digest differs for {path}")
  return json.loads(path.read_bytes())


class StudyPlan:
  def __init__(self, manifest, *, engineering=False):
    self.path = Path(manifest).resolve()
    self.meta = read(self.path)
    if self.meta["engineering"] and not engineering:
      raise ValueError("Formal training refuses engineering sampling plans")
    self.bc = read(self.meta["bc_manifest"], self.meta["bc_sha256"])
    self.dagger = read(self.meta["dagger_manifest"], self.meta["dagger_sha256"])
    self.records = self.bc["episodes"] + self.dagger["episodes"]
    draw = self.path.with_name("draws.npz")
    if digest(draw) != self.meta["draws_sha256"]:
      raise ValueError("Frozen draw differs")
    with np.load(draw, allow_pickle=False) as payload:
      self.draw = dict(payload)
    self.amounts = self.draw["paired_dagger_counts"]
    if int((self.amounts > 0).sum()) != self.meta["updates"]:
      raise ValueError("Sampling plan update count differs")
    for row in self.records:
      if digest(Path(row["arrays"]) / "index.json") != row["array_index_sha256"]:
        raise ValueError(f"Training array index changed for recording {row['id']}")

  def selection(self, group, cursor):
    mix = "bc" if group == "B1" else "mixed"
    return self.draw[f"{mix}_windows"][cursor], self.draw[f"{mix}_mask"][cursor]


class ResponseBank:
  def __init__(self, path, bc_sha, device):
    path = Path(path)
    info = read(path)
    if info["bc_sha256"] != bc_sha:
      raise ValueError("Response bank does not share the verified BC corpus")
    self.tensors, self.index = {}, {}
    for name, sha in info["files"].items():
      item = path.parent / name
      if item.parent != path.parent or digest(item) != sha:
        raise ValueError(f"Response digest changed for {item}")
      value = np.load(item, allow_pickle=False)
      if item.stem in (
        "source_index",
        "tick_index",
        "held",
        "original_response_vector",
      ):
        self.index[item.stem] = value
      else:
        self.tensors[item.stem] = torch.from_numpy(value).to(device)
    position = self.tensors["column"].cpu().numpy() < N
    self.fit = tuple(
      np.flatnonzero(~self.index["held"] & side) for side in (position, ~position)
    )
    if not all(len(x) >= RESPONSE_BATCH // 2 for x in self.fit):
      raise ValueError("Both q/v response families require enough valid fit vectors")

  def select(self, step, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, step, 425]))
    return rng.permutation(
      np.concatenate(
        [rng.choice(pool, RESPONSE_BATCH // 2, replace=False) for pool in self.fit]
      )
    )

  def batch(self, indices):
    return {
      key: values[torch.as_tensor(indices, device=values.device)]
      for key, values in self.tensors.items()
    }


def grouped_parameters(policy):
  return {name: tuple(getattr(policy, name).parameters()) for name in MODULES}


def terms_and_state(
  policy, fk, batch, history, group, calibration, bank=None, indices=None
):
  output, history, _, admitted, tracking, _ = joint_chunk(
    policy,
    batch,
    history,
    kinematic_bptt=KINEMATIC_BPTT,
  )
  terms, by_source, counts = supervised_terms(
    policy,
    fk,
    output,
    batch,
    mixture=group != "B1",
    task_weighted=group == "D5",
    temporal=group == "D2",
  )
  if group == "D4":
    auxiliary, _ = response_objectives(policy, bank.batch(indices))
    terms.update(auxiliary)
  weights = component_weights(group, calibration)
  objective = sum(terms[name] * value for name, value in weights.items())
  return objective, terms, by_source, counts, history, output, admitted, tracking


def norm(gradients):
  tensors = [value.detach().norm() for value in gradients if value is not None]
  return float(torch.stack(tensors).norm()) if tensors else 0.0


def loss_audit(terms, weights, modules):
  active = [key for key in weights if terms[key].requires_grad]
  params = tuple(p for group in modules.values() for p in group)
  gradients = {
    key: torch.autograd.grad(terms[key], params, retain_graph=True, allow_unused=True)
    for key in active
  }
  result = {"raw_norm": {}, "weighted_norm": {}, "cosine": {}}
  first = 0
  for name, group in modules.items():
    last = first + len(group)
    matrix = torch.stack(
      [
        torch.cat(
          [
            (g.detach() if g is not None else torch.zeros_like(p)).flatten()
            for p, g in zip(group, gradients[key][first:last], strict=True)
          ]
        )
        for key in active
      ]
    )
    gram = (matrix @ matrix.T).cpu()
    diagonal = gram.diag().clamp_min(0).sqrt()
    result["raw_norm"][name] = dict(zip(active, diagonal.tolist(), strict=True))
    result["weighted_norm"][name] = {
      key: float(value) * weights[key]
      for key, value in zip(active, diagonal, strict=True)
    }
    result["cosine"][name] = {
      f"{active[i]}|{active[j]}": float(
        (gram[i, j] / (diagonal[i] * diagonal[j])).clamp(-1, 1)
      )
      for i in range(len(active))
      for j in range(i + 1, len(active))
      if diagonal[i] > 0 and diagonal[j] > 0
    }
    first = last
  return result


def evidence_counts(batch, group, expected, admitted, tracking):
  mask = batch["loss_mask"]
  if bool((mask & ~batch["active"]).any()):
    raise ValueError("Sampling plan exposes a padded decision")
  result = {}
  for kind in ("bc", "dagger"):
    keep = mask & (batch["dagger"] == (kind == "dagger"))
    labelled = (
      batch["action_mask"].any(-1)
      | batch["ik_mask"].any(-1)
      | batch["elbow_mask"].any(-1)
      | batch["reference_supervise"]
    )
    if bool((keep & ~labelled).any()):
      raise ValueError("Sampling plan exposes a decision with all supervision masked")
    result[kind] = {
      "ticks": int(keep.sum()),
      "action_axes": int((batch["action_mask"] & keep[..., None]).sum()),
      "ik_axes": int((batch["ik_mask"] & keep[..., None]).sum()),
      "elbow_elements": int((batch["elbow_mask"] & keep[..., None]).sum()),
      "reference_nodes": int((batch["reference_valid"] & keep[..., None, None]).sum()),
      "validity_ticks": int((batch["reference_supervise"] & keep).sum()),
      "model_ik_admissions": int((keep & admitted).sum()),
      "model_tracking_ticks": int((keep & tracking).sum()),
      "visit_categories": dict(
        zip(
          DIFFICULTY,
          (batch["difficulty"] & keep[..., None]).sum((0, 1)).tolist(),
          strict=True,
        )
      ),
    }
  counts = (result["bc"]["ticks"], result["dagger"]["ticks"])
  if counts != ((4 * expected, 0) if group == "B1" else (3 * expected, expected)):
    raise ValueError("Actual supervision no longer matches the paired plan")
  return result


def sync(device):
  if torch.device(device).type == "cuda":
    torch.cuda.synchronize(device)


def peak_memory(device):
  return (
    torch.cuda.max_memory_allocated(device)
    if torch.device(device).type == "cuda"
    else 0
  )


def record_history(history):
  return {
    "state": {
      field.name: getattr(history.state, field.name).cpu()
      for field in fields(history.state)
    },
    "last_source_ns": history.last_source_ns.cpu(),
    "last_arrival_ns": history.last_arrival_ns.cpu(),
  }


def restore_history(saved, device):
  return CausalHistory(
    IKHistory(**{name: tensor.to(device) for name, tensor in saved["state"].items()}),
    saved["last_source_ns"].to(device),
    saved["last_arrival_ns"].to(device),
  )


def torch_save(path, state):
  atomic_write(path, lambda temp: torch.save(state, temp))


def retain_log_prefix(path, length, expected_sha, out, attempt):
  """Preserve interrupted log bytes and restore the last committed prefix."""
  data = path.read_bytes()
  if len(data) < length or hashlib.sha256(data[:length]).hexdigest() != expected_sha:
    raise ValueError("Training log does not match the last committed checkpoint")
  if len(data) > length:
    with (out / f"interrupted-{attempt}.jsonl").open("xb") as stream:
      stream.write(data[length:])
    atomic_write(path, lambda temp: temp.write_bytes(data[:length]))


def setup_run(out, recipe, recipe_sha, group, plan):
  out.mkdir(parents=True, exist_ok=True)
  started = out / "recipe.json"
  signature = {"sha256": recipe_sha, "recipe": recipe, "group": group}
  if started.exists():
    if read(started) != signature:
      raise ValueError("Output directory already belongs to a different frozen recipe")
  else:
    if any(item.name != ".lock" for item in out.iterdir()):
      raise FileExistsError(f"Nonempty run directory {out}")
    write_json(started, signature)
  settings = {
    "config.yaml": recipe | {"group": group},
    "objectives.yaml": {
      "active_losses": component_weights(group, recipe["calibration"]),
      "task_weighted_action_dagger": group == "D5",
    },
    "mixture.json": {
      "effective_bc_fraction": 1.0 if group == "B1" else 0.75,
      "effective_dagger_fraction": 0.0 if group == "B1" else 0.25,
      "frozen_sampling": plan.meta,
    },
  }
  for name, content in settings.items():
    path = out / name
    if path.exists():
      saved = (
        yaml.safe_load(path.read_bytes()) if path.suffix == ".yaml" else read(path)
      )
      if saved != content:
        raise ValueError(f"Expanded configuration changed in {path}")
    elif path.suffix == ".yaml":
      atomic_write(
        path,
        lambda temp, data=content: temp.write_text(
          yaml.safe_dump(data, sort_keys=False)
        ),
      )
    else:
      write_json(path, content)


def completion(out):
  marker = out / "DONE.json"
  if not marker.is_file():
    return None
  final = read(marker)
  path = out / final["checkpoint"]
  if (
    digest(path) != final["checkpoint_sha256"]
    or digest(out / "result.json") != final["result_sha256"]
  ):
    raise ValueError(f"Completed run changed under {out}")
  return final


def write_update_indexes(out, plan, group):
  """Archive the actual update locators, including an interrupted run's resume."""
  rows = [
    json.loads(line)
    for line in (out / "training_metrics.jsonl").read_text().splitlines()
  ]
  cursors = np.asarray([row["context_batch_index"] for row in rows], dtype=np.int32)
  planned = np.flatnonzero(plan.amounts)
  if not np.array_equal(cursors, planned) or [r["update"] for r in rows] != list(
    range(1, plan.meta["updates"] + 1)
  ):
    raise ValueError("Committed update log differs from the frozen optimizer schedule")
  mix = "bc" if group == "B1" else "mixed"
  target = out / "optimization_index.npz"
  atomic_write(
    target,
    lambda path: np.savez_compressed(
      path,
      context_batch_index=cursors,
      windows=plan.draw[f"{mix}_windows"][cursors],
      supervision_mask=plan.draw[f"{mix}_mask"][cursors],
      response_rows=np.asarray([row["response_rows"] for row in rows], dtype=np.int32),
    ),
  )
  diagnostics = out / "gradient_diagnostics.jsonl"
  actual = [
    {"update": row["update"], **row["loss_gradient_audit"]}
    for row in rows
    if row["loss_gradient_audit"] is not None
  ]
  atomic_write(
    diagnostics,
    lambda path: path.write_text(
      "".join(json.dumps(row, allow_nan=False) + "\n" for row in actual)
    ),
  )
  return {
    "index_sha256": digest(target),
    "gradient_diagnostics_sha256": digest(diagnostics),
    "measured_optimization_s": sum(row["optimization_s"] for row in rows),
    "measured_data_load_s": sum(row["data_load_s"] for row in rows),
    "peak_cuda_allocated_bytes": max(row["cuda_peak_allocated_bytes"] for row in rows),
  }


def run_group(
  recipe,
  recipe_sha,
  plan,
  group,
  policy,
  arm,
  bank,
  out,
  *,
  resume=False,
  stop_after=None,
):
  """Execute a verified plan; callers choose the formal or test-only model."""
  device = recipe["device"]
  out.mkdir(parents=True, exist_ok=True)
  with (out / ".lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    done = completion(out)
    if done:
      if done["recipe_sha256"] != recipe_sha:
        raise ValueError("Completed experiment is pinned to a different recipe")
      print(f"{group} completed at step {done['updates']}", flush=True)
      return done
    if resume != (out / "recipe.json").exists():
      raise ValueError("Use resume for an existing run and run for a fresh experiment")
    setup_run(out, recipe, recipe_sha, group, plan)
    policy.train()
    modules = grouped_parameters(policy)
    trainable = tuple(p for values in modules.values() for p in values)
    baseline = {
      name: tuple(p.detach().clone() for p in values)
      for name, values in modules.items()
    }
    optim = torch.optim.AdamW(
      [
        {"params": values, "lr": LEARNING_RATES[name], "name": name}
        for name, values in modules.items()
      ],
      weight_decay=WEIGHT_DECAY,
    )
    device_data = SequenceStore(plan.records, arm)
    fk = HandKinematics().to(device)
    step, next_cursor, history = 0, 0, None
    attempt = uuid4().hex[:12]
    metrics = out / "training_metrics.jsonl"
    totals = {"bc": 0, "dagger": 0, "clip_count": 0}
    if resume:
      pointer = out / "latest.json"
      if pointer.exists():
        last = read(pointer)
        checkpoint = out / last["path"]
        if digest(checkpoint) != last["sha256"]:
          raise ValueError("Resume checkpoint digest differs")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["recipe_sha256"] != recipe_sha or saved["group"] != group:
          raise ValueError("Resume checkpoint belongs to a different study")
        policy.load_state_dict(saved["policy_state_dict"])
        optim.load_state_dict(saved["optimizer_state_dict"])
        history = restore_history(saved["causal_history"], device)
        step, next_cursor = saved["step"], saved["cursor"]
        totals = saved["training_exposure"]
        retain_log_prefix(
          metrics, saved["log_length"], saved["log_sha256"], out, attempt
        )
      elif metrics.exists():
        retain_log_prefix(metrics, 0, hashlib.sha256(b"").hexdigest(), out, attempt)

    interrupted = False

    def request_stop(*_):
      nonlocal interrupted
      interrupted = True

    def publish(cursor, label):
      data = metrics.read_bytes()
      state = {
        "policy_contract": CONTRACT,
        "joint_names": JOINT_NAMES,
        "policy_state_dict": policy.state_dict(),
        "optimizer_state_dict": optim.state_dict(),
        "stage": "dagger_supervised",
        "step": step,
        "cursor": cursor,
        "group": group,
        "recipe_sha256": recipe_sha,
        "expanded_config": recipe,
        "test_only": plan.meta["engineering"],
        "causal_history": record_history(history),
        "training_exposure": dict(totals),
        "log_length": len(data),
        "log_sha256": hashlib.sha256(data).hexdigest(),
        "source_hashes": {
          plan.meta["bc_manifest"]: plan.meta["bc_sha256"],
          plan.meta["dagger_manifest"]: plan.meta["dagger_sha256"],
          str(plan.path): digest(plan.path),
        },
        "split": {
          "train": plan.records,
          "validation": recipe.get("fixed_validation", []),
        },
      }
      path = out / f"{label}-{step:06d}-{attempt}.pt"
      torch_save(path, state)
      result = {
        "path": path.name,
        "sha256": digest(path),
        "step": step,
        "cursor": cursor,
      }
      write_json(out / "latest.json", result)
      return result

    old_signals = {
      sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
      with metrics.open("ab", buffering=0) as log:
        for cursor in range(next_cursor, len(plan.amounts)):
          n = int(plan.amounts[cursor])
          windows, selected = plan.selection(group, cursor)
          wall = perf_counter()
          batch = device_data.window(windows, selected, device, plan.meta["bptt_steps"])
          history = reset_new_lanes(history, batch, windows[:, 1] == 0)
          sync(device)
          loaded = perf_counter()
          if not n:
            with torch.no_grad():
              _, history, *_ = joint_chunk(
                policy,
                batch,
                history,
                kinematic_bptt=KINEMATIC_BPTT,
              )
            history = history.detach()
            if interrupted:
              os.fsync(log.fileno())
              return publish(cursor + 1, "interrupted")
            continue
          step += 1
          optim.zero_grad(set_to_none=True)
          indices = bank.select(step, plan.meta["seed"]) if group == "D4" else None
          objective, terms, per_source, counts, history, _, admitted, tracking = (
            terms_and_state(
              policy,
              fk,
              batch,
              history,
              group,
              recipe["calibration"],
              bank,
              indices,
            )
          )
          if not all(
            bool(torch.isfinite(term)) for term in [objective, *terms.values()]
          ):
            raise FloatingPointError(
              f"{group} has nonfinite objective before update {step}"
            )
          gradient_report = None
          if (step - 1) % recipe["gradient_audit_period"] == 0:
            gradient_report = loss_audit(
              terms, component_weights(group, recipe["calibration"]), modules
            )
          objective.backward()
          module_grad = {
            name: norm(p.grad for p in params) for name, params in modules.items()
          }
          preclip = float(
            torch.nn.utils.clip_grad_norm_(
              trainable,
              GRADIENT_CLIP,
              error_if_nonfinite=True,
            )
          )
          with torch.no_grad():
            old = {
              name: tuple(p.detach().clone() for p in params)
              for name, params in modules.items()
            }
            optim.step()
            update = {
              name: norm(p - prev for p, prev in zip(params, old[name], strict=True))
              for name, params in modules.items()
            }
            drift = {
              name: norm(
                p - start for p, start in zip(params, baseline[name], strict=True)
              )
              / max(norm(baseline[name]), 1e-30)
              for name, params in modules.items()
            }
            if not all(
              np.isfinite(value) for value in [*update.values(), *drift.values()]
            ):
              raise FloatingPointError(
                f"{group} update {step} produced nonfinite parameters"
              )
          history = history.detach()
          exposure = evidence_counts(batch, group, n, admitted, tracking)
          for kind, counts_by_kind in exposure.items():
            totals[kind] += counts_by_kind["ticks"]
          totals["clip_count"] += preclip > GRADIENT_CLIP
          sync(device)
          row = {
            "update": step,
            "context_batch_index": cursor,
            "objective": float(objective.detach()),
            "lr": LEARNING_RATES,
            "loss": {name: float(value.detach()) for name, value in terms.items()},
            "loss_by_source": {
              kind: {key: float(value.detach()) for key, value in values.items()}
              for kind, values in per_source.items()
            },
            "gradient_norm": preclip,
            "clipped": preclip > GRADIENT_CLIP,
            "module_gradient_norm": module_grad,
            "loss_gradient_audit": gradient_report,
            "module_parameter_update_norm": update,
            "relative_parameter_shift_from_j0": drift,
            "sampled": exposure,
            "extra_supervision": {key: int(value) for key, value in counts.items()},
            "response_rows": indices.tolist() if indices is not None else [],
            "data_load_s": loaded - wall,
            "optimization_s": perf_counter() - loaded,
            "cuda_peak_allocated_bytes": peak_memory(device),
          }
          log.write(
            (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
          )
          if step == 1 or step % 50 == 0:
            print(
              f"{group} {step}/{plan.meta['updates']} loss={row['objective']:.6g}",
              flush=True,
            )
          if (
            interrupted or step == stop_after or step % recipe["checkpoint_period"] == 0
          ):
            os.fsync(log.fileno())
            checkpoint = publish(cursor + 1, "checkpoint")
            if interrupted or step == stop_after:
              return checkpoint
          if step == plan.meta["updates"]:
            os.fsync(log.fileno())
            checkpoint = publish(cursor + 1, "final")
            break
        else:
          if step != plan.meta["updates"] or history is None:
            raise RuntimeError("The plan ended before the frozen optimization budget")
          # A stop signal can publish immediately after the last update.
          checkpoint = publish(next_cursor, "final")
        assert totals["bc"] == (
          plan.meta["B1_bc_decisions"]
          if group == "B1"
          else plan.meta["common_bc_decisions"]
        )
        assert totals["dagger"] == (
          0 if group == "B1" else plan.meta["D1_D5_dagger_decisions"]
        )
        actual = write_update_indexes(out, plan, group)
        unique = plan.meta["unique"]["B1" if group == "B1" else "D1-D5"]
        write_json(
          out / "training_exposure.json",
          totals
          | {
            "unique": unique,
            "repeat_fraction": {
              kind: 1 - unique[kind]["decisions"] / totals[kind] if totals[kind] else 0
              for kind in ("bc", "dagger")
            },
            "sampling_manifest_sha256": digest(plan.path),
            "sampling_draws_sha256": plan.meta["draws_sha256"],
            "actual_row_locator": "training_metrics.jsonl context_batch_index into draws.npz",
            "clip_rate": totals["clip_count"] / step,
          },
        )
        write_json(
          out / "result.json",
          {
            "group": group,
            "updates": step,
            "checkpoint": checkpoint,
            "actual_restore_attempt": attempt,
            "complete": True,
            "recipe_sha256": recipe_sha,
            **actual,
          },
        )
        result = {
          "group": group,
          "updates": step,
          "checkpoint": checkpoint["path"],
          "checkpoint_sha256": checkpoint["sha256"],
          "result_sha256": digest(out / "result.json"),
          "recipe_sha256": recipe_sha,
        }
        write_json(out / "DONE.json", result)
        return result
    finally:
      for sig, handler in old_signals.items():
        signal.signal(sig, handler)


def calibrate(plan, policy, angle, bank, device):
  modules = grouped_parameters(policy)
  store = SequenceStore(plan.records, angle)
  fk = HandKinematics().to(device)
  history = None
  for cursor, n in enumerate(plan.amounts[:32]):
    windows, selected = plan.selection("D2", cursor)
    batch = store.window(windows, selected, device, plan.meta["bptt_steps"])
    history = reset_new_lanes(history, batch, windows[:, 1] == 0)
    output, history, *_ = joint_chunk(
      policy, batch, history, kinematic_bptt=KINEMATIC_BPTT
    )
    history = history.detach()
    if not n:
      continue
    terms, _, counts = supervised_terms(
      policy,
      fk,
      output,
      batch,
      mixture=True,
      task_weighted=False,
      temporal=True,
    )
    if not sum(int(value) for value in counts.values()):
      continue
    base = sum(terms[key] * value for key, value in component_weights("D1", {}).items())
    base_kin = norm(torch.autograd.grad(base, modules["kinematic"], retain_graph=True))
    temp_kin = norm(
      torch.autograd.grad(terms["temporal"], modules["kinematic"], retain_graph=True)
    )
    control = norm(
      torch.autograd.grad(terms["action"], modules["control"], retain_graph=True)
    )
    indices = bank.select(1, plan.meta["seed"])
    responses, _ = response_objectives(policy, bank.batch(indices))
    response_norms = {
      key: norm(torch.autograd.grad(loss, modules["control"], retain_graph=True))
      for key, loss in responses.items()
    }
    if min(base_kin, temp_kin, control, *response_norms.values()) <= 0:
      continue
    sizes = [base_kin, temp_kin, control, *response_norms.values()]
    if not np.isfinite(sizes).all():
      raise ValueError("Loss gradient calibration is nonfinite")
    return (
      {"temporal": 0.15 * base_kin / temp_kin}
      | {key: 0.05 * control / value for key, value in response_norms.items()},
      {
        "paired_context_batch": cursor,
        "temporal_axis_pairs": {k: int(v) for k, v in counts.items()},
        "kinematic_base_gradient": base_kin,
        "temporal_gradient_before_weighting": temp_kin,
        "control_base_action_gradient": control,
        "response_gradients_before_weighting": response_norms,
        "response_rows": indices.tolist(),
        "temporal_ratio": 0.15,
        "response_ratio_per_family": 0.05,
      },
    )
  raise ValueError(
    "No eligible batch for matched temporal/response gradient calibration"
  )


def verify_task_gradient(policy, output, batch):
  mask = batch["action_mask"] & (batch["loss_mask"] & batch["dagger"])[..., None]
  act, target, weight = (
    output.acceleration,
    batch["action"],
    batch["task_weight"].detach(),
  )
  ordinary = dagger_action(act, target, mask, policy.a_scale, torch.ones_like(weight))
  weighted = dagger_action(act, target, mask, policy.a_scale, weight)
  (original,) = torch.autograd.grad(ordinary, act, retain_graph=True)
  (changed,) = torch.autograd.grad(weighted, act, retain_graph=True)
  valid = mask.any(-1)
  scale = weight * valid.sum() / (weight * valid).sum().clamp_min(1)
  torch.testing.assert_close(changed, original * scale[..., None], rtol=1e-4, atol=1e-8)
  if bool(original[~mask].abs().any()) or bool(changed[~mask].abs().any()):
    raise ValueError("Task weighting reached an invalid supervision element")
  return {
    "weighted_valid_ticks": int(((weight > 1) & valid).sum()),
    "weight_min": float(weight[valid].min()) if bool(valid.any()) else None,
    "weight_max": float(weight[valid].max()) if bool(valid.any()) else None,
    "max_gradient_change": float((changed - original).abs().max()),
    "invalid_axes_zero": True,
  }


def profile(plan, policy, angle, bank, recipe, requested, *, updates, check_paths=True):
  device = recipe["device"]
  fk = HandKinematics().to(device)
  module_parameters = grouped_parameters(policy)
  trainable = tuple(p for group in module_parameters.values() for p in group)
  before = {
    name: value.detach().cpu().clone() for name, value in policy.state_dict().items()
  }
  store = SequenceStore(plan.records, angle)
  result = {}
  expected_paths = {
    "ik": ("kinematic",),
    "elbow": ("kinematic",),
    "elbow_unit": ("kinematic",),
    "fk_position": ("kinematic",),
    "fk_rotation": ("kinematic",),
    "ref_q": ("kinematic", "reference"),
    "ref_v": ("kinematic", "reference"),
    "validity": ("kinematic", "reference"),
    "ref_consistency": ("kinematic", "reference"),
    "action": MODULES,
    "temporal": ("kinematic",),
    "response_q": ("control",),
    "response_v": ("control",),
  }
  for group in requested:
    if torch.device(device).type == "cuda":
      torch.cuda.reset_peak_memory_stats(device)
    history = None
    times, checks, gradients = [], [], []
    for cursor, n in enumerate(plan.amounts):
      windows, selected = plan.selection(group, cursor)
      sync(device)
      start = perf_counter()
      batch = store.window(windows, selected, device, plan.meta["bptt_steps"])
      history = reset_new_lanes(history, batch, windows[:, 1] == 0)
      sync(device)
      after_data = perf_counter()
      if not n:
        with torch.no_grad():
          _, history, *_ = joint_chunk(
            policy, batch, history, kinematic_bptt=KINEMATIC_BPTT
          )
        continue
      policy.zero_grad(set_to_none=True)
      indices = (
        bank.select(len(times) + 1, plan.meta["seed"]) if group == "D4" else None
      )
      objective, terms, _, counts, history, output, admitted, tracking = (
        terms_and_state(
          policy,
          fk,
          batch,
          history,
          group,
          recipe["calibration"],
          bank,
          indices,
        )
      )
      if not all(bool(torch.isfinite(term)) for term in [objective, *terms.values()]):
        raise ValueError(f"Nonfinite objective in {group} preflight")
      sync(device)
      after_forward = perf_counter()
      audit_s = 0.0
      if check_paths and len(times) < 3:
        report = loss_audit(
          terms, component_weights(group, recipe["calibration"]), module_parameters
        )
        gradients.append(report)
        for module, norms in report["raw_norm"].items():
          for name, value in norms.items():
            if not np.isfinite(value) or (
              module not in expected_paths[name] and value > 1e-12
            ):
              raise ValueError(f"Unexpected {name} gradient reaching {module}: {value}")
        if group == "D5":
          checks.append(verify_task_gradient(policy, output, batch))
        sync(device)
        audit_s = perf_counter() - after_forward
      objective.backward()
      grad = float(
        torch.nn.utils.clip_grad_norm_(
          trainable, GRADIENT_CLIP, error_if_nonfinite=True
        )
      )
      module_norms = {
        name: norm(p.grad for p in values) for name, values in module_parameters.items()
      }
      sync(device)
      after_backward = perf_counter()
      actual = evidence_counts(batch, group, int(n), admitted, tracking)
      times.append(
        {
          "context_batch": cursor,
          "load_s": after_data - start,
          "forward_s": after_forward - after_data,
          "backward_and_clip_s": after_backward - after_forward - audit_s,
          "diagnostic_s": audit_s,
          "gradient_norm": grad,
          "module_gradient_norm": module_norms,
          "bc_ticks": actual["bc"]["ticks"],
          "dagger_ticks": actual["dagger"]["ticks"],
          "positive_temporal_pairs": sum(int(value) for value in counts.values()),
        }
      )
      history = history.detach()
      if len(times) == updates:
        break
    if len(times) < updates:
      raise ValueError(f"Plan contains too few actual updates for {group} profile")
    if any(
      not any(row["module_gradient_norm"][module] > 0 for row in times)
      for module in MODULES
    ):
      raise ValueError(f"A module receives no joint gradient in {group}")
    if check_paths:
      for name in component_weights(group, recipe["calibration"]):
        for module in expected_paths[name]:
          if not any(report["raw_norm"][module][name] > 0 for report in gradients):
            raise ValueError(
              f"{group} preflight did not observe {name} gradient in {module}"
            )
    if (
      group == "D5"
      and check_paths
      and not any(c["max_gradient_change"] > 0 for c in checks)
    ):
      raise ValueError("D5 weighting does not change any valid action gradient")
    report = {
      "samples": times,
      "loss_gradient_checks": gradients,
      "task_weight_checks": checks,
      "peak_cuda_allocated_bytes": peak_memory(device),
    }
    # Warm batch one includes allocator and input-cache startup.
    warm = times[1:] or times
    report["median_compute_s_per_update"] = float(
      np.median([row["forward_s"] + row["backward_and_clip_s"] for row in warm])
    )
    report["median_input_s_per_update"] = float(
      np.median([row["load_s"] for row in warm])
    )
    audits = [row["diagnostic_s"] for row in warm if row["diagnostic_s"] > 0]
    report["median_gradient_audit_s"] = float(np.median(audits)) if audits else 0.0
    result[group] = report
  if any(
    not torch.equal(value.detach().cpu(), before[name])
    for name, value in policy.state_dict().items()
  ):
    raise ValueError("No-update profile changed the loaded model")
  return result


def read_recipe(path, engineering=False):
  recipe = read(path)
  if recipe["j0_sha256"] != J0_SHA256:
    raise ValueError("Recipe does not specify frozen J0")
  for path, fingerprint in recipe["code_sha256"].items():
    if digest(Path(path)) != fingerprint:
      raise ValueError(f"Study code changed after freezing the launch recipe: {path}")
  for name in ("plan", "arm_angles", "response"):
    if digest(Path(recipe[name])) != recipe[f"{name}_sha256"]:
      raise ValueError(f"Frozen {name} fingerprint differs")
  plan = StudyPlan(recipe["plan"], engineering=engineering)
  policy = verify_j0(Path(recipe["j0"]), Path(plan.bc["normalization"])).to(
    recipe["device"]
  )
  return recipe, plan, policy


def freeze_hour_budget(plan, measured, args):
  if not plan.meta["engineering"] or plan.dagger["engineering"]:
    raise ValueError("Profile the verified formal corpus without enabling optimization")
  compute = {
    group: result["median_compute_s_per_update"]
    + result["median_gradient_audit_s"] / args.gradient_audit_period
    for group, result in measured.items()
  }
  updates = int(3600 / max(compute.values()))
  if updates < args.profile_updates:
    raise ValueError("The one-hour budget is smaller than the profiled prefix")
  folder = args.hour_budget_plan.resolve()
  write_plan(
    Path(plan.meta["bc_manifest"]),
    Path(plan.meta["dagger_manifest"]),
    folder,
    updates,
    plan.meta["lanes"],
    plan.meta["seed"],
    steps=plan.meta["bptt_steps"],
  )
  actual = StudyPlan(folder / "manifest.json")
  for key, value in plan.draw.items():
    if not np.array_equal(actual.draw[key][: len(value)], value):
      raise ValueError("Formal paired plan changes the exact profiled prefix")
  projections = {
    group: {
      "planned_updates": updates,
      "estimated_gpu_compute_s": seconds * updates,
      "estimated_compute_plus_loading_s": (
        seconds + measured[group]["median_input_s_per_update"]
      )
      * updates,
      "peak_cuda_allocated_bytes_profile": measured[group]["peak_cuda_allocated_bytes"],
    }
    for group, seconds in compute.items()
  }
  return actual, projections


def build_recipe(args):
  if min(args.gradient_audit_period, args.checkpoint_period, args.profile_updates) < 1:
    raise ValueError("Audit, checkpoint and profile periods must be positive")
  plan = StudyPlan(args.plan, engineering=True)
  policy = verify_j0(args.j0, Path(plan.bc["normalization"])).to(args.device)
  bank = ResponseBank(args.response, plan.meta["bc_sha256"], args.device)
  base = {
    "j0": str(args.j0.resolve()),
    "j0_sha256": J0_SHA256,
    "plan": str(args.plan.resolve()),
    "plan_sha256": digest(args.plan),
    "response": str(args.response.resolve()),
    "response_sha256": digest(args.response),
    "arm_angles": str(args.arm_angles.resolve()),
    "arm_angles_sha256": digest(args.arm_angles),
    "device": args.device,
    "run_root": str(args.run_root.resolve()),
    "fixed_validation": []
    if args.fixed_validation is None
    else read(args.fixed_validation),
    "gradient_audit_period": args.gradient_audit_period,
    "checkpoint_period": args.checkpoint_period,
    "weights_by_module": LEARNING_RATES,
    "adamw_weight_decay": WEIGHT_DECAY,
    "gradient_clip": GRADIENT_CLIP,
    "kinematic_bptt": KINEMATIC_BPTT,
    "normalization_sha256": plan.bc["normalization_sha256"],
    "code_sha256": {
      str(path.resolve()): digest(path)
      for path in (
        Path(__file__),
        Path("src/mjlab/tasks/mz2603_distillation/unified/joint.py"),
        Path("src/mjlab/tasks/mz2603_distillation/unified/joint_dagger_data.py"),
        Path("src/mjlab/tasks/mz2603_distillation/unified/joint_dagger_losses.py"),
        Path("src/mjlab/tasks/mz2603_distillation/unified/student_history.py"),
      )
    },
    "future_configurations": {
      "D6": {
        "combine_after_validation": [
          "temporal",
          "consistency",
          "response",
          "task_weighted",
        ]
      },
      "D7": {
        "base": "D6",
        "gradient_constraints_to_be_set_from_measured_diagnostics": True,
      },
    },
  }
  with MeasuredArmAngles(
    args.arm_angles, CONFIG / "analytic_ik_service_node.yaml"
  ) as angle:
    coefficients, evidence = calibrate(plan, policy, angle, bank, args.device)
    base["calibration"] = coefficients
    base["calibration_evidence"] = evidence
    measured = profile(
      plan,
      policy,
      angle,
      bank,
      base,
      list(STUDY_GROUPS)[1:],
      updates=args.profile_updates,
    )
  base["new_validation"] = (
    [] if args.new_validation is None else read(args.new_validation)
  )
  base["profile"] = measured
  if args.hour_budget_plan is not None:
    base["profiling_plan_sha256"] = digest(plan.path)
    plan, projections = freeze_hour_budget(plan, measured, args)
    base["plan"] = str(plan.path)
    base["plan_sha256"] = digest(plan.path)
    base["planned_cost"] = projections
  base["budget_basis"] = "matched_no_parameter_update_profile"
  base["planned_updates"] = plan.meta["updates"]
  base["engineering"] = plan.meta["engineering"]
  if digest(args.j0) != J0_SHA256:
    raise ValueError("Frozen model bytes changed during preflight")
  args.out.parent.mkdir(parents=True, exist_ok=True)
  if args.out.exists():
    raise FileExistsError(args.out)
  write_json(args.out, base)
  print(
    json.dumps(
      {
        group: {
          name: value for name, value in result.items() if name.startswith("median")
        }
        for group, result in measured.items()
      },
      indent=2,
    )
  )


def resume_test(args, recipe, plan, policy):
  if not plan.meta["engineering"] or plan.meta["updates"] > 6:
    raise ValueError("Resume tests require a bounded, independent engineering plan")
  stats = {key: getattr(policy, key).detach().cpu().clone() for key in STAT_KEYS}

  def fresh():
    torch.manual_seed(26031210)
    return UnifiedPolicy(**stats).to(recipe["device"])

  root = args.out.resolve()
  root.mkdir(parents=True, exist_ok=False)
  recipe = recipe | {
    "run_root": str(root),
    "gradient_audit_period": 128,
    "checkpoint_period": 2,
  }
  sha = digest(args.recipe)
  with MeasuredArmAngles(
    Path(recipe["arm_angles"]), CONFIG / "analytic_ik_service_node.yaml"
  ) as angle:
    first = run_group(
      recipe, sha, plan, "D1", fresh(), angle, None, root / "resumed", stop_after=1
    )
    if first["step"] != 1 or completion(root / "resumed") is not None:
      raise ValueError("The engineering interruption did not stop cleanly")
    # A process can leave an uncommitted metrics tail after the last checkpoint.
    with (root / "resumed/training_metrics.jsonl").open("ab") as log:
      log.write(b'{"engineering_uncommitted_tail":true}\n')
    left = run_group(
      recipe, sha, plan, "D1", fresh(), angle, None, root / "resumed", resume=True
    )
    right = run_group(
      recipe, sha, plan, "D1", fresh(), angle, None, root / "continuous"
    )
  a = torch.load(root / "resumed" / left["checkpoint"], weights_only=True)
  b = torch.load(root / "continuous" / right["checkpoint"], weights_only=True)
  for key in ("policy_state_dict", "causal_history", "training_exposure"):
    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
  left_optimizer, right_optimizer = a["optimizer_state_dict"], b["optimizer_state_dict"]
  assert left_optimizer["param_groups"] == right_optimizer["param_groups"]
  torch.testing.assert_close(
    left_optimizer["state"], right_optimizer["state"], rtol=0, atol=0
  )
  assert list((root / "resumed").glob("interrupted-*.jsonl"))
  assert digest(Path(recipe["j0"])) == J0_SHA256
  write_json(
    root / "verification.json",
    {
      "test_only_random_initialization": True,
      "interrupted_at_update": 1,
      "final_updates": plan.meta["updates"],
      "bitwise_parameter_optimizer_history_match": True,
      "uncommitted_log_tail_preserved": True,
      "j0_sha256_before_after": J0_SHA256,
    },
  )


def show_status(group, out):
  done = completion(out)
  if done:
    print(f"{group} complete at {done['updates']} updates")
    return
  lock = out / ".lock"
  running = False
  if lock.is_file():
    with lock.open("r") as stream:
      try:
        fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
      except BlockingIOError:
        running = True
  committed = out / "latest.json"
  saved = read(committed)["step"] if committed.exists() else 0
  metrics = out / "training_metrics.jsonl"
  last = saved
  if metrics.is_file():
    with metrics.open("rb") as stream:
      length = stream.seek(0, os.SEEK_END)
      stream.seek(max(0, length - 131072))
      lines = stream.read().splitlines()
    for line in reversed(lines):
      try:
        row = json.loads(line)
      except (UnicodeError, json.JSONDecodeError):
        continue
      if "update" in row:
        last = row["update"]
        break
  label = "running" if running else ("interrupted" if lock.is_file() else "pending")
  print(f"{group} {label}, latest logged update {last}, saved at {saved}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest="action", required=True)
  benchmark = sub.add_parser(
    "benchmark", help="Freeze scales and profile without optimizer updates"
  )
  for name in ("plan", "response", "arm-angles", "j0", "run-root", "out"):
    benchmark.add_argument(f"--{name}", type=Path, required=True)
  benchmark.add_argument("--fixed-validation", type=Path)
  benchmark.add_argument("--new-validation", type=Path)
  benchmark.add_argument("--hour-budget-plan", type=Path)
  benchmark.add_argument("--device", default="cuda:0")
  benchmark.add_argument("--gradient-audit-period", type=int, default=128)
  benchmark.add_argument("--checkpoint-period", type=int, default=256)
  benchmark.add_argument("--profile-updates", type=int, default=8)
  for name in ("list", "status", "dry-run", "run", "resume", "run-all", "test-resume"):
    operation = sub.add_parser(name)
    operation.add_argument("--recipe", type=Path, required=True)
    if name in ("run", "resume", "dry-run"):
      operation.add_argument("--group", choices=tuple(STUDY_GROUPS)[1:], default="D1")
    if name == "test-resume":
      operation.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.action == "benchmark":
    build_recipe(args)
    return
  recipe = read(args.recipe)
  root = Path(recipe["run_root"])
  if args.action == "list":
    for group, meaning in STUDY_GROUPS.items():
      print(
        f"{group:3} {meaning:16} {0 if group == 'D0' else recipe['planned_updates']} updates"
      )
    return
  if args.action == "status":
    for group in tuple(STUDY_GROUPS)[1:]:
      show_status(group, root / group)
    return
  engineering = args.action == "test-resume"
  recipe, plan, policy = read_recipe(args.recipe, engineering=engineering)
  if engineering:
    resume_test(args, recipe, plan, policy)
    return
  if recipe["engineering"]:
    raise ValueError("Engineering recipes cannot enter the formal launcher")
  bank = (
    ResponseBank(recipe["response"], plan.meta["bc_sha256"], recipe["device"])
    if args.action == "run-all" or args.group == "D4"
    else None
  )
  with MeasuredArmAngles(
    Path(recipe["arm_angles"]), CONFIG / "analytic_ik_service_node.yaml"
  ) as arm:
    if args.action == "dry-run":
      result = profile(plan, policy, arm, bank, recipe, [args.group], updates=4)
      print(json.dumps(result, indent=2))
      return
    groups = tuple(STUDY_GROUPS)[1:] if args.action == "run-all" else (args.group,)
    for group in groups:
      done = completion(root / group)
      if done:
        if done["recipe_sha256"] != digest(args.recipe):
          raise ValueError(
            "Cannot reuse a completed experiment from a different recipe"
          )
        print(f"{group} already completed")
        continue
      policy = verify_j0(Path(recipe["j0"]), Path(plan.bc["normalization"])).to(
        recipe["device"]
      )
      result = run_group(
        recipe,
        digest(args.recipe),
        plan,
        group,
        policy,
        arm,
        bank,
        root / group,
        resume=args.action == "resume",
      )
      if "checkpoint" not in result:
        raise SystemExit(130)


if __name__ == "__main__":
  main()
