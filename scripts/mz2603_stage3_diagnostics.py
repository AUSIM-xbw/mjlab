"""Score each policy on frozen R8 Validation histories and existing native probes."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from mz2603_oracle_action import action_moments, describe
from mz2603_root_cause_baseline import FIXED
from mz2603_root_cause_feedback import PERTURBATIONS
from mz2603_root_cause_response_summary import constrained, scores
from mz2603_root_cause_training import R8_SHA256, STAGE, digest, read, write
from mz2603_stage3_evaluate import MANIFEST, MANIFEST_SHA256

from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES
from mjlab.tasks.mz2603_distillation.losses import policy_tick
from mjlab.tasks.mz2603_distillation.policy import PolicyOutput
from mjlab.tasks.mz2603_distillation.sequence_dataset import TraceEpisode, group_chunks
from mjlab.tasks.mz2603_distillation.stage3_losses import (
  HandKinematics,
  ResponseTargets,
  consistency_residual,
  paired_accelerations,
  rotation_distance,
)
from mjlab.tasks.mz2603_distillation.training import load_policy

N = len(JOINT_NAMES)


def add_error(total, key, error):
  e = error.double()
  if not bool(torch.isfinite(e).all()):
    raise ValueError(f"Nonfinite error for valid {key}")
  total[key] += (e.numel(), float(e.abs().sum()), float(e.square().sum()))


def track_layers(fk, out, batch, total):
  ik = batch["ik_mask"]
  add_error(total, "ik_q_rad", (out.ik_position - batch["ik_position"])[ik])
  all_axes = ik.all(-1)
  p, r = fk(out.ik_position[all_axes])
  p0, r0 = fk(batch["ik_position"][all_axes])
  for j, hand in enumerate(("left", "right")):
    add_error(
      total,
      f"ik_fk_{hand}_mm",
      1000 * torch.linalg.vector_norm(p[:, j] - p0[:, j], dim=-1),
    )
    add_error(
      total, f"ik_fk_{hand}_deg", torch.rad2deg(rotation_distance(r[:, j], r0[:, j]))
    )
  mask = batch["ref_mask"]
  add_error(total, "preview_q_rad", (out.reference_position - batch["ref_q"])[mask])
  add_error(total, "preview_v_rad_s", (out.reference_velocity - batch["ref_v"])[mask])
  adjacent = mask[..., 1:, :] & mask[..., :-1, :]
  pred = consistency_residual(out.reference_position, out.reference_velocity)[adjacent]
  label = consistency_residual(batch["ref_q"], batch["ref_v"])[adjacent]
  add_error(total, "preview_residual_error_rad_s", pred - label)
  add_error(total, "preview_residual_student_rad_s", pred)
  add_error(total, "preview_residual_teacher_rad_s", label)


def frozen_response_probes(episode, recording, by_tick, lane):
  root = STAGE / "root_cause/feedback"
  meta = read(root / f"{recording}.json")
  with np.load(root / f"{recording}.npz", allow_pickle=False) as data:
    tabs = data["native"]
    archived = data["student"][:, 0]
    for i, (tick, labels) in enumerate(meta["recording_states"]):
      by_tick[tick].append((lane, tabs[i], archived[i], labels))
    if not all(tick < episode.ticks for tick, _ in meta["recording_states"]):
      raise ValueError(
        "Frozen response perturbation falls outside the Validation trace"
      )


def response_rows(model, batch, t, prior, nominal, group):
  # The four perturbation settings already exist in the Stage 2 evidence.
  # This replays only Student, using the original blind native labels.
  axes = np.tile(np.arange(N), len(group) * len(PERTURBATIONS))
  columns = axes.reshape(-1, len(PERTURBATIONS), N)
  columns[:, 2:] += N
  deltas = np.tile(np.repeat([d for _, d in PERTURBATIONS], N), len(group))
  shape = (len(group), len(PERTURBATIONS), N, N)
  lanes = np.repeat([row[0] for row in group], len(PERTURBATIONS) * N)
  empty = np.empty(0)
  target = ResponseTargets(lanes, columns.ravel(), deltas, empty, empty)
  p, m = paired_accelerations(model, batch, t, prior, target)
  base = nominal[[row[0] for row in group]].cpu().numpy()
  return [
    (base[i], a, b, *row[1:])
    for i, (a, b, row) in enumerate(
      zip(
        p.cpu().numpy().reshape(shape),
        m.cpu().numpy().reshape(shape),
        group,
        strict=True,
      )
    )
  ]


def feedback_scores(rows):
  baseline, plus, minus, native, old_r8, labels = zip(*rows, strict=True)
  baseline, plus, minus, native, old_r8 = map(
    np.asarray, (baseline, plus, minus, native, old_r8)
  )
  result = {"states": len(rows), "coordinates": {}}
  arch = np.concatenate(
    (baseline[:, None], np.stack((plus, minus), 2).reshape(len(rows), -1, N)), 1
  )
  result["max_absolute_action_difference_from_archived_r8_rad_s2"] = float(
    np.max(abs(arch - old_r8))
  )
  for i, (field, delta) in enumerate(PERTURBATIONS):
    p = (plus[:, i] - baseline[:, None]) / delta
    m = (baseline[:, None] - minus[:, i]) / delta
    derivative = ((p + m) * 0.5).transpose(0, 2, 1)
    base, a, b = (native[:, j] for j in (0, 1 + i * 2, 2 + i * 2))
    p0, m0 = (
      (a["acceleration"] - base["acceleration"]) / delta,
      (base["acceleration"] - b["acceleration"]) / delta,
    )
    expected = (p0 + m0) * 0.5
    flags = (
      base["active_constraints"] | a["active_constraints"] | b["active_constraints"]
    )
    solved = (base["status"] == 0) & (a["status"] == 0) & (b["status"] == 0)
    valid = solved & np.isfinite(expected)
    smooth = valid & (flags == 0) & (abs(p0 - m0) <= 0.2 + 0.1 * abs(expected))
    groups = {}
    for mode in (
      "all",
      "normal",
      "small_deviation",
      "large_deviation",
      "recovering",
      "boundary",
    ):
      cohort = np.asarray([mode == "all" or mode in stratum for stratum in labels])[
        :, None
      ]
      groups[mode] = {
        "smooth": scores(derivative, expected, smooth & cohort),
        "one_sided": constrained(
          (np.diagonal(p, axis1=1, axis2=2), np.diagonal(m, axis1=1, axis2=2)),
          p0,
          m0,
          flags,
          valid,
          ~smooth & cohort,
        ),
      }
    result["coordinates"][f"{field}_{delta:g}"] = groups
  return result


@torch.inference_mode()
def diagnose(checkpoint, out, *, device="cpu"):
  sha = digest(checkpoint)
  if out.exists():
    if read(out)["checkpoint_sha256"] != sha:
      raise ValueError("Diagnostic result belongs to a different checkpoint")
    return
  if digest(MANIFEST) != MANIFEST_SHA256:
    raise ValueError("The frozen split has changed")
  membership = read(MANIFEST)["groups"]
  if not set(FIXED) <= set(membership["validation"]):
    raise ValueError("The diagnostic inputs must belong to frozen Validation")
  root = STAGE / "root_cause/oracle/B0"
  episodes = [TraceEpisode(root / str(k)) for k in FIXED]
  probes = defaultdict(list)
  for lane, (episode, rid) in enumerate(zip(episodes, FIXED, strict=True)):
    if episode.meta["provenance"]["checkpoint_sha256"] != R8_SHA256:
      raise ValueError(
        "Same-state evaluation requires the original R8 physical histories"
      )
    frozen_response_probes(episode, rid, probes, lane)
  model = load_policy(checkpoint, device)[0].eval()
  fk = HandKinematics().to(device=device, dtype=torch.float32)
  totals = defaultdict(lambda: np.zeros(3))
  feedback, state, action = [], None, None
  for batch in group_chunks(episodes, 128, device):
    if state is None:
      state = model.initial_state(batch["control"][:, 0, 48:64])
    outputs = []
    for t in range(batch["control"].shape[1]):
      prior = state
      output, state = policy_tick(model, batch, t, state)
      outputs.append(output)
      items = probes.get(batch["tick_offset"] + t)
      if items:
        feedback.extend(
          response_rows(model, batch, t, prior, output.acceleration, items)
        )
    stacked = PolicyOutput(
      **{
        name: torch.stack([getattr(row, name) for row in outputs], dim=1)
        for name in PolicyOutput.__dataclass_fields__
      }
    )
    track_layers(fk, stacked, batch, totals)
    moments = action_moments(
      stacked.acceleration.flatten(0, 1).cpu().numpy(),
      batch["action"].flatten(0, 1).cpu().numpy(),
      batch["action_mask"].flatten(0, 1).cpu().numpy(),
    )
    action = moments if action is None else action + moments
  if action is None or not feedback:
    raise ValueError("Missing frozen Validation action or response coverage")
  result = feedback_scores(feedback)
  if (
    sha == R8_SHA256
    and result["max_absolute_action_difference_from_archived_r8_rad_s2"] > 0.01
  ):
    raise ValueError(
      "Recorded R8 history did not reproduce archived response decisions"
    )
  out.parent.mkdir(parents=True, exist_ok=True)
  write(
    out,
    {
      "checkpoint_sha256": sha,
      "history_checkpoint_sha256": R8_SHA256,
      "recording_ids": FIXED,
      "same_state_action": describe(action.sum(1)),
      "same_state_layers": {
        name: {"n": int(n), "mae": float(l1 / n), "rmse": float(np.sqrt(l2 / n))}
        for name, (n, l1, l2) in totals.items()
        if n > 0
      },
      "same_state_feedback": result,
    },
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--device", default="cpu")
  a = p.parse_args()
  torch.set_num_threads(1)
  diagnose(a.checkpoint, a.out, device=a.device)


if __name__ == "__main__":
  main()
