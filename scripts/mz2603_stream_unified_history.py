"""Bound causal replay memory while preserving chronological episode row offsets."""

import numpy as np
import torch
from mz2603_measure_unified_history import (
  COLUMNS,
  evaluate,
  prepare,
  replay_block,
)

from mjlab.tasks.mz2603_distillation.unified.dataset import UnifiedEpisode
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES
from mjlab.tasks.mz2603_distillation.unified.pretraining import Metrics
from mjlab.tasks.mz2603_distillation.unified.storage import write_replay_rows

HISTORY_START = SLICES["ik_q"].start
METRIC_GROUPS = ("teacher_forced", "student_raw_candidate", "student_admitted_or_held")
DECISION_COUNTS = ("decisions", "eligible_pose_events", "student_admitted")


def episode_groups(episodes, size):
  if size is None:
    size = len(episodes)
  if size < 1:
    raise ValueError("Replay episode batch must be positive")
  for begin in range(0, len(episodes), size):
    yield episodes[begin : begin + size]


def context_rows(value, rows, device):
  selected = value[rows]
  return (
    selected
    if isinstance(selected, torch.Tensor)
    else torch.from_numpy(selected).to(device)
  )


def apply_history(observation, rows, history, selector=slice(None)):
  """Apply old full-tensor or disk-backed suffix rows to existing physical inputs."""
  if isinstance(history, torch.Tensor):
    observation[selector] = history[rows]
  else:
    observation[selector, HISTORY_START:] = context_rows(
      history, rows, observation.device
    )


@torch.inference_mode()
def streamed_history(
  policy,
  episodes,
  angle,
  device,
  size,
  output,
  *,
  block_ticks=256,
  reference=False,
  predicted_reference=False,
):
  """Replay complete ordered recordings and retain only the model-dependent suffix."""
  if block_ticks < 1:
    raise ValueError("Replay block length must be positive")
  admitted_by_episode = np.zeros(len(episodes), dtype=np.int64)
  offsets = np.cumsum([0, *(len(ep) for ep in episodes)], dtype=np.int64)

  def chunks():
    begin = 0
    for group in episode_groups(episodes, size):
      group = [
        UnifiedEpisode(
          ep.path,
          ep.split,
          ep.source_sha256,
          {key: ep.arrays[key] for key in (*COLUMNS, "state_q", "target_origin_ns")},
        )
        for ep in group
      ]
      longest = max(map(len, group))
      counts = admitted_by_episode[begin : begin + len(group)]
      group_offsets = offsets[begin : begin + len(group)]
      history = None
      for start in range(0, longest, block_ticks):
        stop = min(start + block_ticks, longest)
        batch = prepare(group, angle, device, start=start, stop=stop)
        active = batch["active"]
        candidate, _, admitted, obs, nodes, history = replay_block(
          policy,
          batch,
          keep_observations=True,
          keep_reference_inputs=reference or predicted_reference,
          history=history,
        )
        assert obs is not None
        if not torch.equal(
          obs[..., :HISTORY_START], batch["observation"][..., :HISTORY_START]
        ):
          raise RuntimeError("Sequential IK replay changed a physical or target input")
        counts += (admitted & active).sum(dim=1).cpu().numpy()
        rows = (group_offsets[:, None] + np.arange(start, stop))[active.cpu().numpy()]
        if reference or predicted_reference:
          q, elbow, valid = nodes
          if not torch.equal(admitted[active], valid[active].flatten().bool()):
            raise RuntimeError(
              "Reference admission disagrees with the current-node gate"
            )
        if predicted_reference:
          position, velocity, logits = policy.predict_reference(
            obs[active], q[active], elbow[active], valid[active]
          )
          labels = {
            "q": position.cpu().numpy(),
            "v": velocity.cpu().numpy(),
            "probability": logits.sigmoid().cpu().numpy(),
          }
        else:
          labels = {
            "observation_suffix": obs[..., HISTORY_START:][active].cpu().numpy()
          }
        if reference:
          labels.update(
            {
              "decision_ns": batch["decision_ns"][active].cpu().numpy(),
              "source_ns": batch["source_ns"][active].cpu().numpy(),
              "student_ik_candidate": candidate[active].cpu().numpy(),
              "student_ik_used": q[active].cpu().numpy(),
              "student_elbow_used": elbow[active].cpu().numpy(),
              "current_valid": valid[active].cpu().numpy(),
              "student_admitted": admitted[active].cpu().numpy(),
            }
          )
        yield rows, labels
      begin += len(group)

  arrays, digests = write_replay_rows(output, offsets, chunks())
  stats = {
    "decisions": int(offsets[-1]),
    "admitted": int(admitted_by_episode.sum()),
    "held": int(offsets[-1] - admitted_by_episode.sum()),
    "per_recording": admitted_by_episode.tolist(),
    "field_sha256": digests,
    "observation_suffix_start": HISTORY_START,
    "episode_batch": len(episodes) if size is None else size,
    "block_ticks": block_ticks,
    "matmul_precision": torch.get_float32_matmul_precision(),
  }
  return arrays, stats


def grouped_validation(policy, episodes, angle, device, size):
  """Combine validation errors with valid-element counts across replay groups."""
  counts = dict.fromkeys(DECISION_COUNTS, 0)
  merged = {key: Metrics() for key in METRIC_GROUPS}
  per_recording = []
  for group in episode_groups(episodes, size):
    metrics, _ = evaluate(policy, group, angle, device)
    for key in DECISION_COUNTS:
      counts[key] += metrics[key]
    per_recording.extend(metrics["per_recording"])
    for key, result in merged.items():
      for name, measurement in metrics[key].items():
        count, rmse = measurement["count"], measurement["rmse"]
        result.counts[name] = result.counts.get(name, 0) + count
        result.squared[name] = result.squared.get(name, 0.0) + (
          count * rmse**2 if rmse is not None else 0.0
        )
  return (
    {key: result.summary() for key, result in merged.items()}
    | counts
    | {"per_recording": per_recording}
  )
