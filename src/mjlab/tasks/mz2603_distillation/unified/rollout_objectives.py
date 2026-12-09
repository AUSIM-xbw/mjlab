"""Receipt-provenanced nominal rollout and command FK training objectives."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ..commands import FRAME_NAMES
from ..native import Status
from .dataset import CONTRACT, DATA_CONTRACT, TEACHER_COMMIT
from .joint import nominal_objectives
from .labels import TEACHER_PLAYBACK_NS
from .losses import fk_pair_losses, task_fk_losses
from .observation import DT, JOINT_NAMES, TICKS_NS, N

ROLLOUT_HORIZONS = (4, 10, 20, 40)
COMMAND_DELAY_NS = TEACHER_PLAYBACK_NS
MAX_SOURCE_GAP_NS = 40_000_000


def sha256(path):
  with path.open("rb") as file:
    return hashlib.file_digest(file, "sha256").hexdigest()


def teacher_receipts(data):
  """Audit executed receipts and incoming history using their native 5 ms clocks."""
  now = data["decision_ns"]
  q, v, a = (data[k] for k in ("command_q", "command_v", "applied_acceleration"))
  q0, v0, prev_a = (data[k] for k in ("mpc_start_q", "mpc_start_v", "mpc_previous_a"))
  start, end = (data[k] for k in ("mpc_start_ns", "mpc_endpoint_ns"))
  receipt_ns = data["body_state_ns"][1:]
  if (
    not len(now)
    or not np.array_equal(now, np.arange(len(now), dtype=np.int64) * TICKS_NS)
    or not np.array_equal(data["body_state_ns"], np.r_[now, now[-1] + TICKS_NS])
    or data["status"].shape != (len(now), N)
  ):
    raise ValueError("Expected an independently executed 5 ms Teacher sequence")
  clock = receipt_ns - COMMAND_DELAY_NS
  same_q = np.isclose(q, q0 + DT * v0 + 0.5 * DT**2 * a, atol=1e-9, rtol=0)
  same_v = np.isclose(v, v0 + DT * a, atol=1e-9, rtol=0)
  genuine = (
    data["action_mask"]
    & (data["status"] == int(Status.TRACKING))
    & (data["mpc_period_ns"] == TICKS_NS)
    & (start == clock[:, None] - TICKS_NS)
    & (end == clock[:, None])
    & same_q
    & same_v
  ).all(axis=1)
  genuine &= np.isfinite(np.stack((q, v, a, q0, v0, prev_a))).all(axis=(0, 2))
  genuine &= data.get("native_command_valid", np.ones(len(now), dtype=bool))
  joint_link = (
    (start[1:] == end[:-1])
    & np.isclose(q0[1:], q[:-1], atol=1e-9, rtol=0)
    & np.isclose(v0[1:], v[:-1], atol=1e-9, rtol=0)
    & np.isclose(prev_a[1:], a[:-1], atol=1e-9, rtol=0)
  )
  link = np.r_[False, joint_link.all(axis=1)]
  return genuine, link, clock


def align_source_targets(stamps, arrivals, poses, valid, now, source_ns):
  """Sample the exact label clock from the unmodified original source stream."""
  if (
    stamps.ndim != 1
    or not len(stamps)
    or arrivals.shape != stamps.shape
    or poses.shape != (len(stamps), 2, 7)
    or valid.shape != (len(stamps), 2)
    or np.any(np.diff(stamps) <= 0)
    or np.any(arrivals < stamps)
    or now.shape != source_ns.shape
    or now.ndim != 1
    or np.any(source_ns > now)
  ):
    raise ValueError(
      "Expected ordered original hand targets in the decision clock domain"
    )
  right = np.searchsorted(stamps, source_ns, side="left")
  inside = (source_ns >= stamps[0]) & (right < len(stamps))
  right = np.minimum(right, len(stamps) - 1)
  exact = source_ns == stamps[right]
  left = np.where(exact, right, np.maximum(right - 1, 0))
  span = stamps[right] - stamps[left]
  usable = inside & (span <= MAX_SOURCE_GAP_NS)
  usable &= np.maximum(arrivals[right], arrivals[left]) <= now
  pose_valid = valid.astype(bool) & np.isfinite(poses).all(axis=-1)
  pose_valid &= np.linalg.norm(poses[..., 3:], axis=-1) > 1e-8
  keep = usable[:, None] & pose_valid[left] & pose_valid[right]
  position = np.zeros((len(now), 2, 3), dtype=np.float32)
  rotation = np.broadcast_to(np.eye(3, dtype=np.float32), (len(now), 2, 3, 3)).copy()
  rows, hands = np.nonzero(keep)
  if len(rows):
    t = ((source_ns[rows] - stamps[left[rows]]) / np.maximum(span[rows], 1))[:, None]
    first, second = poses[left[rows], hands], poses[right[rows], hands]
    position[rows, hands] = first[:, :3] + t * (second[:, :3] - first[:, :3])
    a, b = Rotation.from_quat(first[:, 3:]), Rotation.from_quat(second[:, 3:])
    interpolated = a * Rotation.from_rotvec(t * (a.inv() * b).as_rotvec())
    rotation[rows, hands] = interpolated.as_matrix()
  return position, rotation, keep


class TeacherRolloutLabels:
  """Read only complete audited Teacher recordings, binding each input by SHA-256."""

  def __init__(self, pack_manifest: Path):
    content = pack_manifest.read_bytes()
    manifest = json.loads(content)
    if (
      manifest.get("data_contract") != DATA_CONTRACT
      or manifest.get("policy_contract") != CONTRACT
      or tuple(manifest.get("joint_names", ())) != JOINT_NAMES
      or manifest.get("control_period_ns") != TICKS_NS
      or manifest.get("provenance", {}).get("teacher_commit") != TEACHER_COMMIT
      or manifest.get("data_source", "teacher") != "teacher"
    ):
      raise ValueError("Nominal rollouts require the frozen executed Teacher packs")
    accepted = [
      row
      for row in manifest["episodes"]
      if row["status"] == "accepted" and row["split"] in {"train", "validation"}
    ]
    self.sources = {row["source_sha256"]: row for row in accepted}
    if len(self.sources) != len(accepted):
      raise ValueError("Teacher rollout source has conflicting pack provenance")
    self.manifest_sha256 = hashlib.sha256(content).hexdigest()

  def for_episode(self, episode):
    meta = self.sources.get(episode.source_sha256)
    if (
      meta is None
      or meta["split"] != episode.split
      or meta.get("data_source", "teacher") != "teacher"
      or episode.arrays.get("data_source", "teacher") != "teacher"
      or sha256(episode.path) != meta["sha256"]
    ):
      raise ValueError("Episode is outside the executed Teacher rollout cohort")
    metrics = meta["teacher_metrics"]
    source = Path(meta["source_input"])
    if (
      metrics["failure"] is not None
      or metrics["ticks"] != metrics["expected_ticks"]
      or metrics["ticks"] != len(episode)
      or metrics["input_sha256"] != meta["input_sha256"]
      or sha256(source) != meta["input_sha256"]
    ):
      raise ValueError("Teacher rollout does not have a complete executed source trace")
    data = episode.arrays
    genuine, link, clock = teacher_receipts(data)
    origin_ns = int(data["target_origin_ns"].item())
    with np.load(source, allow_pickle=False) as original:
      frames = tuple(original["frame_names"].tolist())
      if str(original["frame_id"].item()) != "base_link" or frames not in (
        FRAME_NAMES,
        FRAME_NAMES[:2],
      ):
        raise ValueError("Target frames must share the base_link command FK frame")
      position, rotation, valid = align_source_targets(
        original["original_target_stamp_ns"] - origin_ns,
        original["original_target_available_ns"] - origin_ns,
        original["original_poses"][:, :2],
        original["original_target_valid"][:, :2],
        data["decision_ns"],
        clock,
      )
    return {
      "command_q": data["command_q"].astype(np.float32),
      "command_v": data["command_v"].astype(np.float32),
      "genuinely_executed_teacher": genuine,
      "teacher_receipt_link": link,
      "delay_target_source_ns": clock + origin_ns,
      "delay_target_position": position,
      "delay_target_rotation": rotation,
      "delay_target_valid": valid & genuine[:, None],
    }


def rollout_objectives(
  policy, fk, receipts, batch, *, position_scale=0.05, rotation_scale=0.25
):
  """Apply nominal rollout and FK losses to differentiable post-step receipts.

  Each rollout horizon is a prefix from the supplied chunk's initial nominal
  state. Clocks/provenance and every link inside the prefix must be valid.
  The caller carries actual Student nominal state between truncated chunks.
  FK at each valid receipt can supervise a command even when an earlier
  rollout prefix was interrupted. Neither FK objective uses measured feedback.
  """
  now, active = batch["now_ns"], batch["active"]
  if (
    now.ndim != 2
    or now.shape != active.shape
    or not now.shape[1]
    or receipts.shape != (*now.shape, 3, N)
  ):
    raise ValueError("Expected nominal post-step [B,T,3,16] receipts and 5 ms clocks")
  clean = active & batch["genuinely_executed_teacher"] & batch["action_mask"].all(-1)
  edges = batch["teacher_receipt_link"][:, 1:] & (now.diff(dim=1) == TICKS_NS)
  prefix = clean & torch.cat((torch.ones_like(clean[:, :1]), edges), dim=1)
  # Teacher labels remain fixed when computing the two nominal integration losses.
  labels = batch | {
    "genuinely_executed_teacher": prefix,
    "command_q": batch["command_q"].detach(),
    "command_v": batch["command_v"].detach(),
  }
  losses = nominal_objectives(policy, receipts, labels, ROLLOUT_HORIZONS)
  q = receipts[..., 0, :]
  command_q = q[clean]
  pos, rot = fk_pair_losses(
    fk,
    command_q,
    labels["command_q"][clean],
    torch.ones_like(command_q, dtype=torch.bool),
    position_scale=position_scale,
    rotation_scale=rotation_scale,
  )
  delay_clock = batch["delay_target_source_ns"] == now + TICKS_NS - COMMAND_DELAY_NS
  delay = batch["delay_target_valid"] & (clean & delay_clock)[..., None]
  has_target = delay.any(-1)
  delayed_q = q[has_target]
  delayed_pos = delayed_rot = delayed_q.sum()
  if delayed_q.numel():
    delayed_pos, delayed_rot = task_fk_losses(
      fk,
      delayed_q,
      batch["delay_target_position"][has_target].detach(),
      batch["delay_target_rotation"][has_target].detach(),
      delay[has_target],
      position_scale=position_scale,
      rotation_scale=rotation_scale,
    )
  losses.update(
    command_fk_position=pos,
    command_fk_rotation=rot,
    delay_aware_position=delayed_pos,
    delay_aware_rotation=delayed_rot,
  )
  counts = {
    f"rollout_windows_{h}": int(prefix[:, :h].all(dim=1).sum())
    if now.shape[1] >= h
    else 0
    for h in ROLLOUT_HORIZONS
  }
  counts.update(
    command_fk_receipts=int(clean.sum()), delay_aware_hands=int(delay.sum())
  )
  return losses, counts
