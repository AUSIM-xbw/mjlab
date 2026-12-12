"""Same-state labels and ownership for corrected DAgger capture."""

from dataclasses import dataclass

import numpy as np

from ..native import Status
from .observation import DT, SLICES, TICKS_NS, N
from .recovery import RecoveryRouter
from .runtime import AXES, GAP_NS

CAPTURE_CONTRACT = "mz2603-corrected-dagger-fixed-observation-v1"


@dataclass(frozen=True)
class CaptureRules:
  nominal_tolerance_rad: float
  persistent_nominal_ticks: int
  repeated_reject_events: int
  active_hold_ticks: int
  unhealthy_ticks: int
  clear_ticks: int
  max_teacher_ticks: int
  max_takeovers: int
  branch_margin_rad: float
  elbow_cosine_min: float
  action_position_scale_rad: float
  action_velocity_weight: float
  minimum_action_improvement: float

  def __post_init__(self):
    positive = (
      self.nominal_tolerance_rad,
      self.persistent_nominal_ticks,
      self.repeated_reject_events,
      self.active_hold_ticks,
      self.unhealthy_ticks,
      self.clear_ticks,
      self.max_teacher_ticks,
      self.max_takeovers,
      self.branch_margin_rad,
      self.action_position_scale_rad,
      self.action_velocity_weight,
      self.minimum_action_improvement,
    )
    if not (
      np.isfinite(positive).all()
      and min(positive) > 0
      and 0 <= self.elbow_cosine_min <= 1
      and self.clear_ticks <= self.max_teacher_ticks
    ):
      raise ValueError("Invalid recovery or action-supervision thresholds")


def elbow_similarity(first, second):
  pairs = first.reshape(2, 2), second.reshape(2, 2)
  lengths = np.linalg.norm(pairs[0], axis=1) * np.linalg.norm(pairs[1], axis=1)
  return np.sum(pairs[0] * pairs[1], axis=-1) / np.maximum(lengths, 1e-8)


def branch_compatibility(obs, labels, lower, upper, vmax, rules, geometry):
  """The Teacher's native IK result is an event label, not a history override."""
  q, elbow = labels["teacher_ik_q"], labels["teacher_ik_elbow"]
  if not (labels["teacher_ik_mask"].all() and labels["teacher_elbow_mask"].all()):
    return "missing_full_ik_event"
  previous = obs[SLICES["ik_q"]][-N:]
  prior_angle = obs[SLICES["elbow"]]
  dt = float(obs[SLICES["ik_dt"]][0])
  if not np.isfinite(q).all() or not np.isfinite(elbow).all():
    return "nonfinite_ik"
  if np.any((q < lower - 1e-7) | (q > upper + 1e-7)):
    return "position_ik"
  jump = np.maximum(vmax * dt, 0.60 if obs[SLICES["initializing"]][0] else 0.15)
  if np.any(np.abs(q - previous) > jump):
    return "continuous_ik"
  if np.any(elbow_similarity(elbow, prior_angle) < rules.elbow_cosine_min):
    return "elbow_branch"
  if geometry.clearance(q) < 0:
    return "collision_ik"
  return "compatible"


class CorrectedRoute(RecoveryRouter):
  @property
  def last_constraint_flags(self):
    flags = self.executor.last_constraint_flags
    if flags is None:
      raise RuntimeError("Corrected capture requires the constrained native executor")
    return flags


class CaptureSupervisor:
  """Take responsibility for actual physics and bound repeated recovery."""

  def __init__(self, rules, bounds, *, independent=False):
    self.independent = independent
    self.rules, self.bounds = rules, bounds
    self.owner, self.reason = "student", "initial"
    self.takeovers = self.handbacks = self.retakes = 0
    self.rejects = self.holds = self.nominal = self.unhealthy = self.clear = 0
    self.teacher_ticks = 0
    self.detached = np.zeros(N, dtype=np.int32)
    self.last_target_ns = self.last_compatible_ns = -GAP_NS - 1
    self.last_handback_ns = None
    self.failure = None

  def observe(self, now, step, feedback, penetration_mm, route, labels, compatible):
    rules, bounds, receipt = self.rules, self.bounds, step.receipt
    state = feedback[AXES]
    physical = np.maximum(bounds.lower - state, state - bounds.upper) > 0.001
    nominal = np.maximum(
      bounds.lower - receipt.position, receipt.position - bounds.upper
    )
    outside = nominal > rules.nominal_tolerance_rad
    detach = bounds.axis_mask(receipt.position, receipt.velocity, state)
    self.detached = np.where(detach, self.detached + 1, 0)
    severe = bool((self.detached >= bounds.sustained_ticks).any())
    unsafe = bool(physical.any() or penetration_mm > 1.0)
    self.unhealthy = self.unhealthy + 1 if unsafe else 0
    self.nominal = self.nominal + 1 if outside.any() else 0
    event = step.frame.event
    if event is not None and step.frame.feedback_fresh and event.raw_valid.all():
      self.last_target_ns = now
      self.rejects = 0 if step.ik_admitted else self.rejects + 1
      same_branch = (
        step.ik_admitted
        and compatible
        and np.max(np.abs(labels["teacher_ik_q"] - step.used_ik))
        <= rules.branch_margin_rad
        and np.all(
          elbow_similarity(labels["teacher_ik_elbow"], step.raw[2])
          >= rules.elbow_cosine_min
        )
      )
      self.last_compatible_ns = now if same_branch else -GAP_NS - 1
    moving_target = now - self.last_target_ns <= GAP_NS
    if not moving_target:
      self.rejects = 0
    self.holds = self.holds + 1 if moving_target and step.mode == "hold" else 0
    self.reason = ""
    if self.independent:
      # R3 visits remain Student-owned. Stop only on real execution faults,
      # retaining the preceding supervised prefix. No diagnostic can take over.
      if step.nonfinite_output:
        self.failure = "nonfinite_network_output"
      elif severe:
        self.failure = "severe_detachment"
      elif self.nominal >= rules.persistent_nominal_ticks:
        self.failure = "persistent_nominal_limit"
      elif self.unhealthy >= rules.unhealthy_ticks:
        self.failure = "persistent_physical_limit_or_contact"
    elif self.owner == "student":
      self.reason = next(
        (
          reason
          for condition, reason in (
            (severe, "severe_detachment"),
            (
              self.nominal >= rules.persistent_nominal_ticks,
              "persistent_nominal_limit",
            ),
            (self.unhealthy >= rules.unhealthy_ticks, "physical_limit_or_contact"),
            (self.rejects >= rules.repeated_reject_events, "repeated_ik_rejection"),
            (self.holds >= rules.active_hold_ticks, "holding_active_target"),
          )
          if condition
        ),
        "",
      )
      if self.reason:
        if self.takeovers >= rules.max_takeovers:
          self.failure = "repeated_teacher_takeover_limit"
        else:
          if (
            self.last_handback_ns is not None
            and now - self.last_handback_ns < 2_000_000_000
          ):
            self.retakes += 1
          self.takeovers += 1
          self.owner = "teacher_recovery"
          self.teacher_ticks = self.clear = 0
    else:
      self.teacher_ticks += 1
      healthy = (
        route.tracking_axes.all()
        and step.mode == "tracking"
        and step.frame.feedback_fresh
        and not unsafe
        and not outside.any()
        and not severe
        and now - self.last_compatible_ns <= GAP_NS
        and not (route.last_constraint_flags == 2).any()
      )
      self.clear = self.clear + 1 if healthy else 0
      if self.clear >= rules.clear_ticks:
        self.handbacks += 1
        self.last_handback_ns = now
        self.owner, self.reason = "student", "compatible_tracking_handback"
        self.rejects = self.holds = 0
      elif self.teacher_ticks >= rules.max_teacher_ticks:
        self.failure = "teacher_recovery_timeout"
    return {
      "next_owner": self.owner,
      "ownership_trigger": self.reason,
      "physical_limit_axes": physical,
      "nominal_limit_axes": outside,
      "severe_detachment_axes": self.detached >= bounds.sustained_ticks,
      "target_active": moving_target,
      "compatible_ready": now - self.last_compatible_ns <= GAP_NS,
      "consecutive_rejections": self.rejects,
      "consecutive_recovery_ready_ticks": self.clear,
    }


def executable_labels(
  now, tick, step, labels, route, owner, target_active, vmax, rules
):
  """Compare legal one-step movement toward the frozen Teacher's next knot.

  This check is axis-wise in q/v. It is neither a second Teacher nor an FK
  optimization loss. Only genuine Student visits enter D6's action objective.
  """
  q, v = tick.position_start, tick.velocity_start
  proposal = np.where(np.isfinite(tick.acceleration), tick.acceleration, -v / DT)
  preview = route.executor.preview(proposal, q, v, now)
  q1, v1 = labels["teacher_reference_q"][1], labels["teacher_reference_v"][1]
  eligible = (
    labels["teacher_counterfactual_a_mask"]
    & labels["teacher_reference_mask"][1]
    & (tick.start_ns + TICKS_NS == tick.endpoint_ns)
    & (np.abs(q1 - q) <= 2 * rules.action_position_scale_rad)
    & target_active
    & (owner == "student")
  )
  receipt = step.receipt
  cost = (
    (preview.position - q1) / rules.action_position_scale_rad
  ) ** 2 + rules.action_velocity_weight * ((preview.velocity - v1) / vmax) ** 2
  current = (
    (receipt.position - q1) / rules.action_position_scale_rad
  ) ** 2 + rules.action_velocity_weight * ((receipt.velocity - v1) / vmax) ** 2
  if owner == "teacher_recovery":
    np.testing.assert_allclose(
      receipt.acceleration[route.teacher_axes],
      preview.acceleration[route.teacher_axes],
      rtol=0,
      atol=1e-12,
    )
  return {
    "teacher_action_preview_a": preview.acceleration,
    "teacher_action_preview_q": preview.position,
    "teacher_action_preview_v": preview.velocity,
    "teacher_action_preview_endpoint_ns": preview.endpoint_ns,
    "teacher_action_preview_flags": preview.flags,
    "teacher_action_candidate_mask": eligible,
    "teacher_action_improvement": current - cost,
    "action_mask": eligible & (current - cost > rules.minimum_action_improvement),
    "executed_teacher_recovery_mask": route.teacher_axes.copy(),
    "executed_teacher_tracking_mask": route.tracking_axes.copy(),
    "teacher_host_all_axes_tracking": bool((tick.status == Status.TRACKING).all()),
  }
