"""Opt-in simulated ownership changes for a Teacher-assisted collection."""

from dataclasses import dataclass

import numpy as np

from ..detachment import DetachmentRule
from ..executor_native import NativeAccelerationExecutor
from ..native import Status, TeacherTick
from .observation import DT, TICKS_NS, N
from .runtime import AXES, GAP_NS, StudentStep

RECOVERY_CONTRACT = "unified_teacher_assisted_recovery_v1"


@dataclass(frozen=True)
class RecoveryConfig:
  reject_events: int
  unhealthy_ticks: int
  teacher_tracking_ticks: int
  handback_ticks: int

  def __post_init__(self):
    if (
      min(
        self.reject_events,
        self.unhealthy_ticks,
        self.teacher_tracking_ticks,
        self.handback_ticks,
      )
      < 1
    ):
      raise ValueError("Recovery requires positive consecutive sample counts")


class RecoverySupervisor:
  """Observe after physics; apply ownership transitions on the next decision."""

  def __init__(self, config: RecoveryConfig, bounds: DetachmentRule):
    self.config = config
    self.bounds = bounds
    self.owner = "student"
    self.next_reason = "initial"
    self.valid_rejections = 0
    self.last_valid_ns: int | None = None
    self.contact_ticks = 0
    self.physical_limit_ticks = 0
    self.detachment_ticks = np.zeros(N, dtype=np.int32)
    self.teacher_tracking_ticks = 0
    self.clear_ticks = 0

  def observe(self, now, step: StudentStep, measured, penetration_mm, teacher_tracking):
    cfg, receipt = self.config, step.receipt
    q = measured[AXES]
    outside = np.maximum(self.bounds.lower - q, q - self.bounds.upper) > 0.001
    detached = self.bounds.axis_mask(receipt.position, receipt.velocity, q)
    self.detachment_ticks = np.where(detached, self.detachment_ticks + 1, 0)
    self.contact_ticks = self.contact_ticks + 1 if penetration_mm > 1 else 0
    self.physical_limit_ticks = self.physical_limit_ticks + 1 if outside.any() else 0
    if step.frame.event is not None and step.frame.feedback_fresh:
      self.valid_rejections = 0 if step.ik_admitted else self.valid_rejections + 1
      self.last_valid_ns = now
    elif self.last_valid_ns is None or now - self.last_valid_ns > GAP_NS:
      self.valid_rejections = 0
    self.next_reason = ""
    if self.owner == "student":
      triggers = (
        (
          self.detachment_ticks.max() >= self.bounds.sustained_ticks,
          "severe_detachment",
        ),
        (self.physical_limit_ticks >= cfg.unhealthy_ticks, "physical_limit"),
        (self.contact_ticks >= cfg.unhealthy_ticks, "self_contact"),
        (self.valid_rejections >= cfg.reject_events, "repeated_valid_target_rejection"),
      )
      self.next_reason = next((reason for active, reason in triggers if active), "")
      if self.next_reason:
        self.owner = "teacher_recovery"
        self.teacher_tracking_ticks = self.clear_ticks = 0
    else:
      self.teacher_tracking_ticks = (
        self.teacher_tracking_ticks + 1 if teacher_tracking else 0
      )
      clear = (
        teacher_tracking
        and step.mode == "tracking"
        and step.frame.feedback_fresh
        and not outside.any()
        and not detached.any()
        and penetration_mm <= 1
        and np.isfinite(measured).all()
      )
      self.clear_ticks = self.clear_ticks + 1 if clear else 0
      if (
        self.teacher_tracking_ticks >= cfg.teacher_tracking_ticks
        and self.clear_ticks >= cfg.handback_ticks
      ):
        self.owner, self.next_reason = "student", "healthy_student_ready"
        self.valid_rejections = 0
    return {
      "next_owner": self.owner,
      "transition_reason_after_tick": self.next_reason,
      "valid_rejections": self.valid_rejections,
      "consecutive_teacher_tracking": self.teacher_tracking_ticks,
      "consecutive_handback_ready": self.clear_ticks,
      "physical_limit_axes": outside,
      "outward_detachment_axes": detached,
      "severe_detachment_axes": self.detachment_ticks >= self.bounds.sustained_ticks,
      "self_contact_gt_1_mm": penetration_mm > 1,
    }


class RecoveryRouter:
  """Choose one action before native integration and return its only receipt."""

  def __init__(self, executor: NativeAccelerationExecutor):
    self.executor = executor
    self.plan: tuple[str, TeacherTick] | None = None
    self.teacher_axes = np.zeros(N, dtype=bool)
    self.tracking_axes = np.zeros(N, dtype=bool)
    self.applied_owner = "student"
    self.selected = np.zeros(N)

  def prepare(self, owner, tick):
    if self.plan is not None or owner not in ("student", "teacher_recovery"):
      raise RuntimeError("Invalid recovery owner or pending execution")
    self.plan = (owner, tick)

  def integrate(self, acceleration, position, velocity, now, *, sequence):
    if self.plan is None:
      raise RuntimeError("Recovery execution requires a current Teacher observation")
    owner, tick = self.plan
    self.plan = None
    if sequence != tick.sequence:
      raise ValueError(
        "Recovery decision must match the current native Teacher sequence"
      )
    self.teacher_axes = (
      (owner == "teacher_recovery")
      & tick.command_valid
      & np.isin(tick.status, (Status.TRACKING, Status.BRAKING))
      & (tick.period_ns == TICKS_NS)
      & np.isfinite(tick.acceleration)
    )
    self.tracking_axes = self.teacher_axes & (tick.status == Status.TRACKING)
    if owner == "student":
      self.selected, self.applied_owner = acceleration, "student"
    else:
      self.selected = np.where(self.teacher_axes, tick.acceleration, -velocity / DT)
      self.applied_owner = (
        "teacher_recovery" if self.teacher_axes.any() else "recovery_brake"
      )
    return self.executor.integrate(
      self.selected, position, velocity, now, sequence=sequence
    )
