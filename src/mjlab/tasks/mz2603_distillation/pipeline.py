"""Policy-independent 200 Hz controller transaction and trace schema."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .commands import TargetPoseBuffer
from .executor_native import NativeAccelerationExecutor
from .native import NativeController, Status, TeacherTick
from .target_completion import CompletedPoseEvent, TargetPoseCompletion


@dataclass
class ControllerPipeline:
  teacher: NativeController
  executor: NativeAccelerationExecutor
  buffer: TargetPoseBuffer
  completion: TargetPoseCompletion = field(default_factory=TargetPoseCompletion)
  last_targets: tuple[CompletedPoseEvent, ...] = field(default=(), init=False)

  def reset(self):
    self.teacher.reset()
    self.buffer.reset()
    self.completion = TargetPoseCompletion()
    self.last_targets = ()

  def advance_targets(self, decision_ns, feedback=None):
    self.last_targets = self.completion.complete(
      self.buffer.advance(decision_ns), feedback
    )
    return self.last_targets

  def step(
    self,
    decision_ns: int,
    q,
    v,
    select_action: Callable[[TeacherTick], np.ndarray] | None = None,
    *,
    feedback=None,
    feedback_stamp_ns: int | None = None,
    feedback_available_ns: int | None = None,
  ):
    events = self.advance_targets(decision_ns, feedback)
    tick = self.teacher.teacher_tick(
      decision_ns,
      q,
      v,
      events,
      feedback_stamp_ns=feedback_stamp_ns,
      feedback_available_ns=feedback_available_ns,
    )
    selected = tick.acceleration if select_action is None else select_action(tick)
    receipt = self.executor.execute(tick, selected)
    self.teacher.commit(receipt)
    return (
      receipt,
      self.record(decision_ns, events, tick, receipt, selected),
      tick.ik_events,
    )

  def record(self, decision_ns, events, tick, receipt, selected):
    preview = self.buffer.preview_slice
    return {
      "decision_ns": decision_ns,
      "sequence": tick.sequence,
      "target_event_id": events[-1].index if events else -1,
      "preview_begin": preview.start,
      "preview_end": preview.stop,
      "reference_time_ns": tick.reference_time_ns,
      "reference_count": tick.reference_count,
      "reference_stamp_ns": tick.reference_stamp_ns,
      "reference_position": tick.reference_position,
      "reference_velocity": tick.reference_velocity,
      "position_start": tick.position_start,
      "velocity_start": tick.velocity_start,
      "previous_acceleration": tick.previous_acceleration,
      "integration_start_ns": tick.start_ns,
      "integration_period_ns": tick.period_ns,
      "integration_end_ns": receipt.endpoint_ns,
      "feedback_stamp_ns": tick.feedback_stamp_ns,
      "acceleration": tick.acceleration,
      "selected_acceleration": np.asarray(selected, dtype=np.float64),
      "applied_acceleration": receipt.acceleration,
      "teacher_body_cmd": np.stack(
        (tick.position, tick.velocity, tick.effort), axis=-1
      ),
      "body_cmd": np.stack(
        (receipt.position, receipt.velocity, receipt.effort), axis=-1
      ),
      "status": tick.status,
      "command_valid": tick.command_valid,
      "label_valid": (tick.status == Status.TRACKING) & tick.command_valid,
    }
