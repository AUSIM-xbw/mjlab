"""Single-decision supervision from genuinely executed Teacher recovery."""

import numpy as np

from ..native import Status
from .dagger_supervision import counterfactual_targets, verify_trajectory_clocks
from .observation import DT, SLICES, TICKS_NS, N


def recovery_targets(actor, expert, events):
  """Validate ownership and use pre-limiter actions on Teacher tracking axes."""
  observed = actor | {
    dst: actor[src]
    for dst, src in (
      ("shadow_receipt_committed", "teacher_receipt_committed"),
      ("raw_target_valid", "student_raw_target_valid"),
      ("feedback_fresh", "student_feedback_fresh"),
    )
  }
  verify_trajectory_clocks(observed, expert)
  owner = actor["owner"]
  student = owner == "student"
  recovery = owner == "teacher_recovery"
  if (
    owner.shape != (len(actor["decision_ns"]),)
    or not student[0]
    or not (student | recovery).all()
    or not np.array_equal(owner[1:], actor["next_owner"][:-1])
  ):
    raise ValueError("Executed recovery has an invalid ownership sequence")

  proposal = expert["teacher_counterfactual_a"]
  enabled = (
    recovery[:, None]
    & expert["teacher_command_valid"][:, None]
    & np.isin(expert["teacher_status"], (Status.TRACKING, Status.BRAKING))
    & (expert["teacher_integration_period_ns"] == TICKS_NS)
    & np.isfinite(proposal)
  )
  tracking = enabled & (expert["teacher_status"] == Status.TRACKING)
  pre = actor["observation_482"][:, SLICES["command_v"]]
  # The native router brakes with the fp64 nominal velocity, before limiting.
  native_v = np.vstack((np.zeros(N), actor["body_cmd"][:-1, :, 1]))
  expected = np.where(
    student[:, None],
    actor["student_selected_acceleration"],
    np.where(enabled, proposal, -native_v / DT),
  )
  if not (
    np.array_equal(pre, native_v.astype(np.float32))
    and np.array_equal(actor["teacher_control_axes"], enabled)
    and np.array_equal(actor["teacher_tracking_axes"], tracking)
    and np.array_equal(expert["executed_teacher_recovery_mask"], enabled)
    and np.array_equal(
      expert["executed_teacher_recovery_a"], actor["applied_acceleration"]
    )
    and np.array_equal(actor["actual_selected_acceleration"], expected)
    and np.array_equal(
      actor["applied_owner"],
      np.where(
        student,
        "student",
        np.where(enabled.any(1), "teacher_recovery", "recovery_brake"),
      ),
    )
  ):
    raise ValueError("Native recovery proposal, selected command, or receipt disagrees")

  targets = counterfactual_targets(
    observed, expert, events, verify_ik=True, recorded_rows=student
  )
  # Hold and brake remain router decisions. The learned target uses the
  # tracking proposal only where the Teacher owned the executed action.
  targets["action_mask"] &= tracking
  usable = targets["action_mask"].any(1)
  for key in ("ik_mask", "elbow_mask"):
    targets[key] &= usable[:, None]
  targets["reference_valid"] &= usable[:, None, None]
  targets["reference_supervise"] &= usable
  return targets
