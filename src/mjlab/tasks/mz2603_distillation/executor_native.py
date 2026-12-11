"""The only executed integration/target-feedforward path."""

import ctypes as C
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .commands import CONTROL_NS, JOINT_NAMES
from .native import (
  DoublePtr,
  ExecutionReceipt,
  Status,
  TeacherTick,
  TimePtr,
  bind,
  double_ptr,
  doubles,
  field,
  time_ptr,
  urdf_bounds,
)

N = len(JOINT_NAMES)


class _Command(C.Structure):
  _fields_ = [
    (name, C.c_double * N)
    for name in ("position", "velocity", "effort", "acceleration")
  ] + [("endpoint_ns", C.c_int64 * N)]


_FLAG_ARRAY = C.c_int32 * N
_STEP_ARGS = (
  C.c_void_p,
  DoublePtr,
  DoublePtr,
  DoublePtr,
  TimePtr,
  TimePtr,
  DoublePtr,
  DoublePtr,
  DoublePtr,
  TimePtr,
  C.POINTER(_Command),
)


@dataclass(frozen=True)
class ExecutionPreview:
  position: np.ndarray
  velocity: np.ndarray
  acceleration: np.ndarray
  endpoint_ns: np.ndarray
  flags: np.ndarray


class NativeAccelerationExecutor:
  """Apply acceleration from an explicit integration state.

  No second integrated history: each successful call returns the authoritative
  endpoint. A standalone caller can keep that state without a teacher.
  """

  def __init__(
    self,
    library: Path,
    controller_config: Path,
    urdf: Path,
    *,
    effective_limits=None,
    recovery_limit_rad=0.030,
  ):
    self.dll = C.CDLL(str(library.resolve()))
    if (
      not hasattr(self.dll, "mz2603_executor_step_16")
      or bind(self.dll, "mz2603_executor_abi_version", (), C.c_int)() != 2
    ):
      raise RuntimeError(
        "Rebuild the acceleration executor (ABI 2 with the replay clock)"
      )
    ptr = C.c_void_p
    for name, args, result in (
      ("error", (), C.c_char_p),
      ("joint_name_16", (C.c_int32,), C.c_char_p),
      ("create_16", (C.c_char_p, C.c_char_p, DoublePtr), ptr),
      ("destroy", (ptr,), None),
      ("step_16", _STEP_ARGS, C.c_int),
    ):
      bind(self.dll, "mz2603_executor_" + name, args, result)
    names = tuple(self.dll.mz2603_executor_joint_name_16(i).decode() for i in range(N))
    if names != JOINT_NAMES:
      raise ValueError(f"Executor joint order differs from MZ2603: {names}")
    bounds = urdf_bounds(urdf, JOINT_NAMES)
    create_args = (
      os.fsencode(controller_config.resolve()),
      os.fsencode(urdf.resolve()),
      double_ptr(bounds),
    )
    self.last_constraint_flags: np.ndarray | None = None
    self._step_report = None
    self._preview = None
    if effective_limits is None:
      self.handle = self.dll.mz2603_executor_create_16(*create_args)
    else:
      if not hasattr(self.dll, "mz2603_executor_create_constrained_16"):
        raise RuntimeError("Build the executor with constrained 16-axis support")
      self.last_constraint_flags = np.zeros(N, dtype=np.int32)
      flag_ptr = C.POINTER(C.c_int32)
      create = bind(
        self.dll,
        "mz2603_executor_create_constrained_16",
        (C.c_char_p, C.c_char_p, DoublePtr, DoublePtr, C.c_double),
        ptr,
      )
      self._step_report = bind(
        self.dll,
        "mz2603_executor_step_report_16",
        (*_STEP_ARGS, flag_ptr),
        C.c_int,
      )
      self._preview = bind(
        self.dll,
        "mz2603_executor_preview_16",
        (*_STEP_ARGS[:6], C.POINTER(_Command), flag_ptr),
        C.c_int,
      )
      effective = doubles(effective_limits, (N, 2))
      self.handle = create(*create_args, double_ptr(effective), recovery_limit_rad)
    if not self.handle:
      self._fail()

  def _fail(self):
    raise RuntimeError(self.dll.mz2603_executor_error().decode(errors="replace"))

  def close(self):
    if self.handle:
      self.dll.mz2603_executor_destroy(self.handle)
      self.handle = None

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()

  def execute(self, tick: TeacherTick, acceleration) -> ExecutionReceipt:
    if not tick.command_valid or np.any(tick.status == Status.INVALID):
      raise RuntimeError("No valid teacher command to execute")
    # Original hold/brake/reuse decisions are not overridable by a policy.
    period = np.ascontiguousarray(
      np.where(tick.status == Status.TRACKING, tick.period_ns, 0), dtype=np.int64
    )
    return self._execute(
      tick.sequence,
      tick.position_start,
      tick.velocity_start,
      acceleration,
      tick.start_ns,
      period,
      tick.position,
      tick.velocity,
      tick.acceleration,
      tick.endpoint_ns,
    )

  def integrate(
    self,
    acceleration,
    position_start,
    velocity_start,
    start_ns,
    *,
    sequence: int,
  ) -> ExecutionReceipt:
    """Execute a standalone 5 ms step using the selected native constraints."""
    start = np.ascontiguousarray(np.broadcast_to(start_ns, (N,)), dtype=np.int64)
    position = doubles(position_start, (N,))
    velocity = doubles(velocity_start, (N,))
    return self._execute(
      sequence,
      position,
      velocity,
      acceleration,
      start,
      np.full(N, CONTROL_NS, dtype=np.int64),
      position,
      velocity,
      np.zeros(N),
      start,
    )

  def preview(self, acceleration, position, velocity, start_ns) -> ExecutionPreview:
    """Compute an executable counterfactual with no feedforward or commit."""
    if self._preview is None:
      raise RuntimeError("Preview requires the constrained executor")
    q = doubles(position, (N,))
    v = doubles(velocity, (N,))
    a = doubles(acceleration, (N,))
    if not np.isfinite(a).all():
      raise ValueError("Expected a finite acceleration for every controlled axis")
    start = np.ascontiguousarray(np.broadcast_to(start_ns, (N,)), dtype=np.int64)
    period = np.full(N, CONTROL_NS, dtype=np.int64)
    raw, flags = _Command(), _FLAG_ARRAY()
    if self._preview(
      self.handle,
      double_ptr(q),
      double_ptr(v),
      double_ptr(a),
      time_ptr(start),
      time_ptr(period),
      C.byref(raw),
      flags,
    ):
      self._fail()
    return ExecutionPreview(
      *(
        field(raw, name)
        for name in ("position", "velocity", "acceleration", "endpoint_ns")
      ),
      np.ctypeslib.as_array(flags).copy(),
    )

  def _execute(
    self,
    sequence,
    position,
    velocity,
    acceleration,
    start,
    period,
    hold_position,
    hold_velocity,
    hold_acceleration,
    hold_endpoint,
  ) -> ExecutionReceipt:
    a = doubles(acceleration, (N,))
    if not np.isfinite(a).all():
      raise ValueError("Expected a finite acceleration for every controlled axis")
    raw = _Command()
    inputs = (
      self.handle,
      double_ptr(position),
      double_ptr(velocity),
      double_ptr(a),
      time_ptr(start),
      time_ptr(period),
      double_ptr(hold_position),
      double_ptr(hold_velocity),
      double_ptr(hold_acceleration),
      time_ptr(hold_endpoint),
      C.byref(raw),
    )
    flags = None
    if self._step_report is None:
      failed = self.dll.mz2603_executor_step_16(*inputs)
    else:
      flags = _FLAG_ARRAY()
      failed = self._step_report(*inputs, flags)
    if failed:
      self._fail()
    if flags is not None:
      self.last_constraint_flags = np.ctypeslib.as_array(flags).copy()
    return ExecutionReceipt(
      sequence,
      *(
        field(raw, name)
        for name in ("position", "velocity", "effort", "acceleration", "endpoint_ns")
      ),
    )
