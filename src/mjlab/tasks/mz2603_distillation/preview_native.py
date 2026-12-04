"""Five-waypoint preview teacher with one native context per trajectory."""

import ctypes
import os
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from threading import Lock

import torch

from mjlab.asset_zoo.robots.mz2603 import POLICY_JOINT_NAMES, PUBLIC_JOINT_NAMES

from .commands import JOINT_NAMES
from .native import (
  _MPC_JOINTS,
  CONTROL_NS,
  _array,
  _DoublePtr,
  _field,
  _int64_ns,
  _urdf_bounds,
)

TARGET_FRAMES = 5


class PreviewStatus(IntEnum):
  OK = 0
  BRAKING = 1
  INVALID_INPUT = 2
  TIME_MISMATCH = 3
  IK_FAILED = 5
  MPC_FAILED = 6


def _preview_fields(axes: int):
  return [
    ("acceleration", ctypes.c_double * axes),
    ("position_start", ctypes.c_double * axes),
    ("velocity_start", ctypes.c_double * axes),
    ("previous_acceleration", ctypes.c_double * axes),
    ("ik_position", (ctypes.c_double * axes) * TARGET_FRAMES),
    ("ik_elbow_angle", (ctypes.c_double * 2) * TARGET_FRAMES),
    ("ik_residual", ((ctypes.c_double * 2) * 2) * TARGET_FRAMES),
    ("target_stamp_ns", ctypes.c_int64 * TARGET_FRAMES),
    ("control_start_ns", ctypes.c_int64),
    ("control_end_ns", ctypes.c_int64),
    ("failure_stamp_ns", ctypes.c_int64),
    ("status", ctypes.c_int32),
    ("ik_result", ctypes.c_int32 * TARGET_FRAMES),
    ("mpc_status", ctypes.c_int32 * axes),
    ("ik_calls", ctypes.c_int32),
    ("nominal_valid", ctypes.c_int32),
    ("reason", ctypes.c_char * 160),
  ]


class _PreviewTick(ctypes.Structure):
  _fields_ = _preview_fields(_MPC_JOINTS)


class _PreviewTick16(ctypes.Structure):
  _fields_ = _preview_fields(len(JOINT_NAMES))


@dataclass
class PreviewTick:
  """One acceleration label and diagnostics for the solve at the current tick."""

  status: PreviewStatus
  reason: str
  failure_stamp_ns: int
  acceleration: torch.Tensor | None
  position_start: torch.Tensor | None
  velocity_start: torch.Tensor | None
  previous_acceleration: torch.Tensor | None
  target_stamp_ns: torch.Tensor
  control_start_ns: int
  control_end_ns: int
  ik_result: torch.Tensor
  ik_calls: int
  ik_position: torch.Tensor
  ik_elbow_angle: torch.Tensor
  ik_residual: torch.Tensor
  mpc_status: torch.Tensor


class NativePreviewTeacher:
  """Label a control interval from five poses, holding roll at zero by default."""

  def __init__(
    self,
    library: Path,
    ik_config: Path,
    controller_config: Path,
    urdf: Path,
    *,
    control_roll: bool = False,
  ) -> None:
    self._lock = Lock()
    self._handle: int | None = None
    self._dll = ctypes.CDLL(str(library.resolve()))
    self.joint_names = POLICY_JOINT_NAMES if control_roll else JOINT_NAMES
    self.body_joint_names = PUBLIC_JOINT_NAMES if control_roll else JOINT_NAMES
    self._tick_type = _PreviewTick if control_roll else _PreviewTick16
    joint_name = "joint_name" if control_roll else "joint_name_16"
    create = "create_v4" if control_roll else "create_16"
    step = "step_v5" if control_roll else "step_16"
    ptr = ctypes.c_void_p
    signatures = (
      ("error", (), ctypes.c_char_p),
      (joint_name, (ctypes.c_int32,), ctypes.c_char_p),
      (create, (ctypes.c_char_p,) * 2 + (_DoublePtr,), ptr),
      ("destroy", (ptr,), None),
      ("reset", (ptr,), ctypes.c_int),
      (
        step,
        (ptr, ctypes.c_int64)
        + (_DoublePtr,) * 4
        + (ctypes.c_int64, ctypes.POINTER(self._tick_type)),
        ctypes.c_int,
      ),
    )
    for name, args, result in signatures:
      try:
        function = getattr(self._dll, f"mz2603_preview_{name}")
      except AttributeError as error:
        raise RuntimeError(
          f"{library} is missing preview entry point {name}. "
          "Rebuild mz2603_preview_teacher."
        ) from error
      function.argtypes = args
      function.restype = result
    name_at = getattr(self._dll, f"mz2603_preview_{joint_name}")
    names = tuple(name_at(i).decode() for i in range(len(self.body_joint_names)))
    if names != self.body_joint_names:
      raise ValueError(f"Preview joint order {names} differs from the asset")
    files = tuple(
      os.fsencode(path.resolve()) for path in (ik_config, controller_config)
    )
    bounds = _urdf_bounds(urdf, self.joint_names)
    create_teacher = getattr(self._dll, f"mz2603_preview_{create}")
    self._step = getattr(self._dll, f"mz2603_preview_{step}")
    self._handle = create_teacher(*files, bounds.ctypes.data_as(_DoublePtr))
    if self._handle is None:
      self._fail()

  def _fail(self) -> None:
    raise RuntimeError(self._dll.mz2603_preview_error().decode(errors="replace"))

  def _open_handle(self) -> int:
    if self._handle is None:
      raise RuntimeError("Preview teacher is closed")
    return self._handle

  def close(self) -> None:
    with self._lock:
      if self._handle is not None:
        self._dll.mz2603_preview_destroy(self._handle)
        self._handle = None

  def __enter__(self) -> "NativePreviewTeacher":
    return self

  def __exit__(self, exc_type, exc_value, traceback) -> None:
    self.close()

  def reset(self) -> None:
    """Clear the nominal state, tick clock and solver caches."""
    with self._lock:
      if self._dll.mz2603_preview_reset(self._open_handle()):
        self._fail()

  def preview_step(
    self,
    t_ns: int,
    body_state: tuple[torch.Tensor, torch.Tensor],
    target_pose_5: torch.Tensor,
    a_prev_applied: torch.Tensor | None,
    *,
    dt_ns: int = CONTROL_NS,
  ) -> PreviewTick:
    """Advance the preceding interval, then plan over [t_ns, t_ns + dt_ns)."""
    now = _int64_ns(t_ns, "Control timestamp")
    period = _int64_ns(dt_ns, "dt_ns")
    q, dq = (_array(value, (len(self.body_joint_names),)) for value in body_state)
    target = _array(target_pose_5, (TARGET_FRAMES, 2, 7))
    previous = (
      _array(a_prev_applied, (len(self.joint_names),))
      if a_prev_applied is not None
      else None
    )
    raw = self._tick_type()
    with self._lock:
      if self._step(
        self._open_handle(),
        now,
        q.ctypes.data_as(_DoublePtr),
        dq.ctypes.data_as(_DoublePtr),
        target.ctypes.data_as(_DoublePtr),
        previous.ctypes.data_as(_DoublePtr) if previous is not None else None,
        period,
        ctypes.byref(raw),
      ):
        self._fail()

    def tensor(name: str) -> torch.Tensor:
      return _field((raw,), name)[0]

    status = PreviewStatus(raw.status)
    ready = status in (PreviewStatus.OK, PreviewStatus.BRAKING)
    return PreviewTick(
      status=status,
      reason=raw.reason.decode(errors="replace"),
      failure_stamp_ns=raw.failure_stamp_ns,
      acceleration=tensor("acceleration") if ready else None,
      position_start=tensor("position_start") if raw.nominal_valid else None,
      velocity_start=tensor("velocity_start") if raw.nominal_valid else None,
      previous_acceleration=tensor("previous_acceleration")
      if raw.nominal_valid
      else None,
      target_stamp_ns=tensor("target_stamp_ns"),
      control_start_ns=raw.control_start_ns,
      control_end_ns=raw.control_end_ns,
      ik_result=tensor("ik_result"),
      ik_calls=raw.ik_calls,
      ik_position=tensor("ik_position"),
      ik_elbow_angle=tensor("ik_elbow_angle"),
      ik_residual=tensor("ik_residual"),
      mpc_status=tensor("mpc_status"),
    )
