"""Stateful MZ2603 acceleration execution with a per-call control period."""

import ctypes
import os
from pathlib import Path
from threading import Lock

import torch

from mjlab.asset_zoo.robots.mz2603 import POLICY_JOINT_NAMES, PUBLIC_JOINT_NAMES

from .actions import BodyCommand
from .commands import JOINT_NAMES
from .native import (
  CONTROL_NS,
  _AccelerationCommand,
  _array,
  _command,
  _DoublePtr,
  _field,
  _int64_ns,
  _urdf_bounds,
)


class _AccelerationCommand16(ctypes.Structure):
  _fields_ = [
    (name, ctypes.c_double * len(JOINT_NAMES))
    for name in ("position", "velocity", "effort", "acceleration")
  ]


class NativeAccelerationExecutor:
  """Integrate the selected action and compute feedforward with roll held at zero."""

  def __init__(
    self,
    library: Path,
    controller_config: Path,
    urdf: Path,
    *,
    control_roll: bool = False,
  ) -> None:
    self._lock = Lock()
    self._handle: int | None = None
    self._needs_seed = True
    self._dll = ctypes.CDLL(str(library.resolve()))
    self.joint_names = POLICY_JOINT_NAMES if control_roll else JOINT_NAMES
    self.body_joint_names = PUBLIC_JOINT_NAMES if control_roll else JOINT_NAMES
    self._command_type = (
      _AccelerationCommand if control_roll else _AccelerationCommand16
    )
    joint_name = "joint_name" if control_roll else "joint_name_16"
    create = "create" if control_roll else "create_16"
    step = (
      "body_cmd_from_acceleration_v2"
      if control_roll
      else "body_cmd_from_acceleration_16"
    )
    ptr = ctypes.c_void_p
    signatures = (
      ("error", (), ctypes.c_char_p),
      (joint_name, (ctypes.c_int32,), ctypes.c_char_p),
      (create, (ctypes.c_char_p, ctypes.c_char_p, _DoublePtr), ptr),
      ("destroy", (ptr,), None),
      ("reset", (ptr,), ctypes.c_int),
      (
        step,
        (ptr,)
        + (_DoublePtr,) * 3
        + (ctypes.c_int64, ctypes.POINTER(self._command_type)),
        ctypes.c_int,
      ),
    )
    for name, args, result in signatures:
      try:
        function = getattr(self._dll, f"mz2603_executor_{name}")
      except AttributeError as error:
        raise RuntimeError(
          f"{library} is missing executor entry point {name}. "
          "Rebuild mz2603_acceleration_executor."
        ) from error
      function.argtypes = args
      function.restype = result
    name_at = getattr(self._dll, f"mz2603_executor_{joint_name}")
    names = tuple(name_at(i).decode() for i in range(len(self.joint_names)))
    if names != self.joint_names:
      raise ValueError(f"Executor joint order {names} differs from the asset")
    bounds = _urdf_bounds(urdf, self.joint_names)
    create_executor = getattr(self._dll, f"mz2603_executor_{create}")
    self._step = getattr(self._dll, f"mz2603_executor_{step}")
    self._handle = create_executor(
      os.fsencode(controller_config.resolve()),
      os.fsencode(urdf.resolve()),
      bounds.ctypes.data_as(_DoublePtr),
    )
    if self._handle is None:
      self._fail()

  def _fail(self) -> None:
    raise RuntimeError(self._dll.mz2603_executor_error().decode(errors="replace"))

  def _open_handle(self) -> int:
    if self._handle is None:
      raise RuntimeError("Acceleration executor is closed")
    return self._handle

  def close(self) -> None:
    with self._lock:
      if self._handle is not None:
        self._dll.mz2603_executor_destroy(self._handle)
        self._handle = None

  def __enter__(self) -> "NativeAccelerationExecutor":
    return self

  def __exit__(self, exc_type, exc_value, traceback) -> None:
    self.close()

  def reset(self) -> None:
    """Clear the integrated state. The next executed command uses measured q/dq."""
    with self._lock:
      if self._dll.mz2603_executor_reset(self._open_handle()):
        self._fail()
      self._needs_seed = True

  def body_cmd_from_acceleration(
    self,
    a: torch.Tensor,
    body_state: tuple[torch.Tensor, torch.Tensor],
    *,
    dt_ns: int = CONTROL_NS,
  ) -> tuple[BodyCommand, torch.Tensor]:
    """Consume one control step and return its command and applied a."""
    period = _int64_ns(dt_ns, "dt_ns")
    acceleration = _array(a, (len(self.joint_names),))
    raw = self._command_type()
    with self._lock:
      handle = self._open_handle()
      q_ptr = dq_ptr = None
      if self._needs_seed:
        q, dq = (_array(value, (len(self.body_joint_names),)) for value in body_state)
        q_ptr = q.ctypes.data_as(_DoublePtr)
        dq_ptr = dq.ctypes.data_as(_DoublePtr)
      if self._step(
        handle,
        acceleration.ctypes.data_as(_DoublePtr),
        q_ptr,
        dq_ptr,
        period,
        ctypes.byref(raw),
      ):
        self._fail()
      self._needs_seed = False
    return _command((raw,)), _field((raw,), "acceleration")[0]
