"""In-process interface to the MZ2603 streaming teacher and command builder."""

import ctypes
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from operator import index
from pathlib import Path

import numpy as np
import torch

from mjlab.asset_zoo.robots.mz2603 import POLICY_JOINT_NAMES, PUBLIC_JOINT_NAMES

from .actions import BodyCommand
from .commands import JOINT_NAMES

CONTROL_NS = 5_000_000
_MPC_JOINTS = len(POLICY_JOINT_NAMES)
_BODY_JOINTS = len(PUBLIC_JOINT_NAMES)
_DoublePtr = ctypes.POINTER(ctypes.c_double)


class _TeacherFrame(ctypes.Structure):
  _fields_ = [
    ("position", ctypes.c_double * _BODY_JOINTS),
    ("velocity", ctypes.c_double * _BODY_JOINTS),
    ("effort", ctypes.c_double * _BODY_JOINTS),
    ("acceleration", ctypes.c_double * _MPC_JOINTS),
    ("position_start", ctypes.c_double * _MPC_JOINTS),
    ("velocity_start", ctypes.c_double * _MPC_JOINTS),
    ("playback", ctypes.c_int64 * _MPC_JOINTS),
    ("start", ctypes.c_int64 * _MPC_JOINTS),
    ("period", ctypes.c_int64 * _MPC_JOINTS),
    ("feedback", ctypes.c_int64 * _MPC_JOINTS),
    ("status", ctypes.c_int32 * _MPC_JOINTS),
    ("ik_stamp", ctypes.c_int64),
    ("ik_result", ctypes.c_int32),
    ("ik_admitted", ctypes.c_int32),
    ("command_valid", ctypes.c_int32),
    ("ik_reason", ctypes.c_char * 160),
  ]


class _AccelerationCommand(ctypes.Structure):
  _fields_ = [
    ("position", ctypes.c_double * _MPC_JOINTS),
    ("velocity", ctypes.c_double * _MPC_JOINTS),
    ("effort", ctypes.c_double * _MPC_JOINTS),
    ("acceleration", ctypes.c_double * _MPC_JOINTS),
  ]


class _TeacherIkDiagnostics(ctypes.Structure):
  _fields_ = [
    ("position", ctypes.c_double * _MPC_JOINTS),
    ("elbow_angle", ctypes.c_double * 2),
    ("residual", (ctypes.c_double * 2) * 2),
  ]


@dataclass
class TeacherIkDiagnostics:
  position: torch.Tensor
  elbow_angle: torch.Tensor
  residual: torch.Tensor


@dataclass
class TeacherTick:
  command: BodyCommand
  command_valid: torch.Tensor
  acceleration: torch.Tensor
  position_start: torch.Tensor
  velocity_start: torch.Tensor
  reference_time_ns: torch.Tensor
  integration_start_ns: torch.Tensor
  integration_period_ns: torch.Tensor
  feedback_stamp_ns: torch.Tensor
  status: torch.Tensor
  ik_result: torch.Tensor
  ik_stamp_ns: torch.Tensor
  ik_admitted: torch.Tensor
  ik_reason: tuple[str, ...]
  ik_diagnostics: TeacherIkDiagnostics | None = None


def _int64_ns(value: int, name: str) -> int:
  value = index(value)
  if not -(1 << 63) <= value < 1 << 63:
    raise OverflowError(f"{name} must fit int64")
  return value


def _array(value: torch.Tensor, shape: tuple[int, ...]) -> np.ndarray:
  if tuple(value.shape) != shape:
    raise ValueError(f"Expected shape {shape}, got {tuple(value.shape)}")
  return np.ascontiguousarray(value.detach().cpu().numpy(), dtype=np.float64)


def _field(results, name: str) -> torch.Tensor:
  return torch.from_numpy(np.stack([np.asarray(getattr(row, name)) for row in results]))


def _command(results) -> BodyCommand:
  return BodyCommand(
    *(_field(results, key) for key in ("position", "velocity", "effort"))
  )


def _urdf_bounds(
  urdf: Path, joint_names: tuple[str, ...] = POLICY_JOINT_NAMES
) -> np.ndarray:
  limits = {
    joint.attrib["name"]: joint.find("limit")
    for joint in ET.parse(urdf).getroot().findall("joint")
  }
  bounds = []
  for name in joint_names:
    limit = limits.get(name)
    if limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib:
      raise ValueError(f"Missing position bounds for {name} in {urdf}")
    bounds.append((float(limit.attrib["lower"]), float(limit.attrib["upper"])))
  return np.asarray(bounds, dtype=np.float64)


class NativeController:
  def __init__(
    self,
    library: Path,
    ik_config: Path,
    controller_config: Path,
    urdf: Path,
    num_envs: int,
  ) -> None:
    if num_envs < 1:
      raise ValueError("Expected at least one trajectory")
    self._dll = ctypes.CDLL(str(library.resolve()))
    ptr = ctypes.c_void_p
    tick = ctypes.c_int64
    number = ctypes.c_int
    signatures = (
      ("error", (), ctypes.c_char_p),
      ("joint_name", (number,), ctypes.c_char_p),
      ("create_stream", (ctypes.c_char_p,) * 3 + (_DoublePtr,), ptr),
      ("destroy", (ptr,), None),
      ("reset", (ptr,), number),
      ("playback_delay", (ptr,), ctypes.c_double),
      ("ik_offset", (ptr,), tick),
      ("solver_workers", (ptr,), number),
      (
        "teacher_tick",
        (
          ptr,
          tick,
          _DoublePtr,
          _DoublePtr,
          _DoublePtr,
          tick,
          ctypes.POINTER(_TeacherFrame),
        ),
        number,
      ),
      (
        "body_cmd_from_acceleration",
        (
          ptr,
          _DoublePtr,
          _DoublePtr,
          _DoublePtr,
          tick,
          tick,
          ctypes.POINTER(_AccelerationCommand),
        ),
        number,
      ),
      ("torque", (ptr,) + (_DoublePtr,) * 4, number),
    )
    for name, arguments, result in signatures:
      try:
        function = getattr(self._dll, f"mz2603_{name}")
      except AttributeError as error:
        raise RuntimeError(
          f"{library} is missing mz2603_{name}. Rebuild the offline MZ2603 library."
        ) from error
      function.argtypes = arguments
      function.restype = result
    self._read_ik_diagnostics = getattr(
      self._dll, "mz2603_teacher_ik_diagnostics", None
    )
    if self._read_ik_diagnostics is not None:
      self._read_ik_diagnostics.argtypes = (ptr, ctypes.POINTER(_TeacherIkDiagnostics))
      self._read_ik_diagnostics.restype = None
    native_names = tuple(
      self._dll.mz2603_joint_name(i).decode() for i in range(_BODY_JOINTS)
    )
    if native_names != PUBLIC_JOINT_NAMES:
      raise ValueError(f"Native joint order {native_names} differs from the asset")
    self._handles: list[int] = []
    self.default_roll = torch.zeros((num_envs, 1))
    files = tuple(
      os.fsencode(path.resolve()) for path in (ik_config, controller_config, urdf)
    )
    bounds = _urdf_bounds(urdf)
    try:
      for _ in range(num_envs):
        handle = self._dll.mz2603_create_stream(
          *files, bounds.ctypes.data_as(_DoublePtr)
        )
        if not handle:
          self._fail()
        self._handles.append(handle)
      self.playback_delay_ns = round(self._dll.mz2603_playback_delay(handle) * 1e9)
      self.ik_offset_ns = self._dll.mz2603_ik_offset(handle)
      self.solver_workers = self._dll.mz2603_solver_workers(handle)
      offset = self.playback_delay_ns + self.ik_offset_ns
      if offset < 0 or offset % CONTROL_NS:
        raise ValueError("The combined target offset must fit the 200 Hz sim clock")
      self.alignment_steps = offset // CONTROL_NS
    except BaseException:
      self.close()
      raise

  def _fail(self) -> None:
    raise RuntimeError(self._dll.mz2603_error().decode())

  def close(self) -> None:
    for handle in self._handles:
      self._dll.mz2603_destroy(handle)
    self._handles.clear()

  def reset(self, env_ids: torch.Tensor) -> None:
    if env_ids.ndim != 1 or env_ids.dtype not in (torch.int32, torch.int64):
      raise ValueError("env_ids must be a one-dimensional integer tensor")
    rows = env_ids.tolist()
    if any(row < 0 or row >= len(self._handles) for row in rows):
      raise IndexError("env_ids contains an unknown environment")
    for row in rows:
      if self._dll.mz2603_reset(self._handles[row]):
        self._fail()

  def teacher_tick(
    self,
    decision_ns: int,
    position: torch.Tensor,
    velocity: torch.Tensor,
    target: torch.Tensor | None = None,
    *,
    target_stamp_ns: int | None = None,
  ) -> TeacherTick:
    """Advance one control decision. Target contains hands and optional waist."""
    batch = len(self._handles)
    q = _array(position, (batch, _BODY_JOINTS))
    dq = _array(velocity, (batch, _BODY_JOINTS))
    poses = None if target is None else _array(target, (batch, 21))
    if target_stamp_ns is None:
      target_stamp_ns = decision_ns
    result = (_TeacherFrame * batch)()
    diagnostics = None
    if poses is not None and self._read_ik_diagnostics is not None:
      diagnostics = (_TeacherIkDiagnostics * batch)()
    for i, handle in enumerate(self._handles):
      pose = None if poses is None else poses[i].ctypes.data_as(_DoublePtr)
      if self._dll.mz2603_teacher_tick(
        handle,
        decision_ns,
        q[i].ctypes.data_as(_DoublePtr),
        dq[i].ctypes.data_as(_DoublePtr),
        pose,
        target_stamp_ns,
        ctypes.byref(result[i]),
      ):
        self._fail()
      if diagnostics is not None and self._read_ik_diagnostics is not None:
        self._read_ik_diagnostics(handle, ctypes.byref(diagnostics[i]))
    return TeacherTick(
      command=_command(result),
      command_valid=_field(result, "command_valid").bool(),
      acceleration=_field(result, "acceleration"),
      position_start=_field(result, "position_start"),
      velocity_start=_field(result, "velocity_start"),
      reference_time_ns=_field(result, "playback"),
      integration_start_ns=_field(result, "start"),
      integration_period_ns=_field(result, "period"),
      feedback_stamp_ns=_field(result, "feedback"),
      status=_field(result, "status"),
      ik_result=_field(result, "ik_result"),
      ik_stamp_ns=_field(result, "ik_stamp"),
      ik_admitted=_field(result, "ik_admitted").bool(),
      ik_reason=tuple(row.ik_reason.decode() for row in result),
      ik_diagnostics=TeacherIkDiagnostics(
        position=_field(diagnostics, "position"),
        elbow_angle=_field(diagnostics, "elbow_angle"),
        residual=_field(diagnostics, "residual"),
      )
      if diagnostics is not None
      else None,
    )

  def body_cmd_from_acceleration(
    self,
    acceleration: torch.Tensor,
    q_ref: torch.Tensor,
    dq_ref: torch.Tensor,
    dt_ns: int,
    *,
    start_ns: int = 0,
  ) -> tuple[BodyCommand, torch.Tensor]:
    """Integrate all 17 axes and return targets plus the acceleration applied."""
    shape = (len(self._handles), _MPC_JOINTS)
    q, dq, a = (_array(value, shape) for value in (q_ref, dq_ref, acceleration))
    result = (_AccelerationCommand * len(self._handles))()
    for i, handle in enumerate(self._handles):
      if self._dll.mz2603_body_cmd_from_acceleration(
        handle,
        q[i].ctypes.data_as(_DoublePtr),
        dq[i].ctypes.data_as(_DoublePtr),
        a[i].ctypes.data_as(_DoublePtr),
        start_ns,
        dt_ns,
        ctypes.byref(result[i]),
      ):
        self._fail()
    return _command(result), _field(result, "acceleration")

  def compute(
    self,
    q: torch.Tensor,
    dq: torch.Tensor,
    q_ref: torch.Tensor,
    dq_ref: torch.Tensor,
    ddq_ref: torch.Tensor,
  ) -> torch.Tensor:
    # Torque adapter for the existing 16-axis acceleration action term.
    del q, dq
    batch = len(self._handles)
    shape = (batch, len(JOINT_NAMES))
    roll = _array(self.default_roll, (batch, 1))
    zeros = np.zeros_like(roll)
    inputs = []
    for value, roll_value in zip(
      (q_ref, dq_ref, ddq_ref), (roll, zeros, zeros), strict=True
    ):
      compact = _array(value, shape)
      inputs.append(
        np.concatenate((compact[:, :2], roll_value, compact[:, 2:]), axis=1)
      )
    effort = np.empty((batch, _MPC_JOINTS))
    for i, handle in enumerate(self._handles):
      if self._dll.mz2603_torque(
        handle,
        *(value[i].ctypes.data_as(_DoublePtr) for value in inputs),
        effort[i].ctypes.data_as(_DoublePtr),
      ):
        self._fail()
    return torch.from_numpy(np.delete(effort, 2, axis=1)).to(q_ref)
