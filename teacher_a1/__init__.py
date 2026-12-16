"""MZ2603 A1 streaming teacher, independent of the rest of mjlab."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from .commands import CONTROL_NS, JOINT_NAMES, PUBLIC_JOINT_NAMES, PoseEvent
from .executor_native import NativeAccelerationExecutor
from .native import IK_COMMIT, ExecutionReceipt, NativeController, Status, TeacherTick

__all__ = [
  "CONTROL_NS",
  "IK_COMMIT",
  "JOINT_NAMES",
  "PUBLIC_JOINT_NAMES",
  "ExecutionReceipt",
  "PoseEvent",
  "Status",
  "TeacherTick",
  "open_teacher",
]

_ROOT = Path(__file__).resolve().parent
_CONFIG = _ROOT / "config"
_ASSETS = {
  "analytic_ik_service_node.yaml": "428b5f243d0c4a0f0b8470fcf39d17747ee66945bf64534d6436846580673901",
  "controller.yaml": "2e083a5d4b96aa8b1ae1ffccdef4a7123ce7f32e4df26930bcd25f48f118e4ca",
  "robot.urdf": "9e2f69122d796f041c0a77e8fed311943a3eb430a65b6b318a26fb6365a04f9d",
}


@contextmanager
def open_teacher(
  *, origin_ns: int = 1_000_000_000, library_dir: str | Path | None = None
):
  """Open the A1 teacher and its matching target-feedforward executor."""
  libs = (
    Path(library_dir) if library_dir is not None else _ROOT / "artifacts" / "native"
  )
  solver = libs / "libmz2603_distillation_native.so"
  executor = libs / "libmz2603_acceleration_executor.so"
  for path in (solver, executor):
    if not path.is_file():
      raise FileNotFoundError(f"Build teacher_a1 with CMake first. Missing {path}")
  for name, digest in _ASSETS.items():
    if sha256((_CONFIG / name).read_bytes()).hexdigest() != digest:
      raise ValueError(f"Changed A1 asset {name}")
  ik = _CONFIG / "analytic_ik_service_node.yaml"
  controller = _CONFIG / "controller.yaml"
  urdf = _CONFIG / "robot.urdf"
  with (
    NativeController(solver, ik, controller, urdf, origin_ns=origin_ns) as teacher,
    NativeAccelerationExecutor(executor, controller, urdf) as actuator,
  ):
    if teacher.playback_delay_ns != 25_000_000 or teacher.ik_offset_ns != 0:
      raise ValueError("Expected a 25 ms buffer and unchanged source timestamps")
    yield teacher, actuator
