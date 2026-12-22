"""MZ2603 A2 streaming teacher, independent of the rest of mjlab."""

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
  "analytic_ik_service_node.yaml": "6b758b0fb2293403d56933b7068c98fb9aed4ee3ef48964e02ca44830aefd2a4",
  "controller.yaml": "cba7827dd8a6a73f39e37705481633d4edbeaa0cbdd0ad5e2af6032d80c8d62e",
  "robot.urdf": "9e2f69122d796f041c0a77e8fed311943a3eb430a65b6b318a26fb6365a04f9d",
}
_LIBS = {
  "libmz2603_acceleration_executor.so": "94e3270097741cc82074e8926ebdb497cb0aadc7f573338ac80a9081dc927dd2",
  "libmz2603_distillation_native.so": "81a2489724629e4f280428c2277507799a659f2f9263e1a366101ce2e13e6ee9",
}


@contextmanager
def open_teacher(
  *, origin_ns: int = 1_000_000_000, library_dir: str | Path | None = None
):
  """Open the A2 teacher and its matching target-feedforward executor."""
  libs = (
    Path(library_dir) if library_dir is not None else _ROOT / "artifacts" / "native"
  )
  solver = libs / "libmz2603_distillation_native.so"
  executor = libs / "libmz2603_acceleration_executor.so"
  for path in (solver, executor):
    if not path.is_file():
      raise FileNotFoundError(f"Unpack the native directory. Missing {path}")
    if sha256(path.read_bytes()).hexdigest() != _LIBS[path.name]:
      raise ValueError(f"Changed A2 library {path.name}")
  for name, digest in _ASSETS.items():
    if sha256((_CONFIG / name).read_bytes()).hexdigest() != digest:
      raise ValueError(f"Changed A2 asset {name}")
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
