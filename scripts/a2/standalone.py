"""Package the hash-checked standalone distribution, P2 meshes and a runnable regression."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

z = Path(os.environ["Z"])
dst = z / "release"
out = z / "delivery/MZ2603-A2-P2-Teacher.zip"
shutil.copytree(z / "assets/P2", dst / "P2", dirs_exist_ok=True, symlinks=False)
with (
  np.load(z / "pilot06/waves/A2/D2/D2_001.npz") as w,
  np.load(z / "pilot06/targets/D2_001.npz") as p,
):
  np.savez_compressed(
    dst / "example.npz",
    poses=p["poses"][:256],
    feedback=w["body_state"][:256, :38],
    receipts=w["receipt"][:256],
  )
(
  dst / "check_example.py"
).write_text('''"""Run from the extracted directory with Python and NumPy."""
from pathlib import Path
import numpy as np
from teacher_a2 import CONTROL_NS, PoseEvent, open_teacher

with np.load(Path(__file__).with_name("example.npz")) as data, open_teacher() as (teacher, executor):
    for i, state in enumerate(data["feedback"]):
        t = i * CONTROL_NS
        event = PoseEvent(i, t, t, data["poses"][i])
        tick = teacher.teacher_tick(t, state[:19], state[19:], (event,))
        receipt = executor.execute(tick, tick.acceleration)
        teacher.commit(receipt)
        actual = np.stack((receipt.position, receipt.velocity, receipt.effort, receipt.acceleration))
        np.testing.assert_allclose(actual, data["receipts"][i], atol=1e-9, rtol=0)
        if i >= 5:
            assert (tick.reference_count == 4).all()
            assert (tick.reference_stamp_ns[:, :4] == np.arange(i-5, i-1) * CONTROL_NS).all()
print("A2 OK | 256 ticks | 5 ms | 16 axes | reference k-5 through k-2")
''')
(dst / "README.md").write_text("""# MZ2603 A2 与 P2

`teacher_a2/` 是 Linux x86_64 原生离线教师，接口和调用示例见该目录的 README。输入为 19 轴 q、v 和有时间戳的目标，输出 16 轴。
`P2/` 是配套仿真资产，包含实际 mesh、配置和校验。仿真需配合附带补丁的 mjlab 并联腰执行器、气弹簧模型和命令逻辑，单独载入 XML 只能检查模型。
在训练机的等价动态库环境下，解压并在本目录用 `sha256sum -c SHA256SUMS` 校验，再用 `python check_example.py` 回放 256 拍。依赖 NumPy、OSQP、Pinocchio、yaml-cpp 和 `teacher_a2/native_dependencies.txt` 列出的系统库。无需启动 ROS。

控制器保持目标前馈、目标构型气弹簧补偿。P2 并联腰电机速度目标保持为零。配套配置是离线教师输入，不用于直接覆盖机器人节点。脚本验证固定反馈的数值和参考节点，无法证明硬件调度实时性。
""")
files = [f for f in sorted(dst.rglob("*")) if f.is_file() and f != dst / "SHA256SUMS"]
(dst / "SHA256SUMS").write_text(
  "".join(
    f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(dst)}\n"
    for f in files
  )
)
with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as archive:
  for f in [*files, dst / "SHA256SUMS"]:
    archive.write(f, f.relative_to(dst))
with tempfile.TemporaryDirectory() as t:
  with zipfile.ZipFile(out) as archive:
    assert archive.testzip() is None
    archive.extractall(t)
  subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=t, check=True)
  subprocess.run(
    [sys.executable, "-B", "check_example.py"],
    cwd=t,
    check=True,
    env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
  )
(z / "delivery-checks" / (out.stem + ".sha256")).write_text(
  hashlib.sha256(out.read_bytes()).hexdigest() + "  " + out.name + "\n"
)
