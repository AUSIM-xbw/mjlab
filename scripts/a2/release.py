"""Ship a stand-alone version of the verified A2 binary pair with its own pins."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

Z = Path(os.environ["Z"])
W = Path(__file__).resolve().parents[2]


def digest(p):
  return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
  src = Z / "assets/P2"
  root = Z / "release/teacher_a2"
  dll = root / "artifacts/native"
  cfg = root / "config"
  for f in [cfg, dll]:
    f.mkdir(exist_ok=True, parents=True)
  hashes = json.loads((Z / "native/sha.json").read_text())
  for name, h in hashes.items():
    f = Z / "native" / name
    assert digest(f) == h
    shutil.copy2(f, dll / name)
  (dll / "sha.json").write_text(json.dumps(hashes, indent=2))
  for f in [
    src / "analytic_ik_service_node.yaml",
    src / "controller.yaml",
    next(src.glob("source_*.urdf")),
  ]:
    shutil.copy2(f, cfg / ("robot.urdf" if f.suffix == ".urdf" else f.name))
  for p in (W / "teacher_a1").glob("*.py"):
    s = (
      p.read_text()
      .replace("teacher_a1", "teacher_a2")
      .replace("A1", "A2")
      .replace(
        "4992b2d9a763b995baefaa13e9dd91479c8020c7",
        "6deb116bd8eb453c0e0ceeacb9c3212fd67687c8",
      )
    )
    if p.name == "__init__.py":
      s = (
        s[: s.index("_ASSETS =")]
        + "_ASSETS = "
        + repr({f.name: digest(f) for f in sorted(cfg.iterdir())})
        + "\n_LIBS = "
        + repr(hashes)
        + "\n\n\n"
        + s[s.index("@contextmanager") :]
      )
      s = s.replace(
        "Build teacher_a2 with CMake first.", "Unpack the native directory."
      ).replace(
        "  for name, digest in _ASSETS.items():",
        '    if sha256(path.read_bytes()).hexdigest() != _LIBS[path.name]: raise ValueError(f"Changed A2 library {path.name}")\n  for name, digest in _ASSETS.items():',
      )
    if p.name == "commands.py":
      s = s.replace(
        "    hands = np.asarray([left, right], dtype=np.float64)",
        """    if left is None and right is None:raise ValueError("Expected one active hand or a pair")
    for j,p in enumerate((left,right)):
      if p is None: continue
      target=np.asarray(p,dtype=np.float64)
      if target.shape!=(7,) or not np.isfinite(target).all() or np.linalg.norm(target[3:])<1e-8:raise ValueError("Malformed hand pose")
      poses[j]=target""",
      )
      s = s[: s.index("    if hands.shape")] + s[s.index("    arrival =") :]
    (root / p.name).write_text(s)
  (root / "native_dependencies.txt").write_text(
    "\n".join(
      subprocess.check_output(["ldd", str(f)], text=True) for f in dll.glob("*.so")
    )
  )
  (root / "README.md").write_text("""# MZ2603 Teacher A2

Linux x86_64。依赖 Python、NumPy 和 native_dependencies.txt 列出的动态库。将包含 teacher_a2 的目录加入 PYTHONPATH。无需 ROS 节点和 mjlab 训练框架。控制周期为 5 ms，目标戳和到达戳相对本段起点，单位为 ns。输入关节按 PUBLIC_JOINT_NAMES，输出按 JOINT_NAMES。单手停用可传 None。无新事件传空元组。每次决策后只提交一次执行回执。

```python
from teacher_a2 import open_teacher, PoseEvent, CONTROL_NS
with open_teacher() as (teacher, executor):
    for k, (q, v, events) in enumerate(frames):
        tick = teacher.teacher_tick(k * CONTROL_NS, q, v, events)
        rec = executor.execute(tick, tick.acceleration)
        teacher.commit(rec)
```

以上调用为原生教师自执行。Benchmark 和 06 的收包前置检查、预览不足时的零速保持，以及 P01 学生自身约束与回执复核，见随附实验代码。力控保持 target_feedforward，气弹簧补偿采用目标构型。仅在训练机完成离线验证。
""")
  (root / "SHA256SUMS").write_text(
    "".join(
      f"{digest(f)}  {f.relative_to(root)}\n"
      for f in sorted(root.rglob("*"))
      if f.is_file() and f.name != "SHA256SUMS"
    )
  )


if __name__ == "__main__":
  main()
