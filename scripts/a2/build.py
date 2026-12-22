"""Freeze local ROS input bytes and compile only the offline A2 adapter in a new tree."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess as sp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ["Z"])
SRC = OUT / "source"
NATIVE = OUT / "native"
name = "MZ2603_V1.1"


def sha(f):
  return hashlib.sha256(f.read_bytes()).hexdigest()


def freeze():
  ROS = Path(os.environ["R"])
  pins = {}
  for d in ("mq02_kinematics", "controller", "comm_proxy", "robot_urdf"):
    repo = ROS / d
    dst = SRC / d
    dst.mkdir(exist_ok=True, parents=True)
    rev = sp.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    patch = sp.check_output(
      ["git", "diff", "HEAD", "--", "config", "src", "include"], cwd=repo
    )
    (SRC / (d + ".patch")).write_bytes(patch)
    if d == "robot_urdf":
      path = repo / "urdf" / name / "robot_description.urdf"
    else:
      path = next((repo / "config" / name).glob("*.yaml"))
      for folder in ["src", "include"]:
        if (repo / folder).exists():
          shutil.copytree(repo / folder, dst / folder, dirs_exist_ok=True)
    shutil.copy2(path, dst / path.name)
    pins[d] = dict(
      commit=rev, config=str(path), sha256=sha(path), patch=sha(SRC / (d + ".patch"))
    )
    (SRC / (d + ".sha256")).write_text(
      "".join(
        f"{sha(p)}  {p.relative_to(SRC)}\n"
        for p in sorted(dst.rglob("*"))
        if p.is_file()
      )
    )
  (SRC / "inputs.json").write_text(json.dumps(pins, indent=2))


def replace(f, a, b):
  s = f.read_text()
  assert s.count(a) == 1, (f, a)
  f.write_text(s.replace(a, b))


def build(*, frozen=False):
  stage = OUT / "runtime"
  tree = stage / "controller-ik-source"
  for folder in ["controller", "mq02_kinematics", "offline"]:
    shutil.copytree(
      ROOT / "controller-ik-source" / folder, tree / folder, dirs_exist_ok=True
    )
  shutil.copytree(
    ROOT / "configs" / "mz2603_teacher_a1",
    stage / "configs/mz2603_teacher_a1",
    dirs_exist_ok=True,
  )
  if frozen:
    # Only five translation units/headers differ from the shared offline tree.
    shutil.copytree(ROOT / "teacher_a2/native_src", tree, dirs_exist_ok=True)
    assets = OUT / "assets/P2"
    shutil.copytree(
      ROOT / "configs/mz2603_p2", assets, ignore=shutil.ignore_patterns("meshes")
    )
    (assets / "meshes").symlink_to(
      ROOT / "src/mjlab/asset_zoo/robots/mz2603/xmls/meshes", target_is_directory=True
    )
  else:
    adapt_ros(tree)
  compile_native(tree)


def adapt_ros(tree):
  core = "mq02_kinematics/src/solver/analytic_ik/express/core"
  for path in (SRC / core).rglob("*"):
    if path.is_file():
      assert sha(path) == sha(tree / path.relative_to(SRC)), path
      shutil.copyfile(path, tree / path.relative_to(SRC))
  # Use ROS's current OSQP implementation. Add the offline stateless integration method.
  test = Path("controller/validation_tests/force_preview/test_preview.cpp")
  if not (SRC / test).exists():
    (SRC / test).parent.mkdir(exist_ok=True, parents=True)
    shutil.copy2(Path(os.environ["R"]) / test, SRC / test)
  shutil.copy2(SRC / test, tree / test)
  for key in [
    "controller/src/force_control/acceleration_mpc.cpp",
    "controller/include/force_control/acceleration_mpc.h",
  ]:
    dst = tree / key
    offline = dst.read_text()
    current = (SRC / key).read_text()
    if key.endswith(".h"):
      a = "  // Execute a supplied acceleration"
      b = "  // Integrate one bounded deceleration"
      current = current.replace(b, offline[offline.index(a) : offline.index(b)] + b)
    else:
      a = "ControlInterval velocityLimitedControl("
      b = "AccelerationMpcResult AccelerationMpc::applyAcceleration("
      x = offline[offline.index(a) : offline.index("\n}", offline.index(a)) + 3]
      at = current.index("struct ControlInterval")
      at = current.index("\n};\n", at) + 4
      current = current[:at] + x + current[at:]
      y = offline[
        offline.index(b) : offline.index(
          "AccelerationMpcResult AccelerationMpc::brake("
        )
      ]
      pos = current.index("AccelerationMpcResult AccelerationMpc::brake(")
      current = current[:pos] + y + current[pos:]
    dst.write_text(current)
  # A2 has distinct teacher-owned and independently verified student receipts.
  f = tree / "controller/src/force_control/shared_trajectory.cpp"
  replace(
    f,
    "} else if (student_integrates || step.acceleration_status==AccelerationStatus::Tracking) {",
    """} else if (student_integrates) {
      const auto& begin=step.acceleration_start;
      const double dt=period*1e-9;
      if (period!=5000000 || std::abs(it->acceleration)>120.0+1e-9 ||
          std::abs(it->end.v)>joint.solver->config().max_velocity+1.e-9)
        throw std::invalid_argument("Invalid P2 independent receipt for "+joint.name);
      expected=it->end;
      expected.v=begin.v+it->acceleration*dt;
      expected.q=begin.q+dt*(begin.v+0.5*it->acceleration*dt);
      expected_a=it->acceleration;
    } else if (step.acceleration_status==AccelerationStatus::Tracking) {""",
  )
  f = tree / "offline/distillation_native.cpp"
  replace(f, 'return "A1";', 'return "A2";')
  replace(
    f,
    "4992b2d9a763b995baefaa13e9dd91479c8020c7",
    json.loads((SRC / "inputs.json").read_text())["mq02_kinematics"]["commit"],
  )


def compile_native(tree):
  deps = Path(os.environ["H"]) / "mz2603_distillation/deps/morphilog"
  sp.run(
    [
      "cmake",
      "-S",
      str(tree / "offline"),
      "-B",
      str(NATIVE),
      f"-DCMAKE_PREFIX_PATH={deps};/opt/openrobots;{Path.home()}/miniconda3",
      "-DCMAKE_BUILD_TYPE=Release",
      "-DBUILD_TESTING=ON",
      "-DMZ2603_BUILD_DISTILLATION=ON",
    ],
    check=True,
  )
  sp.run(
    [
      "cmake",
      "--build",
      str(NATIVE),
      "-j",
      "10",
      "--target",
      "mz2603_distillation_native",
      "mz2603_acceleration_executor",
      "mz2603_elbow_outward_test",
      "mz2603_student_receipt_test",
      "mz2603_offline_core_smoke",
      "force_preview_tests",
    ],
    check=True,
  )
  sp.run(["ctest", "--test-dir", str(NATIVE), "--output-on-failure"], check=True)
  (NATIVE / "sha.json").write_text(
    json.dumps({p.name: sha(p) for p in NATIVE.glob("libmz2603*.so")}, indent=2)
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--frozen",
    action="store_true",
    help="Build the released A2 and P2 without a ROS checkout",
  )
  args = parser.parse_args()
  if not args.frozen and not (SRC / "inputs.json").exists():
    freeze()
  build(frozen=args.frozen)
