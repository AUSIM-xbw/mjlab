#!/usr/bin/env python3
"""Prepare a temporary mpc_controller tree with deterministic offline test seams."""

import argparse
import hashlib
import shutil
from pathlib import Path


def replace_once(text, old, new, label):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def matching_brace(text, opening):
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    raise RuntimeError("unmatched brace")


def extract_loop_step(text, method, rate_member, step):
    signature = f"void MpcController::{method}()"
    start = text.index(signature)
    function_open = text.index("{", start)
    function_close = matching_brace(text, function_open)
    function = text[start:function_close + 1]
    while_pos = function.index("while (")
    while_open = function.index("{", while_pos)
    while_close = matching_brace(function, while_open)
    loop_body = function[while_open + 1:while_close]
    loop_start_line = "        const auto loop_start = std::chrono::steady_clock::now();\n"
    sleep_prefix = "        std::this_thread::sleep_until(loop_start + "
    if loop_start_line not in loop_body or sleep_prefix not in loop_body:
        raise RuntimeError(f"{method}: unsupported loop shape")
    core = loop_body.replace(loop_start_line, "", 1)
    sleep_start = core.index(sleep_prefix)
    sleep_end = core.index("\n", sleep_start) + 1
    core = core[:sleep_start] + core[sleep_end:]
    if method == "publishLoop":
        core = core.replace("        end_publish_loop_iter:\n",
                            "        end_publish_loop_iter:\n        ;\n", 1)
    wrapper = (
        f"void MpcController::{method}(){{\n"
        f"    const auto period = std::chrono::duration<double>(1.0 / {rate_member});\n"
        f"    while (rclcpp::ok() && running_) {{\n"
        f"        const auto loop_start = std::chrono::steady_clock::now();\n"
        f"        {step}();\n"
        f"        std::this_thread::sleep_until(loop_start + "
        f"std::chrono::duration_cast<std::chrono::steady_clock::duration>(period));\n"
        f"    }}\n"
        f"}}\n\n"
        f"void MpcController::{step}(){{" + core + "}\n"
    )
    return text[:start] + wrapper + text[function_close + 1:]


def patch_header(path):
    text = path.read_text(encoding="utf-8")
    public = "        MpcController();\n        ~MpcController();"
    hooks = """        MpcController();
        explicit MpcController(bool start_threads);
        void offlineOdom(const nav_msgs::msg::Odometry::SharedPtr& msg) { OdomCallback(msg); }
        void offlineDdrTraj(const morphi_msgs::msg::NavPolyTraj::SharedPtr& msg) { TrajCallback(msg); }
        void offlineStopRequest(const std_msgs::msg::Int8::SharedPtr& msg) { ControllerStopRequestCallback(msg); }
        void offlineWholeBodyTraj(const trajectory_msgs::msg::JointTrajectory::SharedPtr& msg) { WholeBodyTrajCallback(msg); }
        void offlineBodyState(const sensor_msgs::msg::JointState::SharedPtr& msg) { BodyStateCallback(msg); }
        void offlineGripperCtrl(const sensor_msgs::msg::JointState::SharedPtr& msg) { GripperCtrlCallback(msg); }
        void offlineFsmState(const morphi_msgs::msg::FsmState::SharedPtr& msg) { FsmStateCallback(msg); }
        void offlineWbIkOverride(const trajectory_msgs::msg::JointTrajectory::SharedPtr& msg) { WbIkOverrideCallback(msg); }
        void offlineManualIk(const trajectory_msgs::msg::JointTrajectory::SharedPtr& msg) { ManualIkCallback(msg); }
        void offlineAutoIk(const trajectory_msgs::msg::JointTrajectory::SharedPtr& msg) { AutoIkCallback(msg); }
        void offlineManualCmdVel(const geometry_msgs::msg::Twist::SharedPtr& msg) { ManualCmdVelCallback(msg); }
        void offlineModelCmdVel(const geometry_msgs::msg::Twist::SharedPtr& msg) { ModelCmdVelCallback(msg); }
        void offlineAutoCmdVel(const geometry_msgs::msg::Twist::SharedPtr& msg) { AutoCmdVelCallback(msg); }
        void offlineSolveStep() { solveStep(); }
        void offlinePublishStep() { publishStep(); }
        void offlineWheelOdomStep(double dt) { if (wheel_odom_) wheel_odom_->offlineStep(dt); }
        ~MpcController();"""
    text = replace_once(text, public, hooks, "mpc public seam")
    text = replace_once(text, "        std::thread odom_thread_;",
                        "        std::thread odom_thread_;\n        bool start_threads_ = true;",
                        "thread flag")
    text = replace_once(text, "        void solveLoop();\n        void publishLoop();",
                        "        void solveLoop();\n        void publishLoop();\n"
                        "        void solveStep();\n        void publishStep();",
                        "step declarations")
    path.write_text(text, encoding="utf-8")


def patch_mpc_cpp(path):
    text = path.read_text(encoding="utf-8")
    text = replace_once(text, 'MpcController::MpcController() : Node("mpc_node") {',
                        'MpcController::MpcController() : MpcController(true) {}\n\n'
                        'MpcController::MpcController(bool start_threads) '
                        ': Node("mpc_node"), start_threads_(start_threads) {',
                        "constructor")
    solve_start = '    solve_thread_   = std::thread(&MpcController::solveLoop,   this);\n'
    solve_start += '    publish_thread_ = std::thread(&MpcController::publishLoop, this);'
    text = replace_once(text, solve_start,
                        '    if (start_threads_) {\n'
                        '        solve_thread_ = std::thread(&MpcController::solveLoop, this);\n'
                        '        publish_thread_ = std::thread(&MpcController::publishLoop, this);\n'
                        '    }', "controller thread start")
    odom_start = '    odom_thread_ = std::thread(&WheelOdomComputer::odomLoop, wheel_odom_.get());'
    text = replace_once(text, odom_start,
                        '    if (start_threads_) odom_thread_ = '
                        'std::thread(&WheelOdomComputer::odomLoop, wheel_odom_.get());',
                        "odom thread start")
    text = extract_loop_step(text, "solveLoop", "solve_rate_hz_", "solveStep")
    text = extract_loop_step(text, "publishLoop", "publish_rate_hz_", "publishStep")
    path.write_text(text, encoding="utf-8")


def patch_wheel(header, source):
    text = header.read_text(encoding="utf-8")
    text = replace_once(text, "    void odomLoop();",
                        "    void odomLoop();\n    void offlineStep(double dt);", "wheel seam")
    header.write_text(text, encoding="utf-8")
    text = source.read_text(encoding="utf-8")
    text += """

void WheelOdomComputer::offlineStep(double dt) {
    if (reset_requested_.exchange(false)) resetOdometry();
    if (!readAndValidateBodyState()) return;
    if (!(dt > 0.0) || dt > 0.5) return;
    computeWheelVelocities();
    computeBodyTwist();
    integrateOdom(dt);
    publishOdometry();
    publishWheelVelocity();
    if (recordPathIfNeeded()) publishPath();
}
"""
    source.write_text(text, encoding="utf-8")


def patch_cmake(path):
    text = path.read_text(encoding="utf-8")
    start = text.index("add_executable(mpc\n")
    end = text.index("\n)\n", start) + 3
    production_block = text[start:end]
    sources = [line.strip() for line in production_block.splitlines()[1:-1]]
    sources = ["test/offline/mpc_offline_runner.cpp" if item == "src/main.cpp" else item
               for item in sources]
    offline = "add_executable(mpc_offline_runner\n  " + "\n  ".join(sources) + "\n)\n\n"
    offline += "target_compile_definitions(mpc_offline_runner PRIVATE MPC_CONTROLLER_OFFLINE_TEST=1)\n"
    dependency_start = text.index("ament_target_dependencies(mpc\n")
    dependency_end = text.index("\n)\n", dependency_start) + 3
    dependencies = text[dependency_start:dependency_end].replace(
        "ament_target_dependencies(mpc", "ament_target_dependencies(mpc_offline_runner", 1)
    dependencies = dependencies.replace("  rclcpp\n", "  rclcpp\n  rosgraph_msgs\n", 1)
    link_start = text.index("target_link_libraries(mpc\n")
    link_end = text.index("\n)\n", link_start) + 3
    links = text[link_start:link_end].replace(
        "target_link_libraries(mpc", "target_link_libraries(mpc_offline_runner", 1)
    text = text[:end] + "\n" + offline + dependencies + "\n" + links + text[end:]
    text = replace_once(text, "find_package(rclcpp REQUIRED)",
                        "find_package(rclcpp REQUIRED)\nfind_package(rosgraph_msgs REQUIRED)",
                        "rosgraph dependency")
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="clean git-archive source tree")
    parser.add_argument("--harness-root", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    source = args.source.resolve()
    offline = source / "test/offline"
    offline.mkdir(parents=True, exist_ok=True)
    for name in ("mpc_offline_archive.hpp", "mpc_offline_runner.cpp"):
        shutil.copy2(args.harness_root / "test/offline" / name, offline / name)
    patch_header(source / "include/mpc.h")
    patch_mpc_cpp(source / "src/mpc.cpp")
    patch_wheel(source / "include/wheel_odom.h", source / "src/wheel_odom.cpp")
    patch_cmake(source / "CMakeLists.txt")
    digest = hashlib.sha256()
    for path in sorted(offline.iterdir()):
        digest.update(path.read_bytes())
    print(f"offline overlay prepared: {source}")
    print(f"harness_sha256={digest.hexdigest()}")


if __name__ == "__main__":
    main()
