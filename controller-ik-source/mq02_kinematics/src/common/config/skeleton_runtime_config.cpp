#include "common/config/pipeline_config.h"
#include "common/config/skeleton_runtime_config.h"
#include "common/robot_model/global_params.h"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <filesystem>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace analytic_ik_service {
namespace {
Eigen::Matrix4d readPose(const YAML::Node& matrix)
{
    if (!matrix.IsSequence() || matrix.size() != 4) {
        throw std::invalid_argument("retarget transform must have four rows");
    }
    Eigen::Matrix4d pose;
    for (int row = 0; row < 4; ++row) {
        if (!matrix[row].IsSequence() || matrix[row].size() != 4) {
            throw std::invalid_argument("retarget transform must have four columns");
        }
        for (int col = 0; col < 4; ++col) {
            pose(row, col) = matrix[row][col].as<double>();
        }
    }
    const Eigen::Matrix3d rotation = pose.topLeftCorner<3, 3>();
    if (!pose.allFinite() ||
        !pose.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-10) ||
        !((rotation.transpose() * rotation).isApprox(Eigen::Matrix3d::Identity(), 1e-6)) ||
        std::abs(rotation.determinant() - 1.0) > 1e-6) {
        throw std::invalid_argument("retarget transform is not a finite right-handed rigid pose");
    }
    return pose;
}

std::string resolvePath(const std::string& directory, const YAML::Node& value)
{
    const std::filesystem::path path(value.as<std::string>());
    if (path.empty()) {
        throw std::invalid_argument("retarget resource path is empty");
    }
    return (path.is_absolute() ? path : std::filesystem::path(directory) / path).lexically_normal().string();
}

void checkRobotCalibration(const YAML::Node& root, const std::string& mapping_path)
{
    // Robot geometry is selected by the unified IK YAML. Refuse a stale mapping
    // instead of silently using one model for SEW and another for arm IK.
    const auto mapping = YAML::LoadFile(mapping_path);
    for (const auto& item : mapping["robot_transforms"]) {
        const auto parent = item["parent"].as<std::string>();
        const auto child = item["child"].as<std::string>();
        const auto actual = readPose(item["matrix"]);
        Eigen::Matrix4d expected = Eigen::Matrix4d::Identity();
        if (parent == "robotBase" && child == "waistZero") {
            expected(2, 3) = root["waist_shoulder"]["base_link_Z_waist"].as<double>();
        } else if (parent == "waist" && (child == "leftShoulder" || child == "rightShoulder")) {
            const auto side = child == "leftShoulder" ? "left_waist_T_shoulder" : "right_waist_T_shoulder";
            const auto axes = root["waist_shoulder"][side];
            const std::array<const char*, 4> columns{"x", "y", "z", "p"};
            for (int col = 0; col < 4; ++col) {
                for (int row = 0; row < 3; ++row) {
                    expected(row, col) = axes[columns[col]][row].as<double>();
                }
            }
        } else {
            // EE copies only satisfy the unmodified Skill snapshot's schema.
            // Final IK targets use the unified calibration in RetargetConfig.
            continue;
        }
        if (!actual.isApprox(expected, 1e-6)) {
            throw std::invalid_argument("retarget/IK robot calibration mismatch: " + parent + "/" + child);
        }
    }
}

}
bool retargetRequested(int argc, char** argv, const YAML::Node& root,
                       const std::string& general_section)
{
    bool force_retarget = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--retarget") force_retarget = true;
    }
    return ik::loadPipelineSelection(root, general_section, force_retarget).skeleton;
}

RetargetRuntimeConfig loadRetargetRuntimeConfig(const YAML::Node& root, const std::string& config_dir)
{
    const auto section = root["retarget"];
    const auto robot_model = section.IsMap() ? section["robot_model"].as<std::string>("") : "";
    // MZ2501_V1.2 已接入，但它的 integration 验证仍是已知失败：其 IK 在 hotel 上
    // 按标定 URDF 重标过（joint_zero_offset / 重标的 link8_T_analytic_ee），而
    // test/fixtures 的 V1.2 fixture 刻意保留部署 URDF 原值，因此约 0.027 rad 的
    // arm08 姿态残差尚未收敛（位置残差 0.008 m 在限内）。见 CMakeLists 中
    // known_failing_v1_2 标记与 V1.2 配置里的说明。
    if ((robot_model != "MZ2501_V1.0" && robot_model != "MZ2501_V1.2") ||
        root["waist_shoulder"]["waist_type"].as<std::string>() != "lift") {
        throw std::invalid_argument("PICO retarget requires an explicit MZ2501_V1.0 or MZ2501_V1.2 lift configuration");
    }
    RetargetRuntimeConfig config;
    config.robot_model = robot_model;
    config.mapping.mapping_path = resolvePath(config_dir, section["mapping_file"]);
    config.mapping.reference_path = resolvePath(config_dir, section["reference_file"]);
    config.mapping.left_target_pose_link8_T_ee = readPose(root["left_arm"]["target_pose_link8_T_ee"]);
    config.mapping.right_target_pose_link8_T_ee = readPose(root["right_arm"]["target_pose_link8_T_ee"]);
    config.input_topic = section["input_topic"].as<std::string>();
    config.input_frame = section["input_frame"].as<std::string>();
    config.output_topic = section["output_topic"].as<std::string>();
    config.output_frame = section["output_frame"].as<std::string>();
    config.diagnostics_topic = section["diagnostics_topic"].as<std::string>();
    config.rate_hz = section["rate_hz"].as<double>();
    config.check_timestamp = section["check_timestamp"].as<bool>(true);
    config.timeout_sec = section["input_timeout_sec"].as<double>();
    config.quaternion_norm_tolerance = section["quaternion_norm_tolerance"].as<double>();
    // 底盘实测位姿来源。安全关键项：缺失/非法一律启动失败，宁可起不来也不要
    // 让腰部偏航和手臂 base 系悄悄退回一个不成立的假设。
    config.base_odom_topic = section["base_odom_topic"].as<std::string>();
    config.base_odom_timeout_sec = section["base_odom_timeout_sec"].as<double>();
    if (config.base_odom_topic.empty()) {
        throw std::invalid_argument("retarget base_odom_topic must be explicit");
    }
    config.solve.theta_step = section["theta_step_rad"].as<float>();
    config.solve.temporal_smoothing = section["temporal_smoothing"].as<bool>();
    const auto mode = section["solver_mode"].as<std::string>();
    if (mode != "theta" && mode != "chassis-waist") {
        throw std::invalid_argument("retarget solver_mode must be theta or chassis-waist");
    }
    config.solve.mode = mode == "theta" ? RetargetSolverMode::Theta : RetargetSolverMode::ChassisWaist;
    for (double value : {config.rate_hz, config.timeout_sec, config.quaternion_norm_tolerance,
                         config.base_odom_timeout_sec, double(config.solve.theta_step)}) {
        if (!std::isfinite(value) || value <= 0.0) {
            throw std::invalid_argument("retarget rate, odom timeout, timeout and tolerances must be finite and positive");
        }
    }
    if (config.rate_hz > 1000.0 || config.quaternion_norm_tolerance >= 1.0 ||
        config.solve.theta_step < 0.001f || config.solve.theta_step > float(M_PI)) {
        throw std::invalid_argument("retarget rate/tolerance/theta step outside supported range");
    }
    for (const auto& name : {config.input_topic, config.input_frame, config.output_topic,
                            config.output_frame, config.diagnostics_topic}) {
        if (name.empty()) {
            throw std::invalid_argument("retarget topics and frame IDs must be explicit");
        }
    }
    config.human_world_T_pico_world = readPose(section["human_world_T_pico_world"]);
    config.pico_joint_T_human_joint = readPose(section["pico_joint_T_human_joint"]);
    config.pico_controller_T_link8 = readPose(section["pico_controller_T_link8"]);
    if (!config.pico_joint_T_human_joint.topRightCorner<3, 1>().isZero(1e-10)) {
        throw std::invalid_argument("skeleton local basis change must not move joint origins");
    }
    config.joint_names = {"chassis_x", "chassis_y", "chassis_yaw"};
    for (const auto* key : {"waist_shoulder", "left_arm", "right_arm"}) {
        const auto names = root[key]["joint_names"].as<std::vector<std::string>>();
        if (names.size() != (std::string(key) == "waist_shoulder" ? 3u : 7u)) {
            throw std::invalid_argument("retarget requires 3 waist and 7 joints per arm");
        }
        config.joint_names.insert(config.joint_names.end(), names.begin(), names.end());
    }
    // 夹爪跟在关节块之后、目标元数据之前：去掉 3 个底盘字段后正好复现
    // /ik_joint_cmd 的 19 项顺序。名字取共用常量，不写第二份字面量。
    config.joint_names.push_back(whole_body::kLeftGripperJointName);
    config.joint_names.push_back(whole_body::kRightGripperJointName);
    // 机型 YAML 若把夹爪名列进 waist_shoulder/left_arm/right_arm 的 joint_names，
    // 这里会重名失败。这是有意的收紧：静默重名会让下游按名字读到错的那一项。
    if (std::set<std::string>(config.joint_names.begin(), config.joint_names.end()).size() != 22) {
        throw std::invalid_argument("retarget output joint names must be unique");
    }
    std::set<std::string> output_names(config.joint_names.begin(), config.joint_names.end());
    for (const auto* side : {"left", "right"}) {
        for (const auto* component : kTargetComponents) {
            if (!output_names.insert(std::string(side) + "_target_" + component).second) {
                throw std::invalid_argument("retarget joint name collides with a reserved target pose field");
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        config.waist_direction[i] = root["waist_shoulder"]["waist_joint_direction"][i].as<int>();
        if (std::abs(config.waist_direction[i]) != 1) {
            throw std::invalid_argument("waist_joint_direction must contain only +/-1");
        }
    }
    // 底盘速度支链。整块可选：缺失时本支链不存在，现有配置行为逐位不变。
    // 存在时 enable 必填（显式声明意图）；enable 为真时安全关键键一律无默认，
    // 缺失即启动失败——这个支链会直接驱动实机底盘，宁可起不来也不要静默不发。
    if (const auto chassis = section["chassis_cmd"]) {
        config.chassis_cmd.enable = chassis["enable"].as<bool>();
        if (config.chassis_cmd.enable) {
            if (config.solve.mode != RetargetSolverMode::Theta) {
                // chassis-waist 的底盘是搜索输出，与手臂可达性耦合、帧间抖动大，
                // 不适合当作底盘速度的目标来源。
                throw std::invalid_argument(
                    "retarget chassis_cmd requires solver_mode theta; the chassis-waist "
                    "search output is not a usable velocity target");
            }
            config.chassis_cmd.odom_topic = chassis["odom_topic"].as<std::string>();
            config.chassis_cmd.cmd_vel_topic = chassis["cmd_vel_topic"].as<std::string>();
            config.chassis_cmd.odom_timeout_sec = chassis["odom_timeout_sec"].as<double>();
            config.chassis_cmd.target_hold_timeout_sec =
                chassis["target_hold_timeout_sec"].as<double>();
            auto& options = config.chassis_cmd.options;
            options.drift_correction_gain = chassis["drift_correction_gain"].as<double>();
            options.max_dt_sec = chassis["max_dt_sec"].as<double>();
            options.max_cmd_wz_radps = chassis["max_cmd_wz_radps"].as<double>();
            if (config.chassis_cmd.odom_topic.empty() || config.chassis_cmd.cmd_vel_topic.empty()) {
                throw std::invalid_argument("retarget chassis_cmd topics must be explicit");
            }
            for (double value : {config.chassis_cmd.odom_timeout_sec,
                                 config.chassis_cmd.target_hold_timeout_sec}) {
                if (!std::isfinite(value) || value <= 0.0) {
                    throw std::invalid_argument(
                        "retarget chassis_cmd timeouts must be finite and positive");
                }
            }
            // lazy_base.* 允许沿用上游结构体缺省；缺省值本身是合法的，所以这里
            // 只覆盖 YAML 显式给出的项，其余交给下面的试配置校验。
            if (const auto lazy = chassis["lazy_base"]) {
                auto& o = options.lazy_base;
                o.delta_xy_m = lazy["delta_xy_m"].as<double>(o.delta_xy_m);
                o.delta_theta_rad = lazy["delta_theta_rad"].as<double>(o.delta_theta_rad);
                o.xy_enter_m = lazy["xy_enter_m"].as<double>(o.xy_enter_m);
                o.yaw_enter_rad = lazy["yaw_enter_rad"].as<double>(o.yaw_enter_rad);
                o.damping_ratio = lazy["damping_ratio"].as<double>(o.damping_ratio);
                o.natural_freq_hz = lazy["natural_freq_hz"].as<double>(o.natural_freq_hz);
                o.max_gap_m = lazy["max_gap_m"].as<double>(o.max_gap_m);
                o.max_input_vel_mps = lazy["max_input_vel_mps"].as<double>(o.max_input_vel_mps);
                // 物理速度上限不设默认值：这是唯一直接决定实机跑多快的量，猜错
                // 就等于用错误的速度驱动底盘。与「机型必须显式声明」同一条理由。
                o.max_output_vel_mps = lazy["max_output_vel_mps"].as<double>();
                o.stop_linear_velocity_epsilon_mps = lazy["stop_linear_velocity_epsilon_mps"]
                    .as<double>(o.stop_linear_velocity_epsilon_mps);
                o.stop_angular_velocity_epsilon_radps = lazy["stop_angular_velocity_epsilon_radps"]
                    .as<double>(o.stop_angular_velocity_epsilon_radps);
                o.idle_input_velocity_threshold_mps = lazy["idle_input_velocity_threshold_mps"]
                    .as<double>(o.idle_input_velocity_threshold_mps);
                o.idle_input_angular_velocity_threshold_radps =
                    lazy["idle_input_angular_velocity_threshold_radps"]
                        .as<double>(o.idle_input_angular_velocity_threshold_radps);
            }
            // 用真实控制器试配置，把滞回带反置、超范围增益、欧拉稳定性等取值问题
            // 一律挡在启动阶段。抛出的 std::invalid_argument 会原样冒到调用方。
            RetargetChassisController probe;
            probe.configure(options);
        }
    }
    // 底盘开关同时决定映射层从哪里取底盘位姿。现场只有一个「底盘是否由本链路
    // 接管」的开关：关闭即遥杆接管，此时髋部朝向与底盘无关，腰部剥离用的偏航和
    // 手臂目标所在的 base 系都必须改成 odom 实测。chassis_cmd 整块缺省时 enable
    // 为 false，按同一语义处理。
    config.mapping.chassis_follows = config.chassis_cmd.enable;
    checkRobotCalibration(root, config.mapping.mapping_path);
    return config;
}

}
