//
// Created by robot on 2026/06/13.
//

#ifndef GENERAL_CONFIG_H
#define GENERAL_CONFIG_H

#include "common/robot_model/global_params.h"
#include "runtime/loop_timing.h"

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

// lift Waist1 的独立来源；disabled 保留固定 reset 的语义，与 hold 等效。
enum class Waist1Mode { kDisabled, kActive, kPassive, kHold };

// 最终头部关节空间的基准位置与限位，顺序固定为 Head1/pitch、Head2/yaw，单位 rad。
struct HeadControlConfig
{
    float pitch_base_position = 0.0f;
    float yaw_base_position = 0.0f;
    std::array<float, 2> joint_lower_bound = {-0.5f, -0.65f};
    std::array<float, 2> joint_upper_bound = {0.5f, 0.65f};
};

// 配置和程序调用共用校验；零位必须合法，因为关闭补偿会明确发送零位目标。
// 基准须有限且处于限位内；坏配置抛 invalid_argument，不修改传入配置。
inline void validateHeadControlConfig(const HeadControlConfig& config)
{
    const std::array<float, 2> base = {config.pitch_base_position, config.yaw_base_position};
    constexpr std::array<const char*, 2> base_keys = {"pitch_base_position", "yaw_base_position"};
    for (std::size_t i = 0; i < config.joint_lower_bound.size(); ++i) {
        const float lower = config.joint_lower_bound[i];
        const float upper = config.joint_upper_bound[i];
        if (!std::isfinite(lower) || !std::isfinite(upper) || lower > upper ||
            lower > 0.0f || upper < 0.0f) {
            throw std::invalid_argument(
                "head_control bounds must be finite, ordered and contain zero");
        }
        if (!std::isfinite(base[i]) || base[i] < lower || base[i] > upper) {
            throw std::invalid_argument(
                std::string("head_control.") + base_keys[i] +
                " must be finite and within joint bounds");
        }
    }
}

// 从统一 YAML 的共享段读取基准与限位，旧配置缺少基准时默认零。
// 任一头部功能开启时 required=true，缺段拒绝；
// 关闭且缺段使用默认限位。显式坏配置始终拒绝，避免旧 YAML 回退吞掉错误。
inline HeadControlConfig loadHeadControlConfig(
    const YAML::Node& root, bool required = false)
{
    HeadControlConfig config;
    try {
        const YAML::Node shared = root["head_control"];
        const YAML::Node legacy = root["head_compensation"];
        if (shared.IsDefined() && legacy.IsDefined()) {
            throw std::invalid_argument(
                "head_control and legacy head_compensation cannot coexist");
        }
        const YAML::Node section = shared.IsDefined() ? shared : legacy;
        if (!section.IsDefined()) {
            if (required) {
                throw std::invalid_argument(
                    "enabled head functions require head_control bounds");
            }
            return config;
        }
        if (!section.IsMap()) {
            throw std::invalid_argument("head_control must be a map");
        }
        const auto load_bounds = [&](const char* key, std::array<float, 2>& values) {
            const YAML::Node bounds = section[key];
            if (!bounds || !bounds.IsSequence() || bounds.size() != values.size()) {
                throw std::invalid_argument(
                    std::string("head_control.") + key + " must contain 2 values");
            }
            for (std::size_t i = 0; i < values.size(); ++i) {
                values[i] = bounds[i].as<float>();
            }
        };
        load_bounds("joint_lower_bound", config.joint_lower_bound);
        load_bounds("joint_upper_bound", config.joint_upper_bound);
        if (section["pitch_base_position"]) {
            config.pitch_base_position = section["pitch_base_position"].as<float>();
        }
        if (section["yaw_base_position"]) {
            config.yaw_base_position = section["yaw_base_position"].as<float>();
        }
    } catch (const YAML::Exception& e) {
        throw std::invalid_argument(
            std::string("Invalid head_control configuration: ") + e.what());
    }
    validateHeadControlConfig(config);
    return config;
}

// Source compatibility for callers loading a legacy configuration; new YAML
// owns these shared physical constraints in head_control.
using HeadCompensationConfig = HeadControlConfig;
inline void validateHeadCompensationConfig(const HeadControlConfig& config)
{
    validateHeadControlConfig(config);
}
inline HeadControlConfig loadHeadCompensationConfig(
    const YAML::Node& root, bool required = false)
{
    return loadHeadControlConfig(root, required);
}

struct HeadFollowHandConfig
{
    std::array<double, 2> center_y_range = {-0.15, 0.15};
    // Nominal joint positions at zero waist yaw, not offsets from the head base.
    // Neutral defaults serve only an absent, disabled YAML section.
    double negative_y_yaw_position = 0.0;
    double positive_y_yaw_position = 0.0;
    double switch_y_hysteresis = 0.03;
    double switch_confirm_sec = 0.20;
    double zone_y_hysteresis = 0.03;
    double zone_confirm_sec = 0.20;
    double yaw_max_velocity = 0.5;
};

// Y is measured in the common body frame (m), yaw in final joint radians.
// Reject malformed disabled configurations too, so enabling never changes the
// interpretation of an already accepted parameter set.
inline void validateHeadFollowHandConfig(const HeadFollowHandConfig& config)
{
    const auto& center = config.center_y_range;
    if (!std::isfinite(center[0]) || !std::isfinite(center[1]) ||
        !std::isfinite(config.negative_y_yaw_position) ||
        !std::isfinite(config.positive_y_yaw_position) ||
        !(center[0] <= 0.0) || !(center[1] >= 0.0) ||
        !(center[0] < center[1]) ||
        !std::isfinite(config.switch_y_hysteresis) ||
        config.switch_y_hysteresis < 0.0 ||
        !std::isfinite(config.switch_confirm_sec) ||
        config.switch_confirm_sec <= 0.0 ||
        !std::isfinite(config.zone_y_hysteresis) ||
        config.zone_y_hysteresis < 0.0 ||
        // The two center boundaries need distinct return thresholds. A larger
        // margin would overlap the regions in which the head returns to zero.
        config.zone_y_hysteresis >= (center[1] - center[0]) / 2.0 ||
        !std::isfinite(config.zone_confirm_sec) ||
        config.zone_confirm_sec <= 0.0 ||
        !std::isfinite(config.yaw_max_velocity) ||
        config.yaw_max_velocity <= 0.0) {
        throw std::invalid_argument(
            "Invalid head_follow_hand ranges, positions, time or velocity");
    }
}

// All eight fields are explicit when enabled; an absent disabled section retains
// defaults. A supplied partial section is rejected rather than silently mixed.
inline HeadFollowHandConfig loadHeadFollowHandConfig(
    const YAML::Node& root, bool required = false)
{
    HeadFollowHandConfig config;
    try {
        const YAML::Node section = root["head_follow_hand"];
        if (!section.IsDefined()) {
            if (required) {
                throw std::invalid_argument("enabled head following requires head_follow_hand");
            }
            return config;
        }
        if (!section.IsMap()) {
            throw std::invalid_argument("head_follow_hand must be a map");
        }
        if (section["max_y_range"].IsDefined()) {
            throw std::invalid_argument(
                "head_follow_hand.max_y_range was removed; three regions use center_y_range");
        }
        const auto load_range = [&](const char* key, std::array<double, 2>& values) {
            const YAML::Node node = section[key];
            if (!node || !node.IsSequence() || node.size() != 2) {
                throw std::invalid_argument(std::string("head_follow_hand.") + key +
                                            " must contain 2 values");
            }
            values = {node[0].as<double>(), node[1].as<double>()};
        };
        load_range("center_y_range", config.center_y_range);
        config.negative_y_yaw_position =
            section["negative_y_yaw_position"].as<double>();
        config.positive_y_yaw_position =
            section["positive_y_yaw_position"].as<double>();
        config.switch_y_hysteresis = section["switch_y_hysteresis"].as<double>();
        config.switch_confirm_sec = section["switch_confirm_sec"].as<double>();
        config.zone_y_hysteresis = section["zone_y_hysteresis"].as<double>();
        config.zone_confirm_sec = section["zone_confirm_sec"].as<double>();
        config.yaw_max_velocity = section["yaw_max_velocity"].as<double>();
    } catch (const YAML::Exception& e) {
        throw std::invalid_argument(std::string("Invalid head_follow_hand: ") + e.what());
    }
    validateHeadFollowHandConfig(config);
    return config;
}

struct MQ02GeneralConfig
{
    std::string node_name = "mq02_ik_solver_node";
    double main_loop_rate_hz = 50.0;
    // A receive gap invalidates published IK references, independent of who moved
    // the robot. Separate general/auto sections may select different thresholds.
    double target_pose_resync_timeout_sec = 0.3;
    double target_pose_max_position_jump_m = 0.09;
    double target_pose_max_orientation_jump_rad = std::acos(-1.0) / 6.0;

    bool initial_at_qpos = false;
    bool initial_from_body_state = true;
    bool initial_from_rosbag = false;
    bool target_pose_arms_in_arm_base_link = false;
    bool enable_head_compensation = false;
    bool enable_head_follow_hand = false;
    // 腰部控制来源三选一：operator_active 读取 /target_pose[2]，
    // operator_passive 根据双手目标反算，hold 固定发布 reset home。
    // lift 的 Waist1 可独立选择来源；全局 hold 优先于逐轴模式。
    std::string waist_control_mode = "operator_active";
    bool waist_control_mode_explicit = false;
    Waist1Mode waist1_mode = Waist1Mode::kActive;
    // rotation 的 Waist1 是 yaw，使用逐轴 gate；lift 仍由 waist1_mode 控制。
    bool waist1_enabled = true;
    bool waist2_enabled = true;
    bool waist3_enabled = true;
    // 被动模式的目标，与 reset home 同号（最终关节命令空间）；按 Waist1/2/3 槽位排列：
    // lift 为 height/pitch/yaw (m/rad/rad)，rotation 为 yaw/pitch/roll (rad)。
    // 启动时除以 direction 后校验并送入 IK。显式目标独立于 reset；缺省时由调用端保留旧语义。
    std::array<float, SIZE_WAIST> attraction_target_waist = {0.0f, 0.0f, 0.0f};
    bool attraction_target_waist_explicit = false;
    bool enable_model_input = false;
    float waist_height = 0.1f;
    float target_pose_z_offset = 0.051f;

    std::array<float, SIZE_WAIST> waist_joint_cmd = {0.1f, 0.001f, 0.0f};
    std::array<float, SIZE_LEFT_ARM> left_joint_cmd =
        {0.139f, 0.203f, 0.073f, -1.425f, -0.285f, -0.035f, -0.364f};
    std::array<float, SIZE_RIGHT_ARM> right_joint_cmd =
        {0.0f, -0.146f, -0.021f, 1.446f, 0.182f, -0.076f, -0.157f};

    // Reset to home 参数。腰部 home 是最终 /ik_joint_cmd 命令空间，运行时
    // 会先按 waist_joint_output_sign 反补偿到发布前内部关节空间。
    // 启动时要求 home 在 waist_shoulder 的最终关节限位内，非法值拒绝而不裁剪。
    std::array<float, SIZE_LEFT_ARM> reset_home_left_qpos =
        {0.0f, 0.0f, 0.0f, -1.57f, 0.0f, 0.0f, 0.0f};
    std::array<float, SIZE_RIGHT_ARM> reset_home_right_qpos =
        {0.0f, 0.0f, 0.0f, 1.57f, 0.0f, 0.0f, 0.0f};
    std::array<float, SIZE_WAIST> reset_home_waist_qpos = {0.16f, 0.0f, 0.0f};
    std::optional<double> reset_publish_rate_hz;
    float reset_default_duration_sec = 2.7f;
    float reset_timeout_sec = 4.0f;
    // 转动关节与升降轴分别判定，避免混用弧度和米。
    float reset_joint_tolerance_rad = 0.01f;
    float reset_lift_tolerance_m = 0.002f;

    std::string target_pose_topic = "/target_pose";
    std::string target_gripper_topic = "/target_gripper";
    std::vector<std::string> target_pose_topics = {"/target_pose"};
    std::vector<std::string> target_gripper_topics = {"/target_gripper"};
    std::string body_state_topic = "/body_state";
    std::string ik_joint_cmd_topic = "/ik_joint_cmd";
    std::string ik_joint_trajectory_cmd_topic = "/ik_joint_trajectory_cmd";
    std::string ik_result_topic = "/ik_result";
    std::string reset_action_name = "/reset_to_home";
    std::string rosbag_path;
    std::string rosbag_topic = "/body_state";
};

namespace mq02_general_config_detail {

// 严格解析新四态参数；旧键及非法组合抛 invalid_argument，不能落入 YAML
// 异常的默认值回退。rotation 的 yaw 使用布尔 gate，不接受升降轴的四态模式。
inline void loadWaist1Mode(
    const YAML::Node& node, MQ02GeneralConfig& config, bool rotation_waist)
{
    if (!node || node.IsNull()) {
        return;
    }
    if (!node.IsMap()) {
        throw std::invalid_argument("waist1_mode requires a configuration mapping");
    }
    if (rotation_waist) {
        if (node["waist1_mode"].IsDefined()) {
            throw std::invalid_argument(
                "rotation waist requires waist1_enabled, not waist1_mode");
        }
        try {
            if (node["waist1_enabled"].IsDefined()) {
                config.waist1_enabled = node["waist1_enabled"].as<bool>();
            }
        } catch (const YAML::Exception& e) {
            throw std::invalid_argument(
                std::string("waist1_enabled must be boolean: ") + e.what());
        }
        return;
    }
    if (node["waist1_enabled"].IsDefined()) {
        throw std::invalid_argument(
            "waist1_enabled is no longer supported; use waist1_mode");
    }
    const YAML::Node value = node["waist1_mode"];
    if (!value.IsDefined()) {
        return;
    }
    if (!value.IsScalar()) {
        throw std::invalid_argument("waist1_mode must be disabled, active, passive or hold");
    }
    const std::string mode = value.Scalar();
    if (mode == "disabled") {
        config.waist1_mode = Waist1Mode::kDisabled;
    } else if (mode == "active") {
        config.waist1_mode = Waist1Mode::kActive;
    } else if (mode == "passive") {
        config.waist1_mode = Waist1Mode::kPassive;
    } else if (mode == "hold") {
        config.waist1_mode = Waist1Mode::kHold;
    } else {
        throw std::invalid_argument("Invalid waist1_mode: " + mode);
    }
    if (config.waist1_mode == Waist1Mode::kPassive &&
        node["waist_control_mode"].IsScalar() &&
        node["waist_control_mode"].Scalar() == "operator_active") {
        throw std::invalid_argument(
            "waist1_mode passive requires operator_passive or global hold");
    }
}

// 从所选 general_config 或 auto_general_config 段整体读取三轴吸引目标。
// 全缺失不修改 config；部分配置或非法数值抛 invalid_argument，避免被旧配置的
// YAML 异常回退吞掉。仅在三轴均通过校验后提交，物理限位由腰部模型检查。
inline void loadAttractionTargets(
    const YAML::Node& node,
    MQ02GeneralConfig& config)
{
    constexpr std::array<const char*, SIZE_WAIST> KEYS = {
        "attraction_target_waist1", "attraction_target_waist2",
        "attraction_target_waist3"};
    if (!node || node.IsNull()) {
        return;
    }
    if (!node.IsMap()) {
        throw std::invalid_argument(
            "attraction_target_waist1/2/3 require a configuration mapping");
    }

    std::size_t provided_count = 0;
    for (const char* key : KEYS) {
        provided_count += node[key].IsDefined() ? 1 : 0;
    }
    if (provided_count == 0) {
        return;
    }

    std::array<float, SIZE_WAIST> targets{};
    for (std::size_t i = 0; i < KEYS.size(); ++i) {
        const YAML::Node value = node[KEYS[i]];
        if (!value.IsDefined()) {
            throw std::invalid_argument(
                std::string(KEYS[i]) +
                " is required when any attraction target is configured");
        }
        if (!value.IsScalar()) {
            throw std::invalid_argument(
                std::string(KEYS[i]) + " must be a finite numeric scalar");
        }
        try {
            targets[i] = value.as<float>();
        } catch (const YAML::Exception&) {
            throw std::invalid_argument(
                std::string(KEYS[i]) + " must be a finite numeric scalar");
        }
        if (!std::isfinite(targets[i])) {
            throw std::invalid_argument(
                std::string(KEYS[i]) + " must be finite");
        }
    }
    config.attraction_target_waist = targets;
    config.attraction_target_waist_explicit = true;
}

template <typename T, std::size_t N>
std::array<T, N> loadArrayOrDefault(
    const YAML::Node& node,
    const char* key,
    const std::array<T, N>& fallback)
{
    const YAML::Node value = node[key];
    if (!value) {
        return fallback;
    }
    if (!value.IsSequence()) {
        LOG_WARN("general_config: key '%s' is not a sequence, using defaults", key);
        return fallback;
    }
    if (value.size() != N) {
        LOG_WARN("general_config: key '%s' expects %zu values, got %zu, using defaults",
                  key, N, static_cast<std::size_t>(value.size()));
        return fallback;
    }

    std::array<T, N> output = fallback;
    for (std::size_t i = 0; i < N; ++i) {
        output[i] = value[i].as<T>();
    }
    return output;
}

inline std::string loadStringOrDefault(
    const YAML::Node& node,
    const char* key,
    const std::string& fallback)
{
    const YAML::Node value = node[key];
    return value ? value.as<std::string>() : fallback;
}

inline bool loadBoolOrDefault(
    const YAML::Node& node,
    const char* key,
    bool fallback)
{
    const YAML::Node value = node[key];
    return value ? value.as<bool>() : fallback;
}

inline std::vector<std::string> loadStringVectorOrDefault(
    const YAML::Node& node,
    const char* key,
    const std::vector<std::string>& fallback)
{
    const YAML::Node value = node[key];
    if (!value) {
        return fallback;
    }
    if (value.IsSequence()) {
        std::vector<std::string> output;
        output.reserve(value.size());
        for (const auto& item : value) {
            const auto topic = item.as<std::string>();
            if (!topic.empty()) {
                output.push_back(topic);
            }
        }
        return output.empty() ? fallback : output;
    }
    if (value.IsScalar()) {
        const auto topic = value.as<std::string>();
        return topic.empty() ? fallback : std::vector<std::string>{topic};
    }
    LOG_WARN("general_config: key '%s' must be a string or string sequence, using defaults", key);
    return fallback;
}

}  // namespace mq02_general_config_detail

// 按腰型加载所选 general 段；rotation_waist 来自 waist_shoulder.waist_type，
// 不通过键名推断。缺省保留 lift 调用契约，非法 Waist1 配置抛 invalid_argument。
inline MQ02GeneralConfig loadGeneralConfig(
    const YAML::Node& root, bool rotation_waist = false)
{
    MQ02GeneralConfig config;

    // Explicit rates must be valid before the legacy YAML fallback.
    const auto readRate = [&root](const char* key) -> std::optional<double> {
        try {
            if (root && root[key].IsDefined()) {
                const double rate = root[key].as<double>();
                mainLoopPeriodFromRate(rate, key);
                return rate;
            }
            return std::nullopt;
        } catch (const YAML::Exception& e) {
            throw std::invalid_argument(std::string("Invalid ") + key + ": " + e.what());
        }
    };
    config.main_loop_rate_hz = readRate("main_loop_rate_hz").value_or(config.main_loop_rate_hz);
    config.reset_publish_rate_hz = readRate("reset_publish_rate_hz");

    // Keep validation outside legacy fallback: a malformed timeout must never
    // silently disable recovery or alter the intended threshold.
    try {
        if (root && root["target_pose_resync_timeout_sec"].IsDefined()) {
            config.target_pose_resync_timeout_sec =
                root["target_pose_resync_timeout_sec"].as<double>();
        }
    } catch (const YAML::Exception& e) {
        throw std::invalid_argument(
            std::string("Invalid target_pose_resync_timeout_sec: ") + e.what());
    }
    if (!std::isfinite(config.target_pose_resync_timeout_sec) ||
        config.target_pose_resync_timeout_sec <= 0.0) {
        throw std::invalid_argument("target_pose_resync_timeout_sec must be finite and positive");
    }

    try {
        if (root && root["target_pose_max_position_jump_m"])
            config.target_pose_max_position_jump_m = root["target_pose_max_position_jump_m"].as<double>();
        if (root && root["target_pose_max_orientation_jump_rad"])
            config.target_pose_max_orientation_jump_rad = root["target_pose_max_orientation_jump_rad"].as<double>();
    } catch (const YAML::Exception& e) {
        throw std::invalid_argument(std::string("Invalid target_pose jump thresholds: ")+e.what());
    }
    if (!std::isfinite(config.target_pose_max_position_jump_m) || config.target_pose_max_position_jump_m<=0 ||
        !std::isfinite(config.target_pose_max_orientation_jump_rad) || config.target_pose_max_orientation_jump_rad<=0 ||
        config.target_pose_max_orientation_jump_rad>std::acos(-1.0))
        throw std::invalid_argument("Invalid target_pose jump thresholds");

    // 此开关会控制头部运动，类型错误必须终止启动，不能落入下方旧字段回退。
    try {
        if (root && root["enable_head_compensation"].IsDefined()) {
            config.enable_head_compensation = root["enable_head_compensation"].as<bool>();
        }
        if (root && root["enable_head_follow_hand"].IsDefined()) {
            config.enable_head_follow_hand = root["enable_head_follow_hand"].as<bool>();
        }
    } catch (const YAML::Exception& e) {
        throw std::invalid_argument(
            std::string("head enable flags must be boolean: ") + e.what());
    }

    // 先校验新参数，避免其他旧字段的解析错误提前触发默认值回退而绕过校验。
    mq02_general_config_detail::loadAttractionTargets(root, config);
    mq02_general_config_detail::loadWaist1Mode(root, config, rotation_waist);
    try {
        config.node_name = mq02_general_config_detail::loadStringOrDefault(root, "node_name", config.node_name);
        config.initial_at_qpos = mq02_general_config_detail::loadBoolOrDefault(root, "initial_at_qpos", config.initial_at_qpos);
        config.initial_from_body_state = mq02_general_config_detail::loadBoolOrDefault(
            root,
            "initial_from_body_state",
            config.initial_from_body_state);
        config.initial_from_rosbag = mq02_general_config_detail::loadBoolOrDefault(
            root,
            "initial_from_rosbag",
            config.initial_from_rosbag);
        config.target_pose_arms_in_arm_base_link = mq02_general_config_detail::loadBoolOrDefault(
            root,
            "target_pose_arms_in_arm_base_link",
            config.target_pose_arms_in_arm_base_link);
        config.waist_control_mode_explicit = static_cast<bool>(root["waist_control_mode"]);
        config.waist_control_mode = mq02_general_config_detail::loadStringOrDefault(
            root, "waist_control_mode", config.waist_control_mode);
        config.waist2_enabled = mq02_general_config_detail::loadBoolOrDefault(
            root, "waist2_enabled", config.waist2_enabled);
        config.waist3_enabled = mq02_general_config_detail::loadBoolOrDefault(
            root, "waist3_enabled", config.waist3_enabled);
        {
            const YAML::Node value = root["waist_height"];
            if (value) {
                config.waist_height = value.as<float>();
            }
        }
        {
            const YAML::Node value = root["target_pose_z_offset"];
            if (value) {
                config.target_pose_z_offset = value.as<float>();
            }
        }

        config.waist_joint_cmd = mq02_general_config_detail::loadArrayOrDefault(
            root,
            "waist_joint_cmd",
            config.waist_joint_cmd);
        config.left_joint_cmd = mq02_general_config_detail::loadArrayOrDefault(
            root,
            "left_joint_cmd",
            config.left_joint_cmd);
        config.right_joint_cmd = mq02_general_config_detail::loadArrayOrDefault(
            root,
            "right_joint_cmd",
            config.right_joint_cmd);

        config.reset_home_left_qpos = mq02_general_config_detail::loadArrayOrDefault(
            root,
            "reset_home_left_qpos",
            config.reset_home_left_qpos);
        config.reset_home_right_qpos = mq02_general_config_detail::loadArrayOrDefault(
            root,
            "reset_home_right_qpos",
            config.reset_home_right_qpos);
        config.reset_home_waist_qpos = mq02_general_config_detail::loadArrayOrDefault(
            root,
            "reset_home_waist_qpos",
            config.reset_home_waist_qpos);
        {
            const YAML::Node value = root["reset_default_duration_sec"];
            if (value) {
                config.reset_default_duration_sec = value.as<float>();
            }
        }
        {
            const YAML::Node value = root["reset_timeout_sec"];
            if (value) {
                config.reset_timeout_sec = value.as<float>();
            }
        }

        if (root["reset_joint_tolerance_rad"]) {
            config.reset_joint_tolerance_rad = root["reset_joint_tolerance_rad"].as<float>();
        }
        if (root["reset_lift_tolerance_m"]) {
            config.reset_lift_tolerance_m = root["reset_lift_tolerance_m"].as<float>();
        }

        config.enable_model_input = mq02_general_config_detail::loadBoolOrDefault(
            root, "enable_model_input", config.enable_model_input);
        config.target_pose_topic = mq02_general_config_detail::loadStringOrDefault(
            root,
            "target_pose_topic",
            config.target_pose_topic);
        config.target_gripper_topic = mq02_general_config_detail::loadStringOrDefault(
            root,
            "target_gripper_topic",
            config.target_gripper_topic);
        config.target_pose_topics = mq02_general_config_detail::loadStringVectorOrDefault(
            root,
            "target_pose_topics",
            std::vector<std::string>{config.target_pose_topic});
        config.target_gripper_topics = mq02_general_config_detail::loadStringVectorOrDefault(
            root,
            "target_gripper_topics",
            std::vector<std::string>{config.target_gripper_topic});
        config.body_state_topic = mq02_general_config_detail::loadStringOrDefault(
            root,
            "body_state_topic",
            config.body_state_topic);
        config.ik_joint_cmd_topic = mq02_general_config_detail::loadStringOrDefault(
            root,
            "ik_joint_cmd_topic",
            config.ik_joint_cmd_topic);
        config.ik_joint_trajectory_cmd_topic = mq02_general_config_detail::loadStringOrDefault(
            root,
            "ik_joint_trajectory_cmd_topic",
            config.ik_joint_trajectory_cmd_topic);
        config.ik_result_topic = mq02_general_config_detail::loadStringOrDefault(
            root,
            "ik_result_topic",
            config.ik_result_topic);
        config.reset_action_name = mq02_general_config_detail::loadStringOrDefault(
            root,
            "reset_action_name",
            config.reset_action_name);
        config.rosbag_path = mq02_general_config_detail::loadStringOrDefault(
            root,
            "rosbag_path",
            config.rosbag_path);
        config.rosbag_topic = mq02_general_config_detail::loadStringOrDefault(
            root,
            "rosbag_topic",
            config.rosbag_topic);

        const int enabled_initial_modes =
            (config.initial_at_qpos ? 1 : 0) +
            (config.initial_from_rosbag ? 1 : 0) +
            (config.initial_from_body_state ? 1 : 0);
        if (enabled_initial_modes > 1) {
            LOG_WARN("general_config: multiple initial modes are true; priority is "
                      "initial_at_qpos, initial_from_rosbag, initial_from_body_state");
        }
    } catch (const YAML::Exception& e) {
        LOG_WARN("Failed to load general configuration section, use defaults. error: %s", e.what());
    }

    return config;
}

inline MQ02GeneralConfig loadGeneralConfig(const std::string& yaml_file_path)
{
    try {
        return loadGeneralConfig(YAML::LoadFile(yaml_file_path));
    } catch (const YAML::Exception& e) {
        LOG_WARN("Failed to load general configuration yaml file: %s, use defaults. error: %s",
                 yaml_file_path.c_str(), e.what());
        return MQ02GeneralConfig{};
    }
}

#endif  // GENERAL_CONFIG_H
