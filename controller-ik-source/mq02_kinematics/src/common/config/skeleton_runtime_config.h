#pragma once
#include "solver/skeleton_wbc/retarget_solver.h"
#include "runtime/chassis/retarget_chassis.h"
namespace analytic_ik_service {
inline constexpr std::array<const char*, 7> kTargetComponents{"x", "y", "z", "qw", "qx", "qy", "qz"};
// 底盘速度指令这条支链的配置。整块在 YAML 里可选：缺省时本支链完全不存在，
// 现有部署行为逐位不变。
struct RetargetChassisRuntimeConfig {
    bool enable = false;
    std::string odom_topic;
    std::string cmd_vel_topic;
    // 目标保持时长：超过它仍没有新的「已发布」retarget 帧，就当底盘意图过期。
    // 释放握键后 retarget 不再发布，所以这是底盘停下来的唯一判据（本链路没有
    // 独立的使能门控——骨架 28/29 槽位的 grip 门控已经决定了何时还有帧）。
    double target_hold_timeout_sec = 0.0;
    // odom 接收年龄上限。
    double odom_timeout_sec = 0.0;
    RetargetChassisOptions options;
};

struct RetargetRuntimeConfig {
    RetargetConfig mapping;
    RetargetSolveOptions solve;
    std::string robot_model;
    std::string input_topic;
    std::string input_frame;
    std::string output_topic;
    std::string output_frame;
    std::string diagnostics_topic;
    double rate_hz = 50.0;
    bool check_timestamp = true;
    double timeout_sec = 0.25;
    double quaternion_norm_tolerance = 0.01;
    // 底盘实测位姿（odom 系）来源。底盘不跟随时，腰部剥离用的偏航与手臂目标所在的
    // base 系都由它换算，因此这一路是安全关键项：缺失即启动失败，不设默认值。
    // 与 chassis_cmd.odom_topic 分开：两者的使能与话题互不牵连。
    std::string base_odom_topic;
    double base_odom_timeout_sec = 0.0;
    // Source world, skeleton-local and controller-local calibrations are
    // independent. Only PICO 28/29 use the controller -> arm08 transform.
    Eigen::Matrix4d human_world_T_pico_world = Eigen::Matrix4d::Identity();
    Eigen::Matrix4d pico_joint_T_human_joint = Eigen::Matrix4d::Identity();
    Eigen::Matrix4d pico_controller_T_link8 = Eigen::Matrix4d::Identity();
    // The original 20 chassis/waist/arm joint fields plus the two gripper joints
    // (22 total); target fields are appended on publication.
    std::vector<std::string> joint_names;
    std::array<int, 3> waist_direction{};
    // 底盘速度支链；enable 为 false 时本节点不创建 odom 订阅与 cmd_vel 发布者。
    RetargetChassisRuntimeConfig chassis_cmd;
};

bool retargetRequested(int argc, char** argv, const YAML::Node& root,
                       const std::string& general_section = "general_config");
RetargetRuntimeConfig loadRetargetRuntimeConfig(
    const YAML::Node& root, const std::string& config_dir);

}
