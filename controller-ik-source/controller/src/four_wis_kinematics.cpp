#include "four_wis_kinematics.h"
#include <cmath>
#include <algorithm>

namespace mpc_controller {

FourWISKinematics::FourWISKinematics(const FourWISParams& params)
    : params_(params) {
    initWheelPositions();
}

void FourWISKinematics::initWheelPositions() {
    const double half_L = params_.chassis_length * 0.5;
    const double half_W = params_.chassis_width * 0.5;

    // 轮子位置（相对底盘中心）
    // 坐标系：x 向前，y 向左
    wheel_positions_ = {{
        { half_L,  half_W},  // LF: 左前
        { half_L, -half_W},  // RF: 右前
        {-half_L, -half_W},  // RR: 右后
        {-half_L,  half_W}   // LR: 左后
    }};
}

FourWISResult FourWISKinematics::solveInverseKinematics(
    const ChassisVelocity& cmd) const {

    // 对于无历史版本，使用零作为 prev_steer_angles
    std::array<double, 4> zero_prev = {0.0, 0.0, 0.0, 0.0};
    return solveWithContinuity(cmd, zero_prev);
}

FourWISResult FourWISKinematics::solveWithContinuity(
    const ChassisVelocity& cmd,
    const std::array<double, 4>& prev_steer_angles) const {

    FourWISResult result;
    result.is_static = false;

    // 应用死区过滤
    const double filtered_vx = (std::abs(cmd.vx) < kDeadband) ? 0.0 : cmd.vx;
    const double filtered_vy = (std::abs(cmd.vy) < kDeadband) ? 0.0 : cmd.vy;
    const double filtered_omega = (std::abs(cmd.omega) < kDeadband) ? 0.0 : cmd.omega;

    // 判断是否静止
    const bool is_static = (filtered_vx == 0.0 && filtered_vy == 0.0 && filtered_omega == 0.0);
    result.is_static = is_static;

    if (is_static) {
        // 静止状态：保持当前舵轮角度，轮毂速度为0
        for (size_t i = 0; i < 4; ++i) {
            result.wheels[i].steer_angle_rad = prev_steer_angles[i];
            result.wheels[i].hub_velocity_rad_s = 0.0;
            result.wheels[i].flipped = false;
        }
        return result;
    }

    // 计算各轮子的期望速度和舵轮角度
    for (size_t i = 0; i < 4; ++i) {
        const double wheel_x = wheel_positions_[i][0];
        const double wheel_y = wheel_positions_[i][1];

        // 计算轮子速度（考虑旋转引起的附加速度）
        const double wheel_vx = filtered_vx - filtered_omega * wheel_y;
        const double wheel_vy = filtered_vy + filtered_omega * wheel_x;
        const double wheel_speed = std::hypot(wheel_vx, wheel_vy);

        // 如果该轮子速度接近零，保持当前角度
        if (wheel_speed < kDeadband) {
            result.wheels[i].steer_angle_rad = prev_steer_angles[i];
            result.wheels[i].hub_velocity_rad_s = 0.0;
            result.wheels[i].flipped = false;
            continue;
        }

        // 计算期望舵轮角度和轮毂速度
        // 注意：atan2(vy, vx) 给出速度方向，舵轮角度需要取负
        const double desired_steer = -std::atan2(wheel_vy, wheel_vx);
        const double desired_hub_vel = wheel_speed / params_.wheel_radius;

        // 选择最佳候选角度（考虑连续性和限位）
        result.wheels[i] = selectBestCandidate(
            desired_steer,
            desired_hub_vel,
            prev_steer_angles[i],
            i
        );
    }

    return result;
}

WheelCommand FourWISKinematics::selectBestCandidate(
    double desired_steer,
    double desired_hub_vel,
    double prev_steer,
    size_t wheel_idx) const {

    // 生成三个候选角度（相差 2π 的等价角度）
    const std::array<double, 3> candidates = {
        desired_steer - M_PI,
        desired_steer,
        desired_steer + M_PI
    };

    const double steer_min = params_.steer_limits[wheel_idx].first;
    const double steer_max = params_.steer_limits[wheel_idx].second;

    bool has_candidate = false;
    WheelCommand best;
    best.steer_angle_rad = 0.0;
    best.hub_velocity_rad_s = 0.0;
    best.flipped = false;
    double best_dist = std::numeric_limits<double>::max();

    // 遍历候选角度，选择最优的
    for (double candidate : candidates) {
        // 检查是否在限位范围内（留一点容差）
        if (candidate < steer_min - 1e-9 || candidate > steer_max + 1e-9) {
            continue;
        }

        // 判断是否需要反转轮子
        // 如果候选角度与期望角度相差 > 90度，说明轮子需要反向行驶
        const bool flips_hub = std::abs(normalizeAngle(candidate - desired_steer)) > M_PI * 0.5;
        const double candidate_hub_vel = flips_hub ? -desired_hub_vel : desired_hub_vel;

        // 计算与历史角度的距离
        const double dist = std::abs(candidate - prev_steer);

        // 选择标准：
        // 1. 优先选择距离更近的
        // 2. 若距离相近（在容差内），优先选择不反转的
        if (!has_candidate ||
            dist < best_dist - kCandidateTieTolerance ||
            (std::abs(dist - best_dist) <= kCandidateTieTolerance &&
             best.flipped && !flips_hub))
        {
            best.steer_angle_rad = candidate;
            best.hub_velocity_rad_s = candidate_hub_vel;
            best.flipped = flips_hub;
            best_dist = dist;
            has_candidate = true;
        }
    }

    // 如果没有合法候选（理论上不应该发生，除非限位过严），则强制 clamp
    if (!has_candidate) {
        best.steer_angle_rad = std::clamp(desired_steer, steer_min, steer_max);
        best.hub_velocity_rad_s = desired_hub_vel;
        best.flipped = false;
    }

    // 应用轮毂速度方向符号
    best.hub_velocity_rad_s *= static_cast<double>(params_.hub_velocity_direction_signs[wheel_idx]);

    return best;
}

std::array<double, 2> FourWISKinematics::computeWheelVelocity(
    const ChassisVelocity& cmd, size_t wheel_idx) const {

    const double wheel_x = wheel_positions_[wheel_idx][0];
    const double wheel_y = wheel_positions_[wheel_idx][1];

    const double wheel_vx = cmd.vx - cmd.omega * wheel_y;
    const double wheel_vy = cmd.vy + cmd.omega * wheel_x;

    return {wheel_vx, wheel_vy};
}

double FourWISKinematics::normalizeAngle(double angle) {
    while (angle > M_PI) {
        angle -= 2.0 * M_PI;
    }
    while (angle < -M_PI) {
        angle += 2.0 * M_PI;
    }
    return angle;
}

}  // namespace mpc_controller
