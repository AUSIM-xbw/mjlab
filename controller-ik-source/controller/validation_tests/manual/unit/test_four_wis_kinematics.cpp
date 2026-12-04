#include <gtest/gtest.h>
#include <cmath>
#include <array>
#include <memory>

#include "four_wis_kinematics.h"

using namespace mpc_controller;

// 测试夹具
class FourWISKinematicsTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 典型的机器人参数（基于 mpc_controller 配置）
        params_.chassis_length = 0.56;  // 轴距 56cm
        params_.chassis_width = 0.475;   // 轮距 47.5cm
        params_.wheel_radius = 0.076;    // 轮半径 7.6cm

        // 舵轮角度限位（对称）
        for (int i = 0; i < 4; ++i) {
            params_.steer_limits[i] = {-M_PI, M_PI};
        }

        // 轮毂速度方向符号（通常全为1或特定模式）
        params_.hub_velocity_direction_signs = {1, 1, 1, 1};

        // 初始化运动学求解器
        kinematics_.reset(new FourWISKinematics(params_));
    }

    // 辅助函数：比较两个浮点数是否近似相等
    bool isNear(double a, double b, double tol = 1e-6) {
        return std::abs(a - b) < tol;
    }

    // 辅助函数：角度归一化到 [-π, π]
    double normalizeAngle(double angle) {
        while (angle > M_PI) angle -= 2.0 * M_PI;
        while (angle < -M_PI) angle += 2.0 * M_PI;
        return angle;
    }

    FourWISParams params_;
    std::unique_ptr<FourWISKinematics> kinematics_;
};

// ============================================================================
// 测试用例 1：纯前进运动
// ============================================================================
TEST_F(FourWISKinematicsTest, PureForwardMotion) {
    ChassisVelocity cmd{1.0, 0.0, 0.0};  // 1 m/s 前向，无横移，无旋转

    FourWISResult result = kinematics_->solveInverseKinematics(cmd);

    // 预期结果：
    // - 所有舵轮角度应为 0（或接近0）
    // - 所有轮毂速度应相同且为正
    // - 轮毂角速度 = 线速度 / 轮半径 = 1.0 / 0.076 ≈ 13.16 rad/s

    EXPECT_FALSE(result.is_static);

    for (size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(result.wheels[i].steer_angle_rad, 0.0, 1e-6)
            << "Wheel " << i << " steer angle should be 0 for pure forward motion";
        EXPECT_NEAR(result.wheels[i].hub_velocity_rad_s, 1.0 / params_.wheel_radius, 1e-3)
            << "Wheel " << i << " hub velocity mismatch";
        EXPECT_FALSE(result.wheels[i].flipped)
            << "Wheel " << i << " should not be flipped";
    }
}

// ============================================================================
// 测试用例 2：原地旋转
// ============================================================================
TEST_F(FourWISKinematicsTest, InPlaceRotation) {
    ChassisVelocity cmd{0.0, 0.0, 1.0};  // 无平移，1 rad/s 旋转

    FourWISResult result = kinematics_->solveInverseKinematics(cmd);

    // 预期结果：
    // - 各轮速度与其到中心的距离成正比
    // - 舵轮角度由运动学 + 角度连续性优化共同决定
    //
    // 运动学计算（LF轮）：
    //   wheel_vx = -omega * wheel_y = -1.0 * 0.2375 = -0.2375
    //   wheel_vy = omega * wheel_x = 1.0 * 0.28 = 0.28
    //   desired_steer = -atan2(0.28, -0.2375) ≈ -2.276 rad
    //
    // 角度连续性优化（从 prev=0 出发）：
    //   选择候选 desired + π ≈ 0.867 rad（最接近0）

    const double half_L = params_.chassis_length * 0.5;
    const double half_W = params_.chassis_width * 0.5;
    const double radius = std::hypot(half_L, half_W);
    const double expected_hub_vel = (cmd.omega * radius) / params_.wheel_radius;

    EXPECT_FALSE(result.is_static);

    // 检查所有轮子的速度幅值是否正确
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(std::abs(result.wheels[i].hub_velocity_rad_s), expected_hub_vel, 1e-3)
            << "Wheel " << i << " hub velocity mismatch";
    }

    // 检查舵轮角度是否形成合理的旋转模式
    // 对于原地旋转，相对的轮子角度差应接近 π（或0，取决于是否翻转）
    for (size_t i = 0; i < 4; ++i) {
        // 只验证角度在合理范围内（经过角度连续性优化后）
        EXPECT_GE(result.wheels[i].steer_angle_rad, -M_PI);
        EXPECT_LE(result.wheels[i].steer_angle_rad, M_PI);
    }
}

// ============================================================================
// 测试用例 3：纯横移
// ============================================================================
TEST_F(FourWISKinematicsTest, PureLateralMotion) {
    ChassisVelocity cmd{0.0, 1.0, 0.0};  // 无前向，1 m/s 侧向，无旋转

    FourWISResult result = kinematics_->solveInverseKinematics(cmd);

    // 预期结果：
    // - 所有舵轮角度应为 ±π/2（90度）
    // - 所有轮毂速度应相同

    EXPECT_FALSE(result.is_static);

    const double expected_hub_vel = 1.0 / params_.wheel_radius;

    for (size_t i = 0; i < 4; ++i) {
        double steer_angle = result.wheels[i].steer_angle_rad;
        EXPECT_TRUE(isNear(std::abs(steer_angle), M_PI / 2.0, 1e-6))
            << "Wheel " << i << " steer angle should be ±90° for lateral motion";
        EXPECT_NEAR(std::abs(result.wheels[i].hub_velocity_rad_s), expected_hub_vel, 1e-3)
            << "Wheel " << i << " hub velocity mismatch";
    }
}

// ============================================================================
// 测试用例 4：组合运动（对角线）
// ============================================================================
TEST_F(FourWISKinematicsTest, DiagonalMotion) {
    ChassisVelocity cmd{0.707, 0.707, 0.0};  // 45度对角线运动，~1 m/s

    FourWISResult result = kinematics_->solveInverseKinematics(cmd);

    // 预期结果：
    // - 所有舵轮角度应接近 -45度（-π/4）
    // - 所有轮速应相同

    EXPECT_FALSE(result.is_static);

    const double expected_steer = -M_PI / 4.0;  // atan2(vy, vx) = atan2(0.707, 0.707)
    const double expected_speed = std::hypot(0.707, 0.707) / params_.wheel_radius;

    for (size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(result.wheels[i].steer_angle_rad, expected_steer, 1e-3)
            << "Wheel " << i << " steer angle mismatch";
        EXPECT_NEAR(std::abs(result.wheels[i].hub_velocity_rad_s), expected_speed, 1e-3)
            << "Wheel " << i << " hub velocity mismatch";
    }
}

// ============================================================================
// 测试用例 5：静止状态
// ============================================================================
TEST_F(FourWISKinematicsTest, StaticState) {
    ChassisVelocity cmd{0.0, 0.0, 0.0};  // 完全静止

    FourWISResult result = kinematics_->solveInverseKinematics(cmd);

    // 预期结果：
    // - is_static 应为 true
    // - 轮毂速度应全为 0

    EXPECT_TRUE(result.is_static);

    for (size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(result.wheels[i].hub_velocity_rad_s, 0.0, 1e-6)
            << "Wheel " << i << " should have zero velocity in static state";
    }
}

// ============================================================================
// 测试用例 6：角度连续化
// ============================================================================
TEST_F(FourWISKinematicsTest, AngleContinuity) {
    // 场景：当前舵轮角度为 0.1 rad，目标运动产生期望角度接近当前位置
    ChassisVelocity cmd{-0.5, 0.866, 0.0};  // 产生约 2.0 rad 的舵轮角度
    std::array<double, 4> prev_angles = {0.1, 0.1, 0.1, 0.1};

    FourWISResult result = kinematics_->solveWithContinuity(cmd, prev_angles);

    // 预期结果：
    // - 选择的角度应是最接近 prev_angles 的候选
    // - 角度变化应 < π（不应跳跃超过半圈）

    for (size_t i = 0; i < 4; ++i) {
        double angle_change = normalizeAngle(result.wheels[i].steer_angle_rad - prev_angles[i]);
        EXPECT_LT(std::abs(angle_change), M_PI)
            << "Wheel " << i << " angle change should be < π for continuity";
    }
}

// ============================================================================
// 测试用例 7：舵轮限位约束
// ============================================================================
TEST_F(FourWISKinematicsTest, SteerAngleLimits) {
    // 设置有限的舵轮角度范围
    params_.steer_limits[0] = {-M_PI / 2.0, M_PI / 2.0};  // LF: ±90度
    params_.steer_limits[1] = {-M_PI / 2.0, M_PI / 2.0};  // RF
    params_.steer_limits[2] = {-M_PI / 2.0, M_PI / 2.0};  // RR
    params_.steer_limits[3] = {-M_PI / 2.0, M_PI / 2.0};  // LR

    kinematics_.reset(new FourWISKinematics(params_));  // 重新初始化

    // 产生一个需要 > 90度 舵轮角度的运动
    ChassisVelocity cmd{-1.0, 0.0, 0.0};  // 后退，期望角度约为 π (180度)

    FourWISResult result = kinematics_->solveInverseKinematics(cmd);

    // 预期结果：
    // - 所有舵轮角度应在 [-π/2, π/2] 范围内
    // - 可能需要反转轮子（flipped = true）来满足限位

    for (size_t i = 0; i < 4; ++i) {
        EXPECT_GE(result.wheels[i].steer_angle_rad, params_.steer_limits[i].first)
            << "Wheel " << i << " angle below lower limit";
        EXPECT_LE(result.wheels[i].steer_angle_rad, params_.steer_limits[i].second)
            << "Wheel " << i << " angle above upper limit";
    }
}

// ============================================================================
// 测试用例 8：轮子反转逻辑
// ============================================================================
TEST_F(FourWISKinematicsTest, WheelFlipLogic) {
    // 当候选角度与期望角度相差 > 90度时，应反转轮子

    ChassisVelocity cmd{-1.0, 0.0, 0.0};  // 后退
    std::array<double, 4> prev_angles = {0.0, 0.0, 0.0, 0.0};  // 当前朝前

    FourWISResult result = kinematics_->solveWithContinuity(cmd, prev_angles);

    // 预期结果：
    // - 如果舵轮接近 0，期望方向是 π（后向）
    // - 可能选择保持角度为 0 但反转轮子（flipped=true, hub_vel 取负）

    for (size_t i = 0; i < 4; ++i) {
        if (result.wheels[i].flipped) {
            // 反转时，角度应接近当前值，速度应为负
            EXPECT_NEAR(result.wheels[i].steer_angle_rad, prev_angles[i], M_PI / 4.0)
                << "Wheel " << i << " should keep angle close when flipped";
            // 速度符号由 hub_velocity_direction_signs 和反转共同决定
        }
    }
}

// ============================================================================
// 主函数
// ============================================================================
int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
