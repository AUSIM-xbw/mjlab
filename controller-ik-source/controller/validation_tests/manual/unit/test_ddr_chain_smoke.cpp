#include <gtest/gtest.h>
#include <memory>
#include "ddr_chain.h"
#include "mpc_common.h"

// 冒烟测试：验证 DdrChain::fillBodyCmdChassisFromVW 的基本输出格式
// 这不是完整的集成测试，只检查函数能正常运行且输出格式正确

TEST(DdrChainSmokeTest, FillBodyCmdBasicOutput) {
    // 最小参数配置
    DdrParams params;
    params.dt = 0.1;
    params.T = 10;
    params.delay_num = 0;
    params.du_th = 0.01;
    params.max_iter = 100;
    params.Q = {1.0, 1.0, 0.0, 1.0};
    params.R = {0.1, 0.1};
    params.Rd = {0.01, 0.01};
    params.max_omega = 2.0;
    params.max_speed = 1.0;
    params.min_speed = -1.0;
    params.max_accel = 2.0;
    params.chassis_length = 0.56;
    params.chassis_width = 0.475;
    params.wheel_radius = 0.076;
    params.vx_limit = 1.0;
    params.vy_limit = 1.0;
    params.omega_z_limit = 2.0;
    params.omega_z_direction_sign = 1.0;
    params.hub_velocity_direction_signs = {1, 1, 1, 1};
    params.steer_vel_ctrl_kp = 6.0;
    params.steer_vel_ctrl_kd = 0.5;
    params.steer_max_velocity_rad_s = 6.283;
    params.steer_static_hold_error_deadband = 0.001;
    params.steer_static_hold_target_delta_threshold = 0.000001;
    params.steer_limits = {{{-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}}};

    DdrPubHandles pubs;  // 空发布句柄（测试不需要）
    auto clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
    auto logger = rclcpp::get_logger("test_ddr_chain");
    WorkChainStateMachine state_machine;
    std::atomic<int> deadzone_scale{10};
    auto on_transition = [](){};

    // 创建 DdrChain 实例
    DdrChain ddr_chain(params, pubs, clock, logger, state_machine, deadzone_scale, on_transition);

    // 准备输入
    geometry_msgs::msg::Twist cmd_vel;
    cmd_vel.linear.x = 0.5;   // 前进 0.5 m/s
    cmd_vel.linear.y = 0.0;
    cmd_vel.angular.z = 0.0;

    sensor_msgs::msg::JointState body_cmd;
    FeedbackSnapshot fb;  // 空反馈

    // 调用被测函数
    ASSERT_NO_THROW({
        ddr_chain.readControlInto(body_cmd, cmd_vel, fb);
    });

    // 验证输出格式
    EXPECT_EQ(body_cmd.name.size(), body_cmd.position.size());
    EXPECT_EQ(body_cmd.name.size(), body_cmd.velocity.size());

    // 应该包含 8 个底盘关节（4个舵轮 + 4个轮毂）
    EXPECT_GE(body_cmd.name.size(), 8);

    // 检查关节名称包含预期的舵轮和轮毂关节
    bool has_steer = false;
    bool has_hub = false;
    for (const auto& name : body_cmd.name) {
        if (name.find("Steer") != std::string::npos) has_steer = true;
        if (name.find("Hub") != std::string::npos) has_hub = true;
    }
    EXPECT_TRUE(has_steer) << "Output should contain steer joints";
    EXPECT_TRUE(has_hub) << "Output should contain hub joints";

    // 检查数值有效性（不应有 NaN 或 Inf）
    for (size_t i = 0; i < body_cmd.position.size(); ++i) {
        EXPECT_TRUE(std::isfinite(body_cmd.position[i]))
            << "Position[" << i << "] (" << body_cmd.name[i] << ") is not finite";
        EXPECT_TRUE(std::isfinite(body_cmd.velocity[i]))
            << "Velocity[" << i << "] (" << body_cmd.name[i] << ") is not finite";
    }
}

TEST(DdrChainSmokeTest, FillBodyCmdStaticCase) {
    // 测试静止状态
    DdrParams params;
    params.dt = 0.1;
    params.T = 10;
    params.delay_num = 0;
    params.du_th = 0.01;
    params.max_iter = 100;
    params.Q = {1.0, 1.0, 0.0, 1.0};
    params.R = {0.1, 0.1};
    params.Rd = {0.01, 0.01};
    params.max_omega = 2.0;
    params.max_speed = 1.0;
    params.min_speed = -1.0;
    params.max_accel = 2.0;
    params.chassis_length = 0.56;
    params.chassis_width = 0.475;
    params.wheel_radius = 0.076;
    params.vx_limit = 1.0;
    params.vy_limit = 1.0;
    params.omega_z_limit = 2.0;
    params.omega_z_direction_sign = 1.0;
    params.hub_velocity_direction_signs = {1, 1, 1, 1};
    params.steer_vel_ctrl_kp = 6.0;
    params.steer_vel_ctrl_kd = 0.5;
    params.steer_max_velocity_rad_s = 6.283;
    params.steer_static_hold_error_deadband = 0.001;
    params.steer_static_hold_target_delta_threshold = 0.000001;
    params.steer_limits = {{{-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}}};

    DdrPubHandles pubs;
    auto clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
    auto logger = rclcpp::get_logger("test_ddr_chain");
    WorkChainStateMachine state_machine;
    std::atomic<int> deadzone_scale{10};
    auto on_transition = [](){};

    DdrChain ddr_chain(params, pubs, clock, logger, state_machine, deadzone_scale, on_transition);

    geometry_msgs::msg::Twist cmd_vel;  // 全零速度
    sensor_msgs::msg::JointState body_cmd;
    FeedbackSnapshot fb;

    ASSERT_NO_THROW({
        ddr_chain.readControlInto(body_cmd, cmd_vel, fb);
    });

    // 静止状态下，轮毂速度应该为 0
    for (size_t i = 0; i < body_cmd.name.size(); ++i) {
        if (body_cmd.name[i].find("Hub") != std::string::npos) {
            EXPECT_NEAR(body_cmd.velocity[i], 0.0, 1e-6)
                << "Hub velocity should be zero in static case";
        }
    }
}

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    int result = RUN_ALL_TESTS();
    rclcpp::shutdown();
    return result;
}
