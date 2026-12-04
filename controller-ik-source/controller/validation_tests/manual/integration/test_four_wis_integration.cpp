/**
 * FourWISKinematics 集成测试
 *
 * 使用真实 rosbag 数据验证重构后的运动学求解器输出与原始代码一致。
 *
 * 测试数据来源：0807_wb_f_xxx4 rosbag（WB 整身录制）
 * 提取脚本：tools/extract_integration_test_data.py
 *
 * 测试逻辑：
 *   输入：/cmd_vel (vx, vy, omega_z) + prev_steer_rad（上一帧 body_cmd 的舵轮 position）
 *   期望输出：/body_cmd 里4个舵轮的 position（目标角）+ 4个轮毂的 velocity
 *
 * 重要说明：
 *   - 舵轮的 position = FourWISKinematics 纯运动学输出（可直接对比）
 *   - 轮毂的 velocity = FourWISKinematics 纯运动学输出（可直接对比）
 *   - 舵轮的 velocity = PD 控制输出（本测试不验证，需要 PD 状态历史）
 */

#include <gtest/gtest.h>
#include <cmath>
#include <array>
#include "four_wis_kinematics.h"
#include "four_wis_test_data_generated.h"  // 自动生成的测试数据

using namespace mpc_controller;
using namespace four_wis_test_data;

class FourWISIntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 参数来自 MZ2501_V1.0/controller.yaml 的 controller_stage2
        FourWISParams params;
        params.chassis_length = 0.320;  // m
        params.chassis_width  = 0.250;  // m
        params.wheel_radius   = 0.075;  // m
        params.hub_velocity_direction_signs = {-1, 1, 1, -1};  // FL, FR, RR, LR
        params.steer_limits[0] = {-2.3, 2.3};  // FL
        params.steer_limits[1] = {-2.3, 2.3};  // FR
        params.steer_limits[2] = {-2.3, 2.3};  // RR
        params.steer_limits[3] = {-2.3, 2.3};  // LR

        kinematics_ = std::make_unique<FourWISKinematics>(params);

        // 速度限位（用于 clipping，与原始 fillBodyCmdChassisFromVW 一致）
        vx_limit_ = 1.5;
        vy_limit_ = 1.5;
        omega_z_limit_ = 2.5;
        omega_z_direction_sign_ = 1;  // MZ2501_V1.0 配置
    }

    // 与原始 fillBodyCmdChassisFromVW 相同的 clipping 逻辑
    ChassisVelocity clipVelocity(const std::array<double, 3>& raw_cmd_vel) {
        ChassisVelocity cmd;
        cmd.vx = std::clamp(raw_cmd_vel[0], -vx_limit_, vx_limit_);
        cmd.vy = std::clamp(raw_cmd_vel[1], -vy_limit_, vy_limit_);
        double clipped_omega = std::clamp(raw_cmd_vel[2], -omega_z_limit_, omega_z_limit_);
        cmd.omega = clipped_omega * omega_z_direction_sign_;
        return cmd;
    }

    std::unique_ptr<FourWISKinematics> kinematics_;
    double vx_limit_, vy_limit_, omega_z_limit_;
    int omega_z_direction_sign_;
};

TEST_F(FourWISIntegrationTest, RosbagReplay300Frames) {
    // 统计
    int total_frames = 0;
    int passed_steer = 0;
    int passed_hub = 0;
    double max_steer_error = 0.0;
    double max_hub_error = 0.0;

    // 容差（纯运动学算法，误差应该极小）
    constexpr double kSteerTolerance = 1e-6;  // rad（约 0.00006 度）
    constexpr double kHubTolerance   = 1e-6;  // rad/s

    for (size_t i = 0; i < kFrameCount; ++i) {
        // 1. 准备输入
        ChassisVelocity cmd = clipVelocity(kCmdVel[i]);
        std::array<double, 4> prev_steer = kPrevSteer[i];

        // 2. 调用 FourWISKinematics
        FourWISResult result = kinematics_->solveWithContinuity(cmd, prev_steer);

        // 3. 对比输出
        bool frame_steer_ok = true;
        bool frame_hub_ok = true;

        for (int w = 0; w < 4; ++w) {
            // 舵轮目标角
            double computed_steer = result.wheels[w].steer_angle_rad;
            double expected_steer = kExpectedSteer[i][w];
            double steer_error = std::abs(computed_steer - expected_steer);

            if (steer_error > kSteerTolerance) {
                frame_steer_ok = false;
                if (i < 5) {  // 只打印前几帧的详细错误
                    ADD_FAILURE() << "Frame " << i << " Wheel " << w
                                  << " steer mismatch: computed=" << computed_steer
                                  << " expected=" << expected_steer
                                  << " error=" << steer_error << " rad";
                }
            }
            max_steer_error = std::max(max_steer_error, steer_error);

            // 轮毂速度
            double computed_hub = result.wheels[w].hub_velocity_rad_s;
            double expected_hub = kExpectedHubVel[i][w];
            double hub_error = std::abs(computed_hub - expected_hub);

            if (hub_error > kHubTolerance) {
                frame_hub_ok = false;
                if (i < 5) {
                    ADD_FAILURE() << "Frame " << i << " Wheel " << w
                                  << " hub_vel mismatch: computed=" << computed_hub
                                  << " expected=" << expected_hub
                                  << " error=" << hub_error << " rad/s";
                }
            }
            max_hub_error = std::max(max_hub_error, hub_error);
        }

        total_frames++;
        if (frame_steer_ok) passed_steer++;
        if (frame_hub_ok) passed_hub++;
    }

    // 汇总报告
    std::cout << "\n=== Integration Test Summary ===\n";
    std::cout << "Total frames:       " << total_frames << "\n";
    std::cout << "Steer pass rate:    " << passed_steer << "/" << total_frames
              << " (" << (100.0 * passed_steer / total_frames) << "%)\n";
    std::cout << "Hub pass rate:      " << passed_hub << "/" << total_frames
              << " (" << (100.0 * passed_hub / total_frames) << "%)\n";
    std::cout << "Max steer error:    " << max_steer_error << " rad\n";
    std::cout << "Max hub error:      " << max_hub_error << " rad/s\n";

    // 要求100% 通过（算法完全一致）
    EXPECT_EQ(passed_steer, total_frames) << "Steer angle mismatch detected";
    EXPECT_EQ(passed_hub, total_frames) << "Hub velocity mismatch detected";
}

// 单独测试第一帧（用于快速调试）
TEST_F(FourWISIntegrationTest, FirstFrameDetailed) {
    constexpr size_t i = 0;

    ChassisVelocity cmd = clipVelocity(kCmdVel[i]);
    std::array<double, 4> prev_steer = kPrevSteer[i];

    FourWISResult result = kinematics_->solveWithContinuity(cmd, prev_steer);

    std::cout << "\n=== Frame 0 Detailed ===\n";
    std::cout << "Input cmd_vel: vx=" << cmd.vx << " vy=" << cmd.vy << " omega=" << cmd.omega << "\n";
    std::cout << "prev_steer: [";
    for (int w = 0; w < 4; ++w) std::cout << prev_steer[w] << (w < 3 ? ", " : "]\n");

    std::cout << "\nWheel | Computed Steer | Expected Steer | Error (rad)\n";
    std::cout << "------|----------------|----------------|------------\n";
    for (int w = 0; w < 4; ++w) {
        printf("  %d   | %14.10f | %14.10f | %.2e\n",
               w,
               result.wheels[w].steer_angle_rad,
               kExpectedSteer[i][w],
               std::abs(result.wheels[w].steer_angle_rad - kExpectedSteer[i][w]));
    }

    std::cout << "\nWheel | Computed Hub   | Expected Hub   | Error (rad/s)\n";
    std::cout << "------|----------------|----------------|---------------\n";
    for (int w = 0; w < 4; ++w) {
        printf("  %d   | %14.10f | %14.10f | %.2e\n",
               w,
               result.wheels[w].hub_velocity_rad_s,
               kExpectedHubVel[i][w],
               std::abs(result.wheels[w].hub_velocity_rad_s - kExpectedHubVel[i][w]));
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
