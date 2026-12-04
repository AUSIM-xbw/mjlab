#include <cmath>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>

#include "wb_chain.h"
#include "wb_mpc_solver.h"

namespace {

WbParams makeParams() {
    WbParams params;
    params.wb_dt = 0.1;
    params.vx_limit = 0.3;
    params.vy_limit = 0.2;
    params.omega_z_limit = 0.4;
    params.max_accel_x = 0.2;
    params.max_accel_y = 0.3;
    params.max_domega = 0.4;
    params.body_joint_limit_map["Larm1_Joint"] =
        JointLimitConfig{-0.25, 0.25, 0.4, 0.5};
    params.body_joint_limit_map["Larm2_Joint"] =
        JointLimitConfig{-0.5, 0.5, 0.6, 0.8};
    return params;
}

mpc_base::MpcWeights makeWeights(int dimension) {
    mpc_base::MpcWeights weights;
    weights.Q = Eigen::VectorXd::Constant(dimension, 20.0);
    weights.R = Eigen::VectorXd::Constant(dimension, 0.01);
    weights.Rd = Eigen::VectorXd::Constant(dimension, 0.01);
    return weights;
}

TEST(WbMpcSolver, RejectsJointWithoutLimits) {
    const auto params = makeParams();
    WbMpcSolver solver(params, rclcpp::get_logger("test_wb_mpc_solver"));
    const std::vector<std::string> order{"Unknown_Joint"};
    solver.resetIfJointOrderChanged(order);

    std::string reason;
    EXPECT_FALSE(solver.ensureConfigured(5, 1, order, makeWeights(1), reason));
    EXPECT_EQ(reason, "u_box_limit_missing:Unknown_Joint");
}

TEST(WbMpcSolver, SolvesWithinStateVelocityAndDeltaControlBounds) {
    const auto params = makeParams();
    WbMpcSolver solver(params, rclcpp::get_logger("test_wb_mpc_solver"));
    const std::vector<std::string> order{"Larm1_Joint"};
    solver.resetIfJointOrderChanged(order);

    constexpr int horizon = 10;
    std::string reason;
    ASSERT_TRUE(solver.ensureConfigured(
        horizon, 1, order, makeWeights(1), reason)) << reason;

    const Eigen::VectorXd initial_state = Eigen::VectorXd::Zero(1);
    const Eigen::MatrixXd state_reference =
        Eigen::MatrixXd::Constant(1, horizon, 1.0);
    const Eigen::MatrixXd control_reference =
        Eigen::MatrixXd::Constant(1, horizon, 1.0);
    Eigen::MatrixXd optimized_state;
    Eigen::MatrixXd optimized_control;

    ASSERT_EQ(solver.solve(initial_state, state_reference, control_reference,
                           optimized_state, optimized_control),
              mpc_base::MpcStatus::kSuccess);
    ASSERT_EQ(optimized_state.rows(), 1);
    ASSERT_EQ(optimized_state.cols(), horizon);
    ASSERT_EQ(optimized_control.rows(), 1);
    ASSERT_EQ(optimized_control.cols(), horizon);

    for (int k = 0; k < horizon; ++k) {
        EXPECT_LE(std::abs(optimized_state(0, k)), 0.25 + 1e-4);
        EXPECT_LE(std::abs(optimized_control(0, k)), 0.4 + 1e-4);
        if (k > 0) {
            EXPECT_LE(std::abs(optimized_control(0, k) - optimized_control(0, k - 1)),
                      0.05 + 1e-4);
        }
    }
}

TEST(WbMpcSolver, UsesChassisVelocityAndAccelerationLimits) {
    const auto params = makeParams();
    WbMpcSolver solver(params, rclcpp::get_logger("test_wb_mpc_solver"));
    const std::vector<std::string> order{
        "base_x_joint", "base_y_joint", "base_yaw_joint"};
    solver.resetIfJointOrderChanged(order);

    constexpr int horizon = 8;
    std::string reason;
    ASSERT_TRUE(solver.ensureConfigured(
        horizon, 0, order, makeWeights(3), reason)) << reason;

    const Eigen::VectorXd initial_state = Eigen::VectorXd::Zero(3);
    const Eigen::MatrixXd state_reference =
        Eigen::MatrixXd::Constant(3, horizon, 5.0);
    const Eigen::MatrixXd control_reference =
        Eigen::MatrixXd::Constant(3, horizon, 5.0);
    Eigen::MatrixXd optimized_state;
    Eigen::MatrixXd optimized_control;

    ASSERT_EQ(solver.solve(initial_state, state_reference, control_reference,
                           optimized_state, optimized_control),
              mpc_base::MpcStatus::kSuccess);
    const std::array<double, 3> velocity_limits{0.3, 0.2, 0.4};
    const std::array<double, 3> delta_limits{0.02, 0.03, 0.04};
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < horizon; ++k) {
            EXPECT_LE(std::abs(optimized_control(i, k)), velocity_limits[i] + 1e-4);
            if (k > 0) {
                EXPECT_LE(std::abs(optimized_control(i, k) - optimized_control(i, k - 1)),
                          delta_limits[i] + 1e-4);
            }
        }
    }
}

TEST(WbMpcSolver, ReportsDimensionMismatchFromConfiguredSolver) {
    const auto params = makeParams();
    WbMpcSolver solver(params, rclcpp::get_logger("test_wb_mpc_solver"));
    const std::vector<std::string> order{"Larm1_Joint"};
    solver.resetIfJointOrderChanged(order);

    std::string reason;
    ASSERT_TRUE(solver.ensureConfigured(3, 1, order, makeWeights(1), reason));
    Eigen::MatrixXd optimized_state;
    Eigen::MatrixXd optimized_control;
    EXPECT_EQ(solver.solve(Eigen::VectorXd::Zero(2),
                           Eigen::MatrixXd::Zero(1, 3),
                           Eigen::MatrixXd::Zero(1, 3),
                           optimized_state, optimized_control),
              mpc_base::MpcStatus::kDimensionMismatch);
}

TEST(WbMpcSolver, ReconfiguresAfterJointSignatureChanges) {
    const auto params = makeParams();
    WbMpcSolver solver(params, rclcpp::get_logger("test_wb_mpc_solver"));
    std::string reason;

    const std::vector<std::string> first_order{"Larm1_Joint"};
    solver.resetIfJointOrderChanged(first_order);
    ASSERT_TRUE(solver.ensureConfigured(3, 1, first_order, makeWeights(1), reason));

    const std::vector<std::string> second_order{"Larm1_Joint", "Unknown_Joint"};
    solver.resetIfJointOrderChanged(second_order);
    reason.clear();
    EXPECT_FALSE(solver.ensureConfigured(3, 2, second_order, makeWeights(2), reason));
    EXPECT_EQ(reason, "u_box_limit_missing:Unknown_Joint");
}

}  // namespace
