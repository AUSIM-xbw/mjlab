#include <gtest/gtest.h>

#include "wb_chain.h"
#include "wb_mpc_problem_builder.h"

namespace {

TEST(WbMpcProblemBuilder, BuildsTwoStageAndTerminalWeightsByQpOrder) {
    WbParams params;
    params.wb_gripper_enable_staged = false;
    params.wb_chassis_matrix_q = {10.0, 20.0, 30.0};
    params.wb_chassis_matrix_r = {1.0, 2.0, 3.0};
    params.wb_chassis_matrix_rd = {4.0, 5.0, 6.0};
    params.wb_arm_matrix_q = {40.0, 50.0};
    params.wb_arm_matrix_q_terminal = {400.0, 500.0};
    params.wb_arm_matrix_r = {7.0, 8.0};
    params.wb_arm_matrix_rd = {9.0, 10.0};
    params.wb_gripper_matrix_q = {60.0};
    params.wb_gripper_matrix_q_terminal = {600.0};
    params.wb_gripper_matrix_r = {11.0};
    params.wb_gripper_matrix_rd = {12.0};

    const std::vector<std::string> order{
        "base_x_joint", "Lgripper_Joint", "Larm1_Joint",
        "base_y_joint", "Larm2_Joint", "base_yaw_joint"};
    const auto weights = WbMpcProblemBuilder(params).buildWeights(order, 3);

    ASSERT_EQ(weights.Q.size(), 6);
    EXPECT_DOUBLE_EQ(weights.Q(0), 10.0);
    EXPECT_DOUBLE_EQ(weights.Q(1), 60.0);
    EXPECT_DOUBLE_EQ(weights.Q(2), 40.0);
    EXPECT_DOUBLE_EQ(weights.Q(3), 20.0);
    EXPECT_DOUBLE_EQ(weights.Q(4), 50.0);
    EXPECT_DOUBLE_EQ(weights.Q(5), 30.0);
    ASSERT_EQ(weights.Q_terminal.size(), 6);
    EXPECT_DOUBLE_EQ(weights.Q_terminal(0), 10.0);
    EXPECT_DOUBLE_EQ(weights.Q_terminal(1), 600.0);
    EXPECT_DOUBLE_EQ(weights.Q_terminal(2), 400.0);
    EXPECT_DOUBLE_EQ(weights.Q_terminal(3), 20.0);
    EXPECT_DOUBLE_EQ(weights.Q_terminal(4), 500.0);
    EXPECT_DOUBLE_EQ(weights.Q_terminal(5), 30.0);
    EXPECT_DOUBLE_EQ(weights.R(0), 1.0);
    EXPECT_DOUBLE_EQ(weights.R(1), 11.0);
    EXPECT_DOUBLE_EQ(weights.R(2), 7.0);
    EXPECT_DOUBLE_EQ(weights.R(3), 2.0);
    EXPECT_DOUBLE_EQ(weights.R(4), 8.0);
    EXPECT_DOUBLE_EQ(weights.R(5), 3.0);
    EXPECT_DOUBLE_EQ(weights.Rd(1), 12.0);
}

TEST(WbMpcProblemBuilder, BuildsStagedGripperAndArmTerminalWeights) {
    WbParams params;
    params.wb_gripper_enable_staged = true;
    params.wb_gripper_stage_boundaries = {1, 3};
    params.wb_gripper_matrix_q_stage_0 = {100.0};
    params.wb_gripper_matrix_q_stage_1 = {200.0};
    params.wb_gripper_matrix_q_stage_2 = {300.0};
    params.wb_chassis_matrix_q = {10.0, 20.0, 30.0};
    params.wb_arm_matrix_q = {40.0};
    params.wb_arm_matrix_q_terminal = {400.0};

    const std::vector<std::string> order{
        "Lgripper_Joint", "Larm1_Joint", "base_x_joint"};
    const auto weights = WbMpcProblemBuilder(params).buildWeights(order, 4);

    ASSERT_EQ(weights.Q_per_step.size(), 4u);
    EXPECT_DOUBLE_EQ(weights.Q_per_step[0](0), 100.0);
    EXPECT_DOUBLE_EQ(weights.Q_per_step[1](0), 200.0);
    EXPECT_DOUBLE_EQ(weights.Q_per_step[2](0), 200.0);
    EXPECT_DOUBLE_EQ(weights.Q_per_step[3](0), 300.0);
    EXPECT_DOUBLE_EQ(weights.Q_per_step[0](1), 40.0);
    EXPECT_DOUBLE_EQ(weights.Q_per_step[3](1), 400.0);
    EXPECT_DOUBLE_EQ(weights.Q_per_step[0](2), 10.0);
}

TEST(WbMpcProblemBuilder, UsesFallbacksForShortOrMissingWeightVectors) {
    WbParams params;
    params.wb_gripper_enable_staged = false;
    params.wb_chassis_matrix_q = {9.0};
    params.wb_arm_matrix_q = {8.0};
    const std::vector<std::string> order{
        "base_x_joint", "base_y_joint", "Larm1_Joint", "Larm2_Joint"};
    const auto weights = WbMpcProblemBuilder(params).buildWeights(order, 0);

    ASSERT_EQ(weights.Q.size(), 4);
    EXPECT_DOUBLE_EQ(weights.Q(0), 9.0);
    EXPECT_DOUBLE_EQ(weights.Q(1), 9.0);
    EXPECT_DOUBLE_EQ(weights.Q(2), 8.0);
    EXPECT_DOUBLE_EQ(weights.Q(3), 8.0);
    EXPECT_DOUBLE_EQ(weights.R(0), 1.0);
    EXPECT_DOUBLE_EQ(weights.Rd(0), 0.1);
}

TEST(WbMpcProblemBuilder, ReshapesFlatReferencesIntoSolverColumns) {
    WbParams params;
    WbMpcProblemBuilder builder(params);
    Eigen::VectorXd x(6);
    Eigen::VectorXd u(6);
    x << 1, 2, 3, 4, 5, 6;
    u << 10, 20, 30, 40, 50, 60;
    Eigen::MatrixXd xm;
    Eigen::MatrixXd um;

    builder.reshapeReferences(x, u, 2, 3, xm, um);

    ASSERT_EQ(xm.rows(), 3);
    ASSERT_EQ(xm.cols(), 2);
    EXPECT_EQ(xm(0, 0), 1);
    EXPECT_EQ(xm(2, 0), 3);
    EXPECT_EQ(xm(0, 1), 4);
    EXPECT_EQ(xm(2, 1), 6);
    EXPECT_EQ(um(0, 0), 10);
    EXPECT_EQ(um(2, 1), 60);
}

}  // namespace
