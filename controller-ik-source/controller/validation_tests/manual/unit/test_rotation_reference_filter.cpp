#include <gtest/gtest.h>

#include <limits>
#include <string>
#include <vector>

#include "rotation_reference_filter.h"

TEST(RotationPhaseMetadata, ValidatesEnabledMarkersOnly) {
    std::string error;
    mpc_controller::RotationPhaseMetadata metadata;
    metadata.start_rotation_end_time = std::numeric_limits<double>::quiet_NaN();
    metadata.terminal_rotation_start_time = -10.0;
    EXPECT_TRUE(mpc_controller::validateRotationPhaseMetadata(
        metadata, 6.0, error));

    metadata.has_start_rotation = true;
    EXPECT_FALSE(mpc_controller::validateRotationPhaseMetadata(
        metadata, 6.0, error));
    metadata.start_rotation_end_time = 6.1;
    EXPECT_FALSE(mpc_controller::validateRotationPhaseMetadata(
        metadata, 6.0, error));
    metadata.start_rotation_end_time = 1.0;
    metadata.has_terminal_rotation = true;
    metadata.terminal_rotation_start_time = -0.1;
    EXPECT_FALSE(mpc_controller::validateRotationPhaseMetadata(
        metadata, 6.0, error));
    metadata.terminal_rotation_start_time =
        std::numeric_limits<double>::infinity();
    EXPECT_FALSE(mpc_controller::validateRotationPhaseMetadata(
        metadata, 6.0, error));
    metadata.terminal_rotation_start_time = 4.5;
    EXPECT_TRUE(mpc_controller::validateRotationPhaseMetadata(
        metadata, 6.0, error)) << error;
}

TEST(RotationReferenceMask, MapsOnlyNewHorizonColumnsAtPhaseBoundaries) {
    const mpc_controller::RotationPhaseMetadata metadata{
        true, 3.0, true, 5.0};
    std::vector<bool> start_mask;
    std::vector<bool> terminal_mask;

    mpc_controller::buildRotationReferenceMasks(
        0.0, 6, 1.0, 2, metadata, start_mask, terminal_mask);

    EXPECT_EQ(start_mask, (std::vector<bool>{true, false, false, false}));
    EXPECT_EQ(terminal_mask, (std::vector<bool>{false, false, true, true}));
}

TEST(RotationReferenceMask, TerminalRotationContinuesThroughGracePeriod) {
    const mpc_controller::RotationPhaseMetadata metadata{
        false, 0.0, true, 4.0};
    std::vector<bool> start_mask;
    std::vector<bool> terminal_mask;

    mpc_controller::buildRotationReferenceMasks(
        6.5, 4, 0.1, 0, metadata, start_mask, terminal_mask);

    EXPECT_EQ(start_mask, (std::vector<bool>{false, false, false, false}));
    EXPECT_EQ(terminal_mask, (std::vector<bool>{true, true, true, true}));
}

TEST(RotationReferenceMask, EmptyWhenDelayConsumesHorizon) {
    const mpc_controller::RotationPhaseMetadata metadata{
        true, 1.0, true, 2.0};
    std::vector<bool> start_mask{true};
    std::vector<bool> terminal_mask{true};

    mpc_controller::buildRotationReferenceMasks(
        0.0, 3, 0.1, 4, metadata, start_mask, terminal_mask);

    EXPECT_TRUE(start_mask.empty());
    EXPECT_TRUE(terminal_mask.empty());
}

TEST(RotationReferenceFilter, PreservesDelayHistoryAndAngularCommands) {
    Eigen::MatrixXd output(2, 7);
    output << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
              0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7;
    const Eigen::MatrixXd original = output;
    const std::vector<bool> start_mask{false, true, false, false, false};
    const std::vector<bool> terminal_mask{false, false, true, true};

    mpc_controller::filterRotationReferenceLinearVelocity(
        output, start_mask, terminal_mask, 2);

    EXPECT_DOUBLE_EQ(output(0, 0), original(0, 0));
    EXPECT_DOUBLE_EQ(output(0, 1), original(0, 1));
    EXPECT_DOUBLE_EQ(output(0, 2), original(0, 2));
    EXPECT_DOUBLE_EQ(output(0, 3), 0.0);
    EXPECT_DOUBLE_EQ(output(0, 4), 0.0);
    EXPECT_DOUBLE_EQ(output(0, 5), 0.0);
    EXPECT_DOUBLE_EQ(output(0, 6), original(0, 6));
    EXPECT_TRUE(output.row(1).isApprox(original.row(1), 0.0));
}

TEST(RotationReferenceFilter, MarkerFreeReplacementLeavesOutputUntouched) {
    Eigen::MatrixXd output(2, 3);
    output << 1.0, 2.0, 3.0, -1.0, -2.0, -3.0;
    const Eigen::MatrixXd original = output;

    mpc_controller::filterRotationReferenceLinearVelocity(
        output, {}, {}, 1);

    EXPECT_TRUE(output.isApprox(original, 0.0));
}
