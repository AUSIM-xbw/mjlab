#include <gtest/gtest.h>

#include <array>
#include <cmath>

#include "pure_rotation_steer_policy.h"

namespace {

constexpr double kLength = 0.320;
constexpr double kWidth = 0.250;
constexpr double kRadius = 0.075;
constexpr std::array<int, 4> kHubSigns{-1, 1, 1, -1};

}  // namespace

TEST(PureRotationSteerPolicy, KeepsContinuityIkForFirstFourFrames) {
    mpc_controller::PureRotationSteerPolicy policy(true);
    for (int frame = 1; frame <= 4; ++frame) {
        EXPECT_FALSE(policy.update(
            0.0, 0.0, -1.5, kLength, kWidth, kRadius, kHubSigns));
        EXPECT_EQ(policy.consecutiveFrames(), frame);
    }
}

TEST(PureRotationSteerPolicy, AppliesKinematicsDeadbandBeforeClassification) {
    mpc_controller::PureRotationSteerPolicy policy(true, 1);
    EXPECT_TRUE(policy.update(
        0.5e-6, -0.5e-6, 1.0, kLength, kWidth, kRadius, kHubSigns));
    EXPECT_FALSE(policy.update(
        1.1e-6, 0.0, 1.0, kLength, kWidth, kRadius, kHubSigns));
    EXPECT_EQ(policy.consecutiveFrames(), 0);
}

TEST(PureRotationSteerPolicy, LocksCanonicalTargetsOnFifthFrame) {
    mpc_controller::PureRotationSteerPolicy policy(true);
    for (int frame = 1; frame < 5; ++frame) {
        policy.update(0.0, 0.0, -1.5, kLength, kWidth, kRadius, kHubSigns);
    }
    const auto command = policy.update(
        0.0, 0.0, -1.5, kLength, kWidth, kRadius, kHubSigns);
    ASSERT_TRUE(command);
    EXPECT_TRUE(command->lock_entry);
    const double angle = std::atan2(kLength, kWidth);
    EXPECT_EQ(command->steer_targets,
              (std::array<double, 4>{angle, -angle, angle, -angle}));
}

TEST(PureRotationSteerPolicy, TranslationAndStaticFramesResetConfirmation) {
    mpc_controller::PureRotationSteerPolicy policy(true);
    for (int frame = 0; frame < 4; ++frame) {
        policy.update(0.0, 0.0, 1.0, kLength, kWidth, kRadius, kHubSigns);
    }
    EXPECT_FALSE(policy.update(
        0.01, 0.0, 1.0, kLength, kWidth, kRadius, kHubSigns));
    EXPECT_EQ(policy.consecutiveFrames(), 0);
    EXPECT_FALSE(policy.update(
        0.0, 0.0, 0.0, kLength, kWidth, kRadius, kHubSigns));
    EXPECT_EQ(policy.consecutiveFrames(), 0);
}

TEST(PureRotationSteerPolicy, DirectionReversalKeepsTargetsAndFlipsHubs) {
    mpc_controller::PureRotationSteerPolicy policy(true);
    std::optional<mpc_controller::CanonicalPureRotationCommand> negative;
    for (int frame = 0; frame < 5; ++frame) {
        negative = policy.update(
            0.0, 0.0, -1.5, kLength, kWidth, kRadius, kHubSigns);
    }
    ASSERT_TRUE(negative);
    const auto positive = policy.update(
        0.0, 0.0, 1.5, kLength, kWidth, kRadius, kHubSigns);
    ASSERT_TRUE(positive);
    EXPECT_FALSE(positive->lock_entry);
    EXPECT_EQ(positive->steer_targets, negative->steer_targets);
    for (size_t wheel = 0; wheel < 4; ++wheel) {
        EXPECT_NEAR(positive->hub_velocities[wheel],
                    -negative->hub_velocities[wheel], 1e-12);
    }
}

TEST(PureRotationSteerPolicy, DisabledPolicyIsExactNoOpAndResetsState) {
    mpc_controller::PureRotationSteerPolicy policy(true);
    policy.update(0.0, 0.0, 1.0, kLength, kWidth, kRadius, kHubSigns);
    policy.setEnabled(false);
    EXPECT_FALSE(policy.update(
        0.0, 0.0, 1.0, kLength, kWidth, kRadius, kHubSigns));
    EXPECT_EQ(policy.consecutiveFrames(), 0);
}
