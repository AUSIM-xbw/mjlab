#include <limits>
#include <unordered_map>

#include <gtest/gtest.h>

#include "joint_feedback_policy.h"
#include "viservo_body_command_limiter.h"

namespace {

JointLimitConfig limits(double dq = 2.0, double ddq = 0.5,
                        double q_min = -10.0, double q_max = 10.0) {
    JointLimitConfig result;
    result.q_min = q_min;
    result.q_max = q_max;
    result.dq_max = dq;
    result.ddq_max = ddq;
    return result;
}

sensor_msgs::msg::JointState command(
    const std::vector<std::string>& names,
    const std::vector<double>& positions,
    const std::vector<double>& velocities) {
    sensor_msgs::msg::JointState result;
    result.name = names;
    result.position = positions;
    result.velocity = velocities;
    return result;
}

ViservoBodyCommandLimiter makeLimiter(double fallback_dt = 0.02) {
    ViservoBodyCommandLimiterConfig config;
    config.position_feedback_kp = 0.0;
    config.position_feedback_kd = 0.0;
    config.fallback_dt_sec = fallback_dt;
    config.joint_limits = {
        {"Waist1_Joint", limits()},
        {"Waist2_Joint", limits()},
        {"Larm1_Joint", limits()},
        {"Lgripper_Joint", limits(100.0, 10000.0)},
    };
    return ViservoBodyCommandLimiter(config);
}

TEST(JointFeedbackPolicy, MissingIsHeadOnlyWhileNonfiniteAlsoAllowsGrippers) {
    EXPECT_TRUE(mayDropMissingUpperBodyFeedback("Head1_Joint"));
    EXPECT_FALSE(mayDropMissingUpperBodyFeedback("Lgripper_Joint"));
    EXPECT_TRUE(mayDropNonfiniteUpperBodyFeedback("Head1_Joint"));
    EXPECT_TRUE(mayDropNonfiniteUpperBodyFeedback("Lgripper_Joint"));
    EXPECT_TRUE(mayDropNonfiniteUpperBodyFeedback("Rgripper_Joint"));
    EXPECT_FALSE(mayDropNonfiniteUpperBodyFeedback("Larm1_Joint"));
    EXPECT_FALSE(mayDropNonfiniteUpperBodyFeedback("Waist1_Joint"));
}

TEST(ViservoBodyCommandLimiter, Waist1AccelerationIsLimitedInBothDirections) {
    auto limiter = makeLimiter();
    const std::unordered_map<std::string, double> feedback{{"Waist1_Joint", 0.0}};
    auto first = command({"Waist1_Joint"}, {0.0}, {0.0});
    ASSERT_TRUE(limiter.apply(first, feedback, 1.0).ok);

    auto positive = command({"Waist1_Joint"}, {0.0}, {1.0});
    ASSERT_TRUE(limiter.apply(positive, feedback, 1.1).ok);
    EXPECT_NEAR(positive.velocity[0], 0.05, 1e-12);

    auto negative = command({"Waist1_Joint"}, {0.0}, {-1.0});
    ASSERT_TRUE(limiter.apply(negative, feedback, 1.2).ok);
    EXPECT_NEAR(negative.velocity[0], 0.0, 1e-12);
}

TEST(ViservoBodyCommandLimiter, NonWhitelistedJointUsesVelocityLimitOnly) {
    auto limiter = makeLimiter();
    const std::unordered_map<std::string, double> feedback{{"Larm1_Joint", 0.0}};
    auto first = command({"Larm1_Joint"}, {0.0}, {0.0});
    ASSERT_TRUE(limiter.apply(first, feedback, 1.0).ok);
    auto step = command({"Larm1_Joint"}, {0.0}, {1.0});
    ASSERT_TRUE(limiter.apply(step, feedback, 1.001).ok);
    EXPECT_DOUBLE_EQ(step.velocity[0], 1.0);
}

TEST(ViservoBodyCommandLimiter, InvalidDtFallsBackToConfiguredPeriod) {
    auto limiter = makeLimiter(0.02);
    const std::unordered_map<std::string, double> feedback{{"Waist1_Joint", 0.0}};
    auto first = command({"Waist1_Joint"}, {0.0}, {0.0});
    ASSERT_TRUE(limiter.apply(first, feedback, 2.0).ok);
    auto step = command({"Waist1_Joint"}, {0.0}, {1.0});
    ASSERT_TRUE(limiter.apply(step, feedback, 2.0).ok);
    EXPECT_NEAR(step.velocity[0], 0.01, 1e-12);
}

TEST(ViservoBodyCommandLimiter, ReorderAndResetDiscardVelocityHistory) {
    auto limiter = makeLimiter();
    const std::unordered_map<std::string, double> feedback{
        {"Waist1_Joint", 0.0}, {"Larm1_Joint", 0.0}};
    auto first = command({"Waist1_Joint", "Larm1_Joint"}, {0.0, 0.0}, {0.0, 0.0});
    ASSERT_TRUE(limiter.apply(first, feedback, 1.0).ok);
    auto constrained = command({"Waist1_Joint", "Larm1_Joint"}, {0.0, 0.0}, {1.0, 0.0});
    ASSERT_TRUE(limiter.apply(constrained, feedback, 1.1).ok);
    EXPECT_NEAR(constrained.velocity[0], 0.05, 1e-12);

    auto reordered = command({"Larm1_Joint", "Waist1_Joint"}, {0.0, 0.0}, {0.0, 1.0});
    ASSERT_TRUE(limiter.apply(reordered, feedback, 1.2).ok);
    EXPECT_DOUBLE_EQ(reordered.velocity[1], 1.0);

    limiter.reset();
    auto after_reset = command({"Waist1_Joint"}, {0.0}, {-1.0});
    ASSERT_TRUE(limiter.apply(after_reset, feedback, 1.3).ok);
    EXPECT_DOUBLE_EQ(after_reset.velocity[0], -1.0);
}

TEST(ViservoBodyCommandLimiter, DropsNonfiniteFeedbackBeforeUpdatingHistory) {
    auto limiter = makeLimiter();
    const std::unordered_map<std::string, double> feedback{
        {"Larm1_Joint", 0.0},
        {"Lgripper_Joint", std::numeric_limits<double>::quiet_NaN()}};
    auto value = command({"Larm1_Joint", "Lgripper_Joint"}, {0.0, 0.5}, {0.2, 1.0});
    const auto result = limiter.apply(value, feedback, 1.0);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.dropped_nonfinite_feedback.size(), 1u);
    EXPECT_EQ(result.dropped_nonfinite_feedback.front(), "Lgripper_Joint");
    ASSERT_EQ(value.name.size(), 1u);
    EXPECT_EQ(value.name.front(), "Larm1_Joint");
}

TEST(ViservoBodyCommandLimiter, PositionFallbackRetainsAccelerationBound) {
    ViservoBodyCommandLimiterConfig config;
    config.position_feedback_kp = 0.0;
    config.position_feedback_kd = 0.0;
    config.fallback_dt_sec = 0.1;
    config.joint_limits = {{"Waist1_Joint", limits(1.0, 0.5, -1.0, 1.0)}};
    ViservoBodyCommandLimiter limiter(config);
    std::unordered_map<std::string, double> feedback{{"Waist1_Joint", 0.0}};
    auto first = command({"Waist1_Joint"}, {0.0}, {0.05});
    ASSERT_TRUE(limiter.apply(first, feedback, 1.0).ok);

    feedback["Waist1_Joint"] = 0.999;
    auto risk = command({"Waist1_Joint"}, {0.999}, {1.0});
    const auto result = limiter.apply(risk, feedback, 1.1);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.position_risk_joints.size(), 1u);
    EXPECT_DOUBLE_EQ(risk.velocity[0], 0.0);
    EXPECT_LE(std::abs(risk.velocity[0] - first.velocity[0]), 0.5 * 0.1 + 1e-12);
}

}  // namespace
