#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "direct_cmd_vel_smoother.h"

namespace {

geometry_msgs::msg::Twist command(double x, double y, double yaw) {
    geometry_msgs::msg::Twist result;
    result.linear.x = x;
    result.linear.y = y;
    result.angular.z = yaw;
    return result;
}

DirectCmdVelSmootherConfig enabledConfig() {
    DirectCmdVelSmootherConfig config;
    config.enabled = true;
    config.tau_sec = 0.0;
    config.dt_cap_sec = 1.0;
    config.max_accel_x = 1.0;
    config.max_accel_y = 2.0;
    config.max_domega = 3.0;
    return config;
}

TEST(DirectCmdVelSmoother, DisabledIsStrictPassthroughWithoutHistory) {
    DirectCmdVelSmoother smoother;
    const auto input = command(1.0, -2.0, 3.0);
    const auto output = smoother.update(input, 10.0);
    EXPECT_EQ(output, input);
    EXPECT_FALSE(smoother.hasHistory());
}

TEST(DirectCmdVelSmoother, FirstEnabledTickStartsAtZero) {
    DirectCmdVelSmoother smoother(enabledConfig());
    const auto output = smoother.update(command(1.0, 1.0, 1.0), 10.0);
    EXPECT_DOUBLE_EQ(output.linear.x, 0.0);
    EXPECT_DOUBLE_EQ(output.linear.y, 0.0);
    EXPECT_DOUBLE_EQ(output.angular.z, 0.0);
}

TEST(DirectCmdVelSmoother, AppliesIndependentAxisRateLimits) {
    DirectCmdVelSmoother smoother(enabledConfig());
    smoother.update(command(1.0, 1.0, 1.0), 10.0);
    const auto output = smoother.update(command(1.0, -1.0, 1.0), 10.1);
    EXPECT_NEAR(output.linear.x, 0.1, 1e-12);
    EXPECT_NEAR(output.linear.y, -0.2, 1e-12);
    EXPECT_NEAR(output.angular.z, 0.3, 1e-12);
}

TEST(DirectCmdVelSmoother, AppliesLowPassBeforeRateLimit) {
    auto config = enabledConfig();
    config.tau_sec = 0.9;
    config.max_accel_x = 100.0;
    DirectCmdVelSmoother smoother(config);
    smoother.update(command(1.0, 0.0, 0.0), 0.0);
    const auto output = smoother.update(command(1.0, 0.0, 0.0), 0.1);
    EXPECT_NEAR(output.linear.x, 0.1, 1e-12);
}

TEST(DirectCmdVelSmoother, CapsDtAndRejectsInvalidTimeDeltas) {
    auto config = enabledConfig();
    config.dt_cap_sec = 0.05;
    DirectCmdVelSmoother smoother(config);
    smoother.update(command(1.0, 0.0, 0.0), 1.0);
    EXPECT_NEAR(smoother.update(command(1.0, 0.0, 0.0), 2.0).linear.x,
                0.05, 1e-12);
    EXPECT_NEAR(smoother.update(command(1.0, 0.0, 0.0), 1.5).linear.x,
                0.05, 1e-12);
    EXPECT_NEAR(smoother.update(command(1.0, 0.0, 0.0),
                                std::numeric_limits<double>::quiet_NaN()).linear.x,
                0.05, 1e-12);
}

TEST(DirectCmdVelSmoother, DeadbandRunsAfterSmoothing) {
    auto config = enabledConfig();
    DirectCmdVelSmoother smoother(config);
    smoother.update(command(1.0, 0.0, 0.0), 0.0);
    auto first = smoother.update(command(1.0, 0.0, 0.0), 0.1);
    DirectCmdVelSmoother::applyDeadband(first, 0.15, 0.0);
    EXPECT_DOUBLE_EQ(first.linear.x, 0.0);
    auto second = smoother.update(command(1.0, 0.0, 0.0), 0.3);
    DirectCmdVelSmoother::applyDeadband(second, 0.15, 0.0);
    EXPECT_NEAR(second.linear.x, 0.3, 1e-12);
}

TEST(DirectCmdVelSmoother, ResetDropsHistory) {
    DirectCmdVelSmoother smoother(enabledConfig());
    smoother.update(command(1.0, 0.0, 0.0), 0.0);
    EXPECT_GT(smoother.update(command(1.0, 0.0, 0.0), 0.2).linear.x, 0.0);
    smoother.reset();
    EXPECT_FALSE(smoother.hasHistory());
    EXPECT_DOUBLE_EQ(
        smoother.update(command(1.0, 0.0, 0.0), 5.0).linear.x, 0.0);
}

}  // namespace
