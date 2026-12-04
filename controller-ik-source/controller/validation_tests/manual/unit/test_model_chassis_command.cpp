#include <gtest/gtest.h>
#include <limits>

#include "model_chassis_command.h"

namespace {
constexpr int64_t kReceive = 1000000000;
constexpr int64_t kTimeout = 200000000;

geometry_msgs::msg::Twist command() {
    geometry_msgs::msg::Twist value;
    value.linear.x = 0.2;
    value.linear.y = -0.1;
    value.angular.z = 0.3;
    return value;
}

TEST(ModelChassisCommand, NoOwnershipUntilFirstValidInput) {
    ModelChassisCommand cache;
    EXPECT_FALSE(cache.sample(kReceive, kTimeout));
    auto invalid = command();
    invalid.linear.x = NAN;
    EXPECT_FALSE(cache.store(invalid, kReceive));
    EXPECT_FALSE(cache.sample(kReceive, kTimeout));
}

TEST(ModelChassisCommand, FreshInputPreservesThreeBodyFrameVelocities) {
    ModelChassisCommand cache;
    auto input = command();
    input.linear.z = 123;
    input.angular.x = 456;
    ASSERT_TRUE(cache.store(input, kReceive));
    const auto output = cache.sample(kReceive + kTimeout - 1, kTimeout);
    ASSERT_TRUE(output);
    EXPECT_DOUBLE_EQ(output->linear.x, 0.2);
    EXPECT_DOUBLE_EQ(output->linear.y, -0.1);
    EXPECT_DOUBLE_EQ(output->angular.z, 0.3);
    EXPECT_DOUBLE_EQ(output->linear.z, 0);
    EXPECT_DOUBLE_EQ(output->angular.x, 0);
}

TEST(ModelChassisCommand, TimeoutStopsButRetainsOwnershipUntilClear) {
    ModelChassisCommand cache;
    ASSERT_TRUE(cache.store(command(), kReceive));
    for (int64_t now : {kReceive + kTimeout, kReceive + 10 * kTimeout, kReceive - 1}) {
        const auto output = cache.sample(now, kTimeout);
        ASSERT_TRUE(output);
        EXPECT_DOUBLE_EQ(output->linear.x, 0);
        EXPECT_DOUBLE_EQ(output->linear.y, 0);
        EXPECT_DOUBLE_EQ(output->angular.z, 0);
    }
    cache.clear();
    EXPECT_FALSE(cache.sample(kReceive, kTimeout));
}

TEST(ModelChassisCommand, EveryInvalidUsedComponentStopsPreviousCommand) {
    for (double invalid : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()}) {
        for (int axis = 0; axis < 3; ++axis) {
            ModelChassisCommand cache;
            ASSERT_TRUE(cache.store(command(), kReceive));
            auto input = command();
            if (axis == 0) input.linear.x = invalid;
            if (axis == 1) input.linear.y = invalid;
            if (axis == 2) input.angular.z = invalid;
            EXPECT_FALSE(cache.store(input, kReceive + 1));
            const auto output = cache.sample(kReceive + 2, kTimeout);
            ASSERT_TRUE(output);
            EXPECT_DOUBLE_EQ(output->linear.x, 0);
            EXPECT_DOUBLE_EQ(output->linear.y, 0);
            EXPECT_DOUBLE_EQ(output->angular.z, 0);
        }
    }
}

TEST(ModelChassisCommand, ExplicitZeroStopAndNextInput) {
    ModelChassisCommand cache;
    ASSERT_TRUE(cache.store(command(), kReceive));
    cache.stop();
    ASSERT_TRUE(cache.sample(kReceive, kTimeout));
    EXPECT_DOUBLE_EQ(cache.sample(kReceive, kTimeout)->linear.x, 0);
    ASSERT_TRUE(cache.store(command(), kReceive + kTimeout));
    EXPECT_DOUBLE_EQ(cache.sample(kReceive + kTimeout, kTimeout)->linear.x, 0.2);
    ASSERT_TRUE(cache.store({}, kReceive + kTimeout + 1));
    EXPECT_DOUBLE_EQ(cache.sample(kReceive + kTimeout + 1, kTimeout)->angular.z, 0);
}
}  // namespace
