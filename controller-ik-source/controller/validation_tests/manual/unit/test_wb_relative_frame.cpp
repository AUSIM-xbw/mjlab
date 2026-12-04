#include <cmath>

#include <gtest/gtest.h>

#include "wb_relative_frame.h"

namespace {

TEST(WbRelativeFrame, GlobalRelativeRoundTripAndYawWrap) {
    MPCState origin;
    origin.x = 1.2;
    origin.y = -0.7;
    origin.theta = 3.0;
    MPCState global;
    global.x = 0.8;
    global.y = -0.1;
    global.theta = -3.0;

    const auto relative = WbRelativeFrame::toRelative(global, origin);
    const auto restored = WbRelativeFrame::toGlobal(relative, origin);
    EXPECT_NEAR(restored.x, global.x, 1e-12);
    EXPECT_NEAR(restored.y, global.y, 1e-12);
    EXPECT_NEAR(normalizeAngle(restored.theta - global.theta), 0.0, 1e-12);
    EXPECT_NEAR(relative.theta, normalizeAngle(global.theta - origin.theta), 1e-12);
}

TEST(WbRelativeFrame, DisabledAndMissingOriginFallBackToGlobal) {
    MPCState global;
    global.x = 4.0;
    global.y = 5.0;
    global.theta = 0.6;
    WbRelativeFrame frame(false);
    EXPECT_FALSE(frame.recordOrigin(global));
    EXPECT_DOUBLE_EQ(frame.selectWbSolveState(global).x, 4.0);

    frame.configure(true);
    EXPECT_DOUBLE_EQ(frame.selectWbSolveState(global).x, 4.0);
    EXPECT_DOUBLE_EQ(frame.relativePoseToGlobal(global).x, 4.0);
}

TEST(WbRelativeFrame, OriginUpdateProducesRelativeOdomAndGlobalGoal) {
    WbRelativeFrame frame(true);
    MPCState origin;
    origin.x = 1.0;
    origin.y = 2.0;
    origin.theta = M_PI / 2.0;
    ASSERT_TRUE(frame.recordOrigin(origin));

    MPCState global;
    global.x = 1.0;
    global.y = 3.0;
    global.theta = M_PI;
    frame.updateGlobalOdom(global);
    const auto relative = frame.selectWbSolveState(global);
    EXPECT_NEAR(relative.x, 1.0, 1e-12);
    EXPECT_NEAR(relative.y, 0.0, 1e-12);
    EXPECT_NEAR(relative.theta, M_PI / 2.0, 1e-12);

    MPCState goal;
    goal.x = 2.0;
    goal.y = 0.5;
    goal.theta = 0.2;
    const auto global_goal = frame.relativePoseToGlobal(goal);
    EXPECT_NEAR(global_goal.x, 0.5, 1e-12);
    EXPECT_NEAR(global_goal.y, 4.0, 1e-12);
    EXPECT_NEAR(global_goal.theta, M_PI / 2.0 + 0.2, 1e-12);
    EXPECT_NEAR(frame.baseYawInControlFrame(M_PI), M_PI / 2.0, 1e-12);
}

TEST(WbRelativeFrame, RepeatedOriginResetsRelativeState) {
    WbRelativeFrame frame(true);
    MPCState first;
    first.x = 1.0;
    ASSERT_TRUE(frame.recordOrigin(first));
    MPCState moved;
    moved.x = 2.0;
    frame.updateGlobalOdom(moved);
    EXPECT_DOUBLE_EQ(frame.snapshot().relative_odom.x, 1.0);

    ASSERT_TRUE(frame.recordOrigin(moved));
    const auto snapshot = frame.snapshot();
    EXPECT_TRUE(snapshot.active());
    EXPECT_DOUBLE_EQ(snapshot.origin.x, 2.0);
    EXPECT_DOUBLE_EQ(snapshot.relative_odom.x, 0.0);
}

}  // namespace
