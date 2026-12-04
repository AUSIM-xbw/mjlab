#include "postprocess/analytic/analytic_postprocess.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void checkHeadHistoryCommitsOnlyAfterPublication()
{
    ik::WaistIoDescription description;
    description.direction = {1, 1, 1};
    description.output_sign = {1, 1, -1};
    ik::postprocess::AnalyticPostprocess postprocess(description);
    HeadControlConfig control;
    HeadFollowHandConfig following;
    postprocess.configure(true, true, control, following, 0.3, false);
    ik::postprocess::AnalyticCommand reset;
    reset.waist = {0.0f, 0.1f, 0.2f};
    reset.left = Eigen::VectorXf::Zero(7);
    reset.right = Eigen::VectorXf::Zero(7);
    reset.gripper = {0.25f, 0.75f};
    reset.now = std::chrono::steady_clock::time_point(std::chrono::seconds(1));
    const auto pending = postprocess.prepare(reset);
    require(pending.has_value(), "Reset command could not be prepared");
    require(pending->joints.position.size() == 21, "Hotel output lost head slots");
    require(std::abs(pending->joints.position[20] - 0.2) < 1e-6,
            "Head compensation did not use the final signed waist command");

    HeadFollowTarget inactive;
    inactive.received_at = reset.now;
    auto held = reset;
    held.head_target = &inactive;
    const auto before = postprocess.prepare(held);
    require(before && before->joints.position[20] == control.yaw_base_position,
            "Preparing an unpublished command advanced head history");
    postprocess.commit(*pending);
    const auto after = postprocess.prepare(held);
    require(after && after->joints.position[20] == pending->joints.position[20],
            "Published head position was not retained when both hands became invalid");
    held.from_model = true;
    const auto model = postprocess.prepare(held);
    require(model && model->joints.position[20] == control.yaw_base_position,
            "Primary publication contaminated model head history");

    auto gripper = reset;
    gripper.gripper_only = true;
    const auto gripper_plan = postprocess.prepare(gripper);
    require(gripper_plan && std::isnan(gripper_plan->joints.position[20]),
            "Gripper-only publication acquired a head command");
    postprocess.commit(*gripper_plan);
    held.from_model = false;
    const auto retained = postprocess.prepare(held);
    require(retained && retained->joints.position[20] == after->joints.position[20],
            "Gripper-only publication advanced head history");
    require(pending->trajectory.header.stamp == reset.stamp &&
            pending->trajectory.points[0].time_from_start.sec == 0 &&
            pending->trajectory.points[0].time_from_start.nanosec == 0,
            "An explicit zero source stamp was rewritten");
}
}

int main()
{
    try {
        checkHeadHistoryCommitsOnlyAfterPublication();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
