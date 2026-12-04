#include "preprocess/gripper_pose_window.h"
#include <array>
#include <iostream>

int main()
{
    using namespace std::chrono;
    const auto start = GripperPoseWindow::Clock::time_point{};
    std::array<GripperPoseWindow, 2> sources;
    int failures = 0;
    auto check = [&](bool ok, const char* message) {
        if (!ok) { std::cerr << message << '\n'; ++failures; }
    };
    check(!sources[0].deferGripper(start), "Gripper-only startup must not wait");
    sources[0].receivedPose(start);
    check(sources[0].deferGripper(start + milliseconds(20)), "Cross-loop gripper must wait");
    check(sources[0].deferGripper(start + microseconds(39999)), "39.999 ms must wait");
    check(!sources[0].deferGripper(start + milliseconds(40)), "40 ms must release");
    check(!sources[1].deferGripper(start), "Other source must remain independent");
    // Reproduce each anomalous event's ~20 ms gap without wall-clock sleeps.
    for (int frame = 1; frame <= 300; ++frame) {
        const auto now = start + milliseconds(20 * frame);
        check(sources[0].deferGripper(now), "Continuous 50 Hz input must coalesce grippers");
        sources[0].receivedPose(now);
    }
    check(!sources[0].deferGripper(start + milliseconds(6040)), "Stopped stream must release");
    sources[0].clear();
    check(!sources[0].deferGripper(start + milliseconds(6001)), "Discard/reset must allow grippers");
    return failures == 0 ? 0 : 1;
}
