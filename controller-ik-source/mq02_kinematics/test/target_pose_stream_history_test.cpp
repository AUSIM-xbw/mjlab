#include "preprocess/target_pose_stream_history.h"

#include <array>
#include <iostream>

int main()
{
    using namespace std::chrono;
    std::array<TargetPoseStreamHistory, 2> sources;
    const auto start = TargetPoseStreamHistory::Clock::time_point{};
    int failures = 0;
    const auto check = [&](bool ok, const char* message) {
        if (!ok) { std::cerr << message << '\n'; ++failures; }
    };
    sources[0].receivedPose(start, 0.3);
    check(!sources[0].takeResyncRequest(), "First pose must use startup gate");
    sources[0].receivedPose(start + milliseconds(300), 0.3);
    check(!sources[0].takeResyncRequest(), "Exactly 300 ms must remain continuous");
    sources[0].receivedPose(start + milliseconds(600) + nanoseconds(1), 0.3);
    sources[0].receivedPose(start + milliseconds(620), 0.3);
    check(sources[0].takeResyncRequest(), "Latest-value overwrite lost the gap");
    check(!sources[0].takeResyncRequest(), "Request must transfer only once");
    sources[1].receivedPose(start, 0.3);
    for (int frame = 1; frame <= 100; ++frame) {
        sources[0].receivedPose(start + milliseconds(620 + frame * 20), 0.3);
    }
    check(!sources[0].takeResyncRequest(), "Continuous stream spuriously resynced");
    sources[1].receivedPose(start + milliseconds(1000), 0.3);
    check(sources[1].takeResyncRequest(), "Other source masked its gap");
    sources[1].receivedPose(start + milliseconds(1200), 0.15);
    check(sources[1].takeResyncRequest(), "Configured threshold was ignored");
    sources[1].clear();
    sources[1].receivedPose(start + seconds(20), 0.3);
    check(!sources[1].takeResyncRequest(), "Reset must start a fresh stream");
    return failures == 0 ? 0 : 1;
}
