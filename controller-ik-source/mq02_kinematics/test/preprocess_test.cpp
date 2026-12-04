#include "preprocess/preprocess.h"

#include <atomic>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

namespace {
using P = ik::Preprocess;
using S = P::Status;

void check(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

P::Config config(std::size_t past = 0, std::size_t future = 0)
{
    P::SourceConfig source;
    source.id = "model";
    source.frame_capacity = 8;
    source.item_capacity = 32;
    source.modes = {P::ControlMode::Eef, P::ControlMode::EefChassisVel, P::ControlMode::WbcChassis};
    source.objects = {{"left", {"body", "root.rhf"}, P::Pose | P::Twist},
                      {"base_link", {"odom"}, P::Pose | P::Twist},
                      {"Lgripper_Joint", {""}, P::JointPosition}};
    auto other = source;
    other.id = "auto";
    P::SolverRequirements solver;
    solver.id = "solver";
    solver.target_history = past;
    solver.target_future = future;
    return {{source, other}, {{"body", 3, 2}, {"imu", 2, 3}}, {solver}};
}

P::TargetBatch batch(std::uint64_t sequence, std::initializer_list<P::TimeNs> times)
{
    P::TargetBatch value;
    value.sequence = sequence;
    value.source_stamp_ns = 9;
    value.observation_stamp_ns = 7;
    std::uint32_t step = 40;
    for (auto time : times) {
        P::TargetObject object;
        object.name = "left";
        object.frame_id = "body";
        object.model_step = step++;
        object.pose = std::array<double, 7>{static_cast<double>(sequence), 0, 0, 0, 0, 0, 1};
        value.items.push_back({time, object});
    }
    return value;
}

void start(P& p, P::FsmState state)
{
    p.setFsmState(state);
    p.bindPublisher("model", "publisher-a");
    p.bindPublisher("auto", "publisher-b");
}

void push(P& p, const P::TargetBatch& value, const std::string& source = "model")
{
    check(p.pushTarget(p.captureIngress(source, source == "model" ? "publisher-a" : "publisher-b"), value) == S::Accepted, "target rejected");
}

P::PreparedFrame take(P& p, P::TimeNs now, const std::string& source = "model")
{
    auto result = p.takePrepared(source, "solver", now, 1000);
    check(result.status == S::Ready, "expected prepared frame");
    return result.frame;
}

void configValidation()
{
    const auto rejects = [](P::Config c) {
        try { P p(std::move(c)); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    auto c = config();
    c.sources[0].frame_capacity = 0;
    check(rejects(c), "zero capacity accepted");
    c = config(std::numeric_limits<std::size_t>::max(), 1);
    check(rejects(c), "overflowing window accepted");
    c = config();
    c.solvers[0].feedback = {{"body", 4, 100, true}};
    check(rejects(c), "insufficient history capacity accepted");
    c.solvers[0].feedback = {{"missing", 1, 100, true}};
    check(rejects(c), "unknown feedback requirement accepted");
    c.solvers[0].feedback = {{"body", 1, 0, true}};
    check(rejects(c), "unbounded feedback age accepted");
    c = config();
    c.sources[1].id = "model";
    check(rejects(c), "duplicate source accepted");
}

void teleopLatest()
{
    P p(config(1, 2));
    start(p, P::FsmState::Teleop);
    push(p, batch(1, {100, 133, 166, 199}));
    auto frame = take(p, 120);
    check(frame.targets.size() == 1 && frame.targets[0].stamp_ns == 199,
          "TELEOP did not take latest package last frame");
    check(frame.source_stamp_ns == 9 && frame.observation_stamp_ns == 7 &&
          frame.targets[0].objects[0].model_step == 43, "original metadata changed");
    check(p.takePrepared("model", "solver", 120, 1000).status == S::Busy, "parallel solve admitted");
    check(p.release(frame.ticket), "release failed");
    check(p.takePrepared("model", "solver", 121, 1000).status == S::AlreadyConsumed,
          "TELEOP replayed unchanged target");
    push(p, batch(2, {0, 1}));
    auto older = take(p, 500);
    check(older.targets[0].stamp_ns == 1, "past stamp blocked newest received package");
    check(frame.targets[0].stamp_ns == 199, "replacement mutated old snapshot");
}

void modelWindow()
{
    P p(config(1, 2));
    start(p, P::FsmState::Model);
    push(p, batch(1, {100, 133, 166, 199}));
    auto frame = take(p, 120);
    check(frame.anchor_offset == 1 && frame.targets.size() == 4, "incorrect closed window size");
    check(frame.targets.front().stamp_ns == 100 && frame.targets.back().stamp_ns == 199,
          "past context discarded or future context missing");
    check(frame.targets[frame.anchor_offset].stamp_ns == 133, "incorrect MODEL anchor");
    check(frame.actual_history == 1 && frame.actual_future == 2, "window counts incorrect");
    p.release(frame.ticket);
    check(p.takePrepared("model", "solver", 133, 1000).status == S::AlreadyConsumed,
          "same anchor re-solved or advanced early");
    // New generation with exactly equal now must still be admitted for compute.
    push(p, batch(2, {100, 133, 166, 199}));
    auto equal = take(p, 133);
    check(equal.targets[equal.anchor_offset].stamp_ns == 133, "equality boundary excluded");
    p.release(equal.ticket);
    check(p.takePrepared("model", "solver", 200, 1000).status == S::NoAnchor,
          "MODEL fell back to expired tail");
}

void missingAndPartialWindows()
{
    auto c = config(2, 2);
    auto partial = c.solvers[0];
    partial.id = "partial";
    partial.allow_partial_target_window = true;
    c.solvers.push_back(partial);
    P p(c);
    start(p, P::FsmState::Model);
    push(p, batch(1, {100, 133}));
    auto missing = p.takePrepared("model", "solver", 120, 1000);
    check(missing.status == S::TargetWindowMissing && missing.frame.ticket.id == 0,
          "incomplete window was consumed");
    check(missing.frame.actual_history == 1 && missing.frame.actual_future == 0 &&
          missing.frame.targets.size() == 2, "missing window padded or misreported");
    auto allowed = p.takePrepared("model", "partial", 120, 1000);
    check(allowed.status == S::Ready && allowed.frame.targets.size() == 2,
          "declared partial window unsupported");
    p.release(allowed.frame.ticket);
    push(p, batch(2, {150}));
    auto fresh = p.takePrepared("model", "solver", 140, 1000);
    check(fresh.status == S::TargetWindowMissing && fresh.frame.actual_history == 0,
          "window borrowed context from replaced generation");
    P zero(config());
    start(zero, P::FsmState::Model);
    push(zero, batch(1, {150}));
    auto single = take(zero, 150);
    check(single.targets.size() == 1 && single.anchor_offset == 0, "zero n1/n2 broken");
}

void mergeAndAtomicValidation()
{
    P p(config());
    start(p, P::FsmState::Model);
    auto merged = batch(1, {100});
    auto velocity = merged.items[0];
    velocity.object.pose.reset();
    velocity.object.twist = std::array<double, 6>{1, 0, 0, 0, 0, 0};
    merged.items.push_back(velocity);
    auto base = merged.items[0];
    base.object.name = "base_link";
    base.object.frame_id = "odom";
    merged.items.push_back(base);
    P::TargetObject gripper;
    gripper.name = "Lgripper_Joint";
    gripper.joint_position = 0.4;
    merged.items.push_back({100, gripper});
    push(p, merged);
    auto frame = take(p, 99);
    check(frame.targets.size() == 1 && frame.targets[0].objects.size() == 3,
          "same-time multi-frame objects not grouped");
    check(frame.targets[0].objects[0].pose && frame.targets[0].objects[0].twist,
          "complementary fields not merged");
    auto invalid = merged;
    invalid.sequence = 2;
    invalid.items.push_back(velocity);
    check(p.pushTarget(p.captureIngress("model", "publisher-a"), invalid) == S::InvalidInput,
          "duplicate field accepted");
    check(p.isCurrent(frame.ticket), "invalid package cancelled good plan");
    invalid = batch(2, {200, 150});
    check(p.pushTarget(p.captureIngress("model", "publisher-a"), invalid) == S::InvalidInput,
          "descending times accepted");
    invalid = batch(2, {200});
    invalid.items[0].object.pose->at(6) = 0;
    check(p.pushTarget(p.captureIngress("model", "publisher-a"), invalid) == S::InvalidInput,
          "zero quaternion accepted");
    invalid = batch(2, {200});
    invalid.items[0].object.name = "unknown";
    check(p.pushTarget(p.captureIngress("model", "publisher-a"), invalid) == S::InvalidInput, "unknown name accepted");
    invalid = batch(2, {200});
    invalid.waist_mask = 8;
    check(p.pushTarget(p.captureIngress("model", "publisher-a"), invalid) == S::InvalidInput, "reserved mask accepted");
    invalid = batch(2, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    check(p.pushTarget(p.captureIngress("model", "publisher-a"), invalid) == S::CapacityExceeded,
          "oversized plan silently truncated");
    push(p, batch(2, {200}));
    check(!p.isCurrent(frame.ticket), "replacement did not invalidate in-flight result");
    check(p.release(frame.ticket), "invalidated flight could not be released");
    auto next = take(p, 100);
    check(next.sequence == 2, "rejected batch advanced sequence watermark");
}

void feedbackHistory()
{
    auto c = config();
    c.solvers[0].feedback = {{"body", 2, 100, true}};
    P p(c);
    start(p, P::FsmState::Model);
    push(p, batch(1, {2000}));
    check(p.takePrepared("model", "solver", 100, 1000).status == S::FeedbackMissing,
          "missing feedback not reported");
    p.pushFeedback("body", {100, 800, true, {1, 2}});
    p.pushFeedback("body", {0, 900, true, {3, 4}});
    p.pushFeedback("body", {0, 950, true, {5, 6}});
    p.pushFeedback("body", {-10, 990, true, {7, 8}});
    auto frame = take(p, 100);
    const auto& view = frame.feedback[0];
    check(view.history.size() == 2 && view.history[0].values[0] == 7 &&
          view.history[1].values[0] == 5, "history sorted by stamp instead of arrival");
    check(view.sequence == 4 && view.latest_message_valid, "feedback metadata lost");
    p.release(frame.ticket);
    push(p, batch(2, {2000}));
    p.pushFeedback("body", {50, 999, true, {std::numeric_limits<double>::quiet_NaN(), 2}});
    auto bad = p.takePrepared("model", "solver", 100, 1000);
    check(bad.status == S::FeedbackInvalid, "invalid latest feedback hidden by complete history");
    check(bad.frame.feedback[0].latest_complete->received_steady_ns == 990,
          "bad feedback refreshed complete-frame age");
    check(frame.feedback[0].history[0].values[0] == 7, "FIFO overwrite damaged snapshot lifetime");
    p.pushFeedback("body", {60, 1000, true, {9, 10}});
    auto good = p.takePrepared("model", "solver", 100, 1100);
    check(good.status == S::Ready, "exact freshness boundary rejected");
    p.release(good.frame.ticket);
    push(p, batch(3, {2000}));
    check(p.takePrepared("model", "solver", 100, 1101).status == S::FeedbackStale,
          "stale feedback accepted");
    check(p.takePrepared("model", "solver", 100, 999).status == S::InvalidTime,
          "future received-time accepted");
}

void replacementAndFsm()
{
    P p(config());
    start(p, P::FsmState::Model);
    const auto old_ingress = p.captureIngress("model", "publisher-a");
    push(p, batch(10, {100}));
    push(p, batch(1, {110}), "auto");
    auto frame = take(p, 50);
    push(p, batch(2, {120}), "auto");
    check(p.isCurrent(frame.ticket), "unrelated source invalidated flight");
    p.setFsmState(P::FsmState::Model);
    check(p.isCurrent(frame.ticket), "repeated same FSM cleared plan");
    p.setFsmState(P::FsmState::Teleop);
    check(!p.isCurrent(frame.ticket), "FSM switch did not invalidate flight");
    check(p.pushTarget(old_ingress, batch(11, {200})) == S::StaleIngress,
          "old callback crossed FSM barrier");
    check(p.release(frame.ticket), "switched flight not releasable");
    check(p.takePrepared("auto", "solver", 50, 1000).status == S::NoTarget,
          "FSM left other source plan active");
    p.setFsmState(P::FsmState::Model);
    check(p.pushTarget(p.captureIngress("model", "publisher-a"), batch(10, {200})) == S::StaleSequence,
          "FSM reset publisher sequence watermark");
    push(p, batch(11, {200}));
    auto next = take(p, 50);
    check(!p.release(frame.ticket) && p.isCurrent(next.ticket), "old receipt released new flight");
    auto forged = next.ticket;
    ++forged.anchor_index;
    check(!p.isCurrent(forged) && !p.release(forged), "mismatched ticket accepted");
}

void emptyRestartAndClock()
{
    P p(config());
    start(p, P::FsmState::Model);
    push(p, batch(5, {100}));
    auto frame = take(p, 50);
    auto token = p.captureIngress("model", "publisher-a");
    check(p.pushTarget(token, batch(4, {})) == S::StaleSequence, "old empty package cleared plan");
    check(p.isCurrent(frame.ticket), "old empty package invalidated result");
    check(p.pushTarget(token, batch(6, {})) == S::Cleared, "new empty package did not clear");
    check(!p.isCurrent(frame.ticket), "empty package left old result valid");
    p.release(frame.ticket);
    check(p.takePrepared("model", "solver", 60, 1000).status == S::NoTarget, "empty plan replayed");
    check(p.pushTarget(token, batch(1, {100})) == S::StaleSequence, "small sequence guessed as restart");
    p.bindPublisher("model", "new-publisher");
    check(p.pushTarget(token, batch(7, {100})) == S::StaleIngress, "old publisher accepted");
    bool wrong_publisher_rejected = false;
    try { p.captureIngress("model", "publisher-a"); }
    catch (const std::invalid_argument&) { wrong_publisher_rejected = true; }
    check(wrong_publisher_rejected, "old publisher received a new ingress token");
    check(p.pushTarget(p.captureIngress("model", "new-publisher"), batch(1, {100})) == S::Accepted,
          "new publisher did not restart sequence");
    auto active = take(p, 80);
    check(p.takePrepared("model", "solver", 79, 1000).status == S::ClockRewound,
          "clock rewind not detected while in flight");
    check(!p.isCurrent(active.ticket), "rewind left result current");
    p.release(active.ticket);
    check(p.takePrepared("model", "solver", 79, 1000).status == S::NoTarget,
          "rewind replayed previous plan");
    check(p.pushTarget(p.captureIngress("model", "new-publisher"), batch(1, {100})) == S::StaleSequence,
          "rewind reset sequence watermark");
}

void latchedEvents()
{
    P p(config());
    start(p, P::FsmState::Teleop);
    auto token = p.captureIngress("model", "publisher-a");
    check(p.latchEvents(token, P::InvalidHand | P::Released) == S::Accepted, "event rejected");
    push(p, batch(1, {100}));
    push(p, batch(2, {200}));
    auto frame = take(p, 0);
    check(frame.events == (P::InvalidHand | P::Released), "latest overwrite lost control event");
    p.latchEvents(token, P::Interrupted);
    p.release(frame.ticket);
    push(p, batch(3, {300}));
    auto next = take(p, 0);
    check(next.events == P::Interrupted, "new event lost or consumed event repeated");
}

void concurrentSnapshots()
{
    P p(config());
    start(p, P::FsmState::Teleop);
    const auto token = p.captureIngress("model", "publisher-a");
    std::atomic<bool> done{false};
    std::atomic<bool> failed{false};
    std::thread writer([&] {
        for (std::uint64_t sequence = 1; sequence <= 2000; ++sequence) {
            if (p.pushTarget(token, batch(sequence, {1, 2})) != S::Accepted) failed = true;
            p.pushFeedback("body", {0, 10, true, {static_cast<double>(sequence), 2}});
        }
        done = true;
    });
    do {
        auto result = p.takePrepared("model", "solver", 1000, 1000);
        if (result.status == S::Ready) {
            const auto& frame = result.frame;
            if (frame.targets.size() != 1 || frame.targets[0].stamp_ns != 2 ||
                frame.targets[0].objects[0].pose->at(0) != static_cast<double>(frame.sequence)) {
                failed = true;
            }
            if (!p.release(frame.ticket)) failed = true;
        }
    } while (!done.load());
    writer.join();
    check(!failed, "concurrent ingestion/snapshot/release failed");
}

void typedProductionWindows()
{
    P p(P::FifoOptions{3, 2});
    p.registerStream("stream");
    p.registerFeedback("body");
    P::SolverRequirements latest;
    latest.id = "latest";
    latest.anchor = P::AnchorPolicy::LatestArrival;
    latest.target_history = 1;
    latest.reserve_delivery = false;
    latest.feedback.push_back({"body", 1, 0, false, false});
    p.registerSolver(latest);
    const auto push = [&](int value, P::TimeNs stamp) {
        P::TargetFrame frame;
        frame.stamp_ns = stamp;
        frame.data = ik::frameValue(value);
        p.appendFrame("stream", std::move(frame));
    };
    push(1, 10);
    check(p.takePrepared("stream", "latest", 10, 10).status == S::TargetWindowMissing,
          "missing typed history must not manufacture context");
    push(2, 20);
    auto selected = p.takePrepared("stream", "latest", 20, 20);
    check(selected.status == S::Ready && selected.frame.targets.size() == 2 &&
          selected.frame.anchor_offset == 1 && *ik::frameValue<int>(selected.frame.targets[0].data) == 1,
          "typed streams must use the common history window");
    check(p.takePrepared("stream", "latest", 20, 20).status == S::AlreadyConsumed,
          "event target was repeated");
    push(3, 30);
    push(4, 40);
    auto next = p.takePrepared("stream", "latest", 40, 40);
    check(next.frame.sequence == 4 && *ik::frameValue<int>(next.frame.targets[0].data) == 3 &&
          *ik::frameValue<int>(selected.frame.targets[0].data) == 1,
          "FIFO eviction changed a delivered immutable window");
    P::SolverRequirements timed;
    timed.id = "periodic";
    timed.anchor = P::AnchorPolicy::AtOrAfterNow;
    timed.target_history = 1;
    timed.target_future = 1;
    timed.reuse_target = true;
    timed.reserve_delivery = false;
    p.registerSolver(timed);
    auto window = p.takePrepared("stream", "periodic", 25, 40);
    check(window.status == S::Ready && window.frame.targets.size() == 3 &&
          window.frame.anchor_offset == 1 && window.frame.targets[1].stamp_ns == 30,
          "typed future window anchor differs from generic planned semantics");
    check(p.takePrepared("stream", "periodic", 25, 40).status == S::Ready,
          "periodic target reuse must be explicit");
    P::FeedbackSample feedback;
    feedback.data = ik::frameValue(7);
    feedback.received_steady_ns = 10;
    check(p.pushFeedback("body", feedback) == S::Accepted, "typed feedback rejected");
    feedback.valid = false;
    feedback.received_steady_ns = 20;
    feedback.data = ik::frameValue(-1);
    p.pushFeedback("body", feedback);
    auto view = p.feedbackView("body", 2);
    check(!view.latest_message_valid && view.latest_complete->received_steady_ns == 10 &&
          *ik::frameValue<int>(view.history[0].data) == -1, "invalid input refreshed or erased feedback");
    p.pushFeedback("body", feedback);
    check(!p.feedbackView("body").latest_complete,
          "an evicted complete feedback must not survive in a hidden cache");
    p.discard("stream");
    push(5, 50);
    check(p.takePrepared("stream", "latest", 50, 50).status == S::TargetWindowMissing,
          "history crossed an explicit stream boundary");
    check(*ik::frameValue<int>(window.frame.targets[1].data) == 3,
          "discard revoked an already delivered frame");
    auto too_large = latest;
    too_large.target_history = 3;
    bool rejected = false;
    try { p.declareSolverRequirements("latest", too_large); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "backend window larger than FIFO capacity was accepted");
}

}  // namespace

int main()
{
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"config", configValidation}, {"teleop", teleopLatest}, {"model", modelWindow},
        {"windows", missingAndPartialWindows}, {"validation", mergeAndAtomicValidation},
        {"feedback", feedbackHistory}, {"fsm", replacementAndFsm},
        {"empty/restart/clock", emptyRestartAndClock}, {"events", latchedEvents},
        {"concurrency", concurrentSnapshots}, {"typed production windows", typedProductionWindows}};
    int failures = 0;
    for (const auto& test : tests) {
        try {
            test.second();
            std::cerr << "PASS " << test.first << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "FAIL " << test.first << ": " << error.what() << '\n';
        }
    }
    return failures == 0 ? 0 : 1;
}
