#include "preprocess/adapters/skeleton_preprocess.h"
#include "solver/skeleton_wbc/skeleton_wbc_solver.h"
#include <algorithm>
namespace ik {
void SkeletonPreprocess::configure() {
    store().registerStream("skeleton");
    store().registerFeedback("skeleton/base_odom");
    store().registerFeedback("skeleton/chassis_odom");
    store().registerFeedback("skeleton/gripper");
    if (analytic_ && &analytic_->store() != &store())
        throw std::invalid_argument("Skeleton gripper inputs must share the input domain");
    store().registerSolver(requirements("skeleton",
        {"skeleton/base_odom", "skeleton/chassis_odom", "skeleton/gripper"}));
}
void SkeletonPreprocess::push(const DecodedInput& input) {
    auto lock = store().lockInputs();
    if (const auto* event = dynamic_cast<const SkeletonEvent*>(&input)) {
        Preprocess::TargetFrame frame;
        frame.stamp_ns = int64_t(event->frame.header.stamp.sec) * 1000000000LL + event->frame.header.stamp.nanosec;
        frame.received_steady_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(event->frame.received.time_since_epoch()).count();
        frame.data = frameValue(*event);
        store().appendFrame("skeleton", std::move(frame));
    } else if (const auto* odom = dynamic_cast<const SkeletonOdomEvent*>(&input)) {
        append(odom->chassis ? "skeleton/chassis_odom" : "skeleton/base_odom", *odom, true,
            std::chrono::duration_cast<std::chrono::nanoseconds>(odom->received.time_since_epoch()).count());
    } else throw std::invalid_argument("unsupported skeleton input event");
}
bool SkeletonPreprocess::latestOdom(bool chassis, human2robot::BasePose& pose, double& age) const {
    const auto odom = latest<SkeletonOdomEvent>(chassis ? "skeleton/chassis_odom" : "skeleton/base_odom");
    if (!odom) return false;
    pose = odom->pose;
    age = std::chrono::duration<double>(std::chrono::steady_clock::now() - odom->received).count();
    return true;
}
PreparedInput SkeletonPreprocess::prepare(Preprocess::TimeNs ros_now, Preprocess::TimeNs steady_now) {
    auto lock = store().lockInputs();
    PreparedInput result;
    auto context = std::make_shared<SkeletonPublication>();
    Eigen::Vector2f gripper;
    bool from_model = false;
    context->gripper_event = analytic_ && analytic_->takeTargetGripper(gripper, from_model);
    // This FIFO records the accepted gripper stream after the 40 ms merge gate.
    // Deferred raw arrivals must not evict the value used by Skeleton frames.
    if (context->gripper_event) append("skeleton/gripper", gripper, true, steady_now);
    auto selected = store().takePrepared("skeleton", "skeleton", ros_now, steady_now);
    result.frame.input = std::move(selected.frame);
    const auto& views = result.frame.input.feedback;
    if (views.size() < 3) {
        result.kind = PreparedInput::Kind::Rejected;
        result.message = "invalid snapshot selection clock";
        return result;
    }
    if (!views[1].history.empty()) context->chassis_odom = *frameValue<SkeletonOdomEvent>(views[1].history.front().data);
    result.publication = context;
    if (!views[2].history.empty())
        context->gripper = *frameValue<Eigen::Vector2f>(views[2].history.front().data);

    if (context->gripper_event) result.kind = PreparedInput::Kind::OutputOnly;
    if (selected.status != Preprocess::Status::Ready) return result;
    const auto& event = *frameValue<SkeletonEvent>(result.frame.input.targets[result.frame.input.anchor_offset].data);
    context->target = event.frame;
    const auto& frame = event.frame;
    const auto stamp = int64_t(frame.header.stamp.sec) * 1000000000LL + frame.header.stamp.nanosec;
    const auto received = std::chrono::duration_cast<std::chrono::nanoseconds>(frame.received.time_since_epoch()).count();
    if (config_.check_timestamp && (frame.header.stamp.sec < 0 || frame.header.stamp.nanosec >= 1000000000u ||
        stamp <= 0 || stamp <= last_stamp_ || double(steady_now-received)*1e-9 > config_.timeout_sec ||
        double(ros_now-stamp)*1e-9 > config_.timeout_sec || double(ros_now-stamp)*1e-9 < -config_.timeout_sec)) {
        result.kind = PreparedInput::Kind::Rejected;
        result.message = "stale, duplicate, out-of-order or invalid timestamp";
        return result;
    }
    if (config_.check_timestamp) last_stamp_ = stamp;
    if (!event.error.empty()) {
        result.kind = PreparedInput::Kind::Rejected;
        result.message = event.error;
        return result;
    }
    if (!frame.motion.enabled.any()) {
        result.message = "idle: both controller slots disabled";
        return result;
    }
    auto input = std::make_shared<SkeletonInput>();
    input->human = frame.motion;
    if (!config_.mapping.chassis_follows && !views[0].history.empty()) {
        const auto& odom = *frameValue<SkeletonOdomEvent>(views[0].history.front().data);
        const auto age = double(steady_now - views[0].history.front().received_steady_ns) * 1e-9;
        if (age <= config_.base_odom_timeout_sec) input->measured_odom = odom.pose;
    }
    result.frame.payload = input;
    result.kind = PreparedInput::Kind::Solve;
    return result;
}
}
