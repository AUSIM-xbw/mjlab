#include "wb_relative_frame.h"

#include <cmath>

WbRelativeFrame::WbRelativeFrame(bool enabled) : enabled_(enabled) {}

void WbRelativeFrame::configure(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    enabled_ = enabled;
    if (!enabled_) {
        origin_valid_ = false;
        origin_ = MPCState();
        relative_odom_ = MPCState();
    }
}

bool WbRelativeFrame::enabled() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return enabled_;
}

bool WbRelativeFrame::recordOrigin(const MPCState& global_odom) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!enabled_) return false;
    origin_ = global_odom;
    origin_valid_ = true;
    relative_odom_ = MPCState();
    return true;
}

void WbRelativeFrame::clearOrigin() {
    std::lock_guard<std::mutex> lock(mutex_);
    origin_valid_ = false;
    origin_ = MPCState();
    relative_odom_ = MPCState();
}

void WbRelativeFrame::updateGlobalOdom(const MPCState& global_odom) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!enabled_ || !origin_valid_) return;
    relative_odom_ = toRelative(global_odom, origin_);
}

WbRelativeFrameSnapshot WbRelativeFrame::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return {enabled_, origin_valid_, origin_, relative_odom_};
}

MPCState WbRelativeFrame::selectWbSolveState(const MPCState& global_odom) const {
    const auto state = snapshot();
    return state.active() ? state.relative_odom : global_odom;
}

MPCState WbRelativeFrame::relativePoseToGlobal(const MPCState& relative_pose) const {
    const auto state = snapshot();
    return state.active() ? toGlobal(relative_pose, state.origin) : relative_pose;
}

double WbRelativeFrame::baseYawInControlFrame(double global_yaw) const {
    const auto state = snapshot();
    return state.active() ? normalizeAngle(global_yaw - state.origin.theta) : global_yaw;
}

MPCState WbRelativeFrame::toRelative(const MPCState& global_pose,
                                     const MPCState& origin) {
    MPCState relative;
    const double dx = global_pose.x - origin.x;
    const double dy = global_pose.y - origin.y;
    const double cosine = std::cos(origin.theta);
    const double sine = std::sin(origin.theta);
    relative.x = cosine * dx + sine * dy;
    relative.y = -sine * dx + cosine * dy;
    relative.theta = normalizeAngle(global_pose.theta - origin.theta);
    // Preserve the mainline behavior: odometry v/w are not transformed yet.
    relative.v = 0.0;
    relative.w = 0.0;
    return relative;
}

MPCState WbRelativeFrame::toGlobal(const MPCState& relative_pose,
                                   const MPCState& origin) {
    MPCState global;
    const double cosine = std::cos(origin.theta);
    const double sine = std::sin(origin.theta);
    global.x = origin.x + cosine * relative_pose.x - sine * relative_pose.y;
    global.y = origin.y + sine * relative_pose.x + cosine * relative_pose.y;
    global.theta = normalizeAngle(origin.theta + relative_pose.theta);
    global.v = relative_pose.v;
    global.w = relative_pose.w;
    return global;
}
