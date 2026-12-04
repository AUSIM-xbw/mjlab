#ifndef MPC_WB_RELATIVE_FRAME_H_
#define MPC_WB_RELATIVE_FRAME_H_

#include <mutex>

#include "mpc_common.h"

struct WbRelativeFrameSnapshot {
    bool enabled = false;
    bool origin_valid = false;
    MPCState origin;
    MPCState relative_odom;

    bool active() const { return enabled && origin_valid; }
};

// Single-owner boundary for the WB relative frame. Callback, solve and publish
// paths exchange immutable snapshots instead of sharing scattered fields.
class WbRelativeFrame {
public:
    explicit WbRelativeFrame(bool enabled = false);

    void configure(bool enabled);
    bool enabled() const;
    bool recordOrigin(const MPCState& global_odom);
    void clearOrigin();
    void updateGlobalOdom(const MPCState& global_odom);
    WbRelativeFrameSnapshot snapshot() const;

    MPCState selectWbSolveState(const MPCState& global_odom) const;
    MPCState relativePoseToGlobal(const MPCState& relative_pose) const;
    double baseYawInControlFrame(double global_yaw) const;

    static MPCState toRelative(const MPCState& global_pose,
                               const MPCState& origin);
    static MPCState toGlobal(const MPCState& relative_pose,
                             const MPCState& origin);

private:
    mutable std::mutex mutex_;
    bool enabled_ = false;
    bool origin_valid_ = false;
    MPCState origin_;
    MPCState relative_odom_;
};

#endif  // MPC_WB_RELATIVE_FRAME_H_
