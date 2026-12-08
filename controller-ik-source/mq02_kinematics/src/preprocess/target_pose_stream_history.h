#ifndef ANALYTIC_IK_SERVICE_TARGET_POSE_STREAM_HISTORY_H
#define ANALYTIC_IK_SERVICE_TARGET_POSE_STREAM_HISTORY_H

#include <chrono>
#include <optional>

// Receiver-owned history: a gap must survive latest-value pose coalescing until
// the solver consumes it. Each input source owns a separate instance.
class TargetPoseStreamHistory {
public:
    using Clock = std::chrono::steady_clock;

    // Call only for accepted poses, under the wrapper's pose mutex. First input
    // uses the existing startup gate; subsequent gaps invalidate solver history.
    void receivedPose(Clock::time_point now, double timeout_sec)
    {
        if (last_received_ && (now < *last_received_ ||
            std::chrono::duration<double>(now - *last_received_).count() > timeout_sec)) {
            resync_pending_ = true;
        }
        last_received_ = now;
    }

    void requestResync() { resync_pending_ = true; }

    // Transfer responsibility to main, which keeps retrying until feedback is
    // trustworthy. Later receiver events remain pending for the next snapshot.
    bool takeResyncRequest()
    {
        const bool requested = resync_pending_;
        resync_pending_ = false;
        return requested;
    }

    // Explicit reset/discard already owns synchronization; start a new stream.
    void clear()
    {
        last_received_.reset();
        resync_pending_ = false;
    }

private:
    std::optional<Clock::time_point> last_received_;
    bool resync_pending_ = false;
};

#endif  // ANALYTIC_IK_SERVICE_TARGET_POSE_STREAM_HISTORY_H
