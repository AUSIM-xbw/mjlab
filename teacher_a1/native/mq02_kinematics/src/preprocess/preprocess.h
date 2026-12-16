#ifndef ANALYTIC_IK_SERVICE_PREPROCESS_H
#define ANALYTIC_IK_SERVICE_PREPROCESS_H

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ik {
class InputAdapter;
struct DecodedInput;
struct PreparedInput;
// Type-erased ownership only; payload interpretation stays with the input codec.
struct FrameData { virtual ~FrameData() = default; };
template<class T> struct FrameValue final : FrameData {
    explicit FrameValue(T value) : value(std::move(value)) {}
    const T value;
};
template<class T> std::shared_ptr<const FrameData> frameValue(T value) {
    return std::make_shared<const FrameValue<T>>(std::move(value));
}
template<class T> const T* frameValue(const std::shared_ptr<const FrameData>& data) {
    const auto* typed = dynamic_cast<const FrameValue<T>*>(data.get());
    return typed ? &typed->value : nullptr;
}

// One instance owns one execution domain. Transport decodes real ROS messages
// into these values; this class neither subscribes nor solves/publishes commands.
class Preprocess {
public:
    using TimeNs = std::int64_t;
    enum class FsmState { Inactive, Teleop, Model };
    enum class AnchorPolicy { FromFsm, LatestArrival, AtOrAfterNow };
    enum class ControlMode { Eef, EefChassisVel, WbcChassis };
    enum Field : unsigned { Pose = 1, Twist = 2, Wrench = 4, JointPosition = 8 };
    enum Event : unsigned { InvalidHand = 1, Released = 2, Interrupted = 4, InputClosed = 8 };
    enum class Status {
        Ready, Accepted, Cleared, UnknownSource, UnknownSolver, UnknownFeedback,
        InvalidInput, CapacityExceeded, StaleIngress, StaleSequence,
        Inactive, NoTarget, NoAnchor, AlreadyConsumed, Busy,
        TargetWindowMissing, FeedbackMissing, FeedbackInvalid, FeedbackStale,
        InvalidTime, ClockRewound
    };

    struct ObjectSpec {
        std::string name;
        std::vector<std::string> frames;
        unsigned fields = 0;
    };
    struct SourceConfig {
        std::string id;
        std::size_t frame_capacity = 1;
        std::size_t item_capacity = 1;
        std::vector<ObjectSpec> objects;
        std::vector<ControlMode> modes;
        bool streaming = false;
    };
    struct FeedbackConfig {
        // Use a distinct key per topic/source/type, e.g. "model/body_state".
        std::string id;
        std::size_t capacity = 1;
        std::size_t value_count = 1;
    };
    struct FeedbackRequirement {
        std::string id;
        std::size_t frames = 1;
        TimeNs max_age_ns = 0;
        bool require_latest_valid = true;
        bool required_for_delivery = true;
    };
    struct SolverRequirements {
        std::string id;
        std::size_t target_history = 0;
        std::size_t target_future = 0;
        bool allow_partial_target_window = false;
        std::vector<FeedbackRequirement> feedback;
        AnchorPolicy anchor = AnchorPolicy::FromFsm;
        bool reuse_target = false;
        // Runtime already serializes production step/output. Legacy planned
        // delivery can additionally reserve the domain until release(ticket).
        bool reserve_delivery = true;
    };
    struct Config {
        std::vector<SourceConfig> sources;
        std::vector<FeedbackConfig> feedback;
        std::vector<SolverRequirements> solvers;
    };

    // A decoded object, not a private copy of morphi_msgs/TargetState.
    // pose = xyz + xyzw, twist = linear xyz + angular xyz, wrench = force + torque.
    struct TargetObject {
        std::string name;
        std::string frame_id;
        std::optional<std::uint32_t> model_step;
        std::optional<std::array<double, 7>> pose;
        std::optional<std::array<double, 6>> twist;
        std::optional<std::array<double, 6>> wrench;
        std::optional<double> joint_position;
    };
    struct TargetItem {
        TimeNs stamp_ns = 0;
        TargetObject object;
    };
    struct TargetBatch {
        std::uint64_t sequence = 0;
        TimeNs source_stamp_ns = 0;
        TimeNs observation_stamp_ns = 0;
        ControlMode mode = ControlMode::Eef;
        std::uint8_t waist_mask = 0;
        // Transport merges the spatial/gripper arrays into nondecreasing stamps.
        std::vector<TargetItem> items;
    };
    struct TargetFrame {
        TimeNs stamp_ns = 0;
        std::vector<TargetObject> objects;
        std::shared_ptr<const FrameData> data;
        TimeNs received_steady_ns = 0;
        std::uint64_t sequence = 0;
    };
    struct FeedbackSample {
        TimeNs source_stamp_ns = 0;
        TimeNs received_steady_ns = 0;
        bool valid = true;
        // Schema/coordinate interpretation belongs to the registered adapter.
        std::vector<double> values;
        std::shared_ptr<const FrameData> data;
        std::uint64_t sequence = 0;
    };
    struct FeedbackView {
        std::string id;
        std::size_t required = 0;
        // Newest arrival first. Invalid arrivals occupy their real history slot.
        std::vector<FeedbackSample> history;
        std::optional<FeedbackSample> latest_complete;
        bool latest_message_valid = false;
        std::uint64_t sequence = 0;
    };

    // Capture at callback entry, before waiting for input locks. A runtime must
    // explicitly bind publisher identity; a small sequence never implies restart.
    struct IngressToken {
        std::string source;
        std::string publisher;
        std::uint64_t binding = 0;
        std::uint64_t epoch = 0;
    };
    struct Ticket {
        std::uint64_t id = 0;
        std::string source;
        std::uint64_t generation = 0;
        std::uint64_t epoch = 0;
        std::size_t anchor_index = 0;
    };
    struct PreparedFrame {
        Ticket ticket;
        std::string solver_id;
        std::string publisher;
        std::uint64_t binding = 0;
        FsmState fsm = FsmState::Inactive;
        TimeNs selected_at_ns = 0;
        TimeNs source_stamp_ns = 0;
        TimeNs observation_stamp_ns = 0;
        std::uint64_t sequence = 0;
        ControlMode mode = ControlMode::Eef;
        std::uint8_t waist_mask = 0;
        unsigned events = 0;
        std::size_t requested_history = 0;
        std::size_t requested_future = 0;
        std::size_t actual_history = 0;
        std::size_t actual_future = 0;
        // Index into targets. Plans use target-time order; streams use arrival order.
        std::size_t anchor_offset = 0;
        std::vector<TargetFrame> targets;
        std::vector<FeedbackView> feedback;
    };
    struct PrepareResult {
        Status status = Status::NoTarget;
        // Missing-data results carry counts/views, but no valid ticket.
        PreparedFrame frame;
    };

    // Production execution domains install their decoded-message adapters at startup.
    struct FifoOptions {
        std::size_t target_capacity = 64;
        std::size_t feedback_capacity = 64;
    };
    Preprocess() = default;
    explicit Preprocess(FifoOptions options) : fifo_options_(options) {
        if (!options.target_capacity || !options.feedback_capacity)
            throw std::invalid_argument("FIFO capacities must be positive");
    }
    const FifoOptions& fifoOptions() const { return fifo_options_; }
    // One recursive input lock makes multi-channel selection and ingress folds
    // atomic, including shared Skeleton grippers. No locks reach Solver.step.
    std::unique_lock<std::recursive_mutex> lockInputs() const {
        return std::unique_lock<std::recursive_mutex>(mutex_);
    }
    void registerStream(const std::string& id);
    void registerFeedback(const std::string& id, std::size_t capacity = 0);
    void registerSolver(SolverRequirements requirements);
    void declareSolverRequirements(const std::string& adapter_id, SolverRequirements requirements);
    void appendFrame(const std::string& source, TargetFrame frame);
    bool pending(const std::string& source) const;
    std::optional<TargetFrame> lastTarget(const std::string& source) const;
    void discard(const std::string& source);
    FeedbackView feedbackView(const std::string& channel, std::size_t frames = 1) const;
    std::vector<FeedbackSample> feedbackHistory(const std::string& channel) const;
    explicit Preprocess(Config config);
    void attach(const std::string& id, std::shared_ptr<InputAdapter> adapter);
    void pushDecoded(const std::string& id, const DecodedInput& event);
    PreparedInput takePrepared(const std::string& id, TimeNs ros_now, TimeNs steady_now);
    std::shared_ptr<InputAdapter> adapter(const std::string& id) const;

    Preprocess(const Preprocess&) = delete;
    Preprocess& operator=(const Preprocess&) = delete;

    void setFsmState(FsmState state);
    void bindPublisher(const std::string& source, const std::string& publisher);
    IngressToken captureIngress(const std::string& source, const std::string& publisher) const;
    Status pushTarget(const IngressToken& ingress, const TargetBatch& batch);
    // Receiver events survive latest-target overwrite until a successful take.
    Status latchEvents(const IngressToken& ingress, unsigned events);
    Status pushFeedback(const std::string& channel, const FeedbackSample& sample);
    PrepareResult takePrepared(const std::string& source, const std::string& solver,
                               TimeNs ros_now_ns, TimeNs steady_now_ns);

    // Advisory cache identity only. Never a post-solve or pre-publication gate.
    // A delivered frame completes even after plan replacement or FSM changes.
    bool isCurrent(const Ticket& ticket) const;
    // End a solve/send attempt (success or drop). Never requeues its anchor.
    bool release(const Ticket& ticket);

private:
    struct Plan {
        std::string publisher;
        std::uint64_t binding = 0;
        std::uint64_t generation = 0;
        std::optional<std::uint64_t> last_sequence;
        TargetBatch metadata;
        std::vector<TargetFrame> frames;
        std::vector<bool> consumed;
        unsigned events = 0;
    };
    struct FeedbackStore {
        std::deque<FeedbackSample> history;
        std::uint64_t sequence = 0;
    };
    Status decode(const SourceConfig& source, const TargetBatch& batch,
                  std::vector<TargetFrame>& frames) const;
    Status collectFeedback(const SolverRequirements& requirements, TimeNs now,
                           std::vector<FeedbackView>& views) const;
    void clearPlans();
    bool matchesFlight(const Ticket& ticket) const;

    std::map<std::string, std::shared_ptr<InputAdapter>> adapters_;
    Config config_;
    std::map<std::string, SolverRequirements> declared_requirements_;
    FifoOptions fifo_options_;
    std::map<std::string, Plan> plans_;
    std::map<std::string, FeedbackStore> feedback_;
    mutable std::recursive_mutex mutex_;
    FsmState fsm_ = FsmState::Inactive;
    std::uint64_t epoch_ = 1;
    std::uint64_t next_ticket_ = 0;
    std::optional<Ticket> in_flight_;
    std::optional<TimeNs> last_model_now_;
};

}  // namespace ik

#endif  // ANALYTIC_IK_SERVICE_PREPROCESS_H
