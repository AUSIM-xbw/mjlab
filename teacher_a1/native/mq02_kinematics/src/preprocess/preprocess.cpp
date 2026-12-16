#include "preprocess/preprocess.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace ik {
namespace {

template <typename T>
const T* findId(const std::vector<T>& entries, const std::string& id)
{
    const auto it = std::find_if(entries.begin(), entries.end(),
                                 [&](const T& entry) { return entry.id == id; });
    return it == entries.end() ? nullptr : &*it;
}

template <typename T>
bool finite(const T& values)
{
    return std::all_of(values.begin(), values.end(),
                       [](double value) { return std::isfinite(value); });
}

unsigned fields(const Preprocess::TargetObject& object)
{
    return (object.pose ? Preprocess::Pose : 0u) |
           (object.twist ? Preprocess::Twist : 0u) |
           (object.wrench ? Preprocess::Wrench : 0u) |
           (object.joint_position ? Preprocess::JointPosition : 0u);
}

bool validMode(Preprocess::ControlMode mode)
{
    return mode == Preprocess::ControlMode::Eef ||
           mode == Preprocess::ControlMode::EefChassisVel ||
           mode == Preprocess::ControlMode::WbcChassis;
}

}  // namespace

Preprocess::Preprocess(Config config) : config_(std::move(config))
{
    if (config_.sources.empty() || config_.solvers.empty()) {
        throw std::invalid_argument("preprocess requires sources and solvers");
    }
    for (const auto& source : config_.sources) {
        if (source.id.empty() || !plans_.emplace(source.id, Plan{}).second ||
            source.frame_capacity == 0 || source.item_capacity < source.frame_capacity ||
            source.objects.empty() || source.modes.empty()) {
            throw std::invalid_argument("invalid preprocess source/capacity");
        }
        std::set<std::string> names;
        for (const auto& object : source.objects) {
            if (object.name.empty() || !names.insert(object.name).second ||
                object.frames.empty() || object.fields == 0 || (object.fields & ~15u)) {
                throw std::invalid_argument("invalid preprocess object schema");
            }
        }
        if (!std::all_of(source.modes.begin(), source.modes.end(), validMode)) {
            throw std::invalid_argument("unsupported preprocess control mode");
        }
    }
    for (const auto& channel : config_.feedback) {
        if (channel.id.empty() || channel.capacity == 0 || channel.value_count == 0 ||
            !feedback_.emplace(channel.id, FeedbackStore{}).second) {
            throw std::invalid_argument("invalid preprocess feedback schema/capacity");
        }
    }
    std::set<std::string> solvers;
    for (const auto& solver : config_.solvers) {
        if (solver.id.empty() || !solvers.insert(solver.id).second) {
            throw std::invalid_argument("invalid preprocess solver identity");
        }
        for (const auto& source : config_.sources) {
            // Subtraction avoids overflow for hostile size_t window requests.
            if (solver.target_history >= source.frame_capacity ||
                solver.target_future >= source.frame_capacity - solver.target_history) {
                throw std::invalid_argument("preprocess target window exceeds capacity");
            }
        }
        std::set<std::string> channels;
        for (const auto& requirement : solver.feedback) {
            const auto* channel = findId(config_.feedback, requirement.id);
            if (!channel || !channels.insert(requirement.id).second ||
                requirement.frames == 0 || requirement.frames > channel->capacity ||
                requirement.max_age_ns <= 0) {
                throw std::invalid_argument("invalid preprocess feedback requirement");
            }
        }
    }
}

void Preprocess::registerStream(const std::string& id)
{
    auto lock = lockInputs();
    if (id.empty() || plans_.count(id)) throw std::invalid_argument("duplicate input source: " + id);
    SourceConfig source;
    source.id = id;
    source.frame_capacity = fifo_options_.target_capacity;
    source.item_capacity = source.frame_capacity;
    source.streaming = true;
    config_.sources.push_back(source);
    plans_.emplace(id, Plan{});
}

void Preprocess::registerFeedback(const std::string& id, std::size_t capacity)
{
    auto lock = lockInputs();
    if (id.empty() || feedback_.count(id)) throw std::invalid_argument("duplicate feedback channel: " + id);
    config_.feedback.push_back({id, capacity ? capacity : fifo_options_.feedback_capacity, 0});
    feedback_.emplace(id, FeedbackStore{});
}

void Preprocess::declareSolverRequirements(const std::string& id, SolverRequirements requirements)
{
    auto lock = lockInputs();
    if (requirements.target_history >= fifo_options_.target_capacity ||
        requirements.target_future >= fifo_options_.target_capacity - requirements.target_history)
        throw std::invalid_argument("solver target window exceeds FIFO capacity: " + id);
    for (auto& configured : config_.solvers) {
        if (configured.id != id) continue;
        auto merged = configured;
        merged.target_history = requirements.target_history;
        merged.target_future = requirements.target_future;
        merged.allow_partial_target_window = requirements.allow_partial_target_window;
        // Adapter and backend needs both apply. A backend declaration cannot
        // weaken transport history, validity or freshness requirements.
        std::set<std::string> channels;
        for (const auto& feedback : requirements.feedback) {
            const auto* channel = findId(config_.feedback, feedback.id);
            if (!channel || !channels.insert(feedback.id).second || !feedback.frames ||
                feedback.frames > channel->capacity || feedback.max_age_ns <= 0)
                throw std::invalid_argument("invalid backend feedback requirement: " + feedback.id);
            const auto existing = std::find_if(merged.feedback.begin(), merged.feedback.end(),
                [&](const auto& item) { return item.id == feedback.id; });
            if (existing == merged.feedback.end()) merged.feedback.push_back(feedback);
            else {
                existing->frames = std::max(existing->frames, feedback.frames);
                existing->required_for_delivery |= feedback.required_for_delivery;
                existing->require_latest_valid |= feedback.require_latest_valid;
                existing->max_age_ns = existing->max_age_ns > 0
                    ? std::min(existing->max_age_ns, feedback.max_age_ns) : feedback.max_age_ns;
            }
        }
        configured = std::move(merged);
    }
    declared_requirements_[id] = std::move(requirements);
}

void Preprocess::registerSolver(SolverRequirements requirements)
{
    auto lock = lockInputs();
    if (requirements.id.empty() || findId(config_.solvers, requirements.id))
        throw std::invalid_argument("duplicate solver requirements: " + requirements.id);
    for (const auto& feedback : requirements.feedback) {
        const auto* channel = findId(config_.feedback, feedback.id);
        if (!channel || !feedback.frames || feedback.frames > channel->capacity)
            throw std::invalid_argument("invalid input channel requirement: " + feedback.id);
    }
    if (requirements.target_history >= fifo_options_.target_capacity ||
        requirements.target_future >= fifo_options_.target_capacity - requirements.target_history)
        throw std::invalid_argument("solver target window exceeds FIFO capacity: " + requirements.id);
    const auto id = requirements.id;
    config_.solvers.push_back(std::move(requirements));
    const auto declared = declared_requirements_.find(id);
    if (declared != declared_requirements_.end()) declareSolverRequirements(id, declared->second);
}

void Preprocess::appendFrame(const std::string& source, TargetFrame frame)
{
    auto lock = lockInputs();
    const auto* schema = findId(config_.sources, source);
    if (!schema || !schema->streaming || !frame.data)
        throw std::invalid_argument("invalid stream frame: " + source);
    auto& plan = plans_.at(source);
    frame.sequence = plan.last_sequence.value_or(0) + 1;
    plan.last_sequence = frame.sequence;
    plan.frames.push_back(std::move(frame));
    plan.consumed.push_back(false);
    if (plan.frames.size() > schema->frame_capacity) {
        plan.frames.erase(plan.frames.begin());
        plan.consumed.erase(plan.consumed.begin());
    }
}

std::optional<Preprocess::TargetFrame> Preprocess::lastTarget(const std::string& source) const
{
    auto lock = lockInputs();
    const auto& frames = plans_.at(source).frames;
    return frames.empty() ? std::nullopt : std::optional<TargetFrame>(frames.back());
}

bool Preprocess::pending(const std::string& source) const
{
    auto lock = lockInputs();
    const auto& plan = plans_.at(source);
    return !plan.frames.empty() && !plan.consumed.back();
}

void Preprocess::discard(const std::string& source)
{
    auto lock = lockInputs();
    auto& plan = plans_.at(source);
    plan.frames.clear();
    plan.consumed.clear();
    plan.events = 0;
    ++plan.generation;
}

Preprocess::FeedbackView Preprocess::feedbackView(const std::string& channel, std::size_t frames) const
{
    auto lock = lockInputs();
    const auto& buffer = feedback_.at(channel);
    FeedbackView view;
    view.id = channel;
    view.required = frames;
    view.sequence = buffer.sequence;
    view.latest_message_valid = !buffer.history.empty() && buffer.history.back().valid;
    for (auto it = buffer.history.rbegin(); it != buffer.history.rend(); ++it) {
        if (view.history.size() < frames) view.history.push_back(*it);
        if (!view.latest_complete && it->valid) view.latest_complete = *it;
    }
    return view;
}

std::vector<Preprocess::FeedbackSample> Preprocess::feedbackHistory(const std::string& channel) const
{
    auto lock = lockInputs();
    const auto& history = feedback_.at(channel).history;
    return {history.begin(), history.end()};
}

void Preprocess::clearPlans()
{
    for (auto& entry : plans_) {
        entry.second.frames.clear();
        entry.second.consumed.clear();
        entry.second.events = 0;
    }
    // Keep the in-flight slot until release: invalidation must not start a
    // second solver while the previous computation is still using its snapshot.
    last_model_now_.reset();
}

void Preprocess::setFsmState(FsmState state)
{
    if (state != FsmState::Inactive && state != FsmState::Teleop && state != FsmState::Model) {
        throw std::invalid_argument("unknown preprocess FSM state");
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (state != fsm_) {
        ++epoch_;
        fsm_ = state;
        clearPlans();
    }
}

void Preprocess::bindPublisher(const std::string& source, const std::string& publisher)
{
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    const auto it = plans_.find(source);
    if (it == plans_.end() || publisher.empty()) {
        throw std::invalid_argument("unknown source or empty publisher");
    }
    auto& plan = it->second;
    if (plan.publisher != publisher) {
        plan.publisher = publisher;
        ++plan.binding;
        ++plan.generation;
        plan.last_sequence.reset();
        plan.frames.clear();
        plan.consumed.clear();
        plan.events = 0;
    }
}

Preprocess::IngressToken Preprocess::captureIngress(const std::string& source,
                                                   const std::string& publisher) const
{
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    const auto it = plans_.find(source);
    if (it == plans_.end() || publisher.empty() || publisher != it->second.publisher) {
        throw std::invalid_argument("source publisher is not bound or no longer owns the source");
    }
    return {source, it->second.publisher, it->second.binding, epoch_};
}

Preprocess::Status Preprocess::decode(const SourceConfig& source, const TargetBatch& batch,
                                    std::vector<TargetFrame>& frames) const
{
    if (batch.items.size() > source.item_capacity) {
        return Status::CapacityExceeded;
    }
    if (batch.source_stamp_ns < 0 || batch.observation_stamp_ns < 0 ||
        batch.waist_mask > 7 ||
        std::find(source.modes.begin(), source.modes.end(), batch.mode) == source.modes.end()) {
        return Status::InvalidInput;
    }
    for (const auto& item : batch.items) {
        const auto& object = item.object;
        const auto spec = std::find_if(source.objects.begin(), source.objects.end(),
            [&](const ObjectSpec& candidate) { return candidate.name == object.name; });
        if (item.stamp_ns < 0 || (!frames.empty() && item.stamp_ns < frames.back().stamp_ns) ||
            spec == source.objects.end() || fields(object) == 0 ||
            (fields(object) & ~spec->fields) ||
            std::find(spec->frames.begin(), spec->frames.end(), object.frame_id) == spec->frames.end()) {
            return Status::InvalidInput;
        }
        if ((object.pose && !finite(*object.pose)) ||
            (object.twist && !finite(*object.twist)) ||
            (object.wrench && !finite(*object.wrench)) ||
            (object.joint_position && (!std::isfinite(*object.joint_position) ||
                *object.joint_position < 0.0 || *object.joint_position > 1.0))) {
            return Status::InvalidInput;
        }
        if (object.pose) {
            double norm_squared = 0.0;
            for (std::size_t axis = 3; axis < 7; ++axis) {
                norm_squared += (*object.pose)[axis] * (*object.pose)[axis];
            }
            if (std::abs(norm_squared - 1.0) > 1e-6) {
                return Status::InvalidInput;
            }
        }
        if (frames.empty() || item.stamp_ns != frames.back().stamp_ns) {
            if (frames.size() == source.frame_capacity) {
                return Status::CapacityExceeded;
            }
            frames.push_back({item.stamp_ns, {}});
        }
        auto& objects = frames.back().objects;
        const auto existing = std::find_if(objects.begin(), objects.end(),
            [&](const TargetObject& value) { return value.name == object.name; });
        if (existing == objects.end()) {
            objects.push_back(object);
        } else {
            if (existing->frame_id != object.frame_id || (fields(*existing) & fields(object)) ||
                (existing->model_step && object.model_step && existing->model_step != object.model_step)) {
                return Status::InvalidInput;
            }
            if (object.model_step) existing->model_step = object.model_step;
            if (object.pose) existing->pose = object.pose;
            if (object.twist) existing->twist = object.twist;
            if (object.wrench) existing->wrench = object.wrench;
            if (object.joint_position) existing->joint_position = object.joint_position;
        }
    }
    return Status::Accepted;
}

Preprocess::Status Preprocess::pushTarget(const IngressToken& ingress, const TargetBatch& batch)
{
    const auto* source = findId(config_.sources, ingress.source);
    if (!source) return Status::UnknownSource;
    // Validate into local storage before changing any plan or sequence watermark.
    std::vector<TargetFrame> frames;
    const auto status = decode(*source, batch, frames);
    if (status != Status::Accepted) return status;
    std::vector<bool> consumed(frames.size(), false);
    TargetBatch metadata;
    metadata.sequence = batch.sequence;
    metadata.source_stamp_ns = batch.source_stamp_ns;
    metadata.observation_stamp_ns = batch.observation_stamp_ns;
    metadata.mode = batch.mode;
    metadata.waist_mask = batch.waist_mask;

    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto& plan = plans_.at(ingress.source);
    if (ingress.epoch != epoch_ || ingress.binding != plan.binding ||
        ingress.publisher.empty() || ingress.publisher != plan.publisher) {
        return Status::StaleIngress;
    }
    if (fsm_ == FsmState::Inactive) return Status::Inactive;
    if (plan.last_sequence && batch.sequence <= *plan.last_sequence) return Status::StaleSequence;
    plan.metadata = std::move(metadata);
    plan.frames = std::move(frames);
    plan.consumed = std::move(consumed);
    plan.last_sequence = batch.sequence;
    ++plan.generation;
    return plan.frames.empty() ? Status::Cleared : Status::Accepted;
}

Preprocess::Status Preprocess::pushFeedback(const std::string& channel, const FeedbackSample& sample)
{
    auto lock = lockInputs();
    const auto* schema = findId(config_.feedback, channel);
    if (!schema) return Status::UnknownFeedback;
    if (sample.received_steady_ns < 0) return Status::InvalidTime;
    FeedbackSample stored;
    stored.source_stamp_ns = sample.source_stamp_ns;
    stored.received_steady_ns = sample.received_steady_ns;
    stored.valid = sample.valid && (schema->value_count == 0 ? bool(sample.data) :
        sample.values.size() == schema->value_count && finite(sample.values));
    stored.data = sample.data;
    // Malformed feedback must invalidate latest-message status without refreshing
    // the previous complete sample. Never copy an unbounded malformed payload.
    if (stored.valid) stored.values = sample.values;
    auto& buffer = feedback_.at(channel);
    stored.sequence = buffer.sequence + 1;
    buffer.history.push_back(stored);
    if (buffer.history.size() > schema->capacity) buffer.history.pop_front();
    ++buffer.sequence;
    return Status::Accepted;
}

Preprocess::Status Preprocess::latchEvents(const IngressToken& ingress, unsigned events)
{
    if (events & ~15u) return Status::InvalidInput;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    const auto it = plans_.find(ingress.source);
    if (it == plans_.end()) return Status::UnknownSource;
    auto& plan = it->second;
    if (ingress.epoch != epoch_ || ingress.binding != plan.binding ||
        ingress.publisher.empty() || ingress.publisher != plan.publisher) {
        return Status::StaleIngress;
    }
    if (fsm_ == FsmState::Inactive) return Status::Inactive;
    plan.events |= events;
    return Status::Accepted;
}

Preprocess::Status Preprocess::collectFeedback(const SolverRequirements& requirements, TimeNs now,
                                             std::vector<FeedbackView>& views) const
{
    Status result = Status::Ready;
    for (const auto& requirement : requirements.feedback) {
        FeedbackView view = feedbackView(requirement.id, requirement.frames);
        Status status = Status::Ready;
        if (view.history.size() < requirement.frames) {
            status = Status::FeedbackMissing;
        } else if (requirement.require_latest_valid && !view.latest_message_valid) {
            status = Status::FeedbackInvalid;
        } else if (!view.latest_complete) {
            status = Status::FeedbackMissing;
        } else if (now < view.latest_complete->received_steady_ns) {
            status = Status::InvalidTime;
        } else if (now - view.latest_complete->received_steady_ns > requirement.max_age_ns) {
            status = Status::FeedbackStale;
        }
        // Invalid history entries remain visible. Backends decide whether such
        // entries are usable; latest validity and complete-sample age are gates.
        if (requirement.required_for_delivery && result == Status::Ready) result = status;
        views.push_back(std::move(view));
    }
    return result;
}

Preprocess::PrepareResult Preprocess::takePrepared(const std::string& source, const std::string& solver,
                                                  TimeNs ros_now_ns, TimeNs steady_now_ns)
{
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    PrepareResult result;
    auto& frame = result.frame;
    const auto fail = [&](Status status) { result.status = status; return result; };
    const auto source_it = plans_.find(source);
    if (source_it == plans_.end()) return fail(Status::UnknownSource);
    const auto* requirements = findId(config_.solvers, solver);
    if (!requirements) return fail(Status::UnknownSolver);
    if (ros_now_ns < 0 || steady_now_ns < 0) return fail(Status::InvalidTime);
    frame.solver_id = solver;
    frame.selected_at_ns = ros_now_ns;
    const auto feedback_status = collectFeedback(*requirements, steady_now_ns, frame.feedback);
    if (requirements->anchor == AnchorPolicy::FromFsm && fsm_ == FsmState::Inactive) return fail(Status::Inactive);
    const bool timed = requirements->anchor == AnchorPolicy::AtOrAfterNow ||
        (requirements->anchor == AnchorPolicy::FromFsm && fsm_ == FsmState::Model);
    if (timed) {
        if (last_model_now_ && ros_now_ns < *last_model_now_) {
            ++epoch_;
            clearPlans();
            return fail(Status::ClockRewound);
        }
        last_model_now_ = ros_now_ns;
    }
    if (requirements->reserve_delivery && in_flight_) return fail(Status::Busy);
    auto& plan = source_it->second;
    if (plan.frames.empty()) return fail(Status::NoTarget);
    std::size_t anchor = plan.frames.size() - 1;
    if (timed) {
        if (!std::is_sorted(plan.frames.begin(), plan.frames.end(),
                [](const TargetFrame& left, const TargetFrame& right) { return left.stamp_ns < right.stamp_ns; }))
            return fail(Status::InvalidTime);
        const auto it = std::lower_bound(plan.frames.begin(), plan.frames.end(), ros_now_ns,
            [](const TargetFrame& target, TimeNs now) { return target.stamp_ns < now; });
        if (it == plan.frames.end()) return fail(Status::NoAnchor);
        anchor = static_cast<std::size_t>(it - plan.frames.begin());
    }
    if (!requirements->reuse_target && plan.consumed[anchor]) return fail(Status::AlreadyConsumed);
    frame.solver_id = solver;
    frame.publisher = plan.publisher;
    frame.binding = plan.binding;
    frame.fsm = fsm_;
    frame.selected_at_ns = ros_now_ns;
    frame.source_stamp_ns = plan.metadata.source_stamp_ns;
    frame.observation_stamp_ns = plan.metadata.observation_stamp_ns;
    frame.sequence = plan.metadata.sequence;
    frame.mode = plan.metadata.mode;
    frame.waist_mask = plan.metadata.waist_mask;
    frame.events = plan.events;
    if (timed || requirements->anchor == AnchorPolicy::LatestArrival) {
        frame.requested_history = requirements->target_history;
        frame.requested_future = requirements->target_future;
    }
    frame.actual_history = std::min(anchor, frame.requested_history);
    frame.actual_future = std::min(plan.frames.size() - anchor - 1, frame.requested_future);
    frame.anchor_offset = frame.actual_history;
    frame.targets.assign(plan.frames.begin() + (anchor - frame.actual_history),
                         plan.frames.begin() + (anchor + frame.actual_future + 1));
    if (!requirements->allow_partial_target_window &&
        (frame.actual_history != frame.requested_history || frame.actual_future != frame.requested_future)) {
        return fail(Status::TargetWindowMissing);
    }
    if (feedback_status != Status::Ready) return fail(feedback_status);
    frame.ticket = {++next_ticket_, source, plan.generation, epoch_, anchor};
    if (const auto* schema = findId(config_.sources, source); schema && schema->streaming) {
        frame.sequence = plan.frames[anchor].sequence;
        frame.source_stamp_ns = plan.frames[anchor].stamp_ns;
        frame.observation_stamp_ns = plan.frames[anchor].received_steady_ns;
    }
    if (requirements->reserve_delivery) in_flight_ = frame.ticket;
    plan.consumed[anchor] = true;
    plan.events = 0;
    result.status = Status::Ready;
    return result;
}

bool Preprocess::matchesFlight(const Ticket& ticket) const
{
    return in_flight_ && ticket.id == in_flight_->id && ticket.source == in_flight_->source &&
           ticket.generation == in_flight_->generation && ticket.epoch == in_flight_->epoch &&
           ticket.anchor_index == in_flight_->anchor_index;
}

bool Preprocess::isCurrent(const Ticket& ticket) const
{
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    const auto plan = plans_.find(ticket.source);
    return matchesFlight(ticket) && plan != plans_.end() && ticket.epoch == epoch_ &&
           ticket.generation == plan->second.generation && fsm_ != FsmState::Inactive;
}

bool Preprocess::release(const Ticket& ticket)
{
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!matchesFlight(ticket)) return false;
    in_flight_.reset();
    return true;
}

}  // namespace ik
