#pragma once
#include "common/solver.h"
#include <chrono>
#include <initializer_list>
namespace ik {
struct DecodedInput { virtual ~DecodedInput() = default; };
struct PublicationInput { virtual ~PublicationInput() = default; };
// Delivered values are independent of subsequent arrivals. The owning execution
// loop completes step/output/history before taking the next input; this boundary
// does not add an output cancellation token or a second scheduling mechanism.
struct PreparedInput {
    enum class Kind { Empty, Solve, OutputOnly, Stop, Rejected };
    Kind kind = Kind::Empty;
    PreparedFrame frame;
    std::shared_ptr<const PublicationInput> publication;
    // WBC stream-resume intent. Applied serially before the next step.
    bool reset_solver = false;
    std::string message;
};
// An adapter decodes ingress into the owner's FIFO and builds backend payloads
// from selected windows. Only configuration and event/consumption state persist.
class InputAdapter {
public:
    virtual ~InputAdapter() = default;
    void bind(Preprocess& owner) { owner_ = &owner; configure(); }
    virtual void push(const DecodedInput& event) = 0;
    virtual PreparedInput prepare(Preprocess::TimeNs ros_now, Preprocess::TimeNs steady_now) = 0;
protected:
    virtual void configure() = 0;
    Preprocess& store() const {
        if (!owner_) throw std::logic_error("input adapter is not attached");
        return *owner_;
    }
    template<class T> void append(const std::string& channel, T value, bool valid = true,
                                 Preprocess::TimeNs received = -1, Preprocess::TimeNs stamp = 0) {
        Preprocess::FeedbackSample sample;
        sample.data = frameValue(std::move(value));
        sample.valid = valid;
        sample.received_steady_ns = received >= 0 ? received :
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        sample.source_stamp_ns = stamp;
        if (store().pushFeedback(channel, sample) != Preprocess::Status::Accepted)
            throw std::logic_error("unregistered input channel: " + channel);
    }
    template<class T> std::optional<T> latest(const std::string& channel, bool valid_only = false) const {
        const auto view = store().feedbackView(channel);
        const auto* sample = valid_only ? (view.latest_complete ? &*view.latest_complete : nullptr) :
            (view.history.empty() ? nullptr : &view.history.front());
        const auto* value = sample ? frameValue<T>(sample->data) : nullptr;
        return value ? std::optional<T>(*value) : std::nullopt;
    }
    static Preprocess::SolverRequirements requirements(const std::string& id,
        std::initializer_list<std::string> channels, bool reuse = false) {
        Preprocess::SolverRequirements result;
        result.id = id;
        result.anchor = Preprocess::AnchorPolicy::LatestArrival;
        result.reuse_target = reuse;
        result.reserve_delivery = false;
        for (const auto& channel : channels) result.feedback.push_back({channel, 1, 0, false, false});
        return result;
    }
private:
    Preprocess* owner_ = nullptr;
};
}
