#pragma once

#include <cstdint>

// Protected by MpcController's FSM mutex. A MODEL session has exactly one owner;
// switching model control space requires leaving MODEL, not another YAML selector.
class ModelControlGate {
public:
    enum class Source { None, Joint, Ik };

    void setModel(bool model) {
        if (model == model_) return;
        model_ = model;
        source_ = Source::None;
        ++epoch_;
    }

    bool accept(Source source) {
        if (!model_ || source == Source::None) return false;
        if (source_ == Source::None) source_ = source;
        return source_ == source;
    }

    Source source() const { return source_; }
    uint64_t epoch() const { return epoch_; }

private:
    bool model_ = false;
    Source source_ = Source::None;
    uint64_t epoch_ = 0;
};
