#include "preprocess/input_adapter.h"
#include <stdexcept>
namespace ik {
void Preprocess::attach(const std::string& id, std::shared_ptr<InputAdapter> input) {
    if (id.empty() || !input) throw std::invalid_argument("invalid input adapter");
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (adapters_.count(id)) throw std::invalid_argument("duplicate input adapter: " + id);
    input->bind(*this);
    adapters_.emplace(id, std::move(input));
}
std::shared_ptr<InputAdapter> Preprocess::adapter(const std::string& id) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    const auto found = adapters_.find(id);
    if (found == adapters_.end()) throw std::invalid_argument("unknown input adapter: " + id);
    return found->second;
}
void Preprocess::pushDecoded(const std::string& id, const DecodedInput& event) {
    adapter(id)->push(event);
}
PreparedInput Preprocess::takePrepared(const std::string& id, TimeNs ros_now, TimeNs steady_now) {
    // Release registry lock before entering an adapter. Independent execution
    // domains and reception channels must not block on a different solver.
    return adapter(id)->prepare(ros_now, steady_now);
}
}
