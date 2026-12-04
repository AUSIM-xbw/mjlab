#pragma once
#include "preprocess/preprocess.h"
#include <yaml-cpp/yaml.h>
#include <set>
#include <limits>

namespace ik {
inline Preprocess::FifoOptions loadFifoOptions(const YAML::Node& root)
{
    Preprocess::FifoOptions options;
    const auto section = root["preprocess"];
    if (!section) return options;
    if (!section.IsMap()) throw std::invalid_argument("preprocess must be a map");
    std::set<std::string> seen;
    for (const auto& entry : section) {
        const auto name = entry.first.as<std::string>();
        if ((name != "target_capacity" && name != "feedback_capacity") || !seen.insert(name).second)
            throw std::invalid_argument("unknown or duplicate preprocess field: " + name);
        std::int64_t capacity = 0;
        try { capacity = entry.second.as<std::int64_t>(); }
        catch (const YAML::Exception&) { throw std::invalid_argument("preprocess." + name + " must be a positive integer"); }
        if (capacity <= 0 || static_cast<std::uint64_t>(capacity) > std::numeric_limits<std::size_t>::max()) throw std::invalid_argument("preprocess." + name + " must be a positive integer");
        if (name == "target_capacity") options.target_capacity = static_cast<std::size_t>(capacity);
        else options.feedback_capacity = static_cast<std::size_t>(capacity);
    }
    return options;
}
}
