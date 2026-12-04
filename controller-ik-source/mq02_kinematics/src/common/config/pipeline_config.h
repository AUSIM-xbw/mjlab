#pragma once

#include <set>
#include <stdexcept>
#include <string>
#include <yaml-cpp/yaml.h>

namespace ik {

struct PipelineSelection {
    bool analytic = false;
    bool skeleton = false;
    bool jacobian = false;

    bool hasPoseChain() const { return analytic || skeleton; }
    bool empty() const { return !hasPoseChain() && !jacobian; }
};

namespace pipeline_config_detail {

inline void checkKeys(const YAML::Node& node, const std::set<std::string>& allowed,
                      const std::string& path)
{
    if (!node || !node.IsMap()) throw std::invalid_argument(path + " must be a map");
    std::set<std::string> seen;
    for (const auto& item : node) {
        if (!item.first.IsScalar()) throw std::invalid_argument(path + " keys must be strings");
        const auto key = item.first.as<std::string>();
        if (!allowed.count(key)) throw std::invalid_argument(path + ": unknown key " + key);
        if (!seen.insert(key).second) throw std::invalid_argument(path + ": duplicate key " + key);
    }
}

inline PipelineSelection parse(const YAML::Node& entry, const std::string& path)
{
    checkKeys(entry, {"solvers"}, path);
    const auto solvers = entry["solvers"];
    if (!solvers || !solvers.IsSequence()) {
        throw std::invalid_argument(path + ".solvers must be a sequence (use [] to disable)");
    }
    PipelineSelection result;
    std::set<std::string> seen;
    for (const auto& solver : solvers) {
        if (!solver.IsScalar()) throw std::invalid_argument(path + ".solvers entries must be strings");
        const auto name = solver.as<std::string>();
        if (!seen.insert(name).second) throw std::invalid_argument(path + ": duplicate solver " + name);
        if (name == "analytic_ik") result.analytic = true;
        else if (name == "skeleton_wbc") result.skeleton = true;
        else if (name == "jacobian_wbc") result.jacobian = true;
        else throw std::invalid_argument(path + ": unsupported solver " + name);
    }
    if (result.analytic && result.skeleton) {
        throw std::invalid_argument(path + ": analytic_ik and skeleton_wbc are mutually exclusive");
    }
    return result;
}

inline bool legacyFlag(const YAML::Node& node, const char* key, const std::string& path)
{
    if (!node || !node.IsMap() || !node[key]) return false;
    try {
        return node[key].as<bool>();
    } catch (const YAML::Exception&) {
        throw std::invalid_argument(path + "." + key + " must be a boolean");
    }
}

inline void forceSkeleton(PipelineSelection& selection)
{
    if (!selection.hasPoseChain()) {
        throw std::invalid_argument("--retarget requires an analytic_ik or skeleton_wbc chain");
    }
    selection.analytic = false;
    selection.skeleton = true;
}

}  // namespace pipeline_config_detail

// Selection is startup-only. Lists declare enabled chains, not solver execution
// order or FSM routing. Shared Skeleton/WBC output configuration has one owner
// across the two entrypoints; validate both before either starts publishing.
inline PipelineSelection loadPipelineSelection(const YAML::Node& root,
    const std::string& general_section, bool force_retarget = false)
{
    using namespace pipeline_config_detail;
    if (general_section != "general_config" && general_section != "auto_general_config") {
        throw std::invalid_argument("unknown pipeline entrypoint: " + general_section);
    }
    const auto pipelines = root && root.IsMap() ? root["pipelines"] : YAML::Node();
    if (!pipelines || pipelines.IsNull()) {
        // A wholly legacy file retains the old additive WBC behavior. Never
        // merge old switches into an explicit pipelines declaration.
        if (root && root.IsMap() && root["pipelines"].IsDefined()) {
            throw std::invalid_argument("pipelines must be a map");
        }
        const auto section = root && root.IsMap() ? root[general_section] : YAML::Node();
        const auto retarget = root && root.IsMap() ? root["retarget"] : YAML::Node();
        PipelineSelection result;
        result.skeleton = legacyFlag(retarget, "enabled", "retarget");
        result.analytic = !result.skeleton;
        result.jacobian = legacyFlag(section, "run_whole_body", general_section);
        if (force_retarget) forceSkeleton(result);
        return result;
    }
    checkKeys(pipelines, {"general", "auto"}, "pipelines");
    for (const char* section : {"general_config", "auto_general_config"}) {
        if (root[section] && root[section].IsMap() && root[section]["run_whole_body"]) {
            throw std::invalid_argument(std::string(section) +
                ".run_whole_body cannot be combined with pipelines; remove the legacy switch");
        }
    }
    if (root["retarget"] && root["retarget"].IsMap() && root["retarget"]["enabled"]) {
        throw std::invalid_argument("retarget.enabled cannot be combined with pipelines; remove the legacy switch");
    }
    auto general = parse(pipelines["general"], "pipelines.general");
    auto automatic = parse(pipelines["auto"], "pipelines.auto");
    auto& selected = general_section == "general_config" ? general : automatic;
    if (force_retarget) forceSkeleton(selected);
    if (general.jacobian && automatic.jacobian) {
        throw std::invalid_argument("jacobian_wbc may be owned by only one of pipelines.general/auto");
    }
    if (general.skeleton && automatic.skeleton) {
        throw std::invalid_argument("skeleton_wbc may be owned by only one of pipelines.general/auto");
    }
    return selected;
}

}  // namespace ik
