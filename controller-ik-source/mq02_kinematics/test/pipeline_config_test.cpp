#include "common/config/pipeline_config.h"
#include "common/config/fifo_config.h"

#include <iostream>
#include <string>

namespace {
void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

YAML::Node configuration(const std::string& general, const std::string& automatic = "[]")
{
    return YAML::Load("pipelines:\n  general: {solvers: " + general +
                      "}\n  auto: {solvers: " + automatic + "}\n");
}

template <typename Operation>
void rejects(Operation operation, const std::string& expected)
{
    try {
        operation();
    } catch (const std::exception& error) {
        require(std::string(error.what()).find(expected) != std::string::npos,
                "Expected " + expected + ", got " + error.what());
        return;
    }
    throw std::runtime_error("Accepted invalid configuration: " + expected);
}
}

int main(int argc, char** argv)
{
    try {
        using ik::loadPipelineSelection;
        const auto fifo = ik::loadFifoOptions(YAML::Load("preprocess: {target_capacity: 8, feedback_capacity: 12}"));
        require(fifo.target_capacity == 8 && fifo.feedback_capacity == 12, "FIFO capacities ignored");
        for (const auto& invalid : {"{target_capacity: 0}", "{feedback_capacity: -1}",
                                   "{target_capacity: 1.5}", "{unknown: 8}", "[]"}) {
            rejects([&] { ik::loadFifoOptions(YAML::Load(std::string("preprocess: ") + invalid)); }, "preprocess");
        }
        for (const auto& name : {"analytic_ik", "skeleton_wbc", "jacobian_wbc"}) {
            auto root = configuration("[" + std::string(name) + "]");
            auto selected = loadPipelineSelection(root, "general_config");
            require(selected.analytic == (std::string(name) == "analytic_ik") &&
                    selected.skeleton == (std::string(name) == "skeleton_wbc") &&
                    selected.jacobian == (std::string(name) == "jacobian_wbc"), "Wrong exclusive selection");
            require(loadPipelineSelection(root, "auto_general_config").empty(), "Disabled auto was activated");
        }
        for (const auto& name : {"analytic_ik", "skeleton_wbc"}) {
            auto root = configuration("[]", "[jacobian_wbc, " + std::string(name) + "]");
            auto selected = loadPipelineSelection(root, "auto_general_config");
            require(selected.jacobian && selected.hasPoseChain(), "Parallel chain was lost");
            require(loadPipelineSelection(root, "general_config").empty(), "Cross-entrypoint activation");
        }
        auto root = configuration("[analytic_ik, jacobian_wbc]");
        auto overridden = loadPipelineSelection(root, "general_config", true);
        require(overridden.skeleton && overridden.jacobian && !overridden.analytic,
                "--retarget must replace only the pose chain");
        rejects([&] { loadPipelineSelection(configuration("[jacobian_wbc]"), "general_config", true); },
                "--retarget requires");
        for (const auto& invalid : {"[analytic_ik, skeleton_wbc]", "[analytic_ik, analytic_ik]",
                                   "[rl_wbc]", "[unknown]", "analytic_ik", "[{}]"}) {
            rejects([&] { loadPipelineSelection(configuration(invalid), "general_config"); }, "pipelines.general");
        }
        for (const auto& name : {"skeleton_wbc", "jacobian_wbc"}) {
            rejects([&] { loadPipelineSelection(configuration("[" + std::string(name) + "]",
                "[" + std::string(name) + "]"), "general_config"); }, "only one");
        }
        rejects([&] { loadPipelineSelection(configuration("[analytic_ik]", "[skeleton_wbc]"),
                                           "general_config", true); }, "only one");
        for (const auto& invalid : {"pipelines: null", "pipelines: []",
             "pipelines: {general: {solvers: []}}",
             "pipelines: {general: {solver: analytic_ik}, auto: {solvers: []}}",
             "pipelines: {general: {solvers: []}, auto: {solvers: []}, typo: {}}",
             "pipelines: {general: {solvers: [], solvers: []}, auto: {solvers: []}}"}) {
            rejects([&] { loadPipelineSelection(YAML::Load(invalid), "general_config"); }, "pipelines");
        }
        for (const auto& section : {"general_config", "auto_general_config"}) {
            root = configuration("[analytic_ik]");
            root[section]["run_whole_body"] = false;
            rejects([&] { loadPipelineSelection(root, "general_config"); }, "cannot be combined");
        }
        root = configuration("[analytic_ik]");
        root["retarget"]["enabled"] = false;
        rejects([&] { loadPipelineSelection(root, "general_config"); }, "cannot be combined");
        auto legacy = YAML::Load("general_config: {}\nauto_general_config: {run_whole_body: true}");
        require(loadPipelineSelection(legacy, "general_config").analytic, "Legacy analytic changed");
        auto old_auto = loadPipelineSelection(legacy, "auto_general_config");
        require(old_auto.analytic && old_auto.jacobian, "Legacy WBC must remain additive");
        legacy["retarget"]["enabled"] = true;
        require(loadPipelineSelection(legacy, "general_config").skeleton, "Legacy retarget changed");
        legacy["auto_general_config"]["run_whole_body"] = "invalid";
        rejects([&] { loadPipelineSelection(legacy, "auto_general_config"); }, "must be a boolean");
        require(argc == 2, "Expected source directory");
        for (const auto& model : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2", "MZ2603_V1.0", "MZ2603_V1.1"}) {
            auto production = YAML::LoadFile(std::string(argv[1]) + "/config/" + model +
                                             "/analytic_ik_service_node.yaml");
            for (const auto& entry : {"general_config", "auto_general_config"}) {
                const auto selected = loadPipelineSelection(production, entry);
                require(selected.analytic && !selected.skeleton && !selected.jacobian,
                        std::string(model) + ": production default changed");
            }
        }
        std::cout << "Pipeline selection contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
