#include "runtime/wbc_runtime.h"

#include <array>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using namespace analytic_ik_service;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template <typename Operation>
void requireConfigurationError(Operation operation, const std::string& expected)
{
    try {
        operation();
    } catch (const std::exception& error) {
        if (std::string(error.what()).find(expected) == std::string::npos) {
            throw std::runtime_error("Expected configuration error '" + expected +
                "', received: " + error.what());
        }
        return;
    }
    throw std::runtime_error("Invalid whole-body configuration accepted: " + expected);
}

void checkPerNodeModeSelection()
{
    require(!WholeBodyModeEnabled(YAML::Node(), "general_config"), "Absent configuration enabled WBC");
    require(!WholeBodyModeEnabled(YAML::Load("general_config: []"), "general_config"),
            "Non-map section enabled WBC");
    auto configuration = YAML::Load(
        "general_config: {}\nauto_general_config: {run_whole_body: true}\n"
        "whole_body: {run_whole_body: true}");
    require(!WholeBodyModeEnabled(configuration, "general_config"), "Shared flag enabled manual node");
    require(WholeBodyModeEnabled(configuration, "auto_general_config"), "Auto flag ignored");
    configuration["general_config"]["run_whole_body"] = false;
    require(!WholeBodyModeEnabled(configuration, "general_config"), "Explicit false enabled WBC");
    for (const char* malformed : {"{run_whole_body: []}", "{run_whole_body: nope}"}) {
        configuration["auto_general_config"] = YAML::Load(malformed);
        requireConfigurationError([&] { WholeBodyModeEnabled(configuration, "auto_general_config"); },
                                  "auto_general_config.run_whole_body must be a boolean");
    }
}

YAML::Node startupConfiguration()
{
    // Supply valid transport fields so backend-owned validation reaches init.
    // Both model paths remain deliberately missing: an unrelated loading error
    // must still fail every expected-error assertion below.
    return YAML::Load(
        "node_name: whole_body_configuration_contract\n"
        "deploy_config:\n"
        "  urdf_path: /configuration_rejection_must_precede_model_loading.urdf\n"
        "  end_effector_links: {left: Larm_link9, right: Rarm_link9}\n"
        "  frames: {map: map, base: base_link}\n"
        "  vehicle_offset: {x: 0, y: 0}\n"
        "  input_source: {name: contract, target_pose_topic: /configuration_contract/pose, "
        "target_gripper_topic: /configuration_contract/gripper}\n"
        "  ik_options: {time_step: 0.02}\n");
}

void checkStartupRejectionBeforeModelLoading()
{
    constexpr const char* kUnusedConfigPath = "/configuration_rejection_must_precede_model_loading.yaml";
    requireConfigurationError([&] { CreateWholeBodyNode(YAML::Load("{}"), kUnusedConfigPath); },
                              "whole_body.deploy_config section not found");
    using Invalidator = std::function<void(YAML::Node)>;
    const std::array<std::pair<Invalidator, const char*>, 8> cases{{
        {[](YAML::Node options) { options["realtime_reference_stale_timeout_s"] = 0.0; },
         "realtime_reference_stale_timeout_s must be finite and positive"},
        {[](YAML::Node options) { options["realtime_reference_stale_timeout_s"] = YAML::Load(".nan"); },
         "realtime_reference_stale_timeout_s must be finite and positive"},
        {[](YAML::Node options) { options["realtime_reference_max_xy_jump_m"] = -1.0; },
         "realtime_reference_max_xy_jump_m must be finite and non-negative"},
        {[](YAML::Node options) { options["realtime_reference_max_xy_jump_m"] = YAML::Load(".inf"); },
         "realtime_reference_max_xy_jump_m must be finite and non-negative"},
        {[](YAML::Node options) { options["lazy_base"]["alternate_period"] = 0; },
         "lazy_base.alternate_period must be >= 1"},
        {[](YAML::Node options) { options["lazy_base"]["xy_enter_m"] = 0.0; },
         "xy_enter_m must be >= delta_xy_m"},
        {[](YAML::Node options) { options["baselink_target_pose"]["enable"] = true; },
         "baselink_target_pose.enable requires lazy_base.enable=true"},
        {[](YAML::Node options) { options["enable_trajectory_smoothing"] = true; },
         "enable_trajectory_smoothing=true but acceleration_limits missing"}
    }};
    for (const auto& [invalidate, expected] : cases) {
        auto configuration = startupConfiguration();
        invalidate(configuration["deploy_config"]["ik_options"]);
        requireConfigurationError([&] { CreateWholeBodyNode(configuration, kUnusedConfigPath); }, expected);
    }
}

void checkInputSourceRejection()
{
    constexpr const char* kUnusedConfigPath = "/configuration_rejection_must_precede_model_loading.yaml";
    using Invalidator = std::function<void(YAML::Node)>;
    const std::array<std::pair<Invalidator, const char*>, 8> cases{{
        {[](YAML::Node source) { source["joint_jacobian_scale"]["Larm1_Joint"] = 0.0; },
         "joint_jacobian_scale.Larm1_Joint"},
        {[](YAML::Node source) { source["feedforward_lead_time_s"] = -1.0; },
         "feedforward_lead_time_s"},
        {[](YAML::Node source) { source["feedforward_max_linear_mps"] = 0.0; },
         "feedforward_max_linear_mps / feedforward_max_angular_radps"},
        {[](YAML::Node source) { source["feedforward_max_angular_radps"] = YAML::Load(".nan"); },
         "feedforward_max_linear_mps / feedforward_max_angular_radps"},
        {[](YAML::Node source) { source["feedforward_filter_alpha"] = 1.01; },
         "feedforward_filter_alpha"},
        {[](YAML::Node source) { source["task_weights"]["collision_avoidance"] = -1.0; },
         "task_weights.collision_avoidance"},
        {[](YAML::Node source) { source["task_weights"]["tracking"] = YAML::Load(".inf"); },
         "task_weights.tracking"},
        {[](YAML::Node source) { source["task_weights"]["reference"] = -1.0; },
         "task_weights.reference"}
    }};
    for (const auto& [invalidate, expected] : cases) {
        auto configuration = startupConfiguration();
        configuration["deploy_config"]["vehicle_offset"] = YAML::Load("{x: 0, y: 0}");
        auto source = configuration["deploy_config"]["input_source"];
        source["name"] = "contract";
        source["target_pose_topic"] = "/configuration_contract/target_pose";
        source["target_gripper_topic"] = "/configuration_contract/target_gripper";
        source["base_xy_jacobian_scale"] = 1.0;
        invalidate(source);
        requireConfigurationError([&] { CreateWholeBodyNode(configuration, kUnusedConfigPath); }, expected);
    }
}
}  // namespace

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    int result = 0;
    try {
        checkPerNodeModeSelection();
        checkStartupRejectionBeforeModelLoading();
        checkInputSourceRejection();
        std::cout << "Whole-body per-node mode and startup rejection contracts passed\n";
    } catch (const std::exception& error) {
        std::cerr << "whole_body_config_contract_test: " << error.what() << '\n';
        result = 1;
    }
    rclcpp::shutdown();
    return result;
}
