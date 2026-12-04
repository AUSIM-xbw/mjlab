// Exercise startup validation through the same YAML and URDF used by WBC runtime.
#include "runtime/wbc_runtime.h"

#include <rclcpp/rclcpp.hpp>

#include <filesystem>
#include <fstream>
#include <functional>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;

struct TestCase {
    std::string name;
    std::function<void(YAML::Node, YAML::Node)> configure;
    std::string expected_error;
};

int main(int argc, char** argv)
{
    const auto domain = std::to_string(40 + getpid() % 160);
    setenv("ROS_DOMAIN_ID", domain.c_str(), 1);
    setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST", 1);
    rclcpp::init(argc, argv);
    const fs::path dir = fs::temp_directory_path() /
                         ("wbc-config-validation-" + std::to_string(getpid()));
    int status = 0;
    try {
        fs::create_directories(dir);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const std::vector<TestCase> cases = {
            {"negative_period", [](auto o, auto) { o["publish_period_s"] = -0.01; }, "publish_period_s"},
            {"nan_period", [nan](auto o, auto) { o["publish_period_s"] = nan; }, "publish_period_s"},
            {"zero_reference_timeout", [](auto o, auto) { o["realtime_reference_stale_timeout_s"] = 0.0; }, "realtime_reference_stale_timeout_s"},
            {"negative_reference_jump", [](auto o, auto) { o["realtime_reference_max_xy_jump_m"] = -0.01; }, "realtime_reference_max_xy_jump_m"},
            {"lazy_period_zero", [](auto o, auto) { o["lazy_base"]["alternate_period"] = 0; }, "lazy_base.alternate_period"},
            {"target_without_lazy", [](auto o, auto) { o["lazy_base"]["enable"] = false; o["baselink_target_pose"]["enable"] = true; }, "requires lazy_base.enable"},
            {"zero_joint_scale", [](auto, auto s) { s["joint_jacobian_scale"]["Waist1_Joint"] = 0.0; }, "joint_jacobian_scale.Waist1_Joint"},
            {"step_below", [](auto, auto s) { s["iteration_step_scale"] = 0.999; }, "iteration_step_scale"},
            {"step_above", [](auto, auto s) { s["iteration_step_scale"] = 5.001; }, "iteration_step_scale"},
            {"step_nan", [nan](auto, auto s) { s["iteration_step_scale"] = nan; }, "iteration_step_scale"},
            {"negative_lead", [](auto, auto s) { s["feedforward_lead_time_s"] = -0.01; }, "feedforward_lead_time_s"},
            {"zero_max_speed", [](auto, auto s) { s["feedforward_max_linear_mps"] = 0.0; }, "feedforward_max_linear_mps"},
            {"zero_alpha", [](auto, auto s) { s["feedforward_filter_alpha"] = 0.0; }, "feedforward_filter_alpha"},
            {"alpha_above", [](auto, auto s) { s["feedforward_filter_alpha"] = 1.001; }, "feedforward_filter_alpha"},
            {"negative_weight", [](auto, auto s) { s["task_weights"]["tracking"] = -1.0; }, "task_weights.tracking"},
            {"unsafe_gain", [](auto o, auto s) { o["publish_period_s"] = 0.02; s["velocity_gain"] = 1.1; }, "velocity_gain="},
            {"valid_lower_boundaries", [](auto o, auto s) { o["publish_period_s"] = 0.0; o["realtime_reference_max_xy_jump_m"] = 0.0; o["lazy_base"]["alternate_period"] = 1; s["iteration_step_scale"] = 1.0; s["feedforward_lead_time_s"] = 0.0; s["task_weights"]["tracking"] = 0.0; }, ""},
            {"valid_upper_boundaries", [](auto, auto s) { s["iteration_step_scale"] = 5.0; s["feedforward_filter_alpha"] = 1.0; }, ""},
        };
        const std::string source = PROJECT_SOURCE_DIR;
        for (const auto& test : cases) {
            auto cfg = YAML::LoadFile(source + "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
            auto whole = cfg["whole_body"];
            auto deploy = whole["deploy_config"];
            whole["node_name"] = "wbc_validation_" + test.name;
            deploy["urdf_path"] = source + "/test/fixtures/wbc_mz2501_v1_2.urdf";
            const std::string prefix = "/wbc_config_test_" + std::to_string(getpid()) + "/" + test.name;
            for (const auto* key : {"mpc_trajectory", "full_wbc_mpc_trajectory", "body_state", "reference_state"}) {
                deploy["topic_names"][key] = prefix + "/" + key;
            }
            auto options = deploy["ik_options"];
            options["static_pcd_path"] = "";
            options["cloud_topic"] = "";
            options["publish_iteration_inputs"] = false;
            options["enable_trajectory_smoothing"] = false;
            options["baselink_target_pose"]["enable"] = false;
            auto input = deploy["input_source"];
            input["target_pose_topic"] = prefix + "/target";
            input["target_gripper_topic"] = prefix + "/gripper";
            input["enable_self_collision"] = false;
            input["enable_environment_collision"] = false;
            test.configure(options, input);
            const auto path = dir / (test.name + ".yaml");
            std::ofstream out(path);
            out << cfg;
            out.close();
            if (!out) throw std::runtime_error("cannot write test configuration");
            try {
                auto node = analytic_ik_service::CreateWholeBodyNode(whole, path.string());
                if (!test.expected_error.empty()) {
                    throw std::logic_error(test.name + ": invalid configuration was accepted");
                }
            } catch (const std::runtime_error& e) {
                if (test.expected_error.empty() ||
                    std::string(e.what()).find(test.expected_error) == std::string::npos) {
                    throw std::runtime_error(test.name + ": unexpected error: " + e.what());
                }
            }
            std::cout << "PASS " << test.name << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        status = 1;
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    rclcpp::shutdown();
    return status;
}
