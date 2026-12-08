#define MORPHILOG_MODULE "comm_proxy"

#include "app/comm_proxy_runtime.h"
#include "data/config_loader.h"

#include <log_manager.h>
#include <morphilog.h>
#include <morphilog_rcutils_bridge.h>
#include <rclcpp/rclcpp.hpp>
#include <yaml-cpp/yaml.h>

#include <fstream>
#include <sstream>
#include <string>

namespace {

std::string findParamsFileArg(int argc, char** argv)
{
    constexpr char kParamsFilePrefix[] = "--params-file=";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--params-file" && i + 1 < argc) {
            return argv[i + 1];
        }

        if (arg.rfind(kParamsFilePrefix, 0) == 0) {
            return arg.substr(sizeof(kParamsFilePrefix) - 1);
        }
    }
    return "";
}

std::string resolveConfigPathFromRosArgs(
    int argc,
    char** argv,
    const rclcpp::Node::SharedPtr& node,
    const std::string& default_path = "")
{
    std::string config_path = default_path;
    if (!node->has_parameter("config_path")) {
        node->declare_parameter<std::string>("config_path", default_path);
    }
    node->get_parameter("config_path", config_path);
    if (config_path.empty()) {
        config_path = findParamsFileArg(argc, argv);
    }
    return config_path;
}

YAML::Node loadConfigFromPath(const std::string& config_path)
{
    if (config_path.empty()) {
        LOG_ERROR("Missing config_path ROS parameter for comm_proxy startup");
        return YAML::Node();
    }

    try {
        return YAML::LoadFile(config_path);
    } catch (const YAML::Exception& e) {
        LOG_ERROR("Failed to load config file %s: %s", config_path.c_str(), e.what());
        return YAML::Node();
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to read config file %s: %s", config_path.c_str(), e.what());
        return YAML::Node();
    }
}

}  // namespace

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    if (!MORPHILOG_INIT_NODE()) {
        rclcpp::shutdown();
        return -1;
    }

    auto startup_node = std::make_shared<rclcpp::Node>(
        "comm_proxy_startup_config",
        rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true));
    const std::string config_path = resolveConfigPathFromRosArgs(argc, argv, startup_node);
    const YAML::Node root_config = loadConfigFromPath(config_path);
    if (!root_config["comm_proxy"] || !root_config["comm_proxy"]["ros__parameters"]) {
        LOG_ERROR("Failed to read comm_proxy ROS parameters from %s. Please pass --ros-args -p config_path:=<yaml>",
                  config_path.c_str());
        morphilog::shutdown();
        rclcpp::shutdown();
        return -1;
    }

    CommProxyRuntime runtime(root_config, config_path);
    runtime.installSignalHandlers();
    if (!runtime.initialize()) {
        runtime.stop();
        morphilog::shutdown();
        return -1;
    }
    if (!runtime.start()) {
        runtime.stop();
        morphilog::shutdown();
        return -1;
    }

    runtime.waitForShutdown();
    runtime.stop();
    morphilog::shutdown();
    return 0;
}
