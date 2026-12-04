#include "transport/ros/wbc_node.h"
#include "common/config/pipeline_config.h"
namespace analytic_ik_service {

bool WholeBodyModeEnabled(const YAML::Node& unified_config,
                          const std::string& config_section)
{
    return ik::loadPipelineSelection(unified_config, config_section).jacobian;
}

std::shared_ptr<rclcpp::Node> CreateWholeBodyNode(
    const YAML::Node& whole_body_cfg,
    const std::string& config_yaml_path)
{
    // The node's constructor validates the whole deploy_config and loads the URDF,
    // so anything wrong with the WBC configuration throws here — synchronously,
    // before the caller starts any other chain.
    const YAML::Node name_node = whole_body_cfg["node_name"];
    const std::string node_name =
        name_node ? name_node.as<std::string>() : std::string("analytic_ik_service_node");
    return std::make_shared<embodied_robot_deploy::WholeBodyIKDeployNode>(
        whole_body_cfg, config_yaml_path, node_name);
}

void SpinWholeBodyNode(const std::shared_ptr<rclcpp::Node>& node)
{
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();   // returns once rclcpp is shut down
}

int RunWholeBodyMode(const YAML::Node& whole_body_cfg,
                     const std::string& config_yaml_path)
{
    // rclcpp and morphilog are already up (the caller owns both), so this only
    // builds the node and spins. It never returns until shutdown.
    morphilog::install_ros2_logging_bridge();
    const auto node = CreateWholeBodyNode(whole_body_cfg, config_yaml_path);
    SpinWholeBodyNode(node);
    return 0;
}

}  // namespace analytic_ik_service
