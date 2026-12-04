#ifndef ANALYTIC_IK_SERVICE__WHOLE_BODY__WHOLE_BODY_MODE_H_
#define ANALYTIC_IK_SERVICE__WHOLE_BODY__WHOLE_BODY_MODE_H_

#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <yaml-cpp/yaml.h>

namespace analytic_ik_service {

// Query the unified startup selection for this entrypoint. With no pipelines
// section, legacy per-entrypoint run_whole_body retains its additive meaning.
bool WholeBodyModeEnabled(const YAML::Node& unified_config,
                          const std::string& config_section);

// Builds the whole-body (WBC) node and returns it, ready to be spun.
//
// Throws on any configuration or URDF error, so the caller can fail startup
// *synchronously* — before any other chain starts publishing — instead of
// discovering a bad config from a worker thread later.
//
// whole_body_cfg is the `whole_body:` section of the analytic IK YAML; it must
// contain `deploy_config`. config_yaml_path is that same file, handed to the
// vendored RobotModel (which reads activeJoints/links from its top level).
// The ROS node name comes from whole_body.node_name when present.
//
// rclcpp must already be initialised (and morphilog started) by the caller.
std::shared_ptr<rclcpp::Node> CreateWholeBodyNode(
    const YAML::Node& whole_body_cfg,
    const std::string& config_yaml_path);

// Spins a node built by CreateWholeBodyNode until rclcpp shuts down. Blocking —
// call it from a worker thread when the analytic path also runs in this process.
void SpinWholeBodyNode(const std::shared_ptr<rclcpp::Node>& node);

// Convenience for a process that runs the WBC chain on its own: create, spin,
// return 0. Retained for callers that do not also run the analytic path.
int RunWholeBodyMode(const YAML::Node& whole_body_cfg,
                     const std::string& config_yaml_path);

}  // namespace analytic_ik_service

#endif  // ANALYTIC_IK_SERVICE__WHOLE_BODY__WHOLE_BODY_MODE_H_