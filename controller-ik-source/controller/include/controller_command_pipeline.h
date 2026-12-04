#ifndef MPC_CONTROLLER_COMMAND_PIPELINE_H_
#define MPC_CONTROLLER_COMMAND_PIPELINE_H_

#include <atomic>
#include <unordered_set>

#include "mpc_common.h"
#include "model_x_steer_controller.h"
#include "sensor_msgs/msg/joint_state.hpp"

// Publish-thread transformations shared by all active chains.
// Cross-thread inboxes, chassis deadzone state, and command history remain
// owned by MpcController until their synchronization boundaries are migrated.
class ControllerCommandPipeline {
public:
    void configure(double upper_body_velocity_deadzone,
                   bool gripper_mapping_enabled,
                   double gripper_input_min,
                   double gripper_input_max,
                   double gripper_output_min,
                   double gripper_output_max,
                   std::atomic<double>* gripper_command_velocity,
                   std::atomic<double>* gripper_command_effort);
    void configureModelXSteer(const ModelXSteerConfig& config);

    void applyUpperBodyVelocityDeadzone(
        sensor_msgs::msg::JointState& body_cmd,
        const std::unordered_set<std::string>* excluded_joints = nullptr) const;
    void applyGripperPositionMapping(sensor_msgs::msg::JointState& body_cmd) const;
    void fixGripperVelocityAndEffort(
        sensor_msgs::msg::JointState& body_cmd,
        const std::unordered_set<std::string>* excluded_joints = nullptr) const;
    bool applyModelXSteer(sensor_msgs::msg::JointState& body_cmd,
                          const FeedbackSnapshot& feedback,
                          bool model_active);
    void filterUnknownJoints(sensor_msgs::msg::JointState& body_cmd,
                            const std::unordered_set<std::string>* allowed_joints = nullptr) const;
    void sortForPublish(sensor_msgs::msg::JointState& body_cmd);

private:
    double upper_body_velocity_deadzone_ = 0.02;
    bool gripper_mapping_enabled_ = false;
    double gripper_input_min_ = 0.0;
    double gripper_input_max_ = 1.0;
    double gripper_output_min_ = -3.0;
    double gripper_output_max_ = 3.0;
    std::atomic<double>* gripper_command_velocity_ = nullptr;
    std::atomic<double>* gripper_command_effort_ = nullptr;
    ModelXSteerController model_x_steer_controller_;
    sensor_msgs::msg::JointState publish_sort_scratch_;
    std::vector<size_t> publish_order_scratch_;
    std::vector<size_t> publish_source_by_rank_scratch_;
};

#endif
