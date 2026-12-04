#include "transport/ros/wbc_node.h"
namespace embodied_robot_deploy {
WbcOutputOptions WholeBodyIKDeployNode::outputOptions() const
{
    WbcOutputOptions options;
    options.map_frame_id = map_frame_id_;
    options.joint_names = model_description_->joint_names;
    options.left_end_effector_link = left_end_effector_link_;
    options.right_end_effector_link = right_end_effector_link_;
    options.base_link_to_vehicle_x = base_link_to_vehicle_x_;
    options.cmd_vel_deadzone = cmd_vel_deadzone_;
    options.exec_step_s = exec_step_s_;
    options.publish_velocity = publish_velocity_;
    options.use_rm_ctrn_base_joints = use_rm_ctrn_base_joints_;
    options.enable_trajectory_smoothing = enable_trajectory_smoothing_;
    options.smoothing_max_iterations = smoothing_max_iterations_;
    options.acceleration_limits = acceleration_limits_;
    return options;
}
void WholeBodyIKDeployNode::PublishHoldFrame(const RobotState& state, const Eigen::Vector2d& gripper)
{
    const auto message = WbcPostprocess(outputOptions()).hold(state, gripper, now());
    if (message) mpc_trajectory_pub_->publish(*message);
}
void WholeBodyIKDeployNode::PublishIterationInputs(
    const std::vector<EndEffectorPose>& targets,
    const RobotState& state,
    const Eigen::Vector3d& base_pos,
    const Eigen::Matrix3d& base_rot,
    const rclcpp::Time& stamp,
    const InputSourceConfig& active_cfg)
{
    // 1. /target_pose_input : always 2 poses (left, right), all-NaN for disabled hand
    geometry_msgs::msg::PoseArray target_msg;
    target_msg.header.stamp = stamp;
    target_msg.header.frame_id = map_frame_id_;

    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    auto make_nan_pose = [&]() {
        geometry_msgs::msg::Pose p;
        p.position.x = p.position.y = p.position.z = kNaN;
        p.orientation.x = p.orientation.y = p.orientation.z = p.orientation.w = kNaN;
        return p;
    };
    auto make_pose = [](const EndEffectorPose& t) {
        geometry_msgs::msg::Pose pose;
        pose.position.x = t.position.x();
        pose.position.y = t.position.y();
        pose.position.z = t.position.z();
        Eigen::Quaterniond q(t.orientation);
        q.normalize();
        pose.orientation.x = q.x();
        pose.orientation.y = q.y();
        pose.orientation.z = q.z();
        pose.orientation.w = q.w();
        return pose;
    };

    // Find left/right targets by link name
    const EndEffectorPose* left_t = nullptr;
    const EndEffectorPose* right_t = nullptr;
    for (const auto& t : targets) {
        if (t.link_name == left_end_effector_link_)  left_t  = &t;
        if (t.link_name == right_end_effector_link_) right_t = &t;
    }
    target_msg.poses.push_back(left_t  ? make_pose(*left_t)  : make_nan_pose());
    target_msg.poses.push_back(right_t ? make_pose(*right_t) : make_nan_pose());
    target_pose_input_pub_->publish(target_msg);

    // 2. /body_state_input: selected state in stable internal joint names.
    // Keep the historical frame_id label; it is not the resolved URDF spelling.
    sensor_msgs::msg::JointState joint_msg;
    joint_msg.header.stamp = stamp;
    joint_msg.header.frame_id = "urdf_names";
    const auto& joint_names = model_description_->joint_names;
    joint_msg.name = joint_names;
    joint_msg.position.resize(static_cast<std::size_t>(state.qpos.size()));
    joint_msg.velocity.resize(static_cast<std::size_t>(state.qvel.size()));
    for (Eigen::Index i = 0; i < state.qpos.size(); ++i) {
        joint_msg.position[static_cast<std::size_t>(i)] = state.qpos(i);
    }
    for (Eigen::Index i = 0; i < state.qvel.size(); ++i) {
        joint_msg.velocity[static_cast<std::size_t>(i)] = state.qvel(i);
    }
    body_state_input_pub_->publish(joint_msg);

    // 3. /tf_map_base_input : queried map->base transform as PoseStamped
    geometry_msgs::msg::PoseStamped tf_msg;
    tf_msg.header.stamp = stamp;
    tf_msg.header.frame_id = map_frame_id_;
    tf_msg.pose.position.x = base_pos.x();
    tf_msg.pose.position.y = base_pos.y();
    tf_msg.pose.position.z = base_pos.z();
    Eigen::Quaterniond bq(base_rot);
    bq.normalize();
    tf_msg.pose.orientation.x = bq.x();
    tf_msg.pose.orientation.y = bq.y();
    tf_msg.pose.orientation.z = bq.z();
    tf_msg.pose.orientation.w = bq.w();
    tf_map_base_input_pub_->publish(tf_msg);

    // 4. /ik_config_input : serialized IK config (JSON), built dynamically per solve
    // Per-joint scales are variable-length, so render them separately and splice the
    // result in; std::map keeps the key order stable across cycles.
    std::string joint_scale_json = "{";
    for (const auto& [joint_name, value] : active_cfg.joint_jacobian_scale_by_name) {
        if (joint_scale_json.size() > 1) {
            joint_scale_json += ",";
        }
        char entry[128];
        std::snprintf(entry, sizeof(entry), "\"%s\":%.4f", joint_name.c_str(), value);
        joint_scale_json += entry;
    }
    joint_scale_json += "}";

    char cfg_buf[4096];
    std::snprintf(cfg_buf, sizeof(cfg_buf),
        "{"
        "\"active_source\":\"%s\","
        "\"time_step\":%.4f,"
        "\"velocity_gain\":%.4f,"
        "\"base_x_jacobian_scale\":%.4f,"
        "\"base_y_jacobian_scale\":%.4f,"
        "\"base_yaw_jacobian_scale\":%.4f,"
        "\"joint_jacobian_scale\":%s,"
        "\"enable_iterative_refinement\":%s,"
        "\"refinement_iterations\":%d,"
        "\"max_iteration_time_ms\":%.1f,"
        "\"safety_distance\":%.4f,"
        "\"enable_self_collision\":%s,"
        "\"enable_environment_collision\":%s,"
        "\"task_weights\":{\"collision_avoidance\":%.2f,\"tracking\":%.2f,\"reference\":%.2f},"
        "\"keep_unspecified_hand\":%s,"
        "\"cmd_vel_deadzone\":%.4f,"
        "\"use_rm_ctrn_base_joints\":%s,"
        "\"chassis_yaw_follow_hand_midpoint\":%s,"
        "\"enable_trajectory_smoothing\":%s,"
        "\"vehicle_offset\":{\"x\":%.4f,\"y\":%.4f},"
        "\"map_frame\":\"%s\","
        "\"base_frame\":\"%s\""
        "}",
        active_cfg.name.c_str(),
        time_step_,
        active_cfg.velocity_gain,
        active_cfg.base_x_jacobian_scale,
        active_cfg.base_y_jacobian_scale,
        active_cfg.base_yaw_jacobian_scale,
        joint_scale_json.c_str(),
        active_cfg.enable_iterative_refinement ? "true" : "false",
        active_cfg.refinement_iterations,
        active_cfg.max_iteration_time_ms,
        active_cfg.safety_distance,
        active_cfg.enable_self_collision ? "true" : "false",
        active_cfg.enable_environment_collision ? "true" : "false",
        active_cfg.collision_avoidance_weight,
        active_cfg.tracking_weight,
        active_cfg.reference_weight,
        active_cfg.keep_unspecified_hand_at_current_pose ? "true" : "false",
        cmd_vel_deadzone_,
        use_rm_ctrn_base_joints_ ? "true" : "false",
        chassis_yaw_follow_hand_midpoint_ ? "true" : "false",
        enable_trajectory_smoothing_ ? "true" : "false",
        base_link_to_vehicle_x_,
        base_link_to_vehicle_y_,
        map_frame_id_.c_str(),
        base_frame_id_.c_str());
    std_msgs::msg::String config_msg;
    config_msg.data = cfg_buf;
    ik_config_input_pub_->publish(config_msg);
}


}
