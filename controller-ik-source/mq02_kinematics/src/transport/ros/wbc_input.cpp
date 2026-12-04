#include "transport/ros/wbc_node.h"
namespace embodied_robot_deploy {
void WholeBodyIKDeployNode::OnPointCloud(
    const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    if (!msg || !environment_map_) return;
    try {
        Eigen::MatrixXd cloud = embodied_robot_ros::PointCloudToWorldMatrix(
            *msg, map_frame_id_, *tf_buffer_);
        if (cloud.rows() > 0) {
            environment_map_->SubmitDynamicCloud(std::move(cloud));
        }
    } catch (const std::exception& ex) {
        LOG_WARN("Failed to process point cloud: %s", ex.what());
    }
}

void WholeBodyIKDeployNode::OnBodyState(const sensor_msgs::msg::JointState::SharedPtr msg) {
    if (!msg) return;
    WbcBodyEvent event;
    event.name = msg->name;
    event.position = msg->position;
    event.velocity = msg->velocity;
    event.source_stamp_ns = int64_t(msg->header.stamp.sec) * 1000000000LL + msg->header.stamp.nanosec;
    event.received_steady_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    preprocess_->pushDecoded("jacobian", event);
}

void WholeBodyIKDeployNode::OnTargetPose(
    const geometry_msgs::msg::PoseArray::SharedPtr msg)
{
    if (!msg) return;
    const bool keep = input_cfg_.keep_unspecified_hand_at_current_pose;
    try {
        auto targets = ParseTargetPoses(*msg, keep);
        if (targets.empty()) return;  // parse warned already
        WbcTargetEvent event;
        event.targets = std::move(targets);
        event.stamp = rclcpp::Time(msg->header.stamp);
        event.received = now();
        event.received_steady_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        preprocess_->pushDecoded("jacobian", event);
    } catch (const std::exception& ex) {
        LOG_WARN("[%s] Failed to parse target_pose: %s",
                 input_cfg_.name.c_str(), ex.what());
    }
}

void WholeBodyIKDeployNode::OnBaselinkTargetPose(
    const geometry_msgs::msg::PoseArray::SharedPtr msg)
{
    if (!msg) return;
    if (msg->poses.size() != 1) {
        LOG_WARN("baselink_target_pose must have exactly 1 pose, got %zu, skipping",
                 msg->poses.size());
        return;
    }
    const geometry_msgs::msg::Pose& pose = msg->poses[0];
    if (IsPoseDisabled(pose)) {
        // All-NaN: treated as "no target this message" rather than an error, same
        // convention as ParseTargetPoses' per-hand NaN handling. Does not clear an
        // already-stored target — it just means this particular message carries none.
        return;
    }

    // Resolve frame: build T_map_target (identity if already in map frame), same
    // convention as ParseTargetPoses.
    Eigen::Isometry3d T_map_target = Eigen::Isometry3d::Identity();
    if (!msg->header.frame_id.empty() && msg->header.frame_id != map_frame_id_) {
        if (msg->header.frame_id == base_frame_id_) {
            try {
                auto tf_msg = tf_buffer_->lookupTransform(
                    map_frame_id_, base_frame_id_, tf2::TimePointZero);
                T_map_target.translation() = Eigen::Vector3d(
                    tf_msg.transform.translation.x,
                    tf_msg.transform.translation.y,
                    tf_msg.transform.translation.z);
                Eigen::Quaterniond q(
                    tf_msg.transform.rotation.w,
                    tf_msg.transform.rotation.x,
                    tf_msg.transform.rotation.y,
                    tf_msg.transform.rotation.z);
                q.normalize();
                T_map_target.linear() = q.toRotationMatrix();
            } catch (const tf2::TransformException& ex) {
                LOG_WARN("TF lookup failed for baselink_target_pose frame transform: %s",
                         ex.what());
                return;
            }
        } else {
            LOG_WARN("baselink_target_pose frame_id must be %s or %s, got: %s",
                     map_frame_id_.c_str(), base_frame_id_.c_str(),
                     msg->header.frame_id.c_str());
            return;
        }
    }

    const Eigen::Vector3d pos_in =
        Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
    Eigen::Quaterniond q_in(
        pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
    q_in.normalize();
    const Eigen::Vector3d pos_map = T_map_target * pos_in;
    const Eigen::Matrix3d rot_map = T_map_target.linear() * q_in.toRotationMatrix();
    // Planar chassis assumption (same as elsewhere in this file): only x/y/yaw are
    // used, z/roll/pitch of the target pose are ignored.
    const double yaw = std::atan2(rot_map(1, 0), rot_map(0, 0));

    WbcBaseTargetEvent event;
    event.value = Eigen::Vector3d(pos_map.x(), pos_map.y(), yaw);
    event.received = now();
    preprocess_->pushDecoded("jacobian", event);
}

void WholeBodyIKDeployNode::OnRealtimeReference(const sensor_msgs::msg::JointState::SharedPtr msg) {
    if (!msg) return;
    WbcReferenceEvent event;
    event.sample = {msg->name, msg->position, msg->header.frame_id};
    event.received = now();
    preprocess_->pushDecoded("jacobian", event);
}

void WholeBodyIKDeployNode::OnTargetGripper(const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
    if (!msg || msg->data.size() != 2) return;
    WbcGripperEvent event;
    event.value = Eigen::Vector2d(msg->data[0], msg->data[1]);
    preprocess_->pushDecoded("jacobian", event);
}

// Pull transport-owned TF/map resources into the same immutable input domain.
// A failed lookup invalidates this tick; no previous TF is substituted.
bool WholeBodyIKDeployNode::ReceiveExternalInputs() {
    WbcResourcesEvent event;
    event.environment_source = bool(environment_map_);
    try {
        const auto tf = tf_buffer_->lookupTransform(map_frame_id_, base_frame_id_, tf2::TimePointZero);
        event.position = Eigen::Vector3d(tf.transform.translation.x, tf.transform.translation.y,
            tf.transform.translation.z);
        Eigen::Quaterniond q(tf.transform.rotation.w, tf.transform.rotation.x,
            tf.transform.rotation.y, tf.transform.rotation.z);
        event.rotation = q.normalized().toRotationMatrix();
        event.stamp = rclcpp::Time(tf.header.stamp);
        event.valid_tf = true;
    } catch (const tf2::TransformException& ex) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 20000, "TF lookup failed: %s", ex.what());
    }
    if (environment_map_ && input_cfg_.enable_environment_collision) {
        event.environment = environment_map_->GetSnapshot();
    }
    preprocess_->pushDecoded("jacobian", event);
    return event.valid_tf;
}

bool WholeBodyIKDeployNode::IsPoseDisabled(const geometry_msgs::msg::Pose& pose)
{
    const bool px = std::isnan(pose.position.x);
    const bool py = std::isnan(pose.position.y);
    const bool pz = std::isnan(pose.position.z);
    const bool ox = std::isnan(pose.orientation.x);
    const bool oy = std::isnan(pose.orientation.y);
    const bool oz = std::isnan(pose.orientation.z);
    const bool ow = std::isnan(pose.orientation.w);
    const bool all_nan = px && py && pz && ox && oy && oz && ow;
    const bool any_nan = px || py || pz || ox || oy || oz || ow;
    if (any_nan && !all_nan) {
        throw std::invalid_argument(
            "Pose has partial NaN values — expected all-NaN (disabled) or all-finite (valid)");
    }
    return all_nan;
}

bool WholeBodyIKDeployNode::SynthesizeHandPoseFromTF(
    const std::string& link_name,
    EndEffectorPose& out_target)
{
    try {
        auto tf_msg = tf_buffer_->lookupTransform(
            map_frame_id_, link_name, tf2::TimePointZero);
        out_target.link_name = link_name;
        out_target.position = Eigen::Vector3d(
            tf_msg.transform.translation.x,
            tf_msg.transform.translation.y,
            tf_msg.transform.translation.z);
        Eigen::Quaterniond q(
            tf_msg.transform.rotation.w,
            tf_msg.transform.rotation.x,
            tf_msg.transform.rotation.y,
            tf_msg.transform.rotation.z);
        q.normalize();
        out_target.orientation = q.toRotationMatrix();
        return true;
    } catch (const tf2::TransformException& ex) {
        LOG_WARN("TF lookup failed for hand synthesis (%s → %s): %s",
                 map_frame_id_.c_str(), link_name.c_str(), ex.what());
        return false;
    }
}

std::vector<EndEffectorPose> WholeBodyIKDeployNode::ParseTargetPoses(
    const geometry_msgs::msg::PoseArray& msg,
    bool keep_unspecified_hand_at_current_pose)
{
    if (msg.poses.empty()) {
        LOG_WARN("target_pose is empty, skipping frame");
        return {};
    }

    // Always require at least 2 poses (left, right)
    if (msg.poses.size() < 2) {
        LOG_WARN("target_pose must have 2 poses (left, right), got %zu, skipping frame",
                 msg.poses.size());
        return {};
    }

    // Resolve frame: build T_map_target (identity if already in map frame)
    Eigen::Isometry3d T_map_target = Eigen::Isometry3d::Identity();
    if (!msg.header.frame_id.empty() && msg.header.frame_id != map_frame_id_) {
        if (msg.header.frame_id == base_frame_id_) {
            try {
                auto tf_msg = tf_buffer_->lookupTransform(
                    map_frame_id_, base_frame_id_, tf2::TimePointZero);
                T_map_target.translation() = Eigen::Vector3d(
                    tf_msg.transform.translation.x,
                    tf_msg.transform.translation.y,
                    tf_msg.transform.translation.z);
                Eigen::Quaterniond q(
                    tf_msg.transform.rotation.w,
                    tf_msg.transform.rotation.x,
                    tf_msg.transform.rotation.y,
                    tf_msg.transform.rotation.z);
                q.normalize();
                T_map_target.linear() = q.toRotationMatrix();
            } catch (const tf2::TransformException& ex) {
                LOG_WARN("TF lookup failed for target_pose frame transform: %s", ex.what());
                return {};
            }
        } else {
            throw std::invalid_argument(
                "target_pose frame_id must be " + map_frame_id_ + " or " + base_frame_id_ +
                ", got: " + msg.header.frame_id);
        }
    }

    // Convert a geometry_msgs::Pose to EndEffectorPose in map frame.
    // Returns true on success. Returns false if all-NaN (hand disabled).
    // Throws if partial NaN detected.
    auto parse_one = [&](const geometry_msgs::msg::Pose& pose,
                         const std::string& link_name,
                         EndEffectorPose& out) -> bool {
        if (IsPoseDisabled(pose)) {
            return false;  // all-NaN → hand disabled
        }
        out.link_name = link_name;
        Eigen::Vector3d pos(pose.position.x, pose.position.y, pose.position.z);
        out.position = T_map_target * pos;
        Eigen::Quaterniond q(pose.orientation.w, pose.orientation.x,
                             pose.orientation.y, pose.orientation.z);
        q.normalize();
        out.orientation = T_map_target.linear() * q.toRotationMatrix();
        return true;
    };

    std::vector<EndEffectorPose> targets;
    targets.reserve(2);

    // Left arm (poses[0]): all-NaN → drop (A2: frozen in build_point); keep_=true → TF synthesis
    EndEffectorPose left_target;
    if (parse_one(msg.poses[0], left_end_effector_link_, left_target)) {
        targets.push_back(left_target);
    } else if (keep_unspecified_hand_at_current_pose) {
        if (!SynthesizeHandPoseFromTF(left_end_effector_link_, left_target)) {
            return {};
        }
        targets.push_back(left_target);
    }

    // Right arm (poses[1]): same logic
    EndEffectorPose right_target;
    if (parse_one(msg.poses[1], right_end_effector_link_, right_target)) {
        targets.push_back(right_target);
    } else if (keep_unspecified_hand_at_current_pose) {
        if (!SynthesizeHandPoseFromTF(right_end_effector_link_, right_target)) {
            return {};
        }
        targets.push_back(right_target);
    }

    if (targets.empty()) {
        LOG_WARN("Both hands are all-NaN, no targets to track, skipping frame");
        return {};
    }

    return targets;
}

// Publish the frozen input snapshots used for this solve cycle.
// Called at /mpc_trajectory publish time with the SAME stamp so the three
// input topics align exactly with the corresponding /mpc_trajectory message:
//   /target_pose_input  (geometry_msgs/PoseArray)   : targets_snapshot in map frame
//   /body_state_input   (sensor_msgs/JointState)    : state_snapshot qpos/qvel (urdf names)
//   /tf_map_base_input  (geometry_msgs/PoseStamped)  : queried T_map_base
}
