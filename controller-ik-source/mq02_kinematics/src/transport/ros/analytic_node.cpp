#include "common/config/fifo_config.h"
#include "transport/ros/analytic_ros.h"
#include "common/config/analytic_ik_config.h"
#include "log_manager.h"

namespace {
bool teacherEnabled(rclcpp::Node& node)
{
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.read_only = true;
    const auto mode = node.declare_parameter<std::string>(
        "distillation.mode", "off", descriptor);
    if (mode != "off" && mode != "teacher")
        throw std::invalid_argument("IK distillation.mode must be off or teacher");
    return mode == "teacher";
}
}  // namespace

MQ02_Ros::MQ02_Ros(const std::string& node_name,
                   const ik::WaistIoDescription& waist_io,
                   const std::string& waistConfigYamlPath,
                   const std::string& leftArmConfigYamlPath,
                   const std::string& rightArmConfigYamlPath,
                   const std::vector<std::string>& targetPoseTopics,
                   const std::vector<std::string>& targetGripperTopics,
                   const std::string& bodyStateTopic,
                   const std::string& ikJointCmdTopic,
                   const std::string& ikJointTrajectoryCmdTopic,
                   const std::string& ikResultTopic,
                   float targetPoseZOffset,
                   bool enableModelInput)
    : rclcpp::Node(node_name),
      waist_io_(waist_io),
      teacher_mode_(teacherEnabled(*this)),
      postprocess_(waist_io),
      preprocess_(std::make_shared<ik::Preprocess>())
{
    preprocess_->attach("analytic", std::make_shared<ik::AnalyticPreprocess>(
        waist_io, targetPoseZOffset, teacher_mode_));
    const auto separator = waistConfigYamlPath.find_last_of("/\\");
    const auto directory = separator == std::string::npos ? "." : waistConfigYamlPath.substr(0, separator);
    inputs().configureReturnGateEvents(YAML::LoadFile(directory + "/solver_params.yaml"));
    inputs().loadTargetPoseTransforms({leftArmConfigYamlPath, rightArmConfigYamlPath, waistConfigYamlPath});
    initializeRosInterfaces(
        targetPoseTopics,
        targetGripperTopics,
        bodyStateTopic,
        ikJointCmdTopic,
        ikJointTrajectoryCmdTopic,
        ikResultTopic,
        enableModelInput);
}

MQ02_Ros::MQ02_Ros(const std::string& node_name,
                   const ik::WaistIoDescription& waist_io,
                   const YAML::Node& config,
                   const std::vector<std::string>& targetPoseTopics,
                   const std::vector<std::string>& targetGripperTopics,
                   const std::string& bodyStateTopic,
                   const std::string& ikJointCmdTopic,
                   const std::string& ikJointTrajectoryCmdTopic,
                   const std::string& ikResultTopic,
                   float targetPoseZOffset,
                   bool enableModelInput)
    : rclcpp::Node(node_name),
      waist_io_(waist_io),
      teacher_mode_(teacherEnabled(*this)),
      postprocess_(waist_io),
      preprocess_(std::make_shared<ik::Preprocess>(ik::loadFifoOptions(config)))
{
    preprocess_->attach("analytic", std::make_shared<ik::AnalyticPreprocess>(
        waist_io, targetPoseZOffset, teacher_mode_));
    inputs().configureReturnGateEvents(config["solver_params"]);
    inputs().loadTargetPoseTransforms(config);
    initializeRosInterfaces(
        targetPoseTopics,
        targetGripperTopics,
        bodyStateTopic,
        ikJointCmdTopic,
        ikJointTrajectoryCmdTopic,
        ikResultTopic,
        enableModelInput);
}

void MQ02_Ros::initializeRosInterfaces(
    const std::vector<std::string>& targetPoseTopics,
    const std::vector<std::string>& targetGripperTopics,
    const std::string& bodyStateTopic,
    const std::string& ikJointCmdTopic,
    const std::string& ikJointTrajectoryCmdTopic,
    const std::string& ikResultTopic,
    bool enableModelInput)
{
    // 配置QoS，与发布端保持一致
    auto qos = rclcpp::QoS(rclcpp::KeepLast(1))
                   .reliability(RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT);

    // Explicitly assigned to the receiver before main adds the node. Automatic
    // association remains enabled for standalone users (including retarget).
    input_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    rclcpp::SubscriptionOptions input_options;
    input_options.callback_group = input_callback_group_;

    for (const auto& targetPoseTopic : targetPoseTopics) {
        if (targetPoseTopic.empty()) {
            continue;
        }
        target_pose_subscriptions_.push_back(
            this->create_subscription<geometry_msgs::msg::PoseArray>(
                targetPoseTopic,
                qos,
                [this](geometry_msgs::msg::PoseArray::SharedPtr msg) {
                    target_pose_callback(msg, false);
                }, input_options));
    }

    body_state_subscription_ = this->create_subscription<sensor_msgs::msg::JointState>(
        bodyStateTopic, qos,
        std::bind(&MQ02_Ros::body_state_callback, this, std::placeholders::_1), input_options);
    if (teacher_mode_) {
        teacher_result_pub_ = create_publisher<analytic_ik_service::msg::TeacherIkResult>(
            "/teacher/ik_result", 10);
        ik_joint_trajectory_cmd_publisher_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
            "/teacher/ik_joint_trajectory_cmd", 10);
        LOG_INFO("Teacher IK publishes /teacher/ik_result and /teacher/ik_joint_trajectory_cmd");
        return;
    }

    for (const auto& targetGripperTopic : targetGripperTopics) {
        if (targetGripperTopic.empty()) {
            continue;
        }
        target_gripper_subscriptions_.push_back(
            this->create_subscription<sensor_msgs::msg::JointState>(
                targetGripperTopic,
                qos,
                [this](sensor_msgs::msg::JointState::SharedPtr msg) {
                    target_gripper_callback(msg, false);
                }, input_options));
    }
    if (enableModelInput) {
        target_pose_subscriptions_.push_back(
            create_subscription<geometry_msgs::msg::PoseArray>("/model/target_pose", qos,
                [this](geometry_msgs::msg::PoseArray::SharedPtr msg) {
                    target_pose_callback(msg, true);
                }, input_options));
        model_gripper_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
            "/model/target_gripper", qos,
            std::bind(&MQ02_Ros::model_gripper_callback, this, std::placeholders::_1), input_options);
        model_trajectory_publisher_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
            "/model/ik_joint_trajectory_cmd", 1);
        model_result_publisher_ = create_publisher<std_msgs::msg::Int32MultiArray>(
            "/model/ik_result", 1);
    }
    ik_joint_cmd_publisher_ = this->create_publisher<sensor_msgs::msg::JointState>(
        ikJointCmdTopic, 1);
    ik_joint_trajectory_cmd_publisher_ =
        this->create_publisher<trajectory_msgs::msg::JointTrajectory>(
            ikJointTrajectoryCmdTopic, 1);
    ik_result_publisher_ = this->create_publisher<std_msgs::msg::Int32MultiArray>(
        ikResultTopic, 1);

    LOG_INFO("MQ02_Ros 节点已启动，订阅话题: %s (PoseArray), %s (JointState)",
             targetPoseTopics.empty() ? "" : targetPoseTopics.front().c_str(),
             targetGripperTopics.empty() ? "" : targetGripperTopics.front().c_str());
    LOG_INFO("订阅 body_state 话题: %s", bodyStateTopic.c_str());
    LOG_INFO("发布话题: %s, %s, %s",
             ikJointCmdTopic.c_str(),
             ikJointTrajectoryCmdTopic.c_str(),
             ikResultTopic.c_str());
}
