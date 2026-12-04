#include "mpc.h"
#include "mpc_offline_archive.hpp"

#include <rclcpp/rclcpp.hpp>
#include <rclcpp/serialization.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <traj_opt/traj_opt.hpp>
#include "log_manager.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <unordered_map>

namespace {

template <typename Msg>
std::shared_ptr<Msg> deserialize(const std::vector<uint8_t>& bytes) {
    auto message = std::make_shared<Msg>();
    rclcpp::Serialization<Msg> serialization;
    rclcpp::SerializedMessage serialized(bytes.size());
    auto& raw = serialized.get_rcl_serialized_message();
    std::memcpy(raw.buffer, bytes.data(), bytes.size());
    raw.buffer_length = bytes.size();
    serialization.deserialize_message(&serialized, message.get());
    return message;
}

class HarnessNode : public rclcpp::Node {
public:
    HarnessNode(mpc_offline::Writer& writer,
                const std::vector<mpc_offline::TopicInfo>& output_topics)
        : Node("mpc_offline_harness"), writer_(writer) {
        clock_pub_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", 10);
        subscribe<sensor_msgs::msg::JointState>(output_topics, "/body_cmd");
        subscribe<geometry_msgs::msg::Twist>(output_topics, "/cmd_vel");
        subscribe<geometry_msgs::msg::TwistStamped>(output_topics, "/cmd_vel_stamped");
        subscribe<nav_msgs::msg::Odometry>(output_topics, "/wheel_odom");
        subscribe<sensor_msgs::msg::JointState>(output_topics, "/wheel_velocity");
        subscribe<nav_msgs::msg::Path>(output_topics, "/wheel_odom_path");
        subscribe<nav_msgs::msg::Path>(output_topics, "/mpc/Ref_path");
        subscribe<nav_msgs::msg::Path>(output_topics, "/mpc/whole_body_base_path");
        subscribe<nav_msgs::msg::Path>(output_topics, "/mpc/cmd_path");
        subscribe<geometry_msgs::msg::PoseStamped>(output_topics, "/mpc/Ref_velocity");
        subscribe<geometry_msgs::msg::PoseStamped>(output_topics, "/mpc/Real_velocity");
        subscribe<std_msgs::msg::Int8>(output_topics, "/mpc_finish_sign");
        subscribe<sensor_msgs::msg::PointCloud2>(output_topics, "/mpc/sequence");
    }

    void set_time(uint64_t offset_ns) {
        current_offset_ns_ = offset_ns;
        rosgraph_msgs::msg::Clock clock;
        clock.clock.sec = static_cast<int32_t>(offset_ns / 1000000000ULL);
        clock.clock.nanosec = static_cast<uint32_t>(offset_ns % 1000000000ULL);
        clock_pub_->publish(clock);
    }

private:
    template <typename Msg>
    void subscribe(const std::vector<mpc_offline::TopicInfo>& topics, const std::string& name) {
        const auto found = std::find_if(topics.begin(), topics.end(),
            [&](const auto& topic) { return topic.name == name; });
        if (found == topics.end()) throw std::runtime_error("missing output topic table entry");
        subscriptions_.push_back(create_subscription<Msg>(
            name, rclcpp::QoS(100),
            [this, id = found->id](typename Msg::SharedPtr message) {
                rclcpp::Serialization<Msg> serialization;
                rclcpp::SerializedMessage serialized;
                serialization.serialize_message(message.get(), &serialized);
                writer_.write(current_offset_ns_, id, serialized);
            }));
    }

    mpc_offline::Writer& writer_;
    uint64_t current_offset_ns_ = 0;
    rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_pub_;
    std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions_;
};

const std::vector<mpc_offline::TopicInfo> kOutputTopics = {
    {1, "/body_cmd", "sensor_msgs/msg/JointState"},
    {2, "/cmd_vel", "geometry_msgs/msg/Twist"},
    {3, "/cmd_vel_stamped", "geometry_msgs/msg/TwistStamped"},
    {4, "/wheel_odom", "nav_msgs/msg/Odometry"},
    {5, "/wheel_velocity", "sensor_msgs/msg/JointState"},
    {6, "/wheel_odom_path", "nav_msgs/msg/Path"},
    {7, "/mpc/Ref_path", "nav_msgs/msg/Path"},
    {8, "/mpc/whole_body_base_path", "nav_msgs/msg/Path"},
    {9, "/mpc/cmd_path", "nav_msgs/msg/Path"},
    {10, "/mpc/Ref_velocity", "geometry_msgs/msg/PoseStamped"},
    {11, "/mpc/Real_velocity", "geometry_msgs/msg/PoseStamped"},
    {12, "/mpc_finish_sign", "std_msgs/msg/Int8"},
    {13, "/mpc/sequence", "sensor_msgs/msg/PointCloud2"},
};

}  // namespace

int main(int argc, char** argv) {
    const auto non_ros_args = rclcpp::remove_ros_arguments(argc, argv);
    if (non_ros_args.size() != 3) {
        std::cerr << "usage: mpc_offline_runner <input.mpcbin> <output.mpcbin> "
                     "--ros-args --params-file <controller.yaml> -p use_sim_time:=true\n";
        return 2;
    }
    traj_opt::ensure_linked();
    if (!MORPHILOG_INIT_NODE()) return 3;
    rclcpp::init(argc, argv);
    try {
        const auto archive = mpc_offline::load(non_ros_args[1]);
        if (archive.records.empty()) throw std::runtime_error("input archive is empty");
        mpc_offline::Writer writer(non_ros_args[2], kOutputTopics);
        auto harness = std::make_shared<HarnessNode>(writer, kOutputTopics);
        auto controller = std::make_shared<MpcController>(false);
        rclcpp::executors::SingleThreadedExecutor executor;
        executor.add_node(harness);
        executor.add_node(controller);

        std::unordered_map<uint16_t, mpc_offline::TopicInfo> topics;
        for (const auto& topic : archive.topics) topics.emplace(topic.id, topic);
        auto fsm = std::make_shared<morphi_msgs::msg::FsmState>();
        fsm->state_code = 3;
        fsm->state = "motion";
        controller->offlineFsmState(fsm);

        uint64_t next_solve = 0, next_publish = 0, next_odom = 0;
        const uint64_t end_time = archive.records.back().offset_ns + 1000000000ULL;
        size_t input_index = 0;
        while (input_index < archive.records.size() ||
               std::min({next_solve, next_publish, next_odom}) <= end_time) {
            const uint64_t next_input = input_index < archive.records.size()
                ? archive.records[input_index].offset_ns : UINT64_MAX;
            const uint64_t now = std::min({next_input, next_solve, next_publish, next_odom});
            if (now > end_time) break;
            harness->set_time(now);
            executor.spin_some();
            while (input_index < archive.records.size() &&
                   archive.records[input_index].offset_ns == now) {
                const auto& record = archive.records[input_index++];
                const auto& topic = topics.at(record.topic_id).name;
                if (topic == "/mpc_trajectory") controller->offlineWholeBodyTraj(deserialize<trajectory_msgs::msg::JointTrajectory>(record.payload));
                else if (topic == "/planner/traj_poly") controller->offlineDdrTraj(deserialize<morphi_msgs::msg::NavPolyTraj>(record.payload));
                else if (topic == "/controller_stop_request") controller->offlineStopRequest(deserialize<std_msgs::msg::Int8>(record.payload));
                else if (topic == "/body_state") controller->offlineBodyState(deserialize<sensor_msgs::msg::JointState>(record.payload));
                else if (topic == "/LIO/odom_vehicle") controller->offlineOdom(deserialize<nav_msgs::msg::Odometry>(record.payload));
                else if (topic == "/fsm_state") controller->offlineFsmState(deserialize<morphi_msgs::msg::FsmState>(record.payload));
                else if (topic == "/mpc_gripper_ctrl") controller->offlineGripperCtrl(deserialize<sensor_msgs::msg::JointState>(record.payload));
                else if (topic == "/auto/ik_joint_trajectory_cmd") controller->offlineWbIkOverride(deserialize<trajectory_msgs::msg::JointTrajectory>(record.payload));
                else if (topic == "/manual_ik_cmd") controller->offlineManualIk(deserialize<trajectory_msgs::msg::JointTrajectory>(record.payload));
                else if (topic == "/auto/ik_joint_trajectory/cmd") controller->offlineAutoIk(deserialize<trajectory_msgs::msg::JointTrajectory>(record.payload));
                else if (topic == "/manual_cmd_vel") controller->offlineManualCmdVel(deserialize<geometry_msgs::msg::Twist>(record.payload));
                else if (topic == "/model/cmd_vel_viservo") controller->offlineModelCmdVel(deserialize<geometry_msgs::msg::Twist>(record.payload));
                else if (topic == "/auto/cmd_vel_viservo") controller->offlineAutoCmdVel(deserialize<geometry_msgs::msg::Twist>(record.payload));
            }
            if (now == next_solve) { controller->offlineSolveStep(); next_solve += 10000000ULL; }
            if (now == next_publish) { controller->offlinePublishStep(); next_publish += 5000000ULL; }
            if (now == next_odom) { controller->offlineWheelOdomStep(0.01); next_odom += 10000000ULL; }
            executor.spin_some();
        }
    } catch (const std::exception& error) {
        std::cerr << "offline runner failed: " << error.what() << '\n';
        rclcpp::shutdown();
        morphilog::stop_logging();
        return 1;
    }
    rclcpp::shutdown();
    morphilog::stop_logging();
    return 0;
}
