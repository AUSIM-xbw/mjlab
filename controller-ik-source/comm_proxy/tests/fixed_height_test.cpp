#include "app/comm_proxy_node.h"

#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
constexpr float kActualHeight = 0.2989645f;
constexpr float kTargetHeight = 0.16f;
constexpr std::array<const char*, 5> kCollectedJoints{
    "Waist1_Joint", "Waist2_Joint", "Waist3_Joint", "Head1_Joint", "Head2_Joint"};
constexpr std::array<float, 5> kCollectionPositions{kTargetHeight, -0.31f, 0.02f, -0.23f, 0.01f};
SPIReplyMessage fake_reply{};

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

MotorFeedback* feedbackMotors(PhysicalGroup group)
{
    switch (group) {
    case PhysicalGroup::LeftArm: return fake_reply.motor_left.motors;
    case PhysicalGroup::RightArm: return fake_reply.motor_right.motors;
    case PhysicalGroup::Waist: return fake_reply.motor_waist.motors;
    case PhysicalGroup::Head: return fake_reply.motor_head.motors;
    case PhysicalGroup::Chassis: return fake_reply.motor_chassis.motors;
    }
    throw std::runtime_error("unknown group");
}

void commandTest(const MotorTopology& topology, UnifiedMotorState& info,
                 const CommProxyRuntimeConfig& runtime)
{
    MotorCache feedback(topology, info);
    CommandCache cache(topology, runtime.data_collection_joints,
                       runtime.position_limit_prediction, runtime.gripper_command);
    cache.initializeDefaults(info);
    SpiFrameBuilder builder(topology, cache, feedback, std::vector<ParallelMechanismControlAdapter*>{});
    const auto slot = topology.findByJointName("Waist1_Joint").value();
    auto now = std::chrono::steady_clock::now();
    const auto frameAt = [&](float height) {
        now += std::chrono::milliseconds(20);
        MotorFeedbackSample sample;
        sample.pos = height;
        feedback.updateMotorState(topology.canId(slot.group),
                                  topology.protocolMotorId(slot.group, slot.motor_index), sample, now);
        return builder.build(0, now).motor_waist.motors[slot.motor_index];
    };
    auto command = frameAt(kActualHeight);
    std::cout << "height=" << kActualHeight << " target=" << kTargetHeight
              << " SPI mode=" << int(command.mode_id) << " velocity=" << command.vel << '\n';
    require(command.mode_id == static_cast<uint8_t>(ControlMode::VEL),
            "fixed height must retain velocity control, not force position mode");
    require(std::abs(command.vel - 0.01f * (kTargetHeight - kActualHeight)) < 1e-7f,
            "height above target must command a downward velocity, even above upper limit");
    require(frameAt(0.10f).vel > 0.0f, "height below target must command upward velocity");
    require(frameAt(kTargetHeight).vel == 0.0f, "at target must command zero velocity");
    require(std::abs(frameAt(12.0f).vel + 0.1f) < 1e-7f,
            "large downward correction must respect speed limit");
    require(std::abs(frameAt(-12.0f).vel - 0.1f) < 1e-7f,
            "large upward correction must respect speed limit");
    cache.applyBodyCommand(slot, 0.28f, 0.08f, 0.0f);
    require(frameAt(kTargetHeight).vel == 0.0f, "body command must not override fixed target/feedforward");
    require(frameAt(std::numeric_limits<float>::quiet_NaN()).vel == 0.0f,
            "invalid height must command zero velocity");
    cache.holdBodyCommand(slot);
    require(frameAt(kActualHeight).vel == 0.0f, "explicit hold must override fixed target");
    cache.applyBodyCommand(slot, 0.28f, 0.08f, 0.0f);
    cache.setTimeoutStopMode(true);
    require(frameAt(kActualHeight).vel == 0.0f, "watchdog stop must override fixed target");
    cache.setQueryOnlyMode(true);
    require(frameAt(kActualHeight).mode_id == static_cast<uint8_t>(ControlMode::QUERY),
            "query-only must override fixed target");
    std::cout << "fixed height command checks passed\n";
}

void feedbackTest(const MotorTopology& topology, UnifiedMotorState& info,
                  const CommProxyRuntimeConfig& runtime, bool offline, bool waist1_enabled)
{
    for (const auto group : topology.statePublishOrder()) {
        for (int i = 0; i < topology.motorCount(group); ++i) {
            auto& sample = feedbackMotors(group)[i];
            sample.motor_id = topology.protocolMotorId(group, i);
            sample.temp = 25.0f;
        }
    }
    const auto slot = topology.findByJointName("Waist1_Joint").value();
    feedbackMotors(slot.group)[slot.motor_index].pos = kActualHeight;
    if (offline) {
        for (const auto* name : kCollectedJoints) {
            const auto collected_slot = topology.findByJointName(name).value();
            feedbackMotors(collected_slot.group)[collected_slot.motor_index].errcode = 0xFF;
        }
    }
    ThreadSPIQueue queue;
    MotorCache feedback(topology, info);
    auto node = std::make_shared<CommProxyNode>(queue, info, feedback,
        std::chrono::milliseconds(200), runtime.data_collection_joints,
        runtime.position_limit_prediction, runtime.gripper_command, "none",
        runtime.waist_joint_mapping, std::vector<ParallelMechanismControlAdapter*>{});
    auto observer = std::make_shared<rclcpp::Node>("fixed_height_observer");
    sensor_msgs::msg::JointState::ConstSharedPtr published;
    morphi_msgs::msg::MotorInfoArray::ConstSharedPtr motor_info;
    auto sub = observer->create_subscription<sensor_msgs::msg::JointState>(
        "/body_state", rclcpp::SensorDataQoS(),
        [&](sensor_msgs::msg::JointState::ConstSharedPtr msg) {
            published = msg;
        });
    auto info_sub = observer->create_subscription<morphi_msgs::msg::MotorInfoArray>(
        "/motor_info", rclcpp::SensorDataQoS(),
        [&](morphi_msgs::msg::MotorInfoArray::ConstSharedPtr msg) { motor_info = msg; });
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    executor.add_node(observer);
    SPIBus bus;
    std::atomic<bool> running{true};
    std::thread worker([&] { node->runSpiLoop(bus, running); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        executor.spin_some();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    running.store(false);
    queue.stop();
    worker.join();
    require(published != nullptr, "no body_state received");
    require(motor_info != nullptr, "no motor_info received");
    for (size_t joint = 0; joint < kCollectedJoints.size(); ++joint) {
        const auto it = std::find(published->name.begin(), published->name.end(), kCollectedJoints[joint]);
        require(it != published->name.end(), "collected joint missing from body_state");
        const auto index = std::distance(published->name.begin(), it);
        const double position = published->position.at(index);
        std::cout << kCollectedJoints[joint] << " offline=" << offline
                  << " /body_state=" << position << '\n';
        if (joint == 0 && !waist1_enabled) {
            require(offline ? std::isnan(position) : std::abs(position - kActualHeight) < 1e-6,
                    "collect=n must preserve real feedback or NaN");
        } else {
            require(std::isfinite(position) &&
                    std::abs(position - kCollectionPositions[joint]) < 1e-6,
                    "collect=y must publish the configured position even on invalid feedback");
            require(published->velocity.at(index) == 0.0 && published->effort.at(index) == 0.0,
                    "collected velocity and effort must be zero");
        }
        const auto info_it = std::find(motor_info->name.begin(), motor_info->name.end(), kCollectedJoints[joint]);
        require(info_it != motor_info->name.end(), "collected joint missing from motor_info");
        const auto info_index = std::distance(motor_info->name.begin(), info_it);
        require(motor_info->error_msg.at(info_index) ==
                    (offline ? "invalid_or_timeout_state" : "no_fault"),
                "collection must not hide real motor faults");
    }
}
} // namespace

// Substitute only the hardware boundary; exercise the real cache, frame builder,
// feedback processor, node publisher, and ROS subscriber.
SPIFrameStatus SPIBus::syncSpiFrame(const SPIMessage&, SPIReplyMessage& reply, uint32_t)
{
    reply = fake_reply;
    return SPIFrameStatus::Ok;
}
SPIFrameStatus SPIBus::configureDamiaoModes(const DamiaoModeConfigPayload&, uint32_t) { return SPIFrameStatus::Ok; }
void SPIBus::discardPendingReplyTracking() {}
const char* spiFrameStatusName(SPIFrameStatus) { return "fake_ok"; }

int main(int argc, char** argv)
{
    try {
        require(argc == 3, "expected YAML path and test scenario");
        const std::string scenario = argv[2];
        const bool offline = scenario.find("offline") != std::string::npos;
        const bool waist1_enabled = scenario.find("disabled") == std::string::npos;
        auto root = YAML::LoadFile(argv[1]);
        auto collection = root["comm_proxy"]["ros__parameters"]["comm_proxy"];
        collection["waist1_collect"] = "y";
        collection["waist1"] = kTargetHeight;
        if (scenario != "command") {
            constexpr std::array<const char*, 5> keys{"waist1", "waist2", "waist3", "head1", "head2"};
            for (size_t i = 0; i < keys.size(); ++i) {
                collection[std::string(keys[i]) + "_collect"] = i == 0 && !waist1_enabled ? "n" : "y";
                collection[keys[i]] = kCollectionPositions[i];
            }
        }
        CommProxyRuntimeConfig runtime;
        require(loadCommProxyRuntimeConfig(root, "test", runtime), "runtime config failed");
        UnifiedMotorState info;
        require(info.yaml_init(root, {"kt", "limit_l", "limit_r"}, "test"), "motor config failed");
        auto& topology = MotorTopology::instance();
        std::string error;
        require(topology.configureWaistJointOrder(runtime.waist_joint_mapping.motor_order, info, &error) &&
                topology.configureFromMotorState(info, &error), "topology failed");
        if (scenario == "command") {
            commandTest(topology, info, runtime);
        } else {
            rclcpp::init(0, nullptr);
            feedbackTest(topology, info, runtime, offline, waist1_enabled);
            rclcpp::shutdown();
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "fixed height test failed: " << error.what() << '\n';
        if (rclcpp::ok()) rclcpp::shutdown();
        return 1;
    }
}
