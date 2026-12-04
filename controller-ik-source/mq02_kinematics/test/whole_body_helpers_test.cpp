#include "transport/ros/environment/environment_map.hpp"
#include "transport/ros/environment/realtime_reference.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace embodied_robot_deploy;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template <typename Exception, typename Operation>
void requireThrows(Operation operation)
{
    try {
        operation();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("Expected contract exception");
}

void checkPartialReferenceUpdate()
{
    RealtimeReferenceCache cache;
    cache.joint_positions.resize(2);
    const RealtimeReferenceOptions options{"map", true, 1.0};
    const std::unordered_map<std::string, std::size_t> indices{{"arm", 0}, {"wrist", 1}};
    sensor_msgs::msg::JointState message;
    message.header.frame_id = "map";
    message.name = {"arm", "arm", "unknown", "wrist", "base_x", "base_y", "base_yaw"};
    message.position = {0.4, 0.8, 0.1, std::numeric_limits<double>::quiet_NaN(), 0.2, 0.3, 0.5};
    const rclcpp::Time received(12, 0, RCL_ROS_TIME);
    const auto result = ApplyRealtimeReferenceMessage(message, indices, options, received, cache);
    require(result.accepted && result.rejections.size() == 3, "Valid fields survive individual rejections");
    require(cache.joint_positions[0] == 0.4 && !cache.joint_positions[1], "Duplicate and NaN must not overwrite reference");
    require(cache.base_x == 0.2 && cache.base_y == 0.3 && cache.base_yaw == 0.5, "Map-frame base fields accepted");
    require(cache.has_valid_update && cache.last_valid_update == received, "Accepted update refreshes receive timestamp");
}

void checkReferenceFrameAndJump()
{
    RealtimeReferenceCache cache;
    cache.joint_positions.resize(1);
    cache.base_x = 0.0;
    cache.base_y = 0.0;
    const std::unordered_map<std::string, std::size_t> indices{{"arm", 0}};
    RealtimeReferenceOptions options{"map", true, 0.5};
    sensor_msgs::msg::JointState message;
    message.header.frame_id = "odom";
    message.name = {"base_x", "base_y", "base_yaw"};
    message.position = {2.0, 2.0, 0.4};
    const rclcpp::Time received(15, 0, RCL_ROS_TIME);
    auto result = ApplyRealtimeReferenceMessage(message, indices, options, received, cache);
    require(!result.accepted && !cache.has_valid_update, "Rejected frame cannot refresh reference");
    options.require_map_frame = false;
    result = ApplyRealtimeReferenceMessage(message, indices, options, received, cache);
    require(result.accepted && result.rejections.size() == 1, "XY jump leaves independently valid yaw");
    require(cache.base_x == 0.0 && cache.base_y == 0.0 && cache.base_yaw == 0.4, "Jump rejection preserves previous XY");
    message.name = {"arm"};
    message.position.clear();
    const auto before = cache.last_valid_update;
    result = ApplyRealtimeReferenceMessage(message, indices, options, rclcpp::Time(18, 0, RCL_ROS_TIME), cache);
    require(!result.accepted && result.rejections.size() == 1 && cache.last_valid_update == before,
            "Mismatched message leaves timestamp unchanged");
}

void checkVoxelBoundaries()
{
    using embodied_robot_ros::VoxelDownsampleXYZ;
    constexpr double kResolution = 0.5;
    Eigen::MatrixXd cloud(4, 3);
    cloud << -0.1, 0, 0, -0.4, 0, 0, 0.1, 0, 0, 0.3, 0, 0;
    const auto output = VoxelDownsampleXYZ(cloud, kResolution);
    require(output.rows() == 2 && output.cols() == 3, "Negative and positive voxels remain distinct");
    require(std::abs(output(0, 0) + 0.25) < 1e-12 && std::abs(output(1, 0) - 0.2) < 1e-12,
            "Voxel centroid retains all points");
    require(VoxelDownsampleXYZ(Eigen::MatrixXd(0, 3), kResolution).rows() == 0, "Empty voxel input is valid");
    requireThrows<std::invalid_argument>([&] { VoxelDownsampleXYZ(Eigen::MatrixXd(1, 2), kResolution); });
    for (double resolution : {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
        requireThrows<std::invalid_argument>([&] { VoxelDownsampleXYZ(cloud, resolution); });
    }
    cloud(0, 0) = std::numeric_limits<double>::quiet_NaN();
    requireThrows<std::invalid_argument>([&] { VoxelDownsampleXYZ(cloud, kResolution); });
    cloud(0, 0) = std::numeric_limits<double>::max();
    requireThrows<std::invalid_argument>([&] { VoxelDownsampleXYZ(cloud, kResolution); });
}

void checkMapLifecycleGuards()
{
    using embodied_robot_ros::EnvironmentMap;
    using embodied_robot_ros::LoadPCDXYZ;
    EnvironmentMap map;
    require(!map.GetSnapshot(), "Uninitialized map has no snapshot");
    requireThrows<std::invalid_argument>([&] { map.SubmitDynamicCloud(Eigen::MatrixXd(0, 3)); });
    requireThrows<std::logic_error>([&] { map.SubmitDynamicCloud(Eigen::MatrixXd::Zero(1, 3)); });
    requireThrows<std::invalid_argument>([&] { map.Initialize(Eigen::MatrixXd(0, 2)); });
    map.Initialize();
    requireThrows<std::logic_error>([&] { map.Initialize(); });
    requireThrows<std::invalid_argument>([] { LoadPCDXYZ(""); });
    requireThrows<std::invalid_argument>([] { LoadPCDXYZ("/path/that/does/not/exist/coverage36.pcd"); });
}
}  // namespace

int main()
{
    try {
        checkPartialReferenceUpdate();
        checkReferenceFrameAndJump();
        checkVoxelBoundaries();
        checkMapLifecycleGuards();
        std::cout << "Whole-body reference, voxel and lifecycle contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Whole-body helper contract: " << error.what() << '\n';
        return 1;
    }
}
