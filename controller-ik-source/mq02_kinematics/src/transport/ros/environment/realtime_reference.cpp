#include "transport/ros/environment/realtime_reference.hpp"
namespace embodied_robot_deploy {
RealtimeReferenceUpdateResult ApplyRealtimeReferenceMessage(
    const sensor_msgs::msg::JointState& message,
    const std::unordered_map<std::string, std::size_t>& indices,
    const RealtimeReferenceOptions& options, const rclcpp::Time& received,
    RealtimeReferenceCache& cache) {
    return ApplyRealtimeReferenceSample({message.name, message.position, message.header.frame_id},
        indices, options, received, cache);
}
}
