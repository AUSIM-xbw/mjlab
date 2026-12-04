#include "runtime/startup/startup.h"
#include <rclcpp/serialization.hpp>
#include <rmw/rmw.h>
#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_storage/storage_filter.hpp>
#include <rosbag2_storage/storage_options.hpp>

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

namespace ik::runtime {
bool playInitialJointStatesFromRosbag(const MQ02GeneralConfig& generalConfig,
                                      MQ02_Ros& node,
                                      RosbagInitialPlaybackState& playback_state)
{
    if (generalConfig.rosbag_path.empty()) {
        LOG_ERROR("initial_from_rosbag is true but rosbag_path is empty");
        return false;
    }
    if (generalConfig.rosbag_topic.empty()) {
        LOG_ERROR("initial_from_rosbag is true but rosbag_topic is empty");
        return false;
    }

    try {
        rosbag2_storage::StorageOptions storage_options;
        storage_options.uri = generalConfig.rosbag_path;

        const char* serialization_format = rmw_get_serialization_format();
        rosbag2_cpp::ConverterOptions converter_options;
        converter_options.input_serialization_format = serialization_format;
        converter_options.output_serialization_format = serialization_format;

        rosbag2_cpp::Reader reader;
        reader.open(storage_options, converter_options);

        bool topic_found = false;
        std::string topic_type;
        for (const auto& topic : reader.get_all_topics_and_types()) {
            if (topic.name == generalConfig.rosbag_topic) {
                topic_found = true;
                topic_type = topic.type;
                break;
            }
        }

        if (!topic_found) {
            LOG_ERROR("rosbag topic '%s' not found in '%s'",
                         generalConfig.rosbag_topic.c_str(),
                         generalConfig.rosbag_path.c_str());
            return false;
        }
        if (topic_type != "sensor_msgs/msg/JointState") {
            LOG_ERROR("rosbag topic '%s' type must be sensor_msgs/msg/JointState, got '%s'",
                         generalConfig.rosbag_topic.c_str(),
                         topic_type.c_str());
            return false;
        }

        rosbag2_storage::StorageFilter filter;
        filter.topics.push_back(generalConfig.rosbag_topic);
        reader.set_filter(filter);

        int64_t previous_timestamp = 0;
        rclcpp::Serialization<sensor_msgs::msg::JointState> serializer;
        std::string rosbag_unpack_error;
        while (rclcpp::ok() && reader.has_next()) {
            const auto bag_message = reader.read_next();
            if (bag_message->topic_name != generalConfig.rosbag_topic) {
                continue;
            }

            const int64_t bag_message_timestamp = rosbagRecvTimestamp(*bag_message);
            const auto playback_delay = computeRosbagPlaybackDelay(
                previous_timestamp,
                bag_message_timestamp);
            if (playback_delay.count() > 0) {
                rclcpp::sleep_for(playback_delay);
            }

            previous_timestamp = bag_message_timestamp;

            sensor_msgs::msg::JointState joint_state;
            rclcpp::SerializedMessage serialized_msg(*bag_message->serialized_data);
            serializer.deserialize_message(&serialized_msg, &joint_state);

            std::string unpack_error;
            if (!recordRosbagInitialJointCommand(joint_state, playback_state, unpack_error)) {
                rosbag_unpack_error = unpack_error;
                break;
            }

            const RosbagInitialJointCommand& command = playback_state.last_command;
            node.publish_joint_cmd(
                command.waist_joint_cmd[0],
                command.waist_joint_cmd[1],
                command.waist_joint_cmd[2],
                command.left_joint_cmd,
                command.right_joint_cmd,
                command.left_gripper_cmd,
                command.right_gripper_cmd,
                true,
                true
            );
        }

        if (!rosbag_unpack_error.empty()) {
            LOG_ERROR("Invalid rosbag initial JointState on %s: %s",
                         generalConfig.rosbag_topic.c_str(),
                         rosbag_unpack_error.c_str());
            return false;
        }

        if (!rclcpp::ok()) {
            LOG_INFO("Shutdown before rosbag initialization playback completed");
            return false;
        }

        if (!playback_state.has_last_command) {
            LOG_ERROR("rosbag topic '%s' has no messages in '%s'",
                         generalConfig.rosbag_topic.c_str(),
                         generalConfig.rosbag_path.c_str());
            return false;
        }

        LOG_INFO("Played %zu JointState messages from rosbag '%s' topic '%s'",
                    playback_state.message_count,
                    generalConfig.rosbag_path.c_str(),
                    generalConfig.rosbag_topic.c_str());
        return true;
    } catch (const std::exception& e) {
        LOG_ERROR("failed to play rosbag initial JointState from '%s' topic '%s': %s",
                     generalConfig.rosbag_path.c_str(),
                     generalConfig.rosbag_topic.c_str(),
                     e.what());
    }

    return false;
}

// Forward declarations for action callbacks
}
