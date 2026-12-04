#include <cstdint>
#include <type_traits>

#include <gtest/gtest.h>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>

#include "morphi_msgs/msg/ddi_snapshot_trigger_msg.hpp"

namespace {

using Trigger = morphi_msgs::msg::DdiSnapshotTriggerMsg;

static_assert(
    std::is_same_v<Trigger::_trigger_id_type, std::int32_t>,
    "DdiSnapshotTriggerMsg.trigger_id must be int32");

TEST(DdiSnapshotTriggerSerialization, RoundTripsTrajectoryStaleEvent) {
    Trigger input;
    input.trigger_id = 55003;
    input.description =
        "node=mpc_node topic=/planner/traj_poly age_ms=4236.823 "
        "threshold_ms=300";
    input.trigger_timestamp_ms = 0;

    rclcpp::Serialization<Trigger> serialization;
    rclcpp::SerializedMessage serialized;
    ASSERT_NO_THROW(serialization.serialize_message(&input, &serialized));
    ASSERT_GT(serialized.size(), 0U);

    Trigger output;
    ASSERT_NO_THROW(serialization.deserialize_message(&serialized, &output));
    EXPECT_EQ(output.trigger_id, input.trigger_id);
    EXPECT_EQ(output.description, input.description);
    EXPECT_EQ(output.trigger_timestamp_ms, input.trigger_timestamp_ms);
}

}  // namespace
