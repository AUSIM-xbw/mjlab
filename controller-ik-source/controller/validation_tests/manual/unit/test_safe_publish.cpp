#include <chrono>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>
#include <rcutils/error_handling.h>

#include "safe_publish.h"

namespace {

enum class PublishBehavior { OK, RCL_ERROR, STD_ERROR, UNKNOWN_ERROR };

class FakePublisher {
public:
    explicit FakePublisher(PublishBehavior behavior) : behavior_(behavior) {}

    void publish(const sensor_msgs::msg::JointState&) {
        ++calls;
        if (behavior_ == PublishBehavior::RCL_ERROR) {
            RCUTILS_SET_ERROR_MSG("fake rcl publish error");
            rclcpp::exceptions::throw_from_rcl_error(RCL_RET_ERROR, "fake publish");
        }
        if (behavior_ == PublishBehavior::STD_ERROR) {
            throw std::runtime_error("fake std publish error");
        }
        if (behavior_ == PublishBehavior::UNKNOWN_ERROR) throw 7;
    }

    int calls = 0;

private:
    PublishBehavior behavior_;
};

sensor_msgs::msg::JointState messageWithNonfiniteValues() {
    sensor_msgs::msg::JointState message;
    message.name = {"finite", "nan", "inf"};
    message.position = {
        1.0, std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity()};
    return message;
}

TEST(SafePublish, DescribesSupportedMessagesAndNonfiniteValues) {
    const auto joint_summary = safe_publish::describePublishMessage(
        messageWithNonfiniteValues());
    EXPECT_NE(joint_summary.find("position_nan=1"), std::string::npos);
    EXPECT_NE(joint_summary.find("position_inf=1"), std::string::npos);
    EXPECT_NE(joint_summary.find("nan,inf"), std::string::npos);

    geometry_msgs::msg::Twist twist;
    twist.angular.z = 0.5;
    EXPECT_NE(safe_publish::describePublishMessage(twist).find("angular.z=0.5"),
              std::string::npos);

    nav_msgs::msg::Path path;
    path.poses.resize(2);
    EXPECT_NE(safe_publish::describePublishMessage(path).find("poses=2"),
              std::string::npos);
}

TEST(SafePublish, RateLimitIsIndependentPerTopic) {
    safe_publish::FailureLogLimiter limiter;
    const auto start = safe_publish::FailureLogLimiter::Clock::time_point{} +
        std::chrono::seconds(10);
    EXPECT_TRUE(limiter.shouldLog("/a", start));
    EXPECT_FALSE(limiter.shouldLog("/a", start + std::chrono::milliseconds(999)));
    EXPECT_TRUE(limiter.shouldLog("/b", start + std::chrono::milliseconds(999)));
    EXPECT_TRUE(limiter.shouldLog("/a", start + std::chrono::seconds(1)));
}

TEST(SafePublish, ReturnsFalseForNullPublisher) {
    std::shared_ptr<FakePublisher> publisher;
    EXPECT_FALSE(safe_publish::safePublish(
        publisher, messageWithNonfiniteValues(), rclcpp::get_logger("safe_publish_test"),
        "/test/null"));
}

TEST(SafePublish, ReturnsTrueAfterSuccessfulPublish) {
    auto publisher = std::make_shared<FakePublisher>(PublishBehavior::OK);
    EXPECT_TRUE(safe_publish::safePublish(
        publisher, messageWithNonfiniteValues(), rclcpp::get_logger("safe_publish_test"),
        "/test/ok"));
    EXPECT_EQ(publisher->calls, 1);
}

TEST(SafePublish, DoesNotLeakPublisherExceptions) {
    const auto message = messageWithNonfiniteValues();
    const auto logger = rclcpp::get_logger("safe_publish_test");
    for (const auto& item : {
             std::pair{PublishBehavior::RCL_ERROR, "/test/rcl"},
             std::pair{PublishBehavior::STD_ERROR, "/test/std"},
             std::pair{PublishBehavior::UNKNOWN_ERROR, "/test/unknown"}}) {
        auto publisher = std::make_shared<FakePublisher>(item.first);
        EXPECT_FALSE(safe_publish::safePublish(
            publisher, message, logger, item.second));
        EXPECT_EQ(publisher->calls, 1);
    }
}

TEST(SafePublish, ClosedRosContextCannotEscapePublishException) {
    auto context = std::make_shared<rclcpp::Context>();
    context->init(0, nullptr);
    rclcpp::NodeOptions options;
    options.context(context);
    auto node = std::make_shared<rclcpp::Node>("safe_publish_closed_context", options);
    auto publisher = node->create_publisher<sensor_msgs::msg::JointState>(
        "/test/safe_publish_closed_context", 1);
    context->shutdown("safe_publish test");

    EXPECT_NO_THROW((void)safe_publish::safePublish(
        publisher, messageWithNonfiniteValues(), node->get_logger(),
        "/test/closed_context"));
}

}  // namespace
