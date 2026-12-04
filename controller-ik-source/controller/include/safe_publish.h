#ifndef MPC_CONTROLLER_SAFE_PUBLISH_H_
#define MPC_CONTROLLER_SAFE_PUBLISH_H_

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav_msgs/msg/path.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_msgs/msg/int8.hpp"

namespace safe_publish {

class FailureLogLimiter {
public:
    using Clock = std::chrono::steady_clock;

    bool shouldLog(const std::string& topic, Clock::time_point now) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto found = last_log_time_.find(topic);
        if (found != last_log_time_.end() &&
            now - found->second < std::chrono::seconds(1)) {
            return false;
        }
        last_log_time_[topic] = now;
        return true;
    }

private:
    std::mutex mutex_;
    std::unordered_map<std::string, Clock::time_point> last_log_time_;
};

inline FailureLogLimiter& failureLogLimiter() {
    static FailureLogLimiter limiter;
    return limiter;
}

inline double stampSec(const builtin_interfaces::msg::Time& stamp) {
    return static_cast<double>(stamp.sec) +
           static_cast<double>(stamp.nanosec) * 1e-9;
}

inline void appendScalar(std::ostringstream& stream,
                         const char* name,
                         double value) {
    stream << " " << name << "=" << value;
    if (!std::isfinite(value)) stream << "(nonfinite)";
}

inline void appendVectorStats(
    std::ostringstream& stream,
    const char* label,
    const std::vector<double>& values,
    const std::vector<std::string>* names = nullptr) {
    size_t finite_count = 0;
    size_t nan_count = 0;
    size_t inf_count = 0;
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();
    std::vector<std::string> first_bad;
    for (size_t index = 0; index < values.size(); ++index) {
        const double value = values[index];
        if (std::isfinite(value)) {
            ++finite_count;
            minimum = std::min(minimum, value);
            maximum = std::max(maximum, value);
        } else {
            std::isnan(value) ? ++nan_count : ++inf_count;
            if (first_bad.size() < 8) {
                first_bad.push_back(names && index < names->size()
                    ? (*names)[index] : std::to_string(index));
            }
        }
    }
    stream << " " << label << "_size=" << values.size()
           << " " << label << "_finite=" << finite_count
           << " " << label << "_nan=" << nan_count
           << " " << label << "_inf=" << inf_count;
    if (finite_count > 0) {
        stream << " " << label << "_min=" << minimum
               << " " << label << "_max=" << maximum;
    }
    if (!first_bad.empty()) {
        stream << " " << label << "_first_bad=[";
        for (size_t index = 0; index < first_bad.size(); ++index) {
            if (index) stream << ",";
            stream << first_bad[index];
        }
        stream << "]";
    }
}

inline std::string describePublishMessage(const sensor_msgs::msg::JointState& msg) {
    std::ostringstream stream;
    stream << "JointState stamp=" << stampSec(msg.header.stamp)
           << " frame='" << msg.header.frame_id << "' names=" << msg.name.size();
    appendVectorStats(stream, "position", msg.position, &msg.name);
    appendVectorStats(stream, "velocity", msg.velocity, &msg.name);
    appendVectorStats(stream, "effort", msg.effort, &msg.name);
    return stream.str();
}

inline std::string describePublishMessage(const geometry_msgs::msg::Twist& msg) {
    std::ostringstream stream;
    stream << "Twist";
    appendScalar(stream, "linear.x", msg.linear.x);
    appendScalar(stream, "linear.y", msg.linear.y);
    appendScalar(stream, "linear.z", msg.linear.z);
    appendScalar(stream, "angular.x", msg.angular.x);
    appendScalar(stream, "angular.y", msg.angular.y);
    appendScalar(stream, "angular.z", msg.angular.z);
    return stream.str();
}

inline std::string describePublishMessage(const geometry_msgs::msg::TwistStamped& msg) {
    std::ostringstream stream;
    stream << "TwistStamped stamp=" << stampSec(msg.header.stamp)
           << " frame='" << msg.header.frame_id << "' "
           << describePublishMessage(msg.twist);
    return stream.str();
}

inline std::string describePublishMessage(const geometry_msgs::msg::PoseStamped& msg) {
    std::ostringstream stream;
    stream << "PoseStamped stamp=" << stampSec(msg.header.stamp)
           << " frame='" << msg.header.frame_id << "'";
    appendScalar(stream, "pos.x", msg.pose.position.x);
    appendScalar(stream, "pos.y", msg.pose.position.y);
    appendScalar(stream, "pos.z", msg.pose.position.z);
    appendScalar(stream, "ori.x", msg.pose.orientation.x);
    appendScalar(stream, "ori.y", msg.pose.orientation.y);
    appendScalar(stream, "ori.z", msg.pose.orientation.z);
    appendScalar(stream, "ori.w", msg.pose.orientation.w);
    return stream.str();
}

inline std::string describePublishMessage(const nav_msgs::msg::Path& msg) {
    std::ostringstream stream;
    stream << "Path stamp=" << stampSec(msg.header.stamp)
           << " frame='" << msg.header.frame_id << "' poses=" << msg.poses.size();
    if (!msg.poses.empty()) {
        appendScalar(stream, "first.x", msg.poses.front().pose.position.x);
        appendScalar(stream, "first.y", msg.poses.front().pose.position.y);
        appendScalar(stream, "last.x", msg.poses.back().pose.position.x);
        appendScalar(stream, "last.y", msg.poses.back().pose.position.y);
    }
    return stream.str();
}

inline std::string describePublishMessage(const sensor_msgs::msg::PointCloud2& msg) {
    std::ostringstream stream;
    stream << "PointCloud2 stamp=" << stampSec(msg.header.stamp)
           << " frame='" << msg.header.frame_id << "' width=" << msg.width
           << " height=" << msg.height << " data_size=" << msg.data.size();
    return stream.str();
}

inline std::string describePublishMessage(const std_msgs::msg::Int8& msg) {
    return "Int8 data=" + std::to_string(static_cast<int>(msg.data));
}

template <typename MessageT>
std::string describePublishMessage(const MessageT&) {
    return "summary=unavailable";
}

template <typename MessageT>
void reportFailure(const MessageT& msg,
                   const rclcpp::Logger& logger,
                   const char* topic_label,
                   const char* exception,
                   const char* what = nullptr) noexcept {
    try {
        const std::string topic = topic_label ? topic_label : "";
        if (!failureLogLimiter().shouldLog(topic, FailureLogLimiter::Clock::now())) return;
        const std::string summary = describePublishMessage(msg);
        if (what) {
            RCLCPP_ERROR(logger,
                "[publish failure] topic=%s exception=%s what='%s' msg={%s}",
                topic.c_str(), exception, what, summary.c_str());
            std::fprintf(stderr,
                "[publish failure] topic=%s exception=%s what='%s' msg={%s}\n",
                topic.c_str(), exception, what, summary.c_str());
        } else {
            RCLCPP_ERROR(logger, "[publish failure] topic=%s exception=%s msg={%s}",
                topic.c_str(), exception, summary.c_str());
            std::fprintf(stderr, "[publish failure] topic=%s exception=%s msg={%s}\n",
                topic.c_str(), exception, summary.c_str());
        }
        std::fflush(stderr);
    } catch (...) {
        std::fprintf(stderr, "[publish failure] topic=%s exception=%s\n",
            topic_label ? topic_label : "", exception);
        std::fflush(stderr);
    }
}

template <typename PublisherSharedPtr, typename MessageT>
bool safePublish(const PublisherSharedPtr& publisher,
                 const MessageT& msg,
                 const rclcpp::Logger& logger,
                 const char* topic_label) noexcept {
    try {
        if (!publisher) {
            reportFailure(msg, logger, topic_label, "null_publisher");
            return false;
        }
        publisher->publish(msg);
        return true;
    } catch (const rclcpp::exceptions::RCLError& error) {
        reportFailure(msg, logger, topic_label, "RCLError", error.what());
    } catch (const std::exception& error) {
        reportFailure(msg, logger, topic_label, "std::exception", error.what());
    } catch (...) {
        reportFailure(msg, logger, topic_label, "unknown");
    }
    return false;
}

}  // namespace safe_publish

#endif  // MPC_CONTROLLER_SAFE_PUBLISH_H_
