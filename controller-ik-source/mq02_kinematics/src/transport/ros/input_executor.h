#pragma once

#include <atomic>
#include <functional>
#include <thread>
#include <rclcpp/rclcpp.hpp>

namespace analytic_ik_service {

// Own only the input group. Construct before the main executor adds the node,
// so the default group (including reset action) remains on the calling thread.
class InputExecutor {
public:
    InputExecutor(rclcpp::Node& node, const rclcpp::CallbackGroup::SharedPtr& group,
                  std::function<void()> initialize = {})
    {
        executor_.add_callback_group(group, node.get_node_base_interface());
        thread_ = std::thread([this, initialize, logger = node.get_logger()] {
            try {
                if (initialize) initialize();
                executor_.spin();
            } catch (const std::exception& error) {
                RCLCPP_ERROR(logger, "Input executor failed: %s", error.what());
                rclcpp::shutdown();
            }
            finished_.store(true);
        });
        // Prevent cancel-before-spin from being lost during an early return.
        while (!executor_.is_spinning() && !finished_.load()) std::this_thread::yield();
    }

    ~InputExecutor() { stop(); }
    void stop()
    {
        executor_.cancel();
        if (thread_.joinable()) thread_.join();
    }
    InputExecutor(const InputExecutor&) = delete;
    InputExecutor& operator=(const InputExecutor&) = delete;

private:
    rclcpp::executors::SingleThreadedExecutor executor_;
    std::atomic<bool> finished_{false};
    std::thread thread_;
};

}  // namespace analytic_ik_service
