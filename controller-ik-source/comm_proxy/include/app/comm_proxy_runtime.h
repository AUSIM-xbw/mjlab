#pragma once

#include "app/comm_proxy_node.h"
#include "data/config_loader.h"
#include "data/motor_cache.h"
#include "data/unified_motor_state.h"
#include "physical/spi_bus.h"
#include "physical/thread_spi_queue.h"
#include "adapter/parallel_mechanism_control_adapter.h"

#include <rclcpp/executors/single_threaded_executor.hpp>
#include <yaml-cpp/yaml.h>

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

class CommProxyRuntime
{
public:
    CommProxyRuntime(YAML::Node root_config, std::string config_source);
    ~CommProxyRuntime();

    void installSignalHandlers();

    bool initialize();
    bool start();
    void waitForShutdown();
    void requestStop();
    void stop();

private:
    static void handleSignal(int sig);

    void cleanupResources();
    bool configureDamiaoStartupModes();

    YAML::Node root_config_;
    std::string config_source_;
    CommProxyRuntimeConfig runtime_config_;
    ThreadSPIQueue spi_queue_{30};
    SPIBus spi_bus_;
    UnifiedMotorState motor_info_;
    std::unique_ptr<MotorCache> motor_cache_;
    std::vector<std::unique_ptr<ParallelMechanismControlAdapter>> parallel_adapters_;
    std::shared_ptr<CommProxyNode> node_;
    rclcpp::executors::SingleThreadedExecutor executor_;
    std::thread spi_thread_;
    std::thread ros_spin_thread_;
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> spi_running_{false};
    bool initialized_ = false;
    bool started_ = false;
    bool node_registered_ = false;
};
