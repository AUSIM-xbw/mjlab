#define MORPHILOG_MODULE "comm_proxy_runtime"

#include "app/comm_proxy_runtime.h"

#include "data/motor_topology.h"
#include "data/urdf_joint_limits.h"
#include "physical/damiao_mode_config.h"

#include <morphilog.h>

#include <array>
#include <chrono>
#include <csignal>
#include <cstring>
#include <exception>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include <yaml-cpp/yaml.h>

namespace {

std::atomic<bool> g_signal_stop_requested{false};
std::atomic<int> g_signal_number{0};

constexpr auto kShutdownPollPeriod = std::chrono::milliseconds(100);

void configureCommunicationThread(const char* name)
{
    const pthread_t thread = pthread_self();
    const int name_error = pthread_setname_np(thread, name);
    if (name_error != 0) {
        LOG_WARN("Failed to name thread %s: %s", name, std::strerror(name_error));
    }

    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    for (int cpu = 4; cpu <= 7; ++cpu) {
        CPU_SET(cpu, &cpus);
    }
    const int affinity_error = pthread_setaffinity_np(thread, sizeof(cpus), &cpus);
    if (affinity_error != 0) {
        LOG_ERROR("Failed to bind %s to CPUs 4-7: %s",
                  name, std::strerror(affinity_error));
        return;
    }
    LOG_INFO("Thread %s bound to CPUs 4-7", name);
}

bool dataCollectionEnabled(
    const std::string& joint_name,
    const DataCollectionJointConfigSet& config)
{
    if (joint_name == "Waist1_Joint") return config.waist1.enabled;
    if (joint_name == "Waist2_Joint") return config.waist2.enabled;
    if (joint_name == "Waist3_Joint") return config.waist3.enabled;
    if (joint_name == "Head1_Joint") return config.head1.enabled;
    if (joint_name == "Head2_Joint") return config.head2.enabled;
    return false;
}
}  // namespace

CommProxyRuntime::CommProxyRuntime(YAML::Node root_config, std::string config_source)
    : root_config_(std::move(root_config)),
      config_source_(std::move(config_source))
{}

CommProxyRuntime::~CommProxyRuntime()
{
    stop();
}

void CommProxyRuntime::installSignalHandlers()
{
    g_signal_stop_requested.store(false);
    g_signal_number.store(0);
    std::signal(SIGINT, &CommProxyRuntime::handleSignal);
    std::signal(SIGTERM, &CommProxyRuntime::handleSignal);
}

bool CommProxyRuntime::initialize()
{
    if (initialized_) {
        return true;
    }

    if (!loadCommProxyRuntimeConfig(root_config_, config_source_, runtime_config_)) {
        return false;
    }

    YAML::Node resolved_config;
    try {
        resolved_config = withUrdfJointLimits(root_config_, runtime_config_.parallel_mechanisms);
    } catch (const std::exception& error) {
        LOG_ERROR("Failed to resolve URDF joint limits for %s: %s", config_source_.c_str(), error.what());
        return false;
    }

    if (!motor_info_.yaml_init(resolved_config, {"kt", "limit_l", "limit_r"}, config_source_)) {
        LOG_ERROR("Failed to load motor config");
        return false;
    }
    if (!validateDataCollectionMotorConfigs(motor_info_, runtime_config_.data_collection_joints)) {
        return false;
    }

    auto& topology = MotorTopology::instance();
    std::string topology_error;
    if (!topology.configureWaistJointOrder(
            runtime_config_.waist_joint_mapping.motor_order,
            motor_info_,
            &topology_error)) {
        LOG_ERROR("Failed to configure waist motor mapping: %s", topology_error.c_str());
        return false;
    }
    if (!topology.configureFromMotorState(motor_info_, &topology_error)) {
        LOG_ERROR("Failed to configure motor topology: %s", topology_error.c_str());
        return false;
    }

    motor_cache_ = std::make_unique<MotorCache>(topology, motor_info_);
    parallel_adapters_.clear();
    std::vector<ParallelMechanismControlAdapter*> parallel_adapters;
    try {
        const YAML::Node comm_proxy = resolved_config["comm_proxy"]["ros__parameters"]["comm_proxy"];
        std::unordered_set<std::string> mechanism_names;
        std::unordered_set<std::string> structural_names;
        std::unordered_set<std::string> actuator_names;
        for (const auto& config : runtime_config_.parallel_mechanisms) {
            if (!mechanism_names.insert(config.name).second) {
                throw std::invalid_argument("duplicate parallel mechanism name: " + config.name);
            }
            const YAML::Node geometry =
                comm_proxy["parallel_mechanisms"][config.name]["geometry"];
            if (!geometry || !geometry.IsMap()) {
                throw std::invalid_argument("missing geometry for parallel mechanism: " + config.name);
            }
            auto instance = std::make_unique<ParallelMechanismControlAdapter>(
                config, geometry, topology, motor_info_);
            for (std::size_t i = 0; i < 2; ++i) {
                if (!config.waist_role) {
                    const auto& structural_name = config.structural_joints[i];
                    if (structural_name == "yaw" || structural_name == "pitch" ||
                        structural_name == "roll") {
                        throw std::invalid_argument(
                            "parallel structural joint uses a reserved waist alias: " +
                            structural_name);
                    }
                    if (dataCollectionEnabled(
                            config.actuator_joints[i], runtime_config_.data_collection_joints)) {
                        throw std::invalid_argument(
                            "parallel actuator needs data collection disabled: " +
                            config.actuator_joints[i]);
                    }
                }
                if (!structural_names.insert(config.structural_joints[i]).second ||
                    !actuator_names.insert(config.actuator_joints[i]).second) {
                    throw std::invalid_argument("parallel mechanisms must use distinct structural and actuator joints");
                }
                const auto physical = topology.findByJointName(config.structural_joints[i]);
                if (physical.has_value() &&
                    (physical->group != instance->group() ||
                     physical->motor_index != instance->slots()[i])) {
                    throw std::invalid_argument(
                        "structural joint collides with another actuator: " + config.structural_joints[i]);
                }
            }
            parallel_adapters.push_back(instance.get());
            parallel_adapters_.push_back(std::move(instance));
        }
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to initialize parallel mechanism: %s", e.what());
        parallel_adapters_.clear();
        motor_cache_.reset();
        return false;
    }

    if (!spi_bus_.init(runtime_config_.spi_device_path)) {
        LOG_ERROR("SPI init failed");
        motor_cache_.reset();
        return false;
    }

    if (!configureDamiaoStartupModes()) {
        cleanupResources();
        return false;
    }

    try {
        node_ = std::make_shared<CommProxyNode>(
            spi_queue_,
            motor_info_,
            *motor_cache_,
            std::chrono::milliseconds(runtime_config_.body_err_bad_sof_timeout_ms),
            runtime_config_.data_collection_joints,
            runtime_config_.position_limit_prediction,
            runtime_config_.gripper_command,
            runtime_config_.startup_motor_debug_group,
            runtime_config_.waist_joint_mapping,
            parallel_adapters,
            runtime_config_.motor_operation,
            runtime_config_.state_rate_hz);
        executor_.add_node(node_);
        node_registered_ = true;
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to initialize comm_proxy runtime: %s", e.what());
        cleanupResources();
        return false;
    }

    stop_requested_.store(false);
    spi_running_.store(false);
    initialized_ = true;
    return true;
}

bool CommProxyRuntime::configureDamiaoStartupModes()
{
    DamiaoModeConfigPayload config = {};
    std::string error;
    if (!buildDamiaoModeConfigPayload(
            MotorTopology::instance(), motor_info_, config, &error)) {
        LOG_ERROR("Failed to build DaMiao startup mode config: %s", error.c_str());
        return false;
    }

    if (config.count == 0U) {
        LOG_INFO("No DaMiao motors configured; skip startup mode sync");
        return true;
    }

    for (uint8_t index = 0U; index < config.count; ++index) {
        const DamiaoModeConfigEntry& entry = config.entries[index];
        LOG_INFO("DaMiao startup mode: can=%u motor=%u mode=%u",
                 static_cast<unsigned int>(entry.can_id),
                 static_cast<unsigned int>(entry.motor_id),
                 static_cast<unsigned int>(entry.mode_id));
    }

    const SPIFrameStatus status = spi_bus_.configureDamiaoModes(config, 10U);
    if (status != SPIFrameStatus::Ok) {
        LOG_ERROR("Failed to synchronize DaMiao startup modes: status=%s",
                  spiFrameStatusName(status));
        return false;
    }

    LOG_INFO("DaMiao startup modes accepted by MCU: count=%u",
             static_cast<unsigned int>(config.count));
    return true;
}

bool CommProxyRuntime::start()
{
    if (!initialized_) {
        LOG_ERROR("CommProxyRuntime must be initialized before start");
        return false;
    }
    if (started_) {
        return true;
    }

    try {
        stop_requested_.store(false);
        spi_running_.store(true);
        ros_spin_thread_ = std::thread([this]() {
            configureCommunicationThread("comm_ros");
            executor_.spin();
        });
        // cancel() only interrupts an active spin. Make an immediate stop()
        // after start() safe, including while thread affinity is configured.
        while (rclcpp::ok() && !executor_.is_spinning()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        spi_thread_ = std::thread([this]() {
            configureCommunicationThread("comm_spi");
            node_->runSpiLoop(spi_bus_, spi_running_);
        });
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to start comm_proxy runtime threads: %s", e.what());
        requestStop();
        spi_running_.store(false);
        spi_queue_.stop();
        executor_.cancel();
        if (ros_spin_thread_.joinable()) {
            ros_spin_thread_.join();
        }
        if (spi_thread_.joinable()) {
            spi_thread_.join();
        }
        return false;
    }

    started_ = true;
    return true;
}

void CommProxyRuntime::waitForShutdown()
{
    while (!stop_requested_.load()) {
        if (g_signal_stop_requested.load()) {
            const int signal_number = g_signal_number.load();
            LOG_WARN("Received signal %d, stopping...", signal_number);
            requestStop();
            break;
        }

        if (!rclcpp::ok()) {
            requestStop();
            break;
        }

        std::this_thread::sleep_for(kShutdownPollPeriod);
    }
}

void CommProxyRuntime::requestStop()
{
    stop_requested_.store(true);
}

void CommProxyRuntime::stop()
{
    requestStop();

    if (started_) {
        spi_running_.store(false);
        spi_queue_.stop();
        executor_.cancel();

        if (ros_spin_thread_.joinable()) {
            ros_spin_thread_.join();
        }
        if (spi_thread_.joinable()) {
            spi_thread_.join();
        }

        started_ = false;
    }

    cleanupResources();

    if (rclcpp::ok()) {
        rclcpp::shutdown();
    }
}

void CommProxyRuntime::handleSignal(int sig)
{
    g_signal_number.store(sig);
    g_signal_stop_requested.store(true);
}

void CommProxyRuntime::cleanupResources()
{
    if (node_registered_ && node_) {
        executor_.remove_node(node_);
        node_registered_ = false;
    }

    node_.reset();
    spi_bus_.close();
    motor_cache_.reset();
    parallel_adapters_.clear();
    initialized_ = false;
}
