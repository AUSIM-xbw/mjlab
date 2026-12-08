#include "solver/analytic_ik/analytic_factory.h"
#include "runtime/application.h"
#include "runtime/pipeline_runner.h"
#include "runtime/startup/startup.h"
#include "runtime/cpu_affinity.h"
#include "runtime/loop_timing.h"
#include "runtime/solver_executor.h"
#include "common/config/analytic_ik_config.h"
#include "common/config/pipeline_config.h"
#include "solver/analytic_ik/analytic_types.h"
#include "solver/skeleton_wbc/skeleton_wbc_solver.h"
#include "runtime/wbc_runtime.h"
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string_view>
#include <thread>
#include <iostream>

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

namespace ik::runtime {
namespace {

bool isRk3588MZ2603()
{
    std::ifstream identity("/device_info/identity");
    std::string id;
    while (std::getline(identity, id) && id.rfind("HARDWARE_VERSION=MZ2603_", 0) != 0) {}
    if (id.rfind("HARDWARE_VERSION=MZ2603_", 0) != 0) return false;

    std::ifstream compatible("/sys/firmware/devicetree/base/compatible");
    if (!compatible.is_open()) compatible.open("/proc/device-tree/compatible");
    while (std::getline(compatible, id, '\0')) {
        if (id == "rockchip,rk3588" || id == "rockchip,rk3588s") return true;
    }
    std::ifstream soc_id("/sys/devices/soc0/soc_id");
    return (soc_id >> id) && (id == "RK3588" || id == "RK3588S");
}

struct PipelineConfig {
    YAML::Node config;
    ik::PipelineSelection selection;
};

PipelineConfig readPipelineConfig(const std::string& path, int argc, char** argv,
                                  const ApplicationOptions& application)
{
    const YAML::Node config = YAML::LoadFile(path);
    bool force_retarget = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--retarget") force_retarget = true;
    }
    return {config, ik::loadPipelineSelection(config, application.general_section, force_retarget)};
}

}  // namespace

int runApplication(int argc, char** argv, const ApplicationOptions& application) {
    const auto explicit_cfg_dir = resolveCfgDirFromArgs(argc, argv);
    const auto robot_model = explicit_cfg_dir.empty() ? resolveRobotModelFromEnv() : std::string{};
    const auto configDirectory = [&] {
        if (!explicit_cfg_dir.empty()) return explicit_cfg_dir;
        if (robot_model.empty()) return std::string{};
        const auto package_dir = ament_index_cpp::get_package_share_directory(application.package_name);
        return trimTrailingSlash(package_dir + "/config/" + robot_model);
    };
    std::optional<PipelineConfig> startup_config;
    std::string cfgDir;
    std::optional<int> solver_cpu;
    if (std::string_view(application.general_section) == "general_config" && isRk3588MZ2603()) {
        // Resolve the selected chain before ROS and Morphilog start threads.
        // Startup errors are reported below through the usual logging path.
        try {
            cfgDir = configDirectory();
            if (!cfgDir.empty()) {
                startup_config = readPipelineConfig(cfgDir + "/analytic_ik_service_node.yaml",
                                                    argc, argv, application);
                if (startup_config->selection.analytic && ik::analyticImplementation(startup_config->config) == "express") {
                    solver_cpu = 6;
                }
            }
        } catch (const std::exception&) {
            startup_config.reset();
        }
    }
    if (solver_cpu && !analytic_ik_service::pinCurrentThreadToCpuRange(
            analytic_ik_service::COMMUNICATION_CPU_FIRST, analytic_ik_service::COMMUNICATION_CPU_LAST)) {
        fprintf(stderr, "Failed to bind Express IK communications to CPUs 0-3\n");
        return 1;
    }

    const char* replay_log_config = std::getenv("MORPHILOG_CONFIG_PATH");
    const bool logging_initialized = replay_log_config
        ? morphilog::init(application.log_module, replay_log_config)
        : morphilog::init(application.log_module);
    if (!logging_initialized) {
        fprintf(stderr, "Failed to init morphilog for %s\n", application.log_module);
        return 1;
    }
    morphilog::install_ros2_logging_bridge();

    if (!solver_cpu && !analytic_ik_service::pinCurrentThreadToAnalyticCpus()) {
        LOG_ERROR("Error setting thread affinity to CPUs %d-%d",
                  analytic_ik_service::ANALYTIC_CPU_FIRST,
                  analytic_ik_service::ANALYTIC_CPU_LAST);
        morphilog::shutdown();
        return 0;
    }

    rclcpp::InitOptions ros_options;
    ros_options.auto_initialize_logging(!morphilog::robot_log_policy_enabled());
    rclcpp::init(argc, argv, ros_options);
    const char* robot_log_policy = std::getenv("MORPHILOG_ROBOT_LOG_POLICY");
    if (robot_log_policy && std::string(robot_log_policy) == "1") {
        morphilog::install_ros2_logging_bridge();
    }

    // 机型必须显式声明，刻意不提供默认值：酒店版（MZ2501，lift 腰）与物流版
    // （MZ2603，rotation 腰 + 肩部 15 度偏置）的腰部关节定义、连杆尺寸和关节限位
    // 完全不同，静默加载错型号会把错误的运动学直接发到实机上。宁可启动失败。
    if (cfgDir.empty()) cfgDir = configDirectory();
    if (!explicit_cfg_dir.empty()) {
        LOG_INFO("Config dir from command line: %s", cfgDir.c_str());
    } else {
        if (robot_model.empty()) {
            LOG_ERROR("Robot model is not specified. Set environment variable "
                      "MQ02_ROBOT_MODEL (MZ2501_V1.0 = hotel, MZ2603_V1.0 = logistics), "
                      "or pass '--cfg-dir <dir>' / 'cfg_dir:=<dir>'. "
                      "Refusing to guess a model.");
            rclcpp::shutdown();
            morphilog::shutdown();
            return 1;
        }
        LOG_INFO("Robot model from MQ02_ROBOT_MODEL: %s (cfg dir: %s)",
                 robot_model.c_str(), cfgDir.c_str());
    }
    const std::string configPath = cfgDir + "/analytic_ik_service_node.yaml";
    if (!fileExists(configPath)) {
        LOG_ERROR("Unified IK config does not exist or is not readable: %s", configPath.c_str());
        rclcpp::shutdown();
        morphilog::shutdown();
        return 1;
    }

    ik::PipelineSelection selection;
    YAML::Node whole_body_cfg;
    try {
        const auto config = startup_config ? *startup_config : readPipelineConfig(configPath, argc, argv, application);
        selection = config.selection;
        if (selection.jacobian) whole_body_cfg = config.config["whole_body"];
        LOG_INFO("Pipeline %s: analytic_ik=%d skeleton_wbc=%d jacobian_wbc=%d",
                 application.general_section, selection.analytic, selection.skeleton, selection.jacobian);
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to select pipelines from %s: %s", configPath.c_str(), e.what());
        rclcpp::shutdown();
        morphilog::shutdown();
        return 1;
    }
    if (selection.empty()) {
        LOG_INFO("Selected pipeline is disabled; exiting without creating transport or solvers");
        rclcpp::shutdown();
        morphilog::shutdown();
        return 0;
    }

    // Build the WBC node HERE, before anything else publishes, so a bad WBC config
    // or a missing URDF fails startup synchronously instead of surfacing from the
    // worker thread below. Spinning happens there, since the analytic path owns the
    // main thread.
    //
    // 新线程继承创建者的 CPU 掩码。WBC 构造时可能创建环境地图线程，
    // 因此构造和 executor 启动两处都排除解析路径的 CPU 4–7；构造结束
    // 恢复解析主线程。这里仅分离本进程的两条路径，不保证系统级独占核。
    std::shared_ptr<rclcpp::Node> whole_body_node;
    std::thread whole_body_thread;
    if (selection.jacobian) {
        if (!solver_cpu && !analytic_ik_service::allowCurrentThreadOnOtherCpus()) {
            LOG_WARN("Failed to exclude analytic CPUs from WBC construction");
        }
        try {
            whole_body_node = analytic_ik_service::CreateWholeBodyNode(
                whole_body_cfg, configPath);
        } catch (const std::exception& e) {
            LOG_ERROR("Failed to start whole_body mode: %s", e.what());
            rclcpp::shutdown();
            morphilog::shutdown();
            return 1;
        }
        if (!selection.hasPoseChain()) {
            // WBC-only startup does not construct or validate an analytic node.
            // Keep the WBC CPU mask through executor construction and execution.
            int status = 0;
            try {
                analytic_ik_service::SpinWholeBodyNode(whole_body_node);
            } catch (const std::exception& e) {
                LOG_ERROR("WBC executor failed: %s", e.what());
                status = 1;
            }
            rclcpp::shutdown();
            whole_body_node.reset();
            morphilog::shutdown();
            return status;
        }
        if (!solver_cpu && !analytic_ik_service::pinCurrentThreadToAnalyticCpus()) {
            LOG_WARN("Failed to restore main thread affinity to CPUs %d-%d",
                     analytic_ik_service::ANALYTIC_CPU_FIRST,
                     analytic_ik_service::ANALYTIC_CPU_LAST);
        }
    }
    // Joins on every exit path: each returns after rclcpp::shutdown(), which is
    // what makes the worker's executor.spin() return. Declared right after the
    // thread so it is destroyed last, after that shutdown.
    struct WholeBodyThreadJoiner {
        std::thread& thread;
        ~WholeBodyThreadJoiner() { if (thread.joinable()) thread.join(); }
    } whole_body_thread_joiner{whole_body_thread};

    YAML::Node unifiedConfig;
    MQ02GeneralConfig generalConfig;
    try {
        unifiedConfig = loadAnalyticIkConfig(configPath);
        const auto waistConfig = requireAnalyticIkConfigSection(
            unifiedConfig, "waist_shoulder", configPath);
        const bool rotationWaistConfig = waistConfig["waist_type"] &&
            waistConfig["waist_type"].as<std::string>() == "rotation";
        generalConfig = loadGeneralConfig(requireAnalyticIkConfigSection(
            unifiedConfig, application.general_section, configPath), rotationWaistConfig);
        // 防止无效配置造成除零、无限等待或永远无法满足的误差判据。
        (void)mainLoopPeriodFromRate(generalConfig.main_loop_rate_hz);
        for (const float value : {generalConfig.reset_default_duration_sec,
                                 generalConfig.reset_timeout_sec,
                                 generalConfig.reset_joint_tolerance_rad,
                                 generalConfig.reset_lift_tolerance_m}) {
            if (!std::isfinite(value) || value <= 0.0f) {
                throw std::runtime_error("Reset durations and tolerances must be finite and positive");
            }
        }
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to initialize IK configuration: %s", e.what());
        rclcpp::shutdown();
        morphilog::shutdown();
        return 1;
    }

    // Initialize the selected backend before transport construction. All model
    // validation and geometry stay behind init/step/reset; the wrapper receives
    // only an owned, immutable description for input/output conversion.
    SolverExecutor solver;
    ik::Preprocess::SolverRequirements input_requirements;
    std::shared_ptr<const ik::WaistIoDescription> waist_io;
    std::optional<analytic_ik_service::RetargetRuntimeConfig> retarget_config;
    try {
        ik::InitResult initialized;
        if (selection.skeleton) {
            retarget_config = analytic_ik_service::loadRetargetRuntimeConfig(unifiedConfig, cfgDir);
            auto options = std::make_shared<ik::SkeletonOptions>();
            options->config = unifiedConfig;
            options->solve_options = retarget_config->solve;
            options->mapping = retarget_config->mapping;
            options->reset_home = generalConfig.reset_home_waist_qpos;
            initialized = solver.init([] { return std::make_unique<ik::SkeletonWbcSolver>(); },
                                      {"skeleton", options}, std::nullopt);
        } else {
            auto options = std::make_shared<ik::AnalyticOptions>();
            options->config = unifiedConfig;
            options->general_section = application.general_section;
            initialized = solver.init([&] { return ik::makeAnalyticSolver(unifiedConfig); },
                                      {application.general_section, options}, solver_cpu);
        }
        if (initialized.status != ik::SolverStatus::Ready) throw std::runtime_error(initialized.message);
        if (solver_cpu) LOG_INFO("Express IK solving on CPU %d, communication on CPUs 0-3", *solver_cpu);
        input_requirements = initialized.capabilities.requirements;
        waist_io = std::dynamic_pointer_cast<const ik::WaistIoDescription>(initialized.model_description);
        if (!waist_io) throw std::runtime_error("Solver waist I/O description missing");
    } catch (const std::exception& error) {
        LOG_ERROR("Failed to initialize Solver: %s", error.what());
        rclcpp::shutdown();
        solver.stop();
        morphilog::shutdown();
        return 1;
    }

    // ========== 创建 MQ02_Ros 节点 ==========
    // 使用 shared_ptr 管理节点生命周期
    std::shared_ptr<MQ02_Ros> mq02_ros_node;
    HeadControlConfig headControlConfig;
    HeadFollowHandConfig headFollowHandConfig;
    try {
        mq02_ros_node = std::make_shared<MQ02_Ros>(
            generalConfig.node_name,
            *waist_io,
            unifiedConfig,
            generalConfig.target_pose_topics,
            generalConfig.target_gripper_topics,
            generalConfig.body_state_topic,
            generalConfig.ik_joint_cmd_topic,
            generalConfig.ik_joint_trajectory_cmd_topic,
            generalConfig.ik_result_topic,
            generalConfig.target_pose_z_offset,
            generalConfig.enable_model_input
        );
        mq02_ros_node->preprocess()->declareSolverRequirements(
            selection.skeleton ? "skeleton" : "analytic", input_requirements);
        // 开关来自本可执行程序选中的 general/auto 段；基准与限位由同一机型共享。
        // 初始化、reset 与正常 IK 均经过 wrapper，必须在首次发布前安装配置。
        headControlConfig = loadHeadControlConfig(unifiedConfig,
            generalConfig.enable_head_compensation || generalConfig.enable_head_follow_hand);
        headFollowHandConfig = loadHeadFollowHandConfig(
            unifiedConfig, generalConfig.enable_head_follow_hand);
        mq02_ros_node->configureHeadControl(generalConfig.enable_head_compensation,
            generalConfig.enable_head_follow_hand, headControlConfig, headFollowHandConfig,
            generalConfig.target_pose_resync_timeout_sec,
            generalConfig.target_pose_arms_in_arm_base_link);
        mq02_ros_node->configureTargetPoseResync(generalConfig.target_pose_resync_timeout_sec);
        if (!selection.skeleton && !mq02_ros_node->teacherMode())
            mq02_ros_node->configureTargetPoseJumpFilter(generalConfig.target_pose_max_position_jump_m,
                generalConfig.target_pose_max_orientation_jump_rad, generalConfig.target_pose_arms_in_arm_base_link);

    } catch (const std::exception& e) {
        LOG_ERROR("Failed to create IK node from %s: %s", configPath.c_str(), e.what());
        rclcpp::shutdown();
        solver.stop();
        morphilog::shutdown();
        return 1;
    }

    try {
        // Start the parallel chain only after both backends and transports validate.
        if (whole_body_node) {
            whole_body_thread = std::thread([whole_body_node]() {
                if (!analytic_ik_service::allowCurrentThreadOnOtherCpus()) {
                    LOG_WARN("Failed to exclude analytic CPUs from whole_body thread");
                }
                analytic_ik_service::SpinWholeBodyNode(whole_body_node);
            });
        }

        // Reference generation has its own main-loop branch. It needs no measured
        // body state, startup joint command, reset action or grip enable event.
        // The existing /target_pose branch below retains its feedback semantics.
        if (retarget_config) {
            const auto& config = *retarget_config;
            return runSkeleton(mq02_ros_node, solver, config);
        }
        return runAnalytic(mq02_ros_node, solver, generalConfig, headControlConfig, headFollowHandConfig,
                           application.general_section, solver_cpu.has_value());
    } catch (const std::exception& error) {
        LOG_ERROR("%s failed: %s", retarget_config ? "PICO retarget" : "Analytic IK", error.what());
        rclcpp::shutdown();
        solver.stop();
        morphilog::shutdown();
        return 1;
    }
}
}
