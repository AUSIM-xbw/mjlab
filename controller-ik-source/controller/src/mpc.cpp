#include "mpc.h"
#include "force_control/brake_diagnostics.hpp"
#include "force_control/config.hpp"
#include "safe_publish.h"
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <stdexcept>
#include <system_error>
#include <unordered_set>
#include <utility>

bool mpc_controller::isRk3588() {
    static const bool is_rk3588 = [] {
        // Device tree compatible strings are separated by NUL bytes.
        std::ifstream compatibles("/sys/firmware/devicetree/base/compatible");
        if (!compatibles.is_open()) compatibles.open("/proc/device-tree/compatible");
        std::string id;
        while (std::getline(compatibles, id, '\0')) {
            if (id == "rockchip,rk3588" || id == "rockchip,rk3588s") return true;
        }
        std::ifstream soc_id("/sys/devices/soc0/soc_id");
        return (soc_id >> id) && (id == "RK3588" || id == "RK3588S");
    }();
    return is_rk3588;
}

class MpcController::BrakeLogWriter {
public:
    explicit BrakeLogWriter(rclcpp::Logger logger) : logger_(std::move(logger)) {
        if (sem_init(&ready_, 0, 0) != 0) {
            throw std::system_error(errno, std::generic_category(), "sem_init");
        }
        try {
            thread_ = std::thread(&BrakeLogWriter::run, this);
        } catch (...) {
            sem_destroy(&ready_);
            throw;
        }
    }

    ~BrakeLogWriter() {
        // The publish thread has joined. This extra wake allows the writer to
        // exit after it drains all accepted batches.
        sem_post(&ready_);
        thread_.join();
        sem_destroy(&ready_);
    }

    // Single producer: transfer an owning batch without waiting for the writer.
    void enqueue(std::vector<force_control::BrakeLogEvent>&& events) {
        if (events.empty()) return;
        const auto write = write_.load(std::memory_order_relaxed);
        const auto next = (write + 1) % batches_.size();
        if (next == read_.load(std::memory_order_acquire)) {
            dropped_events_.fetch_add(events.size(), std::memory_order_relaxed);
            return;
        }
        batches_[write].swap(events);
        write_.store(next, std::memory_order_release);
        sem_post(&ready_);
    }

private:
    void reportDroppedEvents() {
        const auto count = dropped_events_.exchange(0, std::memory_order_relaxed);
        if (count) {
            RCLCPP_WARN(logger_, "[shared_brake_queue] dropped_events=%zu", count);
        }
    }

    void run() {
        pthread_setname_np(pthread_self(), "mpc-brake-log");
        if (mpc_controller::isRk3588()) {
            cpu_set_t cores;
            CPU_ZERO(&cores);
            for (int cpu = 0; cpu <= 3; ++cpu) CPU_SET(cpu, &cores);
            const int error = pthread_setaffinity_np(pthread_self(), sizeof(cores), &cores);
            if (error != 0) {
                RCLCPP_WARN(logger_, "[shared_brake_queue] cannot bind to RK3588 CPUs 0-3: %s",
                    std::strerror(error));
            }
        }

        auto next_drop_report = std::chrono::steady_clock::now();
        for (;;) {
            int status;
            do {
                status = sem_wait(&ready_);
            } while (status != 0 && errno == EINTR);
            if (status != 0) {
                const int error = errno;
                RCLCPP_WARN(logger_, "[shared_brake_queue] sem_wait failed: %s",
                    std::strerror(error));
                break;
            }
            const auto read = read_.load(std::memory_order_relaxed);
            if (read == write_.load(std::memory_order_acquire)) break;

            std::vector<force_control::BrakeLogEvent> events;
            events.swap(batches_[read]);
            const auto next = (read + 1) % batches_.size();
            read_.store(next, std::memory_order_release);
            for (const auto& event : events) {
                const auto line = force_control::formatBrakeLogEvent(event);
                if (std::strcmp(event.event, "end") == 0) {
                    RCLCPP_INFO(logger_, "%s", line.c_str());
                } else {
                    RCLCPP_WARN(logger_, "%s", line.c_str());
                }
            }
            const auto now = std::chrono::steady_clock::now();
            if (now >= next_drop_report || next == write_.load(std::memory_order_acquire)) {
                reportDroppedEvents();
                next_drop_report = now + std::chrono::seconds(1);
            }
        }
        reportDroppedEvents();
    }

    rclcpp::Logger logger_;
    std::array<std::vector<force_control::BrakeLogEvent>, 33> batches_;  // 32 queued batches
    std::atomic<std::size_t> write_{0};
    std::atomic<std::size_t> read_{0};
    std::atomic<std::size_t> dropped_events_{0};
    sem_t ready_;
    std::thread thread_;
};

MpcController::MpcController() : Node("mpc_node") {
    ControllerParameterLoader parameter_loader(*this);
    declareParameters();
    this->get_parameter("force_mode", force_mode_);
    this->get_parameter("forcectrl_processor.enabled", forcectrl_processor_enabled_);
    const auto distillation_mode = get_parameter("distillation.mode").as_string();
    if (distillation_mode == "teacher") distillation_mode_ = DistillationMode::Teacher;
    else if (distillation_mode == "policy") distillation_mode_ = DistillationMode::Policy;
    else if (distillation_mode != "off")
        throw std::invalid_argument("distillation.mode must be off, teacher or policy");
    this->get_parameter("waist_velocity_reduction_enabled", waist_velocity_reduction_enabled_);
    RCLCPP_INFO(get_logger(),
        "[body_state] waist_velocity_reduction_enabled=%s (Waist2/3 feedback velocity scale=%.8f)",
        waist_velocity_reduction_enabled_ ? "true" : "false",
        waist_velocity_reduction_enabled_ ? 1.0 / 101.0 : 1.0);
    if (force_mode_) {
        const double dt2 = force_control::ForceConfigLoader::loadControlPeriod(
            *this, "viservo.force_control");
        if (!std::isfinite(dt2) || dt2 < 1e-6 || dt2 > 10.0)
            throw std::invalid_argument("force timing.control_period_sec must be in [1e-6, 10] seconds");
        this->set_parameter(rclcpp::Parameter("publish_rate", 1.0 / dt2));
    }
    loadGripperCommandParams();

    DdrParams ddr_params = loadDdrParams();
    WbParams wb_params = loadWbParams();
    wb_relative_frame_.configure(wb_params.relative_mode_enabled);
    coordinator_.setWbRelativeFrame(&wb_relative_frame_);
    command_pipeline_.configure(
        upper_body_velocity_deadzone_, gripper_mapping_enabled_,
        gripper_input_min_, gripper_input_max_, gripper_output_min_, gripper_output_max_,
        &gripper_command_velocity_, &gripper_command_effort_);
    ModelXSteerConfig model_x_config;
    this->get_parameter("model_x_steer.enabled", model_x_config.enabled);
    model_x_config.chassis_length = chassis_dz_ik_.length;
    model_x_config.chassis_width = chassis_dz_ik_.width;
    command_pipeline_.configureModelXSteer(model_x_config);

    const ControllerDdiParams ddi_params = parameter_loader.loadDdi();
    ddi_traj_stale_enabled_ = ddi_params.traj_stale_enabled;
    ddi_traj_stale_threshold_ms_ = ddi_params.traj_stale_threshold_ms;
    ddr_trajectory_age_monitor_.configure(
        ddi_params.traj_stale_threshold_ms,
        std::chrono::seconds(ddi_params.traj_stale_report_interval_sec));

    const ControllerTopicParams topic_params = parameter_loader.loadTopics();
    applyTopicParameters(topic_params);
    const double model_timeout = get_parameter("model_chassis.cmd_timeout_sec").as_double();
    if (!std::isfinite(model_timeout) || model_timeout < 1e-6 || model_timeout > 60.0)
        throw std::invalid_argument("model_chassis.cmd_timeout_sec must be in [1e-6, 60] seconds");
    model_chassis_timeout_ns_ = static_cast<int64_t>(std::llround(model_timeout * 1e9));
    // 与 VISERVO 一致：负值按 0 处理；阈值仅启动时读取。
    model_chassis_linear_deadband_ = std::max(0.0,
        get_parameter("model_chassis.cmd_vel_linear_deadband").as_double());
    model_chassis_angular_deadband_ = std::max(0.0,
        get_parameter("model_chassis.cmd_vel_angular_deadband").as_double());
    const ControllerQosParams qos_params = parameter_loader.loadQos();
    createSubscriptions(qos_params);
    createPublishers(topic_params);

    DdrPubHandles ddr_pubs;
    ddr_pubs.body_cmd_pub = body_cmd_pub_;
    ddr_pubs.cmd_vel_pub = cmd_vel_pub_;
    ddr_pubs.ref_path_pub = Ref_path_pub_;
    ddr_pubs.cmd_path_pub = cmd_path_pub_;
    ddr_pubs.ref_vel_pub = Ref_velocity_pub_;
    ddr_pubs.sequence_pub = sequence_pub_;
    ddr_pubs.finish_sign_pub = mpc_finish_sign_pub_;

    WbPubHandles wb_pubs;
    wb_pubs.body_cmd_pub = body_cmd_pub_;
    wb_pubs.cmd_vel_pub = cmd_vel_pub_;
    wb_pubs.ref_path_pub = Ref_path_wb_pub_;
    wb_pubs.whole_body_base_path_pub = whole_body_base_path_pub_;
    wb_pubs.finish_sign_pub = mpc_finish_sign_pub_;

    const bool batch_enabled=force_mode_ && (has_parameter("batch_trajectory.enabled")
        ? get_parameter("batch_trajectory.enabled").as_bool()
        : declare_parameter<bool>("batch_trajectory.enabled",false));
    if (distillation_mode_ != DistillationMode::Off && !batch_enabled)
        throw std::invalid_argument("distillation requires the shared force trajectory");
    std::unique_ptr<force_control::SharedTrajectory> shared_trajectory;
    double force_frequency=publish_rate_hz_;
    if (batch_enabled) {
        try {
            const auto configured_parallelism = get_parameter("shared_trajectory.parallelism").as_int();
            if (configured_parallelism < 1 || configured_parallelism > 4) {
                throw std::invalid_argument("shared_trajectory.parallelism must be in [1, 4]");
            }
            const auto parallelism = static_cast<std::size_t>(configured_parallelism);
            auto profiles=force_control::ForceConfigLoader::loadTrajectoryProfiles(*this,body_state_topic_);
            for (const auto& item:{std::make_pair("TELEOP",&profiles.teleop),std::make_pair("MODEL",&profiles.model)}) {
                const auto& p=*item.second;
                force_frequency=std::min(force_frequency,1.0/p.trajectory.control_period_sec);
                RCLCPP_INFO(get_logger(),"[shared trajectory] profile=%s playback delay %.3f s horizon %.3f s control period %.3f s",
                    item.first,p.playback_delay_sec,p.trajectory.prediction_horizon_sec.value_or(3*p.trajectory.input_period_sec),
                    p.trajectory.control_period_sec);
            }
            shared_trajectory = std::make_unique<force_control::SharedTrajectory>(
                std::move(profiles), parallelism);
            RCLCPP_INFO(get_logger(), "[shared trajectory] joint execution parallelism=%zu", parallelism);
            // A partial shared profile still needs WB HOLD for the other body joints.
            const auto& owned = shared_trajectory->ownedJoints();
            coordinator_.setSharedIdleHoldEnabled(std::all_of(
                kRequiredBodyJoints.begin(), kRequiredBodyJoints.end(),
                [&](const std::string& name) {
                    return !publish_joint_names_.count(name) || owned.count(name);
                }));
            // Head targets previously passed through the WB/VISERVO position limiter.
            for (const auto* name : {"Head1_Joint", "Head2_Joint"}) {
                if (!shared_trajectory->ownedJoints().count(name)) continue;
                const auto limit = wb_params.body_joint_limit_map.find(name);
                if (limit == wb_params.body_joint_limit_map.end())
                    throw std::invalid_argument(std::string("missing shared head position limits for ") + name);
                shared_trajectory->setTargetPositionBounds(name, {limit->second.q_min, limit->second.q_max});
            }
        } catch (const std::exception& error) {
            RCLCPP_FATAL(get_logger(),"[shared trajectory] configuration rejected: %s",error.what());
            throw;
        }
        if (gripper_profile_ == GripperProfile::kMappingOnly) {
            RCLCPP_INFO(get_logger(),
                "[shared gripper] linear position sampling; mapping_only MIT mapping=[%.4f, %.4f] "
                "signed opening_rate=%.6f*(final_position-feedback), effort=0",
                gripper_position_output_min_, gripper_position_output_max_,
                gripper_command_max_velocity_);
        } else {
            RCLCPP_INFO(get_logger(),
                "[shared gripper] linear position sampling; legacy YAML output L(v=%.6f effort=%.6f) R(v=%.6f effort=%.6f)",
                gripper_joint_commands_[0].velocity, gripper_joint_commands_[0].effort,
                gripper_joint_commands_[1].velocity, gripper_joint_commands_[1].effort);
        }
    }

    shared_trajectory_ = std::move(shared_trajectory);
    if (sharedTrajectory()) {
        try {
            brake_log_writer_ = std::make_unique<BrakeLogWriter>(get_logger());
        } catch (const std::system_error& error) {
            RCLCPP_WARN(get_logger(), "[shared_brake_queue] writer unavailable: %s", error.what());
        }
    }
    if (distillation_mode_ == DistillationMode::Teacher) {
        const auto axes = sharedTrajectory()->accelerationSamples();
        const std::unordered_set<std::string> expected(
            kRequiredBodyJoints.begin(), kRequiredBodyJoints.begin() + 17);
        if (axes.size() != expected.size() ||
            !std::all_of(axes.begin(), axes.end(), [&](const auto& axis) {
                return expected.count(axis.name);
            })) {
            throw std::invalid_argument("teacher requires 17 acceleration-controlled arm and waist joints");
        }
        running_ = true;
        publish_thread_ = std::thread(&MpcController::publishTeacherLoop, this);
        return;
    }

    ddr_chain_ = std::make_unique<DdrChain>(
        ddr_params, ddr_pubs, this->get_clock(), this->get_logger(),
        state_machine_, chassis_goal_deadzone_scale_x10_,
        [this]() { clearPlansOnTransition(); });
    wb_chain_ = std::make_unique<WbChain>(
        wb_params, wb_pubs, this->get_clock(), this->get_logger(),
        state_machine_,
        chassis_goal_deadzone_scale_x10_,
        [this]() {
            ddr_chain_->clearPlan();
            viservo_chain_->clearPlan();
        },
        &wb_relative_frame_, force_mode_ ? this : nullptr,
        sharedTrajectory() ? &sharedTrajectory()->ownedJoints() : nullptr);

    ViservoPubHandles vp{ body_cmd_pub_, cmd_vel_pub_ };
    ViservoParams viservo_params = loadViservoParams();
    std::unique_ptr<TrajectoryProcessor> trajectory_processor;
    if (viservo_params.upper_body_control_mode == UpperBodyControlMode::kForce) {
        auto trajectory_config = force_control::ForceConfigLoader::loadTrajectory(
            *this, "viservo.force_control", publish_rate_hz_, body_state_topic_);
        for (const auto& group : trajectory_config.active_groups) {
            viservo_params.trajectory_owned_joints.insert(
                group.joints.begin(), group.joints.end());
        }
        viservo_params.external_trajectory = sharedTrajectory() != nullptr;
        if (!sharedTrajectory()) trajectory_processor = std::make_unique<TrajectoryProcessor>(
            std::move(trajectory_config), this->get_clock(), this->get_logger());
    }
    viservo_chain_ = std::make_unique<VIservo_chain>(
        viservo_params, vp,
        this->get_clock(), this->get_logger(),
        state_machine_,
        [this]() { clearPlansOnTransition(); }, std::move(trajectory_processor));

    auto forcectrl_config = force_control::ForceConfigLoader::loadProcessor(
        *this, "forcectrl_processor", force_frequency, force_mode_);
    // The inbox and torque processor share the same measured-state validity policy.
    inbox_.configureBodyStateTimeout(forcectrl_config.body_state_timeout_sec);
    const bool force_enabled = forcectrl_config.enabled;
    forcectrl_processor_ = std::make_unique<force_control::ForcectrlProcessor>(
        std::move(forcectrl_config));

    RCLCPP_INFO(this->get_logger(), "[controller] force_mode=%d: teleop=%s WB=%s torque_feedforward=%s",
        force_mode_, force_mode_ ? "force" : "pd", force_mode_ ? "jerk_mpc" : "legacy_mpc",
        force_enabled ? "enabled" : "disabled");
    running_ = true;
    solve_thread_   = std::thread(&MpcController::solveLoop,   this);
    publish_thread_ = std::thread(&MpcController::publishLoop, this);

    wheel_odom_ = std::make_unique<WheelOdomComputer>(
        this, inbox_, running_,
        wheel_odom_pub_, wheel_vel_pub_, wheel_odom_path_pub_);
    odom_thread_ = std::thread(&WheelOdomComputer::odomLoop, wheel_odom_.get());
}

MpcController::~MpcController() {
    running_ = false;
    if (solve_thread_.joinable())   solve_thread_.join();
    if (publish_thread_.joinable()) publish_thread_.join();
    if (odom_thread_.joinable())    odom_thread_.join();
}

void MpcController::logPipelineState(const WorkChainState& chain_state, const UpperHoldState& hold_state) {
    const double now_sec = this->now().seconds();
    const char* active_chain = "idle";
    if (chain_state == WorkChainState::DDR_ACTIVE) active_chain = "traj";
    else if (chain_state == WorkChainState::WB_ACTIVE) active_chain = "whole_body";
    else if (chain_state == WorkChainState::VISERVO_ACTIVE) active_chain = "viservo";
    const double active_elapsed = (chain_state == WorkChainState::WB_ACTIVE) ? (now_sec - wb_chain_->runningStartTimeSec()) :
        ((chain_state == WorkChainState::DDR_ACTIVE) ? (now_sec - ddr_chain_->runningStartTimeSec()) : 0.0);
    RCLCPP_INFO_THROTTLE(
        this->get_logger(), *this->get_clock(), 1000,
        "\033[32m[pipeline] chain=%s ddr_pending=%d wb_pending=%d hold_on=%d now=%.3f pending_wb_start=%.3f pending_ddr_start=%.3f active_elapsed=%.3f active_joints=%zu\033[0m",
        active_chain,
        ddr_chain_->pendingValid() ? 1 : 0,
        wb_chain_->pendingValid() ? 1 : 0,
        hold_state == UpperHoldState::HOLD_ON ? 1 : 0,
        now_sec,
        wb_chain_->pendingStartTimeSec(),
        ddr_chain_->pendingStartTimeSec(),
        active_elapsed,
        wb_chain_->activeJointsSize());
}

void MpcController::solveLoop(){
    const auto period = std::chrono::duration<double>(1.0 / solve_rate_hz_);
    uint64_t last_model_epoch = 0;
    uint8_t last_shared_fsm = 255;
    while (rclcpp::ok() && running_) {
        const auto loop_start = std::chrono::steady_clock::now();
        const auto session = inbox_.modelSession();
        if (session.epoch != last_model_epoch ||
            (sharedTrajectory() && session.state_code != last_shared_fsm)) {
            state_machine_.withLock([this](auto& state) {
                clearPlansOnTransition();
                wb_chain_->resetPending();
                wb_chain_->resetHolding();
                ddr_chain_->resetPending();
                state.finishToIdle(true);
            });
            last_model_epoch = session.epoch;
            last_shared_fsm = session.state_code;
        }
        const double now_sec = this->now().seconds();
        if (ControllerInbox::stopMode(session.state_code) == ControllerInbox::StopMode::Normal) {
            coordinator_.runTick(
                inbox_, *ddr_chain_, *wb_chain_, *viservo_chain_, now_sec,
                state_machine_,
                [this](const trajectory_msgs::msg::JointTrajectory& trajectory) {
                    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                        "[viservo inbox] consumed ik_joint_position from inbox (%zu joints)",
                        trajectory.joint_names.size());
                },
                [this](const ControllerCoordinator::TickResult& result) {
                    logPipelineState(result.chain_state, result.hold_state);
                });
        }
        solved_model_epoch_.store(session.epoch);
        solved_stop_revision_.store(session.stop_revision);

        std::this_thread::sleep_until(loop_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(period));
    }
}

bool MpcController::publishBodyCommand(sensor_msgs::msg::JointState& body_cmd) {
    if (!forcectrl_processor_enabled_) {
        body_cmd.effort.assign(body_cmd.name.size(), 0.0);
    }
    if (!safe_publish::safePublish(body_cmd_pub_, body_cmd, get_logger(), "/body_cmd")) return false;
    last_published_body_cmd_ = body_cmd;
    return true;
}

void MpcController::publishTeacherLoop() {
    using Clock = std::chrono::steady_clock;
    auto next = Clock::now();
    auto& trajectory = *sharedTrajectory();
    const auto period = std::chrono::nanoseconds(trajectory.controlPeriod());
    force_control::BrakeLogTracker brake_log_tracker;
    while (rclcpp::ok() && running_.load()) {
        std::vector<force_control::BrakeLogEvent> events;
        {
            std::lock_guard<std::mutex> lock(shared_trajectory_mutex_);
            const auto ros_ns = now().nanoseconds();
            const auto steady_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now().time_since_epoch()).count();
            if (trajectory.source() == force_control::SharedTrajectory::Source::Ik) {
                trajectory.process(ros_ns, steady_ns);
                if (teacher_has_reference_) publishTeacherAcceleration();
                if (brake_log_writer_) events = brake_log_tracker.observe(trajectory.brakeFrame());
            } else if (brake_log_tracker.hasActiveEpisodes()) {
                events = brake_log_tracker.finish(ros_ns, steady_ns, "process_skipped");
            }
        }
        if (brake_log_writer_) brake_log_writer_->enqueue(std::move(events));
        next = std::max(next + period, Clock::now());
        std::this_thread::sleep_until(next);
    }
}

void MpcController::publishLoop(){
    auto next_publish = std::chrono::steady_clock::now();
    auto* const shared_trajectory = sharedTrajectory();
    const char* logged_profile=nullptr;
    force_control::BrakeLogTracker brake_log_tracker;
    while (rclcpp::ok() && running_) {
        std::unique_lock<std::mutex> shared_lock(shared_trajectory_mutex_);
        std::vector<force_control::BrakeLogEvent> brake_log_events;
        bool shared_frame_processed=false;
        const auto session = inbox_.modelSession();
        const uint64_t publish_epoch = shared_trajectory ? session.epoch : solved_model_epoch_.load();
        const auto stop_mode = ControllerInbox::stopMode(session.state_code);
        const bool stopped = stop_mode != ControllerInbox::StopMode::Normal ||
            solved_stop_revision_.load() != session.stop_revision;

        // ---- feedback snapshot (odom + body_state + state machine) ----
        FeedbackSnapshot fb;
        WorkChainState chain_state = WorkChainState::IDLE;
        UpperHoldState hold_state = UpperHoldState::HOLD_OFF;
        if (stopped) {
            // Hard stop needs neither feedback nor an active chain/plan lock.
            if (stop_mode != ControllerInbox::StopMode::Disable) {
                const auto feedback = inbox_.bodyStateSnapshot();
                if (feedback) fb = *feedback;
            }
        } else {
            updateFeedbackAndState(fb, chain_state, hold_state);
            viservo_chain_->applyTrajectoryLifecycleRequests();
        }
        // Existing force-WB integrates a hard-coded 20 ms jerk model. dt2 is
        // configurable for VISERVO and the batch joint backend. Mixed WB/base
        // admission requires 20 ms so the chassis model keeps its native clock.
        const auto period = std::chrono::duration<double>(
            shared_trajectory ? shared_trajectory->controlPeriod()*1e-9 :
            force_mode_ && chain_state != WorkChainState::VISERVO_ACTIVE
                ? (chain_state==WorkChainState::WB_ACTIVE && wb_chain_->batchControlActive()
                    ? wb_chain_->batchControlPeriod() : 0.02) : 1.0 / publish_rate_hz_);

        // Build a single body_cmd; fill it per current state, then publish once.
        sensor_msgs::msg::JointState body_cmd;
        force_control::BodyCmdAux body_cmd_aux;
        geometry_msgs::msg::Twist cmd_vel;
        bool publish_cmd_vel = false;
        bool model_chassis_active = false;
        const auto steady_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        const bool has_model_chassis = !stopped && inbox_.modelChassisCmdVel(
            publish_epoch, steady_ns, model_chassis_timeout_ns_).has_value();

        if (stopped) {
            // The stop path owns the complete frame, including configurations
            // without shared MPC or feedback. Never run fallback/gripper repair on hard stop.
            const auto mode = stop_mode == ControllerInbox::StopMode::Disable
                ? ControllerInbox::StopMode::Disable : ControllerInbox::StopMode::Hold;
            buildStoppedCommand(mode, fb, body_cmd, body_cmd_aux);
            if (mode == ControllerInbox::StopMode::Hold) {
                if (!forcectrl_processor_->usesTargetFeedforward())
                    applyFeedbackFaultMask(body_cmd, &body_cmd_aux);
                // The explicit stop command can be sent with its original effort values.
                (void)forcectrl_processor_->process(body_cmd, body_cmd_aux);
                applyFeedbackFaultMask(body_cmd);
            }
            command_pipeline_.filterUnknownJoints(body_cmd, &publish_joint_names_);
            inbox_.publishForModelSession(session.epoch, [&] {
                publishBodyCommand(body_cmd);
                const geometry_msgs::msg::Twist zero;
                safe_publish::safePublish(cmd_vel_pub_, zero, get_logger(), "/cmd_vel");
                geometry_msgs::msg::TwistStamped stamped;
                stamped.header.stamp = now(); stamped.header.frame_id = "base_link";
                safe_publish::safePublish(cmd_vel_stamped_pub_, stamped, get_logger(), "/cmd_vel_stamped");
            });
            goto end_publish_loop_iter;
        }

        if (chain_state == WorkChainState::DDR_ACTIVE) {
            ddr_chain_->readControlInto(body_cmd, cmd_vel, fb);
            if (body_cmd.name.empty() && !shared_trajectory && !has_model_chassis) goto end_publish_loop_iter;
            publish_cmd_vel = true;
        } else if (chain_state == WorkChainState::WB_ACTIVE) {
            wb_chain_->readControlInto(body_cmd, cmd_vel, fb, &body_cmd_aux);
            if (body_cmd.name.empty() && !shared_trajectory && !has_model_chassis) goto end_publish_loop_iter;
            publish_cmd_vel = true;
        } else if (chain_state == WorkChainState::VISERVO_ACTIVE) {
            viservo_chain_->readControlInto(body_cmd, cmd_vel, fb, body_cmd_aux);
            if (body_cmd.name.empty() && !shared_trajectory && !has_model_chassis) goto end_publish_loop_iter;
            publish_cmd_vel = true;
        } else { // IDLE
            ddr_chain_->idleChassisHold(body_cmd, cmd_vel, fb);
            publish_cmd_vel = true;
        }

        // 模型底盘与上肢链独立；只覆盖八个底盘电机，并记录实际生成的命令。
        model_chassis_active = applyModelChassisCmdVel(body_cmd, cmd_vel, fb, publish_epoch);
        recordLastPublishedCommands(body_cmd);

        if (fb.has_body_state) {
            updateLastPublishedBodyPointFromBodyState(fb.body_state_pos);
        }

        // Upper hold also coexists with DDR. It augments body_cmd with arm joints.
        if (coordinator_.usesWbHold(chain_state, hold_state) && wb_chain_->hasLastBodyCmdPoint()) {
            sensor_msgs::msg::JointState arm_cmd;
            wb_chain_->readHoldControlInto(arm_cmd, fb);
            for (size_t i = 0; i < arm_cmd.name.size(); ++i) {
                body_cmd.name.push_back(arm_cmd.name[i]);
                if (i < arm_cmd.position.size()) body_cmd.position.push_back(arm_cmd.position[i]);
                if (i < arm_cmd.velocity.size()) body_cmd.velocity.push_back(arm_cmd.velocity[i]);
            }
            // NOTE: deliberately do NOT record arm_cmd back into the inbox here.
            // The hold target must stay anchored to the body pose at WB end (last recorded
            // via line ~517 during WB_ACTIVE), which is the sole source of last_body_cmd_point_.
            // Recording the hold output would (a) clobber that source with an empty snapshot on
            // the first ticks before hold_plan_ exists — poisoning prepareHold into permanent
            // failure with no recovery path under IDLE+HOLD_ON — and (b) let the hold target
            // self-follow its own output. Both are wrong; the WB-end anchor is the only writer.
        }

        if (shared_trajectory) {
            if (logged_profile!=shared_trajectory->profileName()) {
                logged_profile=shared_trajectory->profileName();
                RCLCPP_INFO(get_logger(),"[shared trajectory] active profile=%s",logged_profile);
            }
            // This executor alone publishes owned joints' timed q/v/a,
            // including startup, exhaustion and recovery hold references.
            for (std::size_t i=body_cmd.name.size();i-- > 0;) {
                if (!shared_trajectory->ownedJoints().count(body_cmd.name[i])) continue;
                body_cmd.name.erase(body_cmd.name.begin()+i);
                for (auto* values:{&body_cmd.position,&body_cmd.velocity,&body_cmd.effort})
                    if (i<values->size()) values->erase(values->begin()+i);
            }
            const auto steady_now=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            const auto output=shared_trajectory->process(this->now().nanoseconds(),steady_now);
            if (brake_log_writer_ && output.reference.sequence) {
                shared_frame_processed=true;
                brake_log_events=brake_log_tracker.observe(shared_trajectory->brakeFrame());
            }
            wb_chain_->setExternalTrajectoryElapsed(shared_trajectory->timePastEnd(steady_now).value_or(
                std::numeric_limits<double>::quiet_NaN()));
            body_cmd.position.resize(body_cmd.name.size(),std::numeric_limits<double>::quiet_NaN());
            body_cmd.velocity.resize(body_cmd.name.size(),std::numeric_limits<double>::quiet_NaN());
            body_cmd.effort.resize(body_cmd.name.size(),0);
            body_cmd.name.insert(body_cmd.name.end(),output.command.name.begin(),output.command.name.end());
            body_cmd.position.insert(body_cmd.position.end(),output.command.position.begin(),output.command.position.end());
            body_cmd.velocity.insert(body_cmd.velocity.end(),output.command.velocity.begin(),output.command.velocity.end());
            body_cmd.effort.insert(body_cmd.effort.end(),output.command.effort.begin(),output.command.effort.end());
            body_cmd_aux = {{output.acceleration.name, output.acceleration.value}, true,
                            output.reference};
        }

        if (!body_cmd.name.empty() || shared_trajectory) {
            const bool batch_active=chain_state==WorkChainState::WB_ACTIVE && wb_chain_->batchControlActive();
            const bool trajectory_viservo_active = shared_trajectory || batch_active ||
                (chain_state == WorkChainState::VISERVO_ACTIVE && viservo_chain_->trajectoryControlEnabled());
            const auto* trajectory_owned = shared_trajectory ? &shared_trajectory->ownedJoints() : batch_active ? &wb_chain_->batchOwnedJoints() :
                (trajectory_viservo_active ? &viservo_chain_->trajectoryOwnedJoints() : nullptr);
            body_cmd.header.stamp = this->now();
            // Do not alter the new WB's velocity alone: q/v/a must stay consistent.
            if (!force_mode_ || chain_state != WorkChainState::WB_ACTIVE)
                command_pipeline_.applyUpperBodyVelocityDeadzone(body_cmd, trajectory_owned);
            // Shared grippers have one owner, including their hold references.
            if (!shared_trajectory) augmentWithGripperCtrl(body_cmd);
            // 模型速度已接管底盘时，不使用上肢/WB 旧终点的停车死区。
            if (!model_chassis_active) applyChassisGoalDeadzone(body_cmd, cmd_vel, fb);
            command_pipeline_.applyModelXSteer(
                body_cmd, fb,
                !model_chassis_active &&
                inbox_.fsmStateCode() == morphi_msgs::msg::FsmState::STATE_MODEL);
            if (!shared_trajectory && gripper_profile_ == GripperProfile::kLegacy) {
                command_pipeline_.applyGripperPositionMapping(body_cmd);
                command_pipeline_.fixGripperVelocityAndEffort(body_cmd, trajectory_owned);
            } else {
                applyLegacyEffortDefaults(body_cmd, trajectory_viservo_active);
            }
            command_pipeline_.filterUnknownJoints(body_cmd);
            fillMissingJointsFromLastCommandOrNaN(body_cmd, trajectory_viservo_active);
            if (gripper_profile_ == GripperProfile::kMappingOnly) {
                applyGripperMitCommand(body_cmd, fb);
            } else if (shared_trajectory) {
                applyConfiguredGripperCommands(body_cmd, gripper_joint_commands_);
            }
            command_pipeline_.sortForPublish(body_cmd);
            if (!forcectrl_processor_->usesTargetFeedforward())
                applyFeedbackFaultMask(body_cmd, &body_cmd_aux);
            const bool force_accepted = forcectrl_processor_->process(body_cmd, body_cmd_aux);
            // Preserve all-three NaN semantics for feedback/producer failures
            // even when the force postprocessor is switched off.
            if (force_mode_ && chain_state == WorkChainState::WB_ACTIVE) {
                const double nan = std::numeric_limits<double>::quiet_NaN();
                for (size_t i = 0; i < body_cmd.name.size(); ++i) {
                    if (i >= body_cmd.position.size() || i >= body_cmd.velocity.size()) continue;
                    if (!std::isfinite(body_cmd.position[i]) ||
                        !std::isfinite(body_cmd.velocity[i])) {
                        body_cmd.position[i] = nan;
                        body_cmd.velocity[i] = nan;
                        if (i < body_cmd.effort.size()) body_cmd.effort[i] = nan;
                    }
                }
            }
            applyFeedbackFaultMask(body_cmd);
            command_pipeline_.filterUnknownJoints(body_cmd, &publish_joint_names_);
            if (force_accepted) {
                inbox_.publishForModelSession(publish_epoch, [&]() {
                    publishBodyCommand(body_cmd);
                });
            } else {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                    "[target feedforward] rejected body command with invalid target q/v/a");
            }
        }
        if (publish_cmd_vel) {
            const auto feedback=inbox_.bodyStateSnapshot();
            const auto steer=feedback?feedback->body_state_pos.find(kSteerJointNames[0]):
                std::unordered_map<std::string,double>::const_iterator{};
            if (!feedback || steer==feedback->body_state_pos.end() || !std::isfinite(steer->second))
                cmd_vel=geometry_msgs::msg::Twist{};
            if (!inbox_.publishForModelSession(publish_epoch, [&]() {
                safe_publish::safePublish(
                    cmd_vel_pub_, cmd_vel, this->get_logger(), "/cmd_vel");
                geometry_msgs::msg::TwistStamped cmd_vel_stamped;
                cmd_vel_stamped.header.stamp = this->now();
                cmd_vel_stamped.header.frame_id = "base_link";
                cmd_vel_stamped.twist = cmd_vel;
                safe_publish::safePublish(
                    cmd_vel_stamped_pub_, cmd_vel_stamped,
                    this->get_logger(), "/cmd_vel_stamped");
            })) goto end_publish_loop_iter;
        }

        end_publish_loop_iter:
        if (shared_lock.owns_lock()) shared_lock.unlock();
        // Transfer only the owned snapshots, after publishing and unlocking.
        if (!shared_frame_processed && brake_log_tracker.hasActiveEpisodes()) {
            brake_log_events=brake_log_tracker.finish(this->now().nanoseconds(),
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count(),
                "process_skipped");
        }
        if (brake_log_writer_) brake_log_writer_->enqueue(std::move(brake_log_events));
        next_publish += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
        if (next_publish < std::chrono::steady_clock::now()) {
            // No burst of catch-up commands after an overrun.
            next_publish = std::chrono::steady_clock::now();
        }
        std::this_thread::sleep_until(next_publish);
    }
}

void MpcController::clearPlansOnTransition() {
    wb_chain_->clearPlans();
    ddr_chain_->clearPlan();
    viservo_chain_->clearPlan();
}
