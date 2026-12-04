#include "common/config/fifo_config.h"
#include "transport/ros/wbc_node.h"
namespace embodied_robot_deploy {
WholeBodyIKDeployNode::WholeBodyIKDeployNode(
    const YAML::Node& whole_body_cfg,
    const std::string& config_yaml_path,
    const std::string& node_name,
    const rclcpp::NodeOptions& options)
    : Node(node_name, options)
{
    // Configuration comes from the analytic IK node's YAML: the whole_body: section
    // carries deploy_config, and the same file's top level carries activeJoints/links
    // for RobotModel.
    const YAML::Node deploy_cfg = whole_body_cfg["deploy_config"];
    if (!deploy_cfg) {
        throw std::runtime_error(
            "whole_body.deploy_config section not found in " + config_yaml_path);
    }

    // Parse all configuration
    // Optional override, so the node can run on a machine where the robot-side
    // URDF path from the config is absent (e.g. the closure simulation).
    urdf_path_ = declare_parameter<std::string>(
        "urdf_path", deploy_cfg["urdf_path"].as<std::string>());
    config_yaml_path_ = config_yaml_path;  // RobotModel reads activeJoints/links from it

    left_end_effector_link_ = deploy_cfg["end_effector_links"]["left"].as<std::string>();
    right_end_effector_link_ = deploy_cfg["end_effector_links"]["right"].as<std::string>();
    map_frame_id_ = deploy_cfg["frames"]["map"].as<std::string>();
    base_frame_id_ = deploy_cfg["frames"]["base"].as<std::string>();

    // ---- Global ik_options (physical/output, shared by all sources) ----
    auto ik_opts = deploy_cfg["ik_options"];
    time_step_ = ik_opts["time_step"].as<double>();
    // mpc_controller plays the published points on an absolute timeline: its cursor
    // sits at wall - playback_delay_sec and advances through the points by their
    // spacing, so the spacing is the rate the trajectory is executed at, on the same
    // clock as header.stamp (see AbsolutePointTime). That spacing is what the
    // rollout must integrate over and what the publish grid must be spaced by;
    // using time_step_ there makes the robot run at v*(time_step_/spacing) of the
    // velocity the solver intended, and mis-states the acceleration the smoother
    // checks. (Older mpc_controller builds ignored the field and expanded points at
    // their own fixed period instead; that convention is superseded.)
    // Deliberately NOT applied to: the wall timer below, cycle_period_ms, or the
    // lazy_base filter dt (that filter accumulates over real time and has its own
    // documented drift hazards -- see lazy_base_filter.hpp).
    publish_period_s_ = ik_opts["publish_period_s"].as<double>(0.0);
    if (!std::isfinite(publish_period_s_) || publish_period_s_ < 0.0) {
        throw std::runtime_error(
            "ik_options.publish_period_s must be finite and non-negative "
            "(0 = use time_step), got " + std::to_string(publish_period_s_));
    }
    exec_step_s_ = publish_period_s_ > 0.0 ? publish_period_s_ : time_step_;
    publish_velocity_ = ik_opts["publish_velocity"].as<bool>(true);
    publish_iteration_inputs_ = ik_opts["publish_iteration_inputs"].as<bool>(false);
    use_rm_ctrn_base_joints_ = ik_opts["use_rm_ctrn_base_joints"].as<bool>(false);
    cmd_vel_deadzone_ = ik_opts["cmd_vel_deadzone"].as<double>(0.0);
    chassis_yaw_follow_hand_midpoint_ =
        ik_opts["chassis_yaw_follow_hand_midpoint"].as<bool>(false);
    target_stale_timeout_s_ = ik_opts["target_stale_timeout_s"].as<double>(3.0);
    realtime_reference_enable_ = ik_opts["realtime_reference_enable"].as<bool>(false);
    realtime_reference_stale_timeout_s_ =
        ik_opts["realtime_reference_stale_timeout_s"].as<double>(0.5);
    realtime_reference_overrides_yaw_ =
        ik_opts["realtime_reference_overrides_yaw"].as<bool>(true);
    realtime_reference_max_xy_jump_m_ =
        ik_opts["realtime_reference_max_xy_jump_m"].as<double>(0.0);
    realtime_reference_require_map_frame_ =
        ik_opts["realtime_reference_require_map_frame"].as<bool>(true);
    if (!std::isfinite(realtime_reference_stale_timeout_s_) ||
        realtime_reference_stale_timeout_s_ <= 0.0) {
        throw std::runtime_error(
            "realtime_reference_stale_timeout_s must be finite and positive");
    }
    if (!std::isfinite(realtime_reference_max_xy_jump_m_) ||
        realtime_reference_max_xy_jump_m_ < 0.0) {
        throw std::runtime_error(
            "realtime_reference_max_xy_jump_m must be finite and non-negative");
    }
    enable_trajectory_smoothing_ = ik_opts["enable_trajectory_smoothing"].as<bool>(false);
    smoothing_max_iterations_ = ik_opts["smoothing_max_iterations"].as<int>(100);

    // Lazy base filter. Absent block leaves the defaults and keeps it disabled.
    if (auto lb = ik_opts["lazy_base"]) {
        LazyBaseOptions lazy_opts;
        lazy_base_enable_ = lb["enable"].as<bool>(false);
        lazy_base_alternate_ = lb["alternate"].as<bool>(true);
        // 1 = original per-iteration interleave (existing behavior).
        lazy_base_alternate_period_ = lb["alternate_period"].as<int>(1);
        if (lazy_base_alternate_period_ < 1) {
            throw std::runtime_error(
                "lazy_base.alternate_period must be >= 1, got " +
                std::to_string(lazy_base_alternate_period_));
        }
        lazy_opts.delta_xy_m = lb["delta_xy_m"].as<double>(lazy_opts.delta_xy_m);
        lazy_opts.delta_theta_rad =
            lb["delta_theta_rad"].as<double>(lazy_opts.delta_theta_rad);
        lazy_opts.xy_enter_m = lb["xy_enter_m"].as<double>(lazy_opts.xy_enter_m);
        lazy_opts.yaw_enter_rad =
            lb["yaw_enter_rad"].as<double>(lazy_opts.yaw_enter_rad);
        lazy_opts.damping_ratio = lb["damping_ratio"].as<double>(lazy_opts.damping_ratio);
        lazy_opts.natural_freq_hz =
            lb["natural_freq_hz"].as<double>(lazy_opts.natural_freq_hz);
        lazy_opts.max_gap_m = lb["max_gap_m"].as<double>(lazy_opts.max_gap_m);
        lazy_opts.max_input_vel_mps =
            lb["max_input_vel_mps"].as<double>(lazy_opts.max_input_vel_mps);
        lazy_opts.max_output_vel_mps =
            lb["max_output_vel_mps"].as<double>(lazy_opts.max_output_vel_mps);
        // Solver::init validates the filter options before any execution.
        lazy_base_options_ = lazy_opts;

        // Cross-tick persistence: off by default, so absent/false reproduces the
        // original every-cycle-reset behavior exactly.
        lazy_base_persist_across_ticks_ =
            lb["persist_across_ticks"].as<bool>(false);
        lazy_base_drift_correction_gain_ =
            lb["drift_correction_gain"].as<double>(0.0);
    }

    // Explicit chassis target pose (/baselink_target_pose). Absent block leaves the
    // defaults and keeps it disabled — existing deployments are unaffected.
    if (auto bt = ik_opts["baselink_target_pose"]) {
        baselink_target_pose_enable_ = bt["enable"].as<bool>(false);
        baselink_target_pose_topic_ =
            bt["topic"].as<std::string>("/baselink_target_pose");
        baselink_target_pose_stale_timeout_s_ =
            bt["stale_timeout_s"].as<double>(1.0);
        if (baselink_target_pose_enable_) {
            if (!std::isfinite(baselink_target_pose_stale_timeout_s_) ||
                baselink_target_pose_stale_timeout_s_ <= 0.0) {
                throw std::runtime_error(
                    "baselink_target_pose.stale_timeout_s must be finite and positive, "
                    "got " + std::to_string(baselink_target_pose_stale_timeout_s_));
            }
            if (!lazy_base_enable_) {
                throw std::runtime_error(
                    "baselink_target_pose.enable requires lazy_base.enable=true — this "
                    "feature replaces lazy_base's input source (arm-driven velocity -> "
                    "explicit target pose), it does not work without the filter it feeds");
            }
        }
    }


    // Acceleration limits (global, used by smoothing)
    if (enable_trajectory_smoothing_) {
        auto accel_cfg = ik_opts["acceleration_limits"];
        if (!accel_cfg) {
            throw std::runtime_error(
                "enable_trajectory_smoothing=true but acceleration_limits missing in YAML");
        }
        for (size_t i = 0; i < 22; ++i) {
            std::string key = kMpcJointNames[i];
            const size_t p = key.rfind("_joint");
            const size_t P = key.rfind("_Joint");
            if (p != std::string::npos) key.resize(p);
            else if (P != std::string::npos) key.resize(P);
            if (!accel_cfg[key]) {
                throw std::runtime_error(
                    "Incomplete acceleration_limits: missing \"" + key + "\"");
            }
            acceleration_limits_[i] = accel_cfg[key].as<double>();
            if (!std::isfinite(acceleration_limits_[i]) || acceleration_limits_[i] <= 0.0) {
                throw std::runtime_error(
                    "Invalid acceleration_limits[\"" + key + "\"] (must be finite and >0)");
            }
        }
        if (!publish_velocity_ && !use_rm_ctrn_base_joints_) {
            throw std::runtime_error(
                "enable_trajectory_smoothing=true requires velocities "
                "(publish_velocity=true or use_rm_ctrn_base_joints=true)");
        }
    }

    // Environment collision avoidance (global)
    cloud_topic_ = ik_opts["cloud_topic"].as<std::string>("");
    const double esdf_res = ik_opts["esdf_voxel_resolution"].as<double>(0.05);
    const std::string static_pcd_path = ik_opts["static_pcd_path"].as<std::string>("");

    if (!cloud_topic_.empty()) {
        embodied_robot_model::ESDFMapOptions esdf_opts;
        esdf_opts.resolution = esdf_res;
        environment_map_ = std::make_unique<embodied_robot_ros::EnvironmentMap>(esdf_opts);
        if (!static_pcd_path.empty()) {
            LOG_INFO("  environment avoidance: loading static PCD: %s",
                     static_pcd_path.c_str());
            environment_map_->InitializeFromPCD(static_pcd_path);
        } else {
            environment_map_->Initialize();
        }
        LOG_INFO("  environment avoidance: cloud_topic=%s, esdf_res=%.3f, static_pcd=%s",
                 cloud_topic_.c_str(), esdf_res,
                 static_pcd_path.empty() ? "(none)" : static_pcd_path.c_str());
    } else {
        LOG_INFO("  environment avoidance: disabled (cloud_topic empty)");
    }

    // Output topic names (global)
    auto topic_names = deploy_cfg["topic_names"];
    mpc_trajectory_topic_ = topic_names && topic_names["mpc_trajectory"]
        ? topic_names["mpc_trajectory"].as<std::string>() : "/mpc_trajectory";
    full_wbc_mpc_trajectory_topic_ =
        topic_names && topic_names["full_wbc_mpc_trajectory"]
        ? topic_names["full_wbc_mpc_trajectory"].as<std::string>()
        : "/full_wbc_mpc_trajectory";
    body_state_topic_ = topic_names && topic_names["body_state"]
        ? topic_names["body_state"].as<std::string>() : "/body_state";
    realtime_reference_topic_ = topic_names && topic_names["reference_state"]
        ? topic_names["reference_state"].as<std::string>() : "/reference_state";

    auto veh_offset = deploy_cfg["vehicle_offset"];
    base_link_to_vehicle_x_ = veh_offset["x"].as<double>();
    base_link_to_vehicle_y_ = veh_offset["y"].as<double>();

    // ---- Single input configuration ----
    const YAML::Node source_yaml = deploy_cfg["input_source"];
    if (!source_yaml || !source_yaml.IsMap()) {
        throw std::runtime_error("deploy_config.input_source is missing or not a map");
    }

    // Parse and validate the input source entry
    auto parse_source = [&](const YAML::Node& s, std::size_t idx) -> InputSourceConfig {
        InputSourceConfig cfg;
        cfg.name = s["name"] ? s["name"].as<std::string>()
                             : ("source_" + std::to_string(idx));
        cfg.target_pose_topic = s["target_pose_topic"].as<std::string>();
        cfg.target_gripper_topic = s["target_gripper_topic"].as<std::string>();

        // Support both old (base_xy_jacobian_scale) and new (base_x/y_jacobian_scale) configs
        if (s["base_x_jacobian_scale"] && s["base_y_jacobian_scale"]) {
            cfg.base_x_jacobian_scale = s["base_x_jacobian_scale"].as<double>(0.05);
            cfg.base_y_jacobian_scale = s["base_y_jacobian_scale"].as<double>(0.05);
        } else if (s["base_xy_jacobian_scale"]) {
            // Backward compatibility: use same value for both x and y
            double xy_scale = s["base_xy_jacobian_scale"].as<double>(0.05);
            cfg.base_x_jacobian_scale = xy_scale;
            cfg.base_y_jacobian_scale = xy_scale;
        } else {
            cfg.base_x_jacobian_scale = 0.05;
            cfg.base_y_jacobian_scale = 0.05;
        }
        cfg.base_yaw_jacobian_scale = s["base_yaw_jacobian_scale"].as<double>(0.05);

        if (s["joint_jacobian_scale"]) {
            for (const auto& entry : s["joint_jacobian_scale"]) {
                const std::string joint_name = entry.first.as<std::string>();
                const double scale = entry.second.as<double>();
                if (!std::isfinite(scale) || scale <= 0.0) {
                    throw std::runtime_error(
                        "joint_jacobian_scale." + joint_name + " for source '" + cfg.name +
                        "' must be finite and positive, got " + std::to_string(scale));
                }
                cfg.joint_jacobian_scale_by_name[joint_name] = scale;
            }
        }

        cfg.safety_distance = s["safety_distance"].as<double>(0.04);
        cfg.enable_self_collision = s["enable_self_collision"].as<bool>(true);
        cfg.enable_environment_collision = s["enable_environment_collision"].as<bool>(false);
        cfg.velocity_gain = s["velocity_gain"].as<double>(1.0);
        // velocity_gain is multiplied OUTSIDE every clamp (see the per-iteration
        // integration and the single-point publish path), so values above 1 publish
        // commands the solver already decided were over the velocity limit. The
        // loop gain belongs inside the solver, where VelocityScale caps it.
        if (cfg.velocity_gain != 1.0) {
            LOG_WARN(
                "source '%s': velocity_gain=%.3f is applied AFTER the command clamps, "
                "so >1 can publish out-of-limit joint velocities; it also cancels part "
                "of the publish-period dilution. Prefer iteration_step_scale, which is "
                "applied inside the solver and capped by the limits by construction.",
                cfg.name.c_str(), cfg.velocity_gain);
        }
        cfg.iteration_step_scale = s["iteration_step_scale"].as<double>(1.0);
        if (!std::isfinite(cfg.iteration_step_scale) ||
            cfg.iteration_step_scale < 1.0 || cfg.iteration_step_scale > 5.0) {
            throw std::runtime_error(
                "iteration_step_scale for source '" + cfg.name +
                "' must be finite and in [1, 5], got " +
                std::to_string(cfg.iteration_step_scale) +
                " (the solver rejects < 1.0 outright; the [1, 5] ceiling is the "
                "measured stability margin -- the rollout starts oscillating around "
                "20 and diverges around 40)");
        }
        cfg.enable_iterative_refinement = s["enable_iterative_refinement"].as<bool>(false);
        cfg.refinement_iterations = s["refinement_iterations"].as<int>(1);
        cfg.max_iteration_time_ms = s["max_iteration_time_ms"].as<double>(1500.0);
        cfg.keep_unspecified_hand_at_current_pose =
            s["keep_unspecified_hand_at_current_pose"].as<bool>(false);
        cfg.publish_iteration_trajectory = s["publish_iteration_trajectory"].as<bool>(false);
        cfg.publish_last_m_points = s["publish_last_m_points"].as<int>(0);
        cfg.chassis_vel_start_iter = s["chassis_vel_start_iter"].as<int>(-1);
        if (cfg.chassis_vel_start_iter < -1) {
            throw std::runtime_error("chassis_vel_start_iter must be >= -1");
        }

        cfg.feedforward_lead_time_s = s["feedforward_lead_time_s"].as<double>(0.0);
        cfg.feedforward_max_linear_mps =
            s["feedforward_max_linear_mps"].as<double>(1.0);
        cfg.feedforward_max_angular_radps =
            s["feedforward_max_angular_radps"].as<double>(3.0);
        cfg.feedforward_filter_alpha = s["feedforward_filter_alpha"].as<double>(0.5);
        if (!std::isfinite(cfg.feedforward_lead_time_s) ||
            cfg.feedforward_lead_time_s < 0.0) {
            throw std::runtime_error(
                "feedforward_lead_time_s for source '" + cfg.name +
                "' must be finite and non-negative, got " +
                std::to_string(cfg.feedforward_lead_time_s));
        }
        if (!std::isfinite(cfg.feedforward_max_linear_mps) ||
            cfg.feedforward_max_linear_mps <= 0.0 ||
            !std::isfinite(cfg.feedforward_max_angular_radps) ||
            cfg.feedforward_max_angular_radps <= 0.0) {
            throw std::runtime_error(
                "feedforward_max_linear_mps / feedforward_max_angular_radps for source '" +
                cfg.name + "' must be finite and positive");
        }
        if (!std::isfinite(cfg.feedforward_filter_alpha) ||
            cfg.feedforward_filter_alpha <= 0.0 ||
            cfg.feedforward_filter_alpha > 1.0) {
            throw std::runtime_error(
                "feedforward_filter_alpha for source '" + cfg.name +
                "' must be in (0, 1], got " + std::to_string(cfg.feedforward_filter_alpha));
        }

        if (s["task_weights"]) {
            auto tw = s["task_weights"];
            cfg.collision_avoidance_weight = tw["collision_avoidance"].as<double>(1.0);
            cfg.tracking_weight = tw["tracking"].as<double>(2.0);
            cfg.reference_weight = tw["reference"].as<double>(1.0);
            auto validate_weight = [&](double w, const std::string& field) {
                if (!std::isfinite(w) || w < 0.0) {
                    throw std::runtime_error(
                        "task_weights." + field + " for source '" + cfg.name +
                        "' must be finite and non-negative, got " + std::to_string(w));
                }
            };
            validate_weight(cfg.collision_avoidance_weight, "collision_avoidance");
            validate_weight(cfg.tracking_weight, "tracking");
            validate_weight(cfg.reference_weight, "reference");
        }

        // Sanitize iterations
        if (!cfg.enable_iterative_refinement) {
            cfg.refinement_iterations = 1;
        }
        cfg.refinement_iterations = std::clamp(cfg.refinement_iterations, 1, 100);

        // chassis_vel_start_iter shifts the chassis velocity window by whole
        // iterations, so it needs room for the full published window. The window
        // is the published point count: publish_last_m_points when positive, the
        // whole trajectory otherwise. Validated here because both the window and
        // the iteration count are per-source.
        if (cfg.chassis_vel_start_iter >= 0) {
            const int iterations = cfg.enable_iterative_refinement ? cfg.refinement_iterations : 1;
            const int window = !cfg.publish_iteration_trajectory ? 1 :
                (cfg.publish_last_m_points > 0
                    ? std::min(cfg.publish_last_m_points, iterations) : iterations);
            if (cfg.chassis_vel_start_iter > iterations - window) {
                throw std::runtime_error(
                    "chassis_vel_start_iter=" +
                    std::to_string(cfg.chassis_vel_start_iter) +
                    " plus the published window (" + std::to_string(window) +
                    ") exceeds refinement_iterations=" +
                    std::to_string(iterations) + " for source '" +
                    cfg.name + "'");
            }
        }

        return cfg;
    };

    input_cfg_ = parse_source(source_yaml, 0);

    // velocity_gain escapes the clamps; publish_period_s removes the dilution that
    // currently hides most of that. Together they compound into a published step of
    // gain*v*publish_period_s, which is dynamically infeasible for every saturated
    // joint. Refuse the combination instead of publishing it.
    if (input_cfg_.velocity_gain > 1.0 && publish_period_s_ > 0.0) {
        throw std::runtime_error(
            "velocity_gain=" + std::to_string(input_cfg_.velocity_gain) +
            " with publish_period_s=" + std::to_string(publish_period_s_) +
            " is refused: velocity_gain is applied after the clamps, and once the "
            "publish grid matches the downstream period the dilution that used to "
            "absorb it is gone. Set velocity_gain to 1.0 and raise "
            "iteration_step_scale instead.");
    }

    // Log configuration
    LOG_INFO("Loaded whole_body config from: %s", config_yaml_path.c_str());
    LOG_INFO("  global: dt=%.3fs, %s→%s, vehicle_offset=[%.3f,%.3f]",
             time_step_, base_frame_id_.c_str(), map_frame_id_.c_str(),
             base_link_to_vehicle_x_, base_link_to_vehicle_y_);
    LOG_INFO("  global: publish_velocity=%s, rm_ctrn=%s, smoothing=%s",
             publish_velocity_ ? "yes" : "no",
             use_rm_ctrn_base_joints_ ? "yes" : "no",
             enable_trajectory_smoothing_ ? "yes" : "no");
    LOG_INFO("  global: exec_step=%.4fs (rollout integration + publish grid%s), "
             "wall dt=%.4fs",
             exec_step_s_,
             publish_period_s_ > 0.0 ? "" : "; publish_period_s unset -> = time_step",
             time_step_);
    LOG_INFO("  global: chassis_yaw_follow_hand_midpoint=%s",
             chassis_yaw_follow_hand_midpoint_ ? "yes" : "no");
    if (lazy_base_enable_) {
        const auto& lb = lazy_base_options_;
        LOG_INFO("  global: lazy_base=yes delta_xy=%.4fm delta_theta=%.4frad "
                 "zeta=%.2f f_n=%.2fHz max_gap=%.3fm alternate=%s",
                 lb.delta_xy_m, lb.delta_theta_rad, lb.damping_ratio,
                 lb.natural_freq_hz, lb.max_gap_m,
                 lazy_base_alternate_ ? "yes" : "no");
        LOG_INFO("  global: lazy_base persist_across_ticks=%s drift_correction_gain=%.3f",
                 lazy_base_persist_across_ticks_ ? "yes" : "no",
                 lazy_base_drift_correction_gain_);
    } else {
        LOG_INFO("  global: lazy_base=no");
    }
    if (baselink_target_pose_enable_) {
        LOG_INFO("  global: baselink_target_pose=yes topic=%s stale_timeout=%.2fs "
                 "(arms always fixed-base while a fresh target is available)",
                 baselink_target_pose_topic_.c_str(),
                 baselink_target_pose_stale_timeout_s_);
    } else {
        LOG_INFO("  global: baselink_target_pose=no");
    }
    LOG_INFO("  global: mpc_trajectory=%s, body_state=%s",
             mpc_trajectory_topic_.c_str(), body_state_topic_.c_str());
    LOG_INFO("  global: full_wbc_mpc_trajectory=%s (untrimmed, unsmoothed)",
             full_wbc_mpc_trajectory_topic_.c_str());
    LOG_INFO("  Loaded input source:");
    {
        const auto& cfg = input_cfg_;
        LOG_INFO("    %s: pose=%s gripper=%s",
                 cfg.name.c_str(),
                 cfg.target_pose_topic.c_str(), cfg.target_gripper_topic.c_str());
        LOG_INFO("         gain=%.2f step_scale=%.2f x_scale=%.3f y_scale=%.3f yaw_scale=%.3f "
                 "iter=%s(%d) keep_hand=%s traj=%s(last_m=%d)",
                 cfg.velocity_gain, cfg.iteration_step_scale, cfg.base_x_jacobian_scale, cfg.base_y_jacobian_scale, cfg.base_yaw_jacobian_scale,
                 cfg.enable_iterative_refinement ? "yes" : "no", cfg.refinement_iterations,
                 cfg.keep_unspecified_hand_at_current_pose ? "yes" : "no",
                 cfg.publish_iteration_trajectory ? "yes" : "no",
                 cfg.publish_last_m_points);
        LOG_INFO("         weights: collision=%.2f tracking=%.2f reference=%.2f",
                 cfg.collision_avoidance_weight, cfg.tracking_weight, cfg.reference_weight);
        LOG_INFO("         feedforward: lead=%.3fs (0=off) clamp=%.2fm/s,%.2frad/s alpha=%.2f",
                 cfg.feedforward_lead_time_s,
                 cfg.feedforward_max_linear_mps, cfg.feedforward_max_angular_radps,
                 cfg.feedforward_filter_alpha);
    }

    auto solver_options = std::make_shared<ik::JacobianOptions>();
    solver_options->model = RobotModelOptions{urdf_path_, config_yaml_path_};
    solver_options->iterations = input_cfg_.refinement_iterations;
    solver_options->integration_dt = exec_step_s_;
    solver_options->lazy_base_dt = time_step_;
    solver_options->velocity_gain = input_cfg_.velocity_gain;
    solver_options->lazy_base = lazy_base_enable_;
    solver_options->alternate = lazy_base_alternate_;
    solver_options->alternate_period = lazy_base_alternate_period_;
    solver_options->persist_lazy_base = lazy_base_persist_across_ticks_;
    solver_options->drift_correction_gain = lazy_base_drift_correction_gain_;
    solver_options->lazy_options = lazy_base_options_;
    solver_ = std::make_unique<ik::JacobianWbcSolver>();
    const auto initialized = solver_->init({"jacobian_wbc", solver_options});
    if (initialized.status != ik::SolverStatus::Ready) {
        throw std::runtime_error("Jacobian Solver initialization failed: " + initialized.message);
    }
    model_description_ = std::dynamic_pointer_cast<const ik::JacobianModelDescription>(
        initialized.model_description);
    if (!model_description_) throw std::runtime_error("Jacobian model description missing");
    {
        auto& cfg = input_cfg_;
        cfg.joint_jacobian_scale = ResolveJointJacobianScale(
            model_description_->joint_names,
            cfg.joint_jacobian_scale_by_name,
            cfg.name);
        for (const auto& [joint_name, value] : cfg.joint_jacobian_scale_by_name) {
            LOG_INFO("    [%s] joint scale: %s=%.4f", cfg.name.c_str(),
                     joint_name.c_str(), value);
        }
    }
    WbcPreprocessConfig preprocessing;
    preprocessing.map_frame_id_ = map_frame_id_;
    preprocessing.left_end_effector_link_ = left_end_effector_link_;
    preprocessing.right_end_effector_link_ = right_end_effector_link_;
    preprocessing.body_state_topic_ = body_state_topic_;
    preprocessing.exec_step_s_ = exec_step_s_;
    preprocessing.realtime_reference_stale_timeout_s_ = realtime_reference_stale_timeout_s_;
    preprocessing.realtime_reference_max_xy_jump_m_ = realtime_reference_max_xy_jump_m_;
    preprocessing.baselink_target_pose_stale_timeout_s_ = baselink_target_pose_stale_timeout_s_;
    preprocessing.target_stale_timeout_s_ = target_stale_timeout_s_;
    preprocessing.chassis_yaw_follow_hand_midpoint_ = chassis_yaw_follow_hand_midpoint_;
    preprocessing.realtime_reference_enable_ = realtime_reference_enable_;
    preprocessing.realtime_reference_overrides_yaw_ = realtime_reference_overrides_yaw_;
    preprocessing.realtime_reference_require_map_frame_ = realtime_reference_require_map_frame_;
    preprocessing.baselink_target_pose_enable_ = baselink_target_pose_enable_;
    preprocessing.lazy_base_enable_ = lazy_base_enable_;
    preprocessing.input_cfg_ = input_cfg_;
    preprocess_ = std::make_shared<ik::Preprocess>(ik::loadFifoOptions(YAML::LoadFile(config_yaml_path)));
    preprocess_->declareSolverRequirements("jacobian", initialized.capabilities.requirements);
    preprocess_->attach("jacobian", std::make_shared<WbcPreprocess>(preprocessing, model_description_));

    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_, this);

    // Three MutuallyExclusive callback groups:
    //   cb_group_     → solve timer (may run concurrently with other groups)
    //   sub_cb_group_ → input subscriptions (body_state, target_pose, target_gripper)
    //                   serialised within group for message decoding
    //   cloud_cb_group_ → point cloud subscription (isolated to prevent TF lookup
    //                     blocking from delaying critical input callbacks)
    // Preprocess owns and locks all received data across callback groups.
    cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    sub_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    cloud_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

    auto sub_opts = rclcpp::SubscriptionOptions();
    sub_opts.callback_group = sub_cb_group_;

    body_state_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        body_state_topic_, rclcpp::SensorDataQoS(),
        std::bind(&WholeBodyIKDeployNode::OnBodyState, this, std::placeholders::_1), sub_opts);
    if (realtime_reference_enable_) {
        realtime_reference_sub_ = create_subscription<sensor_msgs::msg::JointState>(
            realtime_reference_topic_, rclcpp::QoS(1).best_effort(),
            std::bind(&WholeBodyIKDeployNode::OnRealtimeReference, this, std::placeholders::_1),
            sub_opts);
        LOG_INFO("Realtime reference enabled: topic=%s timeout=%.3fs require_map_frame=%s",
                 realtime_reference_topic_.c_str(), realtime_reference_stale_timeout_s_,
                 realtime_reference_require_map_frame_ ? "yes" : "no");
    } else {
        LOG_INFO("Realtime reference disabled");
    }

    // Point cloud subscription for environment avoidance (optional)
    // Uses dedicated callback group to prevent TF lookup blocking from affecting
    // time-critical input subscriptions (body_state, target_pose)
    if (!cloud_topic_.empty()) {
        auto cloud_opts = rclcpp::SubscriptionOptions();
        cloud_opts.callback_group = cloud_cb_group_;
        cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            cloud_topic_, rclcpp::SensorDataQoS(),
            [this](const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
                OnPointCloud(msg);
            },
            cloud_opts);
    }

    // Single pose + gripper subscription pair
    target_pose_sub_ =
        create_subscription<geometry_msgs::msg::PoseArray>(
            input_cfg_.target_pose_topic, rclcpp::QoS(1).best_effort(),
            [this](const geometry_msgs::msg::PoseArray::SharedPtr msg) {
                OnTargetPose(msg);
            },
            sub_opts);
    // Gripper: std_msgs/Float64MultiArray — [left, right], the same type the
    // analytic auto node uses on /model/target_gripper.
    target_gripper_sub_ =
        create_subscription<std_msgs::msg::Float64MultiArray>(
            input_cfg_.target_gripper_topic, rclcpp::QoS(1).best_effort(),
            [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
                OnTargetGripper(msg);
            },
            sub_opts);

    if (baselink_target_pose_enable_) {
        baselink_target_pose_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
            baselink_target_pose_topic_, rclcpp::QoS(1).best_effort(),
            [this](const geometry_msgs::msg::PoseArray::SharedPtr msg) {
                OnBaselinkTargetPose(msg);
            },
            sub_opts);
    }

    mpc_trajectory_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
        mpc_trajectory_topic_, 10);
    full_wbc_mpc_trajectory_pub_ =
        create_publisher<trajectory_msgs::msg::JointTrajectory>(
            full_wbc_mpc_trajectory_topic_, 10);

    // Create input snapshot publishers if enabled
    if (publish_iteration_inputs_) {
        target_pose_input_pub_ = create_publisher<geometry_msgs::msg::PoseArray>(
            "/target_pose_input", 10);
        body_state_input_pub_ = create_publisher<sensor_msgs::msg::JointState>(
            "/body_state_input", 10);
        tf_map_base_input_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>(
            "/tf_map_base_input", 10);
        // /ik_config_input: transient_local QoS so late subscribers immediately
        // receive the most recent config without waiting for the next publish
        auto qos = rclcpp::QoS(1).transient_local();
        ik_config_input_pub_ = create_publisher<std_msgs::msg::String>(
            "/ik_config_input", qos);
    }

    solve_timer_ = create_wall_timer(
        std::chrono::duration<double>(time_step_),
        std::bind(&WholeBodyIKDeployNode::SolveAndPublish, this),
        cb_group_);

    LOG_INFO("Trajectory smoothing: %s (max_iter=%d)",
             enable_trajectory_smoothing_ ? "enabled" : "disabled",
             smoothing_max_iterations_);
    if (enable_trajectory_smoothing_) {
        LOG_INFO("  Accel limits: base=[%.2f, %.2f, %.2f], Waist=[%.2f, %.2f, %.2f], arms=%.2f",
                 acceleration_limits_[0], acceleration_limits_[1], acceleration_limits_[2],
                 acceleration_limits_[3], acceleration_limits_[4], acceleration_limits_[5],
                 acceleration_limits_[6]);
    }

    LOG_INFO("Deploy node ready");
}

}
