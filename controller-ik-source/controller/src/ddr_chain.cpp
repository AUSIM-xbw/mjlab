#include "ddr_chain.h"
#include "piecewise_trajectory_decoder.h"
#include "rotation_reference_filter.h"
#include "safe_publish.h"

#include "mpc_base/mpc_solver.h" //add mpc_base
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <algorithm>
#include <cmath>
#include <chrono>

DdrChain::DdrChain(const DdrParams& params,
                   const DdrPubHandles& pubs,
                   rclcpp::Clock::SharedPtr clock,
                   rclcpp::Logger logger,
                   WorkChainStateMachine& state_machine,
                   std::atomic<int>& chassis_goal_deadzone_scale_x10,
                   std::function<void()> on_transition)
    : p_(params), pubs_(pubs), clock_(clock), logger_(logger),
      state_machine_(state_machine),
      chassis_goal_deadzone_scale_x10_(chassis_goal_deadzone_scale_x10),
      pure_rotation_steer_policy_(params.pure_rotation_steer_lock_enabled),
      on_transition_(on_transition) {
    xref = Eigen::Matrix<double, 4, 500>::Zero(4, 500);
    last_output = output = dref = Eigen::Matrix<double, 2, 500>::Zero(2, 500);
    current_output = Eigen::Vector2d::Zero();
    for (int i = 0; i < p_.delay_num; i++) output_buff.push_back(Eigen::Vector2d::Zero());
    ddr_new_traj_.setRes(p_.state_seq_res, p_.integral_appr_resInt);

    // mpc_base solver: state x=[x,y,theta] (3), control u=[v,omega] (2).
    // The QP covers the steps after the delay-compensation window, so the
    // horizon handed to mpc_base is N_eff = T - delay_num (matches the legacy
    // solveMPCV layout, which never put the delay steps into the QP).
    const int N_eff = p_.T - p_.delay_num;

    // Placeholder LTI model; overwritten every solve via setTimeVaryingModel.
    Eigen::MatrixXd A0 = Eigen::Matrix3d::Identity();
    Eigen::MatrixXd B0 = Eigen::MatrixXd::Zero(3, 2);

    // No state box in the legacy QP -> use wide-open bounds.
    Eigen::VectorXd x_lo = Eigen::VectorXd::Constant(3, -1e9);
    Eigen::VectorXd x_hi = Eigen::VectorXd::Constant(3, 1e9);
    Eigen::VectorXd u_lo(2), u_hi(2);
    u_lo << -p_.max_speed, -p_.max_omega;
    u_hi << p_.max_speed, p_.max_omega;

    // Weights. Legacy cost on the velocity control is
    //   (R[0]+Q[2])*v^2 - 2*Q[2]*dref*v  ==  R[0]*v^2 + Q[2]*(v-dref)^2 (+const).
    // mpc_base offers only R*(u-u_ref)^2, so fold both terms into an
    // equivalent single tracking term: weight R[0]+Q[2], reference scaled so
    // the linear term matches. With Q[2]=0 this degenerates to plain |v|
    // regularization (u_ref=0), exactly as today.
    mpc_base::MpcWeights w;
    w.Q = Eigen::Vector3d(p_.Q[0], p_.Q[1], p_.Q[3]);  // [x, y, theta]
    w.R = Eigen::Vector2d(p_.R[0] + p_.Q[2], p_.R[1]);
    w.Rd = Eigen::Vector2d(p_.Rd[0], p_.Rd[1]);

    ddr_solver_.emplace(N_eff, p_.dt, A0, B0, x_lo, x_hi, u_lo, u_hi, w);
    // Keep OSQP behavior aligned with mpc_old ddr_chain.
    mpc_base::OsqpSolver::Settings ddr_osqp_settings;
    ddr_osqp_settings.verbosity = false;
    ddr_osqp_settings.warm_start = true;
    ddr_osqp_settings.abs_tolerance = 1e-6;
    ddr_osqp_settings.rel_tolerance = 1e-6;
    ddr_osqp_settings.max_iteration = 30000;
    ddr_solver_->setSolverSettings(ddr_osqp_settings);

    // Δu rate-limit constraints: |u_k - u_{k-1}| <= [max_cv, max_comega]
    // z layout: [x_1..x_N, u_0..u_{N-1}], u_off = N_eff * nx
    if (N_eff > 1 && (p_.max_cv > 0.0 || p_.max_comega > 0.0)) {
        const int nx = 3, nu = 2;
        const int nz = N_eff * nx + N_eff * nu;
        const int u_off = N_eff * nx;
        const int nc = (N_eff - 1) * nu;
        mpc_base::ExtraConstraint ec;
        ec.Cc.resize(nc, nz);
        ec.lb_c.resize(nc);
        ec.ub_c.resize(nc);
        std::vector<Eigen::Triplet<double>> trips;
        trips.reserve(nc * 2);
        for (int k = 1; k < N_eff; ++k) {
            for (int j = 0; j < nu; ++j) {
                const int row = (k - 1) * nu + j;
                trips.push_back({row, u_off + k * nu + j,       1.0});
                trips.push_back({row, u_off + (k - 1) * nu + j, -1.0});
                ec.lb_c(row) = (j == 0) ? -p_.max_cv : -p_.max_comega;
                ec.ub_c(row) = (j == 0) ?  p_.max_cv :  p_.max_comega;
            }
        }
        ec.Cc.setFromTriplets(trips.begin(), trips.end());
        ddr_solver_->setExtraConstraints(ec);
    }

    // Initialize FourWISKinematics solver
    mpc_controller::FourWISParams kinematics_params;
    kinematics_params.chassis_length = p_.chassis_length;
    kinematics_params.chassis_width = p_.chassis_width;
    kinematics_params.wheel_radius = p_.wheel_radius;
    kinematics_params.steer_limits = p_.steer_limits;
    kinematics_params.hub_velocity_direction_signs = p_.hub_velocity_direction_signs;
    kinematics_.reset(new mpc_controller::FourWISKinematics(kinematics_params));
}

bool DdrChain::validateTraj(const morphi_msgs::msg::NavPolyTraj::SharedPtr msg,
                            DdrRuntimeData& out, double& start_sec_out){
    {
        const auto state = state_machine_.snapshot().chain;
        if (state != WorkChainState::IDLE &&
            state != WorkChainState::DDR_ACTIVE) {
            RCLCPP_WARN(logger_,
                "[global traj] rejected: work_chain_state=%s is neither IDLE nor DDR_ACTIVE.",
                workChainStateName(state));
            return false;
        }
    }

    const double now_sec = clock_->now().seconds();
    const double global_ddr_start_time_ = msg->traj_start_time.sec + msg->traj_start_time.nanosec * 1e-9;
    if (now_sec - global_ddr_start_time_ > 1.0) {
        RCLCPP_WARN(logger_,
            "[global traj] rejected: now-traj_start_time=%.3f > 1.0s (start=%.6f, now=%.6f).",
            now_sec - global_ddr_start_time_, global_ddr_start_time_, now_sec);
        return false;
    }

    Eigen::Vector3d start_state(msg->start_position.x, msg->start_position.y, msg->start_position.z);
    Eigen::MatrixXd initstate(2, 3);
    initstate.col(0) << msg->init_p.x, msg->init_p.y;
    initstate.col(1) << msg->init_v.x, msg->init_v.y;
    initstate.col(2) << msg->init_a.x, msg->init_a.y;
    Eigen::MatrixXd finalstate(2, 3);
    finalstate.col(0) << msg->tail_p.x, msg->tail_p.y;
    finalstate.col(1) << msg->tail_v.x, msg->tail_v.y;
    finalstate.col(2) << msg->tail_a.x, msg->tail_a.y;

    Eigen::MatrixXd InnerPoints;
    InnerPoints.resize(2, msg->innerpoints.size());
    for(size_t i=0; i<msg->innerpoints.size(); i++){
        InnerPoints.col(i) << msg->innerpoints[i].x, msg->innerpoints[i].y;
    }
    Eigen::VectorXd t_pts(msg->t_pts.size());
    for(size_t i=0; i<msg->t_pts.size(); i++){
        t_pts[i] = msg->t_pts[i];
    }

    if (msg->use_piecewise_minco) {
        mpc_controller::DecodedPiecewiseTrajectory decoded;
        std::string decode_error;
        if (!mpc_controller::decodePiecewiseTrajectory(*msg, decoded, decode_error)) {
            RCLCPP_WARN(logger_, "[global traj] rejected piecewise payload: %s.",
                        decode_error.c_str());
            return false;
        }
        if (!ddr_new_traj_.setPiecewiseTrajectory(
                start_state, decoded.piece_times, decoded.coefficient_mats)) {
            RCLCPP_WARN(logger_, "[global traj] rejected invalid decoded piecewise trajectory.");
            return false;
        }
    } else {
        ddr_new_traj_.setTraj(start_state, initstate, finalstate, InnerPoints, t_pts);
    }

    const mpc_controller::RotationPhaseMetadata rotation_metadata{
        msg->has_start_rotation,
        msg->start_rotation_end_time,
        msg->has_terminal_rotation,
        msg->terminal_rotation_start_time};
    std::string rotation_error;
    const double trajectory_duration = ddr_new_traj_.get_traj_duration();
    if (!mpc_controller::validateRotationPhaseMetadata(
            rotation_metadata, trajectory_duration, rotation_error)) {
        RCLCPP_WARN(logger_, "[global traj] rejected rotation metadata: %s.",
                    rotation_error.c_str());
        return false;
    }

    sequencePub();
    ddr_new_traj_start_time_ = msg->traj_start_time.sec + msg->traj_start_time.nanosec * 1e-9;

    out.traj = ddr_new_traj_;
    out.duration = trajectory_duration;
    out.has_start_rotation = rotation_metadata.has_start_rotation;
    out.start_rotation_end_time = rotation_metadata.has_start_rotation
        ? rotation_metadata.start_rotation_end_time : 0.0;
    out.has_terminal_rotation = rotation_metadata.has_terminal_rotation;
    out.terminal_rotation_start_time = rotation_metadata.has_terminal_rotation
        ? rotation_metadata.terminal_rotation_start_time : 0.0;
    start_sec_out = ddr_new_traj_start_time_;
    return true;
}

void DdrChain::ingestPending(const DdrRuntimeData& data, double start_sec){
    pending_.set(data, start_sec);
    // Trajectory endpoint = state at total duration. getPstate returns (x, y, yaw).
    Eigen::Vector3d goal = pending_.traj.traj.getPstate(pending_.traj.duration);
    pending_.setGoal(goal.x(), goal.y(), goal.z());
}

void DdrChain::sequencePub(){
    sensor_msgs::msg::PointCloud2 globalMap_pcd;
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored_pcl_ptr(new pcl::PointCloud<pcl::PointXYZRGB>);
    pcl::PointXYZRGB pt;

    std::vector<Eigen::Vector4d> seq = ddr_new_traj_.get_state_sequence_();
    for(size_t i=0; i<seq.size(); i++){
        pt.x = seq[i].x();
        pt.y = seq[i].y();
        pt.z = 0.1;
        pt.r = 255;
        pt.g = 0;
        pt.b = 255;
        colored_pcl_ptr->points.push_back(pt);
    }
    colored_pcl_ptr->height = colored_pcl_ptr->points.size();
    colored_pcl_ptr->width = 1;
    pcl::toROSMsg(*colored_pcl_ptr, globalMap_pcd);
    globalMap_pcd.header.stamp = clock_->now();
    globalMap_pcd.header.frame_id = "world";
    safe_publish::safePublish(
        pubs_.sequence_pub, globalMap_pcd, logger_, "/mpc/sequence");
}

ActivateResult DdrChain::activateIfReady(double now_sec, bool has_odom){
    if (!pending_.ready(now_sec)) {
        return ActivateResult::NOT_READY;
    }
    if (!has_odom) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[state] DDR pending not activated: has_odom=0. pending abandoned");
        // Drop the overdue trajectory so a later odom recovery does not activate a stale plan
        // from its mid segment (sudden motion). Upstream must resend a fresh trajectory.
        pending_.reset();
        return ActivateResult::FAILED;
    }
    WorkChainState rejected_state = WorkChainState::IDLE;
    const bool activated = state_machine_.withLock([this, &rejected_state](auto& state) {
        if (!state.accepts(WorkChainState::DDR_ACTIVE)) {
            rejected_state = state.chain();
            return false;
        }
        running_ = pending_;
        chassis_goal_deadzone_scale_x10_.store(10, std::memory_order_relaxed);
        on_transition_();
        state.activateDdr();
        pending_.reset();
        return true;
    });
    if (!activated) {
        RCLCPP_WARN(logger_,
            "[state] skip DDR pending activation due to state mismatch: state=%d",
            static_cast<int>(rejected_state));
        pending_.reset();
        return ActivateResult::FAILED;
    }
    RCLCPP_INFO(logger_, "\033[34m[state] activate DDR pending success -> DDR_ACTIVE.\033[0m");
    return ActivateResult::ACTIVATED;
}

void DdrChain::tick(const DdrInput& input){
    (void)input;
    const auto ddr_t0 = std::chrono::steady_clock::now();
    getRefPoints(p_.T, p_.dt);
    if (just_transitioned_) { just_transitioned_ = false; return; }
    for (int i = 0; i < p_.T; i++){
        xref(0, i) = P[i].x;
        xref(1, i) = P[i].y;
        xref(3, i) = P[i].theta;
        dref(0, i) = P[i].v;
        dref(1, i) = P[i].w;
    }
    smooth_yaw();
    getCmd();

    // Publish the full control sequence as an atomic plan; the publish thread
    // picks the step for the current time and applies chassis IK + limits.
    auto plan = std::make_shared<DdrControlPlan>();
    plan->output = output.leftCols(p_.T);
    plan->num_steps = p_.T;
    plan->delay_num = p_.delay_num;
    plan->step_dt = p_.dt;
    plan->solve_time = clock_->now().seconds();
    plan->goal_x = running_.goal_x;
    plan->goal_y = running_.goal_y;
    plan->goal_yaw = running_.goal_yaw;
    plan->has_goal = running_.has_goal;
    {
        std::lock_guard<std::mutex> lk(plan_mutex_);
        current_plan_ = plan;
    }
    current_output = output.col(p_.delay_num);
    const auto ddr_t1 = std::chrono::steady_clock::now();
    const double ddr_total_ms = std::chrono::duration<double, std::milli>(ddr_t1 - ddr_t0).count();
    RCLCPP_INFO_THROTTLE(logger_, *clock_, 1000,
        "[ddr perf] solve+plan total=%.2fms num_steps=%d", ddr_total_ms, p_.T);
}

bool DdrChain::getActiveGoal(double& x, double& y, double& yaw) const {
    std::lock_guard<std::mutex> lk(plan_mutex_);
    if (!current_plan_ || !current_plan_->has_goal) return false;
    x = current_plan_->goal_x;
    y = current_plan_->goal_y;
    yaw = current_plan_->goal_yaw;
    return true;
}

void DdrChain::readControlInto(sensor_msgs::msg::JointState& body_cmd,
                               geometry_msgs::msg::Twist& cmd_vel,
                               const FeedbackSnapshot& fb) {
    std::shared_ptr<DdrControlPlan> plan;
    {
        std::lock_guard<std::mutex> lk(plan_mutex_);
        plan = current_plan_;
    }
    if (!plan || plan->num_steps <= 0) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "\033[33m[ddr publish] no plan available, skip this tick.\033[0m");
        return;
    }
    const double t_now = clock_->now().seconds();
    int idx = plan->delay_num +
        static_cast<int>(std::floor((t_now - plan->solve_time) / plan->step_dt));
    if (idx < 0) idx = 0;
    if (idx > plan->num_steps - 1) idx = plan->num_steps - 1;
    double v = plan->output(0, idx);
    double w = plan->output(1, idx);

    cmd_vel.linear.x = v;
    cmd_vel.linear.y = 0.0;
    cmd_vel.linear.z = 0.0;
    cmd_vel.angular.x = 0.0;
    cmd_vel.angular.y = 0.0;
    cmd_vel.angular.z = w;

    body_cmd.header.stamp = clock_->now();
    fillBodyCmdChassisFromVW(cmd_vel, body_cmd, fb);
}

void DdrChain::emergencyStop(){
    // 未被任何路径调用（MpcController::emergencyStop 当前为 no-op），仅保留零输出复位语义。
    current_output << 0.0, 0.0;
    running_.reset();
}

void DdrChain::normlize_theta(double &th){
    while (th > M_PI) th -= 2 * M_PI;
    while (th < -M_PI) th += 2 * M_PI;
}

void DdrChain::getLinearModel(const MPCState& s, Eigen::MatrixXd& A,
                              Eigen::MatrixXd& B, Eigen::VectorXd& C)
{
    B = Eigen::Matrix<double, 3, 2>::Zero();
    B(0, 0) = cos(s.theta) * p_.dt;
    B(1, 0) = sin(s.theta) * p_.dt;
    B(2, 1) = p_.dt;

    A = Eigen::Matrix3d::Identity();
    A(0, 2) = -B(1, 0) * s.v;
    A(1, 2) = B(0, 0) * s.v;

    C = Eigen::Vector3d::Zero();
    C(0) = -A(0, 2) * s.theta;
    C(1) = -A(1, 2) * s.theta;
}

void DdrChain::stateTrans(MPCState& s, double a, double yaw_dot)
{
    if (yaw_dot >= p_.max_omega)
    {
        yaw_dot = p_.max_omega;
    }
    else if (yaw_dot <= -p_.max_omega)
    {
        yaw_dot = -p_.max_omega;
    }
    if (s.v >= p_.max_speed)
    {
        s.v = p_.max_speed;
    }
    else if (s.v <= p_.min_speed)
    {
        s.v = p_.min_speed;
    }

    s.x = s.x + a * cos(s.theta) * p_.dt;
    s.y = s.y + a * sin(s.theta) * p_.dt;
    s.theta = s.theta + yaw_dot * p_.dt;
    s.v = a;
}

void DdrChain::predictMotion(void)
{
    xbar[0] = solve_input_state_;

    MPCState temp = solve_input_state_;
    for (int i = 1; i < p_.T + 1; i++)
    {
        stateTrans(temp, output(0, i - 1), output(1, i - 1));
        xbar[i] = temp;
    }
}

void DdrChain::predictMotion(MPCState* b)
{
    b[0] = xbar[0];

    Eigen::MatrixXd Ax;
    Eigen::MatrixXd Bx;
    Eigen::MatrixXd Cx;
    Eigen::MatrixXd xnext;
    MPCState temp = xbar[0];

    for (int i = 1; i < p_.T + 1; i++)
    {
        Bx = Eigen::Matrix<double, 3, 2>::Zero();
        Bx(0, 0) = cos(xbar[i - 1].theta) * p_.dt;
        Bx(1, 0) = sin(xbar[i - 1].theta) * p_.dt;
        Bx(2, 1) = p_.dt;

        Ax = Eigen::Matrix3d::Identity();
        Ax(0, 2) = -Bx(1, 0) * xbar[i - 1].v;
        Ax(1, 2) = Bx(0, 0) * xbar[i - 1].v;

        Cx = Eigen::Vector3d::Zero();
        Cx(0) = -Ax(0, 2) * xbar[i - 1].theta;
        Cx(1) = -Ax(1, 2) * xbar[i - 1].theta;
        xnext = Ax * Eigen::Vector3d(temp.x, temp.y, temp.theta) +
                Bx * Eigen::Vector2d(output(0, i - 1), output(1, i - 1)) + Cx;
        temp.x = xnext(0);
        temp.y = xnext(1);
        temp.theta = xnext(2);
        b[i] = temp;
    }
}

void DdrChain::smooth_yaw(void)
{
    double dyaw = xref(3, 0) - solve_input_state_.theta;

    while (dyaw >= M_PI / 2)
    {
        xref(3, 0) -= M_PI * 2;
        dyaw = xref(3, 0) - solve_input_state_.theta;
    }
    while (dyaw <= -M_PI / 2)
    {
        xref(3, 0) += M_PI * 2;
        dyaw = xref(3, 0) - solve_input_state_.theta;
    }

    for (int i = 0; i < p_.T - 1; i++)
    {
        dyaw = xref(3, i + 1) - xref(3, i);
        while (dyaw >= M_PI / 2)
        {
            xref(3, i + 1) -= M_PI * 2;
            dyaw = xref(3, i + 1) - xref(3, i);
        }
        while (dyaw <= -M_PI / 2)
        {
            xref(3, i + 1) += M_PI * 2;
            dyaw = xref(3, i + 1) - xref(3, i);
        }
    }
}

void DdrChain::getCmd(void)
{
    int iter;
    Last_plan_time = clock_->now().seconds();
    for (iter = 0; iter < p_.max_iter; iter++)
    {
        predictMotion();
        last_output = output;
        solveMPCV();
        double du = 0;
        for (int i = 0; i < output.cols(); i++)
        {
            du = du + fabs(output(0, i) - last_output(0, i)) + fabs(output(1, i) - last_output(1, i));
        }
        if (clock_->now().seconds() - Last_plan_time > p_.max_mpc_time)
        {
            break;
        }
    }
    mpc_controller::filterRotationReferenceLinearVelocity(
        output, start_rotation_reference_mask_,
        terminal_rotation_reference_mask_, p_.delay_num);
    predictMotion(xopt);

    nav_msgs::msg::Path path;
    path.header.frame_id = "world";
    path.header.stamp = clock_->now();
    geometry_msgs::msg::PoseStamped pose;
    for (int i = 0; i < p_.T; i++){
        pose.pose.position.x = xopt[i].x;
        pose.pose.position.y = xopt[i].y;
        pose.pose.position.z = 0;
        tf2::Quaternion q;
        q.setRPY(0, 0, xopt[i].theta);
        pose.pose.orientation.x = q.x();
        pose.pose.orientation.y = q.y();
        pose.pose.orientation.z = q.z();
        pose.pose.orientation.w = q.w();
        path.poses.push_back(pose);
    }
    safe_publish::safePublish(pubs_.cmd_path_pub, path, logger_, "/mpc/cmd_path");

    if (p_.delay_num > 0)
    {
        output_buff.erase(output_buff.begin());
        output_buff.push_back(Eigen::Vector2d(output(0, p_.delay_num), output(1, p_.delay_num)));
    }
}

void DdrChain::solveMPCV(void)
{
    const int N_eff = p_.T - p_.delay_num;

    // Build per-step LTV model from current xbar prediction.
    std::vector<Eigen::MatrixXd> A_seq(N_eff), B_seq(N_eff);
    std::vector<Eigen::VectorXd> C_seq(N_eff);
    for (int k = 0; k < N_eff; ++k) {
        getLinearModel(xbar[k + p_.delay_num], A_seq[k], B_seq[k], C_seq[k]);
    }

    // Build reference matrices.
    // x_ref: [x, y, theta] × N_eff; u_ref: [v, omega] × N_eff.
    // Velocity tracking: original cost is R[0]*v^2 + Q[2]*(v-dref)^2,
    // equivalent to (R[0]+Q[2])*(v - Q[2]*dref/(R[0]+Q[2]))^2.
    Eigen::MatrixXd x_ref(3, N_eff), u_ref(2, N_eff);
    const double r_v = p_.R[0] + p_.Q[2];
    for (int k = 0; k < N_eff; ++k) {
        const int j = k + p_.delay_num;
        x_ref(0, k) = xref(0, j);
        x_ref(1, k) = xref(1, j);
        x_ref(2, k) = xref(3, j);   // theta is row 3 in xref
        u_ref(0, k) = (r_v > 0.0) ? (p_.Q[2] * dref(0, j) / r_v) : 0.0;
        u_ref(1, k) = 0.0;
    }

    Eigen::Vector3d x0(xbar[p_.delay_num].x,
                       xbar[p_.delay_num].y,
                       xbar[p_.delay_num].theta);

    Eigen::MatrixXd x_opt, u_opt;
    ddr_solver_->setTimeVaryingModel(A_seq, B_seq, C_seq);
    const auto st = ddr_solver_->solve(x0, x_ref, u_ref, x_opt, u_opt);
    if (st != mpc_base::MpcStatus::kSuccess) return;

    for (int i = 0; i < p_.delay_num; ++i) {
        output.col(i) = output_buff[i];
    }
    for (int k = 0; k < N_eff; ++k) {
        output(0, k + p_.delay_num) = u_opt(0, k);
        output(1, k + p_.delay_num) = u_opt(1, k);
    }
}

void DdrChain::getRefPoints(const int T, double dt){
    P.clear();
    TrajPoint tp;
    double t_cur = clock_->now().seconds() - running_.start_time_sec;
    int j = 0;

    const mpc_controller::RotationPhaseMetadata rotation_metadata{
        running_.traj.has_start_rotation,
        running_.traj.start_rotation_end_time,
        running_.traj.has_terminal_rotation,
        running_.traj.terminal_rotation_start_time};
    mpc_controller::buildRotationReferenceMasks(
        t_cur, T, dt, p_.delay_num, rotation_metadata,
        start_rotation_reference_mask_, terminal_rotation_reference_mask_);

    geometry_msgs::msg::PoseStamped ref_v;
    auto current_a = running_.traj.traj.getAstate(std::min(clock_->now().seconds() - running_.start_time_sec, running_.traj.duration));
    auto current_v = running_.traj.traj.getVstate(std::min(clock_->now().seconds() - running_.start_time_sec, running_.traj.duration));
    auto current_p = running_.traj.traj.getPstate(std::min(clock_->now().seconds() - running_.start_time_sec, running_.traj.duration));
    ref_v.header.stamp = clock_->now();
    ref_v.header.frame_id = "world";
    ref_v.pose.position.x = current_p.x();
    ref_v.pose.position.y = current_p.y();
    ref_v.pose.position.z = current_p.z();
    ref_v.pose.orientation.w = current_v.x();
    ref_v.pose.orientation.x = current_v.y();
    ref_v.pose.orientation.y = current_a.x();
    ref_v.pose.orientation.z = current_a.y();
    safe_publish::safePublish(
        pubs_.ref_vel_pub, ref_v, logger_, "/mpc/Ref_velocity");

    if (t_cur > running_.traj.duration + 1.0){
        // 过 duration+1：底盘目标死区放大（当前 DDR 在此拍即切 IDLE，has_goal 随即为 false，
        // 死区放大暂时用不上；保留写法，为将来 DDR 改用其它方式退出链路时预留生效可能）。
        chassis_goal_deadzone_scale_x10_.store(200, std::memory_order_relaxed);
        state_machine_.withLock([this](auto& state) {
            on_transition_();
            just_transitioned_ = true;
            state.finishToIdle(false);
            std_msgs::msg::Int8 finish_sign;
            finish_sign.data = 1;
            safe_publish::safePublish(
                pubs_.finish_sign_pub, finish_sign, logger_, "/mpc_finish_sign");
        });
    }
    for (double temp_t = t_cur + dt; j < T; j++, temp_t += dt){
        if (temp_t <= running_.traj.duration){
            Eigen::Vector3d curP = running_.traj.traj.getPstate(temp_t);
            Eigen::Vector2d curV = running_.traj.traj.getVstate(temp_t);
            Eigen::Vector2d curA = running_.traj.traj.getAstate(temp_t);

            tp.v = curV.y();
            tp.x = curP.x();
            tp.y = curP.y();
            tp.a = curA.y();
            tp.theta = curP.z();
            normlize_theta(tp.theta);
            tp.w = curV.x();
            P.push_back(tp);
        }
        else{
            Eigen::Vector3d curP = running_.traj.traj.getPstate(running_.traj.duration);
            Eigen::Vector2d curV = running_.traj.traj.getVstate(running_.traj.duration);
            Eigen::Vector2d curA = running_.traj.traj.getAstate(running_.traj.duration);

            tp.v = curV.y();
            tp.x = curP.x();
            tp.y = curP.y();
            tp.a = curA.y();
            tp.theta = curP.z();
            normlize_theta(tp.theta);
            tp.w = curV.x();
            P.push_back(tp);
        }
    }

    nav_msgs::msg::Path path;
    path.header.frame_id = "map";
    path.header.stamp = clock_->now();
    for (size_t i = 0; i < P.size(); i++){
        geometry_msgs::msg::PoseStamped pose;
        pose.header.frame_id = "map";
        pose.header.stamp = clock_->now();
        pose.pose.position.x = P[i].x;
        pose.pose.position.y = P[i].y;
        pose.pose.position.z = 0;
        tf2::Quaternion q;
        q.setRPY(0, 0, P[i].theta);
        pose.pose.orientation.x = q.x();
        pose.pose.orientation.y = q.y();
        pose.pose.orientation.z = q.z();
        pose.pose.orientation.w = q.w();
        path.poses.push_back(pose);
    }
    safe_publish::safePublish(pubs_.ref_path_pub, path, logger_, "/mpc/Ref_path");
}

void DdrChain::fillBodyCmdChassisFromVW(
    const geometry_msgs::msg::Twist& cmd_vel,
    sensor_msgs::msg::JointState& body_cmd,
    const FeedbackSnapshot& fb) {
    const auto& body_state_pos_map = fb.body_state_pos;
    if (body_cmd.position.size() != body_cmd.name.size()) {
        body_cmd.position.resize(body_cmd.name.size(), 0.0);
    }
    if (body_cmd.velocity.size() != body_cmd.name.size()) {
        body_cmd.velocity.resize(body_cmd.name.size(), 0.0);
    }

    std::unordered_map<std::string, size_t> body_index;
    body_index.reserve(body_cmd.name.size() + 8);
    for (size_t i = 0; i < body_cmd.name.size(); ++i) {
        body_index[body_cmd.name[i]] = i;
    }

    auto ensure_joint_exists = [&](const std::string& joint_name) {
        if (body_index.find(joint_name) != body_index.end()) {
            return;
        }
        body_cmd.name.push_back(joint_name);
        body_cmd.position.push_back(0.0);
        body_cmd.velocity.push_back(0.0);
        body_index[joint_name] = body_cmd.name.size() - 1;
    };

    for (size_t i = 0; i < 4; ++i) {
        ensure_joint_exists(kSteerJointNames[i]);
        ensure_joint_exists(kHubJointNames[i]);
    }

    // Prepare chassis velocity command for kinematics solver
    const double clipped_vx = std::clamp(cmd_vel.linear.x, -p_.vx_limit, p_.vx_limit);
    const double clipped_vy = std::clamp(cmd_vel.linear.y, -p_.vy_limit, p_.vy_limit);
    const double clipped_omega = std::clamp(cmd_vel.angular.z, -p_.omega_z_limit, p_.omega_z_limit);

    mpc_controller::ChassisVelocity chassis_cmd;
    chassis_cmd.vx = clipped_vx;
    chassis_cmd.vy = clipped_vy;
    chassis_cmd.omega = clipped_omega * p_.omega_z_direction_sign;

    // Solve inverse kinematics with angle continuity
    mpc_controller::FourWISResult ik_result = kinematics_->solveWithContinuity(chassis_cmd, last_steer_position_rad_);

    const auto canonical_rotation = pure_rotation_steer_policy_.update(
        chassis_cmd.vx, chassis_cmd.vy, chassis_cmd.omega,
        p_.chassis_length, p_.chassis_width, p_.wheel_radius,
        p_.hub_velocity_direction_signs);
    if (canonical_rotation) {
        for (size_t i = 0; i < 4; ++i) {
            const auto steer_it = body_index.find(kSteerJointNames[i]);
            const auto hub_it = body_index.find(kHubJointNames[i]);
            if (steer_it == body_index.end() || hub_it == body_index.end()) continue;

            const double target = canonical_rotation->steer_targets[i];
            const double effective_current = body_state_pos_map.count(kSteerJointNames[i])
                ? body_state_pos_map.at(kSteerJointNames[i])
                : last_steer_position_rad_[i];
            // Steer joints are finite-range joints: do not wrap this physical
            // error across +/-pi. Suppress the old branch's D term on entry.
            const double error = target - effective_current;
            const double error_delta = canonical_rotation->lock_entry
                ? 0.0 : error - last_steer_position_error_rad_[i];
            const double steer_velocity = std::clamp(
                p_.steer_vel_ctrl_kp * error + p_.steer_vel_ctrl_kd * error_delta,
                -p_.steer_max_velocity_rad_s, p_.steer_max_velocity_rad_s);

            body_cmd.position[steer_it->second] = target;
            body_cmd.velocity[steer_it->second] = steer_velocity;
            body_cmd.position[hub_it->second] = 0.0;
            body_cmd.velocity[hub_it->second] = canonical_rotation->hub_velocities[i];
            last_steer_position_rad_[i] = target;
            last_steer_position_error_rad_[i] = error;
        }
        has_steer_target_history_ = true;
        return;
    }

    // Static case: apply PD control to hold current position
    if (ik_result.is_static) {
        for (size_t i = 0; i < 4; ++i) {
            const auto steer_it = body_index.find(kSteerJointNames[i]);
            const auto hub_it = body_index.find(kHubJointNames[i]);
            if (steer_it == body_index.end() || hub_it == body_index.end()) continue;

            const double target = last_steer_position_rad_[i];
            const double effective_current = body_state_pos_map.count(kSteerJointNames[i]) ?
                body_state_pos_map.at(kSteerJointNames[i]) : last_steer_position_rad_[i];
            const double error = normalizeAngle(target - effective_current);
            const double error_delta = error - last_steer_position_error_rad_[i];
            double steer_vel = p_.steer_vel_ctrl_kp * error + p_.steer_vel_ctrl_kd * error_delta;
            const double target_delta = has_steer_target_history_ ?
                normalizeAngle(target - last_steer_position_rad_[i]) : 0.0;
            if (std::abs(target_delta) <= p_.steer_static_hold_target_delta_threshold &&
                std::abs(error) <= p_.steer_static_hold_error_deadband) {
                steer_vel = 0.0;
            }
            steer_vel = std::clamp(steer_vel, -p_.steer_max_velocity_rad_s, p_.steer_max_velocity_rad_s);
            last_steer_position_error_rad_[i] = error;

            body_cmd.position[steer_it->second] = target;
            body_cmd.velocity[steer_it->second] = steer_vel;
            body_cmd.position[hub_it->second] = 0.0;
            body_cmd.velocity[hub_it->second] = 0.0;
        }
        has_steer_target_history_ = true;
        return;
    }

    // Dynamic case: apply IK result with PD control for steering
    for (size_t i = 0; i < 4; ++i) {
        const auto steer_it = body_index.find(kSteerJointNames[i]);
        const auto hub_it = body_index.find(kHubJointNames[i]);
        if (steer_it == body_index.end() || hub_it == body_index.end()) continue;

        const double target_steer = ik_result.wheels[i].steer_angle_rad;
        const double target_hub_vel = ik_result.wheels[i].hub_velocity_rad_s;

        // PD control for steering angle
        const double effective_current = body_state_pos_map.count(kSteerJointNames[i]) ?
            body_state_pos_map.at(kSteerJointNames[i]) : last_steer_position_rad_[i];
        const double error = normalizeAngle(target_steer - effective_current);
        const double error_delta = error - last_steer_position_error_rad_[i];
        double steer_vel = p_.steer_vel_ctrl_kp * error + p_.steer_vel_ctrl_kd * error_delta;
        const double target_delta = has_steer_target_history_ ?
            normalizeAngle(target_steer - last_steer_position_rad_[i]) : 0.0;
        if (std::abs(target_delta) <= p_.steer_static_hold_target_delta_threshold &&
            std::abs(error) <= p_.steer_static_hold_error_deadband) {
            steer_vel = 0.0;
        }
        steer_vel = std::clamp(steer_vel, -p_.steer_max_velocity_rad_s, p_.steer_max_velocity_rad_s);
        last_steer_position_error_rad_[i] = error;

        // Fill command
        body_cmd.position[steer_it->second] = target_steer;
        body_cmd.velocity[steer_it->second] = steer_vel;
        body_cmd.position[hub_it->second] = 0.0;
        body_cmd.velocity[hub_it->second] = target_hub_vel;

        // Update history
        last_steer_position_rad_[i] = target_steer;
    }

    has_steer_target_history_ = true;
}

void DdrChain::idleChassisHold(sensor_msgs::msg::JointState& body_cmd,
                               geometry_msgs::msg::Twist& cmd_vel,
                               const FeedbackSnapshot& fb) {
    const auto& body_state_pos_map = fb.body_state_pos;
    body_cmd.header.stamp = clock_->now();
    auto append_chassis_joint = [&](const std::string& joint_name) {
        body_cmd.name.push_back(joint_name);
        const auto it = body_state_pos_map.find(joint_name);
        body_cmd.position.push_back((it != body_state_pos_map.end()) ? it->second : 0.0);
        body_cmd.velocity.push_back(0.0);
    };
    for (const auto& n : kSteerJointNames) append_chassis_joint(n);
    for (const auto& n : kHubJointNames) append_chassis_joint(n);

    cmd_vel = geometry_msgs::msg::Twist();
}
