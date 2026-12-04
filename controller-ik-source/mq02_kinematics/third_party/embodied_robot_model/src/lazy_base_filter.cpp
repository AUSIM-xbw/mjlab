#include "embodied_robot_model/lazy_base_filter.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace embodied_robot_model {

namespace {

// 状态切换判定的浮点容差。原实现为硬编码常量，未对外暴露。
constexpr double kStateTransitionEpsilon = 1.0e-6;

// 防止除以零的通用下限。
constexpr double kMinMagnitude = 1.0e-12;

void ValidateNonNegative(const double value, const char* name)
{
    if (!std::isfinite(value) || value < 0.0) {
        throw std::invalid_argument(std::string(name) + " must be finite and non-negative");
    }
}

void ValidatePositive(const double value, const char* name)
{
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(std::string(name) + " must be finite and positive");
    }
}

double WrapAngle(double angle)
{
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
}

}  // namespace

void LazyBaseFilter::Configure(const LazyBaseOptions& options)
{
    ValidateNonNegative(options.delta_xy_m, "delta_xy_m");
    ValidateNonNegative(options.delta_theta_rad, "delta_theta_rad");
    ValidateNonNegative(options.xy_enter_m, "xy_enter_m");
    ValidateNonNegative(options.yaw_enter_rad, "yaw_enter_rad");
    if (options.xy_enter_m < options.delta_xy_m) {
        throw std::invalid_argument(
            "xy_enter_m must be >= delta_xy_m, otherwise the hysteresis band is "
            "inverted and the axis chatters at the deadzone boundary");
    }
    if (options.yaw_enter_rad < options.delta_theta_rad) {
        throw std::invalid_argument(
            "yaw_enter_rad must be >= delta_theta_rad, otherwise the hysteresis band "
            "is inverted and the axis chatters at the deadzone boundary");
    }
    ValidatePositive(options.damping_ratio, "damping_ratio");
    ValidatePositive(options.natural_freq_hz, "natural_freq_hz");
    ValidatePositive(options.max_gap_m, "max_gap_m");
    ValidatePositive(options.max_input_vel_mps, "max_input_vel_mps");
    ValidatePositive(options.max_output_vel_mps, "max_output_vel_mps");
    ValidateNonNegative(
        options.stop_linear_velocity_epsilon_mps, "stop_linear_velocity_epsilon_mps");
    ValidateNonNegative(
        options.stop_angular_velocity_epsilon_radps, "stop_angular_velocity_epsilon_radps");
    ValidateNonNegative(
        options.idle_input_velocity_threshold_mps, "idle_input_velocity_threshold_mps");
    ValidateNonNegative(
        options.idle_input_angular_velocity_threshold_radps,
        "idle_input_angular_velocity_threshold_radps");

    options_ = options;
}

const LazyBaseOptions& LazyBaseFilter::GetOptions() const
{
    return options_;
}

void LazyBaseFilter::InitFrom(const double world_x, const double world_y, const double yaw)
{
    p_d_x_ = p_b_x_ = world_x;
    p_d_y_ = p_b_y_ = world_y;
    theta_d_ = theta_b_ = yaw;
    pdot_b_x_ = pdot_b_y_ = thetadot_b_ = 0.0;
    xy_state_ = yaw_state_ = AxisState::kIdle;
    initialized_ = true;
}

bool LazyBaseFilter::IsInitialized() const
{
    return initialized_;
}

void LazyBaseFilter::SetTarget(
    const double target_x, const double target_y, const double target_yaw)
{
    p_d_x_ = target_x;
    p_d_y_ = target_y;
    theta_d_ = WrapAngle(target_yaw);

    const double xy_error = std::hypot(p_d_x_ - p_b_x_, p_d_y_ - p_b_y_);
    const double yaw_error = std::abs(WrapAngle(theta_d_ - theta_b_));
    if ((xy_state_ == AxisState::kIdle || xy_state_ == AxisState::kBraking) &&
        xy_error > options_.xy_enter_m) {
        xy_state_ = AxisState::kTracking;
    }
    if ((yaw_state_ == AxisState::kIdle || yaw_state_ == AxisState::kBraking) &&
        yaw_error > options_.yaw_enter_rad) {
        yaw_state_ = AxisState::kTracking;
    }
}

bool LazyBaseFilter::IsSettled() const
{
    return xy_state_ == AxisState::kIdle && yaw_state_ == AxisState::kIdle;
}

LazyBaseFilterOutput LazyBaseFilter::Update(
    double body_vx, double body_vy, double body_wz, const double dt)
{
    // 1) 由输入体坐标速度积分期望位姿 q_d。仅常规回放走这条路径；
    //    绝对目标路径由 UpdateTarget 直接赋值 q_d。
    //    注意 in_mag 在限幅**之前**取值，后续 idle 判定用它，此处顺序是有意的。
    const double in_mag = std::hypot(body_vx, body_vy);
    if (in_mag > options_.max_input_vel_mps && in_mag > kMinMagnitude) {
        const double scale = options_.max_input_vel_mps / in_mag;
        body_vx *= scale;
        body_vy *= scale;
    }
    const double cd = std::cos(theta_d_);
    const double sd = std::sin(theta_d_);
    p_d_x_ += (cd * body_vx - sd * body_vy) * dt;
    p_d_y_ += (sd * body_vx + cd * body_vy) * dt;
    theta_d_ = WrapAngle(theta_d_ + body_wz * dt);

    // 1b) 牵引绳：q_d 不得超前 q_b 超过 max_gap。切断「IK 持续要求底盘运动而
    //     死区按住 q_b 不动」的正反馈跑飞。只约束平移，无 yaw leash。
    {
        const double gx = p_d_x_ - p_b_x_;
        const double gy = p_d_y_ - p_b_y_;
        const double gmag = std::hypot(gx, gy);
        if (gmag > options_.max_gap_m && gmag > kMinMagnitude) {
            const double scale = options_.max_gap_m / gmag;
            p_d_x_ = p_b_x_ + gx * scale;
            p_d_y_ = p_b_y_ + gy * scale;
        }
    }

    // 2) 轴状态迁移。两个阈值构成滞回带：误差越过带沿 enter 才启动，缩回带底
    //    delta 才停止。带宽为 0（enter == delta）时退化为纯死区，等价于没有滞回。
    //    误差在入口前算出来，入口和出口共用同一份。
    const double xy_error_mag = std::hypot(p_d_x_ - p_b_x_, p_d_y_ - p_b_y_);
    const double yaw_error_signed = WrapAngle(theta_d_ - theta_b_);
    const double yaw_error_abs = std::abs(yaw_error_signed);

    const bool xy_input_active =
        in_mag > options_.idle_input_velocity_threshold_mps;
    const bool yaw_input_active =
        std::abs(body_wz) > options_.idle_input_angular_velocity_threshold_radps;
    // 从 IDLE 或 BRAKING 都可以重新启动，与 head 的 SetTarget() 判定一致。
    if (xy_state_ != AxisState::kTracking && xy_input_active &&
        xy_error_mag > options_.xy_enter_m) {
        xy_state_ = AxisState::kTracking;
    }
    if (yaw_state_ != AxisState::kTracking && yaw_input_active &&
        yaw_error_abs > options_.yaw_enter_rad) {
        yaw_state_ = AxisState::kTracking;
    }

    if (xy_state_ == AxisState::kTracking &&
        xy_error_mag <= options_.delta_xy_m + kStateTransitionEpsilon) {
        xy_state_ = AxisState::kBraking;
    }
    if (yaw_state_ == AxisState::kTracking &&
        yaw_error_abs <= options_.delta_theta_rad + kStateTransitionEpsilon) {
        yaw_state_ = AxisState::kBraking;
    }

    // 3) 死区整形：只有 TRACKING 且误差超出死区时，弹簧才看到误差。
    const double ex = p_d_x_ - p_b_x_;
    const double ey = p_d_y_ - p_b_y_;
    const double mag = xy_error_mag;
    double ed_x = 0.0;
    double ed_y = 0.0;
    if (xy_state_ == AxisState::kTracking && mag > options_.delta_xy_m &&
        mag > kMinMagnitude) {
        const double scale = (mag - options_.delta_xy_m) / mag;
        ed_x = ex * scale;
        ed_y = ey * scale;
    }
    double ed_th = 0.0;
    if (yaw_state_ == AxisState::kTracking &&
        yaw_error_abs > options_.delta_theta_rad) {
        ed_th = std::copysign(
            yaw_error_abs - options_.delta_theta_rad, yaw_error_signed);
    }

    // 恰好停在死区边界时不必多等一个迁移周期，立即收敛。
    if (xy_state_ == AxisState::kTracking &&
        xy_error_mag <= options_.delta_xy_m + kStateTransitionEpsilon &&
        std::hypot(pdot_b_x_, pdot_b_y_) <=
            options_.stop_linear_velocity_epsilon_mps) {
        pdot_b_x_ = pdot_b_y_ = 0.0;
        p_d_x_ = p_b_x_;
        p_d_y_ = p_b_y_;
        xy_state_ = AxisState::kIdle;
    }
    if (yaw_state_ == AxisState::kTracking &&
        yaw_error_abs <= options_.delta_theta_rad + kStateTransitionEpsilon &&
        std::abs(thetadot_b_) <= options_.stop_angular_velocity_epsilon_radps) {
        thetadot_b_ = 0.0;
        theta_d_ = theta_b_;
        yaw_state_ = AxisState::kIdle;
    }

    // DIVERGENCE FROM head: the braking settle also snapped q_d back onto q_b.
    // That discards whatever demand accumulated so far, which makes the
    // velocity-input path unreachable — q_d - q_b can then never exceed a single
    // tick's worth (|v| * dt), so the deadzone only opens above delta_xy / dt.
    // At the shipped 0.05 m / 0.02 s that is 2.5 m/s, past the 1.5 m/s chassis
    // limit, i.e. the base never moves. Keeping q_d lets a sustained small demand
    // build up until it clears the deadzone, which is what the filter is for.
    // Velocity is still zeroed and the axis still returns to IDLE.
    if (xy_state_ == AxisState::kBraking &&
        std::hypot(pdot_b_x_, pdot_b_y_) <=
            options_.stop_linear_velocity_epsilon_mps) {
        pdot_b_x_ = pdot_b_y_ = 0.0;
        xy_state_ = AxisState::kIdle;
    }
    if (yaw_state_ == AxisState::kBraking &&
        std::abs(thetadot_b_) <= options_.stop_angular_velocity_epsilon_radps) {
        thetadot_b_ = 0.0;
        yaw_state_ = AxisState::kIdle;
    }

    // 4) 二阶弹簧-阻尼半隐式（辛）欧拉积分。TRACKING 时弹簧项为 wn^2，
    //    否则为 0，只剩阻尼，即滑行刹停。zeta 只经 c2zw 进入。
    const double wn = 2.0 * M_PI * options_.natural_freq_hz;
    const double wn2 = wn * wn;
    const double c2zw = 2.0 * options_.damping_ratio * wn;
    const double xy_spring = xy_state_ == AxisState::kTracking ? wn2 : 0.0;
    const double yaw_spring = yaw_state_ == AxisState::kTracking ? wn2 : 0.0;
    const double ax = xy_spring * ed_x - c2zw * pdot_b_x_;
    const double ay = xy_spring * ed_y - c2zw * pdot_b_y_;
    pdot_b_x_ += ax * dt;
    pdot_b_y_ += ay * dt;
    p_b_x_ += pdot_b_x_ * dt;
    p_b_y_ += pdot_b_y_ * dt;
    const double alpha = yaw_spring * ed_th - c2zw * thetadot_b_;
    thetadot_b_ += alpha * dt;
    theta_b_ = WrapAngle(theta_b_ + thetadot_b_ * dt);

    // 5) 用滤波后的 theta_b 把世界系速度转回体坐标系并限幅。
    //    与输入侧一致，角速度输出不参与线速度限幅。
    const double cb = std::cos(theta_b_);
    const double sb = std::sin(theta_b_);
    double ovx = cb * pdot_b_x_ + sb * pdot_b_y_;
    double ovy = -sb * pdot_b_x_ + cb * pdot_b_y_;
    const double omag = std::hypot(ovx, ovy);
    if (omag > options_.max_output_vel_mps && omag > kMinMagnitude) {
        const double scale = options_.max_output_vel_mps / omag;
        ovx *= scale;
        ovy *= scale;
    }

    LazyBaseFilterOutput output;
    output.body_vx = ovx;
    output.body_vy = ovy;
    output.body_wz = thetadot_b_;
    output.world_x = p_b_x_;
    output.world_y = p_b_y_;
    output.world_yaw = theta_b_;
    return output;
}

LazyBaseFilterOutput LazyBaseFilter::UpdateTarget(
    const double target_x, const double target_y, const double target_yaw, const double dt)
{
    SetTarget(target_x, target_y, target_yaw);
    return Update(0.0, 0.0, 0.0, dt);
}

double LazyBaseFilter::DesiredWorldX() const { return p_d_x_; }
double LazyBaseFilter::DesiredWorldY() const { return p_d_y_; }
double LazyBaseFilter::DesiredYaw() const { return theta_d_; }
double LazyBaseFilter::FilteredWorldX() const { return p_b_x_; }
double LazyBaseFilter::FilteredWorldY() const { return p_b_y_; }
double LazyBaseFilter::FilteredYaw() const { return theta_b_; }

LazyBaseFilter::AxisState LazyBaseFilter::XyState() const { return xy_state_; }
LazyBaseFilter::AxisState LazyBaseFilter::YawState() const { return yaw_state_; }

const char* LazyBaseFilter::AxisStateName(const AxisState state)
{
    switch (state) {
        case AxisState::kIdle:
            return "IDLE";
        case AxisState::kTracking:
            return "TRACKING";
        case AxisState::kBraking:
            return "BRAKING";
    }
    return "UNKNOWN";
}

LazyBaseFilterState LazyBaseFilter::SaveState() const
{
    LazyBaseFilterState state;
    state.desired_x = p_d_x_;
    state.desired_y = p_d_y_;
    state.desired_yaw = theta_d_;
    state.filtered_x = p_b_x_;
    state.filtered_y = p_b_y_;
    state.filtered_yaw = theta_b_;
    state.filtered_vx = pdot_b_x_;
    state.filtered_vy = pdot_b_y_;
    state.filtered_wz = thetadot_b_;
    state.xy_state = static_cast<int>(xy_state_);
    state.yaw_state = static_cast<int>(yaw_state_);
    return state;
}

void LazyBaseFilter::RestoreState(const LazyBaseFilterState& state)
{
    p_d_x_ = state.desired_x;
    p_d_y_ = state.desired_y;
    theta_d_ = state.desired_yaw;
    p_b_x_ = state.filtered_x;
    p_b_y_ = state.filtered_y;
    theta_b_ = state.filtered_yaw;
    pdot_b_x_ = state.filtered_vx;
    pdot_b_y_ = state.filtered_vy;
    thetadot_b_ = state.filtered_wz;
    xy_state_ = static_cast<AxisState>(state.xy_state);
    yaw_state_ = static_cast<AxisState>(state.yaw_state);
    initialized_ = true;
}

void LazyBaseFilter::NudgeFilteredPoseToward(
    const double measured_x, const double measured_y, const double measured_yaw,
    const double gain)
{
    if (!(gain > 0.0)) {
        return;
    }
    const double clamped_gain = std::min(gain, 1.0);
    p_b_x_ += clamped_gain * (measured_x - p_b_x_);
    p_b_y_ += clamped_gain * (measured_y - p_b_y_);
    const double yaw_error = WrapAngle(measured_yaw - theta_b_);
    theta_b_ = WrapAngle(theta_b_ + clamped_gain * yaw_error);
}

}  // namespace embodied_robot_model