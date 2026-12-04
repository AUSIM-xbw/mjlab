#include "runtime/chassis/retarget_chassis.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace analytic_ik_service {
namespace {

double wrapAngle(double angle)
{
    while (angle > M_PI) {
        angle -= 2.0 * M_PI;
    }
    while (angle < -M_PI) {
        angle += 2.0 * M_PI;
    }
    return angle;
}

bool finitePose(const RetargetChassisPose& pose)
{
    return std::isfinite(pose.x) && std::isfinite(pose.y) && std::isfinite(pose.yaw);
}

}  // namespace

void RetargetChassisController::configure(const RetargetChassisOptions& options)
{
    if (!std::isfinite(options.drift_correction_gain) ||
        options.drift_correction_gain <= 0.0 || options.drift_correction_gain > 1.0) {
        throw std::invalid_argument(
            "retarget chassis drift_correction_gain must be finite and within (0, 1]; "
            "values above 1 are silently clamped by the filter, so reject them here");
    }
    if (!std::isfinite(options.max_dt_sec) || options.max_dt_sec <= 0.0) {
        throw std::invalid_argument("retarget chassis max_dt_sec must be finite and positive");
    }
    if (!std::isfinite(options.max_cmd_wz_radps) || options.max_cmd_wz_radps <= 0.0) {
        throw std::invalid_argument("retarget chassis max_cmd_wz_radps must be finite and positive");
    }
    // 半隐式欧拉在 stall-clamp 之后的稳定性条件。超过它时弹簧在一个被拉长到
    // max_dt_sec 的步长里会过冲甚至发散，必须在配置阶段挡住而不是让它在实机上抖。
    const double omega = 2.0 * M_PI * options.lazy_base.natural_freq_hz;
    if (omega * options.max_dt_sec > 2.0) {
        throw std::invalid_argument(
            "retarget chassis natural_freq_hz * max_dt_sec is too large for semi-implicit "
            "Euler (2*pi*f*max_dt must be <= 2)");
    }
    // 交给上游做它自己的取值范围校验（滞回带不得反置、各种阈值必须非负等）。
    // 注意必须配置**成员** filter_，不能只配置一个临时对象——那样成员会一直吃
    // 上游缺省值（例如 max_output_vel_mps 默认 1.5），参数静默失效。
    // LazyBaseFilter::Configure 先校验再赋值，抛异常时 options_ 不会被写坏。
    filter_.Configure(options.lazy_base);

    options_ = options;
    reset();
}

void RetargetChassisController::reset()
{
    latched_ = false;
    phi_ = 0.0;
    tx_ = 0.0;
    ty_ = 0.0;
    // LazyBaseFilter 没有「反初始化」接口；下一次 update() 的 InitFrom() 会把
    // q_d/q_b/速度/状态机一起重置，所以这里清掉锁存标志就足够了。
}

bool RetargetChassisController::update(
    const RetargetChassisPose& target_robot_world,
    const RetargetChassisPose& measured_odom,
    const double dt,
    RetargetChassisCommand& out)
{
    if (!finitePose(target_robot_world) || !finitePose(measured_odom) ||
        !std::isfinite(dt) || dt <= 0.0) {
        return false;
    }
    const double dt_eff = std::min(dt, options_.max_dt_sec);

    if (!latched_) {
        // T_odom_robotWorld = T_measured_ref * inverse(T_chassis_ref)，只用
        // (phi, tx, ty) 三个量表达。由关系式
        //   measured_ref = T_odom_robotWorld * chassis_ref
        //   并且断言它的 yaw 分量等于 measured_ref.yaw 即可解出下式。
        phi_ = wrapAngle(measured_odom.yaw - target_robot_world.yaw);
        tx_ = measured_odom.x - (std::cos(phi_) * target_robot_world.x -
                                 std::sin(phi_) * target_robot_world.y);
        ty_ = measured_odom.y - (std::sin(phi_) * target_robot_world.x +
                                 std::cos(phi_) * target_robot_world.y);
        filter_.InitFrom(measured_odom.x, measured_odom.y, measured_odom.yaw);
        latched_ = true;
    }

    // 上游要求的固定调用顺序：先按实测位姿矫正滤波位姿的长期漂移，
    // 再推进目标。两个动作互不干扰（nudge 不碰 q_d、速度和状态机）。
    filter_.NudgeFilteredPoseToward(
        measured_odom.x, measured_odom.y, measured_odom.yaw,
        options_.drift_correction_gain);

    const double cos_phi = std::cos(phi_);
    const double sin_phi = std::sin(phi_);
    const double target_x = tx_ + cos_phi * target_robot_world.x -
        sin_phi * target_robot_world.y;
    const double target_y = ty_ + sin_phi * target_robot_world.x +
        cos_phi * target_robot_world.y;
    const double target_yaw = wrapAngle(phi_ + target_robot_world.yaw);

    const auto filtered = filter_.UpdateTarget(target_x, target_y, target_yaw, dt_eff);

    out.body_vx = filtered.body_vx;
    out.body_vy = filtered.body_vy;
    // 上游只夹线速度（lazy_base_filter.cpp 的输出限幅只作用于 hypot(ovx,ovy)），
    // 角速度原样透出，所以这里必须自己夹。
    out.body_wz = std::clamp(filtered.body_wz, -options_.max_cmd_wz_radps,
                             options_.max_cmd_wz_radps);
    return true;
}

}  // namespace analytic_ik_service