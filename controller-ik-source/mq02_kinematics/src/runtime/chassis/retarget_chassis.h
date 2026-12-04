#pragma once

#include "embodied_robot_model/lazy_base_filter.hpp"

#include <string>

namespace analytic_ik_service {

// 底盘速度指令的整形参数。除 LazyBaseOptions 自身外，这里的每一项都对应一个
// 本链路特有的、上游滤波器不负责的边界条件。
struct RetargetChassisOptions {
    embodied_robot_model::LazyBaseOptions lazy_base;
    // q_b（滤波输出位姿）向实测位姿的每周期修正增益，取值范围 (0, 1]。
    // 1.0 = 每周期硬对齐测量值，代价是 odom 抖动会透传到速度指令上；调低会让
    // 死区作用在「滤波器内部积分位姿」而不是「实测位姿」上，长期更平滑但也更容易
    // 与真实定位脱离。上游 >1 的取值会被静默夹到 1，所以必须在配置层拦截。
    double drift_correction_gain = 1.0;
    // 单步积分时间上限（秒）。主循环用 steady clock 实测 dt，卡顿或 odom 掉线恢复
    // 后 dt 会很大，直接喂给半隐式欧拉会放出危险的大速度。
    double max_dt_sec = 0.1;
    // 输出角速度上限（rad/s）。LazyBaseFilter 只夹线速度，body_wz 原样透出，
    // 所以这个夹取只能在调用方做。
    double max_cmd_wz_radps = 1.0;
};

// world 系平面位姿。目标由 retarget 给出、表达在 robot_world；
// 实测由 odom 给出、表达在底盘自己的地图系，两者帧不同，见下面的锁存映射。
struct RetargetChassisPose {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
};

// 体坐标系速度指令，直接对应 geometry_msgs/msg/Twist 的 linear.x/y 与 angular.z。
struct RetargetChassisCommand {
    double body_vx = 0.0;
    double body_vy = 0.0;
    double body_wz = 0.0;
};

// 把 retarget 的绝对底盘位姿流整形为底盘速度指令。
//
// 为什么不直接发绝对位姿差：目标来自人体骨架、带抖动，且重新捕获时可能跳变；
// 直接把「目标 - 当前」映射成速度会让人体小幅晃动变成底盘高频抽搐，也会让跳变
// 变成一个危险的大加速度。LazyBaseFilter 用死区 + 滞回带 + 二阶临界阻尼把这件事
// 做成有界、无超调的响应。
//
// 坐标帧：retarget 底盘在 robot_world（PICO 跟踪原点），实测在 odom/地图系，
// 两者没有已知的静态关系。所以第一次 update() 会锁存一张 SE(2) 映射
// T_odom_robotWorld，由「该时刻的实测位姿」与「该时刻的 retarget 底盘位姿」确定，
// 之后目标 = T_odom_robotWorld * 当前 retarget 底盘位姿。锁存那一拍目标恰好等于
// 实测位姿、滤波器误差为 0，因此不会产生首发冲刺。
//
// 该类持有跨周期状态且不上锁，只能在同一个线程里调用。
class RetargetChassisController {
public:
    // 校验并应用参数。非法取值抛 std::invalid_argument。
    void configure(const RetargetChassisOptions& options);
    const RetargetChassisOptions& options() const { return options_; }

    // 丢弃锁存映射与滤波器状态，下一次 update() 重新对齐。只应由「门控开合」或
    // 「求解模式变化」这类真实边沿调用：odom 中途掉线再恢复时重新对齐会让目标
    // 突然贴到已经漂移的测量值上，立刻放出一段追赶速度。
    void reset();

    bool latched() const { return latched_; }

    // 每个控制周期调用一次。顺序必须是：实测 → 目标 → 漂移修正 → 目标推进 → 输出。
    // 返回 false 表示本周期输入不可用（非有限值，或 dt 不在 (0, inf) 内），
    // 此时 out 不被修改，调用方不应发布任何指令。首次有效调用会建立锁存。
    bool update(const RetargetChassisPose& target_robot_world,
                const RetargetChassisPose& measured_odom,
                double dt, RetargetChassisCommand& out);

private:
    RetargetChassisOptions options_;
    embodied_robot_model::LazyBaseFilter filter_;
    bool latched_ = false;
    // 锁存映射 T_odom_robotWorld 的 SE(2) 参数。
    double phi_ = 0.0;
    double tx_ = 0.0;
    double ty_ = 0.0;
};

}  // namespace analytic_ik_service