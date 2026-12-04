#ifndef _WHEEL_ODOM_H_
#define _WHEEL_ODOM_H_

#include <array>
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/int8.hpp"

#include "controller_inbox.h"
#include "mpc_common.h"   // FeedbackSnapshot, kSteerJointNames, kHubJointNames

// ============================================================================
// WheelOdomComputer —— 轮式里程计独立线程
//
// 从 ControllerInbox 读取 8 个电机（4×steer + 4×hub）反馈，通过舵轮
// 正向运动学（unicycle 模型）推算：
//   - 每个轮组的朝向 θ / 前进速度 v / 转向角速度 ω（发布 /wheel_velocity）
//   - 四轮中心底盘 twist（vx, vy, ω），中点法积分成里程计（发布 /wheel_odom）
//
// 本类完全自包含：自己读参数、自己维护成员、自己起循环、自己发布。只依赖主线程的
// ControllerInbox + running_ 标志 + 三个 publisher（均以引用/指针传入），
// 不触碰任何已有逻辑。
//
// 符号约定与逆解（ddr_chain.cpp）完全一致，保证正逆解闭环：换底盘改
// hub_velocity_direction_signs / omega_z_direction_sign 后正逆解自动同步。
//
// 详见：wheel_odom/轮式里程计线程设计方案.md
// ============================================================================
class WheelOdomComputer {
public:
    WheelOdomComputer(
        rclcpp::Node* node,                                        // 读参数 + node->now()
        ControllerInbox& inbox,                                    // 共享输入快照
        std::atomic<bool>& running,                                // 退出标志（引用）
        rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub,
        rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr vel_pub,
        rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub);

    // 线程主循环：读取校验 → 计算 → 发布，全在本函数（本线程）内
    void odomLoop();

private:
    void loadParams();                    // 构造时读取本类参数
    bool readAndValidateBodyState();      // 加锁读 16 读数 + 校验；通过才写成员
    void computeWheelVelocities();        // 每轮 unicycle 状态 + 机体系速度矢量
    void computeBodyTwist();              // 四轮最小二乘 → vx/vy/ω
    double applyDeadband(double value, double deadband) const;
    void integrateOdom(double dt);        // 中点法积分
    bool recordPathIfNeeded();            // 条件记录路径：距离上次 >10cm 才记录，返回是否新增
    void publishOdometry();               // 发布 nav_msgs/Odometry（本线程调用）
    void publishWheelVelocity();          // 发布 sensor_msgs/JointState（本线程调用）
    void publishPath();                   // 发布 nav_msgs/Path（本线程调用）
    void resetOdometry();                 // 清零里程计状态和路径历史
    void cleanSignCallback(const std_msgs::msg::Int8::SharedPtr msg);  // 清零信号回调

    // ---- 参数成员（本类独立读取并维护）----
    double chassis_length_ = 0.0;
    double chassis_width_  = 0.0;
    double wheel_radius_   = 0.0;
    double omega_z_direction_sign_ = 1.0;
    std::array<int, 4> hub_velocity_direction_signs_{1, 1, 1, 1};
    double rate_hz_ = 100.0;              // 循环目标节奏（dt 仍按 wall-clock 实测）
    std::string wheel_odom_frame_id_ = "wheel_odom";
    std::string base_frame_id_ = "base_link";
    std::string clean_sign_topic_ = "/wheel_odom_clean_sign";  // 清零信号话题
    size_t path_max_size_ = 200;          // 路径最大长度
    double path_min_distance_ = 0.1;      // 记录阈值：距上次 >10cm 才记录 (m)
    double hub_velocity_deadband_rad_s_ = 0.03;  // hub 角速度死区，静止噪声内置零
    double body_vx_deadband_ = 0.002;            // center vx 死区 (m/s)
    double body_vy_deadband_ = 0.002;            // center vy 死区 (m/s)
    double body_omega_deadband_ = 0.005;         // center wz 死区 (rad/s)

    // ---- 派生参数 ----
    double L_half_ = 0.0;
    double W_half_ = 0.0;
    std::array<std::array<double, 2>, 4> wheel_pos_{};  // [LF,RF,RR,LR] 机体系安装坐标

    // ---- 电机反馈（readAndValidateBodyState 校验通过后写入）----
    std::array<double, 4> steer_pos_{};   // rad（关节角）
    std::array<double, 4> steer_vel_{};   // rad/s（转向角速度）
    std::array<double, 4> hub_vel_raw_{}; // rad/s（原始，未乘 sign）

    // ---- 每轮 unicycle 状态（发布 /wheel_velocity 前 4 行）----
    std::array<double, 4> wheel_theta_{}; // θ (rad) = steer_pos
    std::array<double, 4> wheel_v_{};     // v (m/s) = hub_vel × R × sign
    std::array<double, 4> wheel_omega_{}; // ω (rad/s) = steer_vel

    // ---- 中间量：机体系速度矢量（供 twist 推算）----
    std::array<double, 4> wheel_vx_{};
    std::array<double, 4> wheel_vy_{};

    // ---- 底盘 twist ----
    double body_vx_ = 0.0, body_vy_ = 0.0, body_omega_ = 0.0;

    // ---- 里程计状态（初值 0，不依赖 odom_inbox_）----
    double odom_x_ = 0.0, odom_y_ = 0.0, odom_theta_ = 0.0;

    // ---- 路径记录（deque，FIFO 队列，超 200 个删旧）----
    std::deque<geometry_msgs::msg::PoseStamped> path_poses_;  // 历史位姿记录
    double last_recorded_x_ = 0.0, last_recorded_y_ = 0.0;    // 上次记录的位置（用于距离判断）

    // ---- 清零信号（跨线程标志，原子操作）----
    std::atomic<bool> reset_requested_{false};  // 清零请求标志（回调设置，主循环消费）

    // ---- 外部资源（引用/指针，生命周期由 MpcController 保证）----
    rclcpp::Node* node_;
    ControllerInbox& inbox_;
    std::atomic<bool>& running_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr      odom_pub_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr vel_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr          path_pub_;
    rclcpp::Subscription<std_msgs::msg::Int8>::SharedPtr       clean_sign_sub_;
};

#endif  // _WHEEL_ODOM_H_
