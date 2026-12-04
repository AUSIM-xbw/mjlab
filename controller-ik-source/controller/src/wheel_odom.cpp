#include "wheel_odom.h"
#include "safe_publish.h"

#include <chrono>
#include <cmath>
#include <thread>
#include <vector>

#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

// ============================================================================
// 构造 / 参数
// ============================================================================
WheelOdomComputer::WheelOdomComputer(
    rclcpp::Node* node,
    ControllerInbox& inbox,
    std::atomic<bool>& running,
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub,
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr vel_pub,
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub)
    : node_(node),
      inbox_(inbox),
      running_(running),
      odom_pub_(std::move(odom_pub)),
      vel_pub_(std::move(vel_pub)),
      path_pub_(std::move(path_pub)) {
    loadParams();

    // 订阅清零信号话题（话题名从参数读取）
    clean_sign_sub_ = node_->create_subscription<std_msgs::msg::Int8>(
        clean_sign_topic_, 10,
        std::bind(&WheelOdomComputer::cleanSignCallback, this, std::placeholders::_1));
}

void WheelOdomComputer::loadParams() {
    // ---- 公用底盘参数：与 DdrParams 同源，键已由 declareParameters() 声明，直接 get ----
    node_->get_parameter("chassis_length", chassis_length_);
    node_->get_parameter("chassis_width", chassis_width_);
    node_->get_parameter("wheel_radius", wheel_radius_);
    {
        int sign = 1;
        node_->get_parameter("omega_z_direction_sign", sign);
        omega_z_direction_sign_ = static_cast<double>(sign);
    }
    {
        std::vector<int64_t> signs;
        node_->get_parameter("hub_velocity_direction_signs", signs);
        for (size_t i = 0; i < 4 && i < signs.size(); ++i) {
            hub_velocity_direction_signs_[i] = static_cast<int>(signs[i]);
        }
    }

    // ---- 本类独立参数（wheel_odom 缩进块）：新键，本类自行 declare（带 has_parameter 保护）----
    auto declare_if_absent = [this](const std::string& name, const auto& def) {
        if (!node_->has_parameter(name)) node_->declare_parameter(name, def);
    };
    declare_if_absent("wheel_odom.rate_hz", 100.0);
    declare_if_absent("wheel_odom.path_max_size", 200);
    declare_if_absent("wheel_odom.path_min_distance", 0.1);
    declare_if_absent("wheel_odom.wheel_odom_clean_sign_topic", std::string("/wheel_odom_clean_sign"));
    declare_if_absent("wheel_odom.hub_velocity_deadband_rad_s", 0.03);
    declare_if_absent("wheel_odom.body_vx_deadband", 0.002);
    declare_if_absent("wheel_odom.body_vy_deadband", 0.002);
    declare_if_absent("wheel_odom.body_omega_deadband", 0.005);

    node_->get_parameter("wheel_odom.rate_hz", rate_hz_);
    if (!(rate_hz_ > 0.0) || !std::isfinite(rate_hz_)) rate_hz_ = 100.0;

    {
        int max_size = 200;
        node_->get_parameter("wheel_odom.path_max_size", max_size);
        path_max_size_ = static_cast<size_t>(std::max(1, max_size));
    }
    node_->get_parameter("wheel_odom.path_min_distance", path_min_distance_);
    if (!(path_min_distance_ >= 0.0) || !std::isfinite(path_min_distance_))
        path_min_distance_ = 0.1;

    node_->get_parameter("wheel_odom.wheel_odom_clean_sign_topic", clean_sign_topic_);
    node_->get_parameter("wheel_odom.hub_velocity_deadband_rad_s", hub_velocity_deadband_rad_s_);
    if (!(hub_velocity_deadband_rad_s_ >= 0.0) || !std::isfinite(hub_velocity_deadband_rad_s_))
        hub_velocity_deadband_rad_s_ = 0.03;
    node_->get_parameter("wheel_odom.body_vx_deadband", body_vx_deadband_);
    if (!(body_vx_deadband_ >= 0.0) || !std::isfinite(body_vx_deadband_))
        body_vx_deadband_ = 0.002;
    node_->get_parameter("wheel_odom.body_vy_deadband", body_vy_deadband_);
    if (!(body_vy_deadband_ >= 0.0) || !std::isfinite(body_vy_deadband_))
        body_vy_deadband_ = 0.002;
    node_->get_parameter("wheel_odom.body_omega_deadband", body_omega_deadband_);
    if (!(body_omega_deadband_ >= 0.0) || !std::isfinite(body_omega_deadband_))
        body_omega_deadband_ = 0.005;

    // ---- 派生量：轮组机体系安装坐标 [LF,RF,RR,LR]（与逆解 ddr_chain.cpp 一致）----
    L_half_ = chassis_length_ * 0.5;
    W_half_ = chassis_width_ * 0.5;
    wheel_pos_[0] = {{L_half_, W_half_}};    // LF: (+L/2, +W/2)
    wheel_pos_[1] = {{L_half_, -W_half_}};   // RF: (+L/2, -W/2)
    wheel_pos_[2] = {{-L_half_, -W_half_}};  // RR: (-L/2, -W/2)
    wheel_pos_[3] = {{-L_half_, W_half_}};   // LR: (-L/2, +W/2)

    RCLCPP_INFO(node_->get_logger(),
                "[wheel_odom] L=%.3f W=%.3f R=%.3f omega_sign=%.0f hub_signs=[%d,%d,%d,%d] "
                "rate=%.1fHz path_max=%zu path_dist=%.2fm deadband: hub=%.4frad/s vx=%.4fm/s vy=%.4fm/s wz=%.4frad/s",
                chassis_length_, chassis_width_, wheel_radius_, omega_z_direction_sign_,
                hub_velocity_direction_signs_[0], hub_velocity_direction_signs_[1],
                hub_velocity_direction_signs_[2], hub_velocity_direction_signs_[3],
                rate_hz_, path_max_size_, path_min_distance_,
                hub_velocity_deadband_rad_s_, body_vx_deadband_, body_vy_deadband_,
                body_omega_deadband_);
}

// ============================================================================
// 读取 + 校验：加锁读 16 读数（8 关节 × pos/vel），全 finite 才写成员
//   无帧 / 缺关节 / 含 NaN(Inf) 均返回 false（下电场景）
//   临时缓冲，通过后才写成员 —— NaN 绝不污染类状态；hub_pos 只校验不留存
// ============================================================================
bool WheelOdomComputer::readAndValidateBodyState() {
    std::array<double, 4> sp{}, sv{}, hp{}, hv{};  // steer_pos/vel, hub_pos/vel

    {
        const auto body_state = inbox_.bodyStateSnapshot();
        if (!body_state || !body_state->has_body_state) return false;

        const auto& pos = body_state->body_state_pos;
        const auto& vel = body_state->body_state_vel;

        for (int i = 0; i < 4; ++i) {
            auto sp_it = pos.find(kSteerJointNames[i]);
            auto sv_it = vel.find(kSteerJointNames[i]);
            auto hp_it = pos.find(kHubJointNames[i]);
            auto hv_it = vel.find(kHubJointNames[i]);
            if (sp_it == pos.end() || sv_it == vel.end() ||
                hp_it == pos.end() || hv_it == vel.end()) {
                return false;  // 缺关节 → 无效帧
            }
            sp[i] = sp_it->second;
            sv[i] = sv_it->second;
            hp[i] = hp_it->second;
            hv[i] = hv_it->second;
        }
    }  // 锁在此释放

    // 16 读数全 finite 校验（挡 NaN/Inf，下电场景）
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(sp[i]) || !std::isfinite(sv[i]) ||
            !std::isfinite(hp[i]) || !std::isfinite(hv[i])) {
            return false;  // 含 NaN → 无效帧
        }
    }

    // 全部通过 → 写成员（hub_pos 只校验不留存，积分不用它）
    steer_pos_ = sp;
    steer_vel_ = sv;
    hub_vel_raw_ = hv;
    return true;
}

// ============================================================================
// 单轮正解（unicycle 模型）：符号与逆解 ddr_chain.cpp:707-708 一致
//   θ = steer_pos, v = hub_vel × R × sign, ω = steer_vel
//   wheel_vx =  v·cos(steer), wheel_vy = -v·sin(steer)
// ============================================================================
void WheelOdomComputer::computeWheelVelocities() {
    for (int i = 0; i < 4; ++i) {
        const double s_i =
            applyDeadband(hub_vel_raw_[i], hub_velocity_deadband_rad_s_) *
            hub_velocity_direction_signs_[i] * wheel_radius_;
        wheel_theta_[i] = steer_pos_[i];
        wheel_v_[i] = s_i;
        wheel_omega_[i] = steer_vel_[i];
        wheel_vx_[i] = s_i * std::cos(steer_pos_[i]);
        wheel_vy_[i] = -s_i * std::sin(steer_pos_[i]);
    }
}

// ============================================================================
// 底盘 twist：四轮冗余最小二乘（对称矩形布局精确解）
//   vx = ¼Σvx_i, vy = ¼Σvy_i
//   ω  = Σ(x_i·vy_i − y_i·vx_i) / Σ(x_i²+y_i²) × omega_z_direction_sign
// ============================================================================
void WheelOdomComputer::computeBodyTwist() {
    double sum_vx = 0.0, sum_vy = 0.0, num = 0.0, den = 0.0;
    for (int i = 0; i < 4; ++i) {
        sum_vx += wheel_vx_[i];
        sum_vy += wheel_vy_[i];
        const double x_i = wheel_pos_[i][0], y_i = wheel_pos_[i][1];
        num += x_i * wheel_vy_[i] - y_i * wheel_vx_[i];
        den += x_i * x_i + y_i * y_i;
    }
    body_vx_ = sum_vx * 0.25;
    body_vy_ = sum_vy * 0.25;
    body_omega_ = (den > 1e-9 ? num / den : 0.0) * omega_z_direction_sign_;
    body_vx_ = applyDeadband(body_vx_, body_vx_deadband_);
    body_vy_ = applyDeadband(body_vy_, body_vy_deadband_);
    body_omega_ = applyDeadband(body_omega_, body_omega_deadband_);
}

double WheelOdomComputer::applyDeadband(double value, double deadband) const {
    return (deadband > 0.0 && std::abs(value) < deadband) ? 0.0 : value;
}

// ============================================================================
// 里程计积分（中点法）：机体系 twist → 世界系累加
//   用区间中点朝向 θ+ω·dt/2 旋转，提高转弯精度
// ============================================================================
void WheelOdomComputer::integrateOdom(double dt) {
    const double mid = odom_theta_ + body_omega_ * dt * 0.5;
    const double c = std::cos(mid), s = std::sin(mid);
    odom_x_ += (body_vx_ * c - body_vy_ * s) * dt;
    odom_y_ += (body_vx_ * s + body_vy_ * c) * dt;
    odom_theta_ += body_omega_ * dt;
    while (odom_theta_ > M_PI) odom_theta_ -= 2.0 * M_PI;
    while (odom_theta_ < -M_PI) odom_theta_ += 2.0 * M_PI;
}

// ============================================================================
// 条件记录路径：距离上次被记录位姿 >10cm 才记录（避免静止时堆积冗余点）
// 队列式管理：超 path_max_size_ 时删除最旧元素（deque pop_front）
// 返回：true = 本次新增了点，false = 未记录
// ============================================================================
bool WheelOdomComputer::recordPathIfNeeded() {
    const double dx = odom_x_ - last_recorded_x_;
    const double dy = odom_y_ - last_recorded_y_;
    const double dist = std::hypot(dx, dy);

    // 首次记录（path 为空）或距离超阈值
    if (path_poses_.empty() || dist >= path_min_distance_) {
        geometry_msgs::msg::PoseStamped pose;
        pose.header.stamp = node_->now();
        pose.header.frame_id = wheel_odom_frame_id_;
        pose.pose.position.x = odom_x_;
        pose.pose.position.y = odom_y_;
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, odom_theta_);
        pose.pose.orientation = tf2::toMsg(q);

        path_poses_.push_back(pose);
        last_recorded_x_ = odom_x_;
        last_recorded_y_ = odom_y_;

        // 超容量：删除最旧（队头）
        while (path_poses_.size() > path_max_size_) {
            path_poses_.pop_front();
        }
        return true;  // 本次新增了点
    }
    return false;  // 未记录
}

// ============================================================================
// 发布 nav_msgs/Odometry（本线程调用）
// ============================================================================
void WheelOdomComputer::publishOdometry() {
    nav_msgs::msg::Odometry msg;
    msg.header.stamp = node_->now();
    msg.header.frame_id = wheel_odom_frame_id_;  // 独立坐标系，不发 TF
    msg.child_frame_id = base_frame_id_;
    msg.pose.pose.position.x = odom_x_;
    msg.pose.pose.position.y = odom_y_;
    tf2::Quaternion q;
    q.setRPY(0.0, 0.0, odom_theta_);
    msg.pose.pose.orientation = tf2::toMsg(q);
    msg.twist.twist.linear.x = body_vx_;
    msg.twist.twist.linear.y = body_vy_;
    msg.twist.twist.angular.z = body_omega_;
    safe_publish::safePublish(
        odom_pub_, msg, node_->get_logger(), "/wheel_odom");
}

// ============================================================================
// 发布 sensor_msgs/JointState（方案甲：5 行 × 3 槽）
// ┌────────┬──────────────────────────────────────────────────────────┐
// │ 行     │ position[i]         velocity[i]        effort[i]          │
// ├────────┼──────────────────────────────────────────────────────────┤
// │ 0..3   │ 轮组朝向 θ (rad)    前进速度 v (m/s)   转向角速度 ω (rad/s) │
// │ (轮组) │ ← steer 关节角      ← hub_vel×R×sign   ← steer 关节速度    │
// ├────────┼──────────────────────────────────────────────────────────┤
// │ 4      │ center_vx (m/s)     center_vy (m/s)    center_wz (rad/s)  │
// │ (中心) │ ← 四轮最小二乘推算                                          │
// └────────┴──────────────────────────────────────────────────────────┘
// 前 4 行为 unicycle 语义，朝向符号与逆解 steer_cmd 一致；center 行借槽装 twist
// ============================================================================
void WheelOdomComputer::publishWheelVelocity() {
    static const std::vector<std::string> kNames = {"LF", "RF", "RR", "LR", "center"};
    sensor_msgs::msg::JointState msg;
    msg.header.stamp = node_->now();
    msg.name = kNames;
    msg.position.resize(5);
    msg.velocity.resize(5);
    msg.effort.resize(5);
    for (int i = 0; i < 4; ++i) {
        msg.position[i] = wheel_theta_[i];  // 朝向 θ
        msg.velocity[i] = wheel_v_[i];      // 前进速度 v
        msg.effort[i] = wheel_omega_[i];    // 转向角速度 ω
    }
    msg.position[4] = body_vx_;    // center_vx
    msg.velocity[4] = body_vy_;    // center_vy
    msg.effort[4] = body_omega_;   // center_wz
    safe_publish::safePublish(
        vel_pub_, msg, node_->get_logger(), "/wheel_velocity");
}

// ============================================================================
// 发布 nav_msgs/Path（本线程调用）
// ============================================================================
void WheelOdomComputer::publishPath() {
    nav_msgs::msg::Path msg;
    msg.header.stamp = node_->now();
    msg.header.frame_id = wheel_odom_frame_id_;
    msg.poses.assign(path_poses_.begin(), path_poses_.end());
    safe_publish::safePublish(
        path_pub_, msg, node_->get_logger(), "/wheel_odom_path");
}

// ============================================================================
// 清零里程计状态和路径历史（在主循环线程中调用，线程安全）
// ============================================================================
void WheelOdomComputer::resetOdometry() {
    odom_x_ = 0.0;
    odom_y_ = 0.0;
    odom_theta_ = 0.0;
    path_poses_.clear();
    last_recorded_x_ = 0.0;
    last_recorded_y_ = 0.0;
    RCLCPP_INFO(node_->get_logger(), "[wheel_odom] Odometry reset to (0, 0, 0), path cleared");
}

// ============================================================================
// 清零信号回调（订阅线程调用，设置原子标志）
// ============================================================================
void WheelOdomComputer::cleanSignCallback(const std_msgs::msg::Int8::SharedPtr msg) {
    (void)msg;  // 不关心内容
    reset_requested_.store(true);
    RCLCPP_INFO(node_->get_logger(), "[wheel_odom] Reset requested via /wheel_odom_clean_sign");
}

// ============================================================================
// 线程主循环：读取校验 → 首帧建基准 → 实测 dt → 正解 + 积分 + 发布
// ============================================================================
void WheelOdomComputer::odomLoop() {
    const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(1.0 / rate_hz_));
    auto next_wake = std::chrono::steady_clock::now();
    auto prev_time = std::chrono::steady_clock::now();
    bool first_valid_frame = true;  // 首个有效帧只建立时间基准，不处理

    while (running_) {
        next_wake += period;
        std::this_thread::sleep_until(next_wake);

        // ⓪ 检查清零请求（回调线程设置，主循环消费）
        if (reset_requested_.exchange(false)) {  // 原子读取并清除标志
            resetOdometry();
            prev_time = std::chrono::steady_clock::now();
            first_valid_frame = true;  // 清零后下一个有效帧按首帧处理
            continue;
        }

        // ① 读取 + 校验（无帧 / 缺关节 / 含 NaN 都算无效，含下电场景）
        if (!readAndValidateBodyState()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));  // 锁外睡
            prev_time = std::chrono::steady_clock::now();
            first_valid_frame = true;  // 断流/下电恢复后按首帧重建基准
            continue;
        }

        // ② 首个有效帧：只建立时间基准，不计算/不积分/不发布
        if (first_valid_frame) {
            first_valid_frame = false;
            prev_time = std::chrono::steady_clock::now();
            continue;
        }

        // ③ 实测 dt（wall-clock，prev_time 为上一有效帧时刻）
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - prev_time).count();
        prev_time = now;
        if (dt <= 0.0 || dt > 0.5) continue;  // 双保险，防大跳变

        // ④ 正解 + 积分 + 发布（均在本线程）
        computeWheelVelocities();
        computeBodyTwist();
        integrateOdom(dt);
        publishOdometry();
        publishWheelVelocity();
        // 路径：仅当条件记录新增了点（轨迹更新）时才发布一次新的
        if (recordPathIfNeeded()) {
            publishPath();
        }
    }
}
