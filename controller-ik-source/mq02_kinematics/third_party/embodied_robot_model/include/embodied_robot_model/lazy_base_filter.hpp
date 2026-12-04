#pragma once

namespace embodied_robot_model {

class LazyBaseFilter;

/// LazyBaseFilter 内部全部状态的快照，用于跨调用周期原样保存/恢复。
/// 与 InitFrom() 的区别：InitFrom 会清零 q_d、速度并把两轴打回 IDLE；
/// Save/RestoreState 原样保留这一切，专门用于"不重置、只是搬运状态"的场景
/// （例如让状态跨真实控制周期持续演化，而不是每周期归零重来）。
struct LazyBaseFilterState {
    double desired_x = 0.0;
    double desired_y = 0.0;
    double desired_yaw = 0.0;
    double filtered_x = 0.0;
    double filtered_y = 0.0;
    double filtered_yaw = 0.0;
    double filtered_vx = 0.0;
    double filtered_vy = 0.0;
    double filtered_wz = 0.0;
    int xy_state = 0;
    int yaw_state = 0;
};

/**
 * @brief 懒惰底盘滤波器参数。
 *
 * 移植自 develop_head 分支的 `whole_body_ik_rosbag_target_pose_test.cpp`
 * （`LazyBaseOptions`），仅保留滤波器本体所需的字段。原有的
 * `enable_convergence_state_machine` / `raw_velocity_scale` /
 * `fixed_base_velocity_scale` 属于离线 bag 回放的收敛状态机，刻意不带过来：
 * 后两者会把 `WholeBodyIKRequest::time_step` 放大（模拟状态相对墙钟快 scale 倍），
 * 在离线回放里 bag 是时钟、无妨，但部署节点里 time_step 同时决定求解周期和
 * 发布位置，放大即等于放大实际底盘指令。
 */
struct LazyBaseOptions {
    /// 平移死区 (m)。底盘累积需求未超过该值前不动作。
    double delta_xy_m = 0.05;
    /// 偏航死区 (rad)。
    double delta_theta_rad = 0.1;
    /// 平移重启阈值 (m)。进入 TRACKING 的门槛，应 >= delta_xy_m，
    /// 两者之间的带状区域构成滞回，避免在死区边界反复启停。
    double xy_enter_m = 0.1;
    /// 偏航重启阈值 (rad)。应 >= delta_theta_rad。
    double yaw_enter_rad = 0.2;
    /// 二阶阻尼比。1.0 = 临界阻尼（无超调）。
    double damping_ratio = 1.0;
    /// 二阶系统自然频率 (Hz)。越大底盘响应越积极。
    double natural_freq_hz = 1.5;
    /// 期望位姿 q_d 允许超前滤波位姿 q_b 的最大距离 (m)，只约束平移，无 yaw leash。
    /// 用于切断「IK 持续要求底盘运动、而死区按住 q_b 不动」的正反馈跑飞。
    double max_gap_m = 0.5;
    /// 输入体坐标线速度限幅 (m/s)。注意 yaw 输入不受此限。
    double max_input_vel_mps = 3.0;
    /// 输出体坐标线速度限幅 (m/s)。注意 yaw 输出不受此限。
    double max_output_vel_mps = 1.5;
    /// 低于该线速度视为已停止 (m/s)。
    double stop_linear_velocity_epsilon_mps = 0.005;
    /// 低于该角速度视为已停止 (rad/s)。
    double stop_angular_velocity_epsilon_radps = 0.005;
    /// 输入线速度高于该值才认为底盘「被要求动」 (m/s)。
    double idle_input_velocity_threshold_mps = 0.03;
    /// 输入角速度高于该值才认为底盘「被要求转」 (rad/s)。
    double idle_input_angular_velocity_threshold_radps = 0.03;
};

/// 一次滤波器更新的输出：体坐标系速度 + world 系滤波位姿。
struct LazyBaseFilterOutput {
    double body_vx = 0.0;
    double body_vy = 0.0;
    double body_wz = 0.0;
    double world_x = 0.0;
    double world_y = 0.0;
    double world_yaw = 0.0;
};

/**
 * @brief 位姿级懒惰底盘滤波器（参考 WARP Eq.6/7）。
 *
 * 维护两个 world 系平面位姿：
 * - `q_d`（desired）：由输入体坐标速度积分得到的「底盘被要求到哪」。
 * - `q_b`（filtered）：实际放行给下游的位姿。
 *
 * `q_b` 通过「死区 + 二阶临界阻尼弹簧-阻尼」被拉向 `q_d`，并用半隐式欧拉积分。
 * 每个轴（XY / Yaw）各有一个 IDLE / TRACKING / BRAKING 状态机。目的在于抑制
 * 小幅高频的上体晃动传到轮子上。
 *
 * 两个阈值构成**滞回带**（Schmitt 触发器）：
 * - `delta_*`（下沿）：误差缩回这里 → TRACKING 转入 BRAKING，停止。
 * - `enter_*`（上沿）：误差越过这里 → 从 IDLE/BRAKING 重新进入 TRACKING。
 * 带宽为 0（`enter == delta`）时退化为纯死区。没有滞回带时，误差在边界附近
 * 来回穿越会让轴每拍在 TRACKING/BRAKING 之间抖动——底盘需求方向本来就是会
 * 来回翻的，所以这条带子不是可选项。
 *
 * 两条输入路径：
 * - `Update()`：`q_d` 由体坐标速度**累积**得到。稳态下持续的小幅需求会一直
 *   攒着，直到 `q_d - q_b` 越过 `enter` 才放行，即"懒"的来源。能跨多少步攒够
 *   取决于调用方推进多少步，等效启动阈值约 `enter / (累积步数 × dt)`，
 *   等效停止阈值约 `delta / (累积步数 × dt)`。
 * - `SetTarget()` / `UpdateTarget()`：`q_d` 被**绝对赋值**，不累积。此时死区
 *   语义是"目标离当前位置不足 delta 就不动"，与累积步数无关。
 *
 * 注意：与 develop_head 分支相比，BRAKING 收敛时**不再**把 `q_d` 重置回 `q_b`。
 * 原实现会丢弃已累积的需求，使速度路径的阈值变成 `delta_xy / dt`（默认参数下
 * 2.5 m/s，超过底盘速度上限），等同于该路径永不触发。
 *
 * 使用约束：
 * - 必须先调用 `InitFrom()` 给定初始位姿，否则内部状态从 world 原点起步。
 * - `Update()` 的输入是**体坐标系**速度，输出也是体坐标系速度；两者约定一致。
 * - 该类持有跨周期状态，不可并发调用。
 */
class LazyBaseFilter {
public:
    enum class AxisState { kIdle, kTracking, kBraking };

    /// 校验并应用参数。非法取值抛 std::invalid_argument。
    void Configure(const LazyBaseOptions& options);
    const LazyBaseOptions& GetOptions() const;

    /// 以给定 world 系位姿重置内部状态，清零速度，两轴置 IDLE。
    void InitFrom(double world_x, double world_y, double yaw);
    bool IsInitialized() const;

    /// 直接指定期望位姿 q_d（绝对目标路径）。含滞回进入判定。
    void SetTarget(double target_x, double target_y, double target_yaw);
    /// 两轴都处于 IDLE 时为 true。
    bool IsSettled() const;

    /**
     * @brief 速度路径：由体坐标速度积分 q_d，再滤波动 q_b。
     *
     * 非收敛状态机的常规回放用这条路径。
     */
    LazyBaseFilterOutput Update(
        double body_vx, double body_vy, double body_wz, double dt);

    /// 绝对目标路径：先 SetTarget 再以零输入速度调用 Update。
    LazyBaseFilterOutput UpdateTarget(
        double target_x, double target_y, double target_yaw, double dt);

    double DesiredWorldX() const;
    double DesiredWorldY() const;
    double DesiredYaw() const;
    double FilteredWorldX() const;
    double FilteredWorldY() const;
    double FilteredYaw() const;

    AxisState XyState() const;
    AxisState YawState() const;
    static const char* AxisStateName(AxisState state);

    /// 原样保存当前全部内部状态（q_d、q_b、速度、两轴状态机），不做任何清零。
    LazyBaseFilterState SaveState() const;
    /// 原样恢复一份先前保存的状态，等价于"接着上次的状态继续算"。
    void RestoreState(const LazyBaseFilterState& state);

    /// 只把 q_b（滤波输出位姿）向测量位姿轻推 gain 比例（0~1，1 等价于硬 snap），
    /// 用于抑制长期漂移；不触碰 q_d、速度或状态机，因此不会打断已累积的需求。
    /// gain<=0 时为 no-op。
    void NudgeFilteredPoseToward(
        double measured_x, double measured_y, double measured_yaw, double gain);

private:
    LazyBaseOptions options_;

    // 期望位姿 q_d（world），由输入体坐标速度积分得到。
    double p_d_x_ = 0.0;
    double p_d_y_ = 0.0;
    double theta_d_ = 0.0;
    // 滤波位姿 q_b（world）及其世界系速度。
    double p_b_x_ = 0.0;
    double p_b_y_ = 0.0;
    double theta_b_ = 0.0;
    double pdot_b_x_ = 0.0;
    double pdot_b_y_ = 0.0;
    double thetadot_b_ = 0.0;

    bool initialized_ = false;
    AxisState xy_state_ = AxisState::kIdle;
    AxisState yaw_state_ = AxisState::kIdle;
};

}  // namespace embodied_robot_model