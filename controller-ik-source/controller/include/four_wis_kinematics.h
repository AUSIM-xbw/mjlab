#ifndef FOUR_WIS_KINEMATICS_H_
#define FOUR_WIS_KINEMATICS_H_

#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace mpc_controller {

// 四轮独立转向（4WIS）运动学参数
struct FourWISParams {
    double chassis_length;      // 轴距 (m)
    double chassis_width;       // 轮距 (m)
    double wheel_radius;        // 轮半径 (m)

    // 每个轮子的舵轮角度限位 [min, max] (rad)
    // 顺序：LF, RF, RR, LR
    std::array<std::pair<double, double>, 4> steer_limits;

    // 轮毂速度方向符号（1 或 -1）
    // 用于适配不同电机安装方向
    std::array<int, 4> hub_velocity_direction_signs;
};

// 底盘速度命令
struct ChassisVelocity {
    double vx;      // 前向速度 (m/s)
    double vy;      // 侧向速度 (m/s)
    double omega;   // 角速度 (rad/s)
};

// 单个轮子的控制命令
struct WheelCommand {
    double steer_angle_rad;      // 舵轮目标角度 (rad)
    double hub_velocity_rad_s;   // 轮毂角速度 (rad/s)
    bool flipped;                // 是否反转行驶方向
};

// 4WIS 逆解结果
struct FourWISResult {
    std::array<WheelCommand, 4> wheels;  // LF, RF, RR, LR
    bool is_static;                       // 是否静止状态
};

/**
 * @brief 四轮独立转向运动学求解器
 *
 * 从底盘期望速度 (vx, vy, omega) 计算各个轮子的舵轮角度和轮毂速度。
 *
 * 特点：
 * - 无状态纯算法类，线程安全
 * - 支持角度连续化（避免舵轮跳变）
 * - 支持轮子反转（当旋转舵轮比反转行驶代价更高时）
 * - 考虑舵轮角度限位约束
 */
class FourWISKinematics {
public:
    /**
     * @brief 构造函数
     * @param params 运动学参数
     */
    explicit FourWISKinematics(const FourWISParams& params);

    /**
     * @brief 纯运动学逆解（无历史信息，可能产生角度跳变）
     *
     * 适用场景：
     * - 单元测试
     * - 首次计算（无历史数据）
     *
     * @param cmd 底盘速度命令
     * @return 各轮子的控制命令
     */
    FourWISResult solveInverseKinematics(const ChassisVelocity& cmd) const;

    /**
     * @brief 带角度连续化的逆解（考虑历史值，选择最平滑的角度候选）
     *
     * 适用场景：
     * - 生产环境（推荐）
     * - 需要平滑控制时
     *
     * @param cmd 底盘速度命令
     * @param prev_steer_angles 上一时刻的舵轮角度 [LF, RF, RR, LR] (rad)
     * @return 各轮子的控制命令
     */
    FourWISResult solveWithContinuity(
        const ChassisVelocity& cmd,
        const std::array<double, 4>& prev_steer_angles) const;

private:
    FourWISParams params_;

    // 轮子位置（相对底盘中心），初始化时计算
    // 顺序：LF, RF, RR, LR
    // 坐标系：x 向前，y 向左
    std::array<std::array<double, 2>, 4> wheel_positions_;

    static constexpr double kDeadband = 1e-6;              // 速度死区
    static constexpr double kCandidateTieTolerance = 1e-9; // 候选角度平局容差

    /**
     * @brief 初始化轮子位置
     */
    void initWheelPositions();

    /**
     * @brief 计算单个轮子的期望速度（底盘坐标系）
     *
     * @param cmd 底盘速度
     * @param wheel_idx 轮子索引 [0-3]
     * @return [wheel_vx, wheel_vy] (m/s)
     */
    std::array<double, 2> computeWheelVelocity(
        const ChassisVelocity& cmd, size_t wheel_idx) const;

    /**
     * @brief 选择最佳舵轮角度候选
     *
     * 考虑因素：
     * 1. 角度必须在限位范围内
     * 2. 优先选择与历史角度最接近的候选
     * 3. 若距离相近，优先不反转轮子的候选
     *
     * @param desired_steer 理想舵轮角度 (rad)
     * @param desired_hub_vel 理想轮毂速度 (rad/s)
     * @param prev_steer 上一时刻舵轮角度 (rad)
     * @param wheel_idx 轮子索引 [0-3]
     * @return 选定的轮子命令
     */
    WheelCommand selectBestCandidate(
        double desired_steer,
        double desired_hub_vel,
        double prev_steer,
        size_t wheel_idx) const;

    /**
     * @brief 角度归一化到 [-π, π]
     */
    static double normalizeAngle(double angle);
};

}  // namespace mpc_controller

#endif  // FOUR_WIS_KINEMATICS_H_
