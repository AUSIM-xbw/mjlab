#pragma once

#include "embodied_robot_model/robot_state.hpp"
#include "embodied_robot_model/robot_types.hpp"

#include <Eigen/Geometry>

#include <memory>
#include <string>
#include <vector>

namespace embodied_robot_model {

class RobotModel;

class RobotKinematicsSnapshot {
public:
    ~RobotKinematicsSnapshot();
    RobotKinematicsSnapshot(RobotKinematicsSnapshot&&) noexcept;
    RobotKinematicsSnapshot& operator=(RobotKinematicsSnapshot&&) noexcept;

    RobotKinematicsSnapshot(const RobotKinematicsSnapshot&) = delete;
    RobotKinematicsSnapshot& operator=(const RobotKinematicsSnapshot&) = delete;

    Eigen::Isometry3d GetLinkPoseInWorld(const std::string& link_name) const;
    Eigen::MatrixXd GetLinkJacobian(const std::string& link_name) const;
    std::vector<Eigen::Vector3d> GetCollisionSphereCentersInWorld(
        const std::string& link_name) const;

private:
    friend class RobotModel;
    RobotKinematicsSnapshot(const RobotModel& robot_model, const RobotState& state);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * @brief 基于 URDF 和 Pinocchio 的浮动基座机器人模型。
 *
 * `RobotState` 的状态拆分方式固定为：
 * - `base_pos` / `base_rot`：URDF 根 link（通常是 `base_link`）在 world 下的位姿。
 * - `qpos`：所选 active joint 的位置，顺序与 `GetActiveJointNames()` 一致。
 * - `base_lin_vel` / `base_ang_vel`：浮动基座在 base 局部坐标系下的线速度和角速度。
 * - `qvel`：所选 active joint 的速度，顺序与 `GetActiveJointNames()` 一致。
 */
class RobotModel {
public:
    explicit RobotModel(const RobotModelOptions& options);
    ~RobotModel();

    RobotModel(RobotModel&&) noexcept;
    RobotModel& operator=(RobotModel&&) noexcept;

    RobotModel(const RobotModel&) = delete;
    RobotModel& operator=(const RobotModel&) = delete;

    /// 返回稳定的内部 active joint 名称，顺序与状态、Jacobian 列及配置一致。
    /// activeJoints 可用 urdfParentLink/urdfChildLink/urdfJointType 绑定改名前后的 URDF 关节；
    /// 未选关节不进入求解状态；缺省 activeJoints 时才选取全部非 fixed joint。
    const std::vector<std::string>& GetActiveJointNames() const;
    /// 返回所有 active joint 对应的 /body_state 订阅名称，顺序与 GetActiveJointNames() 一致。
    /// 用于部署节点按名匹配 /body_state 消息。若 YAML 无 activeJoints 段，则与 urdf 名相同。
    const std::vector<std::string>& GetActiveJointBodyStateNames() const;
    /// 返回 YAML 配置的所有 active joint 限制，顺序与 `GetActiveJointNames()` 一致。
    const std::vector<JointLimit>& GetActiveJointLimits() const;
    /// 返回 YAML `command_limits` 中配置的底盘速度和加速度限制。
    const WholeBodyIKCommandLimits& GetCommandLimits() const;
    /// 返回 URDF 中全部 link 的名称。
    const std::vector<std::string>& GetLinkNames() const;
    /// 返回指定 link 的静态模型信息，例如 mesh 路径、碰撞球配置和是否为末端。
    const LinkModel& GetLinkModel(const std::string& link_name) const;
    /// 判断 `link_name` 是否存在于当前 URDF 模型中。
    bool HasLink(const std::string& link_name) const;
    /// 判断两个 link 是否应参与自碰撞检测，包含 URDF 父子关系和 YAML 禁用配置。
    bool IsSelfCollisionPairEnabled(
        const std::string& first_link_name,
        const std::string& second_link_name) const;
    /// 返回在 YAML 配置中被标记为末端执行器的所有 link。
    std::vector<LinkModel> GetEndEffectorLinks() const;

    /// 构造全零状态。基座位姿为 world 原点 + 单位旋转，关节与速度全为 0。
    RobotState MakeZeroState() const;
    /// 构造一个便于可视化的中性状态，目前仅在 `MakeZeroState()` 基础上将基座高度设为 0.3 m。
    RobotState MakeNeutralState() const;
    /// 根据 YAML 中的 `reference_state` 构造参考状态；未启用时返回空 qpos 状态。
    RobotState MakeReferenceState() const;
    /// 返回 YAML 中逐关节的 reference task 开关；全局未启用时返回空数组。
    const std::vector<bool>& GetReferenceJointEnabledMask() const;

    /// 为一个 RobotState 预计算可供多次 link 查询复用的运动学结果。
    RobotKinematicsSnapshot ComputeKinematics(const RobotState& state) const;

    /**
     * @brief 获取指定 link 相对 base 的位姿。
     *
     * 这里的 `base` 指 URDF 根 link，对 MQ03 来说通常就是 `base_link`。
     * 返回值等价于：
     * `T_base_link = T_world_base.inverse() * T_world_link`
     */
    Eigen::Isometry3d GetLinkPoseInBase(
        const std::string& link_name,
        const RobotState& state) const;
        
        
    /**
     * @brief 获取指定 link 在 world 坐标系下的位姿。
     *
     * 返回值是 `T_world_link`。
     */
    Eigen::Isometry3d GetLinkPoseInWorld(
        const std::string& link_name,
        const RobotState& state) const;
        
    /**
     * @brief 获取指定 link 的几何 Jacobian，采用 `LOCAL_WORLD_ALIGNED` 语义。
     *
     * 返回矩阵尺寸固定为 `6 x (6 + N)`，其中 `N = GetActiveJointNames().size()`。
     *
     * 行定义：
     * - 第 `0..2` 行：link 原点的线速度，对应 world 坐标系下的 `vx, vy, vz`。
     * - 第 `3..5` 行：link 的角速度，对应 world 坐标系下的 `wx, wy, wz`。
     *
     * 列定义：
     * - 第 `0..2` 列：对浮动基座局部线速度自由度 `base_vx, base_vy, base_vz` 的偏导。
     * - 第 `3..5` 列：对浮动基座局部角速度自由度 `base_wx, base_wy, base_wz` 的偏导。
     * - 第 `6 + i` 列：对 `GetActiveJointNames()[i]` 对应关节速度的偏导。
     *
     * 注意：
     * - 这里前 6 列对应的是浮动基座的 6 维局部 twist 自由度，不是
     *   `base_pos / base_rot` 本身的坐标偏导。
     * - 因此前 6 列一般不会天然退化成“只有 `x、y、yaw` 非 0，其余为 0”。
     * - 如果上层只关心平面底盘运动，通常需要先明确控制量是在 base 局部坐标系
     *   还是 world 坐标系，再从前 6 列中取对应分量或额外做坐标变换。
     */
    Eigen::MatrixXd GetLinkJacobian(
        const std::string& link_name,
        const RobotState& state) const;
        
    /// 返回指定 link 上全部碰撞球球心在 world 坐标系下的位置。
    std::vector<Eigen::Vector3d> GetCollisionSphereCentersInWorld(
        const std::string& link_name,
        const RobotState& state) const;

private:
    friend class RobotKinematicsSnapshot;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace embodied_robot_model
