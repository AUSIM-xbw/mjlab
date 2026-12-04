#ifndef SELF_COLLISION_CHECK_H
#define SELF_COLLISION_CHECK_H

#include <Eigen/Dense>
#include <array>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

using Eigen::Vector3f;

class CollisionChecker {
public:
    CollisionChecker();
    explicit CollisionChecker(const std::string& yamlFilePath);
    explicit CollisionChecker(const YAML::Node& config);

    // 保留原胶囊参数，从统一 YAML 的 links 引用 base_link 固定球组。
    // 未配置 chassis_spheres_link 时保持旧行为；显式引用不合法时抛
    // invalid_argument，调用者必须拒绝启动，不能回退到无底盘保护。
    CollisionChecker(const YAML::Node& config, const YAML::Node& links);

    // 缺少夹爪段时禁用；启用后 checkCollision 必须收到有效侧的实际末端 FK。
    bool gripperCapsulesEnabled() const { return gripper_capsules_enabled_; }

    void setBodyCapsule(const Vector3f& p1, const Vector3f& p2);

    void setBodyCapsuleFromTransforms(
        const Eigen::Matrix4f& bodyTwaist,
        const Eigen::Matrix4f& leftBodyTshoulder,
        const Eigen::Matrix4f& rightBodyTshoulder);

    /**
     * 检查自碰撞，返回 true 表示无碰撞。
     * left BC vs Body
     * right BC vs Body
     * left BC vs right BC
     * 启用侧 BC vs base_link 固定球组；不检查身体与底盘的结构接合。
     * 夹爪启用时检查身体/底盘/对侧前臂/对侧夹爪，豁免同侧手臂。
     * 末端矩阵是本轮实际候选 FK，不是输入目标；缺失或非法矩阵返回 false。
     */
    bool checkCollision(
        const Vector3f& B_left, const Vector3f& C_left,
        const Vector3f& B_right, const Vector3f& C_right,
        bool enable_left, bool enable_right,
        const Eigen::Matrix4f* left_body_t_gripper = nullptr,
        const Eigen::Matrix4f* right_body_t_gripper = nullptr);

private:
    void loadConfig(const std::string& yamlFilePath);
    void loadConfig(const YAML::Node& config);

    // 先完整校验再提交球组；球心/半径均为 base_link 下的米值，不乘腰部变换。
    void loadChassisSpheres(const YAML::Node& config, const YAML::Node& links);

    // 左右局部几何完整校验后一起提交；显式非法配置抛 invalid_argument。
    void loadGripperCapsules(const YAML::Node& config);

    struct ChassisSphere {
        Vector3f center;
        float radius = 0.0f;
    };

    struct GripperCapsule {
        Vector3f p1;
        Vector3f p2;
        float radius = 0.0f;
    };

    float body_radius;
    Vector3f body_p1;
    Vector3f body_p2;
    float BC_radius;
    std::vector<ChassisSphere> chassis_spheres_;
    bool gripper_capsules_enabled_ = false;
    std::array<GripperCapsule, 2> gripper_capsules_{};
};

#endif  // SELF_COLLISION_CHECK_H
