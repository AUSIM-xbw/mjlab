#include "hotel_fixture.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

struct Frame {
    int id = 0;
    int reset = 0;
    int sync = 0;
    float waist[3]{};
    float seeds[2]{};
    Eigen::VectorXf reference[2], feedback[2];
    Eigen::Matrix4f target[2];
};

bool readFrame(std::istream& in, Frame& f)
{
    if (!(in >> f.id >> f.reset >> f.sync)) return false;
    for (auto& v : f.waist) in >> v;
    for (auto& v : f.seeds) in >> v;
    for (int side = 0; side < 2; ++side) {
        f.reference[side].resize(7);
        f.feedback[side].resize(7);
        for (int j = 0; j < 7; ++j) in >> f.reference[side](j);
        for (int j = 0; j < 7; ++j) in >> f.feedback[side](j);
        f.target[side] = Eigen::Matrix4f::Identity();
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) in >> f.target[side](r, c);
    }
    require(bool(in), "truncated replay fixture");
    return true;
}

Eigen::Matrix4f offset(const YAML::Node& cfg, int side)
{
    Eigen::Matrix4f value;
    auto node = cfg[side == 0 ? "left_arm" : "right_arm"]["target_pose_link8_T_ee"];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) value(r, c) = node[r][c].as<float>();
    return value;
}

// FK 只用于真实控制点残差；几何正确性由独立 URDF 测试负责。
Eigen::Vector2f error(WholeBodyKinematic& model, const YAML::Node& cfg,
                     const Frame& f, const Eigen::VectorXf& q, int side)
{
    Eigen::Matrix4f pose;
    require(model.forwardBodyTargetPose(q, side == 0, f.waist[0], f.waist[1],
                                       f.waist[2], pose), "fixture FK failed");
    const Eigen::Matrix4f inverse = offset(cfg, side).inverse();
    pose = (pose * inverse).eval();
    const Eigen::Matrix4f goal = f.target[side] * inverse;
    return {(pose.block<3, 1>(0, 3) - goal.block<3, 1>(0, 3)).norm(),
        Eigen::AngleAxisf(goal.block<3, 3>(0, 0).transpose() *
                         pose.block<3, 3>(0, 0)).angle()};
}

WholeBodySolveResult solve(WholeBodyKinematic& model, const YAML::Node& cfg,
                          const Frame& f, Eigen::VectorXf q[2], float seeds[2])
{
    ArmCommandContinuity history;
    history.maxJointStep = 0.1f;
    history.reference = {q[0], q[1]};
    WholeBodySolveResult detail;
    const auto ok = model.solveWithThetaSampling(history, q[0], q[1],
        f.target[0], f.target[1], true, true, f.waist[0], f.waist[1], f.waist[2],
        seeds[0], seeds[1], 0.05f, &detail, false);
    require(ok.first && ok.second, "replay must retain finite publishable outputs");
    Eigen::Matrix4f shoulders[2], waist;
    float waist_slots[3] = {f.waist[0], f.waist[1], f.waist[2]};
    model.pWaistKine->forward(waist_slots[0], waist_slots[1], waist_slots[2],
                            shoulders[0], shoulders[1], waist);
    Eigen::Vector3f elbow[2], wrist[2];
    for (int side = 0; side < 2; ++side) {
        require(q[side].allFinite() &&
            (q[side] - history.reference[side]).cwiseAbs().maxCoeff() <= 0.100001f,
            "replay exceeded the fixed publication step budget");
        const auto arm_cfg = cfg[side == 0 ? "left_arm" : "right_arm"];
        for (int j = 0; j < 7; ++j) {
            require(q[side](j) >= arm_cfg["joint_lower_bound"][j].as<float>() * M_PI / 180 - 1e-6 &&
                q[side](j) <= arm_cfg["joint_upper_bound"][j].as<float>() * M_PI / 180 + 1e-6,
                "recorded MZ2603 output violates joint limits");
        }
        auto* arm = side == 0 ? model.pLeftArmKine.get() : model.pRightArmKine.get();
        arm->forwardLinkPositions(q[side], elbow[side], wrist[side]);
        elbow[side] = (shoulders[side] * elbow[side].homogeneous()).head<3>();
        wrist[side] = (shoulders[side] * wrist[side].homogeneous()).head<3>();
    }
    require(model.pCollisionChecker->checkCollision(wrist[0], elbow[0], wrist[1],
        elbow[1], true, true), "replay violates final pair collision check");
    return detail;
}
}  // namespace

int main()
{
    try {
        const std::string root = PROJECT_SOURCE_DIR;
        const auto cfg = loadHotelYaml(root + "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
        WholeBodyKinematic model(cfg);
        std::ifstream input(root + "/test/fixtures/1024_analytic_fallback.txt");
        Frame f;
        require(readFrame(input, f), "priority fixture missing");
        Eigen::VectorXf q[2] = {f.reference[0], f.reference[1]};
        float seeds[2] = {f.seeds[0], f.seeds[1]};
        auto result = solve(model, cfg, f, q, seeds);
        // 包1帧1右臂有4个可用解析候选，旧混选最终选择数值解。
        require(result.rightExact && !result.rightTargetLimited && result.rightTargetReached,
                "an available analytical solution must beat numeric refinement");
        // 静止且已到达的解析解不能因为没有严格改善而退回数值/保持。
        for (int side = 0; side < 2; ++side)
            require(model.forwardBodyTargetPose(q[side], side == 0, f.waist[0],
                f.waist[1], f.waist[2], f.target[side]), "stationary FK failed");
        for (int repeat = 0; repeat < 5; ++repeat) {
            result = solve(model, cfg, f, q, seeds);
            require(result.leftExact && result.rightExact &&
                result.leftTargetReached && result.rightTargetReached,
                "stationary reached target must stay analytical");
        }
        require(readFrame(input, f), "collision-boundary fixture missing");
        for (int side = 0; side < 2; ++side) {
            q[side] = f.reference[side];
            seeds[side] = f.seeds[side];
        }
        result = solve(model, cfg, f, q, seeds);
        const auto peak_error = error(model, cfg, f, q[0], 0);
        require(result.leftTargetLimited && !result.leftExact && !result.leftHeld &&
            peak_error(0) * peak_error(0) + 0.2f * peak_error(1) * peak_error(1) < 0.03f,
            "coordinate fallback must escape the recorded collision boundary");
        // +37.5..41s只在首帧锚定记录值，随后承接自己的指令与seed。
        int frames = 0;
        while (readFrame(input, f)) {
            if (frames == 0) {
                for (int side = 0; side < 2; ++side) {
                    q[side] = f.reference[side];
                    seeds[side] = f.seeds[side];
                }
            }
            result = solve(model, cfg, f, q, seeds);
            const auto e = error(model, cfg, f, q[0], 0);
            require(!result.leftHeld && e(0) < 0.09f && e(1) < 4.0f * M_PI / 180,
                    "collision-boundary rolling tracking regressed");
            ++frames;
        }
        require(frames == 175, "rolling fixture length changed");
        std::cout << "analytical priority, stationary target and 175 rolling frames passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
