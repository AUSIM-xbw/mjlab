#include "hotel_fixture.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"

#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

namespace {

struct RecordedSample {
    Eigen::Vector3f position;
    Eigen::Quaternionf orientation;
    std::array<float, 7> reference{};
    float theta = 0.0f;
};

// These recorded wrist-limit cases must retain all geometric branches before
// continuous selection. Their command must make real TCP progress within 0.1 rad;
// the retired clipping-error proxy is no longer an admission criterion.
bool checkRecordedBranch(const YAML::Node& config,
                         const RecordedSample& sample) {
    WholeBodyKinematic model(config);
    Eigen::Matrix4f target = Eigen::Matrix4f::Identity();
    target.block<3, 3>(0, 0) = sample.orientation.normalized().toRotationMatrix();
    target.block<3, 1>(0, 3) = sample.position;
    Eigen::Matrix4f offset;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            offset(row, col) =
                config["left_arm"]["target_pose_link8_T_ee"][row][col].as<float>();
        }
    }
    target *= offset;
    Eigen::VectorXf left(7);
    for (int i = 0; i < 7; ++i) {
        left(i) = sample.reference[i];
    }
    Eigen::VectorXf right = Eigen::VectorXf::Zero(7);
    float left_seed = sample.theta;
    float right_seed = 2.0f;
    ArmCommandContinuity history;
    history.maxJointStep = model.armContinuityMaxJointStep();
    history.reference = {left, right};
    Eigen::Matrix4f shoulder, unused_shoulder, unused_waist;
    float zero = 0.0f;
    model.pWaistKine->forward(zero, zero, zero, shoulder,
                             unused_shoulder, unused_waist);
    Eigen::VectorXf raw = left;
    Eigen::Matrix4f elbow, wrist;
    std::vector<IKBranchCandidate> branches;
    model.pLeftArmKine->solve(shoulder.inverse() * target, raw, sample.theta,
        elbow, wrist, &left, nullptr, std::numeric_limits<float>::infinity(),
        &branches);
    const Eigen::Matrix4f tcp_target = target * offset.inverse();
    const auto cost = [&](const Eigen::VectorXf& q) {
        Eigen::Matrix4f actual;
        if (!model.forwardBodyTargetPose(q, true, 0.0f, 0.0f, 0.0f, actual)) {
            return std::numeric_limits<float>::infinity();
        }
        actual *= offset.inverse();
        const float position = (actual.block<3, 1>(0, 3) -
                                tcp_target.block<3, 1>(0, 3)).squaredNorm();
        const float angle = Eigen::AngleAxisf(
            actual.block<3, 3>(0, 0).transpose() *
            tcp_target.block<3, 3>(0, 0)).angle();
        return position + 0.2f * angle * angle;
    };
    const float before = cost(left);
    WholeBodySolveResult detail;
    const auto success = model.solveWithThetaSampling(
        history, left, right, target, Eigen::Matrix4f::Identity(), true, false,
        0.0f, 0.0f, 0.0f, left_seed, right_seed, 1.0f, &detail, false);
    const float step = (left - history.reference[0]).cwiseAbs().maxCoeff();
    const bool passed = branches.size() >= 2 && success.first && left.allFinite() &&
        step > 1e-6f && step <= history.maxJointStep + 1e-6f && cost(left) < before;
    if (!passed) {
        std::cerr << "Wrist branch tracking failed: theta=" << sample.theta
                  << " success=" << success.first
                  << " branches=" << branches.size() << " step=" << step
                  << " before=" << before << " after=" << cost(left)
                  << '\n';
    }
    return passed;
}

}  // namespace

int main() {
    YAML::Node config = loadHotelYaml(
        PROJECT_SOURCE_DIR "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
    // 固定录制时的误差权重，避免本地调参改变回归目标。
    config["left_arm"]["approximate_ik"]["orientation_weight"] = 0.2f;
    const std::array<RecordedSample, 2> samples = {{
        {{-0.0491099221f, 0.762845036f, 0.0417780549f},
         {0.164557204f, 0.729411089f, 0.603226543f, -0.277485365f},
         {0.159782946f, 1.32826328f, 0.970132709f, -0.370546579f,
          0.226786777f, 0.733038187f, -1.13337553f}, 1.10f},
        {{-0.0516805928f, 0.759226798f, 0.0410915796f},
         {0.193525123f, 0.698219747f, 0.615287221f, -0.310578248f},
         {0.0362153351f, 1.34061027f, 1.47933972f, -0.370546579f,
          0.500251353f, 0.733038187f, -1.51843619f}, 1.50f}
    }};
    bool passed = true;
    for (const auto& sample : samples) {
        passed = checkRecordedBranch(config, sample) && passed;
    }
    // 用同一受限腕姿态覆盖共点肩部实现，防止只修物流轴间平移路径。
    YAML::Node coincident_axis_config = YAML::Clone(config);
    coincident_axis_config["left_arm"]["shoulder_inter_axis_translation"] =
        std::vector<float>{0.0f, 0.0f, 0.0f};
    for (const auto& sample : samples) {
        passed = checkRecordedBranch(coincident_axis_config, sample) && passed;
    }
    return passed ? 0 : 1;
}
