#include "force_control/acceleration_mpc.h"
#include "solver/analytic_ik/express/core/whole_body_sampling.h"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

Eigen::VectorXf readJointPositions(const YAML::Node& node) {
  const auto positions = node.as<std::vector<float>>();
  return Eigen::Map<const Eigen::VectorXf>(positions.data(), positions.size());
}

void runSmoke(const YAML::Node& config) {
  using namespace ik::express_core;
  const auto general = config["general_config"];
  WholeBodyKinematic ik(config);
  whole_body::WholeBodySamplingInput input;
  input.joints = {readJointPositions(general["left_joint_cmd"]),
                  readJointPositions(general["right_joint_cmd"])};
  const auto waist = readJointPositions(general["waist_joint_cmd"]);
  input.height = waist[0] / ik.pWaistKine->waistJointDirection[0];
  input.pitch = waist[1] / ik.pWaistKine->waistJointDirection[1];
  input.yaw = waist[2] / ik.pWaistKine->waistJointDirection[2];
  ik.pWaistKine->fixRuntimeChassis();

  std::array<Eigen::Matrix4f, 2> shoulders;
  Eigen::Matrix4f body;
  ik.pWaistKine->forward(input.height, input.pitch, input.yaw, shoulders[0],
                        shoulders[1], body);
  std::array<Eigen::Vector3f, 2> wrists;
  for (std::size_t side = 0; side < shoulders.size(); ++side) {
    const auto& arm = side == 0 ? *ik.pLeftArmKine : *ik.pRightArmKine;
    auto goal = input.joints[side];
    goal[0] += side == 0 ? 0.02f : -0.02f;

    Eigen::Matrix4f local_target;
    Eigen::Vector3f elbow;
    Eigen::Vector3f wrist;
    if (!arm.forwardTargetPose(goal, local_target) ||
        !arm.estimateThetaFromJoint(local_target, input.joints[side],
                                    input.theta[side]) ||
        !arm.forwardLinkPositions(input.joints[side], elbow, wrist)) {
      throw std::runtime_error("Failed to construct the IK input");
    }
    input.targets[side] = shoulders[side] * local_target;
    wrists[side] = (shoulders[side] * wrist.homogeneous()).head<3>();
  }
  input.measured_wrist_positions = wrists;
  whole_body::WaistSample fixed_waist;
  fixed_waist.height = input.height;
  fixed_waist.pitch = input.pitch;
  fixed_waist.yaw = input.yaw;
  const auto result = whole_body::solveThetaSamplingAtBody(ik, input, fixed_waist);
  if (!result.config_valid || !result.selected || !result.candidate.exact()) {
    throw std::runtime_error("IK did not select an exact solution for both arms");
  }

  constexpr std::int64_t control_period_ns = 5'000'000;
  force_control::AccelerationMpcConfig mpc_config;
  mpc_config.dt2_ns = control_period_ns;
  force_control::AccelerationMpc mpc(mpc_config);
  force_control::ReferenceGrid grid;
  grid.time_ns = force_control::AccelerationMpc::predictionTimeGrid(
      0, 80'000'000, 20'000'000, control_period_ns);
  grid.v.assign(grid.time_ns.size(), 0.0);
  const std::array<float, 2> goals{
      result.candidate.left_joint_cmd[0], result.candidate.right_joint_cmd[0]};

  for (std::size_t side = 0; side < goals.size(); ++side) {
    mpc.reset();
    grid.q.assign(grid.time_ns.size(), goals[side]);
    const auto command = mpc.solve({0, input.joints[side][0], 0.0}, grid, 0.0);
    if (command.status != force_control::AccelerationMpcStatus::kSolved ||
        command.next.time_ns != control_period_ns ||
        !std::isfinite(command.acceleration) ||
        std::abs(command.acceleration) > mpc_config.max_acceleration ||
        command.acceleration * (goals[side] - input.joints[side][0]) <= 0.0) {
      throw std::runtime_error("MPC did not generate a valid tracking command");
    }
    std::cout << (side == 0 ? "left" : "right") << " acceleration "
              << command.acceleration << " rad/s^2 at " << command.next.time_ns
              << " ns\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: mz2603_offline_core_smoke CONFIG\n";
    return 2;
  }
  try {
    runSmoke(YAML::LoadFile(argv[1]));
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
