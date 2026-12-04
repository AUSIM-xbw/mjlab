#include "transport/ros/skeleton_ros.h"
#include "common/robot_model/global_params.h"
#include "human2robot/human2robot_constraint.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>

// 标定回归复用后文的里程计模式检查，声明须先于首次调用。
void checkBaseOdomMapping(const YAML::Node& yaml, const std::string& directory);

namespace {
using namespace analytic_ik_service;

void require(bool value, const char* message)
{
    if (!value) {
        throw std::runtime_error(message);
    }
}

Eigen::Matrix4d pose(double x, double y, double z)
{
    Eigen::Matrix4d result = Eigen::Matrix4d::Identity();
    result.topRightCorner<3, 1>() = Eigen::Vector3d(x, y, z);
    return result;
}

Eigen::Matrix4d messageTarget(const trajectory_msgs::msg::JointTrajectory& message, const std::string& side)
{
    const auto value = [&](const char* component) {
        const auto name = side + "_target_" + component;
        const auto found = std::find(message.joint_names.begin(), message.joint_names.end(), name);
        require(found != message.joint_names.end(), "missing target pose field");
        return message.points.front().positions.at(std::distance(message.joint_names.begin(), found));
    };
    Eigen::Quaterniond q(value("qw"), value("qx"), value("qy"), value("qz"));
    require(std::abs(q.norm() - 1.0) < 1e-12 && q.w() >= 0.0,
            "published target quaternion is not normalized/canonical");
    auto result = pose(value("x"), value("y"), value("z"));
    result.topLeftCorner<3, 3>() = q.toRotationMatrix();
    return result;
}

double namedValue(const trajectory_msgs::msg::JointTrajectory& message, const std::string& name)
{
    const auto found = std::find(message.joint_names.begin(), message.joint_names.end(), name);
    require(found != message.joint_names.end(), "missing named output field");
    return message.points.front().positions.at(std::distance(message.joint_names.begin(), found));
}

void setPose(YAML::Node section, const Eigen::Matrix4d& pose)
{
    YAML::Node rows;
    for (int row = 0; row < 4; ++row) {
        std::vector<double> values;
        for (int col = 0; col < 4; ++col) values.push_back(pose(row, col));
        rows.push_back(values);
    }
    section["target_pose_link8_T_ee"] = rows;
}

Eigen::Matrix4f chassisPose(const human2robot::AnalyticIKInput& body)
{
    Eigen::Matrix4f world = Eigen::Matrix4f::Identity();
    world.topLeftCorner<3, 3>() = Eigen::AngleAxisf(
        body.chassisYaw, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    world(0, 3) = body.chassisX;
    world(1, 3) = body.chassisY;
    return world;
}

void checkUnifiedEeCalibration(const YAML::Node& original_yaml, const std::string& directory,
                              const HumanMotionCaptureData& frame,
                              const Eigen::Matrix4d& world_T_human,
                              const human2robot::AnalyticIKInput& reachable,
                              WholeBodyKinematic& solver)
{
    auto yaml = YAML::Clone(original_yaml);
    Eigen::Matrix4d left = pose(0.031, -0.022, -0.081);
    Eigen::Matrix4d right = pose(-0.017, 0.028, -0.057);
    left.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.31, Eigen::Vector3d::UnitX()) *
        Eigen::AngleAxisd(-0.47, Eigen::Vector3d::UnitZ())).toRotationMatrix();
    right.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(-0.52, Eigen::Vector3d::UnitY()) *
        Eigen::AngleAxisd(0.23, Eigen::Vector3d::UnitX())).toRotationMatrix();
    setPose(yaml["left_arm"], left);
    setPose(yaml["right_arm"], right);
    // Deliberately leave the Skill mapping's legacy copies unchanged. The same
    // unified YAML used by /target_pose must control the final retarget input.
    auto config = loadRetargetRuntimeConfig(yaml, directory);
    // 出厂配置是 enable=false，即底盘由遥杆接管、底盘位姿改由 odom 提供。本组断言
    // 针对映射数学本身，因此显式固定在「底盘跟随」模式（底盘位姿由髋部反算）。
    // odom 模式另有专门用例。
    config.mapping.chassis_follows = true;
    Human2RobotRetarget mapper;
    require(mapper.initialize(config.mapping).ok, "unified EE calibration initialization failed");
    const auto converted = mapper.retarget(frame, std::nullopt);
    require(converted.ikInput && converted.robotConstraints, "controller conversion failed");
    const Eigen::Matrix4d left_controller = world_T_human * frame.coordinates.at("RobotLeftEETarget");
    const Eigen::Matrix4d right_controller = world_T_human * frame.coordinates.at("RobotRightEETarget");
    require(converted.ikInput->leftAnalyticEE.isApprox((left_controller * left).cast<float>(), 1e-6),
            "left controller must right-multiply unified YAML calibration exactly once");
    require(converted.ikInput->rightAnalyticEE.isApprox((right_controller * right).cast<float>(), 1e-6),
            "right controller must right-multiply its own unified YAML calibration exactly once");
    require(converted.robotConstraints->leftEE.isApprox(left_controller, 1e-10) &&
            converted.robotConstraints->rightEE.isApprox(right_controller, 1e-10),
            "conversion changed raw world controller constraints");
    require(!converted.ikInput->leftAnalyticEE.isApprox((left_controller * left * left).cast<float>(), 1e-4) &&
            !converted.ikInput->rightAnalyticEE.isApprox((right_controller * right * right).cast<float>(), 1e-4),
            "double-calibration guard is ineffective");

    auto reachable_frame = frame;
    reachable_frame.coordinates["RobotLeftEETarget"] =
        world_T_human.inverse() * reachable.leftAnalyticEE.cast<double>() * left.inverse();
    reachable_frame.coordinates["RobotRightEETarget"] =
        world_T_human.inverse() * reachable.rightAnalyticEE.cast<double>() * right.inverse();
    const auto targets = mapper.retarget(reachable_frame, std::nullopt);
    require(targets.ikInput.has_value(), "reachable controller conversion failed");
    auto input = reachable;
    input.leftAnalyticEE = targets.ikInput->leftAnalyticEE;
    input.rightAnalyticEE = targets.ikInput->rightAnalyticEE;
    for (const auto mode : {RetargetSolverMode::Theta, RetargetSolverMode::ChassisWaist}) {
        auto options = config.solve;
        options.mode = mode;
        auto result = solveRetargetFrame(solver, input, options, {});
        require(result.valid && result.exact, "calibrated target not solved exactly by sampling branch");
        Eigen::Matrix4f ls, rs, waist, le, re;
        solver.pWaistKine->forward(result.body.waistHeight, result.body.waistPitch, result.body.waistYaw,
                                  ls, rs, waist);
        require(solver.pLeftArmKine->forwardTargetPose(result.left, le) &&
                solver.pRightArmKine->forwardTargetPose(result.right, re), "calibrated solution FK failed");
        // Analytic-target boundary regression; independent URDF truth is checked
        // separately by the integration test with the unmodified URDF fixture.
        require((chassisPose(result.body) * ls * le).isApprox(input.leftAnalyticEE, 2e-4) &&
                (chassisPose(result.body) * rs * re).isApprox(input.rightAnalyticEE, 2e-4),
                "sampling branch omitted/reapplied calibration or changed its world target");
    }

    auto bad_yaml = YAML::Clone(yaml);
    bad_yaml["right_arm"]["target_pose_link8_T_ee"][0][0] = 2.0;
    bool rejected = false;
    try { loadRetargetRuntimeConfig(bad_yaml, directory); }
    catch (const std::exception&) { rejected = true; }
    require(rejected, "non-rigid EE calibration accepted");
    bad_yaml = YAML::Clone(yaml);
    bad_yaml["retarget"]["pico_controller_T_link8"][3][2] = 1.0;
    rejected = false;
    try { loadRetargetRuntimeConfig(bad_yaml, directory); }
    catch (const std::exception&) { rejected = true; }
    require(rejected, "non-rigid raw controller calibration accepted");
    bad_yaml = YAML::Clone(yaml);
    bad_yaml["left_arm"]["joint_names"][0] = "left_target_x";
    rejected = false;
    try { loadRetargetRuntimeConfig(bad_yaml, directory); }
    catch (const std::exception&) { rejected = true; }
    require(rejected, "joint name collision with target metadata accepted");

    // 底盘速度支链：整块可选，但一旦开启，安全关键项一律没有默认值。
    {
        auto chassis = YAML::Clone(yaml);
        chassis["retarget"].remove("chassis_cmd");
        require(!loadRetargetRuntimeConfig(chassis, directory).chassis_cmd.enable,
                "an absent chassis_cmd block must leave the chassis command disabled");
        // 出厂配置必须能加载，且出厂就是关闭的。
        require(!loadRetargetRuntimeConfig(yaml, directory).chassis_cmd.enable,
                "shipped retarget config must ship with the chassis command disabled");

        auto enabled = YAML::Clone(yaml);
        enabled["retarget"]["chassis_cmd"]["enable"] = true;
        const auto loaded = loadRetargetRuntimeConfig(enabled, directory);
        require(loaded.chassis_cmd.enable &&
                loaded.chassis_cmd.cmd_vel_topic == "/cmd_vel_viservo" &&
                loaded.chassis_cmd.odom_topic == "/LIO/odom_vehicle",
                "enabled chassis_cmd block was not retained");

        const auto reject = [&](const char* what, const std::function<void(YAML::Node&)>& mutate) {
            auto candidate = YAML::Clone(enabled);
            mutate(candidate);
            bool refused = false;
            try { loadRetargetRuntimeConfig(candidate, directory); }
            catch (const std::exception&) { refused = true; }
            require(refused, what);
        };
        reject("chassis_cmd missing enable accepted", [](YAML::Node& n) {
            n["retarget"]["chassis_cmd"].remove("enable");
        });
        reject("chassis_cmd with an empty cmd_vel topic accepted", [](YAML::Node& n) {
            n["retarget"]["chassis_cmd"]["cmd_vel_topic"] = "";
        });
        reject("chassis_cmd missing max_output_vel_mps accepted", [](YAML::Node& n) {
            n["retarget"]["chassis_cmd"]["lazy_base"].remove("max_output_vel_mps");
        });
        reject("chassis_cmd missing drift_correction_gain accepted", [](YAML::Node& n) {
            n["retarget"]["chassis_cmd"].remove("drift_correction_gain");
        });
        reject("chassis_cmd with an inverted hysteresis band accepted", [](YAML::Node& n) {
            n["retarget"]["chassis_cmd"]["lazy_base"]["xy_enter_m"] = 0.001;
        });
        reject("chassis_cmd with an out-of-range drift gain accepted", [](YAML::Node& n) {
            n["retarget"]["chassis_cmd"]["drift_correction_gain"] = 1.5;
        });
        reject("chassis_cmd with a non-positive odom timeout accepted", [](YAML::Node& n) {
            n["retarget"]["chassis_cmd"]["odom_timeout_sec"] = 0.0;
        });
        reject("chassis_cmd with an unsupported solver mode accepted", [](YAML::Node& n) {
            n["retarget"]["solver_mode"] = "chassis-waist";
        });
        // 关闭时这些键都不读，缺失也不该抛——运维先把代码放上去、之后再打开。
        auto disabled = YAML::Clone(enabled);
        disabled["retarget"]["chassis_cmd"]["enable"] = false;
        disabled["retarget"]["chassis_cmd"].remove("cmd_vel_topic");
        disabled["retarget"]["solver_mode"] = "chassis-waist";
        require(!loadRetargetRuntimeConfig(disabled, directory).chassis_cmd.enable,
                "a disabled chassis_cmd block must not validate its remaining keys");
    }

    checkBaseOdomMapping(yaml, directory);

    auto missing = config.mapping;
    missing.left_target_pose_link8_T_ee.reset();
    require(!mapper.initialize(missing).ok && !mapper.retarget(frame, std::nullopt).ikInput,
            "missing EE calibration retained an old calibration or defaulted to identity");
    auto invalid = config.mapping;
    (*invalid.right_target_pose_link8_T_ee)(0, 0) = 2.0;
    require(!mapper.initialize(invalid).ok && !mapper.retarget(frame, std::nullopt).ikInput,
            "class interface accepted non-rigid EE calibration");
    require(mapper.initialize(config.mapping).ok && mapper.retarget(frame, std::nullopt).ikInput,
            "mapper did not recover after invalid calibration");
}

HumanMotionCaptureData reference(const std::string& path)
{
    HumanMotionCaptureData result;
    for (const auto& item : YAML::LoadFile(path)["coordinates"]) {
        Eigen::Matrix4d matrix;
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                matrix(row, col) = item.second[row][col].as<double>();
            }
        }
        result.coordinates[item.first.as<std::string>()] = matrix;
    }
    return result;
}

geometry_msgs::msg::PoseArray picoFrame(const HumanMotionCaptureData& input,
                                      const RetargetRuntimeConfig& config)
{
    geometry_msgs::msg::PoseArray message;
    message.header.frame_id = config.input_frame;
    message.poses.resize(30);
    for (auto& item : message.poses) {
        item.orientation.w = 1.0;
    }
    const std::vector<std::pair<int, std::string>> bindings{
        {0, "Hips"}, {13, "LeftShoulder"}, {14, "RightShoulder"},
        {16, "LeftArm"}, {17, "RightArm"}, {18, "LeftForeArm"}, {19, "RightForeArm"},
        {20, "LeftHand"}, {21, "RightHand"}, {28, "RobotLeftEETarget"}, {29, "RobotRightEETarget"}};
    for (const auto& binding : bindings) {
        Eigen::Matrix4d raw = config.human_world_T_pico_world.inverse() * input.coordinates.at(binding.second);
        if (binding.first < 24) {
            raw *= config.pico_joint_T_human_joint.inverse();
        } else if (binding.first == 28 || binding.first == 29) {
            // Fixture input is an arm08 target; export its raw device preimage.
            raw *= config.pico_controller_T_link8.inverse();
        }
        auto& target = message.poses[binding.first];
        target.position.x = raw(0, 3);
        target.position.y = raw(1, 3);
        target.position.z = raw(2, 3);
        const Eigen::Quaterniond rotation(raw.topLeftCorner<3, 3>());
        target.orientation.w = rotation.w();
        target.orientation.x = rotation.x();
        target.orientation.y = rotation.y();
        target.orientation.z = rotation.z();
    }
    return message;
}

void checkRawControllerCorrection(const geometry_msgs::msg::PoseArray& raw,
                                  const RetargetRuntimeConfig& config,
                                  Human2RobotRetarget& mapper,
                                  const Eigen::Matrix4d& world_T_human)
{
    HumanMotionCaptureData adapted;
    require(adaptPicoFrame(raw, config, adapted).ok, "raw controller adaptation failed");
    auto identity_config = config;
    identity_config.pico_controller_T_link8.setIdentity();
    HumanMotionCaptureData identity_adapted;
    require(adaptPicoFrame(raw, identity_config, identity_adapted).ok, "identity controller adaptation failed");
    for (const auto& item : adapted.coordinates) {
        if (item.first != "RobotLeftEETarget" && item.first != "RobotRightEETarget") {
            require(item.second.isApprox(identity_adapted.coordinates.at(item.first), 1e-10),
                    "controller correction changed skeleton or tracker poses");
        }
    }
    const auto mapped = mapper.retarget(adapted, std::nullopt);
    require(mapped.ikInput.has_value(), "corrected controller mapping failed");
    for (int index : {28, 29}) {
        const auto& source = raw.poses[index];
        const Eigen::Quaterniond q(source.orientation.w, source.orientation.x,
                                   source.orientation.y, source.orientation.z);
        const Eigen::Matrix3d rotation = q.normalized().toRotationMatrix();
        Eigen::Matrix4d target = Eigen::Matrix4d::Identity();
        // Independent geometric expectation: reverse local X/Z, retain Y,
        // and move 164 mm along the ORIGINAL controller's local +Z axis.
        target.topLeftCorner<3, 3>() = rotation;
        target.topLeftCorner<3, 3>().col(0) *= -1.0;
        target.topLeftCorner<3, 3>().col(2) *= -1.0;
        target.topRightCorner<3, 1>() = Eigen::Vector3d(
            source.position.x, source.position.y, source.position.z) + 0.164 * rotation.col(2);
        const Eigen::Matrix4d expected = config.human_world_T_pico_world * target;
        const char* name = index == 28 ? "RobotLeftEETarget" : "RobotRightEETarget";
        require(adapted.coordinates.at(name).isApprox(expected, 1e-10),
                "raw controller correction missing, reversed, or applied in world axes");
        Eigen::Matrix4d raw_pose = Eigen::Matrix4d::Identity();
        raw_pose.topLeftCorner<3, 3>() = rotation;
        raw_pose.topRightCorner<3, 1>() = Eigen::Vector3d(
            source.position.x, source.position.y, source.position.z);
        require(identity_adapted.coordinates.at(name).isApprox(
                    config.human_world_T_pico_world * raw_pose, 1e-10),
                "controller calibration is hardcoded instead of configurable");
        const auto& calibration = index == 28 ? config.mapping.left_target_pose_link8_T_ee :
                                                config.mapping.right_target_pose_link8_T_ee;
        const auto& analytic = index == 28 ? mapped.ikInput->leftAnalyticEE : mapped.ikInput->rightAnalyticEE;
        require(analytic.isApprox((world_T_human * expected * *calibration).cast<float>(), 1e-6),
                "controller correction must precede arm08-to-analytic calibration exactly once");
    }
}

}  // namespace

namespace {
void disablePose(geometry_msgs::msg::Pose& pose)
{
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    pose.position.x = pose.position.y = pose.position.z = nan;
    pose.orientation.x = pose.orientation.y = pose.orientation.z = pose.orientation.w = nan;
}

void checkSingleArmMapping(const geometry_msgs::msg::PoseArray& raw,
                           const RetargetRuntimeConfig& config,
                           Human2RobotRetarget& mapper)
{
    HumanMotionCaptureData both;
    require(adaptPicoFrame(raw, config, both).ok, "dual-arm adapter failed");
    const auto baseline = mapper.retarget(both, std::nullopt);
    for (bool left_enabled : {true, false}) {
        auto single_raw = raw;
        disablePose(single_raw.poses[left_enabled ? 29 : 28]);
        HumanMotionCaptureData single;
        require(adaptPicoFrame(single_raw, config, single).ok, "single-arm adapter rejected NaN controller");
        require(single.enabled.left == left_enabled && single.enabled.right != left_enabled,
                "adapter lost independent activation mask");
        require(single.coordinates.count(left_enabled ? "RobotRightEETarget" : "RobotLeftEETarget") == 0,
                "disabled controller coordinate was fabricated");
        // A disabled arm's SEW must not be computed, even if its bone points
        // are degenerate. Both torso anchors remain present and required.
        single.coordinates[left_enabled ? "RightForeArm" : "LeftForeArm"] =
            single.coordinates.at(left_enabled ? "RightArm" : "LeftArm");
        const auto result = mapper.retarget(single, std::nullopt);
        require(result.ikInput && result.robotConstraints, "single-arm mapping failed");
        require(result.ikInput->enabled.left == left_enabled &&
                result.ikInput->enabled.right != left_enabled, "IK adapter lost activation mask");
        require(result.robotFrame->coordinates.count(left_enabled ? "rightEE" : "leftEE") == 0,
                "disabled EE was fabricated by mapping");
        const auto& target = left_enabled ? result.ikInput->leftAnalyticEE : result.ikInput->rightAnalyticEE;
        const auto& expected = left_enabled ? baseline.ikInput->leftAnalyticEE : baseline.ikInput->rightAnalyticEE;
        require(target.isApprox(expected, 1e-6), "single-arm mapping changed active calibration");
    }
    auto idle = raw;
    for (auto& pose : idle.poses) disablePose(pose);
    HumanMotionCaptureData no_arms;
    require(adaptPicoFrame(idle, config, no_arms).ok && !no_arms.enabled.any(),
            "idle/disconnect frame treated as invalid input");
    require(no_arms.coordinates.empty() && !mapper.retarget(no_arms, std::nullopt).ikInput,
            "idle frame performed constraint mapping");
}

void checkSingleArmSolvers(WholeBodyKinematic& solver,
                           const human2robot::AnalyticIKInput& known,
                           const RetargetRuntimeConfig& config,
                           const human2robot::RobotConstraints& targets)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // 有辨识度的一对：负值必须原样保留，锁死「不 clamp、不缩放、不取号」。
    const Eigen::Vector2f gripper(0.25f, -0.60f);
    for (auto mode : {RetargetSolverMode::Theta, RetargetSolverMode::ChassisWaist}) {
        RetargetSolveOptions options = config.solve;
        options.mode = mode;
        options.temporal_smoothing = true;
        RetargetSolverState state;
        const auto dual = solveRetargetFrame(solver, known, options, state);
        require(dual.valid, "dual-arm baseline failed");
        state.commit(dual);
        for (bool left_enabled : {true, false, true}) {
            auto single = known;
            single.enabled = {left_enabled, !left_enabled};
            (left_enabled ? single.rightAnalyticEE : single.leftAnalyticEE).setConstant(nan);
            (left_enabled ? single.rightTheta : single.leftTheta) = nan;
            const auto prior_left = state.left_reference;
            const auto prior_right = state.right_reference;
            const float prior_left_theta = state.left_theta, prior_right_theta = state.right_theta;
            const auto solution = solveRetargetFrame(solver, single, options, state);
            require(solution.valid && solution.exact, "single-arm exact solution rejected");
            require((left_enabled ? solution.left : solution.right).allFinite(), "active arm not solved");
            require((left_enabled ? solution.right : solution.left).array().isNaN().all(),
                    "disabled arm retained a finite joint result");
            require(!(left_enabled ? solution.arms.rightExact : solution.arms.leftExact) &&
                    !(left_enabled ? solution.arms.rightSuccess : solution.arms.leftSuccess),
                    "disabled arm incorrectly reported as solved");
            // Success requires the active side only; the inactive input matrix
            // and theta were deliberately poisoned above.
            const auto message = makeRetargetMessage({}, solution, targets, gripper, config);
            const auto& values = message.points.front().positions;
            require(values.size() == 36, "single-arm output changed wire length");
            // 按名字分类而不是索引区间：索引区间在关节块与目标块之间插入字段后会
            // 把新字段静默归到错误的一侧，掩码断言就白测了。
            for (std::size_t i = 0; i < message.joint_names.size(); ++i) {
                const auto& name = message.joint_names[i];
                // 夹爪恒有效：松开控制器不等于要把夹爪置为无效，与非 retarget 链路的
                // 「不得因手臂失败/目标缺失抑制夹爪值」同一条规则。
                if (name == whole_body::kLeftGripperJointName ||
                    name == whole_body::kRightGripperJointName) {
                    require(std::isfinite(values[i]), "gripper masked in single-arm output");
                    continue;
                }
                const bool left_field = name.rfind("left_", 0) == 0 || name.rfind("Larm", 0) == 0;
                const bool right_field = name.rfind("right_", 0) == 0 || name.rfind("Rarm", 0) == 0;
                if (!left_field && !right_field) continue;  // chassis/waist 与使能无关
                const bool disabled = (left_field && !left_enabled) || (right_field && left_enabled);
                require(disabled ? std::isnan(values[i]) : std::isfinite(values[i]),
                        "wrong finite/NaN mask in single-arm output");
            }
            require(std::abs(namedValue(message, whole_body::kLeftGripperJointName) - gripper(0)) < 1e-6 &&
                    std::abs(namedValue(message, whole_body::kRightGripperJointName) - gripper(1)) < 1e-6,
                    "gripper values are not passed through verbatim");
            state.commit(solution);
            require(left_enabled ? state.right_reference == prior_right : state.left_reference == prior_left,
                    "disabled arm overwrote its joint history");
            require(left_enabled ? state.right_theta == prior_right_theta : state.left_theta == prior_left_theta,
                    "disabled arm overwrote its theta history");
            auto invalid = single;
            (left_enabled ? invalid.leftTheta : invalid.rightTheta) = nan;
            const auto failed = solveRetargetFrame(solver, invalid, options, state);
            require(!failed.valid, "enabled arm accepted invalid theta");
            state.commit(failed);
            require(state.committed.body.enabled.left == left_enabled, "failed solve changed committed state");
        }
        auto idle = known;
        idle.enabled = {false, false};
        idle.waistHeight = nan;
        const auto no_solve = solveRetargetFrame(solver, idle, options, state);
        require(!no_solve.valid && no_solve.solve_ms == 0.0, "idle input entered solver");
        state.commit(no_solve);
        require(state.committed.valid, "idle input replaced successful history");
        const auto resumed = solveRetargetFrame(solver, known, options, state);
        require(resumed.valid, "dual-arm resume failed after single-arm frames");
    }
    // 夹爪单发帧：36 项，20 个关节位与 14 个目标位全 NaN，只有夹爪两项有效。
    // 这正是「参考已释放」的旧失效帧被取消的原因——两者在单话题上形状相同，
    // 无法区分；释放改由停更表达。
    const auto gripper_message = makeRetargetGripperMessage({}, config, gripper);
    require(gripper_message.joint_names.size() == 36 &&
            gripper_message.points.front().positions.size() == 36,
            "gripper message changed wire shape");
    // 关节名与参考帧同源：直接复用 config.joint_names，不另建一套。
    require(gripper_message.joint_names.size() == config.joint_names.size() + 14,
            "gripper frame must share the reference frame's wire layout");
    require(std::equal(config.joint_names.begin(), config.joint_names.end(),
                       gripper_message.joint_names.begin()),
            "gripper frame did not reuse the configured joint names");
    for (std::size_t i = 0; i < gripper_message.joint_names.size(); ++i) {
        const auto& name = gripper_message.joint_names[i];
        const bool is_gripper = name == whole_body::kLeftGripperJointName ||
            name == whole_body::kRightGripperJointName;
        require(is_gripper ? std::isfinite(gripper_message.points.front().positions[i])
                           : std::isnan(gripper_message.points.front().positions[i]),
                "gripper-only frame must be NaN everywhere except the two gripper slots");
    }
    require(std::abs(namedValue(gripper_message, whole_body::kLeftGripperJointName) - gripper(0)) < 1e-6 &&
            std::abs(namedValue(gripper_message, whole_body::kRightGripperJointName) - gripper(1)) < 1e-6,
            "gripper-only frame did not carry the commanded values");
}
}  // namespace

// 底盘不跟随（chassis_cmd.enable=false，遥杆接管）时，底盘位姿只能来自 odom：
// 腰部剥离用的偏航与手臂目标所在的 base 系都由它换算。
void checkBaseOdomMapping(const YAML::Node& yaml, const std::string& directory)
{
    auto config = loadRetargetRuntimeConfig(yaml, directory);
    config.mapping.chassis_follows = false;
    Human2RobotRetarget mapper;
    require(mapper.initialize(config.mapping).ok, "odom-mode mapper initialization failed");

    // 全身绕世界 Z 轴转 delta：躯干相对参考姿态的旋转是纯偏航，腰部的两个角度
    // 因此可以精确断言，不需要容差。
    const double delta = 0.5;
    auto turned = reference(config.mapping.reference_path);
    Eigen::Matrix4d spin = Eigen::Matrix4d::Identity();
    spin.topLeftCorner<3, 3>() =
        Eigen::AngleAxisd(delta, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    for (auto& item : turned.coordinates) {
        item.second = spin * item.second;
    }
    // 折肘：参考姿态的双臂共线，SEW 判据会把「肩-肘-腕共线」判为退化。
    for (const auto* side : {"Left", "Right"}) {
        const double sign = std::string(side) == "Left" ? 1.0 : -1.0;
        for (const auto* part : {"ForeArm", "Hand"}) {
            auto& matrix = turned.coordinates[std::string(side) + part];
            matrix(1, 3) -= 0.18;
            matrix(2, 3) -= 0.10;
            matrix.topLeftCorner<3, 3>() =
                Eigen::AngleAxisd(sign * 0.6, Eigen::Vector3d::UnitX()).toRotationMatrix() *
                matrix.topLeftCorner<3, 3>();
        }
    }

    // 1) 没有 odom 一律拒发，且根因写进诊断，供 /retarget/diagnostics 上报。
    const auto missing = mapper.retarget(turned, std::nullopt);
    require(!missing.ikInput && !missing.diagnostics.errors.empty() &&
                missing.diagnostics.errors.front().context == "base_odom",
            "a missing base odom must refuse the frame with a base_odom diagnostic");

    // 2) 锚定拍沿用髋部反算的底盘位姿：整身转 delta 时髋也转 delta，剥离后腰部为 0,
    //    与改动前的历史行为逐位一致，切换当拍不会跳。
    const human2robot::BasePose odom0{1.5, -2.0, 0.4};
    const auto latched = mapper.retarget(turned, odom0);
    require(latched.ikInput && latched.robotConstraints, "odom mode refused the latch frame");
    const human2robot::BasePose anchor{latched.robotConstraints->chassisX,
                                       latched.robotConstraints->chassisY,
                                       latched.robotConstraints->chassisYaw};
    require(std::abs(anchor.yaw - delta) < 1e-9 && std::abs(latched.robotConstraints->waistYaw) < 1e-9,
            "the latch frame must reproduce the hip-derived decomposition exactly");

    // 3) 之后底盘位姿 = 锚点 + odom 增量（平移按帧间相对旋转换算），腰部按实测偏航
    //    剥离，而不是按髋部偏航。
    const double dpsi = 0.35, dx = 0.30, dy = -0.12;
    const double phi = anchor.yaw - odom0.yaw;
    const human2robot::BasePose odom1{odom0.x + dx, odom0.y + dy, odom0.yaw + dpsi};
    const auto moved = mapper.retarget(turned, odom1);
    require(moved.ikInput && moved.robotConstraints, "odom mode refused a moved frame");
    require(std::abs(moved.robotConstraints->chassisX -
                     (anchor.x + std::cos(phi) * dx - std::sin(phi) * dy)) < 1e-9 &&
                std::abs(moved.robotConstraints->chassisY -
                     (anchor.y + std::sin(phi) * dx + std::cos(phi) * dy)) < 1e-9 &&
                std::abs(moved.robotConstraints->chassisYaw - (anchor.yaw + dpsi)) < 1e-9,
            "base pose must be reconstructed from the odom anchor and its delta");
    require(std::abs(moved.robotConstraints->waistYaw - (delta - anchor.yaw - dpsi)) < 1e-9,
            "the waist must peel the measured base yaw, not the hip yaw");
}

int main(int argc, char** argv)
{
    try {
        std::string model = "MZ2501_V1.2";
        std::string fixture_path;
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--model" && i + 1 < argc) {
                model = argv[++i];
            } else if (option == "--fixture" && i + 1 < argc) {
                fixture_path = argv[++i];
            } else {
                throw std::invalid_argument("expected --model <model> or --fixture <path>");
            }
        }
        const std::string directory = std::string(PROJECT_SOURCE_DIR) + "/config/" + model;
        const auto yaml = YAML::LoadFile(directory + "/analytic_ik_service_node.yaml");
        auto config = loadRetargetRuntimeConfig(yaml, directory);
        require(config.robot_model == model, "selected retarget model was not retained");
        require(!config.mapping.chassis_follows,
                "since the shipped chassis_cmd is disabled, the base pose must come from odom");
        // 其余断言针对映射数学本身，固定在「底盘跟随」模式；odom 模式另有专门用例。
        config.mapping.chassis_follows = true;
        for (const auto* unsupported : {"", "MZ2501_V1.1", "MZ2603_V1.0"}) {
            auto invalid = YAML::Clone(yaml);
            invalid["retarget"]["robot_model"] = unsupported;
            bool rejected = false;
            try { loadRetargetRuntimeConfig(invalid, directory); }
            catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "unsupported/unspecified retarget model accepted");
        }
        auto rotation_waist = YAML::Clone(yaml);
        rotation_waist["waist_shoulder"]["waist_type"] = "rotation";
        bool rejected = false;
        try { loadRetargetRuntimeConfig(rotation_waist, directory); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "rotation waist accepted by lift-only retarget path");
        auto neutral = reference(config.mapping.reference_path);
        human2robot::Human2RobotTransform original(config.mapping.mapping_path, neutral);
        auto frame = neutral;
        frame.coordinates["Hips"] = pose(0.3, -0.2, 0.82);
        frame.coordinates["LeftShoulder"] = pose(0.4, -0.2, 1.22);
        frame.coordinates["RightShoulder"] = pose(0.2, -0.2, 1.22);
        frame.coordinates["LeftArm"] = pose(0.5, -0.2, 1.22);
        frame.coordinates["RightArm"] = pose(0.1, -0.2, 1.22);
        frame.coordinates["LeftForeArm"] = pose(0.75, -0.35, 1.12);
        frame.coordinates["RightForeArm"] = pose(-0.15, -0.35, 1.12);
        frame.coordinates["LeftHand"] = pose(0.7, -0.55, 1.17);
        frame.coordinates["RightHand"] = pose(-0.1, -0.55, 1.17);
        frame.coordinates["RobotLeftEETarget"] = pose(0.6, -0.7, 1.2);
        frame.coordinates["RobotRightEETarget"] = pose(0.0, -0.7, 1.2);
        frame.coordinates["RobotLeftEETarget"].topLeftCorner<3, 3>() =
            Eigen::AngleAxisd(0.43, Eigen::Vector3d(1, 2, -1).normalized()).toRotationMatrix();
        frame.coordinates["RobotRightEETarget"].topLeftCorner<3, 3>() =
            Eigen::AngleAxisd(-0.67, Eigen::Vector3d(-2, 1, 1).normalized()).toRotationMatrix();
        auto raw = picoFrame(frame, config);
        HumanMotionCaptureData adapted;
        require(adaptPicoFrame(raw, config, adapted).ok, "valid PICO frame rejected");
        Human2RobotRetarget mapper;
        require(!mapper.retarget(adapted, std::nullopt).ikInput, "uninitialized mapper accepted frame");
        require(mapper.initialize(config.mapping).ok, "mapper initialization failed");
        // Exercise a known nonzero calibration independently of the deployment
        // YAML (which may intentionally select zero controller translation).
        auto controller_test_config = config;
        controller_test_config.pico_controller_T_link8 = Eigen::Matrix4d::Identity();
        controller_test_config.pico_controller_T_link8(0, 0) = -1.0;
        controller_test_config.pico_controller_T_link8(2, 2) = -1.0;
        controller_test_config.pico_controller_T_link8(2, 3) = 0.164;
        checkRawControllerCorrection(raw, controller_test_config, mapper,
                                     original.get("robot_world")->T_robot_human);
        auto mapped = mapper.retarget(adapted, std::nullopt);
        const auto expected = human2robot::Human2RobotRetarget(original, frame).buildConstraint();
        require(mapped.ikInput && expected.robotConstraints,
                "constraints not constructed");
        // The old core supplies independent skeleton constraints, but its
        // mapping file still contains historical EE calibration. Both input
        // paths must apply the explicit production calibration exactly once.
        const auto& left_calibration =
            config.mapping.left_target_pose_link8_T_ee.value();
        const auto& right_calibration =
            config.mapping.right_target_pose_link8_T_ee.value();
        const human2robot::AnalyticIKAdapter expected_adapter(
            left_calibration, right_calibration);
        const auto expected_input =
            expected_adapter.toInput(*expected.robotConstraints);
        for (const auto& item : expected.robotFrame->coordinates) {
            require(mapped.robotFrame->coordinates.at(item.first).isApprox(item.second, 1e-10),
                    "PICO adapter changed old core's global joint pose");
        }
        require(mapped.ikInput->leftAnalyticEE.isApprox(
                    expected_input.leftAnalyticEE, 1e-6) &&
                mapped.ikInput->rightAnalyticEE.isApprox(
                    expected_input.rightAnalyticEE, 1e-6),
                "PICO and normalized BVH inputs differ");
        const Eigen::Matrix4d expected_ee = original.get("robot_world")->T_robot_human *
            frame.coordinates.at("RobotLeftEETarget");
        require(mapped.robotConstraints->leftEE.isApprox(expected_ee, 1e-10),
                "unexpected TCP or skeleton-local offset on arm08 target");
        require(mapped.ikInput->leftAnalyticEE.isApprox(
                    (expected_ee * left_calibration).cast<float>(), 1e-6),
                "arm08 calibration not applied exactly once");
        checkSingleArmMapping(raw, config, mapper);
        const auto original_mapped = mapped;
        frame.coordinates["Hips"](0, 3) += 0.1;
        mapper.retarget(frame, std::nullopt);
        require(mapper.retarget(adapted, std::nullopt).ikInput->waistPitch == original_mapped.ikInput->waistPitch,
                "live frame changed fixed neutral reference");
        auto bad = raw;
        bad.poses.pop_back();
        require(!adaptPicoFrame(bad, config, adapted).ok, "short frame accepted");
        bad = raw;
        bad.poses[18].orientation.w = 0.0;
        bad.poses[18].orientation.x = bad.poses[18].orientation.y = bad.poses[18].orientation.z = 0.0;
        require(!adaptPicoFrame(bad, config, adapted).ok, "zero quaternion accepted");
        bad = raw;
        bad.poses[29].position.x = std::numeric_limits<double>::quiet_NaN();
        require(!adaptPicoFrame(bad, config, adapted).ok, "NaN input accepted");
        for (int index : {24, 25, 26, 27}) {
            bad = raw;
            bad.poses[index].position.x = std::numeric_limits<double>::quiet_NaN();
            bad.poses[index].orientation.w = std::numeric_limits<double>::quiet_NaN();
            require(adaptPicoFrame(bad, config, adapted).ok,
                    "unavailable optional tracker rejected a valid skeleton/controller frame");
            const std::array<const char*, 4> tracker_names{
                "WaistTracker", "LeftAnkleTracker", "RightAnkleTracker", "HeadDevice"};
            require(adapted.coordinates.count(tracker_names[index - 24]) == 0,
                    "unavailable optional tracker fabricated a coordinate");
            const auto without_tracker = mapper.retarget(adapted, std::nullopt);
            require(without_tracker.ikInput &&
                    without_tracker.ikInput->leftAnalyticEE.isApprox(original_mapped.ikInput->leftAnalyticEE) &&
                    without_tracker.ikInput->rightAnalyticEE.isApprox(original_mapped.ikInput->rightAnalyticEE),
                    "optional tracker loss changed retarget targets");
        }
        auto degenerate = frame;
        degenerate.coordinates["LeftForeArm"] = degenerate.coordinates["LeftArm"];
        require(!mapper.retarget(degenerate, std::nullopt).ikInput, "collinear SEW accepted");
        auto missing_reference = config.mapping;
        missing_reference.reference_path = "/missing";
        require(!mapper.initialize(missing_reference).ok && !mapper.retarget(frame, std::nullopt).ikInput,
                "failed reinitialize retained old calibration");
        require(mapper.initialize(config.mapping).ok, "reinitialize failed");

        WholeBodyKinematic solver(yaml);
        // This FK round-trip exercises the adapter contract, not URDF truth.
        human2robot::AnalyticIKInput known;
        known.waistHeight = 0.16f;
        known.waistPitch = 0.2f;
        known.waistYaw = 0.1f;
        known.chassisX = 0.4f;
        known.chassisY = -0.2f;
        known.chassisYaw = 0.3f;
        Eigen::VectorXf left(7), right(7);
        left << 0.2, 0.1, 0.1, -1.0, 0.05, 0.05, 0.1;
        right << -0.2, -0.1, -0.1, -1.0, -0.05, -0.05, 0.1;
        Eigen::Matrix4f ls, rs, waist, lt, rt;
        solver.pWaistKine->forward(known.waistHeight, known.waistPitch, known.waistYaw, ls, rs, waist);
        require(solver.pLeftArmKine->forwardTargetPose(left, lt), "left FK failed");
        require(solver.pRightArmKine->forwardTargetPose(right, rt), "right FK failed");
        Eigen::Matrix4f world = Eigen::Matrix4f::Identity();
        world.topLeftCorner<3, 3>() = Eigen::AngleAxisf(known.chassisYaw, Eigen::Vector3f::UnitZ()).toRotationMatrix();
        world(0, 3) = known.chassisX;
        world(1, 3) = known.chassisY;
        known.leftAnalyticEE = world * ls * lt;
        known.rightAnalyticEE = world * rs * rt;
        require(solver.pLeftArmKine->estimateThetaFromJoint(lt, left, known.leftTheta), "left theta recovery failed");
        require(solver.pRightArmKine->estimateThetaFromJoint(rt, right, known.rightTheta), "right theta recovery failed");
        checkUnifiedEeCalibration(yaml, directory, frame, original.get("robot_world")->T_robot_human,
                                  known, solver);
        checkSingleArmSolvers(solver, known, config, *original_mapped.robotConstraints);
        RetargetSolverState state;
        const auto solution = solveRetargetFrame(solver, known, config.solve, state);
        require(solution.valid, "reachable frame did not solve");
        require(solution.body.chassisX == known.chassisX && solution.body.waistPitch == known.waistPitch,
                "theta search changed body inputs");
        require(!state.has_committed, "solve committed history before publication");
        state.commit(solution);
        const auto committed = state.committed.left;
        auto invalid = known;
        invalid.leftTheta = std::numeric_limits<float>::quiet_NaN();
        const auto failed = solveRetargetFrame(solver, invalid, config.solve, state);
        require(!failed.valid, "invalid solver input accepted");
        state.commit(failed);
        require(state.committed.left == committed, "failed frame poisoned history");
        auto clipped = known;
        clipped.waistHeight = 100.0f;
        const auto limited = solveRetargetFrame(solver, clipped, config.solve, state);
        require(limited.waist_clamped && std::abs(limited.body.waistHeight - 0.27f) < 1e-6,
                "physical waist limits not applied before IK");
        auto search = config.solve;
        search.mode = RetargetSolverMode::ChassisWaist;
        search.temporal_smoothing = true;
        const auto searched = solveRetargetFrame(solver, known, search, state);
        require(searched.valid, "chassis-waist branch did not solve a reachable frame");
        require(searched.body.leftTheta == known.leftTheta && searched.body.rightTheta == known.rightTheta,
                "chassis-waist search changed theta");
        require(searched.body.leftAnalyticEE == known.leftAnalyticEE, "chassis-waist search changed world EE");
        std_msgs::msg::Header header;
        header.stamp.sec = 123;
        header.stamp.nanosec = 456;
        const auto& target_constraints = *original_mapped.robotConstraints;
        const Eigen::Vector2f gripper(0.25f, -0.60f);
        const auto output = makeRetargetMessage(header, solution, target_constraints, gripper, config);
        require(output.points.size() == 1, "retarget must contain exactly one trajectory point");
        require(output.joint_names.size() == 36 && output.points.front().positions.size() == 36 &&
                output.points.front().velocities.empty() && output.points.front().accelerations.empty() &&
                output.points.front().effort.empty(), "JointTrajectory layout mismatch");
        require(output.points.front().time_from_start.sec == 0 &&
                output.points.front().time_from_start.nanosec == 0, "retarget point must be instantaneous");
        require(std::equal(config.joint_names.begin(), config.joint_names.end(), output.joint_names.begin()),
                "existing 22 joint field names/order changed");
        // 夹爪紧跟关节块，目标元数据整体后移两位。顺序在这里锁死：20/21 是夹爪，
        // 22..35 是目标——下游按名字读，但错位会让「按名字读」也读到错的值。
        require(output.joint_names[20] == whole_body::kLeftGripperJointName &&
                output.joint_names[21] == whole_body::kRightGripperJointName,
                "gripper joints must sit immediately after the arm joints");
        const std::vector<std::string> target_names{
            "left_target_x", "left_target_y", "left_target_z", "left_target_qw",
            "left_target_qx", "left_target_qy", "left_target_qz",
            "right_target_x", "right_target_y", "right_target_z", "right_target_qw",
            "right_target_qx", "right_target_qy", "right_target_qz"};
        require(std::equal(target_names.begin(), target_names.end(), output.joint_names.begin() + 22),
                "target pose fields must follow x/y/z/qw/qx/qy/qz order");
        require(messageTarget(output, "left").isApprox(target_constraints.leftEE, 1e-10) &&
                messageTarget(output, "right").isApprox(target_constraints.rightEE, 1e-10),
                "published targets are not the original world arm08 poses");
        const auto searched_output = makeRetargetMessage(header, searched, target_constraints, gripper, config);
        require(std::equal(output.points.front().positions.begin() + 22, output.points.front().positions.end(),
                           searched_output.points.front().positions.begin() + 22),
                "solver mode/body search changed published original targets");
        require(output.header.stamp == header.stamp && output.header.frame_id == "robot_world",
                "output header mismatch");
        require(std::abs(output.points.front().positions[4] + known.waistPitch) < 1e-6 &&
                std::abs(output.points.front().positions[5] - known.waistYaw) < 1e-6,
                "model direction or hardware-only waist sign applied incorrectly");
        if (!fixture_path.empty()) {
            // Export a deterministic integration fixture whose EE targets are
            // reachable for the mapped body, retaining independent SMPL SEW.
            const auto body_frame = mapper.retarget(frame, std::nullopt);
            auto body = *body_frame.ikInput;
            solver.pWaistKine->clampJoints(body.waistHeight, body.waistPitch, body.waistYaw);
            solver.pWaistKine->forward(body.waistHeight, body.waistPitch, body.waistYaw, ls, rs, waist);
            world = Eigen::Matrix4f::Identity();
            world.topLeftCorner<3, 3>() = Eigen::AngleAxisf(body.chassisYaw, Eigen::Vector3f::UnitZ()).toRotationMatrix();
            world(0, 3) = body.chassisX; world(1, 3) = body.chassisY;
            const Eigen::Matrix4d human_world = original.get("robot_world")->T_robot_human.inverse();
            frame.coordinates["RobotLeftEETarget"] = human_world * (world * ls * lt).cast<double>() *
                left_calibration.inverse();
            frame.coordinates["RobotRightEETarget"] = human_world * (world * rs * rt).cast<double>() *
                right_calibration.inverse();
            raw = picoFrame(frame, config);
            YAML::Node fixture;
            fixture["frame_id"] = raw.header.frame_id;
            for (const auto& p : raw.poses) {
                fixture["poses"].push_back(std::vector<double>{p.position.x, p.position.y, p.position.z,
                    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w});
            }
            std::ofstream(fixture_path) << fixture;
        }
        std::cout << "retarget adapter, core parity, solver and output checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
