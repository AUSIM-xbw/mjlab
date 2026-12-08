// Offline solver replay with ideal feedback. No ROS/controller/plant simulation.
#include "solver/analytic_ik/express/express_analytic_solver.h"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
void require(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
Eigen::Matrix4f readPose(std::istream& in) {
    std::array<double, 7> v{};
    std::string token;
    for (auto& x : v) { require(bool(in >> token), "truncated pose"); x = std::stod(token); }
    if (!std::isfinite(v[0])) return Eigen::Matrix4f::Constant(std::numeric_limits<float>::quiet_NaN());
    Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
    pose.block<3, 1>(0, 3) = Eigen::Vector3f(v[0], v[1], v[2]);
    pose.block<3, 3>(0, 0) = Eigen::Quaternionf(v[6], v[3], v[4], v[5]).normalized().toRotationMatrix();
    require(pose.allFinite(), "invalid enabled pose");
    return pose;
}
void writeFixture(const std::string& configPath, const std::string& output) {
    const auto root = YAML::LoadFile(configPath);
    ik::express_core::WholeBodyKinematic model(root);
    Eigen::VectorXf q(17);
    // A feasible FK fixture, not an independent URDF geometry oracle. Pitch is
    // initialized at the production attraction target to isolate yaw response.
    q.head<3>() << 0, root["wbs_solver"]["waist_sampling"]["waist_heuristic_targets"]["waistPitchTarget"].as<float>(), 0;
    for (int side = 0; side < 2; ++side) for (int j = 0; j < 7; ++j)
        q[3 + 7 * side + j] = root["general_config"][side ? "reset_home_right_qpos" : "reset_home_left_qpos"][j].as<float>();
    Eigen::Matrix4f shoulders[2], body;
    model.pWaistKine->forward(q[0], q[1], q[2], shoulders[0], shoulders[1], body);
    YAML::Node result;
    for (int i = 0; i < 17; ++i) result["q"].push_back(q[i]);
    for (int side = 0; side < 2; ++side) {
        const auto* arm = side ? model.pRightArmKine.get() : model.pLeftArmKine.get();
        Eigen::Matrix4f local, offset;
        require(arm->forwardTargetPose(q.segment(3 + 7 * side, 7), local), "fixture FK failed");
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
            offset(i,j) = root[side ? "right_arm" : "left_arm"]["target_pose_link8_T_ee"][i][j].as<float>();
        Eigen::Matrix4f raw = shoulders[side] * local;
        raw(2,3) -= root["general_config"]["target_pose_z_offset"].as<float>();
        raw = (raw * offset.inverse()).eval();
        const Eigen::Quaternionf rotation(raw.block<3,3>(0,0));
        YAML::Node pose;
        for (int j = 0; j < 3; ++j) pose.push_back(raw(j,3));
        for (float x : {rotation.x(), rotation.y(), rotation.z(), rotation.w()}) pose.push_back(x);
        result["poses"].push_back(pose);
    }
    std::ofstream file(output);
    require(bool(file), "fixture output unavailable");
    file << result << '\n';
}
}
int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "--fixture") {
            writeFixture(argv[2], argv[3]);
            return 0;
        }
        require(argc == 5, "usage: express_yaw_frequency_replay CONFIG INPUT OUTPUT config|legacy|pitch-legacy");
        auto config = YAML::LoadFile(argv[1]);
        if (std::string(argv[4]) == "legacy") {
            config["wbs_solver"]["waist_sampling"]["waist_motion"]["yaw_time_normalization"] = false;
            config["wbs_solver"]["waist_sampling"]["waist_motion"]["pitch_time_normalization"] = false;
        } else if (std::string(argv[4]) == "pitch-legacy") {
            config["wbs_solver"]["waist_sampling"]["waist_motion"]["pitch_time_normalization"] = false;
        } else require(std::string(argv[4]) == "config", "unknown mode");
        ik::ExpressAnalyticSolver solver;
        auto options = std::make_shared<ik::AnalyticOptions>();
        options->config = config;
        const auto init = solver.init({"frequency-replay", options});
        require(init.status == ik::SolverStatus::Ready, init.message);
        const auto io = std::dynamic_pointer_cast<const ik::WaistIoDescription>(init.model_description);
        require(bool(io), "missing model description");
        std::ifstream input(argv[2]);
        std::ofstream out(argv[3]);
        require(bool(input) && bool(out), "input/output file unavailable");
        std::string line;
        require(bool(std::getline(input, line)), "initial feedback missing");
        Eigen::VectorXf feedback(17);
        std::istringstream seed(line);
        for (int i = 0; i < 17; ++i) require(bool(seed >> feedback[i]), "invalid initial feedback");
        std::int64_t sourceEpoch = 1796638600000000000LL;
        // Bag fixtures append their actual first source stamp. Synthetic cases
        // use a fixed Unix epoch; keep sec/nanosec conversion in Solver intact.
        seed >> sourceEpoch;
        std::array<Eigen::Matrix4f, 2> offsets;
        for (int s = 0; s < 2; ++s) for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
            offsets[s](i,j) = config[s ? "right_arm" : "left_arm"]["target_pose_link8_T_ee"][i][j].as<float>();
        const float z = config["general_config"]["target_pose_z_offset"].as<float>();
        ik::SolverContext context;
        std::size_t index = 0;
        out << std::setprecision(12)
            << "t,source_stamp_ns,dt,mask,publish,selected,yaw,pitch,target_yaw,velocity,acceleration,jerk,left_ep,right_ep,left_exact,right_exact,cost,accel_cost,samples,solve_us,target_pitch\n";
        double previousTime = 0, previousDt = 0, previousYaw = feedback[0], previousVelocity = 0, previousAcceleration = 0;
        while (std::getline(input, line)) {
            if (line.empty()) continue;
            std::istringstream row(line);
            double t = 0;
            int publish = 0, resync = 0;
            require(bool(row >> t >> publish >> resync), "invalid frame header");
            auto payload = std::make_shared<ik::AnalyticInput>();
            for (int side = 0; side < 2; ++side) {
                const auto pose = readPose(row);
                payload->enabled[side] = pose.allFinite();
                payload->targets[side] = pose * offsets[side];
                payload->targets[side](2,3) += z;
                payload->raw_hand_positions[side] = pose.block<3, 1>(0,3);
            }
            context.steady_now_ns = 1000000000LL + std::llround(t * 1e9);
            payload->feedback.qpos = feedback;
            payload->feedback.received_steady_ns = context.steady_now_ns;
            payload->feedback.latest_message_valid = true;
            payload->received_steady_ns = context.steady_now_ns;
            payload->resync_required = resync != 0;
            ik::PreparedFrame frame;
            frame.payload = payload;
            frame.input.ticket = {++index, "primary", 1, 1, 0};
            frame.input.source_stamp_ns = sourceEpoch + std::llround(t * 1e9);
            frame.input.targets.push_back({frame.input.source_stamp_ns, {}, nullptr, 0, 0});
            const auto begin = std::chrono::steady_clock::now();
            const auto result = solver.step(frame, context);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
            require(result.status == ik::SolverStatus::Ready, "step failed: " + result.message);
            const auto command = std::dynamic_pointer_cast<const ik::ExpressOutput>(result.output);
            require(bool(command), "missing solver output");
            const auto oldHistory = context.published;
            ik::recordPublication(result, publish != 0, context.published);
            if (!publish) require(context.published == oldHistory, "failed publication advanced history");
            if (publish) {
                for (int axis = 0; axis < 3; ++axis) if (command->waist_valid[axis])
                    feedback[axis] = command->waist_publish_input[axis] * io->direction[axis];
                for (int side = 0; side < 2; ++side) if (command->publishable[side])
                    feedback.segment(3 + 7 * side, 7) = command->joints[side];
            }
            const double dt = index > 1 ? t - previousTime : 0;
            const double velocity = publish && dt > 0 ? (feedback[0] - previousYaw) / dt : 0;
            const double acceleration = previousDt > 0 ? 2 * (velocity - previousVelocity) / (dt + previousDt) : 0;
            const double jerk = dt > 0 ? (acceleration - previousAcceleration) / dt : 0;
            const auto& r = command->diagnostic;
            out << t << ',' << frame.input.source_stamp_ns << ',' << dt << ','
                << int(payload->enabled[0]) + 2 * int(payload->enabled[1]) << ',' << publish << ','
                << r.selected << ',' << feedback[0] << ',' << feedback[1] << ',' << r.effective_waist_targets.waist_height << ','
                << velocity << ',' << acceleration << ',' << jerk << ',' << r.diagnostic.left.error.ep << ','
                << r.diagnostic.right.error.ep << ',' << r.candidate.left_exact << ',' << r.candidate.right_exact << ','
                << r.candidate.cost << ',' << r.waist_acceleration_cost << ',' << r.evaluated_samples << ',' << us << ',' << r.effective_waist_targets.waist_pitch << '\n';
            // Derivatives describe actual publication knots. A failed send is
            // an attempt, not a held knot to insert into the controller input.
            if (publish) {
                previousTime = t;
                previousYaw = feedback[0];
                previousVelocity = velocity;
                previousAcceleration = acceleration;
                previousDt = dt;
            }
        }
        require(index > 0, "empty replay");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
    } catch (...) {
        std::cerr << "unknown frequency replay failure\n";
    }
    return 1;
}
