// Local visualization boundary: production FIFO + Solver, no robot transport.
#include "solver/analytic_ik/analytic_factory.h"
#include "preprocess/adapters/analytic_preprocess.h"
#include <chrono>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: rviz_solver_bridge config.yaml");
        const auto config = YAML::LoadFile(argv[1]);
        auto solver = ik::makeAnalyticSolver(config);
        auto options = std::make_shared<ik::AnalyticOptions>();
        options->config = config;
        const auto initialized = solver->init({"analytic", options});
        if (initialized.status != ik::SolverStatus::Ready)
            throw std::runtime_error(initialized.message);
        const auto io = std::dynamic_pointer_cast<const ik::WaistIoDescription>(initialized.model_description);
        if (!io) throw std::runtime_error("analytic model description is missing");
        ik::Preprocess preprocess;
        auto adapter = std::make_shared<ik::AnalyticPreprocess>(*io,
            config["general_config"]["target_pose_z_offset"].as<float>(0));
        preprocess.attach("analytic", adapter);
        adapter->loadTargetPoseTransforms(config);
        adapter->configureReturnGateEvents(config);
        adapter->configureTargetPoseResync(config["general_config"]["target_pose_resync_timeout_sec"].as<double>(0.3));
        preprocess.declareSolverRequirements("analytic", initialized.capabilities.requirements);
        ik::SolverContext context;
        ik::SolverResult pending;
        std::cout << "@READY@\n" << std::flush;
        std::string line;
        while (std::getline(std::cin, line)) {
            const auto request = YAML::Load(line);
            if (request["commit"]) {
                ik::recordPublication(pending, request["commit"].as<bool>(), context.published);
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            context.steady_now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
            ik::AnalyticJointEvent feedback;
            feedback.received_at = now;
            for (int i = 0; i < 17; ++i) {
                feedback.name.push_back(i < 3 ? "Waist" + std::to_string(i + 1) + "_Joint" :
                    std::string(i < 10 ? "Larm" : "Rarm") + std::to_string((i - 3) % 7 + 1) + "_Joint");
                feedback.position.push_back(request["q"][i].as<double>());
            }
            ik::AnalyticPoseEvent pose;
            pose.received_at = now;
            const auto stamp = request["stamp"].as<int64_t>();
            pose.stamp.sec = stamp / 1000000000;
            pose.stamp.nanosec = stamp % 1000000000;
            pose.poses.resize(3);
            // No lift handle: preserve the configured active lift at reset home.
            if (io->lift) pose.poses[2].position.z =
                config["general_config"]["reset_home_waist_qpos"][0].as<double>();
            for (int side = 0; side < 2; ++side) {
                const auto p = request["poses"][side];
                pose.poses[side].position = {p[0].as<double>(), p[1].as<double>(), p[2].as<double>()};
                pose.poses[side].orientation = {p[3].as<double>(), p[4].as<double>(), p[5].as<double>(), p[6].as<double>()};
            }
            preprocess.pushDecoded("analytic", feedback);
            preprocess.pushDecoded("analytic", pose);
            const auto prepared = preprocess.takePrepared("analytic", stamp, context.steady_now_ns);
            if (prepared.kind != ik::PreparedInput::Kind::Solve)
                throw std::runtime_error("preprocess rejected frame: " + prepared.message);
            const auto started = std::chrono::steady_clock::now();
            pending = solver->step(prepared.frame, context);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
            const auto out = std::dynamic_pointer_cast<const ik::AnalyticOutput>(pending.output);
            // A failed solve retains the displayed state; only a finite accepted
            // combined result may update the local ideal-feedback simulator.
            const bool accepted = out && (out->publishable[0] || out->publishable[1]);
            auto q = feedback.position;
            if (accepted) {
                for (int i = 0; i < 3; ++i)
                    if (out->waist_valid[i]) q[i] = out->waist_publish_input[i] * io->direction[i] * io->output_sign[i];
                for (int side = 0; side < 2; ++side)
                    if (out->publishable[side])
                        for (int j = 0; j < 7; ++j) q[3 + side * 7 + j] = out->joints[side][j];
            }
            std::cout << std::setprecision(10) << "@RESULT@{\"accepted\":" << (accepted ? "true" : "false")
                      << ",\"sides\":[" << (out && out->publishable[0] ? "true" : "false")
                      << "," << (out && out->publishable[1] ? "true" : "false") << "]"
                      << ",\"solve_us\":" << us << ",\"q\":[";
            for (size_t i = 0; i < q.size(); ++i) std::cout << (i ? "," : "") << q[i];
            std::cout << "]}\n" << std::flush;
        }
    } catch (const std::exception& error) {
        std::cerr << "RViz bridge: " << error.what() << '\n';
        return 1;
    }
}
