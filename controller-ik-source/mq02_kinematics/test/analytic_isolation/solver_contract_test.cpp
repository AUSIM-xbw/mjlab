#include "solver/analytic_ik/analytic_factory.h"
#include "solver/analytic_ik/express/express_analytic_solver.h"
#include "postprocess/analytic/analytic_postprocess.h"
#include <iostream>
#include <stdexcept>

namespace {
void require(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
void same(const Eigen::VectorXf& a, const Eigen::VectorXf& b) {
    require(a.size()==b.size(), "joint dimension differs");
    for(int i=0;i<a.size();++i) require((std::isnan(a[i]) && std::isnan(b[i])) || a[i]==b[i], "joint result differs");
}
void run(const std::string& modelName, const std::string& section, const std::string& mode) {
    auto config=YAML::LoadFile(std::string(PROJECT_SOURCE_DIR)+"/config/"+modelName+"/analytic_ik_service_node.yaml");
    config[section]["waist_control_mode"]=mode;
    auto solver=ik::makeAnalyticSolver(config);
    auto options=std::make_shared<ik::AnalyticOptions>();options->config=config;options->general_section=section;
    auto init=solver->init({"analytic",options});
    require(init.status==ik::SolverStatus::Ready, "express init: "+init.message);
    auto io=std::dynamic_pointer_cast<const ik::WaistIoDescription>(init.model_description);
    require(io && !io->lift && io->pose_trajectory_offset_ns==0, "express IO description");
    ik::express_core::WholeBodyKinematic oracle(config);
    oracle.pWaistKine->fixRuntimeChassis();
    auto input=std::make_shared<ik::AnalyticInput>();
    input->feedback.qpos.resize(17);
    auto cfg=config[section];
    for(int i=0;i<3;++i) input->feedback.qpos[i]=cfg["reset_home_waist_qpos"][i].as<float>();
    for(int i=0;i<7;++i) {
        input->feedback.qpos[3+i]=cfg["reset_home_left_qpos"][i].as<float>();
        input->feedback.qpos[10+i]=cfg["reset_home_right_qpos"][i].as<float>();
    }
    input->feedback.latest_message_valid=true;input->feedback.received_steady_ns=1000000000;
    input->received_steady_ns=1000000000;input->enabled={true,true};
    Eigen::Vector3f waist;
    for(int i=0;i<3;++i) waist[i]=input->feedback.qpos[i]/io->direction[i];
    Eigen::Matrix4f shoulders[2],body;
    oracle.pWaistKine->forward(waist[0],waist[1],waist[2],shoulders[0],shoulders[1],body);
    ik::express_core::whole_body::WholeBodySamplingInput direct;
    for(int side=0;side<2;++side) {
        auto* arm=side?oracle.pRightArmKine.get():oracle.pLeftArmKine.get();
        direct.joints[side]=input->feedback.qpos.segment(3+7*side,7);
        Eigen::Matrix4f local;
        require(arm->forwardTargetPose(direct.joints[side],local),"fixture FK");
        require(arm->estimateThetaFromJoint(local,direct.joints[side],direct.theta[side]),"fixture theta");
        input->targets[side]=shoulders[side]*local;
    }
    direct.targets=input->targets;direct.attraction_enabled=input->enabled;
    direct.height=waist[0];direct.pitch=waist[1];direct.yaw=waist[2];
    const auto params=config["wbs_solver"]["solver_params"];
    const float step=params["theta_step_rad"]?params["theta_step_rad"].as<float>():.05f;
    ik::express_core::whole_body::WholeBodySamplingResult expected;
    if(mode=="operator_passive") {
        const char* keys[]={"waist1_enabled","waist2_enabled","waist3_enabled"};
        Eigen::Vector3f lo{oracle.pWaistKine->getHeightLowerBound(),oracle.pWaistKine->getPitchLowerBound(),oracle.pWaistKine->getYawLowerBound()};
        Eigen::Vector3f hi{oracle.pWaistKine->getHeightUpperBound(),oracle.pWaistKine->getPitchUpperBound(),oracle.pWaistKine->getYawUpperBound()};
        for(int i=0;i<3;++i) if(!cfg[keys[i]].as<bool>()) lo[i]=hi[i]=waist[i];
        oracle.pWaistKine->setRuntimeWaistLimits(lo[0],hi[0],lo[1],hi[1],lo[2],hi[2]);
        ik::express_core::whole_body::WaistMotionHistory motion;
        direct.waist_motion=motion.prepare(1,waist,oracle.pWaistKine->getWaistMotionConfig());
        // Original measured-wrist yaw attraction is computed from feedback.
        if(oracle.pWaistKine->yawMidpointUsesMeasuredWrists()) {
            std::array<Eigen::Vector3f,2> wrists;
            for(int side=0;side<2;++side) {
                Eigen::Vector3f elbow,wrist;
                auto* arm=side?oracle.pRightArmKine.get():oracle.pLeftArmKine.get();
                require(arm->forwardLinkPositions(direct.joints[side],elbow,wrist),"wrist FK");
                wrists[side]=shoulders[side].block<3,3>(0,0)*wrist+shoulders[side].block<3,1>(0,3);
            }
            direct.measured_wrist_positions=wrists;
        }
        expected=ik::express_core::whole_body::solveWholeBodySampling(oracle,direct,step);
    } else {
        ik::express_core::whole_body::WaistSample sample;sample.height=waist[0];sample.pitch=waist[1];sample.yaw=waist[2];
        expected=ik::express_core::whole_body::solveThetaSamplingAtBody(oracle,direct,sample,step);
    }
    ik::PreparedFrame frame;frame.payload=input;frame.input.ticket={1,"primary",1,1,0};
    frame.input.source_stamp_ns=1795675210123456789LL;frame.input.targets.push_back({1,{}});
    ik::SolverContext context{1000000000,nullptr};
    auto result=solver->step(frame,context);
    require(result.status==ik::SolverStatus::Ready,"step: "+result.message);
    auto out=std::dynamic_pointer_cast<const ik::ExpressOutput>(result.output);
    require(out && out->publishable[0]==expected.selected && out->publishable[1]==expected.selected,"selection differs");
    require(expected.selected,"home fixture must solve");
    same(out->joints[0],expected.candidate.left_joint_cmd);same(out->joints[1],expected.candidate.right_joint_cmd);
    require(out->diagnostic.candidate.cost==expected.candidate.cost,"candidate cost differs");
    if (mode == "operator_passive" && oracle.pWaistKine->getWaistMotionConfig().enabled) {
        const auto state = std::dynamic_pointer_cast<const ik::ExpressState>(result.proposed_state);
        const Eigen::Vector3f reference{out->geometry_waist[0], out->geometry_waist[1], out->geometry_waist[2]};
        const double original_stamp = double(1795675210) + double(123456789) * 1e-9;
        const double next_stamp = double(1795675210) + double(143456789) * 1e-9;
        const auto motion = state->sources.at("primary").waist_motion.prepare(next_stamp, reference,
            oracle.pWaistKine->getWaistMotionConfig());
        require(motion.dt == float(next_stamp - original_stamp), "source timestamp changed motion-history dt");
    }

    ik::recordPublication(result,false,context.published);require(!context.published,"failed send committed");
    auto retry=solver->step(frame,context);
    same(std::dynamic_pointer_cast<const ik::ExpressOutput>(retry.output)->joints[0],out->joints[0]);
    ik::recordPublication(result,true,context.published);
    frame.input.ticket.source="model";frame.input.ticket.generation=99;
    auto second=solver->step(frame,context);
    require(second.status==ik::SolverStatus::Ready,"second source failed");
    auto history=std::dynamic_pointer_cast<const ik::ExpressState>(second.proposed_state);
    require(history->sources.size()==2,"source history not isolated");
    require(second.ticket.generation==99,"metadata altered");
    input->resync_required=true;context.steady_now_ns=1200000000;
    require(solver->step(frame,context).status==ik::SolverStatus::WaitingFeedback,"stale resync accepted");
    input->resync_required=false;
    require(solver->step(frame,context).status==ik::SolverStatus::WaitingFeedback,"lost interruption after failed seed");
    context.steady_now_ns=1000000000;
    auto reset=std::make_shared<ik::AnalyticResetInput>();reset->feedback=input->feedback;reset->steady_now_ns=2000000000;
    require(solver->reset({"physical reset",reset}).status==ik::SolverStatus::WaitingFeedback,"stale reset accepted");
    reset->steady_now_ns=1000000000;
    require(solver->reset({"physical reset",reset}).status==ik::SolverStatus::Ready,"fresh reset rejected");
    auto after=solver->step(frame,context);
    require(after.status==ik::SolverStatus::Ready,"reset failed to reseed");
    require(std::dynamic_pointer_cast<const ik::ExpressState>(after.proposed_state)->sources.size()==1,"reset retained old session");
    ik::postprocess::AnalyticPostprocess post(*io);
    ik::postprocess::AnalyticCommand command;command.left=out->joints[0];command.right=out->joints[1];
    // Cover zero, near-rollover, nanosecond precision, duplicate and backward
    // source stamps. Output time is metadata, not now or an execution deadline.
    for (const std::int64_t stamp : {0LL, 42990000000LL, 43000000001LL,
            1795675210123456789LL, 1795675210123456789LL, 1000000000LL}) {
        command.stamp.sec = static_cast<std::int32_t>(stamp / 1000000000LL);
        command.stamp.nanosec = static_cast<std::uint32_t>(stamp % 1000000000LL);
        for (bool fromModel : {false, true}) {
            command.from_model = fromModel;
            for (int kind : {0, 1, 2}) {
                command.pose_driven = kind == 0;
                command.gripper_only = kind == 1;
                const auto plan = post.prepare(command);
                require(bool(plan), "postprocess rejected");
                require(plan->joints.header.stamp == command.stamp, "JointState source stamp changed");
                require(plan->trajectory.header.stamp == command.stamp, "trajectory source stamp shifted");
                require(plan->trajectory.points.size() == 1, "trajectory point count changed");
                const auto& point = plan->trajectory.points[0];
                require(point.time_from_start.sec == command.stamp.sec &&
                    point.time_from_start.nanosec == command.stamp.nanosec,
                    "absolute trajectory point time shifted");
            }
        }
    }
}
}
int main() {
    try {
        for(const auto* model:{"MZ2603_V1.0","MZ2603_V1.1"})
            for(const auto* section:{"general_config","auto_general_config"})
                for(const auto* mode:{"hold","operator_active","operator_passive"}) run(model,section,mode);
        auto invalid = YAML::LoadFile(std::string(PROJECT_SOURCE_DIR)+"/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
        auto checkRejected = [&](const YAML::Node& root, const std::string& reason) {
            auto solver = ik::makeAnalyticSolver(root);
            auto options = std::make_shared<ik::AnalyticOptions>(); options->config = root;
            const auto result = solver->init({"invalid", options});
            require(result.status == ik::SolverStatus::InvalidInput && result.message.find(reason) != std::string::npos,
                "expected configuration rejection: " + reason + "; got " + result.message);
        };
        invalid["general_config"]["initial_at_qpos"] = true;
        invalid["general_config"]["waist_joint_cmd"][0] = 100.0;
        checkRejected(invalid, "initial waist outside");
        invalid["general_config"]["initial_at_qpos"] = false;
        invalid["waist_shoulder"]["target_pose_link8_T_ee"][3][3] = 0.5;
        checkRejected(invalid, "invalid target transform");
        auto bad=YAML::Load("analytic_ik: {implementation: unknown}");
        bool rejected=false;try {ik::makeAnalyticSolver(bad);} catch(const std::invalid_argument&) {rejected=true;}
        require(rejected,"unknown selector accepted");
        std::cout << "12 express profiles: adapter/core parity, source/reset/publication and output timestamps passed\n";
    } catch(const std::exception& e) { std::cerr << e.what() << '\n';return 1; }
}
