// The same deterministic driver is compiled against the pinned original branch
// and the migrated core. No expected values are computed by the other binary.
#if EXPRESS
#if ORIGINAL
#include "whole_body_sampling.h"
using Model = MQ02_WholeBodyKinematic;
#else
#include "solver/analytic_ik/express/core/whole_body_sampling.h"
using namespace ik::express_core;
using Model = ik::express_core::WholeBodyKinematic;
#endif
#else
#if ORIGINAL
#include "kinematic.h"
using Model = MQ02_WholeBodyKinematic;
#else
#include "solver/analytic_ik/hotel/core/kinematic.h"
using Model = WholeBodyKinematic;
#endif
#endif
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

int runReplay(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: core_replay CONFIG OUTPUT SECTION\n";
        return 2;
    }
    const auto root = YAML::LoadFile(argv[1]);
    std::ofstream output(argv[2]);
    output << std::setprecision(9);
    const auto cfg = root[std::string(argv[3])];
    const auto vec = [&](const char* key) {
        const auto v = cfg[key].as<std::vector<float>>();
        return Eigen::VectorXf(Eigen::Map<const Eigen::VectorXf>(v.data(), v.size()));
    };
    const auto homeLeft = vec("reset_home_left_qpos"), homeRight = vec("reset_home_right_qpos");
    const auto homeWaist = vec("reset_home_waist_qpos");
    for (int mode = 0; mode < 2; ++mode) {
#if EXPRESS && ORIGINAL
        const auto dir = std::filesystem::path(argv[1]).parent_path().string();
        Model model(dir+"/waist_shoulder.yaml", dir+"/left_arm.yaml", dir+"/right_arm.yaml");
#else
        Model model(root);
#endif
        Eigen::Vector3f waist;
        for (int i=0;i<3;++i) waist[i]=homeWaist[i]/model.pWaistKine->waistJointDirection[i];
        std::array<Eigen::VectorXf,2> q={homeLeft,homeRight};
        std::array<Eigen::Matrix4f,2> targets;
        std::array<float,2> theta{};
#if EXPRESS
        model.pWaistKine->fixRuntimeChassis();
        Eigen::Matrix4f shoulders[2], body;
        model.pWaistKine->forward(waist[0],waist[1],waist[2],shoulders[0],shoulders[1],body);
        for(int side=0;side<2;++side) {
            auto* arm=side?model.pRightArmKine.get():model.pLeftArmKine.get();
            Eigen::Matrix4f local;
            if(!arm->forwardTargetPose(q[side],local) || !arm->estimateThetaFromJoint(local,q[side],theta[side]))
                throw std::runtime_error("express fixture FK/seed failed");
            targets[side]=shoulders[side]*local;
        }
        whole_body::WaistMotionHistory history;
#else
        for(int side=0;side<2;++side) {
            if(!model.forwardBodyTargetPose(q[side],side==0,waist[0],waist[1],waist[2],targets[side]))
                throw std::runtime_error("hotel fixture FK failed");
            theta[side]=(side?model.pRightArmKine.get():model.pLeftArmKine.get())->recoverThetaSeedFromJoint(q[side]).theta;
        }
        ArmCommandContinuity continuity;
        continuity.maxJointStep=model.armContinuityMaxJointStep();
        WaistSelectionHistory history;
#endif
        const auto origin=targets;
        for(int frame=0;frame<24;++frame) {
            targets=origin;
            // Small motions, unreachable goals, cross-body contacts and changing
            // operator masks; later frames also exercise accumulated history.
            const float dx=frame<8 ? .002f*frame : frame<12 ? .8f : -.015f*(frame-12);
            targets[0](0,3)+=dx;targets[1](2,3)+=.006f*std::sin(float(frame));
            if(frame>=16 && frame<20) { targets[0](1,3)-=.22f;targets[1](1,3)+=.22f; }
            const std::array<bool,2> enabled={frame%6!=4,frame%6!=5};
            output << mode << ' ' << frame << ' ';
#if EXPRESS
            whole_body::WholeBodySamplingInput input;
            input.height=waist[0];input.pitch=waist[1];input.yaw=waist[2];
            input.targets=targets;input.joints=q;input.theta=theta;input.enabled=enabled;
            input.attraction_enabled=enabled;
            const auto& motion=model.pWaistKine->getWaistMotionConfig();
            input.waist_motion=history.prepare(frame*.02,waist,motion);
            whole_body::WholeBodySamplingResult r;
            const auto params=root["wbs_solver"]["solver_params"];
            const float step=params["theta_step_rad"]?params["theta_step_rad"].as<float>():.05f;
            if(mode) r=whole_body::solveWholeBodySampling(model,input,step);
            else {
                whole_body::WaistSample sample;sample.height=waist[0];sample.pitch=waist[1];sample.yaw=waist[2];
                r=whole_body::solveThetaSamplingAtBody(model,input,sample,step);
            }
            const auto& c=r.candidate;
            output << r.config_valid << ' ' << r.selected << ' ' << r.evaluated_samples << ' '
                   << r.evaluated_theta_pairs << ' ' << r.collision_rejections << ' '
                   << r.target_pushout_attempts << ' ' << r.target_pushout_successes << ' '
                   << c.left_exact << ' ' << c.right_exact << ' ' << c.ep << ' ' << c.eo << ' '
                   << c.cost << ' ' << r.waist_acceleration_cost << ' ';
            if(r.selected) {
                Eigen::Vector3f next{c.sample.height,c.sample.pitch,c.sample.yaw};
                if(mode) history.accept(frame*.02,waist,next,motion);
                waist=next;q={c.left_joint_cmd,c.right_joint_cmd};theta={c.left_theta,c.right_theta};
            }
#else
            continuity.beginTarget(enabled,q[0],q[1]);
            WholeBodySolveResult detail;
            WaistIkResult result;
            std::pair<bool,bool> ok;
            const auto prior=waist;
            if(mode) {
                const std::array<bool,3> axes={false,true,true};
                ok=model.solveWithWaistSampling(continuity,q[0],q[1],targets[0],targets[1],enabled[0],enabled[1],
                    waist[0],waist[1],waist[2],theta[0],theta[1],.05f,result,&axes,&history,homeWaist[0]);
                detail=result.armDetail;
                if(result.solved) waist={result.waist1,result.waist2,result.waist3};
                history.recordPublished({prior[0],prior[1],prior[2]}, {waist[0],waist[1],waist[2]},result,!result.solved);
            } else ok=model.solveWithThetaSampling(continuity,q[0],q[1],targets[0],targets[1],enabled[0],enabled[1],
                waist[0],waist[1],waist[2],theta[0],theta[1],.05f,&detail);
            continuity.recordPublished(enabled,{ok.first,ok.second},q[0],q[1]);
            output << ok.first << ' ' << ok.second << ' ' << detail.leftExact << ' ' << detail.rightExact << ' '
                << detail.leftHeld << ' ' << detail.rightHeld << ' ' << detail.leftTargetLimited << ' '
                << detail.rightTargetLimited << ' ' << detail.leftTargetReached << ' ' << detail.rightTargetReached << ' '
                << result.solved << ' ' << result.evaluatedSamples << ' ' << result.zeroCost << ' ';
#endif
            output << waist.transpose() << ' ' << theta[0] << ' ' << theta[1] << ' '
                   << q[0].transpose() << ' ' << q[1].transpose() << '\n';
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return runReplay(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "core_replay failed: " << error.what() << '\n';
    } catch (...) {
        std::cerr << "core_replay failed: unknown exception\n";
    }
    return 1;
}
