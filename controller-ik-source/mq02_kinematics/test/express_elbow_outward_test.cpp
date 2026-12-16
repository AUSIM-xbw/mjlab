#include "solver/analytic_ik/express/core/elbow_outward_domain.h"
#include "solver/analytic_ik/express/express_analytic_solver.h"
#include "solver/analytic_ik/analytic_factory.h"
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
namespace core = ik::express_core;
namespace wb = core::whole_body;
constexpr float pi = 3.14159265358979323846f;
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
YAML::Node config(const std::string& version = "MZ2603_V1.0") {
    return YAML::LoadFile(std::string(PROJECT_SOURCE_DIR) + "/config/" + version + "/analytic_ik_service_node.yaml");
}
struct Fixture {
    Eigen::VectorXf q = Eigen::VectorXf::Zero(17);
    std::array<Eigen::Matrix4f,2> targets;
    std::array<Eigen::VectorXf,2> reference;
    std::array<float,2> theta{};
    wb::WaistSample body;
};
Fixture fixture(core::WholeBodyKinematic& model, const YAML::Node& data) {
    Fixture f;
    for (int i=0;i<17;++i) f.q[i]=data["q"][i].as<float>();
    f.body.height=f.q[0];f.body.pitch=f.q[1];f.body.yaw=f.q[2];
    for(int side=0;side<2;++side) {
        auto* arm=side?model.pRightArmKine.get():model.pLeftArmKine.get();
        f.reference[side]=f.q.segment(3+7*side,7);
        const auto p=data["targets"][side];
        Eigen::Matrix4f goal=Eigen::Matrix4f::Identity();
        for(int i=0;i<3;++i) goal(i,3)=p[i].as<float>();
        goal.block<3,3>(0,0)=Eigen::Quaternionf(p[6].as<float>(),p[3].as<float>(),p[4].as<float>(),p[5].as<float>()).normalized().toRotationMatrix();
        f.targets[side]=goal*arm->getAnalyticToTargetPose().inverse();
        Eigen::Matrix4f actual;
        require(arm->forwardTargetPose(f.reference[side],actual),"fixture FK");
        require(arm->estimateThetaFromJoint(actual,f.reference[side],f.theta[side]),"fixture theta");
    }
    return f;
}
void planeAndWrap() {
    const Eigen::Vector3f shoulder(1,2,3);
    const std::array<Eigen::Vector3f,4> elbows={Eigen::Vector3f(-.2f,.3f,-.1f),
        Eigen::Vector3f(.4f,.1f,.2f), Eigen::Vector3f(-.4f,-.1f,-.2f), Eigen::Vector3f(.2f,-.3f,.1f)};
    // Both, heading-only, wrist-only, neither: OR must survive mirrored arms
    // and rigid yaw transforms, rather than accidentally becoming AND.
    for (bool left:{true,false}) for (float heading:{-1.2f,0.f,pi/2}) {
        const Eigen::Matrix3f rotation=Eigen::AngleAxisf(heading,Eigen::Vector3f::UnitZ()).toRotationMatrix();
        const float sign=left?1.f:-1.f;
        const Eigen::Vector3f wrist=shoulder+rotation*Eigen::Vector3f(1,sign,.4f);
        const auto domain=core::ElbowOutwardDomain::make(shoulder,heading,left,2*pi-.05f,.1f,false);
        for (std::size_t i=0;i<elbows.size();++i) {
            auto e=elbows[i];e.y()*=sign;
            require(domain.containsElbow(shoulder+rotation*e,wrist)==(i<3),
                    "outward union truth table or mirrored/rotated sign failed: "+std::to_string(i));
        }
        require(domain.containsTheta(.02f) && !domain.containsTheta(.2f),"wrapped theta window");
        require(domain.containsElbow(shoulder,wrist) && domain.containsElbow(wrist,wrist),"closed boundary rejected");
    }
    const auto left=core::ElbowOutwardDomain::make(shoulder,0.f,true,0.f,.1f,false);
    const Eigen::Vector3f wrist=shoulder+Eigen::Vector3f(1,0,.4f);
    require(left.containsElbow(shoulder+Eigen::Vector3f(.3f,-.5e-6f,5),wrist) &&
            !left.containsElbow(shoulder+Eigen::Vector3f(.3f,-2e-6f,5),wrist),"distance tolerance changed");
    const Eigen::Vector3f headingInside=shoulder+Eigen::Vector3f(-.4f,-.1f,.2f);
    require(left.containsElbow(headingInside,shoulder+Eigen::Vector3f(1,1,0)) &&
            !left.containsElbow(headingInside,shoulder+Eigen::Vector3f(1,-1,0)),"repaired wrist did not update union");
    const Eigen::Vector3f headingOnly=shoulder+Eigen::Vector3f(.4f,.1f,0);
    const auto yawed=core::ElbowOutwardDomain::make(shoulder,pi/2,true,0,.1f,false);
    require(left.containsElbow(headingOnly,shoulder+Eigen::Vector3f(1,1,0)) &&
            !yawed.containsElbow(headingOnly,shoulder+Eigen::Vector3f(1,1,0)),"candidate yaw did not update union");
    for (const auto& degenerate:{shoulder, Eigen::Vector3f(shoulder+Eigen::Vector3f(0,0,1)),
                                Eigen::Vector3f(shoulder+Eigen::Vector3f(.5e-6f,0,1))}) {
        require(left.containsElbow(headingOnly,degenerate),"degenerate wrist disabled valid heading member");
        require(!left.containsElbow(headingInside,degenerate),"degenerate wrist allowed heading-inside elbow");
    }
    // Opposite half-space normals really do cover both sides of their shared plane.
    const Eigen::Vector3f backward=shoulder+Eigen::Vector3f(-1,0,0);
    require(left.containsElbow(headingOnly,backward) && left.containsElbow(headingInside,backward),"opposite-plane union failed");
    const float nan=std::numeric_limits<float>::quiet_NaN();
    require(!left.containsElbow(Eigen::Vector3f(nan,0,0),wrist) && !left.containsTheta(nan),"nonfinite elbow/theta");
    require(!left.containsElbow(headingOnly,Eigen::Vector3f(nan,0,0)),"nonfinite wrist bypassed through heading");
    require(!core::ElbowOutwardDomain::make(shoulder,nan,true,0,.1f,false).containsElbow(headingOnly,wrist),"nonfinite yaw accepted");
    require(!core::ElbowOutwardDomain{}.containsElbow(shoulder,wrist),"invalid domain");
}
struct Counts {int total=0, approximate=0, repaired=0, heading_only=0, wrist_only=0, both=0;};
void checkCandidates(core::WholeBodyKinematic& model,const Fixture& f,const YAML::Node& cfg,
                     bool fullRange,Counts& counts) {
    auto body=f.body;
    Eigen::Matrix4f shoulder[2],waist;
    model.pWaistKine->forward(body.base_x,body.base_y,body.base_yaw,body.height,body.pitch,body.yaw,
        shoulder[0],shoulder[1],waist);
    const auto groups=model.buildThetaCandidateGroups(f.reference,f.targets,{true,true},f.body,f.theta,.05f,true);
    for(const auto& group:groups) for(int side=0;side<2;++side) for(const auto& candidate:group.arms[side]) {
        auto* arm=side?model.pRightArmKine.get():model.pLeftArmKine.get();
        // Independent signed 2D area, using this candidate's final wrist FK.
        Eigen::Vector3f elbow,wrist;
        require(arm->forwardLinkPositions(candidate.jointCmd,elbow,wrist),"candidate FK failed");
        const Eigen::Vector3f e=shoulder[side].block<3,3>(0,0)*elbow;
        const Eigen::Vector3f w=shoulder[side].block<3,3>(0,0)*wrist;
        const double length=std::hypot(double(w.x()),double(w.y()));
        const double sign=side?-1.:1.;
        const double heading=double(body.base_yaw)+body.height;
        const double headingDistance=sign*(-std::sin(heading)*e.x()+std::cos(heading)*e.y());
        const bool headingAllowed=headingDistance>=-1.1e-6;
        const bool wristAllowed=length>1e-6 &&
            sign*(double(w.x())*e.y()-double(w.y())*e.x())/length>=-1.1e-6;
        require(headingAllowed || wristAllowed,"final FK violates both outward half-spaces");
        counts.heading_only+=headingAllowed && !wristAllowed;
        counts.wrist_only+=wristAllowed && !headingAllowed;
        counts.both+=headingAllowed && wristAllowed;
        const Eigen::Matrix4f unused=Eigen::Matrix4f::Identity();
        const Eigen::Vector3f bodyElbow=candidate.bodyTelbow.block<3,1>(0,3);
        require(model.pCollisionChecker->checkCollisionWithGrippers(
            side==0?candidate.bodyTgripper:unused,side==0?bodyElbow:Eigen::Vector3f::Zero(),
            side==1?candidate.bodyTgripper:unused,side==1?bodyElbow:Eigen::Vector3f::Zero(),
            side==0,side==1),"body collision bypass");
        if(!fullRange) {
            const float half=cfg["wbs_solver"]["solver_params"]["theta_search_half_range"].as<float>();
            require(std::fabs(std::remainder(candidate.theta-f.theta[side],2*pi))<=half+1e-6f,"sample escaped theta window");
            Eigen::Matrix4f actual;float theta=0;
            require(arm->forwardTargetPose(candidate.jointCmd,actual) && arm->estimateThetaFromJoint(actual,candidate.jointCmd,theta),"actual theta unavailable");
            require(std::fabs(std::remainder(theta-f.theta[side],2*pi))<=half+1e-5f,"clipping escaped theta window");
        }
        const auto bounds=cfg[side?"right_arm":"left_arm"];
        for(int j=0;j<7;++j) {
            require(candidate.jointCmd[j]>=bounds["joint_lower_bound"][j].as<float>()*pi/180-1e-6f &&
                candidate.jointCmd[j]<=bounds["joint_upper_bound"][j].as<float>()*pi/180+1e-6f,"limit bypass");
        }
        ++counts.total;counts.approximate+=!candidate.exact;counts.repaired+=candidate.diagnostic.collision_repaired;
    }
}
void sampledDomain(const YAML::Node& cases) {
    Counts counts;
    for(const auto* version:{"MZ2603_V1.0","MZ2603_V1.1"}) for(bool full:{false,true}) {
        auto cfg=config(version);
        if(full)cfg["wbs_solver"]["solver_params"]["theta_search_mode"]="full_range";
        core::WholeBodyKinematic model(cfg);
        for(const auto* name:{"inward","outward","collision","shoulder_wrist"}) {
            const Fixture base=fixture(model,cases[name]);
            for(float yawOffset:{-.04f,0.f,.04f}) for(float pitchOffset:{-.04f,0.f,.04f}) {
                auto f=base;f.body.height+=yawOffset;f.body.pitch+=pitchOffset;
                checkCandidates(model,f,cfg,full,counts);
            }
            // Full base pose, including nonzero roll: the cutting plane stays vertical.
            auto rolled=base;rolled.body.base_x=.1f;rolled.body.base_y=-.15f;rolled.body.base_yaw=.3f;rolled.body.yaw=.2f;
            checkCandidates(model,rolled,cfg,full,counts);
            auto wrapped=base;wrapped.theta[0]-=2*pi;wrapped.theta[1]+=2*pi;
            checkCandidates(model,wrapped,cfg,full,counts);
        }
    }
    require(counts.total>100 && counts.approximate>0 && counts.repaired>0,"missing accepted/approximate/repair coverage");
    require(counts.heading_only>0 && counts.wrist_only>0 && counts.both>0,"missing union member coverage");
    std::cout<<"Union members: heading-only="<<counts.heading_only<<", wrist-only="<<counts.wrist_only
             <<", both="<<counts.both<<"\n";
    std::cout<<"Checked "<<counts.total<<" candidates, "<<counts.approximate<<" approximate, "<<counts.repaired<<" repaired\n";
}
void shoulderWristSnapshot(const YAML::Node& cases) {
    auto cfg=config("MZ2603_V1.1");
    // The upstream snapshot was recorded at -0.843 rad. Check both contracts:
    // our robot must reject that fixed waist, while the upstream fixture must
    // reach the elbow test with its original yaw range.
    {
        core::WholeBodyKinematic limited(cfg);
        const auto f=fixture(limited,cases["shoulder_wrist"]);
        const auto arms=limited.buildArmThetaCandidates(f.reference,f.targets,{true,true},f.body,f.theta,.05f);
        require(arms.arms[0].empty() && arms.arms[1].empty(),"out-of-range fixed yaw accepted");
    }
    cfg["waist_shoulder"]["yaw"]["lower_bound"]=-1.04719755;
    cfg["waist_shoulder"]["yaw"]["upper_bound"]=1.04719755;
    core::WholeBodyKinematic model(cfg);
    const auto f=fixture(model,cases["shoulder_wrist"]);
    const auto candidates=model.buildArmThetaCandidates(f.reference,f.targets,{true,true},f.body,f.theta,.05f);
    require(!candidates.arms[0].empty(),"shoulder-wrist outward candidates rejected by body heading plane");
    wb::WholeBodySamplingInput input;
    input.height=f.body.height;input.pitch=f.body.pitch;input.yaw=f.body.yaw;
    input.joints=f.reference;input.targets=f.targets;input.theta=f.theta;
    const auto result=wb::solveThetaSamplingAtBody(model,input,f.body,.05f);
    require(result.selected && result.arm_pair_collision_checks>0,
            "saved shoulder-wrist snapshot did not pass final paired solve");
}
void emptyIntersection(const YAML::Node& cases) {
    auto cfg=config();core::WholeBodyKinematic model(cfg);
    const auto f=fixture(model,cases["inward"]);
    const auto candidates=model.buildArmThetaCandidates(f.reference,f.targets,{true,true},f.body,f.theta,.05f);
    require(candidates.arms[0].empty(),"inward local domain did not fail closed");
    wb::WholeBodySamplingInput input;input.height=f.body.height;input.pitch=f.body.pitch;input.yaw=f.body.yaw;
    input.joints=f.reference;input.targets=f.targets;input.theta=f.theta;
    require(!wb::solveThetaSamplingAtBody(model,input,f.body,.05f).selected,"empty intersection fell back");
    auto single=model.buildArmThetaCandidates(f.reference,f.targets,{false,true},f.body,f.theta,.05f);
    require(single.arms[0].size()==1 && single.arms[0][0].jointCmd.isApprox(f.reference[0],0),"disabled arm was modified");
    // A full-range diagnostic must have alternatives, without changing limits or weights.
    cfg["wbs_solver"]["solver_params"]["theta_search_mode"]="full_range";
    core::WholeBodyKinematic wide(cfg);
    const auto alternatives=wide.buildArmThetaCandidates(f.reference,f.targets,{true,true},f.body,f.theta,.05f);
    require(!alternatives.arms[0].empty(),"fixture has no outward alternative");
}
void publicationHistory(const YAML::Node& cases) {
    const auto cfg=config();core::WholeBodyKinematic model(cfg);
#ifdef FORCE_CONTROL_STANDALONE
    // The offline target links only Express, without the ROS/Hotel factory.
    auto solver=std::make_unique<ik::ExpressAnalyticSolver>();
#else
    auto solver=ik::makeAnalyticSolver(cfg);
#endif
    auto options=std::make_shared<ik::AnalyticOptions>();options->config=cfg;
    require(solver->init({"analytic",options}).status==ik::SolverStatus::Ready,"solver init");
    ik::SolverContext context;context.steady_now_ns=1000000000;
    const auto solve=[&](const char* name,bool resync) {
        const auto f=fixture(model,cases[name]);auto input=std::make_shared<ik::AnalyticInput>();
        input->feedback.qpos=f.q;input->feedback.latest_message_valid=true;
        input->feedback.received_steady_ns=context.steady_now_ns;input->received_steady_ns=context.steady_now_ns;
        input->enabled={true,true};input->targets=f.targets;input->resync_required=resync;
        ik::PreparedFrame frame;frame.payload=input;frame.input.ticket={1,"primary",1,1,0};
        frame.input.source_stamp_ns=1795675210123456789LL;frame.input.targets.push_back({1,{},{}});
        return solver->step(frame,context);
    };
    auto success=solve("outward",false);
    auto output=std::dynamic_pointer_cast<const ik::ExpressOutput>(success.output);
    require(output && output->publishable[0] && output->publishable[1],"outward solver fixture failed");
    ik::recordPublication(success,true,context.published);const auto accepted=context.published;
    for(int i=0;i<2;++i) {
        auto failure=solve("inward",true);output=std::dynamic_pointer_cast<const ik::ExpressOutput>(failure.output);
        require(output && !output->publishable[0] && !output->publishable[1],"inward resync escaped local domain");
        ik::recordPublication(failure,false,context.published);
        require(context.published==accepted,"failure committed history");
    }
    auto recovered=solve("outward",true);output=std::dynamic_pointer_cast<const ik::ExpressOutput>(recovered.output);
    require(output && output->publishable[0] && output->publishable[1],"fresh outward reference could not recover");
}
} // namespace
int main() {
    try {
        const auto cases=YAML::LoadFile(std::string(PROJECT_SOURCE_DIR)+"/test/fixtures/express_elbow_outward_cases.yaml");
        shoulderWristSnapshot(cases);planeAndWrap();sampledDomain(cases);emptyIntersection(cases);publicationHistory(cases);
        std::cout<<"Outward theta domain, empty intersection and publication recovery passed\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
