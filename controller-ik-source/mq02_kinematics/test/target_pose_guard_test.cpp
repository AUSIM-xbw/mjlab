#include "preprocess/adapters/analytic_preprocess.h"
#include "common/analytic_feedback_geometry.h"
#include "solver/analytic_ik/analytic_factory.h"
#include "solver/analytic_ik/express/express_analytic_solver.h"
#include "solver/analytic_ik/hotel/hotel_analytic_solver.h"
#include <iostream>
#include <stdexcept>

namespace {
using Clock=std::chrono::steady_clock;
void require(bool v,const std::string& message) { if(!v) throw std::runtime_error(message); }
Eigen::Matrix4d matrix(const YAML::Node& n) {
    Eigen::Matrix4d t; for(int i=0;i<4;++i) for(int j=0;j<4;++j) t(i,j)=n[i][j].as<float>(); return t;
}
ik::DecodedPose pose(const Eigen::Matrix4d& t) {
    Eigen::Quaterniond q(t.block<3,3>(0,0));
    return {{t(0,3),t(1,3),t(2,3)},{q.x(),q.y(),q.z(),q.w()}};
}
struct Fixture {
    YAML::Node config;
    ik::Preprocess store;
    std::shared_ptr<ik::AnalyticPreprocess> adapter;
    std::shared_ptr<const ik::WaistIoDescription> io;
    Eigen::VectorXf q=Eigen::VectorXf::Zero(17);
    ik::AnalyticPoseEvent baseline;
    Clock::time_point arrival=Clock::now()-std::chrono::seconds(10);
    int stamp=0;
    Fixture(const std::string& model,const std::string& section,bool arm_base=false) {
        config=YAML::LoadFile(std::string(PROJECT_SOURCE_DIR)+"/config/"+model+"/analytic_ik_service_node.yaml");
        // Hotel supports body and arm-base targets; arm-base requires active waist.
        if(arm_base) { config[section]["target_pose_arms_in_arm_base_link"]=true; config[section]["waist_control_mode"]="operator_active"; }
        auto solver=ik::makeAnalyticSolver(config);
        auto options=std::make_shared<ik::AnalyticOptions>(); options->config=config; options->general_section=section;
        auto init=solver->init({"analytic",options});
        require(init.status==ik::SolverStatus::Ready,"init: "+init.message);
        io=std::dynamic_pointer_cast<const ik::WaistIoDescription>(init.model_description);
        require(io && io->feedback_geometry,"missing immutable feedback geometry");
        auto cfg=loadGeneralConfig(config[section],!io->lift);
        for(int i=0;i<3;++i) q[i]=cfg.reset_home_waist_qpos[i];
        for(int i=0;i<7;++i) { q[3+i]=cfg.reset_home_left_qpos[i]; q[10+i]=cfg.reset_home_right_qpos[i]; }
        adapter=std::make_shared<ik::AnalyticPreprocess>(*io,cfg.target_pose_z_offset);
        store.attach("analytic",adapter); adapter->loadTargetPoseTransforms(config);
        adapter->configureTargetPoseResync(.3);
        adapter->configureTargetPoseJumpFilter(cfg.target_pose_max_position_jump_m,cfg.target_pose_max_orientation_jump_rad,arm_base);
        const auto& g=*io->feedback_geometry;
        baseline.poses.resize(3);
        for(int side=0;side<2;++side) {
            Eigen::Matrix4d t=ik::feedbackArmPose(g.arms[side],q.segment<7>(3+7*side).cast<double>());
            if(arm_base) t=(g.arm_base_to_shoulder[side].inverse()*t).eval();
            else t=(ik::feedbackWaistPose(g.waist,q.head<3>().cast<double>())*g.waist.shoulders[side]*t).eval();
            t(2,3)-=cfg.target_pose_z_offset;
            t=(t*matrix(config[side?"right_arm":"left_arm"]["target_pose_link8_T_ee"]).inverse()).eval();
            baseline.poses[side]=pose(t);
        }
        baseline.poses[2].orientation.w=NAN;
        feedback();
    }
    void feedback(int age_ms=0,bool invalid=false) {
        ik::AnalyticJointEvent e; e.received_at=Clock::now()-std::chrono::milliseconds(age_ms);
        for(const auto& [name,index]:whole_body::bodyStateJointNameToQposIndex()) if(index>=0&&index<17) {
            e.name.push_back(name); e.position.push_back(q[index]);
        }
        if(invalid) e.position.back()=NAN;
        store.pushDecoded("analytic",e);
    }
    void send(ik::AnalyticPoseEvent e,bool expected,int gap_ms=20) {
        arrival+=std::chrono::milliseconds(gap_ms); e.received_at=arrival; e.stamp.sec=++stamp;
        const auto source=e.from_model?"model":"primary";
        const auto before=store.lastTarget(source); const auto seq=before?before->sequence:0;
        store.pushDecoded("analytic",e);
        const auto after=store.lastTarget(source);
        require((after && after->sequence!=seq)==expected,"unexpected admission at event "+std::to_string(stamp));
    }
};
void admission(const std::string& model,const std::string& section,bool arm_base=false) {
    Fixture f(model,section,arm_base); auto b=f.baseline;
    auto bad=b; bad.poses[0].position.x+=.095;
    f.send(bad,false); f.send(b,true);
    ik::AnalyticPreprocess::TargetPoseSnapshot first;
    require(f.adapter->takeTargetPose(first) && !first.resync_required,"first admission incorrectly resynced");
    // Unchanged legacy calibration/output payload for a valid admitted target.
    ik::Preprocess unguarded_store;
    auto unguarded=std::make_shared<ik::AnalyticPreprocess>(*f.io,loadGeneralConfig(f.config[section],!f.io->lift).target_pose_z_offset);
    unguarded_store.attach("analytic",unguarded); unguarded->loadTargetPoseTransforms(f.config);
    auto same_input=b; same_input.received_at=f.arrival; same_input.stamp.sec=f.stamp;
    unguarded_store.pushDecoded("analytic",same_input);
    ik::AnalyticPreprocess::TargetPoseSnapshot old;
    require(unguarded->takeTargetPose(old),"legacy fixture missing target");
    for(int side=0;side<2;++side)
        require((old.target_poses[side].array()==first.target_poses[side].array()).all(),"guard changed admitted target conversion");
    // A later-hand rejection cannot commit the earlier hand's otherwise legal change.
    bad=b; bad.poses[0].position.x+=.08; bad.poses[1].position.x+=.095;
    f.send(bad,false);
    auto accumulated=b; accumulated.poses[0].position.x+=.16; f.send(accumulated,false);
    bad=b; bad.poses[0].position.x+=.095;
    for(int i=0;i<25;++i) f.send(bad,false); // >300 ms, with no actual arrival gap
    f.send(b,true);
    require(f.adapter->takeTargetPose(first) && !first.resync_required,"rejected stream manufactured interruption");
    bad=b; auto& o=bad.poses[1].orientation;
    Eigen::Quaterniond q(o.w,o.x,o.y,o.z); q=q*Eigen::Quaterniond(Eigen::AngleAxisd(31*std::acos(-1.0)/180,Eigen::Vector3d::UnitZ()));
    o={q.x(),q.y(),q.z(),q.w()}; f.send(bad,false);
    bad=b; for(int i=0;i<2;++i) { auto& p=bad.poses[i].orientation; p={-p.x,-p.y,-p.z,-p.w}; } f.send(bad,true);
    bad=b; bad.poses[0].orientation={0,0,0,0}; f.send(bad,false);
    bad=b; bad.poses[0].position.x=INFINITY; f.send(bad,false);
    bad=b; bad.poses[0].orientation.w=1e100; f.send(bad,false);
    // Admission references advance for every received good frame, even before consumption.
    auto c=b; c.poses[0].position.x+=.08; f.send(c,true); c.poses[0].position.x+=.08; f.send(c,true);
    // Sources are isolated: model has to compare with measured FK, not primary's +16 cm.
    c.from_model=true; f.send(c,false); auto m=b; m.from_model=true; f.feedback(); f.send(m,true);
    // A real interruption invalidates pending input, even when the resumed frame is rejected.
    f.send(c,false,400); require(!f.store.pending("model"),"old pending survived interruption");
    f.feedback(200); f.send(m,false); f.feedback(0,true); f.send(m,false); f.feedback(); f.send(m,true);
    ik::AnalyticPreprocess::TargetPoseSnapshot out;
    // Consume both sources and locate model's sticky recovery event.
    bool saw=false; while(f.adapter->takeTargetPose(out)) if(out.from_model) saw=out.resync_required;
    require(saw,"recovery latch lost across rejected frames");
    // NaN disables only that hand; re-enabling requires feedback, not the pre-release target.
    f.feedback(); f.send(b,true,400); auto disabled=b; disabled.poses[0].position.x=NAN; f.send(disabled,true);
    f.feedback(200); f.send(b,false); f.feedback(); f.send(b,true);
    f.adapter->setTargetPoseReceptionEnabled(false); f.send(b,false);
    f.adapter->setTargetPoseReceptionEnabled(true); f.arrival=Clock::now(); f.feedback(200); f.send(b,false);
    f.feedback(); f.send(b,true);
    // Exact position boundary (binary-representable threshold), strictly greater rejected.
    f.adapter->configureTargetPoseJumpFilter(.125,std::acos(-1.0)/6,arm_base); f.feedback(); f.send(b,true);
    c=b; c.poses[0].position.x+=.125; f.send(c,true);
    c.poses[0].position.x+=.125001; f.send(c,false);
}
template<class Model> void geometryOracle(Model& model,const ik::AnalyticFeedbackGeometry& g) {
    for(int sample=0;sample<16;++sample) {
        Eigen::Vector3f physical(.01f*sample,.004f*sample,-.006f*sample);
        Eigen::Vector3f slots=physical.cwiseQuotient(g.waist.direction.cast<float>());
        Eigen::Matrix4f shoulders[2],body;
        model.pWaistKine->forward(slots[0],slots[1],slots[2],shoulders[0],shoulders[1],body);
        // Compare using the oracle's resulting slots, so this test does not confuse
        // command clamping with the descriptor's deliberately unclamped feedback FK.
        const Eigen::Vector3d actual=slots.cast<double>().cwiseProduct(g.waist.direction);
        const auto waist=ik::feedbackWaistPose(g.waist,actual);
        require(waist.isApprox(body.cast<double>(),2e-6),"waist FK export differs");
        for(int side=0;side<2;++side) {
            Eigen::VectorXf q(7); for(int j=0;j<7;++j) q[j]=.13f*std::sin(float(sample*7+j));
            auto* arm=side?model.pRightArmKine.get():model.pLeftArmKine.get(); Eigen::Matrix4f local;
            require(arm->forwardTargetPose(q,local),"oracle FK failed");
            require(ik::feedbackArmPose(g.arms[side],q.cast<double>()).isApprox(local.cast<double>(),2e-6),"arm FK export differs");
            require((waist*g.waist.shoulders[side]).isApprox(shoulders[side].cast<double>(),2e-6),"shoulder FK export differs");
        }
    }
    Eigen::Vector3d beyond(2,2,2);
    Eigen::Vector3f clipped = beyond.cwiseQuotient(g.waist.direction).cast<float>();
    Eigen::Matrix4f left, right, commanded;
    model.pWaistKine->forward(clipped[0],clipped[1],clipped[2],left,right,commanded);
    require((ik::feedbackWaistPose(g.waist,beyond)-commanded.cast<double>()).norm()>.01,
            "feedback FK reused command-clamped waist");
}
void configValidation() {
    auto empty=loadGeneralConfig(YAML::Load("{}"));
    require(empty.target_pose_max_position_jump_m==.09 && empty.target_pose_max_orientation_jump_rad==std::acos(-1.0)/6,"defaults");
    for(const auto* key:{"target_pose_max_position_jump_m","target_pose_max_orientation_jump_rad"})
        for(const auto* value:{"0","-1",".nan",".inf","bad"}) {
            bool rejected=false; try {loadGeneralConfig(YAML::Load(std::string(key)+": "+value));} catch(const std::exception&) {rejected=true;}
            require(rejected,"invalid config admitted");
        }
    bool rejected=false;try {loadGeneralConfig(YAML::Load("target_pose_max_orientation_jump_rad: 3.2"));} catch(const std::exception&) {rejected=true;}
    require(rejected,"orientation >pi admitted");
}
}
int main() {
    try {
        configValidation();
        for(const auto* model:{"MZ2501_V1.0","MZ2501_V1.1","MZ2501_V1.2","MZ2603_V1.0","MZ2603_V1.1"}) {
            for(const auto* section:{"general_config","auto_general_config"}) admission(model,section);
            Fixture f(model,"general_config");
            if(std::string(model).find("MZ2501")==0) {
                WholeBodyKinematic oracle(f.config); geometryOracle(oracle,*f.io->feedback_geometry);
                admission(model,"general_config",true);
            } else { ik::express_core::WholeBodyKinematic oracle(f.config); geometryOracle(oracle,*f.io->feedback_geometry); }
        }
        std::cout<<"Target pose guard and feedback geometry checks passed\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
