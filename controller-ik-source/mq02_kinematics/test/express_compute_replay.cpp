// Compile this same driver against a pinned baseline and the candidate core.
// Compare the output files byte-for-byte; time only solve calls, never logging.
#include "solver/analytic_ik/express/core/whole_body_sampling.h"
#include "solver/analytic_ik/express/core/whole_body_manipulability.h"
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {
namespace c=ik::express_core;
namespace w=c::whole_body;
void require(bool v,const char* message) { if(!v)throw std::runtime_error(message); }
void scalar(std::ostream& out,float f) {
    std::uint32_t bits;std::memcpy(&bits,&f,sizeof(bits));
    out<<std::hex<<bits<<std::dec<<' ';
}
template<class T> void matrix(std::ostream& out,const Eigen::MatrixBase<T>& m) {
    out<<m.rows()<<' '<<m.cols()<<' ';
    for(Eigen::Index r=0;r<m.rows();++r)for(Eigen::Index col=0;col<m.cols();++col)scalar(out,m(r,col));
}
void sample(std::ostream& out,const w::WaistSample& s) {
    for(float f:{s.base_x,s.base_y,s.base_yaw,s.height,s.pitch,s.yaw})scalar(out,f);
}
void diagnostic(std::ostream& out,const c::ArmIkResidualDiagnostic& d) {
    out<<d.enabled<<d.success<<d.exact<<d.has_approximate<<d.has_residual<<d.collision_repaired<<' ';
    scalar(out,d.error.ep);scalar(out,d.error.eo);matrix(out,d.position_error_body);
    matrix(out,d.orientation_error_body);matrix(out,d.target_translation_body);
}
w::WholeBodySamplingInput input(c::WholeBodyKinematic& model,const YAML::Node& cfg,const YAML::Node& cases,const std::string& name) {
    w::WholeBodySamplingInput v;
    if(name=="home") {
        const auto section=cfg["general_config"];
        v.height=section["reset_home_waist_qpos"][0].as<float>();
        v.pitch=section["reset_home_waist_qpos"][1].as<float>();
        v.yaw=section["reset_home_waist_qpos"][2].as<float>();
        Eigen::Matrix4f shoulders[2],waist;
        model.pWaistKine->forward(v.height,v.pitch,v.yaw,shoulders[0],shoulders[1],waist);
        for(int side=0;side<2;++side) {
            const auto q=section[side?"reset_home_right_qpos":"reset_home_left_qpos"];
            v.joints[side].resize(7);for(int j=0;j<7;++j)v.joints[side][j]=q[j].as<float>();
            auto* arm=side?model.pRightArmKine.get():model.pLeftArmKine.get();Eigen::Matrix4f local;
            require(arm->forwardTargetPose(v.joints[side],local),"home FK");v.targets[side]=shoulders[side]*local;
        }
    } else {
        const auto f=cases[name];v.height=f["q"][0].as<float>();v.pitch=f["q"][1].as<float>();v.yaw=f["q"][2].as<float>();
        for(int side=0;side<2;++side) {
            v.joints[side].resize(7);for(int j=0;j<7;++j)v.joints[side][j]=f["q"][3+7*side+j].as<float>();
            const auto p=f["targets"][side];Eigen::Matrix4f goal=Eigen::Matrix4f::Identity();
            for(int j=0;j<3;++j)goal(j,3)=p[j].as<float>();
            goal.block<3,3>(0,0)=Eigen::Quaternionf(p[6].as<float>(),p[3].as<float>(),p[4].as<float>(),p[5].as<float>()).normalized().toRotationMatrix();
            auto* arm=side?model.pRightArmKine.get():model.pLeftArmKine.get();v.targets[side]=goal*arm->getAnalyticToTargetPose().inverse();
        }
    }
    for(int side=0;side<2;++side) {
        auto* arm=side?model.pRightArmKine.get():model.pLeftArmKine.get();Eigen::Matrix4f local;
        require(arm->forwardTargetPose(v.joints[side],local)&&arm->estimateThetaFromJoint(local,v.joints[side],v.theta[side]),"reference theta");
    }
    return v;
}
void emitInput(std::ostream& out,const w::WholeBodySamplingInput& v) {
    scalar(out,v.height);scalar(out,v.pitch);scalar(out,v.yaw);
    for(int s=0;s<2;++s) {matrix(out,v.joints[s]);matrix(out,v.targets[s]);scalar(out,v.theta[s]);out<<v.enabled[s]<<' ';}
}
void armCases(c::WholeBodyKinematic& model,std::ostream& out) {
    std::mt19937 random(2126);std::uniform_real_distribution<float> unit(0,1);
    for(int side=0;side<2;++side)for(int i=0;i<128;++i) {
        auto* arm=side?model.pRightArmKine.get():model.pLeftArmKine.get();Eigen::VectorXf q(7);
        for(int j=0;j<7;++j)q[j]=(unit(random)-.5f)*4.f;
        if(i<3)q.setConstant(i==0?0.f:i==1?float(M_PI_2):-float(M_PI_2));
        Eigen::Matrix4f target;require(arm->forwardTargetPose(q,target),"arm input FK");
        if(i%8==0)target(0,3)+=.8f;
        if(i%8==1)target.block<3,1>(0,3).setZero();
        if(i%8==2)target(0,3)=std::numeric_limits<float>::quiet_NaN();
        for(int t=0;t<12;++t) {
            const float theta=-float(M_PI)+float(t)*float(M_PI)/6;
            Eigen::VectorXf result;Eigen::Matrix4f e=Eigen::Matrix4f::Constant(std::numeric_limits<float>::quiet_NaN()),wr=e;
            const bool ok=arm->solve(target,result,theta,e,wr,i%3?&q:nullptr);
            out<<"arm "<<side<<' '<<i<<' '<<t<<' '<<ok<<' ';matrix(out,q);matrix(out,target);scalar(out,theta);
            matrix(out,result);matrix(out,e);matrix(out,wr);out<<'\n';
        }
    }
}
std::string jacobianCases(const YAML::Node& cfg,const YAML::Node& cases) {
    c::WholeBodyKinematic model(cfg);auto base=input(model,cfg,cases,"outward");std::ostringstream out;
    for(int i=0;i<48;++i) {
        w::WholeBodyManipulabilityInput v;v.sample.height=base.height;v.sample.pitch=base.pitch;v.sample.yaw=(i%4)*.02f;
        v.left_joint_cmd=base.joints[0];v.right_joint_cmd=base.joints[1];v.left_joint_cmd[i%7]+=.001f*i;
        v.enable_left=i%3!=0;v.enable_right=i%3!=1;
        v.height_axis=w::makeWaistSamplingAxis(-1.f,1.f,.02f);
        v.pitch_axis=w::makeWaistSamplingAxis(-.5f,.5f,.02f);
        v.yaw_axis=w::makeWaistSamplingAxis(0.f,0.f,.02f);
        if(i%8==0)v.height_axis=w::makeWaistSamplingAxis(v.sample.height,v.sample.height,.02f);
        const auto full=w::computeWholeBodyTaskJacobian(*model.pWaistKine,*model.pLeftArmKine,*model.pRightArmKine,v);
        matrix(out,full);scalar(out,w::computeWholeBodyManipulabilityScore(*model.pWaistKine,*model.pLeftArmKine,*model.pRightArmKine,v));
        v.enable_left=true;v.enable_right=false;
        const auto left=w::computeWholeBodyTaskJacobian(*model.pWaistKine,*model.pLeftArmKine,*model.pRightArmKine,v);
        v.enable_left=false;v.enable_right=true;
        const auto right=w::computeWholeBodyTaskJacobian(*model.pWaistKine,*model.pLeftArmKine,*model.pRightArmKine,v);
        scalar(out,w::computeWholeBodyManipulabilityFromJacobians(left,right,i%3!=0,i%3!=1));out<<'\n';
    }
    return out.str();
}
void candidates(c::WholeBodyKinematic& model,const w::WholeBodySamplingInput& v,std::ostream& out) {
    w::WaistSample body;body.height=v.height;body.pitch=v.pitch;body.yaw=v.yaw;
    const auto groups=model.buildThetaCandidateGroups(v.joints,v.targets,v.enabled,body,v.theta,.05f,true);
    out<<"groups "<<groups.size()<<'\n';
    for(const auto& group:groups)for(int s=0;s<2;++s) {
        out<<s<<' '<<group.arms[s].size()<<' '<<group.stats.generated_samples[s]<<' '<<group.stats.collision_rejections<<' '<<group.stats.target_pushout_attempts<<' '<<group.stats.target_pushout_successes<<'\n';
        for(const auto& a:group.arms[s]) {
            out<<a.round<<' '<<a.enabled<<a.exact<<a.inward_repair<<a.contact_fallback<<' ';scalar(out,a.theta);
            matrix(out,a.jointCmd);matrix(out,a.shoulderTactual);matrix(out,a.bodyTelbow);matrix(out,a.bodyTgripper);diagnostic(out,a.diagnostic);out<<'\n';
        }
    }
}
void result(std::ostream& out,const w::WholeBodySamplingResult& r) {
    out<<r.config_valid<<r.selected<<' '<<r.evaluated_samples<<' '<<r.max_samples<<' '<<r.evaluated_theta_pairs<<' '
       <<r.available_theta_pairs<<' '<<r.collision_rejections<<' '<<r.target_pushout_attempts<<' '<<r.target_pushout_successes<<' '
       <<r.arm_pair_collision_checks<<' '<<r.arm_pair_collision_rejections<<' '<<r.manipulability_evaluations<<' ';
    const auto& a=r.candidate;sample(out,a.sample);out<<a.left_success<<a.right_success<<a.left_exact<<a.right_exact<<' ';
    for(float f:{a.left_theta,a.right_theta,a.ep,a.eo,a.cost,a.manipulability_score,a.arm_delta,a.weighted_arm_delta,
        r.waist_acceleration_cost,r.waist_delta_cost,r.waist_target_cost})scalar(out,f);
    matrix(out,a.left_joint_cmd);matrix(out,a.right_joint_cmd);diagnostic(out,r.diagnostic.left);diagnostic(out,r.diagnostic.right);
}
} // namespace
int main(int argc,char** argv) {
    try {
        if(argc!=5)throw std::runtime_error("usage: express_compute_replay SOURCE_ROOT OUTPUT TIMINGS full|bench");
        const std::string root=argv[1];std::ofstream out(argv[2]),timing(argv[3]);require(bool(out)&&bool(timing),"output files");
        const bool full=std::string(argv[4])=="full";
        const auto cases=YAML::LoadFile(root+"/test/fixtures/express_elbow_outward_cases.yaml");
        timing<<"model,weight,fixture,frame,whole,us,selected,repairs,manip_evaluations\n";
        for(const auto* version:{"MZ2603_V1.0","MZ2603_V1.1"}) {
            const auto original=YAML::LoadFile(root+"/config/"+version+"/analytic_ik_service_node.yaml");
            if(full) {
                c::WholeBodyKinematic model(original);out<<version<<'\n';armCases(model,out);
                const auto expected=jacobianCases(original,cases);out<<expected;
                std::array<std::future<std::string>,4> futures;
                for(auto& future:futures)future=std::async(std::launch::async,[&]{return jacobianCases(YAML::Clone(original),YAML::Clone(cases));});
                for(auto& future:futures)require(future.get()==expected,"thread-local SVD changed output");
            }
            for(float weight:{0.f,.1f}) {
                auto cfg=YAML::Clone(original);cfg["wbs_solver"]["waist_sampling"]["waist_heuristic_weights"]["manipulability"]=weight;
                c::WholeBodyKinematic model(cfg);model.pWaistKine->fixRuntimeChassis();
                for(const auto* name:{"home","outward","inward","collision"}) {
                    const auto base=input(model,cfg,cases,name);
                    if(full)candidates(model,base,out);
                    for(int frame=0;frame<12;++frame)for(bool whole:{false,true}) {
                        auto v=base;v.targets[0](0,3)+=.003f*frame;v.targets[1](2,3)+=.004f*frame;
                        if(frame==4)v.targets[0](0,3)+=.8f;
                        if(frame>=5&&frame<=7){v.targets[0](1,3)-=.2f;v.targets[1](1,3)+=.2f;}
                        if(frame==8)v.enabled[0]=false;
                        if(frame==9)v.enabled[1]=false;
                        if(frame==10){v.theta[0]-=2*float(M_PI);v.theta[1]+=2*float(M_PI);}
                        w::WaistSample body;body.height=v.height;body.pitch=v.pitch;body.yaw=v.yaw;
                        w::WaistMotionHistory history;
                        v.waist_motion=history.prepare(1.,{v.height,v.pitch,v.yaw},model.pWaistKine->getWaistMotionConfig());
                        const auto start=std::chrono::steady_clock::now();
                        const auto r=whole?w::solveWholeBodySampling(model,v,.05f):w::solveThetaSamplingAtBody(model,v,body,.05f);
                        const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                        timing<<version<<','<<weight<<','<<name<<','<<frame<<','<<whole<<','<<us<<','<<r.selected<<','<<r.target_pushout_successes<<','<<r.manipulability_evaluations<<'\n';
                        out<<version<<' '<<weight<<' '<<name<<' '<<frame<<' '<<whole<<' ';emitInput(out,v);result(out,r);out<<'\n';
                    }
                }
            }
        }
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    return 0;
}
