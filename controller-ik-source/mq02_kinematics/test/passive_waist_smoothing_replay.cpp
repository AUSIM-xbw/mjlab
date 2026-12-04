// Offline replay only: see test/passive_waist_smoothing_replay.md for input schema and limitations.
#include "solver/analytic_ik/hotel/core/kinematic.h"
#include "solver/analytic_ik/hotel/core/kinematic_utils.h"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <optional>
using M = Eigen::Matrix4f;
using V = Eigen::VectorXf;
M pose(const std::vector<double>& v, int start) {
    M t = M::Identity();
    t.block<3,1>(0,3) = Eigen::Vector3f(v[start],v[start+1],v[start+2]);
    t.block<3,3>(0,0) = Eigen::Quaternionf(v[start+6],v[start+3],v[start+4],v[start+5]).normalized().toRotationMatrix();
    return t;
}
V vec(const std::vector<double>& v, int start, int count) {
    V result(count); for(int i=0;i<count;++i) result[i]=v[start+i]; return result;
}
int main(int argc, char** argv) {
    if(argc<5) return 2;
    auto cfg = loadAnalyticIkConfig(argv[1]);
    const float step=std::stof(argv[4]);
    auto w=cfg["solver_params"]["solver_params"]["waist_ik"];
    w["sample_step_waist2"]=step;w["sample_step_waist3"]=step;
    if(argc>5) {w["sample_range_waist2"]=std::stof(argv[5]);w["sample_range_waist3"]=std::stof(argv[5]);}
    if(argc>6) w["zero_return_confirm_frames"]=std::stoi(argv[6]);
    // Use the sole production strategy; historical baselines require their own
    // pinned source and binary, never a hidden override in this replay tool.
    if(argc>8 && std::string(argv[8]) != "-") {
        const auto tuning = YAML::LoadFile(argv[8]);
        for (const auto& item : tuning) w[item.first.as<std::string>()] = item.second;
    }
    WholeBodyKinematic solver(cfg);
    std::array<M,2> offset;
    for(int s=0;s<2;++s) for(int i=0;i<4;++i) for(int j=0;j<4;++j)
        offset[s](i,j)=cfg[s==0?"left_arm":"right_arm"]["target_pose_link8_T_ee"][i][j].as<float>();
    auto dirs=solver.pWaistKine->waistJointDirection;
    const auto general = cfg["general_config"];
    const std::string liftMode = general["waist1_mode"].as<std::string>();
    if (liftMode != "active" && liftMode != "hold" && liftMode != "disabled") {
        std::cerr << "replay supports active/hold/disabled lift only\n";
        return 4;
    }
    const float homeHeight = general["reset_home_waist_qpos"][0].as<float>() / dirs[0];
    std::array<float,3> attraction;
    for (int axis = 0; axis < 3; ++axis)
        attraction[axis] = general["attraction_target_waist" + std::to_string(axis + 1)].as<float>() / dirs[axis];
    const float endTime = argc > 9 ? std::stof(argv[9]) : 34.0f;
    std::array<bool,3> enabled{false,true,true};
    WaistSelectionHistory history; ArmCommandContinuity continuity; continuity.maxJointStep=.1f;
    WaistReturnGateHistory returnGateHistory(solver.solverParams().waistIk);
    std::array<std::optional<M>,2> held;
    std::ifstream input(argv[2]);std::ofstream out(argv[3]);std::string line;
    out<<"frame,t,pair_age_ms,operator_left,operator_right,center_exact,exact,frozen,pending,budget,samples,reverse_axes,center_deficit,chosen_deficit,recovery_position,recovery_angle,recorded_pitch,recorded_yaw,replay_pitch,replay_yaw,waist_error,left_fk_pos,right_fk_pos,left_fk_angle,right_fk_angle,left_feedback_pos,right_feedback_pos,left_feedback_angle,right_feedback_angle,left_exact,right_exact,left_clamped,right_clamped,left_held,right_held,theta_left,theta_right,replay_left_pos,replay_right_pos,replay_left_angle,replay_right_angle,smooth_cost,center_smooth_cost,refinements,solve_us";
    for (int j=0;j<14;++j) out<<",q"<<j;
    out<<",return_gate_enabled,return_gate_allowed,return_gate_retracting,return_gate_geometry,retract_left_frames,retract_right_frames\n";
    float seeds[2]{0,3.14f};bool initialized=false;
    const bool freeMode=argc>7;
    V freeLeft,freeRight;
    float freePitch=0,freeYaw=0;
    bool freeStarted=false;
    float freeStart=freeMode?std::stof(argv[7]):1e9f;
    while(std::getline(input,line)) {
        std::replace(line.begin(),line.end(),',',' ');std::istringstream ss(line);std::string x;std::vector<double> v;
        while(ss>>x) v.push_back(std::stod(x));
        if(v.size()!=75) {std::cerr<<"bad row "<<v.size()<<"\n";return 3;}
        const float time=v[1];
        // Default cutoff excludes reset in the jitter bag; other bags pass their own cutoff.
        if(time>endTime) continue;
        constexpr int fb=24, prev=41, rec=58;
        V feedback[2]{vec(v,fb+3,7),vec(v,fb+10,7)};
        V last[2]{vec(v,prev+3,7),vec(v,prev+10,7)};
        float current[3]{float(v[fb]/dirs[0]),float(v[fb+1]/dirs[1]),float(v[fb+2]/dirs[2])};
        float center[3]{liftMode == "active" ? current[0] : homeHeight,float(v[prev+1]/dirs[1]),float(v[prev+2]/dirs[2])};
        const bool freeFrame=freeMode && time>=freeStart;
        if(freeFrame && freeStarted) {
            center[1]=freePitch;center[2]=freeYaw;
            last[0]=freeLeft;last[1]=freeRight;
        }
        std::array<bool,2> op{std::isfinite(v[3]),std::isfinite(v[10])};
        // This harness does not model independent lift-only/reset publishing.
        // Clear held anchors on an explicit both-invalid target, never on a gap.
        if (!op[0] && !op[1]) { held = {}; history.reset(); returnGateHistory.reset(); continue; }
        M target[2];
        for(int s=0;s<2;++s) {
            if(op[s]) {held[s].reset();target[s]=pose(v,3+7*s)*offset[s];}
            else {
                // Input rows contain paired feedback, but no live receipt age.
                // Reject invalid FK rather than inventing an anchor or claiming
                // this offline harness reproduces the node's freshness fallback.
                if(!held[s]) {
                    M p;
                    if(!solver.forwardBodyTargetPose(feedback[s],s==0,current[0],current[1],current[2],p)) {
                        std::cerr << "cannot anchor held target at frame " << v[0] << '\n';
                        return 5;
                    }
                    held[s]=p;
                }
                target[s]=*held[s];
            }
        }
        if(!initialized) {
            auto l=solver.pLeftArmKine->recoverThetaSeedFromJoint(feedback[0]);
            auto r=solver.pRightArmKine->recoverThetaSeedFromJoint(feedback[1]);
            seeds[0]=projectEquivalentAngleToRange(l.theta,-.1f,float(M_PI_2));
            seeds[1]=projectEquivalentAngleToRange(r.theta,1.47f,float(M_PI));
            initialized=true;
        }
        // Frame reconstruction: every frame's continuity reference and waist center are
        // calibrated against the preceding recorded command. Seeds & held anchors persist.
        for(int s=0;s<2;++s) continuity.reference[s]=last[s].allFinite()?last[s]:feedback[s];
        auto now=std::chrono::steady_clock::time_point(std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(time)));
        // Once FK fills the inactive side, both targets use the ordinary dual-arm
        // history and recovery rules; changing target source does not reset them.
        history.beginTarget({true,true},now,.2);
        if (solver.waistReturnGateEnabled()) {
            // Recorder-paired target time is the available approximation of
            // callback receipt; this CSV cannot recover overwritten release events.
            const auto targetTime = std::chrono::steady_clock::time_point(
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(v[1] - v[2] * 0.001)));
            returnGateHistory.beginTarget(op, {false, false}, targetTime,
                {target[0].block<3,1>(0,3), target[1].block<3,1>(0,3)},
                solver.waistSelectionHistoryTimeoutSec());
        }
        V ql=feedback[0],qr=feedback[1];
        WaistIkResult result;
        const auto solveStart=std::chrono::steady_clock::now();
        solver.solveWithWaistSampling(continuity,ql,qr,target[0],target[1],true,true,center[0],center[1],center[2],seeds[0],seeds[1],.05f,result,&enabled,&history,homeHeight,&attraction,&returnGateHistory);
        const double solveUs=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-solveStart).count();
        // Keep the CSV column for comparison with pinned historical binaries.
        // Valid anchors never trigger the former !exact held-only freeze.
        const bool frozen=false;
        float pitch=result.waist2;
        float yaw=result.waist3;
        std::pair<bool,bool> publishSuccess{result.armDetail.leftSuccess,result.armDetail.rightSuccess};
        double err[2]{NAN,NAN},ang[2]{NAN,NAN},fe[2]{NAN,NAN},fa[2]{NAN,NAN};
        for(int s=0;s<2;++s) {
            M actual; V recorded=vec(v,rec+(s==0?3:10),7);
            // Output waist height is NaN in active-lift mode: use measured height.
            if(recorded.allFinite() && solver.forwardBodyTargetPose(recorded,s==0,liftMode == "active" ? current[0] : homeHeight,v[rec+1]/dirs[1],v[rec+2]/dirs[2],actual)) {
                err[s]=(actual.block<3,1>(0,3)-target[s].block<3,1>(0,3)).norm();
                ang[s]=Eigen::Quaternionf(actual.block<3,3>(0,0)).angularDistance(Eigen::Quaternionf(target[s].block<3,3>(0,0)));
            }
            if(solver.forwardBodyTargetPose(feedback[s],s==0,current[0],current[1],current[2],actual)) {
                fe[s]=(actual.block<3,1>(0,3)-target[s].block<3,1>(0,3)).norm();
                fa[s]=Eigen::Quaternionf(actual.block<3,3>(0,0)).angularDistance(Eigen::Quaternionf(target[s].block<3,3>(0,0)));
            }
        }
        double pe[2]{NAN,NAN},pa[2]{NAN,NAN};
        for(int side=0;side<2;++side) {
            M actual;
            bool success=side==0?publishSuccess.first:publishSuccess.second;
            if(success && solver.forwardBodyTargetPose(side==0?ql:qr,side==0,center[0],pitch,yaw,actual)) {
                pe[side]=(actual.block<3,1>(0,3)-target[side].block<3,1>(0,3)).norm();
                pa[side]=Eigen::Quaternionf(actual.block<3,3>(0,0)).angularDistance(Eigen::Quaternionf(target[side].block<3,3>(0,0)));
            }
        }
        const float recordedPitch=v[rec+1]/dirs[1],recordedYaw=v[rec+2]/dirs[2];
        // Publish history is reconstructed from actual recorded motion, rather than
        // claiming counterfactual replay has reproduced the robot's hidden state.
        auto recordedResult=result;recordedResult.solved=std::isfinite(v[rec+3])&&std::isfinite(v[rec+10]);
        if(freeFrame) {
            history.recordPublished({center[0],center[1],center[2]},{center[0],pitch,yaw},result,!result.solved);
            if (!result.solved) returnGateHistory.reset();
            freePitch=pitch;freeYaw=yaw;freeStarted=true;
            freeLeft=publishSuccess.first?ql:V();
            freeRight=publishSuccess.second?qr:V();
            if(freeLeft.size()!=7) freeLeft=feedback[0];
            if(freeRight.size()!=7) freeRight=feedback[1];
        } else {
            history.recordPublished({center[0],center[1],center[2]},{center[0],recordedPitch,recordedYaw},recordedResult,!recordedResult.solved);
        }
        out<<std::setprecision(10)<<v[0]<<','<<time<<','<<v[2]<<','<<op[0]<<','<<op[1]<<','<<result.centerExact<<','<<result.exact<<','<<frozen<<','<<result.zeroReturnPending<<','<<result.budgetExhausted<<','<<result.evaluatedSamples<<','<<result.reverseAxes<<','<<result.centerReachDeficit<<','<<result.reachDeficit<<','<<result.combinedApproximateError<<','<<result.recoveryOrientationError<<','<<recordedPitch*dirs[1]<<','<<recordedYaw*dirs[2]<<','<<pitch*dirs[1]<<','<<yaw*dirs[2]<<','<<std::max(std::abs(pitch-recordedPitch),std::abs(yaw-recordedYaw))<<','<<err[0]<<','<<err[1]<<','<<ang[0]<<','<<ang[1]<<','<<fe[0]<<','<<fe[1]<<','<<fa[0]<<','<<fa[1]<<','<<result.armDetail.leftExact<<','<<result.armDetail.rightExact<<','<<result.armDetail.leftReachClamped<<','<<result.armDetail.rightReachClamped<<','<<result.armDetail.leftHeld<<','<<result.armDetail.rightHeld<<','<<seeds[0]<<','<<seeds[1]<<','<<pe[0]<<','<<pe[1]<<','<<pa[0]<<','<<pa[1]<<','<<result.smoothCost<<','<<result.centerSmoothCost<<','<<result.refinementSamples<<','<<solveUs;
        for(int j=0;j<14;++j) {
            const int side=j/7;
            const bool valid=side==0?publishSuccess.first:publishSuccess.second;
            out<<','<<(valid?(side==0?ql[j]:qr[j-7]):NAN);
        }
        out<<','<<result.returnGateEnabled<<','<<result.returnGateAllowed
           <<','<<result.returnGateRetracting<<','<<result.returnGateGeometry
           <<','<<result.retractFrames[0]<<','<<result.retractFrames[1]<<'\n';
        seeds[0]=projectEquivalentAngleToRange(seeds[0],-.1f,float(M_PI_2));
        seeds[1]=projectEquivalentAngleToRange(seeds[1],1.47f,float(M_PI));
    }
}
