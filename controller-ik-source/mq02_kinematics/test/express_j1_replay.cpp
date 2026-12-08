// Link this driver separately against the pinned old and new cores. Compare
// binary output, including failed solves' frame matrices and NaN bit patterns.
#include "solver/analytic_ik/express/core/kinematic.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace ik::express_core;
template<class T> void writeMatrix(std::ostream& out, const Eigen::MatrixBase<T>& m) {
    const std::int32_t rows = m.rows(), cols = m.cols();
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
    for (Eigen::Index r=0;r<m.rows();++r) for (Eigen::Index c=0;c<m.cols();++c) {
        const float value = m(r,c);
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    }
}
void runCase(SingleArmKinematic& arm, const Eigen::Matrix4f& target, float theta,
             const Eigen::VectorXf* reference, std::ostream& output,
             std::ostream& timing, const std::string& label, int index) {
    Eigen::VectorXf q;
    Eigen::Matrix4f elbow = Eigen::Matrix4f::Constant(17.0f), wrist = elbow;
    const auto start = std::chrono::steady_clock::now();
    const bool ok = arm.solve(target,q,theta,elbow,wrist,reference);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-start).count();
    const std::uint8_t accepted = ok;
    output.write(reinterpret_cast<const char*>(&accepted), sizeof(accepted));
    writeMatrix(output,q); writeMatrix(output,elbow); writeMatrix(output,wrist);
    timing<<label<<','<<index<<','<<ns<<','<<ok<<','<<q.allFinite()<<'\n';
}
int run(int argc, char** argv) {
    if (argc!=4) throw std::runtime_error("usage: express_j1_replay SOURCE_ROOT OUTPUT TIMINGS");
    std::ofstream output(argv[2],std::ios::binary), timing(argv[3]);
    if (!output || !timing) throw std::runtime_error("cannot open outputs");
    timing<<"case,index,ns,accepted,finite\n";
    std::mt19937 random(20261204);
    std::uniform_real_distribution<float> unit(-1.0f,1.0f);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (const auto* version : {"MZ2603_V1.0","MZ2603_V1.1"}) {
        const auto cfg = YAML::LoadFile(std::string(argv[1])+"/config/"+version+"/analytic_ik_service_node.yaml");
        WholeBodyKinematic model(cfg);
        for (int side=0;side<2;++side) {
            auto& arm = *(side?model.pRightArmKine:model.pLeftArmKine);
            const std::string label = std::string(version)+(side?"-right":"-left");
            for (int i=0;i<16384;++i) {
                Eigen::VectorXf reference(7);
                for (int j=0;j<7;++j) reference[j]=unit(random)*3.2f;
                Eigen::Matrix4f target;
                if (!arm.forwardTargetPose(reference,target)) throw std::runtime_error("fixture FK");
                float theta = unit(random)*float(M_PI);
                switch (i%16) {
                case 0: break; // FK-generated target, independently varied theta.
                case 1: target.block<3,1>(0,3).setZero(); break;
                case 2: target.block<3,1>(0,3)<<.015f,0.0f,0.0f; break;
                case 3: target(0,3)=nan; break;
                case 4: target(0,3)=inf; break;
                case 5: theta=nan; break;
                case 6: theta=inf; break;
                case 7: reference[0]+=unit(random)*100.0f; break;
                case 8: reference[0]=nan; break;
                case 9: reference.resize(3); reference.setZero(); break;
                case 10: target.block<3,1>(0,3)<<.015f,unit(random)*1e-7f,.45f; break;
                case 11: target.block<3,1>(0,3)<<unit(random)*.02f,unit(random)*.02f,unit(random)*.02f; break;
                case 12: target(0,3)=std::numeric_limits<float>::max(); break;
                default:
                    for(int j=0;j<3;++j) target(j,3)=unit(random)*.8f;
                    break;
                }
                runCase(arm,target,theta,i%3?&reference:nullptr,output,timing,label,i);
            }
            // Synthetic geometry: exercise full extension, folded circles,
            // small wrist vectors and the zero-offset (non-J1) path. These are
            // numerical boundaries, not changes to production robot models.
            for (int geometry=0;geometry<6;++geometry) {
                auto section = YAML::Clone(cfg[side?"right_arm":"left_arm"]);
                section["length_lower"] = 1e-7f;
                section["length_upper"] = 1.0f;
                if (geometry==0) section["shoulder_inter_axis_translation"] = std::vector<float>{0,0,0};
                if (geometry==1) { section["l1"] = .33f; section["l2"] = .33f; }
                if (geometry>=2) {
                    section["l1"] = geometry==2?.004f:geometry==3?.01f:.33f;
                    section["l2"] = geometry==5?0.0f:5e-7f;
                }
                SingleArmKinematic boundary(section);
                for (int i=0;i<2048;++i) {
                    Eigen::Matrix4f target = Eigen::Matrix4f::Identity();
                    const float a = unit(random)*float(M_PI);
                    float length = boundary.l1+unit(random)*boundary.l2;
                    if(i%4==0) length=boundary.l1+boundary.l2;
                    if(i%4==1) length=std::abs(boundary.l1-boundary.l2);
                    target.block<3,1>(0,3)<<.015f+length*std::cos(a),length*std::sin(a),0.0f;
                    Eigen::VectorXf reference=Eigen::VectorXf::Zero(7);
                    reference[0]=a;
                    runCase(boundary,target,unit(random)*float(M_PI),i%3?&reference:nullptr,
                            output,timing,label+"-boundary"+std::to_string(geometry),i);
                }
            }
        }
    }
    if (!output || !timing) throw std::runtime_error("output write failed");
    return 0;
}
} // namespace
int main(int argc,char** argv) {
    try { return run(argc,argv); }
    catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; }
    catch (...) { std::cerr<<"unknown J1 replay error\n"; }
    return 1;
}
