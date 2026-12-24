// Offline Cartesian section of the frozen A2 IK. Each worker owns its solver.
// Gripper orientation, waist and arm-angle seed all come from reset FK.
#include "kinematic.h"
#include "waist_sampling_utils.h"
#include <omp.h>
#include <cstdint>
#include <iomanip>
#include <stdexcept>
using namespace ik::express_core;
using namespace Eigen;
using std::array;
using std::cout;
using std::vector;
using Mat=Matrix4f;
using Vec=Vector3f;
constexpr int X0=-20, X1=18, Y0=-27, Y1=20, Z0=-22, Z1=25;
constexpr int NX=X1-X0+1, NY=Y1-Y0+1, NZ=Z1-Z0+1, N=NX*NY*NZ;
constexpr float D=.020f;
constexpr float STEP=.05f;
struct Candidate {
 float q[7],elbow[3],dr,db,d0;
};
struct Cell {
 uint8_t blocked=0;
 vector<Candidate> options;
};
static inline Vec origin(const Mat& u){return u.block<3,1>(0,3);}
static inline Vec apply(const Mat& u,const Vec& p){return u.block<3,3>(0,0)*p+origin(u);}
static inline Vec offset(int i,int s){
 return D * Vec(X0+i%NX,(s?-1.f:1.f)*(Y0+(i/NX)%NY),Z0+i/(NX*NY));
}
struct Rig {
 WholeBodyKinematic model;
 array<VectorXf,2> home;
 array<Mat,2> S,G;
 array<Vec,2> E;
 array<float,2> seed;
 whole_body::WaistSample body{};
 explicit Rig(const YAML::Node& cfg):model(cfg){
  Mat waist;
  auto& b=body;
  model.pWaistKine->forward(b.base_x,b.base_y,b.base_yaw,b.height,b.pitch,b.yaw,S[0],S[1],waist);
  model.pCollisionChecker->setBodyCapsulesFromTransforms(Vec::Zero(),waist,S[0],S[1]);
  for(int s:{0,1}){
   auto r=cfg["general_config"][s?"reset_home_right_qpos":"reset_home_left_qpos"].as<vector<float>>();
   home[s]=VectorXf::Map(r.data(),7);
   Mat g;Vec e;
   if(!arm(s).forwardTargetPose(home[s],g,&e)||!arm(s).estimateThetaFromJoint(g,home[s],seed[s])) throw std::runtime_error("reset FK");
   G[s]=S[s]*g;E[s]=apply(S[s],e);
  }
 }
 SingleArmKinematic& arm(int s){return s?*model.pRightArmKine:*model.pLeftArmKine;}
 CollisionCapsuleDiagnostic inspect(const array<Mat,2>& gs,const array<Vec,2>& es){
  return model.pCollisionChecker->inspectCollisionWithGrippers(gs[0],es[0],gs[1],es[1],true,true);
 }
 void dump(std::ostream& out){
  auto d=inspect(G,E);
  if(!d.collision_free||d.checked_pairs.size()!=12)throw std::runtime_error("reset checks");
  out<<std::setprecision(10)<<X0<<" "<<Y0<<" "<<Z0<<" "<<NX<<" "<<NY<<" "<<NZ<<" "<<D*1000<<" "<<STEP<<"\n";
  for(int s:{0,1}){
   Mat tcp=G[s]*arm(s).getAnalyticToTargetPose();
   out<<origin(tcp).transpose()<<" "<<seed[s]<<"\n";
   out<<G[s]<<"\n"<<tcp<<"\n";
  }
  for(auto& c:d.capsules)out<<c.p1.transpose()<<" "<<c.p2.transpose()<<" "<<c.radius<<"\n";
  for(auto& p:d.checked_pairs)out<<p.first<<" "<<p.second<<" "<<p.clearance<<"\n";
 }
 void solve(Cell& cell,int i,int s,WholeBodyKinematic& raw){
  auto targets=G;
  Vec dx=offset(i,s);
  targets[s].block<3,1>(0,3)+=dx;
  auto add=[&](const VectorXf& u){
   Mat loc;Vec el;
   if(!arm(s).forwardTargetPose(u,loc,&el))return;
   auto gs=G;auto es=E;
   gs[s]=S[s]*loc;
   es[s]=apply(S[s],el);
   if((origin(gs[s])-origin(targets[s])).norm()>.00005f ||
     (gs[s].block<3,3>(0,0)-G[s].block<3,3>(0,0)).norm()>.0005f)return;
   auto d=inspect(gs,es);
   float db=100.f,d0=100.f;
   for(auto &p:d.checked_pairs){
    if(p.first/2==1+s && p.second<2)db=std::min(db,p.clearance);
    d0=std::min(d0,p.clearance);
   }
   if(db<=0.f){cell.blocked=1;return;}
   if(db>2.f)throw std::runtime_error("bad capsule pairs");
   Candidate a{};
   a.dr=(u-home[s]).cwiseAbs().maxCoeff();a.db=db;a.d0=d0;
   for(int j=0;j<7;j++)a.q[j]=u[j];
   for(int j=0;j<3;j++)a.elbow[j]=es[s][j];
   for(auto& b:cell.options)if((VectorXf::Map(b.q,7)-u).squaredNorm()<1.e-9f)return;
   cell.options.push_back(a);
  };
  if(dx.isZero())add(home[s]);
  const array<bool,2> enabled{s==0,s==1};
  const auto sets=model.buildArmThetaCandidates(home,targets,enabled,body,seed,STEP);
  for(const auto& a:sets.arms[s])if(a.exact)add(a.jointCmd);
  // Inspect original, pre-repair rejected candidates only when the official
  // sampler attempted to translate the commanded endpoint. Never allow a
  // translated/approximate pose to stand in for the requested grid point.
  if(cell.options.empty()&&sets.stats.target_pushout_attempts){
   raw.buildArmThetaCandidates(home,targets,enabled,body,seed,STEP,[&](const ArmCollisionSample& a){
    if(a.side==s&&a.exact&&!a.collision_free)cell.blocked=1;
   });
  }
  std::stable_sort(cell.options.begin(),cell.options.end(),[](const Candidate&a,const Candidate&b){return a.dr<b.dr;});
 }
};
int main(int argc,char**argv){
 if(argc!=3)return 2;
 const std::string fn=argv[1],base=argv[2];
 auto cfg=YAML::LoadFile(fn);
 Rig ref(cfg);
 std::ofstream meta(base+"/rig.txt");ref.dump(meta);meta.close();
 std::vector<Cell> cells(N*2);
 auto start=omp_get_wtime();
 #pragma omp parallel
 {
  auto r=YAML::LoadFile(fn);
  Rig rig(r);
  auto diag=YAML::Clone(r);
  diag["wbs_solver"]["self_collision_check"]["enable_target_pushout"]=false;
  WholeBodyKinematic raw(diag);
  #pragma omp for schedule(dynamic,64)
  for(int j=0;j<2*N;j++)rig.solve(cells[j],j%N,j/N,raw);
 }
 std::ofstream out(base+"/atlas.bin",std::ios::binary);
 for(int s:{0,1}){
  int64_t n=0,hit=0,ok=0,coll=0,band=0,hi=0;
  for(int i=0;i<N;i++){
   auto& c=cells[s*N+i];int m=c.options.size();
   uint8_t h=(m==0&&c.blocked)?255:m;
   if(m>254)throw std::runtime_error("many solutions");
   out.write((const char*)&h,1);
   if(m>0)out.write((const char*)c.options.data(),sizeof(Candidate)*m);
   n+=m;hi=std::max<int64_t>(hi,m);
   bool free=false,near=false;
   for(auto& a:c.options){free|=a.d0>0;near|=a.dr<=M_PI/4&&a.d0>=.005;}
   ok+=free;hit+=m>0;coll+=(c.blocked||m>0)&&!free;band+=near;
  }
  cout<<"side "<<s<<" grid "<<N<<" candidates "<<n<<" max "<<hi<<" arm-ok "<<hit<<" pair-ok "<<ok<<" excluded "<<coll<<" 45deg "<<band<<"\n";
 }
 cout<<"elapsed "<<omp_get_wtime()-start<<"\n";
 return 0;
}
