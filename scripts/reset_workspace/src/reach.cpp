// Static, fixed-chassis Cartesian sweep using the same frozen A2 solver as v1.
#define main sample_offline_main
#include "sample.cpp"
#undef main
#include <nlohmann/json.hpp>
#include <memory>
using J=nlohmann::json;
using Euler=array<float,3>;
using Hip=array<float,2>;
constexpr float RAD=float(M_PI/180.);
struct Arm {
 VectorXf q;
 Mat g;
 Vec e;
 float change=0,db=0;
};
struct Set {
 vector<Arm> valid;
 int fail=5;
 void issue(int code){
  // Existence of a better exact witness dominates. See the matching legend.
  if(fail==5 || code==4 || (code==3 && fail==2)) fail=code;
 }
};
struct State {
 whole_body::WaistSample body{};
 array<Mat,2> S;
 array<Set,2> held;
 Hip degrees;
};
struct Sample {
 Mat R;
 Euler rpy;
};
struct Answer {
 float a[20]{};
};
static_assert(sizeof(Answer)==80);
Mat rotate(Euler e){
 Mat A=Mat::Identity();
 A.block<3,3>(0,0)=(AngleAxisf(e[2]*RAD,Vec::UnitZ())*AngleAxisf(e[1]*RAD,Vec::UnitY())*AngleAxisf(e[0]*RAD,Vec::UnitX())).matrix();
 return A;
}
Vec point(Euler v){return Vec(v[0],v[1],v[2])*.001f;}
struct Engine {
 Rig rig;
 WholeBodyKinematic diag;
 float margin,angle;
 array<Mat,2> tcp,inv;
 explicit Engine(const YAML::Node& y,const YAML::Node& d,float gap,float limit):rig(y),diag(d),margin(gap*.001f+.000002f),angle(limit*RAD+1e-7f){
  for(int s:{0,1}){
   const Mat T=rig.arm(s).getAnalyticToTargetPose();
   tcp[s]=rig.G[s]*T; inv[s]=T.inverse();
  }
 }
 State at(Hip h){
  State st;st.degrees=h;
  auto& b=st.body;b.height=std::clamp(h[0]*RAD,-1.04719755f,1.04719755f);b.pitch=std::clamp(h[1]*RAD,0.f,.8f);b.yaw=0;
  Mat w;
  rig.model.pWaistKine->forward(b.base_x,b.base_y,b.base_yaw,b.height,b.pitch,b.yaw,st.S[0],st.S[1],w);
  rig.model.pCollisionChecker->setBodyCapsulesFromTransforms(Vec::Zero(),w,st.S[0],st.S[1]);return st;
 }
 Sample rotation(int s,Euler e){
  Mat base=rotate(e)*tcp[s];base.block<3,1>(0,3)=origin(tcp[s]);
  Mat goal=base*inv[s];if(e==Euler{})goal=rig.G[s];
  return {goal,e};
 }
 Set one(int s,const State& st,const Sample& orientation,const Vec& dx,bool follow=false,bool parked=false){
  Set ret;
  auto target=rig.G;target[s]=orientation.R;target[s].block<3,1>(0,3)+=dx;
  auto add=[&](const VectorXf& q){
   Mat local;Vec el;
   if(!rig.arm(s).forwardTargetPose(q,local,&el))return;
   Mat g=st.S[s]*local;
   Vec e=::apply(st.S[s],el);
   if(!follow&&((origin(g)-origin(target[s])).norm()>.00005f||
        (g.block<3,3>(0,0)-target[s].block<3,3>(0,0)).norm()>.0005f))return;
   auto dist=rig.model.pCollisionChecker->inspectCollisionWithGrippers(g,e,g,e,s==0,s==1);
   float db=100;
   for(auto& p:dist.checked_pairs)db=std::min(db,p.clearance);
   if(db<=margin){ret.issue(db<=0?2:3);return;}
   float diff=(q-rig.home[s]).cwiseAbs().maxCoeff();
   if(diff>angle){ret.issue(4);return;}
   ret.valid.push_back({q,g,e,diff,db});
  };
  const bool home=st.degrees==Hip{}&&orientation.rpy==Euler{}&&dx.isZero();
  if(follow||home){
   if(home&&!follow)at(st.degrees);
   add(rig.home[s]);
   if(follow||parked)return ret;
  }
  const array<bool,2> enabled{s==0,s==1};
  const auto set=rig.model.buildArmThetaCandidates(rig.home,target,enabled,st.body,rig.seed,STEP);
  for(const auto& a:set.arms[s])if(a.exact)add(a.jointCmd);
  if(ret.valid.empty()&&ret.fail==5&&set.stats.target_pushout_attempts){
   diag.buildArmThetaCandidates(rig.home,target,enabled,st.body,rig.seed,STEP,[&](const ArmCollisionSample& a){
    if(a.side==s&&a.exact&&!a.collision_free)ret.issue(2);
   });
  }
  std::stable_sort(ret.valid.begin(),ret.valid.end(),[](auto& a,auto& b){return a.change<b.change;});
  return ret;
 }
 int solve(int s,const vector<State>& states,const vector<Sample>& orientations,const Vec& dx,Answer& out){
  Set result;bool any=false;
  for(const auto& st:states){
   const auto& fixed=st.held[1-s].valid;
   if(fixed.empty())continue;
   any=true;
   for(const auto& rot:orientations){
    auto set=one(s,st,rot,dx);
    if(set.valid.empty()){result.issue(set.fail);continue;}
    for(const Arm& x:set.valid)for(const Arm& y:fixed){
     const Arm& l=s?y:x;const Arm& r=s?x:y;
     // Both arms and both torso capsules belong to this same waist transform.
     auto d=rig.model.pCollisionChecker->inspectCollisionWithGrippers(l.g,l.e,r.g,r.e,true,true);
     float gap=1;
     for(auto& p:d.checked_pairs)gap=std::min(gap,p.clearance);
     if(gap<=margin){result.issue(gap<=0?2:3);continue;}
     out.a[0]=st.degrees[0];out.a[1]=st.degrees[1];
     for(int k=0;k<3;k++)out.a[2+k]=rot.rpy[k];
     out.a[5]=gap*1000;
     for(int k=0;k<7;k++){out.a[6+k]=l.q[k];out.a[13+k]=r.q[k];}
     return 1;
    }
   }
  }
  return any?result.fail:6;
 }
};
struct Box{
 array<int,6> lim;int h;bool ell;int lo[3],n[3],size;
 Box(const J& j,int step,bool shape):lim(j.get<array<int,6>>()),h(step),ell(shape){
  size=1;for(int d=0;d<3;d++){lo[d]=-lim[d*2]/h;n[d]=1-lo[d]+lim[d*2+1]/h;size*=n[d];}
 }
 bool locate(int i,int s,Vec& off)const{
  double rho=0;
  for(int d=0;d<3;d++){
   int x=(lo[d]+i%n[d])*h;i/=n[d];
   double t=double(x)/lim[d*2+(x>0)];
   rho+=t*t;off[d]=float(s&&d==1?-x:x)*.001f;
  }
  return !ell||rho<=1.0000001;
 }
};
int main(int argc,char**argv){
 if(argc!=2)return 2;
 try{
  J req;std::cin>>req;
  const auto w=req.at("hips").get<vector<Hip>>();
  auto rots=req.at("rotations").get<array<vector<Euler>,2>>();
  const bool follow=req.at("follow");auto pins=req.at("pins");
  float margin=req.at("margin"),angle=req.at("angle");
  int step=req.at("step");bool ell=req.at("ell");
  Box boxes[2]={{req["limits"][0],step,ell},{req["limits"][1],step,ell}};
  int n=boxes[0].size+boxes[1].size;
  vector<uint8_t> code(n);
  vector<Answer> samples(n);
  vector<State> states;array<vector<Sample>,2> orientations;
  auto create=[&](){
   auto y=YAML::LoadFile(argv[1]);auto d=YAML::Clone(y);
   d["wbs_solver"]["self_collision_check"]["enable_target_pushout"]=false;
   return std::make_unique<Engine>(y,d,margin,angle);
  };
  auto ref=create();
  for(int s:{0,1})for(auto r:rots[s])orientations[s].push_back(ref->rotation(s,r));
  for(auto h:w){
   auto state=ref->at(h);
   for(int s:{0,1}){
    const auto p=pins[s];
    state.held[s]=ref->one(s,state,ref->rotation(s,p.at("r").get<Euler>()),point(p.at("d").get<Euler>()),follow,true);
   }
   states.push_back(std::move(state));
  }
  // A byte per waist/side records whether the held arm can be achieved.
  for(const auto& t:states)for(int s:{0,1})std::cout.put(t.held[s].valid.empty()?t.held[s].fail:1);
  #pragma omp parallel
  {
   auto eng=create();
   #pragma omp for schedule(dynamic,12)
   for(int j=0;j<n;j++){
    int s=j>=boxes[0].size;int i=j-s*boxes[0].size;
    Vec dx;if(!boxes[s].locate(i,s,dx))continue;
    code[j]=eng->solve(s,states,orientations[s],dx,samples[j]);
   }
  }
  std::cout.write(reinterpret_cast<const char*>(code.data()),n);
  for(int j=0;j<n;j++)if(code[j]==1)std::cout.write(reinterpret_cast<const char*>(&samples[j]),sizeof(Answer));
 }catch(std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
