// Parallel CPU scheduling for the original, frozen C ABI. Each lane owns
// private Teacher + executor instances. No optimizer or dynamics are reimplemented.
#include "../controller-ik-source/offline/acceleration_executor.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cstddef>

namespace {
constexpr int64_t dt=5000000, delay=25000000;
constexpr int kBodyJoints=19, kMpcJoints=17, kReferenceNodes=13;
constexpr int width=274;
struct TeacherFrame {
  double position[kBodyJoints], velocity[kBodyJoints], effort[kBodyJoints];
  double acceleration[kMpcJoints], position_start[kMpcJoints], velocity_start[kMpcJoints];
  std::int64_t playback[kMpcJoints], start[kMpcJoints], period[kMpcJoints];
  std::int64_t feedback[kMpcJoints];
  std::int32_t status[kMpcJoints];
  std::int32_t command_valid;
  double previous_acceleration[kMpcJoints];
  std::int64_t endpoint[kMpcJoints];
  std::int32_t reference_count[kMpcJoints];
  std::int64_t reference_stamp[kMpcJoints][kReferenceNodes];
  double reference_position[kMpcJoints][kReferenceNodes];
  double reference_velocity[kMpcJoints][kReferenceNodes];
  std::uint64_t sequence;
};
struct TeacherIkResult {
  int64_t stamp;
  int32_t result, admitted;
  char reason[160];
  double position[kMpcJoints], elbow_angle[2], residual[2][2];
};
using Commit = int(void*,uint64_t,const double*,const double*,const double*,const int64_t*);
extern "C" {
  const char* mz2603_error();
  int mz2603_teacher_step(void*,int64_t,const double*,const double*,int64_t,int64_t,
      const double*,const int64_t*,const int64_t*,size_t,TeacherFrame*,TeacherIkResult*);
  Commit mz2603_commit_execution, mz2603_commit_student_execution;
}
struct Lane {
  void* teacher;
  decltype(&mz2603_teacher_step) teacher_step;
  Commit* commit;
  decltype(&mz2603_error) teacher_error;
  decltype(&mz2603_executor_step_16) step;
  decltype(&mz2603_executor_step_report_16) report;
  decltype(&mz2603_executor_error) executor_error;
  Mz2603AccelerationExecutor* executor;
  int64_t ticks,count,next;
  const double* poses;
  const int64_t *stamp, *arrival;
  TeacherIkResult *results;
  char error[256];
};
int expand(int k) { return k+(k>=2); }
const char* advance(Lane& l,int64_t t,const double* state,const double* student,
                    double* receipt,float* y, int32_t* flags) {
  TeacherFrame f{};
  if(l.teacher) {
    const auto begin=l.next;
    while(l.next<l.count && l.arrival[l.next]<=t) ++l.next;
    if(l.teacher_step(l.teacher,t,state,state+19,t,t,l.poses+begin*21,
        l.stamp+begin,l.arrival+begin,l.next-begin,&f,l.results+begin)) return l.teacher_error();
    if(!f.command_valid || std::abs(f.position[2])+std::abs(f.velocity[2])
       +std::abs(f.acceleration[2])>1e-10) return "invalid teacher command or moving roll";
  }
  double q[16],v[16],a[16],hq[16],hv[16],ha[16];
  int64_t start[16],period[16],end[16];
  for(int k=0;k<16;++k) {
    const int j=expand(k);
    if(l.teacher) {
      if(!f.status[j] || f.reference_count[j]<0 || f.reference_count[j]>4)
        return "invalid status / node count";
      if(f.status[j]==1 && f.playback[j]!=t-delay) return "wrong playback";
      y[k]=f.acceleration[j];
      y[16+k]=f.position_start[j];
      y[32+k]=f.velocity_start[j];
      y[48+k]=f.previous_acceleration[j];
      y[64+k]=f.status[j];
      if(f.status[j]==1 && f.period[j]!=dt) y[273]+=1;
      for(int u=0;u<f.reference_count[j];++u) {
        auto delta=f.reference_stamp[j][u]-(t-delay);
        if(delta<0 || delta%dt || delta>=4*dt ||
           !std::isfinite(f.reference_position[j][u]) ||
           !std::isfinite(f.reference_velocity[j][u])) {y[272]+=1;continue;}
        int i=16*(delta/dt)+k;
        if(y[208+i]) return "duplicate reference";
        y[80+i]=f.reference_position[j][u];
        y[144+i]=f.reference_velocity[j][u];
        y[208+i]=1;
      }
    }
    if(student) {
      q[k]=hq[k]=receipt[k]; v[k]=hv[k]=receipt[16+k]; a[k]=student[k];
      ha[k]=0; start[k]=end[k]=t; period[k]=dt;
      if(l.teacher && (f.start[j]!=t-delay || f.endpoint[j]!=t-delay+dt ||
        std::abs(f.position_start[j]-q[k])>1e-9 ||
        std::abs(f.velocity_start[j]-v[k])>1e-9 ||
        std::abs(f.previous_acceleration[j]-receipt[48+k])>1e-9))
          return "teacher lost student nominal state";
    } else {
      q[k]=f.position_start[j]; v[k]=f.velocity_start[j];
      a[k]=ha[k]=f.acceleration[j]; start[k]=f.start[j];
      period[k]=f.status[j]==1 ? f.period[j] : 0;
      hq[k]=f.position[j]; hv[k]=f.velocity[j]; end[k]=f.endpoint[j];
    }
  }
  Mz2603AccelerationCommand16 cmd{};
  const int rc=student ?
      l.report(l.executor,q,v,a,start,period,hq,hv,ha,end,&cmd,flags) :
      l.step(l.executor,q,v,a,start,period,hq,hv,ha,end,&cmd);
  if(rc) return l.executor_error();
  if(l.teacher) {
    double xq[17]{},xv[17]{},xa[17]{};
    int64_t xe[17]{};
    xe[2]=f.endpoint[2];
    for(int k=0;k<16;++k) {
      int j=expand(k);
      xq[j]=cmd.position[k]; xv[j]=cmd.velocity[k]; xa[j]=cmd.acceleration[k];
      xe[j]=cmd.endpoint_ns[k]-(student ? delay:0);
    }
    if(l.commit(l.teacher,f.sequence,xq,xv,xa,xe)) return l.teacher_error();
  }
  std::copy_n(cmd.position,16,receipt);
  std::copy_n(cmd.velocity,16,receipt+16);
  std::copy_n(cmd.effort,16,receipt+32);
  std::copy_n(cmd.acceleration,16,receipt+48);
  return nullptr;
}
}
extern "C" int check_lane_abi(size_t lf,size_t tf,size_t ir,int n) {
  return lf==sizeof(Lane) && tf==sizeof(TeacherFrame) && ir==sizeof(TeacherIkResult)
    && n==width;
}
extern "C" void advance_lanes(Lane* lanes,int b,int threads,int64_t i,const double* states,
        const double* actions,double* receipts,float* labels,int32_t* flags) {
  #pragma omp parallel for num_threads(threads) schedule(dynamic,2) if(threads>1)
  for(int l=0;l<b;++l) {
    Lane& lane=lanes[l];
    if(i>=lane.ticks || lane.error[0]) continue;
    const char* msg=advance(lane,i*dt,states+l*59,actions? actions+l*16:nullptr,
        receipts+l*64,labels? labels+l*width:nullptr,flags? flags+l*16:nullptr);
    if(msg) std::snprintf(lane.error,sizeof(lane.error),"tick %lld: %s",(long long)i,msg);
  }
}
