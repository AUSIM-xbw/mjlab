// Same ABI, one private pair per episode. Keep all source knots and native stamps.
#include "../mz2603_mlp_lanes.cpp"
#include <chrono>
namespace {
using Clock=std::chrono::steady_clock;
const char* step_one(Lane& l,int64_t t,const double* s, TeacherFrame& f, double* rec,
                     int32_t& recent, int32_t& preview, bool outer_hold, Commit* independent,
                     int64_t* timing) {
  auto before=Clock::now();
  auto begin=l.next;
  while(l.next<l.count && l.arrival[l.next]<=t)++l.next;
  if(l.next-begin>1)return "unexpected multievent for 200Hz synthetic";
  if(l.teacher_step(l.teacher,t,s,s+19,t,t,l.poses+begin*21,l.stamp+begin,
      l.arrival+begin,l.next-begin,&f,l.results+begin))return l.teacher_error();
  auto mid=Clock::now();
  if(!f.command_valid || std::abs(f.position[2])+std::abs(f.velocity[2])
     +std::abs(f.acceleration[2])>1e-10)return "command or roll";
  recent=(recent<<1)&31;
  if(l.next>begin) {
    auto& ev=l.results[begin];
    if(ev.stamp>t)return "future stamp";
    recent|=std::strcmp(ev.reason,"ik_feedback_or_target_unavailable") &&
            std::strcmp(ev.reason,"invalid_dual_hand_target");
  }
  preview=__builtin_popcount(recent);
  const bool hold=outer_hold || !preview;
  double q[16],v[16],a[16],hq[16],hv[16],ha[16];
  int64_t start[16],period[16],end[16];
  for(int k=0;k<16;++k){
    int j=expand(k);
    if(!f.status[j]||f.reference_count[j]<0||f.reference_count[j]>13)return "status or reference count";
    for(int r=0;r<f.reference_count[j];++r)if(f.reference_stamp[j][r]>t)return "future reference";
    if(f.status[j]==1 && (f.playback[j]!=t-delay || f.period[j]!=dt))return "playback";
    q[k]=hold?rec[k]:f.position_start[j]; v[k]=hold?0:f.velocity_start[j];
    ha[k]=a[k]=hold?0:f.acceleration[j]; start[k]=hold?t:f.start[j];
    period[k]=!hold && f.status[j]==1?f.period[j]:0;
    hq[k]=hold?rec[k]:f.position[j]; hv[k]=hold?0:f.velocity[j];end[k]=f.endpoint[j];
  }
  Mz2603AccelerationCommand16 cmd{};
  if(l.step(l.executor,q,v,a,start,period,hq,hv,ha,end,&cmd))return l.executor_error();
  double xq[17]{},xv[17]{},xa[17]{};
  int64_t xe[17]{};
  xe[2]=f.endpoint[2];
  for(int k=0;k<16;++k){
    int j=expand(k);
    xq[j]=cmd.position[k];xv[j]=cmd.velocity[k];xa[j]=cmd.acceleration[k];xe[j]=cmd.endpoint_ns[k];
  }
  if((hold?independent:l.commit)(l.teacher,f.sequence,xq,xv,xa,xe))return l.teacher_error();
  std::memcpy(rec,cmd.position,128); std::memcpy(rec+16,cmd.velocity,128);
  std::memcpy(rec+32,cmd.effort,128); std::memcpy(rec+48,cmd.acceleration,128);
  timing[0]=std::chrono::duration_cast<std::chrono::nanoseconds>(mid-before).count();
  timing[1]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-mid).count();
  return nullptr;
}
}
extern "C" void stream_lanes(Lane* lane,int n,int nt,int64_t k,const double* state,
 TeacherFrame* f, double* cmd,int32_t* recent,int32_t* preview,const uint8_t* bypass,Commit* independent,int64_t* timing) {
 #pragma omp parallel for schedule(dynamic,1) num_threads(nt)
 for(int i=0;i<n;++i){
   auto& l=lane[i];
   if(k>=l.ticks||l.error[0])continue;
   const char* err=step_one(l,k*dt,state+59*i,f[i],cmd+64*i,recent[i],preview[i],
                            bypass[i],independent,timing+i*2);
   if(err)std::snprintf(l.error,sizeof(l.error),"tick %lld: %s",(long long)k,err);
 }
}
