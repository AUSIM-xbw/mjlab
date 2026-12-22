// Thin parallel binding for P01-B Shadow.ask -> apply -> Shadow.commit.
// All numerical decisions stay in the accepted A2 and constrained executor DSOs.
#include "../a2/fast.cpp"

namespace {
const char* inject(Lane& l, int64_t k, const double* s, TeacherFrame& f,
                   double* rec, int32_t& recent, int32_t& preview,
                   Commit* independent, int64_t* timing, const double* extra,
                   double* drive, int32_t* flags) {
  auto before=Clock::now();
  int64_t t=k*dt;
  auto i=l.next;
  if(i!=k || i>=l.count || l.arrival[i]!=t || l.stamp[i]!=t)
    return "noncausal input";
  if(l.teacher_step(l.teacher,t,s,s+19,t,t,l.poses+i*21,l.stamp+i,l.arrival+i,
                    1,&f,l.results+i))return l.teacher_error();
  auto mid=Clock::now();
  auto& ev=l.results[i];
  if(ev.stamp!=t || !f.command_valid || f.sequence!=uint64_t(k+1) ||
     std::abs(f.position[2])+std::abs(f.velocity[2])+std::abs(f.acceleration[2])>1e-10)
    return "stamp, sequence, command or roll";
  recent=((recent<<1)&31) | (std::strcmp(ev.reason,"ik_feedback_or_target_unavailable")
                            && std::strcmp(ev.reason,"invalid_dual_hand_target"));
  preview=__builtin_popcount(recent);
  double q[16],v[16],zero[16]{};
  int64_t start[16],period[16];
  for(int k16=0;k16<16;++k16) {
    int j=expand(k16);
    if(!f.status[j]||f.feedback[j]!=t || f.start[j]!=t-delay || f.endpoint[j]!=t-delay+dt ||
       f.reference_count[j]<0 || f.reference_count[j]>13 ||
       (f.status[j]==1 && (f.playback[j]!=t-delay||f.period[j]!=dt)))return "tick contract";
    if(std::abs(f.position_start[j]-rec[k16])>1e-10 ||
       std::abs(f.velocity_start[j]-rec[16+k16])>1e-10 ||
       std::abs(f.previous_acceleration[j]-rec[48+k16])>1e-10)return "receipt history";
    for(int r=0;r<f.reference_count[j];++r)if(f.reference_stamp[j][r]>t)return "future knot";
    q[k16]=rec[k16];
    v[k16]=preview?rec[16+k16]:0.;
    drive[k16]=preview?f.acceleration[j]+extra[k16]:0.;
    start[k16]=t-delay;
    period[k16]=dt;
    if(!std::isfinite(drive[k16]))return "nonfinite drive";
  }
  Mz2603AccelerationCommand16 cmd{};
  if(l.report(l.executor,q,v,drive,start,period,q,v,zero,start,&cmd,flags))
    return l.executor_error();
  double xq[17]{},xv[17]{},xa[17]{};
  int64_t xe[17]{};
  xe[2]=f.endpoint[2];
  for(int m=0;m<16;++m) {
    int j=expand(m);
    xe[j]=cmd.endpoint_ns[m];
    if(xe[j]!=f.endpoint[j] || std::abs(cmd.acceleration[m])>120.0000001)
      return "student endpoint or limit";
    xq[j]=cmd.position[m];xv[j]=cmd.velocity[m];xa[j]=cmd.acceleration[m];
  }
  if(independent(l.teacher,f.sequence,xq,xv,xa,xe))return l.teacher_error();
  ++l.next;
  std::memcpy(rec,cmd.position,128);std::memcpy(rec+16,cmd.velocity,128);
  std::memcpy(rec+32,cmd.effort,128);std::memcpy(rec+48,cmd.acceleration,128);
  timing[0]=std::chrono::duration_cast<std::chrono::nanoseconds>(mid-before).count();
  timing[1]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-mid).count();
  return nullptr;
}
}
extern "C" void fork_lanes(Lane* lane,int n,int nt,int64_t k,const double* state,
 TeacherFrame* f,double* cmd,int32_t* recent,int32_t* preview,Commit* independent,
 int64_t* timing,const double* extra,double* drive,int32_t* flags) {
 #pragma omp parallel for schedule(dynamic,1) num_threads(nt)
 for(int i=0;i<n;++i) {
   auto& l=lane[i];
   if(k>=l.ticks||l.error[0])continue;
   const char* err=inject(l,k,state+59*i,f[i],cmd+64*i,recent[i],preview[i],independent,
                          timing+i*2,extra+16*i,drive+16*i,flags+16*i);
   if(err)std::snprintf(l.error,sizeof(l.error),"tick %lld: %s",(long long)k,err);
 }
}
