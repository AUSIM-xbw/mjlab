#include "force_control/discrete_trajectory.h"
#include "force_control/acceleration_mpc.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
using namespace force_control;
constexpr TimeNs ms=1000000;
static bool smooth=false;
static double target(double t) {
  if(smooth)return .08*std::sin(2*t)+.02*std::sin(6*t);
  return .32*std::sin(4.5*t)+.08*std::sin(17*t)+(t>=1.2?.18:0)-(t>=2.4?.25:0);
}
int main(int argc,char**argv) try {
  const auto output=std::filesystem::path(argc>1?argv[1]:"preview_output");
  std::filesystem::create_directories(output);
  const TimeNs dt1=argc>2?std::stoll(argv[2])*ms:25*ms;
  const TimeNs dt2=argc>3?std::stoll(argv[3])*ms:10*ms;
  smooth=argc>4 && std::string(argv[4])=="smooth";
  DiscreteTrajectory trajectory(dt1);
  // Optional argv[5:6] override the demo limits without changing robot profiles.
  AccelerationMpcConfig cfg; cfg.dt2_ns=dt2;
  cfg.max_velocity=argc>5?std::stod(argv[5]):6.0;
  cfg.max_acceleration=argc>6?std::stod(argv[6]):20.0;
  cfg.time_limit_sec=.05; cfg.max_iterations=10000;
  AccelerationMpc mpc(cfg);
  std::ofstream curve(output/"snapshots.csv"), knots(output/"knots.csv"), run(output/"execution.csv");
  std::ofstream metadata(output/"config.json");
  metadata<<"{\"dt1_sec\":"<<dt1*1e-9<<",\"dt2_sec\":"<<dt2*1e-9
          <<",\"max_velocity\":"<<cfg.max_velocity
          <<",\"max_acceleration\":"<<cfg.max_acceleration<<",\"scenario\":\""
          <<(smooth?"smooth":"step_and_sine")<<"\"}\n";
  std::ofstream predictions(output/"predictions.csv");
  predictions<<std::setprecision(17)<<"event,time,q,v\n";
  curve<<std::setprecision(17);knots<<std::setprecision(17);run<<std::setprecision(17);
  curve<<"event,time,q,v,segment\n";
  knots<<"event,index,time,q\n";
  run<<"time,q_ref,v_ref,q_opt,v_opt,a_cmd,horizon,solve_us,iterations,status\n";
  PlanningState state; double previous=0; TimeNs epoch=-1,last_end=-1;
  int next_input=0,event=0,solved=0,braking=0; double frozen_error=0;
  std::vector<CubicSegment> old_segments;
  for(TimeNs wall=0;wall<4000*ms;wall+=dt2) {
    while(next_input*dt1<=wall) {
      const auto t=next_input*dt1;
      if(!trajectory.push({t,target(t*1e-9)})) throw std::runtime_error("input rejected");
      ++next_input;
    }
    if(!trajectory.ready()) continue;
    if(epoch<0){epoch=wall;state={0,target(0),0};}
    const auto tau=wall-epoch;
    if(state.time_ns!=tau) throw std::runtime_error("execution clock mismatch");
    trajectory.advanceTo(tau);
    const bool updated=trajectory.endTime()!=last_end;
    if(updated) {
      const auto& first=trajectory.segments().front();
      for(const auto& old:old_segments) if(old.begin_ns==first.begin_ns) {
        for(int k=0;k<4;++k) frozen_error=std::max(frozen_error,std::abs(old.c[k]-first.c[k]));
      }
      int seg=0;
      for(const auto& s:trajectory.segments()) {
        for(int i=0;i<=100;++i) {
          auto t=s.begin_ns+(s.end_ns-s.begin_ns)*i/100;auto y=s.sample(t);
          curve<<event<<','<<t*1e-9<<','<<y.q<<','<<y.v<<','<<seg<<'\n';
        }
        ++seg;
      }
      int i=0;for(const auto& k:trajectory.knots())knots<<event<<','<<i++<<','<<k.time_ns*1e-9<<','<<k.q<<'\n';
      old_segments=trajectory.segments();last_end=trajectory.endTime();++event;
    }
    AccelerationMpcResult result;
    int n=0;
    if(trajectory.endTime()-tau>=dt2) {
      ReferenceGrid g;g.time_ns=mpc.predictionTimeGrid(tau,trajectory.endTime(),dt1,dt2);
      for(auto t:g.time_ns) {
        ReferenceSample s;if(!trajectory.sample(t,s))throw std::runtime_error("reference outside domain");
        g.q.push_back(s.q);g.v.push_back(s.v);
      }
      n=g.time_ns.size()-1;result=mpc.solve(state,g,previous);
    }
    if(result.status==AccelerationMpcStatus::kSolved) ++solved;
    else {result=mpc.brake(state);++braking;}
    if(updated)for(const auto& p:result.prediction)
      predictions<<event-1<<','<<p.time_ns*1e-9<<','<<p.q<<','<<p.v<<'\n';
    state=result.next;previous=result.acceleration;
    ReferenceSample ref;const bool valid=trajectory.sample(state.time_ns,ref);
    run<<state.time_ns*1e-9<<','<<(valid?ref.q:NAN)<<','<<(valid?ref.v:NAN)<<','
       <<state.q<<','<<state.v<<','<<result.acceleration<<','<<n<<','
       <<result.solve_time_sec*1e6<<','<<result.iterations<<','
       <<(result.status==AccelerationMpcStatus::kSolved?"solved":"braking")<<'\n';
  }
  std::cout<<"events="<<event<<" solved="<<solved<<" braking="<<braking
           <<" max_frozen_coefficient_error="<<frozen_error<<'\n';
  return frozen_error==0 && solved>0 && braking==0 ? 0:1;
} catch (const std::exception& error) {
  std::cerr << "preview_demo: " << error.what() << '\n';
  return 1;
}
