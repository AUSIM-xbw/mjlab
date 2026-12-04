#include "force_control/batch_trajectory.h"
#include "force_control/acceleration_mpc.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
using namespace force_control;
constexpr TimeNs ms=1000000;
int main(int argc,char** argv) try {
  if(argc!=4) return 2;
  const std::filesystem::path path(argv[1]);std::filesystem::create_directories(path);
  AccelerationMpcConfig cfg;double dt,prediction,horizon;
  std::ifstream parameters(argv[2]);
  parameters>>dt>>prediction>>horizon>>cfg.position_weight>>cfg.velocity_weight
    >>cfg.acceleration_weight>>cfg.acceleration_change_weight>>cfg.max_velocity
    >>cfg.max_acceleration>>cfg.time_limit_sec>>cfg.max_iterations>>cfg.tolerance;
  if(!parameters)throw std::runtime_error("invalid parameter file");
  cfg.dt2_ns=std::llround(dt*1e9);
  const TimeNs threshold=std::llround(std::stod(argv[3])*1e9);
  BatchTrajectory curve;std::vector<PositionKnot> knots;
  for(int t=0;t<=1800;t+=20)knots.push_back({t*ms,.18*std::sin(3*t*.001)});
  if(!curve.initialize(knots))throw std::runtime_error("initialization");
  AccelerationMpc solver(cfg);PlanningState state;double previous=0;
  std::ofstream snapshots(path/"snapshots.csv"),points(path/"points.csv"),execution(path/"execution.csv"),events(path/"events.csv");
  for(auto* f:{&snapshots,&points,&execution,&events})*f<<std::setprecision(17);
  snapshots<<"event,time,old_q,old_v,new_q,new_v\n";
  points<<"event,time,q,retained\n";
  execution<<"time,q_ref,v_ref,q_opt,v_opt,a_opt,solved,solve_us\n";
  events<<"event,update,boundary,connect,skipped,frozen_error,c1_q_error,c1_v_error\n";
  int event=0,failures=0;double max_v=0,max_a=0,max_frozen=0;
  for(TimeNs t=0;t<2400*ms;t+=cfg.dt2_ns) {
    curve.advanceTo(t);
    if(t==400*ms || t==800*ms || t==1200*ms) {
      const auto old=curve;
      const auto b=curve.boundary();
      std::vector<PositionKnot> update;
      const auto target=[&](double seconds) {
        if(event==0)return -.09+.1*(seconds-b*1e-9);
        if(event==1)return .2-.15*(seconds-b*1e-9);
        return -.12+.12*(seconds-b*1e-9);
      };
      for(int offset:{-40,0,1,10,20,30,60,80,100,140,180,220,260,300,400,500,600,700}) {
        const auto time=b+offset*ms;
        update.push_back({time,target(time*1e-9)});
      }
      const auto result=curve.replaceFuture(update,threshold);
      if(!result.accepted)throw std::runtime_error("splice rejected");
      double frozen_error=0,c1q=0,c1v=0;
      for(const auto& s:old.segments())if(s.end_ns<=b) {
        bool found=false;
        for(const auto& n:curve.segments())if(n.begin_ns==s.begin_ns) {
          for(int k=0;k<4;++k)frozen_error=std::max(frozen_error,std::abs(n.c[k]-s.c[k]));found=true;
        }
        if(!found)throw std::runtime_error("frozen segment missing");
      }
      const auto& segments=curve.segments();
      for(std::size_t i=1;i<segments.size();++i) {
        const auto a=segments[i-1].sample(segments[i-1].end_ns),z=segments[i].sample(segments[i].begin_ns);
        c1q=std::max(c1q,std::abs(a.q-z.q));c1v=std::max(c1v,std::abs(a.v-z.v));
      }
      max_frozen=std::max(max_frozen,frozen_error);
      events<<event<<','<<t*1e-9<<','<<b*1e-9<<','<<result.connect_ns*1e-9<<','
        <<result.skipped_points<<','<<frozen_error<<','<<c1q<<','<<c1v<<'\n';
      for(auto pt:update)points<<event<<','<<pt.time_ns*1e-9<<','<<pt.q<<','<<(pt.time_ns>=result.connect_ns)<<'\n';
      const auto begin=std::max(old.segments().front().begin_ns,b-100*ms);
      for(auto tt=begin;tt<=b+350*ms;tt+=ms) {
        ReferenceSample a,z;if(!old.sample(tt,a)||!curve.sample(tt,z))throw std::runtime_error("sample failed");
        snapshots<<event<<','<<tt*1e-9<<','<<a.q<<','<<a.v<<','<<z.q<<','<<z.v<<'\n';
      }
      ++event;
    }
    ReferenceGrid grid;
    grid.time_ns=solver.predictionTimeGrid(t,t+std::llround(horizon*1e9),std::llround(prediction*1e9),cfg.dt2_ns);
    for(auto tt:grid.time_ns) {ReferenceSample s;if(!curve.sample(tt,s))throw std::runtime_error("grid");grid.q.push_back(s.q);grid.v.push_back(s.v);}
    auto result=solver.solve(state,grid,previous);const bool solved=result.status==AccelerationMpcStatus::kSolved;
    const double solve_us=result.solve_time_sec*1e6;
    if(!solved){++failures;result=solver.brake(state);}
    state=result.next;previous=result.acceleration;curve.freezeThrough(state.time_ns);
    max_v=std::max(max_v,std::abs(state.v));max_a=std::max(max_a,std::abs(previous));
    ReferenceSample s;curve.sample(state.time_ns,s);
    execution<<state.time_ns*1e-9<<','<<s.q<<','<<s.v<<','<<state.q<<','<<state.v<<','<<previous<<','<<solved<<','<<solve_us<<'\n';
  }
  std::ofstream summary(path/"summary.json");
  summary<<std::setprecision(17)<<"{\"threshold_sec\":"<<threshold*1e-9<<",\"updates\":"<<event
    <<",\"solver_failures\":"<<failures<<",\"max_command_velocity\":"<<max_v
    <<",\"max_command_acceleration\":"<<max_a<<",\"frozen_coefficient_error\":"<<max_frozen<<"}\n";
  std::cout<<"threshold="<<threshold*1e-9<<" failures="<<failures<<" max_v="<<max_v<<" max_a="<<max_a<<" frozen_error="<<max_frozen<<'\n';
  return max_frozen==0 && event==3 && max_v<=cfg.max_velocity+1e-4 && max_a<=cfg.max_acceleration+1e-4 ? 0:1;
} catch (const std::exception& error) {
  std::cerr << "batch_demo: " << error.what() << '\n';
  return 1;
}
