#include "force_control/trajectory_processor.hpp"
#include "force_control/forcectrl_processor.hpp"
#include <rclcpp/rclcpp.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <unordered_map>

using namespace force_control;
constexpr std::int64_t ms=1000000;
double signal(double t) {
  return .32*std::sin(4.5*t)+.08*std::sin(17*t)+(t>=1.2?.18:0)-(t>=2.4?.25:0);
}
double base(const std::string& name) {
  if(name=="Waist1_Joint") return .15;
  if(name=="Larm2_Joint") return .6;
  if(name=="Rarm2_Joint") return -.6;
  if(name=="Larm4_Joint" || name=="Rarm4_Joint") return -.8;
  return 0;
}
double scale(const std::string& name) {
  if(name.rfind("Larm",0)!=0 && name.rfind("Rarm",0)!=0) return 0;
  const double scales[]={1,.7,.6,.5,.4,.3,.2};
  return (name[0]=='L'?1:-1)*scales[name[4]-'1'];
}

int main(int argc,char** argv) try {
  if(argc!=4) {
    std::cerr<<"Usage: force_torque_demo controller.yaml robot.urdf output-directory\n";
    return 2;
  }
  int ros_argc=0; rclcpp::init(ros_argc,nullptr);
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args","--params-file",argv[1]});
  options.parameter_overrides({rclcpp::Parameter("urdf_path",argv[2])});
  auto node=std::make_shared<rclcpp::Node>("mpc_node",options);
  auto trajectory_config=ForceConfigLoader::loadTrajectory(
      *node,"viservo.force_control",50,"/body_state");
  auto force_config=ForceConfigLoader::loadProcessor(*node,"forcectrl_processor",100,true);
  if(!force_config.computed_torque_enabled || force_config.residual_compensation.enabled)
    throw std::runtime_error("demo requires computed torque on and residual compensation off");
  trajectory_config.input_period_sec=.025;
  trajectory_config.control_period_sec=.010;
  trajectory_config.control_frequency_hz=100;
  trajectory_config.acceleration_mpc.time_limit_sec=.05;
  trajectory_config.acceleration_mpc.max_iterations=10000;
  auto& groups=trajectory_config.active_groups;
  groups.erase(std::remove_if(groups.begin(),groups.end(),[](const auto& g) {
    return g.type==GroupType::kPassthrough;
  }),groups.end());
  std::vector<std::string> names;
  for(auto& group:groups) {
    for(std::size_t i=0;i<group.joints.size();++i) {
      names.push_back(group.joints[i]);
      if(scale(group.joints[i])!=0) group.joint_configs[i].limits={6,20};
    }
  }
  const auto output=std::filesystem::path(argv[3]);
  std::filesystem::create_directories(output);
  std::ofstream csv(output/"body_cmd.csv"),timing(output/"timing.csv"),meta(output/"config.json");
  csv<<std::setprecision(17)
     <<"scenario,time,joint,position,velocity,a_target,q_actual,v_actual,a_unlimited,a_command,torque_unlimited,effort\n";
  timing<<std::setprecision(17)<<"scenario,time,trajectory_us,force_us,total_us\n";
  meta<<std::setprecision(17)<<"{\"model\":"<<std::quoted(std::filesystem::absolute(argv[2]).string())
      <<",\"yaml\":"<<std::quoted(std::filesystem::absolute(argv[1]).string())
      <<",\"dt1_sec\":0.025,\"dt2_sec\":0.01,\"arm_max_velocity\":6,\"arm_max_acceleration\":20,"
        "\"state_lag_sec\":0.02,\"simulation\":\"prescribed feedback, not a forward dynamics plant\","
        "\"calibrated_inertias\":"<<(force_config.dynamics_calibration_enabled?"true":"false")
      <<",\"joints\":{";
  bool first=true;
  for(const auto& name:names) {
    if(!first)meta<<',';
    first=false;
    meta<<std::quoted(name)<<":{\"base\":"<<base(name)<<",\"signal_scale\":"<<scale(name);
    const auto g=force_config.joint_gains.find(name);
    if(g!=force_config.joint_gains.end())
      meta<<",\"kp\":"<<g->second.kp<<",\"kd\":"<<g->second.kd
          <<",\"max_command_acceleration\":"<<g->second.max_command_acceleration;
    meta<<"}";
  }
  meta<<"}}\n";
  for(int lag_ticks:{0,2}) {
    const std::string scenario=lag_ticks?"lag_20ms":"ideal";
    std::int64_t now=1000000000000LL;
    TrajectoryProcessor trajectory(trajectory_config,node->get_clock(),node->get_logger(),[&]{return now;});
    ForcectrlProcessor force(force_config,[&]{return now;});
    sensor_msgs::msg::JointState nominal;
    nominal.name=names;nominal.velocity.assign(names.size(),0);nominal.effort.assign(names.size(),0);
    for(const auto& name:names)nominal.position.push_back(base(name));
    trajectory.submit(nominal);trajectory.setActive(true);(void)trajectory.process();
    std::vector<sensor_msgs::msg::JointState> history;
    int next_input=0,frames=0;
    double peak=0;
    for(int tick=0;tick<400;++tick) {
      now=1000000000000LL+tick*10*ms;
      history.push_back(nominal);
      auto measured=history[std::max(0,tick-lag_ticks)];
      measured.header.stamp=rclcpp::Time(now);
      trajectory.submit(measured);
      force.observeBodyState(measured);
      while(next_input*25<=tick*10) {
        trajectory_msgs::msg::JointTrajectory ik;
        ik.header.stamp=rclcpp::Time(100000000000LL+next_input*25*ms);
        ik.joint_names=names;ik.points.resize(1);
        for(const auto& name:names)
          ik.points[0].positions.push_back(base(name)+scale(name)*signal(next_input*.025));
        trajectory.submit(ik);++next_input;
      }
      const auto begin=std::chrono::steady_clock::now();
      const auto generated=trajectory.process();
      const auto after_mpc=std::chrono::steady_clock::now();
      auto command=generated.command;
      BodyCmdAux aux;
      aux.tracking_reference_required=true;
      aux.tracking_reference=generated.reference;
      ForceTorqueDiagnostics diagnostics;
      force.process(command,aux,&diagnostics);
      const auto end=std::chrono::steady_clock::now();
      if(diagnostics.joints.size()!=14 || command.position!=generated.command.position ||
         command.velocity!=generated.command.velocity)
        throw std::runtime_error("invalid final /body_cmd or kinematics overwritten");
      for(std::size_t i=0;i<names.size();++i) {
        if(std::abs(command.position[i]-nominal.position[i])>1e-10 ||
           std::abs(command.velocity[i]-nominal.velocity[i])>1e-10)
          throw std::runtime_error("MPC output has a one-tick q/v/a mismatch");
      }
      for(const auto& d:diagnostics.joints) {
        const auto it=std::find(names.begin(),names.end(),d.name);
        const auto i=std::distance(names.begin(),it);
        if(!std::isfinite(command.effort[i]))throw std::runtime_error("nonfinite effort");
        peak=std::max(peak,std::abs(command.effort[i]));
        csv<<scenario<<','<<tick*.01<<','<<d.name<<','<<command.position[i]<<','
           <<command.velocity[i]<<','<<generated.acceleration.value[i]<<','
           <<measured.position[i]<<','<<measured.velocity[i]<<','
           <<d.a_unlimited<<','<<d.a_command<<','<<d.torque_unlimited<<','<<command.effort[i]<<'\n';
      }
      auto us=[](auto d){return std::chrono::duration<double,std::micro>(d).count();};
      timing<<scenario<<','<<tick*.01<<','<<us(after_mpc-begin)<<','
            <<us(end-after_mpc)<<','<<us(end-begin)<<'\n';
      for(std::size_t i=0;i<names.size();++i) {
        const auto a=generated.acceleration.value[i];
        nominal.position[i]=command.position[i]+.01*command.velocity[i]+.00005*a;
        nominal.velocity[i]=command.velocity[i]+.01*a;
      }
      ++frames;
    }
    std::cout<<scenario<<" frames="<<frames<<" peak_arm_effort_Nm="<<peak<<'\n';
  }
  rclcpp::shutdown();
  return 0;
} catch (const std::exception& error) {
  std::cerr << "force_torque_demo: " << error.what() << '\n';
  if (rclcpp::ok()) rclcpp::shutdown();
  return 1;
}
