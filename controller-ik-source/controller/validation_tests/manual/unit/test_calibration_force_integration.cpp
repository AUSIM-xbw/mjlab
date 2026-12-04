#include "force_control/shared_trajectory.hpp"
#include "force_control/forcectrl_processor.hpp"
#include <gtest/gtest.h>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
using namespace force_control;

TEST(TargetFeedforwardIntegration, BothArmsAndWaistMatchOneTargetRneaWithoutFeedback) {
  ForcectrlConfig config;
  config.enabled = true;
  config.dynamics_mode = kTargetFeedforwardMode;
  config.urdf_path = FORCE_COUPLED_URDF;
  config.waist_feedforward_enabled = true;
  std::int64_t now = 1000000000;
  ForcectrlProcessor processor(config, [&] { return now; });
  EXPECT_TRUE(processor.usesTargetFeedforward());

  sensor_msgs::msg::JointState target;
  for (const char side : {'R', 'L'}) {
    for (int axis = 7; axis >= 1; --axis)
      target.name.push_back(std::string(1, side) + "arm" + std::to_string(axis) + "_Joint");
  }
  target.name.insert(target.name.end(), {"Waist2_Joint", "Waist3_Joint", "Waist1_Joint"});
  std::vector<double> acceleration;
  for (std::size_t i = 0; i < target.name.size(); ++i) {
    target.position.push_back(.027 * (static_cast<int>(i % 6) - 2));
    target.velocity.push_back(.18 * (static_cast<int>(i % 7) - 3));
    acceleration.push_back(.24 * (static_cast<int>(i % 5) + 1));
  }
  BodyCmdAux aux;
  aux.tracking_reference_required = true;
  aux.tracking_reference = ForceControlFrame{1, 1, now, now + 5000000,
      target.name, target.position, target.velocity, acceleration};

  pinocchio::Model model;
  pinocchio::urdf::buildModel(config.urdf_path, model);
  pinocchio::Data data(model);
  Eigen::VectorXd q = pinocchio::neutral(model);
  Eigen::VectorXd v = Eigen::VectorXd::Zero(model.nv);
  Eigen::VectorXd a = Eigen::VectorXd::Zero(model.nv);
  for (std::size_t i = 0; i < target.name.size(); ++i) {
    const auto& joint = model.joints[model.getJointId(target.name[i])];
    q[joint.idx_q()] = target.position[i];
    v[joint.idx_v()] = target.velocity[i];
    a[joint.idx_v()] = acceleration[i];
  }
  const Eigen::VectorXd expected = pinocchio::rnea(model, data, q, v, a);

  auto initial = target;
  ASSERT_TRUE(processor.process(initial, aux));
  ASSERT_EQ(initial.effort.size(), target.name.size());
  for (std::size_t i = 0; i < target.name.size(); ++i) {
    const auto index = model.joints[model.getJointId(target.name[i])].idx_v();
    const double limit = model.effortLimit[index];
    EXPECT_NEAR(initial.effort[i], std::clamp(expected[index], -limit, limit), 1e-10)
        << target.name[i];
  }
  auto feedback = target;
  feedback.position.assign(target.name.size(), .5);
  feedback.velocity.assign(target.name.size(), -1.5);
  feedback.effort.assign(target.name.size(), 7.0);
  processor.observeBodyState(feedback);
  auto with_feedback = target;
  ASSERT_TRUE(processor.process(with_feedback, aux));
  EXPECT_EQ(with_feedback.effort, initial.effort);
  now += 1000000000;
  auto expired = target;
  ASSERT_TRUE(processor.process(expired, aux));
  EXPECT_EQ(expired.effort, initial.effort);
}

TEST(CalibrationForceIntegration, MeasuredPositionCommandVelocityZeroAccelerationReachRealTorqueProcessor) {
  // Exercise both arms, including partial ownership and a normal MPC joint.
  for (const bool partial:{false,true}) {
    TrajectoryConfig c; c.sample_time_mode="timestamp_buffered";
    c.prediction_period_sec=.02; c.prediction_horizon_sec=.04; c.preview_buffer_margin_sec=0;
    c.acceleration_mpc.time_limit_sec=.1; c.acceleration_mpc.max_iterations=5000;
    GroupConfig g; g.name="arms"; g.target_timeout_sec=.09;
    sensor_msgs::msg::JointState feedback;
    ForcectrlConfig f; f.enabled=true; f.computed_torque_enabled=true;
    f.dynamics_mode="full_dynamics"; f.urdf_path=FORCE_TEST_URDF;
    for (char side:{'L','R'}) for(int i=1;i<=7;++i) {
      const auto name=std::string(1,side)+"arm"+std::to_string(i)+"_Joint";
      g.joints.push_back(name); JointMpcConfig j; j.limits={6,60}; g.joint_configs.push_back(j);
      feedback.name.push_back(name); feedback.position.push_back(.015*i);
      feedback.velocity.push_back(-.012*i); feedback.effort.push_back(0);
      // Nonzero gains prove that q_target equals measured q and that the
      // requested velocity reaches force control without a hidden MPC clamp.
      f.joint_gains[name]={25,2,60};
    }
    for (const char* name:{"Waist1_Joint","Waist2_Joint","Waist3_Joint"}) {
      feedback.name.push_back(name);feedback.position.push_back(0);
      feedback.velocity.push_back(0);feedback.effort.push_back(0);
    }
    c.active_groups={g};
    TimeNs wall=1792800000000000000LL, steady=1000000000LL;
    SharedTrajectory shared(c,.08); ForcectrlProcessor torque(f,[&]{return steady;});
    shared.setSource(SharedTrajectory::Source::Batch,steady,wall);
    shared.observe(feedback,steady); shared.process(wall,steady);
    trajectory_msgs::msg::JointTrajectory message;
    message.header.stamp.sec=wall/1000000000;
    message.joint_names=partial?std::vector<std::string>{"Larm1_Joint","Rarm4_Joint","Rarm2_Joint"}:feedback.name;
    for(int t:{0,100,200}) {
      trajectory_msgs::msg::JointTrajectoryPoint point;
      point.time_from_start.sec=wall/1000000000; point.time_from_start.nanosec=t*1000000;
      point.positions.assign(message.joint_names.size(),std::numeric_limits<double>::quiet_NaN());
      point.velocities.assign(message.joint_names.size(),.13);
      point.effort.assign(message.joint_names.size(),9999); // must not be forwarded
      if(partial) point.positions.back()=.04; // normal position control remains live
      message.points.push_back(point);
    }
    std::string error; ASSERT_TRUE(shared.submit(message,SharedTrajectory::Source::Batch,steady,error))<<error;
    wall+=20000000;steady+=20000000;
    feedback.position[0]+=.006; // must use the latest feedback, not the receipt pose
    shared.observe(feedback,steady); torque.observeBodyState(feedback);
    const auto output=shared.process(wall,steady);
    auto command=output.command;
    BodyCmdAux aux; aux.tracking_reference_required=true; aux.tracking_reference=output.reference;
    aux.acceleration={output.acceleration.name,output.acceleration.value};
    ForceTorqueDiagnostics diagnostic; torque.process(command,aux,&diagnostic);
    ASSERT_EQ(command.name.size(),14u);
    EXPECT_EQ(command.position,output.command.position); EXPECT_EQ(command.velocity,output.command.velocity);
    ASSERT_EQ(diagnostic.joints.size(),command.name.size());

    pinocchio::Model model; pinocchio::urdf::buildModel(FORCE_TEST_URDF,model);
    auto q=pinocchio::neutral(model).eval();
    auto v=Eigen::VectorXd::Zero(model.nv).eval(), a=v;
    for(std::size_t i=0;i<feedback.name.size();++i) {
      const auto& joint=model.joints[model.getJointId(feedback.name[i])];
      q[joint.idx_q()]=feedback.position[i]; v[joint.idx_v()]=feedback.velocity[i];
    }
    for(std::size_t i=0;i<command.name.size();++i) {
      const auto& name=command.name[i];
      const auto k=std::find(feedback.name.begin(),feedback.name.end(),name)-feedback.name.begin();
      const bool calibration=!partial || name=="Larm1_Joint" || name=="Rarm4_Joint";
      if(calibration) {
        EXPECT_DOUBLE_EQ(command.position[i],feedback.position[k]);
        EXPECT_DOUBLE_EQ(command.velocity[i],.13);
        EXPECT_DOUBLE_EQ(output.acceleration.value[i],0);
      }
      const double corrected=output.acceleration.value[i]+25*(command.position[i]-feedback.position[k])+
                             2*(command.velocity[i]-feedback.velocity[k]);
      const auto& joint=model.joints[model.getJointId(name)];
      q[joint.idx_q()]=command.position[i]; v[joint.idx_v()]=command.velocity[i]; a[joint.idx_v()]=corrected;
      const auto d=std::find_if(diagnostic.joints.begin(),diagnostic.joints.end(),[&](const auto& value){return value.name==name;});
      ASSERT_NE(d,diagnostic.joints.end()); EXPECT_NEAR(d->a_unlimited,corrected,1e-12);
    }
    pinocchio::Data data(model); const Eigen::VectorXd expected=pinocchio::rnea(model,data,q,v,a);
    double peak=0;
    for(std::size_t i=0;i<command.name.size();++i) {
      const auto index=model.joints[model.getJointId(command.name[i])].idx_v();
      const double limit=model.effortLimit[index];
      EXPECT_NEAR(command.effort[i],std::clamp(expected[index],-limit,limit),1e-10)<<command.name[i];
      peak=std::max(peak,std::abs(command.effort[i]));
    }
    EXPECT_GT(peak,.001); // finite zero placeholder must not pass this test
  }
}
} // namespace
