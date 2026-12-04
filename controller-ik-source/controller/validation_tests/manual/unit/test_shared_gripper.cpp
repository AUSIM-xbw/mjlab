#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>
#include "controller_parameter_loader.h"
#include "force_control/shared_trajectory.hpp"
#include "gripper_command.h"
#include <cmath>
#include <limits>

TEST(SharedGripperCommand, IndependentYamlFieldsPreservePositionAndDisable) {
  sensor_msgs::msg::JointState cmd;
  cmd.name={"Rgripper_Joint","Larm1_Joint","Lgripper_Joint"};
  cmd.position={.8,.4,.2};cmd.velocity={-42,1,35};cmd.effort={0,7,0};
  const std::array<GripperCommandValues,2> values{{{90,.015},{60,.03}}};
  applyConfiguredGripperCommands(cmd,values);
  EXPECT_EQ(cmd.position,(std::vector<double>{.8,.4,.2}));
  EXPECT_EQ(cmd.velocity,(std::vector<double>{60,1,90}));
  EXPECT_EQ(cmd.effort,(std::vector<double>{.03,7,.015}));
  cmd.position[2]=NAN;
  applyConfiguredGripperCommands(cmd,values);
  EXPECT_TRUE(std::isnan(cmd.velocity[2]));EXPECT_TRUE(std::isnan(cmd.effort[2]));
  EXPECT_DOUBLE_EQ(cmd.velocity[0],60);
  cmd.position={1.2,.4,-.1};cmd.velocity={5,1,-5};
  applyConfiguredGripperCommands(cmd,values);
  EXPECT_EQ(cmd.position,(std::vector<double>{1,.4,0}));
  EXPECT_EQ(cmd.velocity,(std::vector<double>{60,1,90}));
}
TEST(SharedGripperCommand, LoadsPerSideOverridesAndCommonFallback) {
  int argc=0;char** argv=nullptr;rclcpp::init(argc,argv);
  {
    rclcpp::Node node("shared_gripper_parameters");
    node.declare_parameter("whole_body_mpc.gripper_command.velocity",90.0);
    node.declare_parameter("whole_body_mpc.gripper_command.effort",.015);
    node.declare_parameter("whole_body_mpc.gripper_command.right.velocity",60.0);
    node.declare_parameter("whole_body_mpc.gripper_command.left.effort",.02);
    auto p=ControllerParameterLoader(node).loadGripper();
    EXPECT_DOUBLE_EQ(p.joint_commands[0].velocity,90);
    EXPECT_DOUBLE_EQ(p.joint_commands[0].effort,.02);
    EXPECT_DOUBLE_EQ(p.joint_commands[1].velocity,60);
    EXPECT_DOUBLE_EQ(p.joint_commands[1].effort,.015);
    node.set_parameter(rclcpp::Parameter("whole_body_mpc.gripper_command.right.velocity",-1.0));
    EXPECT_THROW(ControllerParameterLoader(node).loadGripper(),std::invalid_argument);
  }
  rclcpp::shutdown();
}
TEST(SharedGripperTrajectory, LinearPositionGapHoldsCommandAndSidesStayIndependent) {
  using namespace force_control;
  using Source=SharedTrajectory::Source;
  constexpr TimeNs ms=1000000, epoch=1792800000000000000LL;
  TrajectoryConfig c;c.sample_time_mode="timestamp_buffered";
  c.prediction_period_sec=.02;c.prediction_horizon_sec=.04;c.preview_buffer_margin_sec=0;
  for (const auto* name:{"Lgripper_Joint","Rgripper_Joint"}) {
    GroupConfig g;g.name=name;g.type=GroupType::kPassthrough;g.joints={name};g.target_timeout_sec=.09;
    c.active_groups.push_back(g);
  }
  SharedTrajectory pipeline(c,.065);
  TimeNs wall=epoch,steady=1000000000;
  sensor_msgs::msg::JointState fb;fb.name={"Lgripper_Joint","Rgripper_Joint"};
  fb.position={0,.25};fb.velocity={NAN,NAN};
  pipeline.observe(fb,steady);pipeline.setSource(Source::Ik,steady,wall);pipeline.process(wall,steady);
  auto submit=[&](double left,double right) {
    trajectory_msgs::msg::JointTrajectory msg;msg.joint_names=fb.name;
    msg.header.stamp.sec=wall/1000000000;msg.header.stamp.nanosec=wall%1000000000;
    msg.points.resize(1);msg.points[0].positions={left,right};
    std::string error;EXPECT_TRUE(pipeline.submit(msg,Source::Ik,steady,error))<<error;
  };
  submit(0,.25);
  bool moved=false,held=false;double last=0;
  for(int i=0;i<12;++i) {
    wall+=20*ms;steady+=20*ms;pipeline.observe(fb,steady);
    if(i==0) submit(1,.25);
    auto out=pipeline.process(wall,steady);
    ASSERT_EQ(out.command.name.size(),2u);
    EXPECT_TRUE(std::isfinite(out.command.position[0]));
    EXPECT_TRUE(std::isfinite(out.command.velocity[0]));
    EXPECT_NEAR(out.command.position[1],.25,1e-12);
    EXPECT_NEAR(out.command.velocity[1],0,1e-12);
    EXPECT_DOUBLE_EQ(out.command.velocity[0],0);
    if(out.command.position[0]>.1) moved=true;
    EXPECT_FALSE(pipeline.diagnostics()[0].braking);
    if(i>=4) {
      held=true;EXPECT_DOUBLE_EQ(out.command.position[0],last);
      EXPECT_DOUBLE_EQ(out.command.position[0],1);
      EXPECT_DOUBLE_EQ(out.command.velocity[0],0);
      EXPECT_GT(out.command.position[0],fb.position[0]);
    }
    last=out.command.position[0];
  }
  EXPECT_TRUE(moved);EXPECT_TRUE(held);
  submit(NAN,.6);wall+=20*ms;steady+=20*ms;pipeline.observe(fb,steady);
  auto out=pipeline.process(wall,steady);
  EXPECT_EQ(out.command.name,(std::vector<std::string>{"Lgripper_Joint","Rgripper_Joint"}));
  EXPECT_DOUBLE_EQ(out.command.position[0],1);
  EXPECT_TRUE(std::isfinite(out.command.position[1]));
}

TEST(SharedGripperTrajectory, LinearSplicePreservesFrozenPositionAndHasNoOvershoot) {
  using namespace force_control;
  constexpr TimeNs ms=1000000;
  BatchTrajectory curve(100,BatchTrajectory::Interpolation::Linear);
  ASSERT_TRUE(curve.seed({100*ms,0},42)); // incoming velocity must not bend the line
  ASSERT_TRUE(curve.replaceFuture({{150*ms,.8},{200*ms,.2}},20*ms).accepted);
  ReferenceSample s;
  ASSERT_TRUE(curve.sample(125*ms,s));EXPECT_NEAR(s.q,.4,1e-12);
  ASSERT_TRUE(curve.sample(175*ms,s));EXPECT_NEAR(s.q,.5,1e-12);
  ASSERT_TRUE(curve.freezeThrough(125*ms));
  const auto r=curve.replaceFuture({{130*ms,1},{170*ms,.1},{220*ms,.9}},20*ms);
  ASSERT_TRUE(r.accepted);EXPECT_EQ(r.skipped_points,1u);
  ASSERT_TRUE(curve.sample(120*ms,s));EXPECT_NEAR(s.q,.32,1e-12);
  ASSERT_TRUE(curve.sample(125*ms,s));EXPECT_NEAR(s.q,.4,1e-12);
  ASSERT_TRUE(curve.sample(147500000,s));EXPECT_NEAR(s.q,.25,1e-12);
  ASSERT_TRUE(curve.sample(195*ms,s));EXPECT_NEAR(s.q,.5,1e-12);
  for(TimeNs t=100*ms;t<=250*ms;t+=ms) {
    ASSERT_TRUE(curve.sample(t,s));EXPECT_GE(s.q,-1e-12);EXPECT_LE(s.q,.9+1e-12);
  }
}

TEST(SharedGripperTrajectory, OneIkPointCanStartLinearInterpolation) {
  using namespace force_control;
  constexpr TimeNs epoch=1792800000000000000LL,ms=1000000;
  TrajectoryConfig c;c.sample_time_mode="timestamp_buffered";
  c.prediction_period_sec=.02;c.prediction_horizon_sec=.04;c.preview_buffer_margin_sec=0;
  GroupConfig g;g.name="left_gripper";g.type=GroupType::kPassthrough;g.joints={"Lgripper_Joint"};c.active_groups={g};
  SharedTrajectory p(c,.065);
  sensor_msgs::msg::JointState fb;fb.name=g.joints;fb.position={0};fb.velocity={NAN};
  p.observe(fb,1000*ms);p.setSource(SharedTrajectory::Source::Ik,1000*ms,epoch);p.process(epoch,1000*ms);
  trajectory_msgs::msg::JointTrajectory msg;msg.joint_names=g.joints;
  msg.header.stamp.sec=epoch/1000000000;msg.header.stamp.nanosec=epoch%1000000000;
  msg.points.resize(1);msg.points[0].positions={1};msg.points[0].velocities={NAN};
  std::string error;ASSERT_TRUE(p.submit(msg,SharedTrajectory::Source::Ik,1000*ms,error))<<error;
  p.observe(fb,1020*ms);const auto out=p.process(epoch+20*ms,1020*ms);
  ASSERT_EQ(out.command.position.size(),1u);
  // Previous tick froze epoch-45ms; next endpoint is epoch-25ms, along the
  // line from q=0 at -45ms to q=1 at the input's absolute stamp (0ms).
  EXPECT_NEAR(out.command.position[0],20.0/45.0,1e-12);
  EXPECT_DOUBLE_EQ(out.command.velocity[0],0);
}

TEST(SharedGripperTrajectory, SingleTargetReachesOffGridEndpointAndHoldsPastTimeout) {
  using namespace force_control;
  constexpr TimeNs epoch=1792800000000000000LL, ms=1000000;
  for (auto source:{SharedTrajectory::Source::Ik, SharedTrajectory::Source::Batch}) {
    SCOPED_TRACE(source==SharedTrajectory::Source::Ik?"IK":"Batch");
    TrajectoryConfig c;c.sample_time_mode="timestamp_buffered";
    c.prediction_period_sec=.02;c.prediction_horizon_sec=.04;c.preview_buffer_margin_sec=0;
    GroupConfig g;g.name="left_gripper";g.type=GroupType::kPassthrough;
    g.joints={"Lgripper_Joint"};g.target_timeout_sec=.01;c.active_groups={g};
    SharedTrajectory p(c,.065);
    sensor_msgs::msg::JointState fb;fb.name=g.joints;fb.position={0};fb.velocity={NAN};
    p.observe(fb,1000*ms);p.setSource(source,1000*ms,epoch);p.process(epoch,1000*ms);
    auto submit=[&](TimeNs stamp,double q) {
      trajectory_msgs::msg::JointTrajectory msg;msg.joint_names=g.joints;
      msg.header.stamp.sec=stamp/1000000000;msg.header.stamp.nanosec=stamp%1000000000;
      msg.points.resize(1);msg.points[0].positions={q};
      msg.points[0].time_from_start.sec=msg.header.stamp.sec;
      msg.points[0].time_from_start.nanosec=msg.header.stamp.nanosec;
      std::string error;ASSERT_TRUE(p.submit(msg,source,1000*ms+(stamp-epoch),error))<<error;
      EXPECT_TRUE(error.empty())<<error;
    };
    submit(epoch,1);
    for(int i=1;i<=10;++i) {
      p.observe(fb,(1000+20*i)*ms);
      auto out=p.process(epoch+20*i*ms,(1000+20*i)*ms);
      ASSERT_EQ(out.command.position.size(),1u);
      EXPECT_NEAR(out.command.position[0],std::min(1.0,20.0*i/45.0),1e-12);
      EXPECT_DOUBLE_EQ(out.command.velocity[0],0);
      EXPECT_DOUBLE_EQ(out.acceleration.value[0],0);
      ASSERT_EQ(p.diagnostics().size(),1u);EXPECT_FALSE(p.diagnostics()[0].braking);
    }
    // A fresh single point resumes from the held command, not stale feedback.
    submit(epoch+200*ms,.1);
    for(int i=11;i<=15;++i) {
      p.observe(fb,(1000+20*i)*ms);
      auto out=p.process(epoch+20*i*ms,(1000+20*i)*ms);
      EXPECT_NEAR(out.command.position[0],1-.9*std::min(1.0,20.0*(i-10)/45.0),1e-12);
      EXPECT_FALSE(p.diagnostics()[0].braking);
    }
  }
}

TEST(SharedGripperTrajectory, BatchGripperDelaysOverrideNegativeArmPreviewIndependently) {
  using namespace force_control;
  constexpr TimeNs epoch=1792800000000000000LL,ms=1000000;
  for (double right_delay:{0.,.04}) {
    SCOPED_TRACE(right_delay);
    TrajectoryConfig c;c.sample_time_mode="timestamp_buffered";
    c.prediction_period_sec=.02;c.prediction_horizon_sec=.04;c.preview_buffer_margin_sec=0;
    for (const auto* name:{"Lgripper_Joint","Rgripper_Joint"}) {
      GroupConfig g;g.name=name;g.type=GroupType::kPassthrough;g.joints={name};
      g.playback_delay_sec=c.active_groups.empty()?0.:right_delay;
      c.active_groups.push_back(g);
    }
    GroupConfig arm;arm.name="left_arm";arm.joints={"Larm1_Joint"};
    JointMpcConfig tuning;tuning.limits={6.,60.};arm.joint_configs={tuning};
    c.active_groups.push_back(arm);
    SharedTrajectory p(c,-.08);
    sensor_msgs::msg::JointState fb;fb.name={"Lgripper_Joint","Rgripper_Joint","Larm1_Joint"};
    fb.position={0,0,0};fb.velocity={0,0,0};
    // Arm feedback health requires all seven joints and the waist context,
    // even when this test controls only Larm1_Joint.
    for(int i=2;i<=7;++i) {
      fb.name.push_back("Larm"+std::to_string(i)+"_Joint");
      fb.position.push_back(0);fb.velocity.push_back(0);
    }
    for(int i=1;i<=3;++i) {
      fb.name.push_back("Waist"+std::to_string(i)+"_Joint");
      fb.position.push_back(0);fb.velocity.push_back(0);
    }
    p.observe(fb,1000*ms);p.setSource(SharedTrajectory::Source::Batch,1000*ms,epoch);
    p.process(epoch,1000*ms);
    trajectory_msgs::msg::JointTrajectory msg;msg.joint_names={"Lgripper_Joint","Rgripper_Joint","Larm1_Joint"};
    msg.header.stamp.sec=epoch/1000000000;msg.header.stamp.nanosec=epoch%1000000000;
    for(int offset=0;offset<=400;offset+=20) {
      trajectory_msgs::msg::JointTrajectoryPoint point;
      const auto stamp=epoch+offset*ms;
      point.time_from_start.sec=stamp/1000000000;point.time_from_start.nanosec=stamp%1000000000;
      point.positions={offset/400.,offset/400.,offset/400.};msg.points.push_back(point);
    }
    std::string error;ASSERT_TRUE(p.submit(msg,SharedTrajectory::Source::Batch,1000*ms,error))<<error;
    for(int offset=20;offset<=200;offset+=20) {
      p.observe(fb,(1000+offset)*ms);
      const auto out=p.process(epoch+offset*ms,(1000+offset)*ms);
      if(offset<80) continue; // Past the initial frozen-anchor splice on both sides.
      ASSERT_EQ(out.command.position.size(),3U);
      EXPECT_NEAR(out.command.position[0],(offset+20)/400.,1e-10);
      EXPECT_NEAR(out.command.position[1],(offset+20-right_delay*1000)/400.,1e-10);
      const auto& d=p.diagnostics();ASSERT_EQ(d.size(),3U);
      ASSERT_FALSE(d[0].reference.time_ns.empty());ASSERT_FALSE(d[1].reference.time_ns.empty());
      ASSERT_FALSE(d[2].reference.time_ns.empty());
      EXPECT_EQ(d[0].reference.time_ns.front(),epoch+offset*ms);
      EXPECT_EQ(d[1].reference.time_ns.front(),epoch+offset*ms-static_cast<TimeNs>(std::llround(right_delay*1e9)));
      EXPECT_EQ(d[2].reference.time_ns.front(),epoch+(offset+80)*ms);
    }
  }
}
