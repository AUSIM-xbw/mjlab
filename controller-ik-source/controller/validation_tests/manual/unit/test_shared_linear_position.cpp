#include "force_control/shared_trajectory.hpp"
#include <gtest/gtest.h>
#include <cmath>

namespace {
using namespace force_control;
using Source=SharedTrajectory::Source;
constexpr TimeNs epoch=1792800000000000000LL, ms=1000000;
TrajectoryConfig linearConfig(std::optional<double> delay=0.) {
  TrajectoryConfig c; c.body_state_timeout_sec=.05;
  c.sample_time_mode="timestamp_buffered";
  c.prediction_period_sec=.02;c.prediction_horizon_sec=.04;c.preview_buffer_margin_sec=0;
  for (const auto* name:{"Waist1_Joint","Waist2_Joint","Waist3_Joint"}) {
    GroupConfig g;g.name=name;g.type=GroupType::kLinearPosition;g.joints={name};
    g.playback_delay_sec=delay;g.target_timeout_sec=.01;c.active_groups.push_back(g);
  }
  return c;
}
struct LinearWaist : testing::Test {
  SharedTrajectory p{linearConfig(),.08};
  TimeNs wall=epoch,steady=1000*ms;
  sensor_msgs::msg::JointState feedback;
  std::string error;
  void SetUp() override {
    feedback.name={"Waist1_Joint","Waist2_Joint","Waist3_Joint"};
    feedback.position={0,.1,-.2};feedback.velocity={.5,.6,.7};
    p.observe(feedback,steady);p.setSource(Source::Batch,steady,wall);p.process(wall,steady);
  }
  trajectory_msgs::msg::JointTrajectory message(const std::vector<TimeNs>& times,
                                               const std::vector<double>& positions) {
    trajectory_msgs::msg::JointTrajectory m;m.joint_names=feedback.name;
    m.header.stamp.sec=wall/1000000000;m.header.stamp.nanosec=wall%1000000000;
    for (std::size_t i=0;i<times.size();++i) {
      trajectory_msgs::msg::JointTrajectoryPoint point;
      point.time_from_start.sec=times[i]/1000000000;point.time_from_start.nanosec=times[i]%1000000000;
      point.positions={positions[i],.1,-.2};m.points.push_back(point);
    }
    return m;
  }
  auto tick() {
    wall+=20*ms;steady+=20*ms;p.observe(feedback,steady);
    return p.process(wall,steady);
  }
  void check(const TrajectoryProcessor::Output& out,double q) {
    ASSERT_EQ(out.command.name,feedback.name);
    EXPECT_NEAR(out.command.position[0],q,1e-12);
    EXPECT_DOUBLE_EQ(out.command.position[1],.1);EXPECT_DOUBLE_EQ(out.command.position[2],-.2);
    EXPECT_EQ(out.command.velocity,(std::vector<double>{0,0,0}));
    EXPECT_EQ(out.command.effort,(std::vector<double>{0,0,0}));
    EXPECT_EQ(out.acceleration.value,(std::vector<double>{0,0,0}));
    EXPECT_EQ(out.reference.position,out.command.position);
    for(const auto& d:p.diagnostics()) EXPECT_FALSE(d.braking);
  }
};
TEST_F(LinearWaist, AllSourcesAcceptOneDuePointAndHoldWithoutFeedbackReanchoring) {
  for(auto source:{Source::Ik,Source::AutoIk,Source::Batch}) {
    p.setSource(source,steady,wall);
    auto m=message({wall},{.25});
    if(source!=Source::Batch) m.points[0].time_from_start.sec=0; // header owns IK time
    ASSERT_TRUE(p.submit(m,source,steady,error))<<error;EXPECT_TRUE(error.empty())<<error;
    for(int i=0;i<30;++i) { feedback.position[0]=-.4+i*.01;check(tick(),.25); }
  }
}
TEST_F(LinearWaist, FutureBatchInterpolatesAbsoluteTimesAndHoldsOffGridEndpoint) {
  ASSERT_TRUE(p.submit(message({wall+60*ms,wall+110*ms},{.4,.1}),Source::Batch,steady,error))<<error;
  check(tick(),.2);check(tick(),.4);check(tick(),.28);check(tick(),.16);check(tick(),.1);
  for(int i=0;i<20;++i) check(tick(),.1);
  ASSERT_TRUE(p.timePastEnd(steady));EXPECT_NEAR(*p.timePastEnd(steady),.39,1e-12);
}
TEST_F(LinearWaist, OverlapPreservesIssuedCurveAndConnectsWithoutArmThreshold) {
  ASSERT_TRUE(p.submit(message({wall+100*ms},{.8}),Source::Batch,steady,error))<<error;
  check(tick(),.2); // issued endpoint epoch+40 ms
  ReferenceSample before,after;
  ASSERT_TRUE(p.sample("Waist1_Joint",epoch+30*ms,before));
  // +45ms is only 5ms after the issued boundary, less than the arm's 20ms threshold.
  ASSERT_TRUE(p.submit(message({epoch+30*ms,epoch+45*ms,epoch+80*ms},{9,.4,.75}),Source::Batch,steady,error))<<error;
  ASSERT_TRUE(p.sample("Waist1_Joint",epoch+30*ms,after));EXPECT_DOUBLE_EQ(after.q,before.q);
  ASSERT_TRUE(p.sample("Waist1_Joint",epoch+40*ms,after));EXPECT_NEAR(after.q,.2,1e-12);
  // Publication in the already-issued interval must not change.
  auto immutable=p.process(wall+5*ms,steady+5*ms);check(immutable,.2);
  feedback.position[0]=-10;check(tick(),.55);check(tick(),.75);
}
TEST_F(LinearWaist, PastOnlyBatchSupersedesFutureTailAtNextPublication) {
  ASSERT_TRUE(p.submit(message({wall+100*ms},{.8}),Source::Batch,steady,error));
  check(tick(),.2);
  ASSERT_TRUE(p.submit(message({epoch-20*ms,epoch},{.7,.3}),Source::Batch,steady,error))<<error;
  ReferenceSample sample;ASSERT_TRUE(p.sample("Waist1_Joint",epoch+40*ms,sample));EXPECT_NEAR(sample.q,.2,1e-12);
  check(p.process(wall+ms,steady+ms),.2);
  for(int i=0;i<8;++i) check(tick(),.3);
}
TEST_F(LinearWaist, SourceSwitchAndExplicitStopCancelFutureTailAndHoldCommand) {
  ASSERT_TRUE(p.submit(message({wall+100*ms},{.8}),Source::Batch,steady,error));check(tick(),.2);
  p.setSource(Source::Ik,steady,wall);
  for(int i=0;i<8;++i) check(tick(),.2);
  EXPECT_FALSE(p.submit(message({wall},{.4}),Source::Batch,steady,error));EXPECT_EQ(error,"inactive_source");
  ASSERT_TRUE(p.submit(message({wall},{.4}),Source::Ik,steady,error));check(tick(),.4);
  p.stop();EXPECT_FALSE(p.submit(message({wall},{.8}),Source::Ik,steady,error));
  check(tick(),.4);
  p.setSource(Source::None,steady,wall);check(tick(),.4);
}
TEST_F(LinearWaist, FeedbackHealthAndNaNSelectionRemainEnforced) {
  feedback.velocity[1]=NAN;p.observe(feedback,steady);
  EXPECT_TRUE(p.submit(message({wall},{.5}),Source::Batch,steady,error));
  feedback.velocity[1]=0;p.observe(feedback,steady);
  auto m=message({wall},{.5});m.points[0].positions[1]=NAN;
  ASSERT_TRUE(p.submit(m,Source::Batch,steady,error))<<error;
  auto out=tick();EXPECT_EQ(out.command.name,feedback.name);
  EXPECT_DOUBLE_EQ(out.command.position[0],.5);
  EXPECT_DOUBLE_EQ(out.command.position[1],.1);
  feedback.position[0]=NAN;out=tick();EXPECT_EQ(out.command.name.size(),3u);
  out=tick();EXPECT_EQ(out.command.name.size(),3u);
  out=tick();EXPECT_TRUE(out.command.name.empty()); // whole waist group expires
  feedback.position[0]=.23;out=tick();check(out,.23);
}
TEST_F(LinearWaist, ClockJumpDropsStalePlanAndReinitializesFromValidFeedback) {
  ASSERT_TRUE(p.submit(message({wall+100*ms},{.8}),Source::Batch,steady,error));check(tick(),.2);
  wall+=1000*ms;feedback.position[0]=.15;
  check(tick(),.15);check(tick(),.15);
}
TEST(SharedLinearPosition, PerGroupDelayOverridesInheritWithoutMovingArmClock) {
  auto c=linearConfig();
  c.active_groups[1].playback_delay_sec=.04;c.active_groups[2].playback_delay_sec.reset();
  GroupConfig arm;arm.name="arm";arm.joints={"Rarm4_Joint"};
  JointMpcConfig limits;limits.limits={6,60};arm.joint_configs={limits};c.active_groups.push_back(arm);
  SharedTrajectory p(c,.08);
  sensor_msgs::msg::JointState fb;fb.name={"Waist1_Joint","Waist2_Joint","Waist3_Joint","Rarm4_Joint"};
  fb.position={0,0,0,.2};fb.velocity={0,0,0,0};
  for (int i=1;i<=7;++i) if (i!=4) {
    fb.name.push_back("Rarm"+std::to_string(i)+"_Joint");
    fb.position.push_back(0);fb.velocity.push_back(0);
  }
  p.observe(fb,1000*ms);p.setSource(Source::Ik,1000*ms,epoch);p.process(epoch,1000*ms);
  const auto& d=p.diagnostics();ASSERT_EQ(d.size(),4u);
  EXPECT_EQ(d[0].state.time_ns,epoch+20*ms);EXPECT_EQ(d[1].state.time_ns,epoch-20*ms);
  EXPECT_EQ(d[2].state.time_ns,epoch-60*ms);EXPECT_EQ(d[3].state.time_ns,epoch-60*ms);
  EXPECT_EQ(p.playbackTime(),epoch-60*ms);
  trajectory_msgs::msg::JointTrajectory m;
  m.joint_names={"Waist1_Joint","Waist2_Joint","Waist3_Joint","Rarm4_Joint"};
  m.header.stamp.sec=epoch/1000000000;m.header.stamp.nanosec=epoch%1000000000;
  m.points.resize(1);m.points[0].positions={1,1,1,.21};std::string error;
  ASSERT_TRUE(p.submit(m,Source::Ik,1000*ms,error))<<error; // arm needs another point; waist does not
  p.observe(fb,1020*ms);const auto out=p.process(epoch+20*ms,1020*ms);
  EXPECT_DOUBLE_EQ(out.command.position[0],1);EXPECT_DOUBLE_EQ(out.command.position[1],1);
  EXPECT_NEAR(out.command.position[2],1./3,1e-12);
  EXPECT_FALSE(p.diagnostics()[0].braking);
}
TEST(SharedLinearPosition, RejectsInvalidGroupDelayAndLegacyExecutor) {
  for(double delay:{-.001,static_cast<double>(NAN),31.}) {
    auto c=linearConfig(delay);EXPECT_THROW((SharedTrajectory(c,.08)),std::invalid_argument);
  }
  auto clock=std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
  EXPECT_THROW(TrajectoryProcessor(linearConfig(),clock,rclcpp::get_logger("linear_requires_shared")),
               std::invalid_argument);
}
}
