#include "force_control/shared_trajectory.hpp"
#include "force_control/trajectory_batch_adapter.h"
#include <gtest/gtest.h>
#include <cmath>
#include <limits>

namespace {
using namespace force_control;
using Source=SharedTrajectory::Source;
constexpr TimeNs epoch=1792800000000000000LL, ms=1000000;
constexpr double NaN=std::numeric_limits<double>::quiet_NaN();
TrajectoryConfig calibrationConfig() {
  TrajectoryConfig c;
  c.sample_time_mode="timestamp_buffered";
  c.prediction_period_sec=.02; c.prediction_horizon_sec=.04;
  c.preview_buffer_margin_sec=0; c.body_state_timeout_sec=.5;
  c.acceleration_mpc.time_limit_sec=.1; c.acceleration_mpc.max_iterations=5000;
  GroupConfig g; g.name="arm"; g.joints={"Larm1_Joint","Rarm1_Joint","Waist2_Joint"};
  g.target_timeout_sec=.09;
  JointMpcConfig j; j.limits={6,60}; g.joint_configs={j,j,j};
  c.active_groups={g}; return c;
}
struct Calibration : testing::Test {
  SharedTrajectory pipeline{calibrationConfig(),.08};
  TimeNs wall=epoch, steady=1000000000;
  sensor_msgs::msg::JointState feedback;
  std::string error;
  void SetUp() override {
    feedback.name={"Larm1_Joint","Rarm1_Joint","Waist2_Joint"};
    feedback.position={.2,-.3,.1}; feedback.velocity={.07,-.04,0};
    for (char side:{'L','R'}) for (int i=2;i<=7;++i) {
      feedback.name.push_back(std::string(1,side)+"arm"+std::to_string(i)+"_Joint");
      feedback.position.push_back(0);feedback.velocity.push_back(0);
    }
    for (const char* name:{"Waist1_Joint","Waist3_Joint"}) {
      feedback.name.push_back(name);feedback.position.push_back(0);feedback.velocity.push_back(0);
    }
    pipeline.setSource(Source::Batch,steady,wall);
    pipeline.observe(feedback,steady); pipeline.process(wall,steady);
  }
  auto message(const std::vector<TimeNs>& times, const std::vector<double>& velocities) {
    trajectory_msgs::msg::JointTrajectory m;
    m.header.stamp.sec=wall/1000000000; m.header.stamp.nanosec=wall%1000000000;
    m.joint_names={"Larm1_Joint"};
    for (std::size_t i=0;i<times.size();++i) {
      trajectory_msgs::msg::JointTrajectoryPoint p;
      p.time_from_start.sec=times[i]/1000000000; p.time_from_start.nanosec=times[i]%1000000000;
      p.positions={NaN}; p.velocities={velocities[i]}; p.effort={9999};
      m.points.push_back(p);
    }
    return m;
  }
  auto tick() {
    wall+=20*ms; steady+=20*ms; pipeline.observe(feedback,steady);
    return pipeline.process(wall,steady);
  }
  void check(const TrajectoryProcessor::Output& out, double velocity) {
    ASSERT_EQ(out.command.name,(std::vector<std::string>{"Larm1_Joint","Rarm1_Joint","Waist2_Joint"}));
    EXPECT_DOUBLE_EQ(out.command.position[0],feedback.position[0]);
    EXPECT_DOUBLE_EQ(out.command.velocity[0],velocity);
    EXPECT_DOUBLE_EQ(out.acceleration.value[0],0);
    EXPECT_EQ(out.reference.position,out.command.position);
    EXPECT_EQ(out.reference.velocity,out.command.velocity);
    EXPECT_EQ(out.reference.acceleration,out.acceleration.value);
    ASSERT_EQ(pipeline.diagnostics().size(),3u);
    EXPECT_FALSE(pipeline.diagnostics()[0].braking);
    if (velocity!=0) EXPECT_TRUE(pipeline.diagnostics()[0].reference.time_ns.empty());
  }
};
TEST_F(Calibration, AllSourcesAcceptSinglePointAndUseLatestMeasuredPosition) {
  for (const auto source:{Source::Batch,Source::Ik,Source::AutoIk}) {
    pipeline.setSource(source,steady,wall);
    auto m=message({wall},{-.21});
    if (source!=Source::Batch) m.points[0].time_from_start.sec=0; // header is the IK clock
    ASSERT_TRUE(pipeline.submit(m,source,steady,error))<<error;
    feedback.position[0]+=.017;
    check(tick(),-.21);
    feedback.position[0]-=.033;
    check(tick(),-.21);
  }
}
TEST_F(Calibration, AbsoluteTimeStepSwitchingHasNoPlaybackDelayOrInterpolation) {
  ASSERT_TRUE(pipeline.submit(message({wall+40*ms,wall+80*ms,wall+120*ms},{.3,-.2,0}),Source::Batch,steady,error));
  check(tick(),0); check(tick(),.3); check(tick(),.3);
  check(tick(),-.2); check(tick(),-.2); check(tick(),0);
  ASSERT_TRUE(pipeline.timePastEnd(steady)); EXPECT_DOUBLE_EQ(*pipeline.timePastEnd(steady),0);
}
TEST_F(Calibration, TimeoutZerosVelocityWithoutBrakingOrPositionIntegrationAndFreshInputResumes) {
  ASSERT_TRUE(pipeline.submit(message({wall},{.4}),Source::Batch,steady,error));
  for (int i=0;i<4;++i) check(tick(),.4);
  feedback.position[0]=.37; check(tick(),0);
  ASSERT_TRUE(pipeline.submit(message({wall},{-.12}),Source::Batch,steady,error));
  check(tick(),-.12);
}
TEST_F(Calibration, StreamingUsesReceiptWatchdogEvenForFutureDatedPoint) {
  pipeline.setSource(Source::Ik,steady,wall);
  auto m=message({wall},{.3}); m.header.stamp.nanosec=200*ms;
  ASSERT_TRUE(pipeline.submit(m,Source::Ik,steady,error));
  for (int i=0;i<11;++i) check(tick(),0);
}
TEST_F(Calibration, StopAndSourceSwitchCancelVelocityAndDoNotReviveOldPlan) {
  ASSERT_TRUE(pipeline.submit(message({wall,wall+400*ms},{.4,.5}),Source::Batch,steady,error));
  check(tick(),.4); pipeline.stop(); check(tick(),0);
  EXPECT_FALSE(pipeline.submit(message({wall},{.4}),Source::Batch,steady,error));
  pipeline.setSource(Source::Ik,steady,wall); check(tick(),0);
  pipeline.setSource(Source::Batch,steady,wall); check(tick(),0);
}
TEST_F(Calibration, InvalidFeedbackCannotReviveOldVelocityAfterRecovery) {
  ASSERT_TRUE(pipeline.submit(message({wall,wall+400*ms},{.4,.5}),Source::Batch,steady,error));
  check(tick(),.4); feedback.position[0]=NaN;
  // Cache validity follows the configured 500 ms, not a hardcoded 50 ms.
  for (int i=0;i<25;++i) EXPECT_EQ(tick().command.name.size(),3u);
  const auto invalid=tick();
  EXPECT_EQ(invalid.command.name,(std::vector<std::string>{"Rarm1_Joint","Waist2_Joint"}));
  feedback.position[0]=.35; check(tick(),0);
}
TEST_F(Calibration, SchedulingDelayPreservesVelocityButClockJumpCancelsIt) {
  ASSERT_TRUE(pipeline.submit(message({wall,wall+400*ms},{.4,.5}),Source::Batch,steady,error));
  check(tick(),.4);
  wall+=100*ms; steady+=100*ms; pipeline.observe(feedback,steady);
  check(pipeline.process(wall,steady),.4);
  ASSERT_TRUE(pipeline.submit(message({wall},{.3}),Source::Batch,steady,error));
  check(tick(),.3);
  wall+=1000*ms; steady+=20*ms; pipeline.observe(feedback,steady);
  check(pipeline.process(wall,steady),0);
}
TEST_F(Calibration, MixedCalibrationAndPositionJointsUseSeparateExecutionPaths) {
  auto m=message({wall,wall+100*ms,wall+200*ms},{.25,.3,0});
  m.joint_names.push_back("Rarm1_Joint");
  for (auto& p:m.points) { p.positions.push_back(-.2); p.velocities.push_back(0); }
  ASSERT_TRUE(pipeline.submit(m,Source::Batch,steady,error))<<error;
  auto out=tick(); ASSERT_EQ(out.command.name.size(),3u);
  EXPECT_DOUBLE_EQ(out.command.position[0],feedback.position[0]);
  EXPECT_DOUBLE_EQ(out.command.velocity[0],.25); EXPECT_DOUBLE_EQ(out.acceleration.value[0],0);
  EXPECT_TRUE(pipeline.diagnostics()[0].reference.time_ns.empty());
  EXPECT_GE(pipeline.diagnostics()[1].reference.time_ns.size(),2u);
  EXPECT_FALSE(pipeline.diagnostics()[1].braking);
  EXPECT_GT(out.command.position[1],feedback.position[1]);
}
TEST_F(Calibration, PositionModeResumesFromFeedbackInsteadOfCalibrationCommandVelocity) {
  ASSERT_TRUE(pipeline.submit(message({wall},{2.0}),Source::Batch,steady,error)); check(tick(),2.0);
  feedback.position[0]=.4; feedback.velocity[0]=0;
  pipeline.observe(feedback,steady);
  auto m=message({wall,wall+100*ms},{0,0});
  for(auto& p:m.points) p.positions[0]=.4;
  ASSERT_TRUE(pipeline.submit(m,Source::Batch,steady,error))<<error;
  const auto out=tick(); EXPECT_NEAR(out.command.position[0],.4,1e-8);
  EXPECT_NEAR(out.command.velocity[0],0,1e-8);
  EXPECT_FALSE(pipeline.diagnostics()[0].reference.time_ns.empty());
}
TEST_F(Calibration, MissingVelocityHoldsPositionAndNonArmsDoNotCalibrate) {
  auto m=message({wall},{NaN});
  ASSERT_TRUE(pipeline.submit(m,Source::Batch,steady,error));
  auto held=tick();EXPECT_EQ(held.command.name.size(),3u);EXPECT_DOUBLE_EQ(held.command.velocity[0],0);
  m=message({wall},{0}); m.points[0].velocities.clear();
  ASSERT_TRUE(pipeline.submit(m,Source::Batch,steady,error));
  held=tick();EXPECT_EQ(held.command.name.size(),3u);EXPECT_DOUBLE_EQ(held.command.velocity[0],0);
  m=message({wall},{.2}); m.joint_names.push_back("Waist2_Joint");
  m.points[0].positions.push_back(NaN); m.points[0].velocities.push_back(.5);
  ASSERT_TRUE(pipeline.submit(m,Source::Batch,steady,error)); check(tick(),.2);
}
TEST_F(Calibration, MalformedCalibrationDoesNotOverwriteExistingPlan) {
  ASSERT_TRUE(pipeline.submit(message({wall,wall+300*ms},{.25,.1}),Source::Batch,steady,error));
  for (int mode=0;mode<3;++mode) {
    auto m=message({wall,wall+100*ms},{.7,.9});
    if(mode==0) m.points[0].velocities.push_back(0);
    if(mode==1) m.points[0].velocities[0]=std::numeric_limits<double>::infinity();
    if(mode==2) m.points[1].positions[0]=.5;
    EXPECT_FALSE(pipeline.submit(m,Source::Batch,steady,error))<<mode;
    check(tick(),.25);
  }
}
TEST_F(Calibration, ReplacementBatchSwitchesOnlyAtItsAbsoluteTimes) {
  ASSERT_TRUE(pipeline.submit(message({wall,wall+300*ms},{.25,.1}),Source::Batch,steady,error));
  check(tick(),.25);
  ASSERT_TRUE(pipeline.submit(message({wall+40*ms},{-.3}),Source::Batch,steady,error));
  check(tick(),0); check(tick(),-.3);
}
TEST_F(Calibration, WrongFsmSourceRejectedAndUnknownNanIgnored) {
  auto m=message({wall},{.2});
  EXPECT_FALSE(pipeline.submit(m,Source::Ik,steady,error));
  m.joint_names.push_back("unknown"); m.points[0].positions.push_back(NaN);
  m.points[0].velocities.push_back(std::numeric_limits<double>::infinity());
  ASSERT_TRUE(pipeline.submit(m,Source::Batch,steady,error)); check(tick(),.2);
}
TEST_F(Calibration, DecoderLegacyModeStillTreatsNanAsUncontrolled) {
  TimedTrajectoryBatch batch;
  EXPECT_FALSE(decodeTrajectoryBatch(message({wall},{.2}),100,batch,error));
  EXPECT_EQ(error,"no_controlled_joints"); EXPECT_TRUE(batch.calibration_names.empty());
  EXPECT_EQ(batch.uncontrolled_names,(std::vector<std::string>{"Larm1_Joint"}));
}
} // namespace
