#include "force_control/shared_trajectory.hpp"
#include <gtest/gtest.h>
#include <osqp.h>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
using namespace force_control;
constexpr TimeNs epoch=1792800000000000000LL;
constexpr TimeNs ms=1000000LL;
using Source=SharedTrajectory::Source;
TrajectoryConfig config() {
  TrajectoryConfig c;
  c.sample_time_mode="timestamp_buffered";
  c.prediction_period_sec=.02; c.prediction_horizon_sec=.04;
  c.preview_buffer_margin_sec=0;
  c.body_state_timeout_sec=.05;
  c.acceleration_mpc.time_limit_sec=.1;
  c.acceleration_mpc.max_iterations=5000;
  GroupConfig g; g.name="arm"; g.joints={"j1","j2"};
  g.type=GroupType::kAccelerationLimited; g.target_timeout_sec=.09;
  JointMpcConfig j; j.limits={6,60}; g.joint_configs={j,j};
  c.active_groups={g}; return c;
}
trajectory_msgs::msg::JointTrajectory message(TimeNs stamp,
    const std::vector<TimeNs>& times,const std::vector<double>& positions) {
  trajectory_msgs::msg::JointTrajectory m;
  m.header.stamp.sec=stamp/1000000000LL; m.header.stamp.nanosec=stamp%1000000000LL;
  m.joint_names={"j1","j2"};
  for (std::size_t i=0;i<times.size();++i) {
    trajectory_msgs::msg::JointTrajectoryPoint p;
    p.time_from_start.sec=times[i]/1000000000LL;
    p.time_from_start.nanosec=times[i]%1000000000LL;
    p.positions={positions[i],-positions[i]};m.points.push_back(p);
  }
  return m;
}
struct Fixture : testing::Test {
  SharedTrajectory pipeline{config(),.08};
  TimeNs wall=epoch,steady=1000000000LL;
  std::string error;
  sensor_msgs::msg::JointState feedback;
  void SetUp() override {
    feedback.name={"j1","j2"}; feedback.position={0,0}; feedback.velocity={0,0};
    pipeline.setSource(Source::Batch,steady);
    pipeline.observe(feedback,steady);
    pipeline.process(wall,steady);
  }
  auto batch(double q=.2) { return message(wall,{wall,wall+100*ms,wall+200*ms},{q,q+.1,q}); }
  auto ik(double q) { return message(wall,{123*ms},{q}); } // duration is deliberately unrelated
  auto tick() {
    steady+=20*ms;wall+=20*ms;
    pipeline.observe(feedback,steady);
    return pipeline.process(wall,steady);
  }
  void start() { ASSERT_TRUE(pipeline.submit(batch(),Source::Batch,steady,error))<<error; }
};

TEST_F(Fixture, ResetDiscardsFutureAndRequiresFeedbackSeedAndFreshTarget) {
  start(); tick();
  pipeline.reset();
  EXPECT_EQ(pipeline.source(), Source::None);
  EXPECT_FALSE(pipeline.submit(batch(), Source::Batch, steady, error));
  feedback.position = {.06, -.06};
  for (int i = 0; i < 8; ++i) {
    auto out = tick();
    ASSERT_EQ(out.command.position.size(), 2u);
    EXPECT_DOUBLE_EQ(out.command.position[0], .06);
    EXPECT_DOUBLE_EQ(out.command.velocity[0], 0);
    EXPECT_DOUBLE_EQ(out.acceleration.value[0], 0);
  }
  pipeline.setSource(Source::Batch, steady, wall);
  EXPECT_TRUE(pipeline.submit(message(wall, {wall+20*ms, wall+220*ms}, {.07, .07}),
      Source::Batch, steady, error)) << error;
  TrajectoryProcessor::Output out;
  for (int i = 0; i < 8; ++i) out = tick();
  EXPECT_GT(out.command.position[0], .06);
}
TEST_F(Fixture, AbsoluteTimeAndCompletePredictionGrid) {
  start();auto out=tick(); ASSERT_EQ(out.command.name.size(),2u);
  const auto& d=pipeline.diagnostics()[0];
  EXPECT_EQ(d.reference.time_ns,(std::vector<TimeNs>{epoch-60*ms,epoch-40*ms,epoch-20*ms}));
  EXPECT_EQ(d.frozen_ns,epoch-40*ms); EXPECT_FALSE(d.braking);
  ReferenceSample s; ASSERT_TRUE(pipeline.sample("j1",epoch,s)); EXPECT_NEAR(s.q,.2,1e-12);
}

// Late scheduling must not replace an issued trajectory with measured q/v.
// Keep feedback fresh independently so this only exercises the execution clock.
TEST_F(Fixture, LateControlTickPreservesCommandStateAndCurve) {
  ASSERT_TRUE(pipeline.submit(batch(.8),Source::Batch,steady,error))<<error;
  auto before=tick();
  ASSERT_GT(before.command.velocity[0],0);
  const auto phase=pipeline.diagnostics()[0].playback_ns;
  feedback.position={-.3,.3};
  steady+=20*ms;wall+=20*ms;pipeline.observe(feedback,steady);
  steady+=20*ms;wall+=20*ms;pipeline.observe(feedback,steady);
  steady+=5*ms;wall+=5*ms;
  const auto after=pipeline.process(wall,steady);
  ASSERT_EQ(after.command.name.size(),2u);
  EXPECT_EQ(pipeline.diagnostics()[0].playback_ns,phase+45*ms);
  EXPECT_FALSE(pipeline.diagnostics()[0].reference.time_ns.empty());
  for(std::size_t i=0;i<2;++i) {
    EXPECT_NEAR(after.command.velocity[i],before.command.velocity[i]+
                after.acceleration.value[i]*.045,1e-10);
    EXPECT_NEAR(after.command.position[i],before.command.position[i]+
                before.command.velocity[i]*.045+after.acceleration.value[i]*.5*.045*.045,1e-10);
    EXPECT_NE(after.command.position[i],feedback.position[i]);
  }
}

TEST_F(Fixture, AccumulatedSchedulingDelayDoesNotResetPlaybackOrCommand) {
  ASSERT_TRUE(pipeline.submit(batch(.8),Source::Batch,steady,error))<<error;
  auto before=tick();
  const auto phase=pipeline.diagnostics()[0].playback_ns;
  feedback.position={-.3,.3};
  for(int i=1;i<=110;++i) {
    steady+=20200000;wall+=20200000;
    pipeline.observe(feedback,steady);
    const auto after=pipeline.process(wall,steady);
    ASSERT_EQ(after.command.name.size(),2u);
    EXPECT_EQ(pipeline.diagnostics()[0].playback_ns,phase+i*20200000LL);
    for(std::size_t j=0;j<2;++j) {
      EXPECT_NE(after.command.position[j],feedback.position[j]);
      // Natural exhaustion can hold the last q and zero v; it must not move q
      // back to feedback even after the delayed calls have accumulated >dt.
      EXPECT_LE(std::abs(after.command.position[j]-before.command.position[j]),
                6*.0202+1e-8);
    }
    before=after;
  }
}

TrajectoryConfig groupDelayConfig(std::optional<double> delay=.065) {
  auto c=config();c.prediction_horizon_sec=.06;
  auto arm=c.active_groups.front();arm.joints={"j2"};arm.joint_configs.resize(1);
  auto& waist=c.active_groups.front();waist.name="waist1";waist.joints={"j1"};
  waist.joint_configs.resize(1);waist.joint_configs[0].limits={.05,.10};
  waist.playback_delay_sec=delay;c.active_groups.push_back(arm);
  return c;
}
TEST(SharedGroupDelay, MpcCubicMotionPreservesIntegrationAndUnmodifiedArmClock) {
  std::vector<double> arm_q,arm_v;
  for(auto delay:{std::optional<double>(.065),std::optional<double>(.095),std::optional<double>()}) {
    SharedTrajectory p(groupDelayConfig(delay),.095);
    sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={0,0};fb.velocity={0,0};
    TimeNs wall=epoch,steady=1000*ms;std::string error;
    p.observe(fb,steady);p.setSource(Source::Batch,steady,wall);
    auto m=message(wall,{wall+100*ms,wall+200*ms,wall+300*ms},{.002,.006,.010});
    ASSERT_TRUE(p.submit(m,Source::Batch,steady,error))<<error;
    const auto offset=static_cast<TimeNs>(std::llround(delay.value_or(.095)*1e9));
    ReferenceSample anchor;
    ASSERT_TRUE(p.sample("j1",epoch-offset,anchor));
    EXPECT_DOUBLE_EQ(anchor.q,0);EXPECT_DOUBLE_EQ(anchor.v,0);
    double q=0,v=0;bool moved=false;
    for(int i=0;i<30;++i,wall+=20*ms,steady+=20*ms) {
      p.observe(fb,steady);auto out=p.process(wall,steady);
      ASSERT_EQ(out.command.name,(std::vector<std::string>{"j1","j2"}));
      const auto& d=p.diagnostics();ASSERT_EQ(d.size(),2u);
      EXPECT_FALSE(d[0].braking);EXPECT_FALSE(d[1].braking);
      const bool holding=wall-offset>=epoch+300*ms;
      if (!holding) EXPECT_EQ(d[0].reference.time_ns,(std::vector<TimeNs>{wall-offset,wall-offset+20*ms,
          wall-offset+40*ms,wall-offset+60*ms}));
      EXPECT_EQ(d[1].playback_ns,wall-95*ms);
      EXPECT_EQ(d[0].state.time_ns,wall-offset+20*ms);
      EXPECT_EQ(d[0].frozen_ns,d[0].state.time_ns);
      EXPECT_EQ(out.reference.position,out.command.position);
      EXPECT_EQ(out.reference.velocity,out.command.velocity);
      EXPECT_EQ(out.reference.acceleration,out.acceleration.value);
      const double a=out.acceleration.value[0];
      EXPECT_LE(std::abs(a),.10+1e-6);EXPECT_LE(std::abs(out.command.velocity[0]),.05+1e-6);
      if (holding) {
        EXPECT_DOUBLE_EQ(out.command.position[0],q);
        EXPECT_DOUBLE_EQ(out.command.velocity[0],0);EXPECT_DOUBLE_EQ(a,0);
      } else {
        EXPECT_NEAR(out.command.position[0],q+v*.02+.5*a*.02*.02,1e-8);
        EXPECT_NEAR(out.command.velocity[0],v+a*.02,1e-8);
      }
      q=out.command.position[0];v=out.command.velocity[0];moved|=std::abs(v)>1e-5;
      if(delay==std::optional<double>(.065)) {
        arm_q.push_back(out.command.position[1]);arm_v.push_back(out.command.velocity[1]);
      } else {
        EXPECT_DOUBLE_EQ(out.command.position[1],arm_q[i]);
        EXPECT_DOUBLE_EQ(out.command.velocity[1],arm_v[i]);
      }
    }
    EXPECT_TRUE(moved);EXPECT_GT(q,.001);
  }
}
TEST(SharedGroupDelay, StreamingAndSourceSwitchKeepIndependentCommittedPrefix) {
  SharedTrajectory p(groupDelayConfig(),.095);
  sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={0,0};fb.velocity={0,0};
  TimeNs wall=epoch,steady=1000*ms;std::string error;
  p.observe(fb,steady);p.setSource(Source::Ik,steady,wall);auto previous=p.process(wall,steady);
  for(int i=1;i<=20;++i) {
    wall+=20*ms;steady+=20*ms;p.observe(fb,steady);
    ASSERT_TRUE(p.submit(message(wall,{0},{i*.0004}),Source::Ik,steady,error))<<error;
    auto out=p.process(wall,steady);
    if(i>=2) {
      const auto& d=p.diagnostics()[0];EXPECT_FALSE(d.braking);
      ASSERT_EQ(d.reference.time_ns.size(),4u);EXPECT_EQ(d.reference.time_ns.front(),wall-65*ms);
    }
    EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+out.acceleration.value[0]*.02,1e-8);
    previous=out;
  }
  const auto frozen=p.diagnostics()[0].frozen_ns;
  ReferenceSample before,after;ASSERT_TRUE(p.sample("j1",frozen,before));
  p.setSource(Source::Batch,steady+5*ms,wall+5*ms);
  ASSERT_TRUE(p.submit(message(wall,{wall+40*ms,wall+120*ms},{.009,.012}),Source::Batch,steady+5*ms,error))<<error;
  ASSERT_TRUE(p.sample("j1",frozen,after));
  EXPECT_DOUBLE_EQ(before.q,after.q);EXPECT_DOUBLE_EQ(before.v,after.v);
  auto cached=p.process(wall+5*ms,steady+5*ms);
  EXPECT_EQ(cached.command.position,previous.command.position);
  EXPECT_EQ(cached.command.velocity,previous.command.velocity);
  wall+=20*ms;steady+=20*ms;p.observe(fb,steady);auto out=p.process(wall,steady);
  EXPECT_EQ(out.reference.epoch,previous.reference.epoch);
  EXPECT_EQ(out.reference.sequence,previous.reference.sequence+1);
  EXPECT_NEAR(out.command.position[0],previous.command.position[0]+previous.command.velocity[0]*.02+
      .5*out.acceleration.value[0]*.02*.02,1e-8);
  EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+out.acceleration.value[0]*.02,1e-8);
  p.stop();
  for(int i=0;i<30;++i) {
    previous=out;wall+=20*ms;steady+=20*ms;p.observe(fb,steady);out=p.process(wall,steady);
    EXPECT_LE(std::abs(out.acceleration.value[0]),.10+1e-8);
    EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+out.acceleration.value[0]*.02,1e-8);
  }
  EXPECT_NEAR(out.command.velocity[0],0,1e-12);
}
TEST(SharedGroupDelay, CompletionAndClockRecoveryUseTheJointDelay) {
  SharedTrajectory p(groupDelayConfig(),.095);
  sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={0,0};fb.velocity={0,0};
  TimeNs wall=epoch,steady=1000*ms;std::string error;
  p.observe(fb,steady);p.setSource(Source::Batch,steady,wall);
  auto m=message(wall,{wall+100*ms,wall+200*ms},{.002,.004});
  m.joint_names.resize(1);for(auto& point:m.points) point.positions.resize(1);
  ASSERT_TRUE(p.submit(m,Source::Batch,steady,error))<<error;
  for(int i=0;i<=14;++i) {
    p.observe(fb,steady);p.process(wall,steady);
    if(i==13 || i==14) {
      ASSERT_TRUE(p.timePastEnd(steady));
      EXPECT_NEAR(*p.timePastEnd(steady),i==13?-.005:.015,1e-12);
    }
    wall+=20*ms;steady+=20*ms;
  }
  wall+=1000*ms;fb.position[0]=.15;p.observe(fb,steady);
  auto out=p.process(wall,steady);
  EXPECT_DOUBLE_EQ(out.command.position[0],.15);EXPECT_DOUBLE_EQ(out.command.velocity[0],0);
  EXPECT_EQ(p.diagnostics()[0].state.time_ns,wall-45*ms);
  EXPECT_FALSE(p.timePastEnd(steady));
}
TEST(SharedGroupDelay, ValidatesExplicitGroupDelayAndNonSharedExecutor) {
  for(double delay:{-.001,static_cast<double>(NAN),31.}) {
    EXPECT_THROW((SharedTrajectory(groupDelayConfig(delay),.095)),std::invalid_argument);
  }
  auto c=groupDelayConfig();c.preview_buffer_margin_sec=.01;
  EXPECT_NO_THROW((SharedTrajectory(c,.095)));
  c=groupDelayConfig();c.connect_time_theshold=.05;
  EXPECT_NO_THROW((SharedTrajectory(c,.095)));
  auto clock=std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
  EXPECT_THROW(TrajectoryProcessor(groupDelayConfig(),clock,rclcpp::get_logger("group_delay_requires_shared")),
               std::invalid_argument);
}
TEST_F(Fixture, SwitchBothWaysPreservesPrefixEpochAndIntegratedState) {
  start(); auto previous=tick();
  const auto frozen=pipeline.playbackTime();
  ReferenceSample before; ASSERT_TRUE(pipeline.sample("j1",frozen,before));
  pipeline.setSource(Source::Ik,steady);
  EXPECT_FALSE(pipeline.submit(batch(),Source::Batch,steady,error));
  ASSERT_TRUE(pipeline.submit(ik(.1),Source::Ik,steady,error));
  auto next=tick();
  ASSERT_TRUE(pipeline.submit(ik(.11),Source::Ik,steady,error));
  ReferenceSample after; ASSERT_TRUE(pipeline.sample("j1",frozen,after));
  EXPECT_DOUBLE_EQ(before.q,after.q); EXPECT_DOUBLE_EQ(before.v,after.v);
  auto check=[&](const TrajectoryProcessor::Output& a,const TrajectoryProcessor::Output& b) {
    ASSERT_EQ(b.command.name.size(),2u);
    EXPECT_EQ(a.reference.epoch,b.reference.epoch);
    EXPECT_EQ(a.reference.sequence+1,b.reference.sequence);
    EXPECT_NEAR(b.command.velocity[0],a.command.velocity[0]+b.acceleration.value[0]*.02,1e-8);
    EXPECT_NEAR(b.command.position[0],a.command.position[0]+a.command.velocity[0]*.02+
                .5*b.acceleration.value[0]*.02*.02,1e-8);
  };
  check(previous,next); previous=next; next=tick(); check(previous,next);
  EXPECT_FALSE(pipeline.diagnostics()[0].braking);
  pipeline.setSource(Source::Batch,steady);
  ASSERT_TRUE(pipeline.submit(batch(.15),Source::Batch,steady,error))<<error;
  previous=next;next=tick();check(previous,next);
  EXPECT_FALSE(pipeline.diagnostics()[0].braking);
}
TEST_F(Fixture, StreamingTailHasSecantVelocityAndNoInventedFuture) {
  pipeline.setSource(Source::Ik,steady);
  ASSERT_TRUE(pipeline.submit(ik(.1),Source::Ik,steady,error)); tick();
  ASSERT_TRUE(pipeline.submit(ik(.12),Source::Ik,steady,error));
  ReferenceSample sample;
  ASSERT_TRUE(pipeline.sample("j1",wall,sample));
  EXPECT_DOUBLE_EQ(sample.q,.12); EXPECT_NEAR(sample.v,1.,1e-9);
  EXPECT_FALSE(pipeline.sample("j1",wall+1,sample));
}
TEST_F(Fixture, TimestampThresholdIsStrictAndOldPointsAreNotShifted) {
  start();tick();const auto b=pipeline.playbackTime();
  auto close=message(wall+1,{b+20*ms},{.8});
  EXPECT_FALSE(pipeline.submit(close,Source::Batch,steady,error));
  ReferenceSample old;ASSERT_TRUE(pipeline.sample("j1",epoch,old));EXPECT_NEAR(old.q,.2,1e-12);
  auto valid=message(wall+2,{b+20*ms+1},{.4});
  ASSERT_TRUE(pipeline.submit(valid,Source::Batch,steady,error));
  ReferenceSample target;ASSERT_TRUE(pipeline.sample("j1",b+20*ms+1,target));EXPECT_NEAR(target.q,.4,1e-9);
}
TEST_F(Fixture, NoInputAfterSwitchHoldsInsteadOfExecutingOldLongBatch) {
  start();tick();pipeline.setSource(Source::Ik,steady);
  for (int i=0;i<6;++i) tick();
  ASSERT_FALSE(pipeline.diagnostics().empty()); EXPECT_FALSE(pipeline.diagnostics()[0].braking);
  EXPECT_DOUBLE_EQ(pipeline.diagnostics()[0].state.v,0);
}
TEST_F(Fixture, RapidSwitchBackDoesNotReviveOldSession) {
  start();tick();pipeline.setSource(Source::Ik,steady);tick();pipeline.setSource(Source::Batch,steady);
  for (int i=0;i<6;++i) tick();
  EXPECT_FALSE(pipeline.diagnostics()[0].braking);
  EXPECT_DOUBLE_EQ(pipeline.diagnostics()[0].state.v,0);
}
TEST_F(Fixture, NanAndUnknownColumnsDoNotBlockValidJoint) {
  auto m=batch(); m.joint_names.push_back("unknown");
  for (auto& p:m.points) { p.positions[1]=std::numeric_limits<double>::quiet_NaN();p.positions.push_back(std::numeric_limits<double>::infinity()); }
  ASSERT_TRUE(pipeline.submit(m,Source::Batch,steady,error));
  auto out=tick(); ASSERT_EQ(out.command.name,(std::vector<std::string>{"j1","j2"}));
  EXPECT_DOUBLE_EQ(out.command.position[1],0);EXPECT_DOUBLE_EQ(out.command.velocity[1],0);
  EXPECT_TRUE(std::isfinite(out.command.position[0])); EXPECT_TRUE(out.reference.partial_targets);
}
TEST_F(Fixture, AllNanRetainsValidWindowWithoutChangingIssuedFrame) {
  start(); auto issued=tick(); auto m=batch();
  for(auto& p:m.points) for(auto& q:p.positions) q=std::numeric_limits<double>::quiet_NaN();
  ASSERT_TRUE(pipeline.submit(m,Source::Batch,steady,error));
  auto cached=pipeline.process(wall,steady+1);
  EXPECT_EQ(cached.command.position,issued.command.position);
  const auto next=tick();EXPECT_EQ(next.command.name,issued.command.name);
  for (double q:next.command.position) EXPECT_TRUE(std::isfinite(q));
}
TEST_F(Fixture, InfRejectsAtomically) {
  start();tick();auto m=batch(.8);m.points.back().positions[1]=std::numeric_limits<double>::infinity();
  EXPECT_FALSE(pipeline.submit(m,Source::Batch,steady,error));
  ReferenceSample s; ASSERT_TRUE(pipeline.sample("j1",epoch,s));EXPECT_NEAR(s.q,.2,1e-12);
}
TEST_F(Fixture, StopCannotBeOverwrittenUntilSourceChanges) {
  start();tick();pipeline.stop();EXPECT_FALSE(pipeline.submit(batch(),Source::Batch,steady,error));
  tick();EXPECT_TRUE(pipeline.diagnostics()[0].braking);
}

TEST_F(Fixture, BrakeEventsCaptureActualStopAndIgnoreCoalescedPublication) {
  start();
  const auto before=tick();
  EXPECT_TRUE(pipeline.brakeFrame().joints.empty());
  pipeline.stop();
  const auto after=tick();
  const auto frame=pipeline.brakeFrame();
  ASSERT_EQ(frame.joints.size(),2u);
  EXPECT_EQ(frame.context.ros_ns,wall);
  EXPECT_EQ(frame.context.steady_ns,steady);
  const auto& d=frame.joints.front();
  EXPECT_EQ(d.reason,BrakeReason::kExplicitStop);
  EXPECT_FALSE(d.solve_attempted);
  EXPECT_FALSE(d.solver.solve_called);
  EXPECT_EQ(d.solver.status_val,-1);
  EXPECT_EQ(d.brake_status,AccelerationMpcStatus::kBraking);
  EXPECT_TRUE(d.command_valid);
  EXPECT_GT(d.trigger_steady_ns,0);
  EXPECT_DOUBLE_EQ(d.before.q,before.command.position[0]);
  EXPECT_DOUBLE_EQ(d.before.v,before.command.velocity[0]);
  EXPECT_DOUBLE_EQ(d.after.q,after.command.position[0]);
  EXPECT_DOUBLE_EQ(d.after.v,after.command.velocity[0]);
  const double dt=d.first_period_ns*1e-9;
  EXPECT_NEAR(d.after.q,d.before.q+d.before.v*dt+.5*d.acceleration*dt*dt,1e-12);
  BrakeLogTracker tracker;
  EXPECT_EQ(tracker.observe(frame).size(),2u);
  pipeline.process(wall,steady+1);
  EXPECT_EQ(pipeline.brakeFrame().context.sequence,frame.context.sequence);
  EXPECT_TRUE(tracker.observe(pipeline.brakeFrame()).empty());
  pipeline.reset();
  EXPECT_TRUE(pipeline.brakeFrame().joints.empty());
  EXPECT_EQ(pipeline.brakeFrame().context.sequence,0u);
}

TEST_F(Fixture, NaturalReferenceExhaustionNeverCreatesBrakeEvents) {
  start();
  for (int i=0;i<50;++i) {
    tick();
    EXPECT_TRUE(pipeline.brakeFrame().joints.empty())<<i;
  }
}

TEST(SharedBrakeDiagnostics, SolverFailureSurvivesReplacementByBrakeResult) {
  auto c=config();c.acceleration_mpc.max_iterations=1;
  SharedTrajectory p(c,.08);
  sensor_msgs::msg::JointState fb;
  fb.name={"j1","j2"};fb.position={0,0};fb.velocity={0,0};
  TimeNs wall=epoch,steady=1000*ms;std::string error;
  p.observe(fb,steady);p.setSource(Source::Batch,steady,wall);p.process(wall,steady);
  ASSERT_TRUE(p.submit(message(wall,{wall,wall+100*ms,wall+200*ms},{.8,.9,.8}),
                       Source::Batch,steady,error))<<error;
  bool observed=false;
  for (int i=0;i<15 && !observed;++i) {
    wall+=20*ms;steady+=20*ms;p.observe(fb,steady);p.process(wall,steady);
    for (const auto& d:p.brakeFrame().joints) {
      observed=true;
      EXPECT_EQ(d.reason,BrakeReason::kSolverFailure);
      EXPECT_TRUE(d.solve_attempted);
      EXPECT_TRUE(d.solver.solve_called);
      EXPECT_STREQ(d.solver.failure_reason,"osqp_status_not_solved");
      EXPECT_EQ(d.solver.status_val,7);  // OSQP_MAX_ITER_REACHED, not brake status.
      EXPECT_EQ(d.solver.iterations,1);
      EXPECT_EQ(d.solve_status,AccelerationMpcStatus::kSolverFailure);
      EXPECT_EQ(d.brake_status,AccelerationMpcStatus::kBraking);
      EXPECT_TRUE(d.command_valid);
      EXPECT_GE(d.solver.solve_wall_time_sec,0);
      EXPECT_STREQ(d.brake_failure_reason,"none");
    }
  }
  EXPECT_TRUE(observed);
}

namespace {
// Synthetic frames exercise log accounting without relying on scheduler timing.
BrakeFrame brakeFrameForLog(std::uint64_t sequence, TimeNs steady) {
  BrakeFrame frame;
  frame.context={1,sequence,epoch+steady,steady,"TELEOP",1};
  BrakeDiagnostic d;
  d.joint="j1";d.reason=BrakeReason::kSolverFailure;
  d.solve_attempted=true;d.solver.solve_called=true;
  d.solver.failure_reason="osqp_status_not_solved";d.solver.status_val=8;
  d.brake_status=AccelerationMpcStatus::kBraking;d.command_valid=true;
  frame.joints.push_back(d);
  return frame;
}
}

TEST(BrakeLogTracker, CountsActualFramesAndReportsEachAxisAndCauseIndependently) {
  BrakeLogTracker tracker;
  auto frame=brakeFrameForLog(1,1000*ms);
  auto events=tracker.observe(frame);
  ASSERT_EQ(events.size(),1u);
  EXPECT_STREQ(events[0].event,"begin");EXPECT_EQ(events[0].total_count,1u);
  EXPECT_TRUE(tracker.observe(frame).empty());
  for (std::uint64_t i=2;i<=50;++i) {
    frame.context.sequence=i;frame.context.steady_ns=1000*ms+(i-1)*20*ms;
    EXPECT_TRUE(tracker.observe(frame).empty());
  }
  frame.context.sequence=51;frame.context.steady_ns=2000*ms;
  events=tracker.observe(frame);ASSERT_EQ(events.size(),1u);
  EXPECT_STREQ(events[0].event,"ongoing");
  EXPECT_EQ(events[0].total_count,51u);EXPECT_EQ(events[0].since_last_log,50u);
  ++frame.context.sequence;frame.context.steady_ns+=20*ms;
  frame.joints.front().solver.status_val=7;
  auto other=frame.joints.front();other.joint="j2";frame.joints.push_back(other);
  events=tracker.observe(frame);ASSERT_EQ(events.size(),2u);
  EXPECT_STREQ(events[0].event,"reason_changed");
  EXPECT_STREQ(events[1].event,"begin");
  ++frame.context.sequence;frame.joints.clear();
  events=tracker.observe(frame);ASSERT_EQ(events.size(),2u);
  for (const auto& event:events) {
    EXPECT_STREQ(event.event,"end");
    EXPECT_STREQ(event.end_reason,"no_brake_this_frame");
  }
  EXPECT_FALSE(tracker.hasActiveEpisodes());
}

TEST(BrakeLogTracker, ContextChangesAndSkippedProcessClosePreviousEpisodes) {
  BrakeLogTracker tracker;
  auto frame=brakeFrameForLog(1,1000*ms);
  ASSERT_EQ(tracker.observe(frame).size(),1u);
  ++frame.context.epoch;frame.context.sequence=1;
  auto events=tracker.observe(frame);ASSERT_EQ(events.size(),2u);
  EXPECT_STREQ(events[0].end_reason,"context_changed");
  EXPECT_EQ(events[0].brake_context.epoch,1u);
  EXPECT_STREQ(events[1].event,"begin");
  EXPECT_EQ(events[1].total_count,1u);
  events=tracker.finish(epoch+40*ms,1020*ms,"process_skipped");
  ASSERT_EQ(events.size(),1u);
  EXPECT_STREQ(events[0].end_reason,"process_skipped");
  EXPECT_EQ(events[0].context.ros_ns,epoch+40*ms);
  EXPECT_EQ(events[0].brake_context.ros_ns,frame.context.ros_ns);
  EXPECT_TRUE(tracker.observe(frame).empty());
}

TEST(BrakeLogTracker, FormattedSnapshotRetainsOriginAndUnavailableSentinels) {
  BrakeLogTracker tracker;
  auto frame=brakeFrameForLog(1,1000*ms);
  auto events=tracker.observe(frame);ASSERT_EQ(events.size(),1u);
  const auto line=formatBrakeLogEvent(events.front());
  EXPECT_NE(line.find("[shared_brake] event=begin joint=j1 reason=solver_failure"),std::string::npos);
  EXPECT_NE(line.find("osqp_status=8 osqp_status_name=OSQP_TIME_LIMIT_REACHED"),std::string::npos);
  EXPECT_NE(line.find("setup_ms=-1"),std::string::npos);
  EXPECT_NE(line.find("command_valid=1"),std::string::npos);
  EXPECT_NE(line.find("frame_ros_ns="+std::to_string(frame.context.ros_ns)),std::string::npos);
}
TEST_F(Fixture, NanFeedbackExpiresFromLastValidSampleAndRecoveryHoldsMeasuredPose) {
  start();tick();feedback.position[1]=std::numeric_limits<double>::quiet_NaN();
  auto out=tick();EXPECT_EQ(out.command.name.size(),2u);
  out=tick();EXPECT_EQ(out.command.name.size(),2u);
  out=tick();EXPECT_EQ(out.command.name,(std::vector<std::string>{"j1"}));
  feedback.position[1]=.37;out=tick();ASSERT_EQ(out.command.name.size(),2u);
  EXPECT_DOUBLE_EQ(out.command.position[1],.37);EXPECT_DOUBLE_EQ(out.command.velocity[1],0);
  EXPECT_DOUBLE_EQ(out.acceleration.value[1],0);
  feedback.position[1]=.4;out=tick();EXPECT_DOUBLE_EQ(out.command.position[1],.37);
}
TEST_F(Fixture, StreamingShortensWindowThenBrakesAndHolds) {
  pipeline.setSource(Source::Ik,steady);
  ASSERT_TRUE(pipeline.submit(ik(.1),Source::Ik,steady,error));tick();
  ASSERT_TRUE(pipeline.submit(ik(.11),Source::Ik,steady,error));
  bool short_window=false,braked=false,held=false;
  auto previous=pipeline.process(wall,steady);
  for (int i=0;i<6;++i) {
    const auto out=tick();const auto& d=pipeline.diagnostics()[0];
    short_window=short_window || (!d.braking && d.reference.time_ns.size()==2);
    if (d.braking) {
      EXPECT_TRUE(short_window);
      EXPECT_TRUE(d.reference.time_ns.empty());
      const auto& brakes=pipeline.brakeFrame().joints;
      ASSERT_FALSE(brakes.empty());
      EXPECT_EQ(brakes.front().joint,"j1");
      EXPECT_EQ(brakes.front().reason,BrakeReason::kStreamReferenceShortage);
      const double a=out.acceleration.value[0];
      constexpr double dt=.02;
      EXPECT_LT(a,0.);
      EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+a*dt,1e-12);
      EXPECT_NEAR(out.command.position[0],
                  previous.command.position[0]+previous.command.velocity[0]*dt+.5*a*dt*dt,1e-12);
      braked=true;
    } else if (braked && d.reference.time_ns.empty()) {
      held=true;EXPECT_DOUBLE_EQ(out.command.position[0],previous.command.position[0]);
      EXPECT_DOUBLE_EQ(out.command.velocity[0],0);EXPECT_DOUBLE_EQ(out.acceleration.value[0],0);
    }
    EXPECT_GT(out.reference.sequence,previous.reference.sequence);
    EXPECT_EQ(out.reference.begin_ns,steady);previous=out;
  }
  EXPECT_TRUE(short_window);EXPECT_TRUE(braked);EXPECT_TRUE(held);
}
TEST_F(Fixture, OldPublicationFromPreviousSourceSessionIsRejected) {
  start();tick();
  pipeline.setSource(Source::Ik,steady,wall,wall);
  auto delayed=ik(.1); delayed.header.stamp.sec=(wall-10*ms)/1000000000LL;
  delayed.header.stamp.nanosec=(wall-10*ms)%1000000000LL;
  EXPECT_FALSE(pipeline.submit(delayed,Source::Ik,steady,error));
  EXPECT_EQ(error,"packet_predates_source_switch");
  ASSERT_TRUE(pipeline.submit(ik(.1),Source::Ik,steady,error));
}
TEST_F(Fixture, OneShotBatchBeforeFirstPublishIsNotLost) {
  SharedTrajectory fresh(config(),.08);
  fresh.observe(feedback,steady);
  fresh.setSource(Source::Batch,steady,wall);
  ASSERT_TRUE(fresh.submit(batch(),Source::Batch,steady,error))<<error;
  auto out=fresh.process(wall,steady);
  ASSERT_EQ(out.command.name.size(),2u);EXPECT_TRUE(std::isfinite(out.command.position[0]));
  EXPECT_FALSE(fresh.diagnostics()[0].braking);
}
TEST_F(Fixture, SourceSwitchWithinIssuedIntervalReturnsSameFrame) {
  start();auto issued=tick();
  pipeline.setSource(Source::Ik,steady+5*ms,wall+5*ms);
  auto current=pipeline.process(wall+5*ms,steady+5*ms);
  EXPECT_EQ(current.reference.sequence,issued.reference.sequence);
  EXPECT_EQ(current.command.position,issued.command.position);
  EXPECT_EQ(current.acceleration.value,issued.acceleration.value);
}
TEST_F(Fixture, KeepsFullFourPointGridWhenHorizonIsNotControlMultiple) {
  auto c=config();c.prediction_period_sec=.01;c.prediction_horizon_sec=.03;
  SharedTrajectory fresh(c,.08);
  fresh.observe(feedback,steady);fresh.setSource(Source::Batch,steady,wall);
  ASSERT_TRUE(fresh.submit(batch(),Source::Batch,steady,error));
  auto out=fresh.process(wall,steady);
  const auto& d=fresh.diagnostics()[0];
  EXPECT_EQ(d.reference.time_ns,(std::vector<TimeNs>{wall-80*ms,wall-70*ms,wall-60*ms,wall-50*ms}));
  EXPECT_EQ(d.state.time_ns,wall-60*ms);EXPECT_FALSE(d.braking);
}
TEST_F(Fixture, StartupHoldsCapturedPoseAndPublishesFiniteAccelerationFrame) {
  SharedTrajectory fresh(config(),.08);
  feedback.position={.4,-.6};feedback.velocity={.03,-.02};
  fresh.observe(feedback,steady);fresh.setSource(Source::Ik,steady,wall);
  auto out=fresh.process(wall,steady);
  EXPECT_EQ(out.command.position,feedback.position);
  EXPECT_EQ(out.command.velocity,(std::vector<double>{0,0}));
  EXPECT_EQ(out.acceleration.value,(std::vector<double>{0,0}));
  EXPECT_EQ(out.reference.position,out.command.position);
  EXPECT_EQ(out.reference.acceleration,out.acceleration.value);
  EXPECT_EQ(out.reference.end_ns-out.reference.begin_ns,20*ms);
  const auto anchor=out.command.position;
  for (int i=0;i<10;++i) {
    feedback.position={.5,-.7};steady+=20*ms;wall+=20*ms;
    fresh.observe(feedback,steady);out=fresh.process(wall,steady);
    EXPECT_EQ(out.command.position,anchor);
    EXPECT_EQ(out.command.velocity,(std::vector<double>{0,0}));
    EXPECT_FALSE(fresh.diagnostics()[0].braking);
  }
}
TEST_F(Fixture, StartupWaitsForValidFeedbackAndHoldsWithoutActiveSource) {
  SharedTrajectory fresh(config(),.08);
  fresh.setSource(Source::Ik,steady,wall);
  EXPECT_TRUE(fresh.process(wall,steady).command.name.empty());
  feedback.position={.3,std::numeric_limits<double>::quiet_NaN()};
  steady+=20*ms;wall+=20*ms;fresh.observe(feedback,steady);
  auto out=fresh.process(wall,steady);
  EXPECT_EQ(out.command.name,(std::vector<std::string>{"j1"}));
  EXPECT_EQ(out.command.position,(std::vector<double>{.3}));
  fresh.setSource(Source::None,steady,wall);
  steady+=20*ms;wall+=20*ms;fresh.observe(feedback,steady);
  out=fresh.process(wall,steady);
  EXPECT_EQ(out.command.position,(std::vector<double>{.3}));
  EXPECT_EQ(out.command.velocity,(std::vector<double>{0}));
}
TEST_F(Fixture, NanBeforeAnyTargetKeepsStartupHoldAcrossSourceSwitches) {
  auto m=batch();
  for(auto& p:m.points) for(auto& q:p.positions) q=std::numeric_limits<double>::quiet_NaN();
  ASSERT_TRUE(pipeline.submit(m,Source::Batch,steady,error));
  EXPECT_EQ(tick().command.position,(std::vector<double>{0,0}));
  pipeline.setSource(Source::Ik,steady,wall);
  EXPECT_EQ(tick().command.position,(std::vector<double>{0,0}));
  pipeline.setSource(Source::None,steady,wall);
  pipeline.setSource(Source::Batch,steady,wall);
  EXPECT_EQ(tick().command.position,(std::vector<double>{0,0}));
}
TEST_F(Fixture, StartupHoldSurvivesFirstBufferedIkAndSplicesFromLockedPose) {
  pipeline.setSource(Source::Ik,steady,wall);
  const auto held=tick();const auto frozen=pipeline.playbackTime();
  ASSERT_TRUE(pipeline.submit(ik(.1),Source::Ik,steady,error));
  auto buffered=tick();EXPECT_EQ(buffered.command.position,held.command.position);
  feedback.position={.5,.6};
  ASSERT_TRUE(pipeline.submit(ik(.11),Source::Ik,steady,error));
  ReferenceSample boundary;ASSERT_TRUE(pipeline.sample("j1",frozen,boundary));
  EXPECT_DOUBLE_EQ(boundary.q,held.command.position[0]);EXPECT_DOUBLE_EQ(boundary.v,0);
  auto tracked=tick();
  EXPECT_EQ(tracked.reference.epoch,held.reference.epoch);
  EXPECT_NEAR(tracked.command.position[0],buffered.command.position[0]+
      .5*tracked.acceleration.value[0]*.02*.02,1e-8);
  EXPECT_FALSE(pipeline.diagnostics()[0].braking);
}
TEST_F(Fixture, StartupDoesNotUseStaleFeedback) {
  SharedTrajectory fresh(config(),.08);
  fresh.observe(feedback,steady);steady+=600*ms;wall+=600*ms;
  fresh.setSource(Source::Ik,steady,wall);
  EXPECT_TRUE(fresh.process(wall,steady).command.name.empty());
}
TEST_F(Fixture, InvalidGripperFeedbackDoesNotRejectStreamingArmTargets) {
  auto c=config();GroupConfig gripper;gripper.name="gripper";
  gripper.type=GroupType::kPassthrough;gripper.joints={"Lgripper_Joint"};c.active_groups.push_back(gripper);
  SharedTrajectory fresh(c,.08);
  feedback.name.push_back("Lgripper_Joint");feedback.position.push_back(std::numeric_limits<double>::quiet_NaN());
  feedback.velocity.push_back(std::numeric_limits<double>::quiet_NaN());
  fresh.observe(feedback,steady);fresh.setSource(Source::Ik,steady,wall);fresh.process(wall,steady);
  auto input=ik(.1);input.joint_names.push_back("Lgripper_Joint");input.points[0].positions.push_back(.8);
  ASSERT_TRUE(fresh.submit(input,Source::Ik,steady,error))<<error;
  steady+=20*ms;wall+=20*ms;fresh.observe(feedback,steady);fresh.process(wall,steady);
  input.header.stamp.sec=wall/1000000000LL;input.header.stamp.nanosec=wall%1000000000LL;
  ASSERT_TRUE(fresh.submit(input,Source::Ik,steady,error))<<error;
  steady+=20*ms;wall+=20*ms;fresh.observe(feedback,steady);
  auto out=fresh.process(wall,steady);
  EXPECT_EQ(out.command.name,(std::vector<std::string>{"j1","j2"}));
  EXPECT_GT(out.command.position[0],0);EXPECT_FALSE(fresh.diagnostics()[0].braking);
}
TEST_F(Fixture, MissingGripperFeedbackDoesNotRejectBatchArmTargets) {
  auto c=config();GroupConfig gripper;gripper.name="gripper";
  gripper.type=GroupType::kPassthrough;gripper.joints={"Lgripper_Joint"};c.active_groups.push_back(gripper);
  SharedTrajectory fresh(c,.08);fresh.observe(feedback,steady);fresh.setSource(Source::Batch,steady,wall);
  auto input=batch();input.joint_names.push_back("Lgripper_Joint");
  for(auto& point:input.points) point.positions.push_back(.8);
  ASSERT_TRUE(fresh.submit(input,Source::Batch,steady,error))<<error;
  auto out=fresh.process(wall,steady);
  EXPECT_EQ(out.command.name,(std::vector<std::string>{"j1","j2"}));
  EXPECT_FALSE(fresh.diagnostics()[0].braking);
}
TEST_F(Fixture, PassthroughGripperDoesNotRequireVelocityFeedback) {
  auto c=config();GroupConfig gripper;gripper.name="gripper";
  gripper.type=GroupType::kPassthrough;gripper.joints={"Lgripper_Joint"};c.active_groups.push_back(gripper);
  SharedTrajectory fresh(c,.08);feedback.name.push_back("Lgripper_Joint");feedback.position.push_back(.25);
  feedback.velocity.push_back(std::numeric_limits<double>::quiet_NaN());
  fresh.observe(feedback,steady);fresh.setSource(Source::Batch,steady,wall);
  auto hold=fresh.process(wall,steady);ASSERT_EQ(hold.command.name.size(),3u);
  EXPECT_DOUBLE_EQ(hold.command.position.back(),.25);EXPECT_DOUBLE_EQ(hold.command.velocity.back(),0);
  auto input=batch();input.joint_names.push_back("Lgripper_Joint");
  for(auto& point:input.points) point.positions.push_back(.8);
  ASSERT_TRUE(fresh.submit(input,Source::Batch,steady,error))<<error;
  steady+=20*ms;wall+=20*ms;fresh.observe(feedback,steady);
  auto out=fresh.process(wall,steady);ASSERT_EQ(out.command.name.size(),3u);
  EXPECT_TRUE(std::isfinite(out.command.position.back()));EXPECT_GT(out.command.position.back(),.25);
}
TEST_F(Fixture, FailedFeedbackDoesNotRejectTargetsForHealthyJoints) {
  feedback.position[0]=NAN;
  tick();tick();tick(); // j1 exceeds 50 ms while j2 remains fresh.
  ASSERT_TRUE(pipeline.submit(batch(),Source::Batch,steady,error))<<error;
  const auto out=tick();EXPECT_EQ(out.command.name,(std::vector<std::string>{"j2"}));
  EXPECT_TRUE(std::isfinite(out.command.position[0]));
}
TEST_F(Fixture, NanArmTargetDoesNotRequireThatArmsFeedback) {
  feedback.position[1]=std::numeric_limits<double>::quiet_NaN();pipeline.observe(feedback,steady);
  auto input=batch();for(auto& point:input.points) point.positions[1]=std::numeric_limits<double>::quiet_NaN();
  ASSERT_TRUE(pipeline.submit(input,Source::Batch,steady,error))<<error;
  const auto out=tick();EXPECT_EQ(out.command.name,(std::vector<std::string>{"j1","j2"}));
  EXPECT_DOUBLE_EQ(out.command.position[1],0);
}
TEST(SharedTimelineConfig, AcceptsSignedDelayAndRejectsNonFiniteOrOutOfRangeValues) {
  for(double delay:{-30.,-1.,-.08,0.,.001,.04,.095,30.}) {
    EXPECT_NO_THROW((SharedTrajectory(config(),delay))) << delay;
  }
  for(double delay:{-30.001,30.001,std::numeric_limits<double>::quiet_NaN(),
                    std::numeric_limits<double>::infinity(),-std::numeric_limits<double>::infinity()}) {
    EXPECT_THROW((SharedTrajectory(config(),delay)),std::invalid_argument) << delay;
  }
}

TEST(SharedHold, StartsHoldingWithNoFsmSourceAndNoWindow) {
  SharedTrajectory p(config(),.08);
  sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={.2,.3};fb.velocity={.1,.2};
  p.observe(fb,1000*ms);
  auto out=p.process(epoch,1000*ms);
  EXPECT_EQ(out.command.position,fb.position);
  EXPECT_EQ(out.command.velocity,(std::vector<double>{0,0}));
  EXPECT_EQ(out.acceleration.value,(std::vector<double>{0,0}));
}

TEST(SharedHold, HealthyWaistGroupAcceptsOnlyWaist1TargetAndHoldsOthers) {
  auto c=config();c.active_groups.clear();
  for (const char* name:{"Waist1_Joint","Waist2_Joint","Waist3_Joint"}) {
    GroupConfig g;g.name=name;g.type=GroupType::kLinearPosition;g.joints={name};
    g.playback_delay_sec=0.;c.active_groups.push_back(g);
  }
  SharedTrajectory p(c,.08);
  sensor_msgs::msg::JointState fb;
  fb.name={"Waist1_Joint","Waist2_Joint","Waist3_Joint"};
  fb.position={.1,.2,.3};fb.velocity={0,0,0};
  p.observe(fb,1000*ms);p.setSource(Source::Batch,1000*ms,epoch);p.process(epoch,1000*ms);
  auto m=message(epoch,{epoch},{.25});m.joint_names={"Waist1_Joint"};m.points[0].positions={.25};
  std::string error;ASSERT_TRUE(p.submit(m,Source::Batch,1000*ms,error))<<error;
  p.observe(fb,1020*ms);auto out=p.process(epoch+20*ms,1020*ms);
  EXPECT_EQ(out.command.position,(std::vector<double>{.25,.2,.3}));
  EXPECT_EQ(out.command.velocity,(std::vector<double>{0,0,0}));
}

TEST(SharedHold, LinearHeadAxesTrackAndRecoverIndependently) {
  for (int active : {1, 2}) {
    SCOPED_TRACE(active);
    auto c = config();
    c.active_groups.clear();
    const std::vector<std::string> names = {"Head1_Joint", "Head2_Joint"};
    for (int i = 0; i < 2; ++i) {
      GroupConfig group;
      group.name = "head" + std::to_string(i + 1);
      group.joints = {names[i]};
      group.type = GroupType::kLinearPosition;
      c.active_groups.push_back(group);
    }
    SharedTrajectory pipeline(c, 0.0);
    sensor_msgs::msg::JointState feedback;
    feedback.name = names;
    feedback.position = {0., 0.};
    pipeline.observe(feedback, 0);
    pipeline.setSource(Source::Batch, 0, epoch);
    pipeline.process(epoch, 0);

    const auto& moving = names[active - 1];
    pipeline.setTargetPositionBounds(moving, {-.4, .4});
    auto command = message(epoch, {epoch + 100 * ms}, {.6});
    command.joint_names = {moving};
    command.points.front().positions = {.6};
    std::string error;
    ASSERT_TRUE(pipeline.submit(command, Source::Batch, 0, error)) << error;

    feedback.name = {moving};
    feedback.position = {0.};
    double previous = 0.;
    for (TimeNs now : {20 * ms, 40 * ms, 60 * ms}) {
      pipeline.observe(feedback, now);
      const auto out = pipeline.process(epoch + now, now);
      if (now <= 50 * ms) {
        ASSERT_EQ(out.command.name, names);
        EXPECT_DOUBLE_EQ(out.command.position[2 - active], 0.);
      } else {
        ASSERT_EQ(out.command.name, std::vector<std::string>{moving});
      }
      const auto index = out.command.name.size() == 1 ? 0 : active - 1;
      EXPECT_GT(out.command.position[index], previous);
      EXPECT_DOUBLE_EQ(out.command.velocity[index], 0.);
      EXPECT_DOUBLE_EQ(out.acceleration.value[index], 0.);
      previous = out.command.position[index];
    }
    feedback.name = names;
    feedback.position.assign(2, 0.);
    feedback.position[2 - active] = -.2;
    pipeline.observe(feedback, 80 * ms);
    const auto recovered = pipeline.process(epoch + 80 * ms, 80 * ms);
    ASSERT_EQ(recovered.command.name, names);
    EXPECT_DOUBLE_EQ(recovered.command.position[2 - active], -.2);
    EXPECT_DOUBLE_EQ(recovered.command.position[active - 1], .4);
  }
}

TEST_F(Fixture, MissingFeedbackExpiresAndRecoveryDoesNotResumeOldWindow) {
  start();tick();
  for (int i=0;i<3;++i) {
    steady+=20*ms;wall+=20*ms;
    const auto out=pipeline.process(wall,steady);
    if (i==2) EXPECT_TRUE(out.command.name.empty());
  }
  feedback.position={.31,-.27};
  auto out=tick();EXPECT_EQ(out.command.position,feedback.position);
  EXPECT_EQ(out.command.velocity,(std::vector<double>{0,0}));
  EXPECT_EQ(out.acceleration.value,(std::vector<double>{0,0}));
  feedback.position={.4,-.4};out=tick();
  EXPECT_EQ(out.command.position,(std::vector<double>{.31,-.27}));
  EXPECT_FALSE(pipeline.timePastEnd(steady));
}
TEST_F(Fixture, ModelIkStreamsOnHeaderTimeAndRejectsOtherSources) {
  pipeline.setSource(Source::ModelIk, steady, wall, wall);
  ASSERT_TRUE(pipeline.submit(ik(.1), Source::ModelIk, steady, error)) << error;
  tick();
  ASSERT_TRUE(pipeline.submit(ik(.11), Source::ModelIk, steady, error)) << error;
  EXPECT_FALSE(pipeline.submit(ik(.8), Source::Ik, steady, error));
  EXPECT_FALSE(pipeline.submit(ik(.8), Source::AutoIk, steady, error));
  EXPECT_FALSE(pipeline.submit(batch(.8), Source::Batch, steady, error));
  ReferenceSample before;
  ASSERT_TRUE(pipeline.sample("j1", wall, before));
  pipeline.setSource(Source::ModelIk, steady, wall, wall); // repeated MODEL heartbeat
  ReferenceSample after;
  ASSERT_TRUE(pipeline.sample("j1", wall, after));
  EXPECT_DOUBLE_EQ(before.q, after.q);
  auto out = tick();
  ASSERT_EQ(out.command.name.size(), 2u);
  EXPECT_GT(out.command.position[0], 0);
  EXPECT_FALSE(pipeline.timePastEnd(steady)); // stream is not a completed batch
}

TEST_F(Fixture, ModelIkExitAndReentryRejectOldPacketsAndPermitBatch) {
  pipeline.setSource(Source::ModelIk, steady, wall, wall);
  auto stale = ik(.5);
  ASSERT_TRUE(pipeline.submit(stale, Source::ModelIk, steady, error));
  tick();
  pipeline.setSource(Source::None, steady, wall, wall);
  tick();
  pipeline.setSource(Source::ModelIk, steady, wall, wall);
  EXPECT_FALSE(pipeline.submit(stale, Source::ModelIk, steady, error));
  EXPECT_EQ(error, "packet_predates_source_switch");
  pipeline.setSource(Source::Batch, steady, wall, wall);
  ASSERT_TRUE(pipeline.submit(batch(.03), Source::Batch, steady, error)) << error;
  EXPECT_FALSE(pipeline.submit(ik(.9), Source::ModelIk, steady, error));
}


TrajectoryProfiles profiles() {
  auto teleop=config();teleop.prediction_horizon_sec=.06;
  auto model=config();model.connect_time_theshold=.019;
  return {{teleop,.095},{model,.04}};
}
struct ProfileFixture : testing::Test {
  SharedTrajectory pipeline{profiles()};
  TimeNs wall=epoch,steady=1000*ms;
  sensor_msgs::msg::JointState feedback;
  std::string error;
  TrajectoryProcessor::Output out;
  void SetUp() override {
    feedback.name={"j1","j2"};feedback.position={0,0};feedback.velocity={0,0};
    pipeline.observe(feedback,steady);pipeline.setSource(Source::Ik,steady,wall);
    out=pipeline.process(wall,steady);
  }
  void stream(int count=20) {
    for(int i=1;i<=count;++i) {
      wall+=20*ms;steady+=20*ms;pipeline.observe(feedback,steady);
      ASSERT_TRUE(pipeline.submit(message(wall,{0},{i*.006}),Source::Ik,steady,error))<<error;
      out=pipeline.process(wall,steady);
    }
  }
  auto tick() {
    wall+=20*ms;steady+=20*ms;pipeline.observe(feedback,steady);
    out=pipeline.process(wall,steady);return out;
  }
};
TEST_F(ProfileFixture, DifferentDelaysKeepIssuedFrameAndIntegratedState) {
  stream();const auto previous=out;
  pipeline.setSource(Source::Batch,steady+5*ms,wall+5*ms);
  auto batch=message(wall+5*ms,{wall+40*ms,wall+200*ms,wall+1000*ms},{.2,.3,.4});
  ASSERT_TRUE(pipeline.submit(batch,Source::Batch,steady+5*ms,error))<<error;
  EXPECT_STREQ(pipeline.profileName(),"MODEL");
  const auto cached=pipeline.process(wall+5*ms,steady+5*ms);
  EXPECT_EQ(cached.command.position,previous.command.position);
  EXPECT_EQ(cached.command.velocity,previous.command.velocity);
  EXPECT_EQ(cached.acceleration.value,previous.acceleration.value);
  EXPECT_EQ(cached.reference.sequence,previous.reference.sequence);
  tick();
  const auto& d=pipeline.diagnostics().front();
  EXPECT_EQ(d.reference.time_ns,(std::vector<TimeNs>{wall-40*ms,wall-20*ms,wall}));
  const auto a=out.acceleration.value[0];
  EXPECT_NEAR(out.command.position[0],previous.command.position[0]+previous.command.velocity[0]*.02+.5*a*.02*.02,1e-9);
  EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+a*.02,1e-9);
  // Return to streaming: one node must not erase the issued velocity or emit NaN.
  const auto last=out;
  pipeline.setSource(Source::AutoIk,steady+5*ms,wall+5*ms);
  ASSERT_TRUE(pipeline.submit(message(wall+5*ms,{0},{.1}),Source::AutoIk,steady+5*ms,error))<<error;
  tick();
  EXPECT_STREQ(pipeline.profileName(),"TELEOP");
  EXPECT_TRUE(std::isfinite(out.command.position[0]));
  EXPECT_NEAR(out.command.position[0],last.command.position[0]+last.command.velocity[0]*.02+.5*out.acceleration.value[0]*.02*.02,1e-9);
}
TEST_F(ProfileFixture, RejectedTargetRollsBackProfileAndTimeline) {
  stream();const auto previous=out;const auto playback=pipeline.playbackTime();
  pipeline.setSource(Source::Batch,steady+5*ms,wall+5*ms);
  auto old=message(wall+5*ms,{wall-200*ms,wall-100*ms},{.3,.4});
  EXPECT_FALSE(pipeline.submit(old,Source::Batch,steady+5*ms,error));
  EXPECT_STREQ(pipeline.profileName(),"TELEOP");EXPECT_EQ(pipeline.playbackTime(),playback);
  const auto cached=pipeline.process(wall+5*ms,steady+5*ms);
  EXPECT_EQ(cached.command.position,previous.command.position);
  EXPECT_EQ(cached.reference.sequence,previous.reference.sequence);
  old.points.back().positions[0]=std::numeric_limits<double>::infinity();
  EXPECT_FALSE(pipeline.submit(old,Source::Batch,steady+5*ms,error));
  EXPECT_STREQ(pipeline.profileName(),"TELEOP");
}
TEST_F(ProfileFixture, ModelIkSwitchesFromModelToTeleopWithoutChangingStreamSemantics) {
  pipeline.setSource(Source::Batch,steady,wall);
  ASSERT_TRUE(pipeline.submit(message(wall,{wall+60*ms,wall+200*ms},{.1,.2}),Source::Batch,steady,error))<<error;
  ASSERT_STREQ(pipeline.profileName(),"MODEL");tick();
  pipeline.setSource(Source::ModelIk,steady,wall);
  ASSERT_TRUE(pipeline.submit(message(wall,{123*ms},{.1}),Source::ModelIk,steady,error))<<error;
  EXPECT_STREQ(pipeline.profileName(),"TELEOP");tick();
  ASSERT_TRUE(pipeline.submit(message(wall,{999*ms},{.11}),Source::ModelIk,steady,error))<<error;
  tick();
  EXPECT_TRUE(std::isfinite(out.command.position[0]));
  EXPECT_FALSE(pipeline.timePastEnd(steady));
  EXPECT_FALSE(pipeline.submit(message(wall,{0},{.2}),Source::Ik,steady,error));
  pipeline.setSource(Source::None,steady,wall);tick();
  EXPECT_STREQ(pipeline.profileName(),"TELEOP"); // IDLE has no third tuning profile.
}
TEST(SharedSignedDelay, SamplesActualCurveAtSignedOffsetAndKeepsRealPublicationTime) {
  for(double delay:{.095,.04,0.,-.08}) {
    SCOPED_TRACE(delay);
    SharedTrajectory p(config(),delay);
    sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={0,0};
    TimeNs wall=epoch,steady=1000*ms;std::string error;
    const TimeNs offset=static_cast<TimeNs>(std::llround(delay*1e9));
    p.observe(fb,steady);p.setSource(Source::Batch,steady,wall);
    ASSERT_TRUE(p.submit(message(wall,{wall+150*ms,wall+250*ms,wall+400*ms},
                                 {.02,.04,.01}),Source::Batch,steady,error))<<error;
    auto previous=p.process(wall,steady);
    for(TimeNs elapsed:{20*ms,45*ms,65*ms}) {
      const auto last=steady;
      wall=epoch+elapsed;steady=1000*ms+elapsed;p.observe(fb,steady);
      const std::vector<TimeNs> expected_times{p.diagnostics()[0].state.time_ns,
          wall-offset+20*ms,wall-offset+40*ms};
      // Capture before process() discards curve segments behind the new endpoint.
      std::vector<ReferenceSample> expected;
      for(auto time:expected_times) {
        ReferenceSample actual;ASSERT_TRUE(p.sample("j1",time,actual));
        expected.push_back(actual);
      }
      const auto out=p.process(wall,steady);
      const auto& d=p.diagnostics().front();
      EXPECT_EQ(d.playback_ns,wall-offset);
      ASSERT_EQ(d.reference.time_ns.size(),3u);
      EXPECT_EQ(d.reference.time_ns,expected_times);
      for(std::size_t k=0;k<d.reference.time_ns.size();++k) {
        EXPECT_DOUBLE_EQ(d.reference.q[k],expected[k].q);
        EXPECT_DOUBLE_EQ(d.reference.v[k],expected[k].v);
      }
      EXPECT_FALSE(d.braking);
      EXPECT_EQ(out.reference.begin_ns,steady);
      EXPECT_EQ(out.reference.end_ns,steady+20*ms);
      const double dt=(steady-last)*1e-9;
      EXPECT_NEAR(out.command.position[0],previous.command.position[0]+
          previous.command.velocity[0]*dt+.5*out.acceleration.value[0]*dt*dt,1e-9);
      EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+
          out.acceleration.value[0]*dt,1e-9);
      previous=out;
    }
  }
}
TEST(SharedSignedDelay, RejectsUnconnectableBatchThenAcceptsSufficientFutureData) {
  SharedTrajectory p(config(),-.08);
  sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={.1,-.1};
  const TimeNs steady=1000*ms;std::string error;
  p.observe(fb,steady);p.setSource(Source::Batch,steady,epoch);
  // At activation the anchor is now+80 ms; the threshold remains STRICT >20 ms.
  EXPECT_FALSE(p.submit(message(epoch,{epoch+80*ms,epoch+100*ms},{.2,.3}),
                        Source::Batch,steady,error));
  EXPECT_EQ(error,"no_connectable_future joint=j1");
  const auto hold=p.process(epoch,steady);
  ASSERT_EQ(hold.command.position.size(),2u);
  EXPECT_DOUBLE_EQ(hold.command.position[0],.1);
  EXPECT_DOUBLE_EQ(hold.command.velocity[0],0);
  // The published interval now freezes through now+100 ms.
  EXPECT_FALSE(p.submit(message(epoch,{epoch+110*ms,epoch+120*ms},{.2,.3}),
                        Source::Batch,steady,error));
  ASSERT_TRUE(p.submit(message(epoch,{epoch+140*ms,epoch+200*ms},{.12,.14}),
                       Source::Batch,steady,error))<<error;
  p.observe(fb,steady+20*ms);p.process(epoch+20*ms,steady+20*ms);
  EXPECT_EQ(p.diagnostics()[0].reference.time_ns,
            (std::vector<TimeNs>{epoch+100*ms,epoch+120*ms,epoch+140*ms}));
  EXPECT_FALSE(p.diagnostics()[0].braking);
}
TEST(SharedSignedDelay, BatchTerminalHoldAndCompletionUsePreviewClock) {
  SharedTrajectory p(config(),-.08);
  sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={0,0};
  const TimeNs steady=1000*ms;std::string error;
  p.observe(fb,steady);p.setSource(Source::Batch,steady,epoch);
  ASSERT_TRUE(p.submit(message(epoch,{epoch+110*ms,epoch+120*ms},{.001,.002}),
                       Source::Batch,steady,error))<<error;
  p.process(epoch,steady);
  p.observe(fb,steady+20*ms);auto previous=p.process(epoch+20*ms,steady+20*ms);
  const auto& d=p.diagnostics()[0];
  ASSERT_EQ(d.reference.time_ns.size(),3u);
  EXPECT_EQ(d.reference.time_ns.back(),epoch+140*ms);
  EXPECT_DOUBLE_EQ(d.reference.q.back(),.002); // Existing batch terminal hold.
  EXPECT_DOUBLE_EQ(d.reference.v.back(),0);
  p.observe(fb,steady+40*ms);const auto out=p.process(epoch+40*ms,steady+40*ms);
  EXPECT_DOUBLE_EQ(out.command.position[0],previous.command.position[0]);
  EXPECT_DOUBLE_EQ(out.command.velocity[0],0);
  ASSERT_TRUE(p.timePastEnd(steady+40*ms));
  EXPECT_DOUBLE_EQ(*p.timePastEnd(steady+40*ms),0);
}
TEST(SharedSignedDelay, CurrentTimestampStreamCannotInventFuturePreview) {
  SharedTrajectory p(config(),-.08);
  sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={.1,-.1};
  TimeNs wall=epoch,steady=1000*ms;std::string error;
  p.observe(fb,steady);p.setSource(Source::Ik,steady,wall);
  for(int i=0;i<8;++i) {
    p.observe(fb,steady);
    ASSERT_TRUE(p.submit(message(wall,{0},{.5}),Source::Ik,steady,error))<<error;
    EXPECT_EQ(error,"buffering_stream_connection");
    const auto out=p.process(wall,steady);
    ASSERT_EQ(out.command.position.size(),2u);
    EXPECT_DOUBLE_EQ(out.command.position[0],.1);
    EXPECT_DOUBLE_EQ(out.command.velocity[0],0);
    wall+=20*ms;steady+=20*ms;
  }
}
TEST(SharedSignedDelay, IndependentGroupDelayOverridesNegativeProfile) {
  SharedTrajectory p(groupDelayConfig(),-.08);
  sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={0,0};
  const TimeNs steady=1000*ms;std::string error;
  p.observe(fb,steady);p.setSource(Source::Batch,steady,epoch);
  ASSERT_TRUE(p.submit(message(epoch,{epoch+160*ms,epoch+250*ms},{.002,.004}),
                       Source::Batch,steady,error))<<error;
  p.process(epoch,steady);
  ASSERT_EQ(p.diagnostics().size(),2u);
  EXPECT_EQ(p.diagnostics()[0].playback_ns,epoch-65*ms);
  EXPECT_EQ(p.diagnostics()[1].playback_ns,epoch+80*ms);
}
TEST(SharedSignedDelay, ProfileSwitchBothWaysPreservesCommandIntegration) {
  auto c=profiles();c.model.playback_delay_sec=-.08;
  SharedTrajectory p(c);
  sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={0,0};
  TimeNs wall=epoch,steady=1000*ms;std::string error;
  p.observe(fb,steady);p.setSource(Source::Ik,steady,wall);
  auto previous=p.process(wall,steady);
  for(int i=0;i<12;++i) {
    wall+=20*ms;steady+=20*ms;p.observe(fb,steady);
    ASSERT_TRUE(p.submit(message(wall,{0},{i*.002}),Source::Ik,steady,error))<<error;
    previous=p.process(wall,steady);
  }
  for(auto source:{Source::Batch,Source::ModelIk}) {
    p.setSource(source,steady+5*ms,wall+5*ms);
    const auto m=source==Source::Batch
        ? message(wall+5*ms,{wall+40*ms,wall+200*ms,wall+400*ms},{.03,.04,.05})
        : message(wall+5*ms,{0},{.05});
    ASSERT_TRUE(p.submit(m,source,steady+5*ms,error))<<error;
    EXPECT_STREQ(p.profileName(),source==Source::Batch?"MODEL":"TELEOP");
    const auto cached=p.process(wall+5*ms,steady+5*ms);
    EXPECT_EQ(cached.command.position,previous.command.position);
    EXPECT_EQ(cached.command.velocity,previous.command.velocity);
    wall+=20*ms;steady+=20*ms;p.observe(fb,steady);
    const auto out=p.process(wall,steady);
    EXPECT_EQ(p.diagnostics()[0].playback_ns,wall+(source==Source::Batch?80:-95)*ms);
    EXPECT_NEAR(out.command.position[0],previous.command.position[0]+
        previous.command.velocity[0]*.02+.5*out.acceleration.value[0]*.02*.02,1e-9);
    EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+
        out.acceleration.value[0]*.02,1e-9);
    previous=out;
  }
}

TEST(SharedProfiles, EqualProfilesMatchSingleProfileExecution) {
  auto c=config();SharedTrajectory old(c,.08),split(TrajectoryProfiles{{c,.08},{c,.08}});
  sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={0,0};fb.velocity={0,0};
  TimeNs wall=epoch,steady=1000*ms;std::string error;
  for(auto* p:{&old,&split}) {p->observe(fb,steady);p->setSource(Source::Batch,steady,wall);p->process(wall,steady);
    ASSERT_TRUE(p->submit(message(wall,{wall+60*ms,wall+200*ms,wall+500*ms},{.1,.2,.15}),Source::Batch,steady,error))<<error;}
  for(int i=0;i<40;++i) {
    wall+=20*ms;steady+=20*ms;old.observe(fb,steady);split.observe(fb,steady);
    const auto a=old.process(wall,steady),b=split.process(wall,steady);
    for(size_t j=0;j<2;++j) {
      EXPECT_NEAR(a.command.position[j],b.command.position[j],1e-10);
      EXPECT_NEAR(a.command.velocity[j],b.command.velocity[j],1e-10);
      EXPECT_NEAR(a.acceleration.value[j],b.acceleration.value[j],1e-10);
    }
  }
}
TEST(SharedProfiles, LowerVelocityCapBrakesContinuouslyThenResumesTracking) {
  auto settings=profiles();
  for(auto& j:settings.model.trajectory.active_groups.front().joint_configs)j.limits={.01,1.};
  SharedTrajectory p(settings);sensor_msgs::msg::JointState fb;
  fb.name={"j1","j2"};fb.position={0,0};fb.velocity={0,0};
  TimeNs wall=epoch,steady=1000*ms;std::string error;
  p.observe(fb,steady);p.setSource(Source::Ik,steady,wall);auto previous=p.process(wall,steady);
  for(int i=1;i<=40;++i) {
    wall+=20*ms;steady+=20*ms;p.observe(fb,steady);
    ASSERT_TRUE(p.submit(message(wall,{0},{i*.006}),Source::Ik,steady,error))<<error;
    previous=p.process(wall,steady);
  }
  ASSERT_GT(std::abs(previous.command.velocity[0]),.01);
  p.setSource(Source::Batch,steady,wall);
  ASSERT_TRUE(p.submit(message(wall,{wall+100*ms,wall+1000*ms,wall+3000*ms},{.3,.4,.5}),Source::Batch,steady,error))<<error;
  int braking=0;bool resumed=false;
  for(int i=0;i<80;++i) {
    wall+=20*ms;steady+=20*ms;p.observe(fb,steady);const auto next=p.process(wall,steady);
    ASSERT_TRUE(std::isfinite(next.command.position[0]));ASSERT_TRUE(std::isfinite(next.command.velocity[0]));
    const double a=next.acceleration.value[0];EXPECT_LE(std::abs(a),1.+1e-6);
    EXPECT_NEAR(next.command.position[0],previous.command.position[0]+previous.command.velocity[0]*.02+.5*a*.02*.02,1e-8);
    EXPECT_NEAR(next.command.velocity[0],previous.command.velocity[0]+a*.02,1e-8);
    if(p.diagnostics().front().braking) {
      ++braking;
      ASSERT_FALSE(p.brakeFrame().joints.empty());
      EXPECT_EQ(p.brakeFrame().joints.front().reason,BrakeReason::kProfileTransition);
      EXPECT_FALSE(p.brakeFrame().joints.front().solve_attempted);
    }
    else {resumed=true;EXPECT_LE(std::abs(next.command.velocity[0]),.01+1e-8);}
    previous=next;
  }
  EXPECT_GT(braking,0);EXPECT_TRUE(resumed);
}
TEST(SharedProfiles, ControlPeriodCanChangeAtTheNextUnissuedInterval) {
  auto c=profiles();c.teleop.trajectory.control_period_sec=.01;
  SharedTrajectory p(c);sensor_msgs::msg::JointState fb;
  fb.name={"j1","j2"};fb.position={0,0};fb.velocity={0,0};
  TimeNs wall=epoch,steady=1000*ms;std::string error;
  p.observe(fb,steady);p.setSource(Source::Ik,steady,wall);const auto old=p.process(wall,steady);
  EXPECT_EQ(p.controlPeriod(),10*ms);EXPECT_EQ(p.controlPeriod(Source::Batch),20*ms);
  for(auto source:{Source::Ik,Source::AutoIk,Source::ModelIk})
    EXPECT_EQ(p.controlPeriod(source),10*ms);
  p.setSource(Source::Batch,steady+5*ms,wall+5*ms);
  ASSERT_TRUE(p.submit(message(wall+5*ms,{wall+60*ms,wall+300*ms},{.1,.2}),Source::Batch,steady+5*ms,error))<<error;
  EXPECT_EQ(p.controlPeriod(),20*ms);
  const auto cached=p.process(wall+5*ms,steady+5*ms);
  EXPECT_EQ(cached.reference.end_ns,old.reference.end_ns);
  p.observe(fb,steady+10*ms);const auto next=p.process(wall+10*ms,steady+10*ms);
  EXPECT_EQ(next.reference.begin_ns,old.reference.end_ns);
  EXPECT_EQ(next.reference.end_ns-next.reference.begin_ns,20*ms);
}
TEST(SharedProfiles, RejectsDifferentOwnershipBeforeExecution) {
  auto c=profiles();c.model.trajectory.active_groups.front().joints={"other"};
  c.model.trajectory.active_groups.front().joint_configs.resize(1);
  EXPECT_THROW(SharedTrajectory p(c),std::invalid_argument);
}

TEST(SharedProfiles, InactiveModelTuningCannotAffectTeleopCommands) {
  auto a=profiles(),b=a;
  b.model.playback_delay_sec=-.08;
  b.model.trajectory.acceleration_mpc.position_weight=12345;
  for(auto& j:b.model.trajectory.active_groups.front().joint_configs)j.limits={.01,.05};
  for(auto source:{Source::Ik,Source::AutoIk,Source::ModelIk}) {
    SharedTrajectory original(a),changed(b);
    sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={0,0};fb.velocity={0,0};
    TimeNs wall=epoch,steady=1000*ms;std::string error;
    for(auto* p:{&original,&changed}) {p->observe(fb,steady);p->setSource(source,steady,wall);p->process(wall,steady);}
    for(int i=1;i<=40;++i) {
      wall+=20*ms;steady+=20*ms;
      std::vector<TrajectoryProcessor::Output> outputs;
      for(auto* p:{&original,&changed}) {
        p->observe(fb,steady);
        ASSERT_TRUE(p->submit(message(wall,{0},{i*.002}),source,steady,error))<<error;
        outputs.push_back(p->process(wall,steady));
      }
      EXPECT_EQ(outputs[0].command.position,outputs[1].command.position);
      EXPECT_EQ(outputs[0].command.velocity,outputs[1].command.velocity);
      EXPECT_EQ(outputs[0].acceleration.value,outputs[1].acceleration.value);
    }
  }
}
TEST_F(ProfileFixture, DisabledTargetDoesNotActivateAnotherProfile) {
  stream();pipeline.setSource(Source::Batch,steady,wall);
  ASSERT_TRUE(pipeline.submit(message(wall,{wall+100*ms,wall+200*ms},{NAN,NAN}),Source::Batch,steady,error))<<error;
  EXPECT_STREQ(pipeline.profileName(),"TELEOP");
  EXPECT_FALSE(pipeline.submit(message(wall,{0},{.1}),Source::AutoIk,steady,error));
  EXPECT_STREQ(pipeline.profileName(),"TELEOP");
}

}

TEST(FeedbackTimeout, CacheUsesConfiguredDurationAndRejectsInvalidTimeout) {
  for (double timeout : {0.05, 0.1, 0.2}) {
    JointFeedbackCache cache(timeout);
    sensor_msgs::msg::JointState feedback;
    feedback.name={"j1"};feedback.position={.3};feedback.velocity={0};
    ASSERT_TRUE(cache.observe(feedback,0));
    const auto limit=static_cast<TimeNs>(std::llround(timeout*1e9));
    feedback.position[0]=NAN;
    ASSERT_TRUE(cache.observe(feedback,limit));
    EXPECT_TRUE(cache.fresh("j1",limit));
    EXPECT_FALSE(cache.fresh("j1",limit+1));
    cache.setTimeout(timeout*2);
    EXPECT_TRUE(cache.fresh("j1",limit+1));
    EXPECT_EQ(cache.samples().at("j1").receipt_ns,0);
  }
  for (double timeout : {0., -1., std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()})
    EXPECT_THROW(JointFeedbackCache cache(timeout),std::invalid_argument);
}

TEST(FeedbackTimeout, SharedTrajectoryPreservesFeedbackForConfiguredOneHundredMs) {
  auto c=config();c.body_state_timeout_sec=.1;
  SharedTrajectory pipeline(c,.08);
  sensor_msgs::msg::JointState feedback;
  feedback.name={"j1","j2"};feedback.position={.3,.4};feedback.velocity={0,0};
  pipeline.observe(feedback,0);
  pipeline.setSource(Source::Ik,0);
  pipeline.process(epoch,0);
  feedback.position[0]=NAN;
  for (int i=1;i<=6;++i) {
    const auto time=i*20*ms;
    pipeline.observe(feedback,time);
    const auto out=pipeline.process(epoch+time,time);
    if (i<=5) EXPECT_EQ(out.command.name,(std::vector<std::string>{"j1","j2"}));
    else EXPECT_EQ(out.command.name,(std::vector<std::string>{"j2"}));
  }
}

TEST(SharedRealtime, JitteredStreamingHasNoAccumulatedDelayAndPreservesCommandDynamics) {
  auto c=config();c.body_state_timeout_sec=.1;c.acceleration_mpc.time_limit_sec=.1;
  SharedTrajectory p(c,.065);
  sensor_msgs::msg::JointState fb;fb.name={"j1","j2"};fb.position={0,0};fb.velocity={0,0};
  TimeNs now=1000*ms,wall=epoch;std::string error;
  p.observe(fb,now);p.setSource(Source::Ik,now,wall);
  auto before=p.process(wall,now);
  int tracking=0;
  const std::vector<TimeNs> intervals{20200000,18*ms,22*ms,45*ms,20*ms};
  for(int i=0;i<500;++i) {
    const auto elapsed=intervals[i%intervals.size()];now+=elapsed;wall+=elapsed;
    p.observe(fb,now);
    auto m=message(wall,{0},{.2*std::sin((wall-epoch)*1e-9)});
    ASSERT_TRUE(p.submit(m,Source::Ik,now,error))<<error;
    const auto out=p.process(wall,now);
    ASSERT_EQ(out.command.name.size(),2U);
    const auto& d=p.diagnostics()[0];
    EXPECT_EQ(d.playback_ns,wall-65*ms);
    EXPECT_EQ(d.state.time_ns,wall-45*ms);
    if (i>0 && d.reference.time_ns.size()>=2 && !d.braking) {
      ++tracking;
      EXPECT_EQ(d.reference.first_control_period_ns,elapsed);
      const double dt=elapsed*1e-9;
      EXPECT_NEAR(out.command.velocity[0],before.command.velocity[0]+out.acceleration.value[0]*dt,1e-9);
      EXPECT_NEAR(out.command.position[0],before.command.position[0]+before.command.velocity[0]*dt+
                  .5*out.acceleration.value[0]*dt*dt,1e-9);
      EXPECT_LE(std::abs(out.command.velocity[0]),6+1e-9);
      EXPECT_LE(std::abs(out.acceleration.value[0]),60+1e-9);
    }
    before=out;
  }
  EXPECT_GT(tracking,490);
}

TEST(SharedParallelism, ValidatesLaneCountAndOsqpBuild) {
  EXPECT_NO_THROW((SharedTrajectory(config(), 0.08, 1)));
  EXPECT_THROW((SharedTrajectory(config(), 0.08, 0)), std::invalid_argument);
  EXPECT_THROW((SharedTrajectory(config(), 0.08, 5)), std::invalid_argument);
#if defined(OSQP_ENABLE_INTERRUPT) || !defined(OSQP_ENABLE_PROFILING)
  EXPECT_THROW((SharedTrajectory(config(), 0.08, 2)), std::invalid_argument);
#endif
}

TEST(SharedParallelism, MatchesSerialTrackingStopAndRecovery) {
#if defined(OSQP_ENABLE_INTERRUPT) || !defined(OSQP_ENABLE_PROFILING)
  GTEST_SKIP() << "Parallel execution requires OSQP interrupt handling disabled and profiling enabled";
#else
  for (const TimeNs period : {5 * ms, 20 * ms}) {
    SCOPED_TRACE(period);
    auto settings = config();
    settings.control_period_sec = period * 1e-9;
    auto& arm = settings.active_groups.front();
    arm.joints = {"j3", "j1", "j4", "j2"};
    const auto axis_settings = arm.joint_configs.front();
    arm.joint_configs.resize(arm.joints.size(), axis_settings);
    const std::vector<std::string> expected_order{"j3", "j1", "j4", "j2", "head"};
    GroupConfig head;
    head.name = "head";
    head.type = GroupType::kLinearPosition;
    head.joints = {"head"};
    settings.active_groups.push_back(head);
    const TrajectoryProfiles options{{settings, 0.08}, {settings, 0.08}};
    SharedTrajectory serial(options, 1);
    SharedTrajectory parallel(options, 4);
    TimeNs wall = epoch;
    TimeNs steady = 1000 * ms;
    sensor_msgs::msg::JointState feedback;
    feedback.name = {"head", "j4", "j3", "j2", "j1"};
    feedback.position = {0.1, 0.0, 0.0, 0.0, 0.0};
    feedback.velocity.assign(feedback.name.size(), 0.0);
    for (auto* pipeline : {&serial, &parallel}) {
      pipeline->observe(feedback, steady);
      pipeline->setSource(Source::Batch, steady, wall);
    }

    TrajectoryProcessor::Output actual;
    const auto compare_frames = [&](TimeNs elapsed) {
      wall += elapsed;
      steady += elapsed;
      serial.observe(feedback, steady);
      parallel.observe(feedback, steady);
      const auto expected = serial.process(wall, steady);
      actual = parallel.process(wall, steady);
      ASSERT_EQ(actual.command.name, expected_order);
      ASSERT_EQ(actual.command.name, expected.command.name);
      ASSERT_EQ(actual.command.velocity.size(), expected_order.size());
      ASSERT_EQ(actual.acceleration.value.size(), expected_order.size());
      EXPECT_EQ(actual.command.position, expected.command.position);
      EXPECT_EQ(actual.command.velocity, expected.command.velocity);
      EXPECT_EQ(actual.command.effort, expected.command.effort);
      EXPECT_EQ(actual.acceleration.name, expected.acceleration.name);
      EXPECT_EQ(actual.acceleration.value, expected.acceleration.value);
      EXPECT_EQ(actual.reference.name, actual.command.name);
      EXPECT_EQ(actual.reference.position, actual.command.position);
      EXPECT_EQ(actual.reference.velocity, actual.command.velocity);
      EXPECT_EQ(actual.reference.acceleration, actual.acceleration.value);
      EXPECT_EQ(actual.reference.epoch, expected.reference.epoch);
      EXPECT_EQ(actual.reference.sequence, expected.reference.sequence);
      EXPECT_EQ(actual.reference.begin_ns, expected.reference.begin_ns);
      EXPECT_EQ(actual.reference.end_ns, expected.reference.end_ns);

      const auto& diagnostics = parallel.diagnostics();
      ASSERT_EQ(diagnostics.size(), expected_order.size());
      ASSERT_EQ(diagnostics.size(), serial.diagnostics().size());
      for (std::size_t i = 0; i < diagnostics.size(); ++i) {
        SCOPED_TRACE(i);
        const auto& reference = serial.diagnostics()[i];
        EXPECT_EQ(diagnostics[i].name, reference.name);
        EXPECT_EQ(diagnostics[i].state.time_ns, reference.state.time_ns);
        EXPECT_EQ(diagnostics[i].frozen_ns, reference.frozen_ns);
        EXPECT_EQ(diagnostics[i].reference.time_ns, reference.reference.time_ns);
        EXPECT_EQ(diagnostics[i].braking, reference.braking);
      }
      const auto& brakes = parallel.brakeFrame();
      const auto& serial_brakes = serial.brakeFrame();
      EXPECT_EQ(brakes.context.sequence, serial_brakes.context.sequence);
      ASSERT_EQ(brakes.joints.size(), serial_brakes.joints.size());
      for (std::size_t i = 0; i < brakes.joints.size(); ++i) {
        EXPECT_EQ(brakes.joints[i].joint, serial_brakes.joints[i].joint);
        EXPECT_EQ(brakes.joints[i].reason, serial_brakes.joints[i].reason);
        EXPECT_EQ(brakes.joints[i].solve_attempted, serial_brakes.joints[i].solve_attempted);
      }
    };

    const auto submit_batch = [&](double direction) {
      auto input = message(wall, {wall + 20 * ms, wall + 100 * ms, wall + 300 * ms},
                           {0.1, 0.3, 0.6});
      input.joint_names = feedback.name;
      for (auto& point : input.points) {
        const double q = direction * point.positions.front();
        point.positions = {0.2, 1.1 * q, -0.8 * q, -1.2 * q, q};
      }
      std::string error;
      for (auto* pipeline : {&serial, &parallel}) {
        ASSERT_TRUE(pipeline->submit(input, Source::Batch, steady, error)) << error;
      }
    };

    ASSERT_NO_FATAL_FAILURE(compare_frames(0));
    EXPECT_EQ(actual.command.velocity, std::vector<double>(expected_order.size(), 0.0));
    ASSERT_NO_FATAL_FAILURE(submit_batch(1.0));
    for (TimeNs elapsed = 0; elapsed < 100 * ms; elapsed += period) {
      ASSERT_NO_FATAL_FAILURE(compare_frames(period));
    }
    for (std::size_t i = 0; i < 4; ++i) {
      EXPECT_GT(std::abs(actual.command.velocity[i]), 1e-6);
      EXPECT_GE(parallel.diagnostics()[i].reference.time_ns.size(), 2u);
      EXPECT_FALSE(parallel.diagnostics()[i].braking);
    }

    serial.stop();
    parallel.stop();
    ASSERT_NO_FATAL_FAILURE(compare_frames(period));
    ASSERT_EQ(parallel.brakeFrame().joints.size(), 4u);
    for (std::size_t i = 0; i < parallel.brakeFrame().joints.size(); ++i) {
      const auto& brake = parallel.brakeFrame().joints[i];
      EXPECT_EQ(brake.joint, expected_order[i]);
      EXPECT_EQ(brake.reason, BrakeReason::kExplicitStop);
      EXPECT_FALSE(brake.solve_attempted);
    }
    for (TimeNs elapsed = 0; elapsed < 120 * ms; elapsed += period) {
      ASSERT_NO_FATAL_FAILURE(compare_frames(period));
    }
    for (const double velocity : actual.command.velocity) EXPECT_NEAR(velocity, 0.0, 1e-12);

    for (auto* pipeline : {&serial, &parallel}) {
      pipeline->setSource(Source::None, steady, wall);
      pipeline->setSource(Source::Batch, steady, wall);
    }
    ASSERT_NO_FATAL_FAILURE(submit_batch(-1.0));
    ASSERT_NO_FATAL_FAILURE(compare_frames(period));
    EXPECT_TRUE(parallel.brakeFrame().joints.empty());
    for (std::size_t i = 0; i < 4; ++i) {
      EXPECT_GE(parallel.diagnostics()[i].reference.time_ns.size(), 2u);
      EXPECT_FALSE(parallel.diagnostics()[i].braking);
    }
  }
#endif
}
