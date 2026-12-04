#include "force_control/trajectory_processor.hpp"
#include "force_control/batch_trajectory.h"
#include "force_control/trajectory_batch_adapter.h"

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>

#include <chrono>
#include <atomic>
#include <cmath>
#include <memory>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <vector>

namespace {

force_control::TrajectoryConfig passthroughConfig() {
  force_control::TrajectoryConfig config;
  config.control_frequency_hz = 50.0;
  config.target_timeout_sec = 0.05;
  config.body_state_timeout_sec = 0.05;
  force_control::GroupConfig group;
  group.name = "gripper";
  group.type = force_control::GroupType::kPassthrough;
  group.joints = {"finger"};
  group.target_timeout_sec = config.target_timeout_sec;
  config.active_groups = {group};
  return config;
}

sensor_msgs::msg::JointState state(const double position) {
  sensor_msgs::msg::JointState message;
  message.name = {"finger"};
  message.position = {position};
  return message;
}

trajectory_msgs::msg::JointTrajectory target(const double position) {
  trajectory_msgs::msg::JointTrajectory message;
  message.joint_names = {"finger"};
  trajectory_msgs::msg::JointTrajectoryPoint point;
  point.positions = {position};
  message.points = {point};
  return message;
}

force_control::TrajectoryConfig accelerationConfig() {
  force_control::TrajectoryConfig config;
  config.control_frequency_hz = 50.0;
  config.sample_time_mode = "arrival_index";
  config.target_timeout_sec = 1.0;
  config.body_state_timeout_sec = 1.0;
  force_control::GroupConfig group;
  group.name = "arm";
  group.type = force_control::GroupType::kAccelerationLimited;
  group.joints = {"j1", "j2"};
  group.target_timeout_sec = config.target_timeout_sec;
  force_control::JointMpcConfig joint;
  joint.limits = {3.0, 30.0};
  group.joint_configs = {joint, joint};
  config.active_groups = {group};
  return config;
}

sensor_msgs::msg::JointState twoJointState() {
  sensor_msgs::msg::JointState message;
  message.name = {"j1", "j2"};
  message.position = {0.0, 0.0};
  return message;
}

trajectory_msgs::msg::JointTrajectory twoJointTarget(double q1, double q2) {
  trajectory_msgs::msg::JointTrajectory message;
  message.joint_names = {"j1", "j2"};
  trajectory_msgs::msg::JointTrajectoryPoint point;
  point.positions = {q1, q2};
  message.points = {point};
  return message;
}

void seedPreview(TrajectoryProcessor& processor) {
  processor.submit(twoJointState());
  processor.setActive(true);
  (void)processor.process();
  for (int i = 1; i <= 4; ++i) {
    processor.submit(twoJointTarget(0.1 * i, -0.1 * i));
  }
}

void expectFailClosed(const TrajectoryProcessor::Output& output) {
  ASSERT_EQ(output.command.name, std::vector<std::string>({"finger"}));
  ASSERT_EQ(output.command.position.size(), 1U);
  ASSERT_EQ(output.command.velocity.size(), 1U);
  ASSERT_EQ(output.command.effort.size(), 1U);
  ASSERT_EQ(output.acceleration.name, std::vector<std::string>({"finger"}));
  ASSERT_EQ(output.acceleration.value.size(), 1U);
  EXPECT_TRUE(std::isnan(output.command.position[0]));
  EXPECT_TRUE(std::isnan(output.command.velocity[0]));
  EXPECT_TRUE(std::isnan(output.command.effort[0]));
  EXPECT_TRUE(std::isnan(output.acceleration.value[0]));
}

class ForceTrajectoryProcessorTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!rclcpp::ok()) {
      int argc = 0;
      rclcpp::init(argc, nullptr);
    }
  }
  static void TearDownTestSuite() {
    if (rclcpp::ok()) rclcpp::shutdown();
  }
};

TEST_F(ForceTrajectoryProcessorTest, InactiveProcessorFailsClosed) {
  auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor processor(passthroughConfig(), clock, rclcpp::get_logger("trajectory_test"));
  expectFailClosed(processor.process());
}

TEST_F(ForceTrajectoryProcessorTest, PublishesCompleteFreshPassthroughGroup) {
  auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor processor(passthroughConfig(), clock, rclcpp::get_logger("trajectory_test"));
  processor.submit(state(0.1));
  processor.setActive(true);
  // The first valid state establishes A -> B and deliberately closes any IK
  // epoch that overlapped invalid state.
  ASSERT_DOUBLE_EQ(processor.process().command.position[0], 0.1);
  processor.submit(target(0.8));

  const auto output = processor.process();
  ASSERT_EQ(output.command.position.size(), 1U);
  EXPECT_DOUBLE_EQ(output.command.position[0], 0.8);
  EXPECT_DOUBLE_EQ(output.command.velocity[0], 0.0);
  EXPECT_DOUBLE_EQ(output.command.effort[0], 0.0);
  EXPECT_DOUBLE_EQ(output.acceleration.value[0], 0.0);
}

TEST_F(ForceTrajectoryProcessorTest, MalformedTargetCannotReplaceValidTarget) {
  auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor processor(passthroughConfig(), clock, rclcpp::get_logger("trajectory_test"));
  processor.submit(state(0.1));
  processor.setActive(true);
  ASSERT_DOUBLE_EQ(processor.process().command.position[0], 0.1);
  processor.submit(target(0.8));
  auto malformed = target(0.2);
  malformed.points.front().positions.clear();
  processor.submit(malformed);

  const auto output = processor.process();
  ASSERT_EQ(output.command.position.size(), 1U);
  EXPECT_DOUBLE_EQ(output.command.position[0], 0.8);
}

TEST_F(ForceTrajectoryProcessorTest, DeactivationDiscardsExecutableTarget) {
  auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor processor(passthroughConfig(), clock, rclcpp::get_logger("trajectory_test"));
  processor.submit(state(0.1));
  processor.setActive(true);
  ASSERT_DOUBLE_EQ(processor.process().command.position[0], 0.1);
  processor.submit(target(0.8));
  ASSERT_DOUBLE_EQ(processor.process().command.position[0], 0.8);

  processor.setActive(false);
  expectFailClosed(processor.process());
  processor.setActive(true);
  // The latest measured state survives lifecycle changes, but the executable
  // target does not. Re-entry therefore holds the measured pose.
  const auto reentry = processor.process();
  ASSERT_EQ(reentry.command.position.size(), 1U);
  EXPECT_DOUBLE_EQ(reentry.command.position[0], 0.1);
  EXPECT_DOUBLE_EQ(reentry.command.velocity[0], 0.0);
  EXPECT_DOUBLE_EQ(reentry.command.effort[0], 0.0);
  EXPECT_DOUBLE_EQ(reentry.acceleration.value[0], 0.0);
}

TEST_F(ForceTrajectoryProcessorTest, StaleBodyStateFailsClosed) {
  auto config = passthroughConfig();
  config.body_state_timeout_sec = 0.001;
  auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor processor(config, clock, rclcpp::get_logger("trajectory_test"));
  processor.submit(state(0.1));
  processor.setActive(true);
  ASSERT_DOUBLE_EQ(processor.process().command.position[0], 0.1);
  processor.submit(target(0.8));
  std::this_thread::sleep_for(std::chrono::milliseconds(3));
  expectFailClosed(processor.process());
}

TEST_F(ForceTrajectoryProcessorTest, EquivalentInstancesProduceBoundedOutput) {
  auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  std::int64_t now_ns = 1000000000LL;
  const auto steady_now = [&now_ns] { return now_ns; };
  auto config = accelerationConfig();
  // Numerical equivalence must not depend on the host scheduling budget.
  config.acceleration_mpc.time_limit_sec = 1.0;
  TrajectoryProcessor one(config, clock, rclcpp::get_logger("trajectory_test"), steady_now);
  TrajectoryProcessor two(config, clock, rclcpp::get_logger("trajectory_test"), steady_now);
  seedPreview(one);
  seedPreview(two);

  for (int step = 0; step < 20; ++step) {
    now_ns += 20000000LL;
    const auto sample = twoJointTarget(0.5 + 0.01 * step, -0.5 - 0.01 * step);
    one.submit(sample);
    two.submit(sample);
    const auto a = one.process();
    const auto b = two.process();
    ASSERT_EQ(a.command.position.size(), 2U);
    ASSERT_EQ(b.command.position.size(), 2U);
    for (std::size_t i = 0; i < 2U; ++i) {
      // Both instances use the same nominal input sample period.
      EXPECT_NEAR(a.command.position[i], b.command.position[i], 1e-3);
      EXPECT_NEAR(a.command.velocity[i], b.command.velocity[i], 5e-3);
      EXPECT_NEAR(a.acceleration.value[i], b.acceleration.value[i], 0.1);
      EXPECT_LE(std::abs(a.command.velocity[i]), 3.0 + 1e-8);
      EXPECT_LE(std::abs(a.acceleration.value[i]), 30.0 + 1e-8);
    }
  }
}

TEST_F(ForceTrajectoryProcessorTest, ConcurrentSubmitLifecycleAndProcessTerminatesCleanly) {
  auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor processor(passthroughConfig(), clock, rclcpp::get_logger("trajectory_test"));
  std::atomic<bool> start{false};
  std::thread submitter([&] {
    while (!start.load(std::memory_order_acquire)) {}
    for (int i = 0; i < 500; ++i) {
      processor.submit(state(0.1));
      processor.submit(target(0.2 + 0.001 * i));
    }
  });
  std::thread lifecycle([&] {
    while (!start.load(std::memory_order_acquire)) {}
    for (int i = 0; i < 10; ++i) {
      processor.setActive((i % 2) == 0);
    }
    processor.setActive(true);
  });
  start.store(true, std::memory_order_release);
  for (int i = 0; i < 500; ++i) (void)processor.process();
  submitter.join();
  lifecycle.join();
  const auto output = processor.process();
  EXPECT_EQ(output.command.name, std::vector<std::string>({"finger"}));
}


TEST_F(ForceTrajectoryProcessorTest, ConfiguredClockAndStampedSamplesDriveRealMpc) {
  auto config = accelerationConfig();
  config.input_period_sec = .025;
  config.control_period_sec = .010;
  config.control_frequency_hz = 100;
  config.sample_time_mode = "header_stamp";
  config.acceleration_mpc.time_limit_sec = .1;
  std::int64_t now = 1000000000000LL;
  auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor processor(config, clock, rclcpp::get_logger("clock_test"), [&] { return now; });
  processor.submit(twoJointState()); processor.setActive(true);
  auto before = processor.process();
  for (int i = 0; i < 4; ++i) {
    auto message = twoJointTarget(.05*i, -.05*i);
    message.header.stamp = rclcpp::Time(100000000000LL + i*25000000LL);
    processor.submit(message);
  }
  for (int i = 0; i < 4; ++i) {
    now += 10000000;
    auto after = processor.process();
    for (int j = 0; j < 2; ++j) {
      const double a = after.acceleration.value[j];
      EXPECT_NEAR(after.command.velocity[j], before.command.velocity[j] + a*.01, 1e-11);
      EXPECT_NEAR(after.command.position[j], before.command.position[j] +
          before.command.velocity[j]*.01 + .5*a*.0001, 1e-11);
    }
    EXPECT_EQ(processor.process().command.position, after.command.position);
    EXPECT_EQ(after.reference.position, after.command.position);
    EXPECT_EQ(after.reference.velocity, after.command.velocity);
    EXPECT_EQ(after.reference.acceleration, after.acceleration.value);
    EXPECT_EQ(after.reference.begin_ns, now);
    EXPECT_EQ(after.reference.end_ns, now+10000000);
    before = after;
  }
  EXPECT_GT(before.command.position[0], 0.0);
  // Skip the expected 100 ms sample. A new epoch must brake, not splice across
  // the missing knot or replay the old four points.
  auto gap = twoJointTarget(.8,-.8);
  gap.header.stamp = rclcpp::Time(100125000000LL);
  processor.submit(gap);
  now += 10000000;
  auto braking = processor.process();
  EXPECT_NEAR(braking.command.velocity[0],
              before.command.velocity[0]+braking.acceleration.value[0]*.01,1e-11);
  EXPECT_LE(braking.acceleration.value[0],0);
  EXPECT_GE(braking.command.velocity[0],-1e-12);
}

TEST_F(ForceTrajectoryProcessorTest, ZeroStampDoesNotStartStrictPreview) {
  auto config = accelerationConfig(); config.sample_time_mode = "header_stamp";
  std::int64_t now=1000000000000LL;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(config,clock,rclcpp::get_logger("stamp_test"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();
  for(int i=0;i<8;++i){p.submit(twoJointTarget(1,-1));now+=20000000;(void)p.process();}
  EXPECT_DOUBLE_EQ(p.process().command.position[0],0);
}

TEST_F(ForceTrajectoryProcessorTest, LateControlTickPreservesCommandState) {
  auto config=accelerationConfig();std::int64_t now=1000000000000LL;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(config,clock,rclcpp::get_logger("overrun_test"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();
  for(int i=0;i<4;++i)p.submit(twoJointTarget(.1*i,-.1*i));
  now+=20000000;
  const auto first=p.process();
  EXPECT_NEAR(first.command.position[0],.0002*first.acceleration.value[0],1e-12);
  EXPECT_NEAR(first.command.velocity[0],.02*first.acceleration.value[0],1e-12);
  EXPECT_GT(first.acceleration.value[0],0);
  now+=100000000;
  auto measured=twoJointState();measured.position={.03,-.03};p.submit(measured);
  const auto out=p.process();
  EXPECT_NEAR(out.command.velocity[0],
              first.command.velocity[0]+out.acceleration.value[0]*.02,1e-11);
  EXPECT_NEAR(out.command.position[0],first.command.position[0]+
              first.command.velocity[0]*.02+out.acceleration.value[0]*.0002,1e-11);
  EXPECT_NE(out.command.position[0],measured.position[0]);
}


// Use a virtual monotonic clock: no hardware, publishers or real-time sleeps.
force_control::TrajectoryConfig repeatConfig() {
  auto c=accelerationConfig();
  c.input_period_sec=.01; c.control_period_sec=.02;
  c.missing_sample_policy="repeat_last";
  c.sample_wait_tolerance_sec=.002;
  c.target_timeout_sec=c.active_groups[0].target_timeout_sec=.3;
  c.acceleration_mpc.position_weight=300;
  c.acceleration_mpc.velocity_weight=20;
  c.acceleration_mpc.time_limit_sec=.1; // Deterministic regression, not a timing benchmark.
  return c;
}

TEST_F(ForceTrajectoryProcessorTest, RepeatSlotsDoNotBackfillLateTargetsOrChangeCurrentCommand) {
  auto c=repeatConfig(); auto explicit_config=c; explicit_config.missing_sample_policy="brake";
  std::int64_t now=1000000000000LL;const auto origin=now;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("repeat_test"),[&]{return now;});
  TrajectoryProcessor oracle(explicit_config,clock,rclcpp::get_logger("explicit_test"),[&]{return now;});
  for(auto* x:{&p,&oracle}){x->submit(twoJointState());x->setActive(true);(void)x->process();x->submit(twoJointTarget(.1,-.1));}
  now=origin+11000000;p.submit(twoJointTarget(.2,-.2)); // Eligible at deadline 12 ms.
  now=origin+20000000;oracle.submit(twoJointTarget(.2,-.2));(void)p.process();(void)oracle.process();
  now=origin+23000000;p.submit(twoJointTarget(.8,-.8)); // AFTER 22 ms: cannot fill slot 20.
  now=origin+40000000;
  oracle.submit(twoJointTarget(.2,-.2)); // Slot 20 copies .2, never the later .8.
  oracle.submit(twoJointTarget(.8,-.8)); // Slot 30 consumes .8.
  auto actual=p.process(),expected=oracle.process();
  EXPECT_EQ(actual.command.position,expected.command.position);
  EXPECT_EQ(actual.command.velocity,expected.command.velocity);
  for(int j=0;j<2;++j)EXPECT_NEAR(actual.acceleration.value[j],expected.acceleration.value[j],1e-10);
  EXPECT_GT(actual.acceleration.value[0],0);
  p.submit(twoJointTarget(.9,-.9));
  EXPECT_EQ(p.process().command.position,actual.command.position);
  EXPECT_EQ(p.process().command.velocity,actual.command.velocity);
}

TEST_F(ForceTrajectoryProcessorTest, SlowerInputKeepsTrackingAndRealTimeoutStillBrakes) {
  auto c=repeatConfig();std::int64_t now=1000000000000LL;const auto origin=now;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("repeat_89hz"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);auto previous=p.process();
  int moving_stops=0;bool previous_moving=false;double before_timeout_v=0;
  for(int ms=1;ms<=3600;++ms){
    now=origin+ms*1000000LL;
    // 11 ms input (~91 Hz), below nominal 100 Hz, followed by an outage.
    if(ms<=3000 && ms%11==1)p.submit(twoJointTarget(2.,-2.));
    if(ms%20)continue;
    p.submit(twoJointState());auto out=p.process();
    for(int j=0;j<2;++j){
      EXPECT_NEAR(out.command.position[j],previous.command.position[j]+previous.command.velocity[j]*.02+.5*out.acceleration.value[j]*.0004,1e-10);
      EXPECT_NEAR(out.command.velocity[j],previous.command.velocity[j]+out.acceleration.value[j]*.02,1e-10);
      EXPECT_LE(std::abs(out.acceleration.value[j]),30.+1e-8);
    }
    if(ms>100 && ms<=3000){
      bool moving=std::abs(out.command.velocity[0])>1e-8;
      if(previous_moving&&!moving)++moving_stops;
      previous_moving=moving;
    }
    if(ms==3280)before_timeout_v=out.command.velocity[0];
    if(ms>=3300)EXPECT_LE(out.acceleration.value[0],1e-10);
    previous=out;
  }
  EXPECT_EQ(moving_stops,0);
  EXPECT_GT(before_timeout_v,1e-4); // Copies kept tracking before the real-input timeout.
  EXPECT_NEAR(previous.command.velocity[0],0.,1e-12);
  EXPECT_NEAR(previous.acceleration.value[0],0.,1e-12);
  // A fresh epoch may recover without resetting the integrated planning position.
  now+=1000000;p.submit(twoJointTarget(2.,-2.));
  for(int i=1;i<=5;++i){now=origin+3600000000LL+i*20000000LL;p.submit(twoJointState());previous=p.process();}
  EXPECT_GT(previous.command.velocity[0],0.);
}

TEST_F(ForceTrajectoryProcessorTest, RepeatRequiresValidGroupAndCannotRefreshWatchdogWithMalformedInput) {
  auto c=repeatConfig();std::int64_t now=1000000000000LL;const auto origin=now;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("repeat_invalid"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();
  for(int i=1;i<=10;++i){now=origin+i*20000000LL;p.submit(twoJointState());EXPECT_DOUBLE_EQ(p.process().command.position[0],0.);}
  p.submit(twoJointTarget(2.,-2.));
  auto invalid=twoJointTarget(4.,-4.);invalid.points[0].positions[1]=NAN;
  TrajectoryProcessor::Output out;
  for(int i=11;i<=40;++i){now=origin+i*20000000LL;p.submit(twoJointState());p.submit(invalid);out=p.process();}
  EXPECT_NEAR(out.command.velocity[0],0.,1e-12);
  EXPECT_NEAR(out.acceleration.value[0],0.,1e-12);
  EXPECT_GT(out.command.position[0],0.);
}

TEST_F(ForceTrajectoryProcessorTest, RepeatCannotUseStaleFeedbackOrTargetsFromPreviousActivation) {
  auto c=repeatConfig();c.body_state_timeout_sec=.05;
  std::int64_t now=1000000000000LL;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("repeat_lifecycle"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();p.submit(twoJointTarget(1.,-1.));
  for(int i=0;i<4;++i){now+=20000000;(void)p.process();}
  EXPECT_TRUE(std::isnan(p.process().command.position[0]));
  p.submit(twoJointState());EXPECT_DOUBLE_EQ(p.process().command.position[0],0.);
  now+=20000000;p.submit(twoJointState());EXPECT_DOUBLE_EQ(p.process().acceleration.value[0],0.);
  p.submit(twoJointTarget(1.,-1.));p.setActive(false);p.setActive(true);
  for(int i=0;i<5;++i){now+=20000000;p.submit(twoJointState());EXPECT_DOUBLE_EQ(p.process().command.position[0],0.);}
}


TEST_F(ForceTrajectoryProcessorTest, RepeatSupportsNonIntegerPeriodRatiosAndThreeSlotTicks) {
  for(auto periods:std::vector<std::pair<double,double>>{{.025,.01},{.01,.03}}){
    auto c=repeatConfig();c.input_period_sec=periods.first;c.control_period_sec=periods.second;
    c.control_frequency_hz=1./periods.second;
    std::int64_t now=1000000000000LL;const auto origin=now;
    auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
    TrajectoryProcessor p(c,clock,rclcpp::get_logger("repeat_ratios"),[&]{return now;});
    p.submit(twoJointState());p.setActive(true);auto previous=p.process();p.submit(twoJointTarget(2.,-2.));
    const int input_ms=static_cast<int>(std::llround(periods.first*1000))+1;
    const int tick_ms=static_cast<int>(std::llround(periods.second*1000));
    bool moving=false;int stops=0;
    for(int ms=1;ms<=2000;++ms){
      now=origin+ms*1000000LL;
      if(ms%input_ms==0)p.submit(twoJointTarget(2.,-2.));
      if(ms%tick_ms)continue;
      p.submit(twoJointState());auto out=p.process();
      EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+out.acceleration.value[0]*periods.second,1e-10);
      if(ms>200){bool next_moving=std::abs(out.command.velocity[0])>1e-8;if(moving&&!next_moving)++stops;moving=next_moving;}
      previous=out;
    }
    EXPECT_EQ(stops,0);EXPECT_GT(previous.command.position[0],0.);
  }
}

TEST_F(ForceTrajectoryProcessorTest, ProtectedMirroredJointsPreserveIntegrationThroughRetargetAndOutage) {
  auto c=repeatConfig();c.acceleration_mpc.position_weight=3000;
  c.acceleration_mpc.acceleration_weight=.03;c.acceleration_mpc.acceleration_change_weight=.03;
  for(auto& j:c.active_groups[0].joint_configs){j.limits={9,90};j.stopping_distance_enabled=true;j.position_bounds=force_control::PositionBounds{-1.2,1.2};}
  std::int64_t now=1000000000000LL;const auto origin=now;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("protected_joints"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);auto previous=p.process();
  double max_motion=0;
  for(int tick=1;tick<=600;++tick) {
    for(int half=0;half<2;++half) {
      now=origin+(tick*20-10+half*10)*1000000LL;
      if(tick<500) {
        const double q=.5+.5*std::sin(tick*.27+half*.135);
        p.submit(twoJointTarget(q,-q));
      }
    }
    p.submit(twoJointState());auto out=p.process();
    for(int j=0;j<2;++j) {
      const double sign=j==0?1.:-1.;
      EXPECT_TRUE(std::isfinite(sign*out.command.position[j]));
      EXPECT_LE(std::abs(out.command.velocity[j]),9.+1e-10);
      EXPECT_NEAR(out.command.position[j],previous.command.position[j]+previous.command.velocity[j]*.02+.5*out.acceleration.value[j]*.0004,1e-10);
      EXPECT_NEAR(out.command.velocity[j],previous.command.velocity[j]+out.acceleration.value[j]*.02,1e-10);
      EXPECT_LE(std::abs(out.acceleration.value[j]),90.+1e-10);
    }
    EXPECT_NEAR(out.command.position[0],-out.command.position[1],1e-8);
    max_motion=std::max(max_motion,out.command.position[0]);previous=out;
  }
  EXPECT_GT(max_motion,.8);
  EXPECT_NEAR(previous.command.velocity[0],0.,1e-10);
}

TEST_F(ForceTrajectoryProcessorTest, PhysicalLimitsDoNotFollowRetargetAndRemainActiveThroughOutage) {
  auto c=repeatConfig();
  c.acceleration_mpc.time_limit_sec=.1;
  for(auto& j:c.active_groups[0].joint_configs) {
    j.stopping_distance_enabled=true;
    j.position_bounds=force_control::PositionBounds{-.5,.5};
  }
  std::int64_t now=1000000000000LL;const auto origin=now;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("physical_limits"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);auto previous=p.process();
  bool reached_upper=false,reached_lower=false;
  for(int tick=1;tick<=500;++tick) {
    for(int half=0;half<2;++half) {
      now=origin+(tick*20-10+half*10)*1000000LL;
      if(tick<400) {
        const double q=tick<200?2.:-2.; // IK deliberately beyond both physical limits.
        p.submit(twoJointTarget(q,-q));
      }
    }
    p.submit(twoJointState());const auto out=p.process();
    for(int j=0;j<2;++j) {
      ASSERT_TRUE(std::isfinite(out.command.position[j]));
      EXPECT_GE(out.command.position[j],-.5-1e-8);
      EXPECT_LE(out.command.position[j],.5+1e-8);
      // Check the entire held-acceleration interval, including reversals.
      for(int k=0;k<=20;++k) {
        const double t=.001*k;
        const double q=previous.command.position[j]+previous.command.velocity[j]*t+
                       .5*out.acceleration.value[j]*t*t;
        EXPECT_GE(q,-.5-1e-8);EXPECT_LE(q,.5+1e-8);
      }
      EXPECT_NEAR(out.command.velocity[j],previous.command.velocity[j]+out.acceleration.value[j]*.02,1e-10);
    }
    reached_upper|=out.command.position[0]>.49;
    reached_lower|=out.command.position[0]<-.49;
    previous=out;
  }
  EXPECT_TRUE(reached_upper);EXPECT_TRUE(reached_lower);
  EXPECT_NEAR(previous.command.velocity[0],0.,1e-10);
}

TEST_F(ForceTrajectoryProcessorTest, InteriorIkTargetsDoNotBecomeStoppingBoundaries) {
  auto guarded=repeatConfig();guarded.acceleration_mpc.time_limit_sec=.1;
  auto unguarded=guarded;
  for(auto& j:guarded.active_groups[0].joint_configs) {
    j.stopping_distance_enabled=true;
    j.position_bounds=force_control::PositionBounds{-3.,3.};
  }
  std::int64_t now=1000000000000LL;const auto origin=now;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(guarded,clock,rclcpp::get_logger("interior_guard"),[&]{return now;});
  TrajectoryProcessor baseline(unguarded,clock,rclcpp::get_logger("interior_free"),[&]{return now;});
  for(auto* processor:{&p,&baseline}) {processor->submit(twoJointState());processor->setActive(true);(void)processor->process();}
  double max_difference=0.;
  for(int tick=1;tick<=250;++tick) {
    for(int half=0;half<2;++half) {
      now=origin+(tick*20-10+half*10)*1000000LL;
      const double q=.15*std::sin(tick*.12+half*.06);
      p.submit(twoJointTarget(q,-q));baseline.submit(twoJointTarget(q,-q));
    }
    p.submit(twoJointState());baseline.submit(twoJointState());
    const auto out=p.process(),free=baseline.process();
    max_difference=std::max(max_difference,std::abs(out.command.position[0]-free.command.position[0]));
  }
  EXPECT_LT(max_difference,1e-4);
}

TEST_F(ForceTrajectoryProcessorTest, EnabledStoppingRequiresFinitePhysicalBounds) {
  auto c=repeatConfig();c.active_groups[0].joint_configs[0].stopping_distance_enabled=true;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  EXPECT_THROW(TrajectoryProcessor(c,clock,rclcpp::get_logger("missing_bounds")),std::invalid_argument);
  c.active_groups[0].joint_configs[0].position_bounds=force_control::PositionBounds{1.,-1.};
  EXPECT_THROW(TrajectoryProcessor(c,clock,rclcpp::get_logger("inverted_bounds")),std::invalid_argument);
}


force_control::TrajectoryConfig bufferedConfig() {
  auto c=repeatConfig();c.sample_time_mode="timestamp_buffered";
  c.missing_sample_policy="brake";c.preview_buffer_margin_sec=.02;
  return c;
}
trajectory_msgs::msg::JointTrajectory stampedTarget(int64_t source_ns, double q) {
  auto m=twoJointTarget(q,-q);
  m.header.stamp=rclcpp::Time(source_ns);return m;
}

TEST_F(ForceTrajectoryProcessorTest, TimestampPreviewWaitsForDurationNotFourPoints) {
  auto c=bufferedConfig();int64_t now=1000000000000LL;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("timestamp_start"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();
  // Source clock deliberately has a different epoch from local monotonic time.
  for(int i=0;i<4;++i)p.submit(stampedTarget(7000000000LL+i*12500000LL,.01*i));
  now+=20000000;EXPECT_DOUBLE_EQ(p.process().command.velocity[0],0.);
  p.submit(stampedTarget(7050000000LL,.04));
  now+=20000000;EXPECT_GT(p.process().command.velocity[0],0.);
}

TEST_F(ForceTrajectoryProcessorTest, TimestampPreviewTracks80HzRampWithoutRepeatedStopping) {
  auto c=bufferedConfig();int64_t now=1000000000000LL;const auto origin=now;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("timestamp_80hz"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);auto previous=p.process();
  int next_input=1,index=0;double min_v=1e9,max_a=0;
  for(int ms=1;ms<=3000;++ms) {
    now=origin+ms*1000000LL;
    if(ms==next_input) {
      p.submit(stampedTarget(7000000000LL+ms*1000000LL,.2*ms*.001));
      next_input+=(++index%10==0?20:(index%2?12:13));
    }
    if(ms%20)continue;
    p.submit(twoJointState());auto out=p.process();
    EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+out.acceleration.value[0]*.02,1e-10);
    EXPECT_NEAR(out.command.position[0],previous.command.position[0]+previous.command.velocity[0]*.02+.0002*out.acceleration.value[0],1e-10);
    if(ms>1000){min_v=std::min(min_v,out.command.velocity[0]);max_a=std::max(max_a,std::abs(out.acceleration.value[0]));}
    previous=out;
  }
  EXPECT_GT(min_v,.19);EXPECT_LT(max_a,.1);
  // Exhaustion brakes immediately from current q/v, never extrapolates.
  for(int ms=3020;ms<=3400;ms+=20) {
    now=origin+ms*1000000LL;p.submit(twoJointState());auto out=p.process();
    EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+out.acceleration.value[0]*.02,1e-10);
    EXPECT_NEAR(out.command.position[0],previous.command.position[0]+previous.command.velocity[0]*.02+.0002*out.acceleration.value[0],1e-10);
    EXPECT_LE(std::abs(out.acceleration.value[0]),30.+1e-8);previous=out;
  }
  EXPECT_NEAR(previous.command.velocity[0],0.,1e-12);
  // Rebuffering resumes from integrated state, not from measured zero.
  for(int ms=3401;ms<=3800;++ms) {
    now=origin+ms*1000000LL;
    if(ms%13==0)p.submit(stampedTarget(7000000000LL+ms*1000000LL,.2*ms*.001));
    if(ms%20)continue;
    p.submit(twoJointState());auto out=p.process();
    EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+out.acceleration.value[0]*.02,1e-10);
    EXPECT_NEAR(out.command.position[0],previous.command.position[0]+previous.command.velocity[0]*.02+.0002*out.acceleration.value[0],1e-10);
    previous=out;
  }
  EXPECT_GT(previous.command.velocity[0],.05);
}

TEST_F(ForceTrajectoryProcessorTest, TimestampDuplicatesZeroAndOutOfOrderDoNotCreateLookahead) {
  auto c=bufferedConfig();int64_t now=1000000000000LL;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("timestamp_invalid"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();
  for(int i=0;i<30;++i) {
    p.submit(twoJointTarget(1,-1));
    p.submit(stampedTarget(7000000000LL,1));
    p.submit(stampedTarget(6999000000LL,2));
    now+=20000000;p.submit(twoJointState());
    EXPECT_DOUBLE_EQ(p.process().command.position[0],0.);
  }
}

TEST_F(ForceTrajectoryProcessorTest, TimestampClockJumpRebuffersWithoutCommandDiscontinuity) {
  auto c=bufferedConfig();int64_t now=1000000000000LL;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("timestamp_jump"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();
  for(int i=0;i<5;++i)p.submit(stampedTarget(7000000000LL+i*12500000LL,.02*i));
  now+=20000000;const auto before=p.process();ASSERT_GT(before.command.velocity[0],0.);
  p.submit(stampedTarget(9000000000LL,1));now+=20000000;auto out=p.process();
  EXPECT_LE(out.acceleration.value[0],0.);
  EXPECT_NEAR(out.command.position[0],before.command.position[0]+before.command.velocity[0]*.02+.0002*out.acceleration.value[0],1e-10);
  for(int i=1;i<5;++i)p.submit(stampedTarget(9000000000LL+i*12500000LL,1+.02*i));
  now+=20000000;EXPECT_GT(p.process().command.velocity[0],out.command.velocity[0]);
}


TEST_F(ForceTrajectoryProcessorTest, IndependentHorizonWaitsForEightyMsAndTracksFiftyHz) {
  auto c=bufferedConfig();c.input_period_sec=.02;
  c.prediction_period_sec=.01;c.prediction_horizon_sec=.06;
  c.acceleration_mpc.max_horizon_steps=6;
  int64_t now=1000000000000LL;const auto origin=now;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("fifty_hz"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);auto previous=p.process();
  p.submit(stampedTarget(7000000000LL,0));
  for(int ms=20;ms<=2000;ms+=20) {
    now=origin+ms*1000000LL;p.submit(twoJointState());
    p.submit(stampedTarget(7000000000LL+ms*1000000LL,.2*ms*.001));
    auto out=p.process();
    if(ms<80) {
      EXPECT_DOUBLE_EQ(out.command.velocity[0],0.);
    } else {
      EXPECT_GT(out.command.velocity[0],0.);
    }
    if(ms>1000) { EXPECT_NEAR(out.command.velocity[0],.2,.005); }
    EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+out.acceleration.value[0]*.02,1e-10);
    EXPECT_NEAR(out.command.position[0],previous.command.position[0]+previous.command.velocity[0]*.02+.0002*out.acceleration.value[0],1e-10);
    previous=out;
  }
}

TEST_F(ForceTrajectoryProcessorTest, ExplicitPredictionIsIndependentOfNominalInputPeriod) {
  auto c=bufferedConfig();c.prediction_period_sec=.01;c.prediction_horizon_sec=.06;
  auto other=c;other.input_period_sec=.02;
  int64_t now=1000000000000LL;auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("nominal10"),[&]{return now;});
  TrajectoryProcessor q(other,clock,rclcpp::get_logger("nominal20"),[&]{return now;});
  for(auto* x:{&p,&q}){x->submit(twoJointState());x->setActive(true);(void)x->process();}
  for(int i=0;i<40;++i) {
    now+=20000000;
    // Actual nonuniform source timestamps are the same for both processors.
    const int64_t stamp=7000000000LL+i*20000000LL+(i%2?2000000:0);
    for(auto* x:{&p,&q}){x->submit(twoJointState());x->submit(stampedTarget(stamp,.01*i));}
    const auto a=p.process(),b=q.process();
    EXPECT_NEAR(a.command.position[0],b.command.position[0],1e-12);
    EXPECT_NEAR(a.command.velocity[0],b.command.velocity[0],1e-12);
  }
}

TEST_F(ForceTrajectoryProcessorTest, ShortIndependentHorizonDoesNotRequireThreeInputIntervals) {
  auto c=bufferedConfig();c.input_period_sec=.02;c.prediction_period_sec=.01;
  c.prediction_horizon_sec=.03;c.preview_buffer_margin_sec=0;
  int64_t now=1000000000000LL;auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("short_horizon"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();
  for(int i=0;i<4;++i)p.submit(stampedTarget(7000000000LL+i*12000000LL,.01*i));
  now+=20000000;EXPECT_GT(p.process().command.velocity[0],0.);
}

TEST_F(ForceTrajectoryProcessorTest, AdaptivePreviewMatchesKnownRampAcrossWindowChanges) {
  for (double prediction : {.01, .015, .02}) {
    for (int horizon_ms : {60, 65}) {
      SCOPED_TRACE(::testing::Message() << prediction << "/" << horizon_ms);
      auto c=bufferedConfig();c.input_period_sec=.02;c.prediction_period_sec=prediction;
      c.prediction_horizon_sec=horizon_ms*.001;
      int64_t now=1000000000000LL;
      auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
      TrajectoryProcessor p(c,clock,rclcpp::get_logger("adaptive_ramp"),[&]{return now;});
      p.submit(twoJointState());p.setActive(true);auto previous=p.process();
      const int initial_end=horizon_ms==60?80:100;
      auto push=[&](int ms) { p.submit(stampedTarget(7000000000LL+ms*1000000LL,.3*ms*.001)); };
      for(int ms=0;ms<=initial_end;ms+=20)push(ms);
      auto tuning=c.acceleration_mpc;tuning.dt2_ns=20000000;
      tuning.max_velocity=3;tuning.max_acceleration=30;
      force_control::AccelerationMpc expected_solver(tuning);
      force_control::PlanningState expected{0,0,0};double previous_a=0;
      auto tick=[&](int effective_ms) {
        force_control::ReferenceGrid grid;
        grid.time_ns=force_control::AccelerationMpc::predictionTimeGrid(
            0,effective_ms*1000000LL,std::llround(prediction*1e9),20000000);
        for(auto& t:grid.time_ns){t+=expected.time_ns;grid.q.push_back(.3*t*1e-9);grid.v.push_back(.3);}
        auto solution=expected_solver.solve(expected,grid,previous_a);
        ASSERT_EQ(solution.status,force_control::AccelerationMpcStatus::kSolved);
        now+=20000000;p.submit(twoJointState());auto out=p.process();
        ASSERT_EQ(out.command.position.size(),2U);
        EXPECT_NEAR(out.command.position[0],solution.next.q,1e-8);
        EXPECT_NEAR(out.command.velocity[0],solution.next.v,1e-8);
        EXPECT_NEAR(out.acceleration.value[0],solution.acceleration,1e-7);
        EXPECT_GT(out.command.velocity[0],0.);
        EXPECT_NEAR(out.command.position[1],-out.command.position[0],1e-8);
        EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+out.acceleration.value[0]*.02,1e-10);
        EXPECT_NEAR(out.command.position[0],previous.command.position[0]+previous.command.velocity[0]*.02+.0002*out.acceleration.value[0],1e-10);
        expected=solution.next;previous_a=solution.acceleration;previous=out;
      };
      tick(horizon_ms);tick(horizon_ms);
      if(horizon_ms==65)tick(60);
      tick(40);tick(20);
      // The cursor now equals the old endpoint. A callback before the next
      // process tick must extend that same epoch instead of forcing rebuffering.
      push(initial_end+20);tick(20);
      for(int ms=initial_end+40;ms<=initial_end+100;ms+=20)push(ms);
      tick(horizon_ms); // Restore the configured full horizon without reseeding.
    }
  }
}

TEST_F(ForceTrajectoryProcessorTest, AdaptivePreviewBrakesBelowOneControlPeriodAndRebuffers) {
  auto c=bufferedConfig();c.input_period_sec=.02;c.prediction_period_sec=.01;
  c.prediction_horizon_sec=.06;int64_t now=1000000000000LL;
  auto clock=std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  TrajectoryProcessor p(c,clock,rclcpp::get_logger("adaptive_exhaustion"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);auto previous=p.process();
  for(int ms=0;ms<=80;ms+=20)p.submit(stampedTarget(7000000000LL+ms*1000000LL,.3*ms*.001));
  auto tick=[&]() {
    now+=20000000;p.submit(twoJointState());auto out=p.process();
    EXPECT_NEAR(out.command.position[0],previous.command.position[0]+previous.command.velocity[0]*.02+.0002*out.acceleration.value[0],1e-10);
    EXPECT_NEAR(out.command.velocity[0],previous.command.velocity[0]+out.acceleration.value[0]*.02,1e-10);
    EXPECT_LE(std::abs(out.acceleration.value[0]),30.+1e-8);
    previous=out;return out;
  };
  for(int i=0;i<4;++i)EXPECT_GT(tick().command.velocity[0],0.);
  // 19.999999 ms is not enough even with a 10 ms prediction grid. No round-up
  // or extrapolation is allowed for the 20 ms actuator interval.
  p.submit(stampedTarget(7099999999LL,.03));
  const auto before=previous;auto stopped=tick();
  EXPECT_NEAR(stopped.acceleration.value[0],-before.command.velocity[0]/.02,1e-8);
  EXPECT_NEAR(stopped.command.velocity[0],0.,1e-10);
  EXPECT_GT(stopped.command.position[0],0.); // No jump back to measured zero.
  // A true shortage closes the epoch: new data must again span H + margin.
  for(int ms=120;ms<=200;ms+=20) {
    p.submit(stampedTarget(7000000000LL+ms*1000000LL,.3*ms*.001));
    auto out=tick();
    if(ms<200)EXPECT_NEAR(out.command.velocity[0],0.,1e-10);
    else EXPECT_GT(out.command.velocity[0],0.);
  }
}

}  // namespace

namespace {
trajectory_msgs::msg::JointTrajectory batchTarget(int origin_ms=0, double shift=0) {
  auto m=twoJointTarget(0,0); m.points.clear();
  m.header.stamp.sec=100+origin_ms/1000; m.header.stamp.nanosec=(origin_ms%1000)*1000000;
  for (int t=0;t<=1000;t+=20) {
    trajectory_msgs::msg::JointTrajectoryPoint p;
    p.time_from_start.sec=100+(origin_ms+t)/1000;
    p.time_from_start.nanosec=((origin_ms+t)%1000)*1000000;
    p.positions={shift+.1*t/1000.0,-shift-.1*t/1000.0};m.points.push_back(p);
  }
  return m;
}
force_control::TrajectoryConfig batchConfig() {
  auto c=accelerationConfig();c.sample_time_mode="timestamp_buffered";
  c.prediction_period_sec=.02;c.prediction_horizon_sec=.04;
  c.body_state_timeout_sec=.1;
  for(auto& g:c.active_groups)g.target_timeout_sec=.3;
  c.acceleration_mpc.time_limit_sec=.05;
  return c;
}
}
TEST_F(ForceTrajectoryProcessorTest, BatchLongTrajectoryOutlivesReceiptWatchdog) {
  std::int64_t now=1000000000;
  TrajectoryProcessor p(batchConfig(),std::make_shared<rclcpp::Clock>(),rclcpp::get_logger("batch"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();ASSERT_TRUE(p.submitBatch(batchTarget()));
  ASSERT_TRUE(p.batchTimePastEndSec());EXPECT_LT(*p.batchTimePastEndSec(),-.9);
  TrajectoryProcessor::Output out;
  for(int i=0;i<75;++i) { now+=20000000;p.submit(twoJointState());out=p.process(); }
  EXPECT_NEAR(out.command.position[0],.1,.005);EXPECT_NEAR(out.command.velocity[0],0,.02);
  ASSERT_TRUE(p.batchTimePastEndSec());EXPECT_GT(*p.batchTimePastEndSec(),.4);
}
TEST_F(ForceTrajectoryProcessorTest, BatchAbsolutePointTimesIgnorePublicationHeaderAndPreserveOverlap) {
  auto m=batchTarget();
  m.header.stamp.sec=1792749398; m.header.stamp.nanosec=570593000;
  for(std::size_t i=0;i<m.points.size();++i) {
    const std::int64_t time=1792749398530676000LL+std::int64_t(i)*33333333;
    m.points[i].time_from_start.sec=time/1000000000;
    m.points[i].time_from_start.nanosec=time%1000000000;
  }
  force_control::TimedTrajectoryBatch first,next;std::string error;
  ASSERT_TRUE(force_control::decodeTrajectoryBatch(m,4096,first,error));
  EXPECT_EQ(first.times.front(),1792749398530676000LL);
  m.header.stamp.sec+=3; m.header.stamp.nanosec+=7000000;
  for(auto& pt:m.points) pt.time_from_start.sec+=3;
  ASSERT_TRUE(force_control::decodeTrajectoryBatch(m,4096,next,error));
  EXPECT_EQ(next.times.front()-first.times.front(),3000000000LL);
  // A second publication of the same points must not translate their curve.
  m.header.stamp.nanosec+=60000000;
  force_control::TimedTrajectoryBatch repeated;
  ASSERT_TRUE(force_control::decodeTrajectoryBatch(m,4096,repeated,error));
  EXPECT_EQ(next.times,repeated.times);
  m.points.front().time_from_start=builtin_interfaces::msg::Duration();
  EXPECT_FALSE(force_control::decodeTrajectoryBatch(m,4096,repeated,error));
  EXPECT_EQ(error,"nonzero_absolute_point_time_required");
}
TEST_F(ForceTrajectoryProcessorTest, BatchReferenceTraceRecordsActualGridAndStopsAtLifetimeCap) {
  auto c=batchConfig();
  const auto path=std::filesystem::temp_directory_path()/
      ("batch_reference_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".csv");
  c.reference_trace_path=path.string();c.reference_trace_max_rows=12;c.reference_trace_stride=2;
  std::int64_t now=1000000000;
  {
    TrajectoryProcessor p(c,std::make_shared<rclcpp::Clock>(),rclcpp::get_logger("trace"),[&]{return now;});
    p.submit(twoJointState());p.setActive(true);(void)p.process();ASSERT_TRUE(p.submitBatch(batchTarget()));
    for(int k=0;k<30;++k) { now+=20000000;p.submit(twoJointState());(void)p.process(); }
    // A new epoch must not reopen the file or reset its row budget.
    p.setActive(false);p.setActive(true);now+=20000000;p.submit(twoJointState());(void)p.process();
    ASSERT_TRUE(p.submitBatch(batchTarget()));
    for(int k=0;k<10;++k) { now+=20000000;p.submit(twoJointState());(void)p.process(); }
  }
  std::ifstream file(path);std::string line;ASSERT_TRUE(std::getline(file,line));
  EXPECT_NE(line.find("source_ns,ref_q,ref_v"),std::string::npos);
  std::size_t count=0;
  while(std::getline(file,line)) {
    std::istringstream stream(line);std::vector<std::string> cells;std::string cell;
    while(std::getline(stream,cell,',')) cells.push_back(cell);
    ASSERT_EQ(cells.size(),17u);
    EXPECT_EQ(std::stoll(cells[1])%2,0);
    const auto phase=std::stoll(cells[4]),sample=std::stoll(cells[8]);
    EXPECT_EQ(std::stoll(cells[7]),phase+20000000);
    EXPECT_EQ(sample-phase,std::int64_t(count%3)*20000000);
    EXPECT_EQ(std::stoll(cells[9]),100000000000LL+sample);
    EXPECT_TRUE(std::isfinite(std::stod(cells[10])));
    EXPECT_TRUE(std::isfinite(std::stod(cells[13])));
    ++count;
  }
  EXPECT_EQ(count,12u);std::filesystem::remove(path);
}
TEST_F(ForceTrajectoryProcessorTest, BatchInvalidSiblingAndMissingCandidateAreAtomic) {
  std::int64_t now=1000000000;
  auto clock=std::make_shared<rclcpp::Clock>();
  TrajectoryProcessor a(batchConfig(),clock,rclcpp::get_logger("batch_a"),[&]{return now;});
  TrajectoryProcessor b(batchConfig(),clock,rclcpp::get_logger("batch_b"),[&]{return now;});
  for(auto* p:{&a,&b}){p->submit(twoJointState());p->setActive(true);(void)p->process();ASSERT_TRUE(p->submitBatch(batchTarget()));}
  for(int i=0;i<5;++i){now+=20000000;for(auto* p:{&a,&b}){p->submit(twoJointState());(void)p->process();}}
  EXPECT_FALSE(a.submitBatch(batchTarget(40,.2),[]{return false;}));
  auto bad=batchTarget(40,.2);bad.points[7].positions[1]=NAN;EXPECT_FALSE(a.submitBatch(bad));
  bad=batchTarget();bad.points.resize(3);EXPECT_FALSE(a.submitBatch(bad));
  for(int i=0;i<10;++i){now+=20000000; a.submit(twoJointState());b.submit(twoJointState());
    auto x=a.process(),y=b.process();EXPECT_NEAR(x.command.position[0],y.command.position[0],1e-10);}
}
TEST_F(ForceTrajectoryProcessorTest, BatchSharedClockAndUpdateDoNotResetCommandState) {
  std::int64_t now=1000000000;
  TrajectoryProcessor p(batchConfig(),std::make_shared<rclcpp::Clock>(),rclcpp::get_logger("batch"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();ASSERT_TRUE(p.submitBatch(batchTarget()));
  now+=20000000;p.submit(twoJointState());auto before=p.process();
  ASSERT_TRUE(p.submitBatch(batchTarget(0,.5)));
  auto same_tick=p.process();EXPECT_DOUBLE_EQ(before.command.position[0],same_tick.command.position[0]);
  now+=20000000;p.submit(twoJointState());auto after=p.process();
  EXPECT_LE(std::abs(after.command.velocity[0]-before.command.velocity[0]),30*.02+1e-5);
  EXPECT_LE(std::abs(after.acceleration.value[0]),30+1e-5);
}
TEST_F(ForceTrajectoryProcessorTest, BatchFeedbackRecoveryRequiresFreshBatch) {
  std::int64_t now=1000000000;
  TrajectoryProcessor p(batchConfig(),std::make_shared<rclcpp::Clock>(),rclcpp::get_logger("batch"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();ASSERT_TRUE(p.submitBatch(batchTarget()));
  now+=20000000; auto invalid=twoJointState();invalid.position[0]=NAN;p.submit(invalid);
  EXPECT_TRUE(std::isnan(p.process().command.position[0]));
  EXPECT_FALSE(p.submitBatch(batchTarget(40)));
  now+=20000000;p.submit(twoJointState());(void)p.process();ASSERT_TRUE(p.submitBatch(batchTarget(60)));
}
TEST_F(ForceTrajectoryProcessorTest, BatchRejectsDuplicateTimesAndZeroClock) {
  std::int64_t now=1000000000;
  TrajectoryProcessor p(batchConfig(),std::make_shared<rclcpp::Clock>(),rclcpp::get_logger("batch"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();
  auto m=batchTarget();m.points[3].time_from_start=m.points[2].time_from_start;EXPECT_FALSE(p.submitBatch(m));
  m=batchTarget();m.header.stamp=builtin_interfaces::msg::Time();EXPECT_FALSE(p.submitBatch(m));
  m=batchTarget();m.points[3].positions.resize(1);EXPECT_FALSE(p.submitBatch(m));
  EXPECT_TRUE(p.submitBatch(batchTarget()));
}

TEST_F(ForceTrajectoryProcessorTest, BatchRosPipelineMatchesCubicAndMpcOfflineReplay) {
  using namespace force_control;
  std::int64_t now=1000000000;
  auto config=batchConfig();
  TrajectoryProcessor p(config,std::make_shared<rclcpp::Clock>(),rclcpp::get_logger("batch_parity"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();
  BatchTrajectory reference;std::vector<PositionKnot> knots;
  auto packet=batchTarget();for(std::size_t i=0;i<packet.points.size();++i)knots.push_back({std::int64_t(i)*20000000,packet.points[i].positions[0]});
  ASSERT_TRUE(reference.initialize(knots));ASSERT_TRUE(p.submitBatch(packet));
  auto tuning=config.acceleration_mpc;tuning.dt2_ns=20000000;tuning.max_velocity=3;tuning.max_acceleration=30;
  AccelerationMpc solver(tuning);PlanningState state;double previous=0;
  for(int tick=0;tick<80;++tick) {
    if(tick==10 || tick==20 || tick==30) {
      packet=batchTarget(tick*20-40,tick==20 ? -.1 : .15);
      knots.clear();
      for(std::size_t i=0;i<packet.points.size();++i)
        knots.push_back({std::int64_t(tick*20-40)*1000000+std::int64_t(i)*20000000,packet.points[i].positions[0]});
      ASSERT_TRUE(reference.replaceFuture(knots,20000000).accepted);ASSERT_TRUE(p.submitBatch(packet));
    }
    ASSERT_TRUE(reference.advanceTo(state.time_ns));
    ReferenceGrid grid;grid.time_ns=solver.predictionTimeGrid(state.time_ns,state.time_ns+40000000,20000000,20000000);
    for(auto time:grid.time_ns){ReferenceSample sample;ASSERT_TRUE(reference.sample(time,sample));grid.q.push_back(sample.q);grid.v.push_back(sample.v);}
    auto result=solver.solve(state,grid,previous);ASSERT_EQ(result.status,AccelerationMpcStatus::kSolved);
    state=result.next;previous=result.acceleration;reference.freezeThrough(state.time_ns);
    now+=20000000;p.submit(twoJointState());auto out=p.process();
    EXPECT_NEAR(out.command.position[0],state.q,1e-9);
    EXPECT_NEAR(out.command.velocity[0],state.v,1e-8);
    EXPECT_NEAR(out.acceleration.value[0],previous,1e-7);
  }
}

TEST_F(ForceTrajectoryProcessorTest, ExplicitBatchStopBrakesIntegratedStateWithoutJump) {
  std::int64_t now=1000000000;auto c=batchConfig();
  TrajectoryProcessor p(c,std::make_shared<rclcpp::Clock>(),rclcpp::get_logger("batch_stop"),[&]{return now;});
  p.submit(twoJointState());p.setActive(true);(void)p.process();ASSERT_TRUE(p.submitBatch(batchTarget(0,.5)));
  TrajectoryProcessor::Output before;
  for(int i=0;i<6;++i){now+=20000000;p.submit(twoJointState());before=p.process();}
  EXPECT_GT(before.command.velocity[0],0);
  p.requestBatchStop();auto same_tick=p.process();EXPECT_DOUBLE_EQ(same_tick.command.position[0],before.command.position[0]);
  for(int i=0;i<20;++i) {
    now+=20000000;p.submit(twoJointState());auto out=p.process();
    EXPECT_NEAR(out.command.position[0],before.command.position[0]+.02*before.command.velocity[0]+.0002*out.acceleration.value[0],1e-10);
    EXPECT_LE(std::abs(out.command.velocity[0]),std::abs(before.command.velocity[0])+1e-10);
    before=out;
  }
  EXPECT_TRUE(p.batchStopComplete());EXPECT_NEAR(before.command.velocity[0],0,1e-10);
}

TEST_F(ForceTrajectoryProcessorTest, BatchPartialJointSelectionIgnoresUncontrolledFeedbackAndRetainsClock) {
  auto c=batchConfig();c.batch_joint_selection=true;
  std::int64_t now=1000000000;
  TrajectoryProcessor p(c,std::make_shared<rclcpp::Clock>(),rclcpp::get_logger("nan_batch"),[&]{return now;});
  auto feedback=twoJointState();feedback.position[0]=NAN;
  p.submit(feedback);p.setActive(true);(void)p.process();
  auto packet=batchTarget();for(auto& point:packet.points)point.positions[0]=NAN;
  ASSERT_TRUE(p.submitBatch(packet));
  now+=20000000;p.submit(feedback);auto before=p.process();
  ASSERT_EQ(before.command.name,std::vector<std::string>({"j2"}));
  EXPECT_LT(before.command.position[0],0);EXPECT_TRUE(before.reference.partial_targets);
  auto update=batchTarget(0,.1);for(auto& point:update.points)point.positions[0]=NAN;
  ASSERT_TRUE(p.submitBatch(update));
  auto same=p.process();EXPECT_EQ(before.command.position,same.command.position);
  // A former uncontrolled joint can join at the current playback clock.
  now+=20000000;feedback=twoJointState();p.submit(feedback);(void)p.process();
  ASSERT_TRUE(p.submitBatch(batchTarget(0,.1)));
  now+=20000000;p.submit(feedback);auto joined=p.process();
  ASSERT_EQ(joined.command.name,std::vector<std::string>({"j1","j2"}));
  for(double q:joined.command.position)EXPECT_TRUE(std::isfinite(q));
  // NaN releases a selected joint without blocking a valid overlapping update.
  ASSERT_TRUE(p.submitBatch(update));
  now+=20000000;p.submit(feedback);auto released=p.process();
  ASSERT_EQ(released.command.name,std::vector<std::string>({"j2"}));
  EXPECT_TRUE(std::isfinite(released.command.position[0]));
  // An all-uncontrolled packet is ignored and does not wipe the running curve.
  for(auto& point:update.points)point.positions[1]=NAN;
  EXPECT_FALSE(p.submitBatch(update));
  now+=20000000;p.submit(feedback);auto retained=p.process();
  EXPECT_EQ(retained.command.name,released.command.name);
  EXPECT_TRUE(std::isfinite(retained.command.position[0]));
}
