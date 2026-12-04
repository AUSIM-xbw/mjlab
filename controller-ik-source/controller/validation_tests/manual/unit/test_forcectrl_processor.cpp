#include "force_control/forcectrl_processor.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

std::vector<std::string> armJoints() {
  std::vector<std::string> joints;
  for (const char side : {'L', 'R'}) {
    for (int i = 1; i <= 7; ++i) {
      joints.push_back(std::string(1, side) + "arm" + std::to_string(i) + "_Joint");
    }
  }
  return joints;
}

force_control::ForcectrlConfig enabledConfig(const std::string& mode = "gravity") {
  force_control::ForcectrlConfig config;
  config.enabled = true;
  config.dynamics_mode = mode;
  config.urdf_path = FORCE_TEST_URDF;
  config.context_joints.clear();
  config.body_state_timeout_sec = 0.5;
  return config;
}

sensor_msgs::msg::JointState completeArmFrame() {
  sensor_msgs::msg::JointState frame;
  frame.name = armJoints();
  frame.position.assign(frame.name.size(), 0.0);
  frame.velocity.assign(frame.name.size(), 0.0);
  frame.effort.assign(frame.name.size(), 0.0);
  return frame;
}

TEST(ForcectrlProcessorTest, DisabledProcessorIsStrictBypass) {
  force_control::ForcectrlConfig config;
  config.enabled = false;
  force_control::ForcectrlProcessor processor(config);

  sensor_msgs::msg::JointState command;
  command.header.frame_id = "preserve";
  command.name = {"Larm1_Joint", "Waist1_Joint"};
  command.position = {1.0, 2.0};
  command.velocity = {3.0, 4.0};
  command.effort = {5.0, std::numeric_limits<double>::quiet_NaN()};
  const auto before = command;

  force_control::BodyCmdAux aux;
  aux.acceleration.name = command.name;
  aux.acceleration.acceleration = {6.0, 7.0};
  processor.observeBodyState(command);
  processor.process(command, aux);

  EXPECT_EQ(command.header.frame_id, before.header.frame_id);
  EXPECT_EQ(command.name, before.name);
  EXPECT_EQ(command.position, before.position);
  EXPECT_EQ(command.velocity, before.velocity);
  ASSERT_EQ(command.effort.size(), before.effort.size());
  EXPECT_DOUBLE_EQ(command.effort[0], before.effort[0]);
  EXPECT_TRUE(std::isnan(command.effort[1]));
}

TEST(ForcectrlProcessorTest, DisabledProcessorDoesNotNormalizeMalformedCommand) {
  force_control::ForcectrlConfig config;
  force_control::ForcectrlProcessor processor(config);
  sensor_msgs::msg::JointState command;
  command.name = {"Larm1_Joint"};
  command.position = {};
  command.velocity = {1.0, 2.0};
  command.effort = {};

  processor.process(command, {});

  EXPECT_TRUE(command.position.empty());
  EXPECT_EQ(command.velocity, std::vector<double>({1.0, 2.0}));
  EXPECT_TRUE(command.effort.empty());
}

TEST(ForcectrlProcessorTest, MissingStateFailsClosedOnlyArmEffort) {
  force_control::ForcectrlProcessor processor(enabledConfig());
  auto command = completeArmFrame();
  command.name.push_back("Waist1_Joint");
  command.position.push_back(0.25);
  command.velocity.push_back(0.5);
  command.effort.push_back(7.0);

  processor.process(command, {});

  for (std::size_t i = 0; i < 14U; ++i) EXPECT_TRUE(std::isnan(command.effort[i]));
  EXPECT_DOUBLE_EQ(command.position.back(), 0.25);
  EXPECT_DOUBLE_EQ(command.velocity.back(), 0.5);
  EXPECT_DOUBLE_EQ(command.effort.back(), 7.0);
}

TEST(ForcectrlProcessorTest, GravityModePreservesKinematicsAndFillsFiniteBoundedEffort) {
  force_control::ForcectrlProcessor processor(enabledConfig());
  const auto state = completeArmFrame();
  processor.observeBodyState(state);
  auto command = state;
  command.position.assign(command.name.size(), 0.1);
  command.velocity.assign(command.name.size(), 0.2);
  const auto names_before = command.name;
  const auto positions_before = command.position;
  const auto velocities_before = command.velocity;

  processor.process(command, {});

  EXPECT_EQ(command.name, names_before);
  EXPECT_EQ(command.position, positions_before);
  EXPECT_EQ(command.velocity, velocities_before);
  ASSERT_EQ(command.effort.size(), command.name.size());
  for (const double effort : command.effort) {
    EXPECT_TRUE(std::isfinite(effort));
    EXPECT_LE(std::abs(effort), 20.0);
  }
}

TEST(ForcectrlProcessorTest, PartialAccelerationFrameIsolatesAffectedArm) {
  force_control::ForcectrlProcessor processor(enabledConfig("full_dynamics"));
  auto state = completeArmFrame();
  processor.observeBodyState(state);
  auto command = state;
  force_control::BodyCmdAux aux;
  aux.acceleration.name = {"Larm1_Joint"};
  aux.acceleration.acceleration = {0.0};

  processor.process(command, aux);

  for (std::size_t i = 0; i < 7U; ++i) EXPECT_TRUE(std::isnan(command.effort[i]));
  for (std::size_t i = 7U; i < 14U; ++i) EXPECT_TRUE(std::isfinite(command.effort[i]));
}

force_control::ForcectrlConfig trackingConfig() {
  auto c=enabledConfig("full_dynamics");
  c.computed_torque_enabled=true;
  for (const auto& joint:armJoints()) c.joint_gains[joint]={25,10,20};
  return c;
}

force_control::BodyCmdAux trackingFrame(
    const sensor_msgs::msg::JointState& command, std::int64_t now, double acceleration=0) {
  force_control::BodyCmdAux aux;
  aux.tracking_reference_required=true;
  aux.tracking_reference=force_control::ForceControlFrame{
    1,1,now,now+10000000,command.name,command.position,command.velocity,
    std::vector<double>(command.name.size(),acceleration)};
  return aux;
}

TEST(ForcectrlProcessorTest, TrackingUsesYamlStyleGainsAndPreservesTargetPositionVelocity) {
  auto config=trackingConfig();
  config.joint_gains["Larm1_Joint"]={40,5,20};
  std::int64_t now=1000000000;
  force_control::ForcectrlProcessor p(config,[&]{return now;});
  auto state=completeArmFrame();
  p.observeBodyState(state);
  auto command=state;
  command.position.assign(14,.01);
  command.velocity.assign(14,.02);
  const auto original=command;
  auto aux=trackingFrame(command,now,1);
  force_control::ForceTorqueDiagnostics diagnostics;
  p.process(command,aux,&diagnostics);
  EXPECT_EQ(command.position,original.position);
  EXPECT_EQ(command.velocity,original.velocity);
  ASSERT_EQ(diagnostics.joints.size(),14U);
  for (const auto& d:diagnostics.joints) {
    EXPECT_NEAR(d.a_command,d.name=="Larm1_Joint"?1.5:1.45,1e-12);
    EXPECT_TRUE(std::isfinite(d.torque_command));
    EXPECT_LE(std::abs(d.torque_command),20);
  }
}

TEST(ForcectrlProcessorTest, IntegralAccumulatesPerTickAndClampsBeforeAcceleration) {
  const std::int64_t now = 1000000000;
  auto config = trackingConfig();
  auto& gains = config.joint_gains.at("Larm1_Joint");
  gains = {0, 0, 1.5};
  gains.ki = 4;
  gains.iq_min = -0.25;
  gains.iq_max = 0.5;
  force_control::ForcectrlProcessor controller(config, [&] { return now; });
  auto command = completeArmFrame();
  controller.observeBodyState(command);
  force_control::ForceTorqueDiagnostics diagnostics;
  auto tick = [&](double error, double expected_raw, double expected_command) {
    command.position[0] = error;
    controller.process(command, trackingFrame(command, now), &diagnostics);
    ASSERT_EQ(diagnostics.joints.size(), 14U);
    EXPECT_DOUBLE_EQ(diagnostics.joints[0].a_unlimited, expected_raw);
    EXPECT_DOUBLE_EQ(diagnostics.joints[0].a_command, expected_command);
    EXPECT_DOUBLE_EQ(diagnostics.joints[1].a_command, 0);
  };
  tick(0.25, 1, 1);
  tick(0.25, 2, 1.5);
  tick(0.5, 2, 1.5);
  tick(0, 2, 1.5);
  tick(-0.25, 1, 1);
  tick(-1, -1, -1);
  tick(0.25, 0, 0);
  tick(0.25, 1, 1);
  controller.resetReference();
  tick(0, 0, 0);
}

TEST(ForcectrlProcessorTest, IntegralCommitsOnlySuccessfulArmOnFallback) {
  const std::int64_t now = 1000000000;
  auto config = trackingConfig();
  for (auto& [name, gains] : config.joint_gains) {
    gains = {0, 0, 20};
    gains.ki = 1;
  }
  config.joint_gains.at("Rarm7_Joint").kd = 2;
  force_control::ForcectrlProcessor controller(config, [&] { return now; });
  auto command = completeArmFrame();
  controller.observeBodyState(command);
  command.position.assign(14, 0.25);
  // Late overflow after the left arm has already been evaluated in the full model.
  command.velocity.back() = std::numeric_limits<double>::max();
  force_control::ForceTorqueDiagnostics diagnostics;
  controller.process(command, trackingFrame(command, now), &diagnostics);
  ASSERT_EQ(diagnostics.joints.size(), 7U);
  for (const auto& joint : diagnostics.joints) EXPECT_DOUBLE_EQ(joint.a_command, 0.25);
  command.velocity.back() = 0;
  controller.process(command, trackingFrame(command, now), &diagnostics);
  ASSERT_EQ(diagnostics.joints.size(), 14U);
  for (const auto& joint : diagnostics.joints) {
    EXPECT_DOUBLE_EQ(joint.a_command, joint.name.front() == 'L' ? 0.5 : 0.25);
  }
}

TEST(ForcectrlProcessorTest, PartialTargetExcludesStoredIntegralOfOmittedJointFromRnea) {
  const std::int64_t now = 1000000000;
  auto config = trackingConfig();
  config.urdf_path = FORCE_COUPLED_URDF;
  auto& gains = config.joint_gains.at("Larm2_Joint");
  gains.ki = 4;
  force_control::ForcectrlProcessor controller(config, [&] { return now; });
  force_control::ForcectrlProcessor fresh(config, [&] { return now; });
  auto state = completeArmFrame();
  controller.observeBodyState(state);
  fresh.observeBodyState(state);

  auto full = state;
  full.position[1] = 0.25;
  controller.process(full, trackingFrame(full, now));
  sensor_msgs::msg::JointState partial;
  partial.name = {"Larm1_Joint"};
  partial.position = {0.1};
  partial.velocity = {0.0};
  auto reference = trackingFrame(partial, now);
  reference.tracking_reference->partial_targets = true;
  auto baseline = partial;
  fresh.process(baseline, reference);
  controller.process(partial, reference);
  ASSERT_TRUE(std::isfinite(baseline.effort[0]));
  EXPECT_NEAR(partial.effort[0], baseline.effort[0], 1e-12);

  force_control::ForceTorqueDiagnostics diagnostics;
  controller.process(state, trackingFrame(state, now), &diagnostics);
  ASSERT_EQ(diagnostics.joints.size(), 14U);
  EXPECT_DOUBLE_EQ(diagnostics.joints[1].a_command, 1.0);
}

TEST(ForcectrlProcessorTest, TrackingRejectsMissingOrInconsistentReference) {
  std::int64_t now=1000000000;
  force_control::ForcectrlProcessor p(trackingConfig(),[&]{return now;});
  auto state=completeArmFrame(); p.observeBodyState(state);
  for(int mode=0;mode<3;++mode) {
    auto command=state;
    auto aux=trackingFrame(command,now);
    if(mode==0) aux.tracking_reference.reset();
    if(mode==1) command.position[0]=.2;
    if(mode==2) aux.tracking_reference->name[1]=aux.tracking_reference->name[0];
    p.process(command,aux);
    for(double effort:command.effort) EXPECT_TRUE(std::isnan(effort)) << mode;
  }
}

TEST(ForcectrlProcessorTest, TrackingClampsCorrectedAccelerationAndIsolatesNanArm) {
  std::int64_t now=1000000000;
  force_control::ForcectrlProcessor p(trackingConfig(),[&]{return now;});
  auto state=completeArmFrame(); p.observeBodyState(state);
  auto command=state; command.position.assign(14,1);
  auto aux=trackingFrame(command,now,19);
  force_control::ForceTorqueDiagnostics diagnostics;
  p.process(command,aux,&diagnostics);
  ASSERT_EQ(diagnostics.joints.size(),14U);
  for(const auto& d:diagnostics.joints) {
    EXPECT_DOUBLE_EQ(d.a_unlimited,44);
    EXPECT_DOUBLE_EQ(d.a_command,20);
    EXPECT_LE(std::abs(d.torque_command),20);
  }
  aux.tracking_reference->acceleration[0]=std::numeric_limits<double>::quiet_NaN();
  p.process(command,aux,&diagnostics);
  for(int i=0;i<7;++i) EXPECT_TRUE(std::isnan(command.effort[i]));
  for(int i=7;i<14;++i) EXPECT_TRUE(std::isfinite(command.effort[i]));
  EXPECT_EQ(diagnostics.joints.size(),7U);
}

TEST(ForcectrlProcessorTest, TrackingRejectsOldSequenceAndStaleMeasuredState) {
  std::int64_t now=1000000000;
  auto config=trackingConfig(); config.max_tracking_state_age_sec=.05;
  force_control::ForcectrlProcessor p(config,[&]{return now;});
  auto command=completeArmFrame();p.observeBodyState(command);
  auto aux=trackingFrame(command,now);
  aux.tracking_reference->sequence=10;p.process(command,aux);
  EXPECT_TRUE(std::isfinite(command.effort[0]));
  aux.tracking_reference->sequence=9;p.process(command,aux);
  EXPECT_TRUE(std::isnan(command.effort[0]));
  now+=60000000;
  aux=trackingFrame(command,now);aux.tracking_reference->sequence=11;
  p.process(command,aux);
  EXPECT_TRUE(std::isnan(command.effort[0]));
}

TEST(ForcectrlProcessorTest, TrackingRequiresEveryJointGainAtConstruction) {
  auto config=trackingConfig(); config.joint_gains.erase("Rarm7_Joint");
  EXPECT_THROW(force_control::ForcectrlProcessor p(config),std::invalid_argument);
}

TEST(ForcectrlProcessorTest, StopReferenceResetAllowsHoldThenNormalProducerFrames) {
  std::int64_t now = 1000000000;
  force_control::ForcectrlProcessor p(trackingConfig(), [&] { return now; });
  auto state = completeArmFrame(); p.observeBodyState(state);
  auto command = state;
  auto aux = trackingFrame(command, now);
  aux.tracking_reference->epoch = 10;
  p.process(command, aux);
  ASSERT_TRUE(std::isfinite(command.effort[0]));
  p.resetReference();
  aux.tracking_reference->epoch = 0; // The controller's fresh zero-v/a hold producer.
  p.process(command, aux);
  for (double effort : command.effort) EXPECT_TRUE(std::isfinite(effort));
  aux.tracking_reference->epoch = 11;
  p.process(command, aux);
  for (double effort : command.effort) EXPECT_TRUE(std::isfinite(effort));
}

TEST(ForcectrlProcessorTest, NanFeedbackKeepsLastValidStateUntilFiftyMsAndIsolatesExpiredArm) {
  std::int64_t now=1000000000;
  auto config=trackingConfig(); config.body_state_timeout_sec=.05;
  force_control::ForcectrlProcessor p(config,[&]{return now;});
  auto measured=completeArmFrame();p.observeBodyState(measured);
  measured.position[0]=NAN;
  for (int i=1;i<=3;++i) {
    now+=20000000;p.observeBodyState(measured);
    auto command=completeArmFrame();p.process(command,trackingFrame(command,now));
    for (int j=0;j<7;++j) EXPECT_EQ(std::isfinite(command.effort[j]),i<3);
    for (int j=7;j<14;++j) EXPECT_TRUE(std::isfinite(command.effort[j]));
  }
}

TEST(ForcectrlProcessorTest, PartialFeedbackCannotRefreshUnmentionedArm) {
  std::int64_t now=1000000000;
  auto config=trackingConfig(); config.body_state_timeout_sec=.05;
  force_control::ForcectrlProcessor p(config,[&]{return now;});
  auto measured=completeArmFrame();p.observeBodyState(measured);
  measured.name.erase(measured.name.begin(),measured.name.begin()+7);
  measured.position.resize(7);measured.velocity.resize(7);measured.effort.resize(7);
  now+=60000000;p.observeBodyState(measured);
  auto command=completeArmFrame();p.process(command,trackingFrame(command,now));
  for (int i=0;i<7;++i) EXPECT_TRUE(std::isnan(command.effort[i]));
  for (int i=7;i<14;++i) EXPECT_TRUE(std::isfinite(command.effort[i]));
}

TEST(ForcectrlProcessorTest, SortedCommandStillUsesReferenceAndGainsByJointName) {
  std::int64_t now=1000000000;
  auto config=trackingConfig();
  config.joint_gains["Rarm4_Joint"].kp=42;
  force_control::ForcectrlProcessor p(config,[&]{return now;});
  auto state=completeArmFrame();p.observeBodyState(state);
  auto command=state;
  for(int i=0;i<14;++i) { command.position[i]=.001*i;command.velocity[i]=-.002*i; }
  const auto aux=trackingFrame(command,now,.3);
  p.process(command,aux);
  const auto expected=command.effort;
  std::reverse(command.name.begin(),command.name.end());
  std::reverse(command.position.begin(),command.position.end());
  std::reverse(command.velocity.begin(),command.velocity.end());
  p.process(command,aux);
  for(int i=0;i<14;++i) EXPECT_DOUBLE_EQ(command.effort[i],expected[13-i]);
}

}  // namespace

TEST(ForcectrlProcessorTest, BatchPartialTargetsComputeOnlySelectedJointTorque) {
  std::int64_t now=1000000000;
  force_control::ForcectrlProcessor p(trackingConfig(),[&]{return now;});
  auto state=completeArmFrame();state.position.assign(14,.12);state.velocity.assign(14,.04);
  p.observeBodyState(state);
  auto full=state;full.position[1]+=.01;full.velocity[1]+=.02;
  auto full_aux=trackingFrame(full,now);full_aux.tracking_reference->acceleration[1]=.2;
  p.process(full,full_aux);
  ASSERT_TRUE(std::isfinite(full.effort[1]));
  sensor_msgs::msg::JointState partial;
  partial.name={full.name[1]};partial.position={full.position[1]};partial.velocity={full.velocity[1]};partial.effort={0};
  auto aux=trackingFrame(partial,now,.2);aux.tracking_reference->partial_targets=true;
  force_control::ForceTorqueDiagnostics diagnostics;
  p.process(partial,aux,&diagnostics);
  ASSERT_EQ(partial.name.size(),1u);ASSERT_EQ(diagnostics.joints.size(),1u);
  EXPECT_EQ(diagnostics.joints[0].name,"Larm2_Joint");
  EXPECT_NEAR(partial.effort[0],full.effort[1],1e-10);
  // Production pads omitted joints before force postprocessing. These padding
  // entries must not turn a partial valid command into an invalid whole arm.
  auto padded=completeArmFrame();
  padded.position.assign(14,NAN);padded.velocity.assign(14,NAN);padded.effort.assign(14,NAN);
  padded.position[1]=partial.position[0];padded.velocity[1]=partial.velocity[0];
  p.process(padded,aux,&diagnostics);
  EXPECT_NEAR(padded.effort[1],full.effort[1],1e-10);
  for(std::size_t i=0;i<14;++i)if(i!=1)EXPECT_TRUE(std::isnan(padded.effort[i]));
  // This capability never turns an invalid SELECTED acceleration into zero.
  aux.tracking_reference->acceleration[0]=NAN;
  p.process(partial,aux);
  EXPECT_TRUE(std::isnan(partial.effort[0]));
}

TEST(ForcectrlProcessorTest, NanFeedbackKeepsLastValidStateUntilConfiguredOneHundredMsAndIsolatesExpiredArm) {
  std::int64_t now=1000000000;
  auto config=trackingConfig(); config.body_state_timeout_sec=.1;
  force_control::ForcectrlProcessor p(config,[&]{return now;});
  auto measured=completeArmFrame();p.observeBodyState(measured);
  measured.position[0]=NAN;
  for (int i=1;i<=6;++i) {
    now+=20000000;p.observeBodyState(measured);
    auto command=completeArmFrame();p.process(command,trackingFrame(command,now));
    for (int j=0;j<7;++j) EXPECT_EQ(std::isfinite(command.effort[j]),i<=5);
    for (int j=7;j<14;++j) EXPECT_TRUE(std::isfinite(command.effort[j]));
  }
}

TEST(ForcectrlProcessorTest, ValidFeedbackGapOverFiftyMsStillProducesTorqueWithinConfiguredTimeout) {
  std::int64_t now=1000000000;
  auto config=trackingConfig();
  config.body_state_timeout_sec=.1;config.max_tracking_state_age_sec=.1;
  force_control::ForcectrlProcessor p(config,[&]{return now;});
  auto measured=completeArmFrame();p.observeBodyState(measured);
  now+=80000000;
  auto command=measured;p.process(command,trackingFrame(command,now));
  for (double effort:command.effort) EXPECT_TRUE(std::isfinite(effort));
  now+=21000000;
  command=measured;p.process(command,trackingFrame(command,now));
  for (double effort:command.effort) EXPECT_TRUE(std::isnan(effort));
}

namespace {

force_control::ForcectrlConfig waistTrackingConfig() {
  auto config=trackingConfig();
  config.urdf_path=FORCE_COUPLED_URDF;
  config.context_joints={"Waist1_Joint","Waist2_Joint","Waist3_Joint"};
  config.residual_compensation.enabled=false;
  for (const auto& joint:armJoints()) config.joint_gains[joint]={0,0,20};
  return config;
}

sensor_msgs::msg::JointState measuredArmsAndWaist() {
  auto state=completeArmFrame();
  for (std::size_t i=0;i<14;++i) {
    state.position[i]=.02*(static_cast<int>(i%3)-1);
    state.velocity[i]=.01*(static_cast<int>(i%5)-2);
  }
  for (const auto& name:waistTrackingConfig().context_joints) state.name.push_back(name);
  state.position.insert(state.position.end(),{.07,.11,-.06});
  state.velocity.insert(state.velocity.end(),{.3,-.2,.1});
  state.effort.insert(state.effort.end(),{7,8,9});
  return state;
}

sensor_msgs::msg::JointState targetArmsAndWaist() {
  auto command=measuredArmsAndWaist();
  for (std::size_t i=0;i<14;++i) {
    command.position[i]=.025*(static_cast<int>(i%3)-1);
    command.velocity[i]=.05*(static_cast<int>(i%5)-2);
  }
  command.position[14]=.03;command.position[15]=.08;command.position[16]=-.04;
  command.velocity[14]=0;command.velocity[15]=0;command.velocity[16]=0;
  return command;
}

TEST(ForcectrlProcessorTargetFeedforward, RequiresFiniteAccelerationForEveryCoupledAxis) {
  auto config = waistTrackingConfig();
  config.dynamics_mode = force_control::kTargetFeedforwardMode;
  config.waist_feedforward_enabled = true;
  force_control::ForcectrlProcessor processor(config);
  const auto target = targetArmsAndWaist();
  const auto full = trackingFrame(target, 1000000000, 0.0);
  auto missing = full;
  missing.tracking_reference->acceleration.clear();
  // An authoritative frame cannot borrow acceleration from a separate input.
  missing.acceleration = {target.name, full.tracking_reference->acceleration};
  auto nonfinite = full;
  nonfinite.tracking_reference->acceleration.back() = std::numeric_limits<double>::quiet_NaN();
  auto inconsistent = full;
  inconsistent.tracking_reference->velocity.back() += 0.1;
  auto missing_joint = full;
  missing_joint.tracking_reference->name.back() = "Head1_Joint";
  for (const auto& aux : {force_control::BodyCmdAux{}, missing, nonfinite, inconsistent, missing_joint}) {
    auto command = target;
    processor.observeBodyState(measuredArmsAndWaist());
    EXPECT_FALSE(processor.process(command, aux));
    EXPECT_EQ(command, target);
  }

  auto empty_effort = target;
  empty_effort.effort.clear();
  EXPECT_FALSE(processor.process(empty_effort, missing));
  EXPECT_TRUE(empty_effort.effort.empty());

  auto explicit_zero = target;
  ASSERT_TRUE(processor.process(explicit_zero, full));
  for (const auto effort : explicit_zero.effort) EXPECT_TRUE(std::isfinite(effort));

  auto sidecar = target;
  force_control::BodyCmdAux aux;
  aux.acceleration = missing.acceleration;
  ASSERT_TRUE(processor.process(sidecar, aux));
  EXPECT_EQ(sidecar.effort, explicit_zero.effort);
}

sensor_msgs::msg::JointState processWaistTarget(
    const sensor_msgs::msg::JointState& measured,
    sensor_msgs::msg::JointState command,
    bool partial=false, double waist_acceleration=0,
    bool computed_torque=true, std::optional<bool> use_target_waist_context=std::nullopt) {
  std::int64_t now=1000000000;
  auto config=waistTrackingConfig();config.computed_torque_enabled=computed_torque;
  config.use_target_waist_context=use_target_waist_context;
  force_control::ForcectrlProcessor processor(config,[&]{return now;});
  processor.observeBodyState(measured);
  auto aux=trackingFrame(command,now,.2);
  aux.tracking_reference->partial_targets=partial;
  for (std::size_t i=14;i<command.name.size();++i)
    aux.tracking_reference->acceleration[i]=waist_acceleration*(i-13);
  if (!computed_torque) {
    aux.acceleration = {command.name, aux.tracking_reference->acceleration};
    aux.tracking_reference.reset();
    aux.tracking_reference_required = false;
  }
  processor.process(command,aux);
  return command;
}

void expectFiniteArmEffort(const sensor_msgs::msg::JointState& command) {
  ASSERT_GE(command.effort.size(),14U);
  for (std::size_t i=0;i<14;++i) EXPECT_TRUE(std::isfinite(command.effort[i])) << i;
}

double armEffortDifference(const sensor_msgs::msg::JointState& a,
                          const sensor_msgs::msg::JointState& b) {
  double difference=0;
  for (std::size_t i=0;i<14;++i) difference+=std::abs(a.effort[i]-b.effort[i]);
  return difference;
}

void expectSameArmEffort(const sensor_msgs::msg::JointState& a,
                        const sensor_msgs::msg::JointState& b) {
  expectFiniteArmEffort(a);expectFiniteArmEffort(b);
  for (std::size_t i=0;i<14;++i) EXPECT_NEAR(a.effort[i],b.effort[i],1e-11) << i;
}

TEST(ForcectrlProcessorWaistReferenceTest, TargetPitchPositionChangesArmGravityFeedforward) {
  const auto measured=measuredArmsAndWaist();
  auto target=targetArmsAndWaist();
  const auto original=target;
  const auto before=processWaistTarget(measured,target);
  target.position[15]+=.12;
  const auto after=processWaistTarget(measured,target);
  expectFiniteArmEffort(before);expectFiniteArmEffort(after);
  // The coupled fixture changes the arms' orientation relative to gravity.
  // A finite difference verifies that q_context came from the target frame.
  EXPECT_GT(armEffortDifference(before,after),.01);
  EXPECT_EQ(before.position,original.position);
  EXPECT_EQ(before.velocity,original.velocity);
  for (std::size_t i=14;i<17;++i) EXPECT_DOUBLE_EQ(before.effort[i],original.effort[i]);
}

TEST(ForcectrlProcessorWaistReferenceTest, TargetWaistVelocityChangesArmCoriolisFeedforward) {
  const auto measured=measuredArmsAndWaist();
  auto target=targetArmsAndWaist();
  const auto stationary=processWaistTarget(measured,target);
  target.velocity[14]=1.1;target.velocity[15]=-.8;target.velocity[16]=.6;
  const auto moving=processWaistTarget(measured,target);
  expectFiniteArmEffort(stationary);expectFiniteArmEffort(moving);
  EXPECT_GT(armEffortDifference(stationary,moving),.01);
  EXPECT_EQ(moving.position,target.position);
  EXPECT_EQ(moving.velocity,target.velocity);
}

TEST(ForcectrlProcessorWaistReferenceTest, PlannedWaistAccelerationIsExcludedFromArmFeedforward) {
  const auto measured=measuredArmsAndWaist();
  const auto target=targetArmsAndWaist();
  const auto stationary=processWaistTarget(measured,target,false,0);
  const auto accelerating=processWaistTarget(measured,target,false,100);
  expectSameArmEffort(stationary,accelerating);
}

TEST(ForcectrlProcessorWaistReferenceTest, CompleteTargetIgnoresMeasuredWaistQAndVWithFeedbackDisabled) {
  auto measured=measuredArmsAndWaist();
  const auto target=targetArmsAndWaist();
  const auto before=processWaistTarget(measured,target);
  measured.position[14]+=.2;measured.position[15]-=.15;measured.position[16]+=.1;
  measured.velocity[14]-=.7;measured.velocity[15]+=.6;measured.velocity[16]-=.3;
  const auto after=processWaistTarget(measured,target);
  expectSameArmEffort(before,after);
}

TEST(ForcectrlProcessorWaistReferenceTest, PartialTargetWithoutWaistKeepsMeasuredPoseAndZeroVelocity) {
  auto measured=measuredArmsAndWaist();
  auto explicit_target=targetArmsAndWaist();
  for (std::size_t i=14;i<17;++i) {
    explicit_target.position[i]=measured.position[i];
    explicit_target.velocity[i]=0;
  }
  const auto expected=processWaistTarget(measured,explicit_target);
  auto partial=explicit_target;
  partial.name.resize(14);partial.position.resize(14);
  partial.velocity.resize(14);partial.effort.resize(14);
  const auto fallback=processWaistTarget(measured,partial,true);
  expectSameArmEffort(expected,fallback);
  // Unknown context velocity remains zero even while the measured waist moves.
  measured.velocity[14]=1.1;measured.velocity[15]=-.8;measured.velocity[16]=.6;
  expectSameArmEffort(fallback,processWaistTarget(measured,partial,true));
  // Fallback must retain measured geometry rather than substituting zero q.
  measured.position[15]+=.12;
  const auto changed=processWaistTarget(measured,partial,true);
  expectFiniteArmEffort(changed);
  EXPECT_GT(armEffortDifference(fallback,changed),.01);
}

TEST(ForcectrlProcessorWaistReferenceTest, PartialTargetCanMixExplicitAndUncontrolledWaistAxes) {
  const auto measured=measuredArmsAndWaist();
  auto full=targetArmsAndWaist();
  full.position[14]=measured.position[14];full.velocity[14]=0;
  full.position[16]=measured.position[16];full.velocity[16]=0;
  full.velocity[15]=.7;
  const auto expected=processWaistTarget(measured,full);
  auto partial=full;
  for (const std::size_t index:{16U,14U}) {
    partial.name.erase(partial.name.begin()+index);
    partial.position.erase(partial.position.begin()+index);
    partial.velocity.erase(partial.velocity.begin()+index);
    partial.effort.erase(partial.effort.begin()+index);
  }
  expectSameArmEffort(expected,processWaistTarget(measured,partial,true));
}

TEST(ForcectrlProcessorWaistReferenceTest, InvalidWaistFrameFailsClosedWithoutChangingWaistCommandAndRecovers) {
  const std::vector<std::string> cases={"missing_frame","nan_q","inf_v","partial_nan_q"};
  for (const auto& mode:cases) {
    SCOPED_TRACE(mode);
    std::int64_t now=1000000000;
    force_control::ForcectrlProcessor processor(waistTrackingConfig(),[&]{return now;});
    processor.observeBodyState(measuredArmsAndWaist());
    auto command=targetArmsAndWaist();
    auto aux=trackingFrame(command,now,.2);
    if (mode=="missing_frame") aux.tracking_reference.reset();
    if (mode=="nan_q" || mode=="partial_nan_q") {
      command.position[15]=NAN;aux.tracking_reference->position[15]=NAN;
      aux.tracking_reference->partial_targets=mode=="partial_nan_q";
    }
    if (mode=="inf_v") {
      command.velocity[15]=std::numeric_limits<double>::infinity();
      aux.tracking_reference->velocity[15]=command.velocity[15];
    }
    processor.process(command,aux);
    for (std::size_t i=0;i<14;++i) EXPECT_TRUE(std::isnan(command.effort[i])) << i;
    for (std::size_t i=14;i<17;++i) EXPECT_DOUBLE_EQ(command.effort[i],static_cast<double>(i-7));
    auto recovered=targetArmsAndWaist();
    auto fresh=trackingFrame(recovered,now,.2);fresh.tracking_reference->sequence=2;
    processor.process(recovered,fresh);
    expectSameArmEffort(recovered,processWaistTarget(measuredArmsAndWaist(),targetArmsAndWaist()));
  }
}

TEST(ForcectrlProcessorWaistReferenceTest, NonTrackingDynamicsStillUsesMeasuredWaistContext) {
  auto measured=measuredArmsAndWaist();
  auto target=targetArmsAndWaist();
  const auto before=processWaistTarget(measured,target,false,0,false);
  target.position[15]+=.12;target.velocity[14]=1;target.velocity[15]=-.8;
  const auto target_changed=processWaistTarget(measured,target,false,0,false);
  expectSameArmEffort(before,target_changed);
  measured.position[15]+=.12;
  const auto actual_changed=processWaistTarget(measured,target,false,0,false);
  expectFiniteArmEffort(actual_changed);
  EXPECT_GT(armEffortDifference(before,actual_changed),.01);
}

TEST(ForcectrlProcessorWaistReferenceTest, OptInUsesBothWaistTargetComponentsInOrdinaryFeedforward) {
  const auto measured=measuredArmsAndWaist();
  const auto target=targetArmsAndWaist();
  const auto run=[&](const auto& command) {
    return processWaistTarget(measured,command,false,0,false,true);
  };
  const auto baseline=run(target);
  auto tilted=target;
  tilted.position[15]+=.12;
  auto moving=target;
  moving.velocity[14]=1.1;moving.velocity[15]=-.8;moving.velocity[16]=.6;
  const auto changed_q=run(tilted);
  const auto changed_v=run(moving);
  expectFiniteArmEffort(baseline);expectFiniteArmEffort(changed_q);expectFiniteArmEffort(changed_v);
  EXPECT_GT(armEffortDifference(baseline,changed_q),.01);
  EXPECT_GT(armEffortDifference(baseline,changed_v),.01);
  EXPECT_EQ(changed_q.position,tilted.position);
  EXPECT_EQ(changed_v.velocity,moving.velocity);

  auto missing_velocity=moving;
  missing_velocity.velocity[15]=NAN;
  moving.velocity[15]=0;
  expectSameArmEffort(run(missing_velocity),run(moving));
}

TEST(ForcectrlProcessorWaistReferenceTest, ExplicitOptOutUsesMeasuredWaistInComputedTorque) {
  const auto measured=measuredArmsAndWaist();
  auto target=targetArmsAndWaist();
  const auto baseline=processWaistTarget(measured,target,false,0,true,false);
  target.position[15]+=.12;target.velocity[15]=-.8;
  expectSameArmEffort(baseline,processWaistTarget(measured,target,false,0,true,false));
  for (std::size_t i=14;i<17;++i) {
    target.position[i]=measured.position[i];
    target.velocity[i]=0;
  }
  expectSameArmEffort(baseline,processWaistTarget(measured,target,false,0,true,true));
}

TEST(ForcectrlProcessorWaistFeedforwardTest, PartialReferenceSkipsWaistAxesWithoutPositionCommands) {
  auto config = waistTrackingConfig();
  config.waist_feedforward_enabled = true;
  config.use_target_waist_context = false;
  constexpr std::int64_t now = 1'000'000'000;
  force_control::ForcectrlProcessor processor(config, [now] { return now; });
  processor.observeBodyState(measuredArmsAndWaist());
  const auto original = targetArmsAndWaist();
  auto command = original;
  auto aux = trackingFrame(command, now, 0.2);
  auto& reference = *aux.tracking_reference;
  reference.partial_targets = true;
  for (const auto index : {16U, 14U}) {
    reference.name.erase(reference.name.begin() + index);
    for (auto* values : {&reference.position, &reference.velocity, &reference.acceleration}) {
      values->erase(values->begin() + index);
    }
    command.position[index] = NAN;
    command.velocity[index] = NAN;
  }

  processor.process(command, aux);

  expectFiniteArmEffort(command);
  EXPECT_TRUE(std::isnan(command.position[14]));
  EXPECT_TRUE(std::isnan(command.position[16]));
  EXPECT_DOUBLE_EQ(command.position[15], original.position[15]);
  EXPECT_DOUBLE_EQ(command.velocity[15], original.velocity[15]);
  EXPECT_DOUBLE_EQ(command.effort[14], original.effort[14]);
  EXPECT_TRUE(std::isfinite(command.effort[15]));
  EXPECT_NE(command.effort[15], original.effort[15]);
  EXPECT_DOUBLE_EQ(command.effort[16], original.effort[16]);
}

TEST(ForcectrlProcessorWaistFeedforwardTest, StationaryYawCompensatesArmTargetAcceleration) {
  auto config = waistTrackingConfig();
  config.waist_feedforward_enabled = true;
  constexpr std::int64_t now = 1'000'000'000;
  force_control::ForcectrlProcessor processor(config, [now] { return now; });
  auto target = targetArmsAndWaist();
  std::fill(target.position.begin(), target.position.end(), 0.0);
  std::fill(target.velocity.begin(), target.velocity.end(), 0.0);
  processor.observeBodyState(target);

  auto aux = trackingFrame(target, now);
  auto stationary = target;
  processor.process(stationary, aux);
  EXPECT_NEAR(stationary.effort[14], 0.0, 1e-11);

  aux.tracking_reference->acceleration[0] = 2.0;
  ++aux.tracking_reference->sequence;
  auto accelerating = target;
  processor.process(accelerating, aux);
  EXPECT_GT(std::abs(accelerating.effort[14]), 0.1);
  EXPECT_EQ(accelerating.position, target.position);
  EXPECT_EQ(accelerating.velocity, target.velocity);

  aux.tracking_reference->acceleration[0] = -2.0;
  ++aux.tracking_reference->sequence;
  auto braking = target;
  processor.process(braking, aux);
  EXPECT_NEAR(braking.effort[14], -accelerating.effort[14], 1e-11);
}

TEST(ForcectrlProcessorWaistFeedforwardTest, PartialArmReferenceUsesFeedbackForUntargetedJoint) {
  auto config = waistTrackingConfig();
  config.waist_feedforward_enabled = true;
  constexpr std::int64_t now = 1'000'000'000;
  force_control::ForcectrlProcessor processor(config, [now] { return now; });
  const auto measured = measuredArmsAndWaist();
  processor.observeBodyState(measured);
  auto target = targetArmsAndWaist();
  target.position[0] = measured.position[0];
  target.velocity[0] = measured.velocity[0];
  auto aux = trackingFrame(target, now, 0.2);
  auto& frame = *aux.tracking_reference;
  frame.acceleration[0] = 0.0;
  auto expected = target;
  processor.process(expected, aux);

  frame.partial_targets = true;
  ++frame.sequence;
  frame.name.erase(frame.name.begin());
  for (auto* values : {&frame.position, &frame.velocity, &frame.acceleration}) {
    values->erase(values->begin());
  }
  aux.acceleration = {{target.name[0]}, {4.0}};
  target.position[0] = 0.5;
  target.velocity[0] = 1.5;
  processor.process(target, aux);

  EXPECT_TRUE(std::isnan(target.position[0]));
  for (std::size_t i = 14; i < 17; ++i) {
    ASSERT_NE(expected.effort[i], measured.effort[i]);
    EXPECT_NEAR(target.effort[i], expected.effort[i], 1e-11);
  }
}

TEST(ForcectrlProcessorWaistFeedforwardTest, PositionOnlyTargetsMatchExplicitZeroDerivatives) {
  auto config = waistTrackingConfig();
  config.waist_feedforward_enabled = true;
  constexpr std::int64_t now = 1'000'000'000;
  force_control::ForcectrlProcessor processor(config, [now] { return now; });
  processor.observeBodyState(measuredArmsAndWaist());
  for (const bool include_arms : {false, true}) {
    SCOPED_TRACE(include_arms);
    auto reference = targetArmsAndWaist();
    if (!include_arms) {
      reference.name.erase(reference.name.begin(), reference.name.begin() + 14);
      for (auto* values : {&reference.position, &reference.velocity, &reference.effort}) {
        values->erase(values->begin(), values->begin() + 14);
      }
    }
    std::fill(reference.velocity.begin(), reference.velocity.end(), 0.0);
    auto expected = reference;
    processor.process(expected, trackingFrame(reference, now));

    for (const bool timed : {false, true}) {
      SCOPED_TRACE(timed);
      auto command = reference;
      command.velocity.clear();
      force_control::BodyCmdAux aux;
      if (timed) {
        aux = trackingFrame(reference, now);
        aux.tracking_reference->velocity.clear();
        aux.tracking_reference->acceleration.clear();
      }
      processor.process(command, aux);
      for (std::size_t i = include_arms ? 14U : 0U; i < reference.name.size(); ++i) {
        EXPECT_TRUE(std::isfinite(expected.effort[i]));
        EXPECT_NE(expected.effort[i], reference.effort[i]);
        EXPECT_NEAR(command.effort[i], expected.effort[i], 1e-11);
      }
    }
  }
}

TEST(ForcectrlProcessorWaistFeedforwardTest, UsesWaistTargetsOutsideTheArmReferenceFrame) {
  auto config = waistTrackingConfig();
  config.waist_feedforward_enabled = true;
  config.use_target_waist_context = true;
  constexpr std::int64_t now = 1'000'000'000;
  force_control::ForcectrlProcessor processor(config, [now] { return now; });
  processor.observeBodyState(measuredArmsAndWaist());
  auto target = targetArmsAndWaist();
  target.position[15] += 0.12;
  target.velocity[16] = 0.9;
  auto expected = target;
  auto full_aux = trackingFrame(target, now, 0.2);
  auto& full = *full_aux.tracking_reference;
  std::fill(full.acceleration.begin() + 14, full.acceleration.end(), 0.0);
  processor.process(expected, full_aux);

  auto command = target;
  auto arm_aux = full_aux;
  auto& arms = *arm_aux.tracking_reference;
  arms.name.resize(14);
  for (auto* values : {&arms.position, &arms.velocity, &arms.acceleration}) values->resize(14);
  command.velocity[15] = NAN;
  processor.process(command, arm_aux);
  expectSameArmEffort(command, expected);
  for (const auto i : {14U, 15U, 16U}) {
    EXPECT_TRUE(std::isfinite(expected.effort[i]));
    EXPECT_NE(expected.effort[i], target.effort[i]);
    EXPECT_NEAR(command.effort[i], expected.effort[i], 1e-11);
  }

  command = target;
  command.velocity[15] = full.velocity[15] = full.acceleration[15] = NAN;
  processor.process(command, full_aux);
  expectSameArmEffort(command, expected);
  EXPECT_NEAR(command.effort[15], expected.effort[15], 1e-11);
}

TEST(ForcectrlProcessorWaistFeedforwardTest, RequiresFreshMeasuredArmPositionsAndVelocities) {
  auto config = waistTrackingConfig();
  config.waist_feedforward_enabled = true;
  config.body_state_timeout_sec = 0.1;
  std::int64_t now = 1'000'000'000;
  force_control::ForcectrlProcessor processor(config, [&now] { return now; });
  const auto original = targetArmsAndWaist();
  auto command = original;
  auto measured = measuredArmsAndWaist();
  auto without_velocity = measured;
  without_velocity.velocity.clear();
  processor.observeBodyState(without_velocity);
  processor.process(command, trackingFrame(original, now));
  for (const auto i : {14U, 15U, 16U}) {
    EXPECT_DOUBLE_EQ(command.effort[i], original.effort[i]);
  }

  processor.observeBodyState(measured);
  command = original;
  processor.process(command, trackingFrame(original, now));
  for (const auto i : {14U, 15U, 16U}) {
    EXPECT_TRUE(std::isfinite(command.effort[i]));
    EXPECT_NE(command.effort[i], original.effort[i]);
  }

  now += 101'000'000;
  measured.name.erase(measured.name.begin());
  for (auto* values : {&measured.position, &measured.velocity, &measured.effort}) {
    values->erase(values->begin());
  }
  processor.observeBodyState(measured);
  command = original;
  processor.process(command, trackingFrame(original, now));
  for (const auto i : {14U, 15U, 16U}) {
    EXPECT_DOUBLE_EQ(command.effort[i], original.effort[i]);
  }
}

TEST(ForcectrlProcessorWaistFeedforwardTest, RejectsMissingOutOfOrderOrInconsistentReference) {
  auto config = waistTrackingConfig();
  config.waist_feedforward_enabled = true;
  config.use_target_waist_context = false;
  constexpr std::int64_t now = 1'000'000'000;
  force_control::ForcectrlProcessor processor(config, [now] { return now; });
  processor.observeBodyState(measuredArmsAndWaist());
  const auto original = targetArmsAndWaist();
  auto command = original;
  auto accepted = trackingFrame(command, now, 0.2);
  accepted.tracking_reference->sequence = 2;
  processor.process(command, accepted);
  ASSERT_NE(command.effort[15], original.effort[15]);

  for (const std::string reason : {"missing", "old", "changed_waist", "changed_arm_q", "changed_arm_v"}) {
    SCOPED_TRACE(reason);
    auto bad = accepted;
    bad.acceleration = {original.name, accepted.tracking_reference->acceleration};
    command = original;
    if (reason == "missing") bad.tracking_reference.reset();
    if (reason == "old") bad.tracking_reference->sequence = 1;
    if (reason == "changed_waist") command.position[15] += 0.1;
    if (reason == "changed_arm_q") command.position[0] += 0.1;
    if (reason == "changed_arm_v") command.velocity[0] += 0.1;
    processor.process(command, bad);
    for (const auto i : {14U, 15U, 16U}) {
      EXPECT_DOUBLE_EQ(command.effort[i], original.effort[i]);
    }
    if (reason == "changed_waist") expectFiniteArmEffort(command);
  }

  processor.resetReference();
  command = original;
  processor.process(command, trackingFrame(original, now));
  EXPECT_NE(command.effort[15], original.effort[15]);
}

TEST(ForcectrlProcessorWaistFeedforwardTest, ArmAndWaistEffortAreIndependentOfReferenceTimestamps) {
  auto config = waistTrackingConfig();
  config.waist_feedforward_enabled = true;
  constexpr std::int64_t now = 1'000'000'000;
  force_control::ForcectrlProcessor processor(config, [now] { return now; });
  processor.observeBodyState(measuredArmsAndWaist());
  const auto target = targetArmsAndWaist();
  auto aux = trackingFrame(target, now, 0.2);
  auto on_time = target;
  processor.process(on_time, aux);
  expectFiniteArmEffort(on_time);
  for (std::size_t i = 14; i < target.name.size(); ++i) {
    ASSERT_TRUE(std::isfinite(on_time.effort[i]));
    ASSERT_NE(on_time.effort[i], target.effort[i]);
  }

  const std::array<std::pair<std::int64_t, std::int64_t>, 3> intervals{{
      {now - 35'000'000, now - 30'000'000},
      {now + 5'000'000, now + 10'000'000},
      {0, 0},
  }};
  for (const auto& [begin_ns, end_ns] : intervals) {
    SCOPED_TRACE(begin_ns);
    aux.tracking_reference->begin_ns = begin_ns;
    aux.tracking_reference->end_ns = end_ns;
    auto command = target;
    processor.process(command, aux);
    EXPECT_EQ(command.position, target.position);
    EXPECT_EQ(command.velocity, target.velocity);
    for (std::size_t i = 0; i < target.name.size(); ++i) {
      EXPECT_NEAR(command.effort[i], on_time.effort[i], 1e-11);
    }
  }
}

TEST(ForcectrlProcessorWaistReferenceTest, EachIsolatedHealthyArmUsesWaistTargetByJointName) {
  for (const std::size_t failed_arm_begin:{0U,7U}) {
    SCOPED_TRACE(failed_arm_begin==0?"left_arm_invalid":"right_arm_invalid");
    auto run=[&](sensor_msgs::msg::JointState command,bool reverse_command) {
      std::int64_t now=1000000000;
      force_control::ForcectrlProcessor processor(waistTrackingConfig(),[&]{return now;});
      processor.observeBodyState(measuredArmsAndWaist());
      auto aux=trackingFrame(command,now,.2);
      // One invalid arm acceleration prevents full-domain evaluation and forces
      // the healthy arm through its independent left/right dynamics domain.
      aux.tracking_reference->acceleration[failed_arm_begin]=NAN;
      if (reverse_command) {
        // Keep the immutable reference in its original order. Command order
        // deliberately differs, including all three waist context entries.
        std::reverse(command.name.begin(),command.name.end());
        std::reverse(command.position.begin(),command.position.end());
        std::reverse(command.velocity.begin(),command.velocity.end());
        std::reverse(command.effort.begin(),command.effort.end());
      }
      processor.process(command,aux);
      return command;
    };
    const auto target=targetArmsAndWaist();
    const auto baseline=run(target,false);
    auto tilted=target;tilted.position[15]+=.12;
    const auto changed_q=run(tilted,true);
    auto moving=target;
    moving.velocity[14]=1.1;moving.velocity[15]=-.8;moving.velocity[16]=.6;
    const auto changed_v=run(moving,true);
    double position_effect=0,velocity_effect=0;
    for (std::size_t i=0;i<14;++i) {
      const auto q_index=std::find(changed_q.name.begin(),changed_q.name.end(),baseline.name[i])-
                         changed_q.name.begin();
      const auto v_index=std::find(changed_v.name.begin(),changed_v.name.end(),baseline.name[i])-
                         changed_v.name.begin();
      ASSERT_LT(static_cast<std::size_t>(q_index),changed_q.effort.size());
      ASSERT_LT(static_cast<std::size_t>(v_index),changed_v.effort.size());
      const bool invalid=i>=failed_arm_begin && i<failed_arm_begin+7;
      if (invalid) {
        EXPECT_TRUE(std::isnan(baseline.effort[i]));
        EXPECT_TRUE(std::isnan(changed_q.effort[q_index]));
        EXPECT_TRUE(std::isnan(changed_v.effort[v_index]));
      } else {
        ASSERT_TRUE(std::isfinite(baseline.effort[i]));
        ASSERT_TRUE(std::isfinite(changed_q.effort[q_index]));
        ASSERT_TRUE(std::isfinite(changed_v.effort[v_index]));
        position_effect+=std::abs(changed_q.effort[q_index]-baseline.effort[i]);
        velocity_effect+=std::abs(changed_v.effort[v_index]-baseline.effort[i]);
      }
    }
    EXPECT_GT(position_effect,.01);
    EXPECT_GT(velocity_effect,.01);
  }
}

}  // namespace
