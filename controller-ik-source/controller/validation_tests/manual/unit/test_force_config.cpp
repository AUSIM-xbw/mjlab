#include "force_control/config.hpp"
#include "force_control/shared_trajectory.hpp"

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>

#include <algorithm>
#include <memory>
#include <limits>
#include <string>
#include <vector>

namespace {

class ForceConfigTest : public ::testing::Test {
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

  static std::shared_ptr<rclcpp::Node> node(
      const std::vector<rclcpp::Parameter>& overrides = {}) {
    rclcpp::NodeOptions options;
    options.parameter_overrides(overrides);
    return std::make_shared<rclcpp::Node>("force_config_test", options);
  }
};

TEST_F(ForceConfigTest, LoadsMinimalPassthroughTrajectoryProfile) {
  auto n = node({rclcpp::Parameter(
      "trajectory.active_joint_groups", std::vector<std::string>{"left_gripper"})});

  const auto config = force_control::ForceConfigLoader::loadTrajectory(
      *n, "trajectory", 50.0, "/body_state");

  ASSERT_EQ(config.active_groups.size(), 1U);
  EXPECT_EQ(config.active_groups.front().name, "left_gripper");
  EXPECT_EQ(config.active_groups.front().type, force_control::GroupType::kPassthrough);
  EXPECT_DOUBLE_EQ(config.input_period_sec, 0.02);
  EXPECT_DOUBLE_EQ(config.control_period_sec, 0.02);
}

TEST_F(ForceConfigTest, LinearPositionGroupsLoadDelayWithoutMpcLimits) {
  auto make=[](double delay) {
    return node({
      rclcpp::Parameter("trajectory.active_joint_groups",std::vector<std::string>{"waist1"}),
      rclcpp::Parameter("trajectory.groups.waist1.type","linear_position"),
      rclcpp::Parameter("trajectory.groups.waist1.playback_delay_sec",delay)});
  };
  for (double delay:{-1.,0.,.04}) {
    auto n=make(delay);
    auto c=force_control::ForceConfigLoader::loadTrajectory(*n,"trajectory",50,"/body_state");
    ASSERT_EQ(c.active_groups.size(),1U);
    const auto& g=c.active_groups.front();
    EXPECT_EQ(g.type,force_control::GroupType::kLinearPosition);
    EXPECT_TRUE(g.joint_configs.empty());
    if (delay<0) EXPECT_FALSE(g.playback_delay_sec);
    else { ASSERT_TRUE(g.playback_delay_sec);EXPECT_DOUBLE_EQ(*g.playback_delay_sec,delay); }
  }
  for(double delay:{-.01,-2.,31.,std::numeric_limits<double>::quiet_NaN()}) {
    auto n=make(delay);
    EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectory(*n,"trajectory",50,"/body_state"),std::runtime_error);
  }
}

TEST_F(ForceConfigTest, PassthroughGroupsLoadIndependentPlaybackDelays) {
  for (double delay:{-1.,0.,.04}) {
    auto n=node({
        rclcpp::Parameter("trajectory.active_joint_groups",std::vector<std::string>{"left_gripper","right_gripper"}),
        rclcpp::Parameter("trajectory.groups.left_gripper.playback_delay_sec",delay),
        rclcpp::Parameter("trajectory.groups.right_gripper.playback_delay_sec",.06)});
    const auto c=force_control::ForceConfigLoader::loadTrajectory(*n,"trajectory",50,"/body_state");
    ASSERT_EQ(c.active_groups.size(),2U);
    EXPECT_EQ(c.active_groups[0].type,force_control::GroupType::kPassthrough);
    if (delay<0) EXPECT_FALSE(c.active_groups[0].playback_delay_sec);
    else {
      ASSERT_TRUE(c.active_groups[0].playback_delay_sec);
      EXPECT_DOUBLE_EQ(*c.active_groups[0].playback_delay_sec,delay);
    }
    ASSERT_TRUE(c.active_groups[1].playback_delay_sec);
    EXPECT_DOUBLE_EQ(*c.active_groups[1].playback_delay_sec,.06);
  }
  for(double delay:{-.01,-2.,31.,std::numeric_limits<double>::quiet_NaN()}) {
    auto n=node({rclcpp::Parameter("trajectory.groups.left_gripper.playback_delay_sec",delay)});
    EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectory(*n,"trajectory",50,"/body_state"),std::runtime_error);
  }
}

TEST_F(ForceConfigTest, MpcGroupLoadsIndependentPlaybackDelayAndLimits) {
  auto n=node({
      rclcpp::Parameter("trajectory.active_joint_groups",std::vector<std::string>{"waist1"}),
      rclcpp::Parameter("trajectory.groups.waist1.playback_delay_sec",.065),
      rclcpp::Parameter("trajectory.joints.Waist1_Joint.max_velocity",.05),
      rclcpp::Parameter("trajectory.joints.Waist1_Joint.max_acceleration",.10)});
  auto c=force_control::ForceConfigLoader::loadTrajectory(*n,"trajectory",50,"/body_state");
  ASSERT_EQ(c.active_groups.size(),1U);
  const auto& g=c.active_groups.front();
  EXPECT_EQ(g.type,force_control::GroupType::kAccelerationLimited);
  ASSERT_TRUE(g.playback_delay_sec);EXPECT_DOUBLE_EQ(*g.playback_delay_sec,.065);
  ASSERT_EQ(g.joint_configs.size(),1U);
  EXPECT_DOUBLE_EQ(g.joint_configs[0].limits.max_velocity,.05);
  EXPECT_DOUBLE_EQ(g.joint_configs[0].limits.max_acceleration,.10);
}

TEST_F(ForceConfigTest, RejectsUnknownGroupType) {
  auto n = node({
      rclcpp::Parameter(
          "trajectory.active_joint_groups", std::vector<std::string>{"left_gripper"}),
      rclcpp::Parameter("trajectory.groups.left_gripper.type", "teleport"),
  });
  EXPECT_THROW(
      force_control::ForceConfigLoader::loadTrajectory(
          *n, "trajectory", 50.0, "/body_state"),
      std::runtime_error);
}

TEST_F(ForceConfigTest, RejectsNonPositiveInputPeriod) {
  auto n = node({rclcpp::Parameter("trajectory.timing.dt1_sec", 0.0)});
  EXPECT_THROW(
      force_control::ForceConfigLoader::loadTrajectory(
          *n, "trajectory", 50.0, "/body_state"),
      std::runtime_error);
}

TEST_F(ForceConfigTest, RejectsDuplicateActiveGroup) {
  auto n = node({rclcpp::Parameter(
      "trajectory.active_joint_groups",
      std::vector<std::string>{"left_gripper", "left_gripper"})});
  EXPECT_THROW(
      force_control::ForceConfigLoader::loadTrajectory(
          *n, "trajectory", 50.0, "/body_state"),
      std::runtime_error);
}

TEST_F(ForceConfigTest, RejectsJointOwnedByTwoActiveGroups) {
  auto n = node({
      rclcpp::Parameter(
          "trajectory.active_joint_groups",
          std::vector<std::string>{"left_gripper", "right_gripper"}),
      rclcpp::Parameter(
          "trajectory.groups.right_gripper.joints",
          std::vector<std::string>{"Lgripper_Joint"}),
  });
  EXPECT_THROW(
      force_control::ForceConfigLoader::loadTrajectory(
          *n, "trajectory", 50.0, "/body_state"),
      std::runtime_error);
}

TEST_F(ForceConfigTest, RejectsInvalidAccelerationLimitedJointLimits) {
  auto n = node({
      rclcpp::Parameter(
          "trajectory.active_joint_groups", std::vector<std::string>{"left_arm"}),
      rclcpp::Parameter("trajectory.joints.Larm1_Joint.max_velocity", 0.0),
  });
  EXPECT_THROW(
      force_control::ForceConfigLoader::loadTrajectory(
          *n, "trajectory", 50.0, "/body_state"),
      std::runtime_error);
}

TEST_F(ForceConfigTest, DisabledForceProcessorDoesNotResolveUrdf) {
  auto n = node({
      rclcpp::Parameter("force.enabled", false),
      rclcpp::Parameter("urdf_path", "package://missing_package/no.urdf"),
  });
  const auto config = force_control::ForceConfigLoader::loadProcessor(
      *n, "force", 50.0, true);
  EXPECT_FALSE(config.enabled);
  EXPECT_EQ(config.urdf_path, "package://missing_package/no.urdf");
}

TEST_F(ForceConfigTest, ForceProcessorDefaultsOnAndRespectsForceMode) {
  auto n = node({});
  EXPECT_TRUE(force_control::ForceConfigLoader::loadProcessor(*n, "force", 50.0, true).enabled);
  EXPECT_FALSE(force_control::ForceConfigLoader::loadProcessor(*n, "force", 50.0, false).enabled);
  EXPECT_TRUE(n->get_parameter("force.enabled").as_bool());
}

TEST_F(ForceConfigTest, EnabledForceProcessorRejectsUnknownMode) {
  auto n = node({
      rclcpp::Parameter("force.enabled", true),
      rclcpp::Parameter("force.dynamics_mode", "unknown"),
  });
  EXPECT_THROW(
      force_control::ForceConfigLoader::loadProcessor(*n, "force", 50.0),
      std::runtime_error);
}

TEST_F(ForceConfigTest, EnabledForceProcessorRejectsInvalidResidualSettings) {
  auto n = node({
      rclcpp::Parameter("force.enabled", true),
      rclcpp::Parameter("urdf_path", "/tmp/model.urdf"),
      rclcpp::Parameter("force.residual_compensation.enabled", true),
      rclcpp::Parameter("force.residual_compensation.compensation_gain", 1.1),
  });
  EXPECT_THROW(
      force_control::ForceConfigLoader::loadProcessor(*n, "force", 50.0),
      std::runtime_error);
}

TEST_F(ForceConfigTest, ComputedTorqueRequiresExplicitNonnegativePerJointGains) {
  auto missing=node({rclcpp::Parameter("force.enabled",true),
                    rclcpp::Parameter("force.computed_torque.enabled",true)});
  EXPECT_THROW(force_control::ForceConfigLoader::loadProcessor(*missing,"force",50),std::runtime_error);
  std::vector<rclcpp::Parameter> params={
    rclcpp::Parameter("force.enabled",true),
    rclcpp::Parameter("force.computed_torque.enabled",true),
    rclcpp::Parameter("urdf_path","/tmp/offline_model.urdf")};
  for(char s:{'L','R'})for(int i=1;i<=7;++i) {
    const auto prefix="force.joints."+std::string(1,s)+"arm"+std::to_string(i)+"_Joint.";
    params.emplace_back(prefix+"kp",25.0);
    params.emplace_back(prefix+"kd",10.0);
    params.emplace_back(prefix+"max_command_acceleration",20.0);
  }
  auto good=node(params);
  const auto config=force_control::ForceConfigLoader::loadProcessor(*good,"force",50);
  ASSERT_EQ(config.joint_gains.size(),14U);
  EXPECT_DOUBLE_EQ(config.joint_gains.at("Rarm7_Joint").kd,10);
  EXPECT_DOUBLE_EQ(config.joint_gains.at("Rarm7_Joint").ki, 0);
  params.emplace_back("force.computed_torque.ki", 2.0);
  params.emplace_back("force.computed_torque.iq_min", -0.4);
  params.emplace_back("force.computed_torque.iq_max", 0.6);
  params.emplace_back("force.joints.Rarm7_Joint.iq_max", 0.25);
  auto tuned = node(params);
  const auto tracking = force_control::ForceConfigLoader::loadProcessor(*tuned, "force", 50);
  for (const auto& [name, gains] : tracking.joint_gains) {
    EXPECT_DOUBLE_EQ(gains.ki, 2);
    EXPECT_DOUBLE_EQ(gains.iq_min, -0.4);
    EXPECT_DOUBLE_EQ(gains.iq_max, name == "Rarm7_Joint" ? 0.25 : 0.6);
  }
  params.emplace_back("force.joints.Rarm7_Joint.iq_min", 0.5);
  auto inverted = node(params);
  EXPECT_THROW(force_control::ForceConfigLoader::loadProcessor(*inverted,"force",50), std::runtime_error);
  params.pop_back();
  params.emplace_back("force.joints.Rarm7_Joint.kp",-1.0);
  auto bad=node(params);
  EXPECT_THROW(force_control::ForceConfigLoader::loadProcessor(*bad,"force",50),std::runtime_error);
}

TEST_F(ForceConfigTest, AllMachineProfilesLoadBoundedIntegralDefaultsForEveryArmJoint) {
  for (const auto profile : {"MZ2501_V0.5", "MZ2501_V1.0", "MZ2501_V1.2",
                             "MZ2603_V1.0", "MZ2603_V1.1"}) {
    SCOPED_TRACE(profile);
    rclcpp::NodeOptions options;
    options.arguments({"--ros-args", "--params-file",
        std::string(CONTROLLER_SOURCE_DIR) + "/config/" + profile + "/controller.yaml"});
    auto n = std::make_shared<rclcpp::Node>("mpc_node", options);
    EXPECT_EQ(n->get_node_parameters_interface()->get_parameter_overrides().count(
        "forcectrl_processor.enabled"), 1U);
    const auto config = force_control::ForceConfigLoader::loadProcessor(
        *n, "forcectrl_processor", 50, true);
    EXPECT_TRUE(config.enabled);
    const bool mz2603 = std::string(profile).rfind("MZ2603", 0) == 0;
    EXPECT_EQ(config.waist_feedforward_enabled, mz2603);
    EXPECT_DOUBLE_EQ(config.waist_spring_total_force_n, mz2603 ? 1011.9 : 0.0);
    if (std::string(profile) == "MZ2603_V1.1") {
      EXPECT_EQ(config.dynamics_mode, force_control::kTargetFeedforwardMode);
      EXPECT_FALSE(config.computed_torque_enabled);
      EXPECT_TRUE(config.joint_gains.empty());
      continue;
    }
    if (mz2603) {
      EXPECT_EQ(config.use_target_waist_context, false);
    } else {
      EXPECT_FALSE(config.use_target_waist_context.has_value());
    }
    ASSERT_EQ(config.joint_gains.size(), 14U);
    for (const auto& entry : config.joint_gains) {
      EXPECT_DOUBLE_EQ(entry.second.ki, 0.0);
      EXPECT_DOUBLE_EQ(entry.second.iq_min, -1.0);
      EXPECT_DOUBLE_EQ(entry.second.iq_max, 1.0);
    }
  }
}

TEST_F(ForceConfigTest, RejectsDt2PublishMismatchAndInsufficientHorizon) {
  auto mismatch=node({rclcpp::Parameter("trajectory.timing.dt2_sec",.01)});
  EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectory(*mismatch,"trajectory",50,"/body_state"),std::runtime_error);
  auto capacity=node({rclcpp::Parameter("trajectory.acceleration_mpc.max_horizon_steps",2)});
  EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectory(*capacity,"trajectory",50,"/body_state"),std::runtime_error);
}

#ifdef CONTROLLER_SOURCE_DIR
TEST_F(ForceConfigTest, AllCommittedYamlProfilesLoadNewTimingAndAccelerationModel) {
  for(const auto* profile : {"MZ2501_V0.5","MZ2501_V1.0","MZ2501_V1.2","MZ2603_V1.0","MZ2603_V1.1"}) {
    SCOPED_TRACE(profile);
    const bool mz2603=std::string(profile).rfind("MZ2603", 0)==0;
    const bool shared_profile=mz2603 ||
                              std::string(profile)=="MZ2501_V1.0" ||
                              std::string(profile)=="MZ2501_V1.2";
    const double control_frequency=mz2603?200.:50.;
    rclcpp::NodeOptions options;
    const std::string file=std::string(CONTROLLER_SOURCE_DIR)+"/config/"+profile+"/controller.yaml";
    options.arguments({"--ros-args","--params-file",file});
    auto n=std::make_shared<rclcpp::Node>("mpc_node",options);
    auto c=force_control::ForceConfigLoader::loadTrajectory(*n,"viservo.force_control",control_frequency,"/body_state");
    EXPECT_EQ(c.sample_time_mode,
              shared_profile ? "timestamp_buffered" : "header_stamp");
    EXPECT_DOUBLE_EQ(c.input_period_sec,.02);
    EXPECT_DOUBLE_EQ(*c.prediction_period_sec,.02);
    EXPECT_DOUBLE_EQ(*c.prediction_horizon_sec,.06);
    EXPECT_EQ(c.missing_sample_policy,"brake");
    EXPECT_DOUBLE_EQ(c.control_period_sec,mz2603?.005:.02);
    ASSERT_GE(c.active_groups.size(),2U);
    EXPECT_EQ(c.active_groups.front().type,force_control::GroupType::kAccelerationLimited);
    size_t protected_joints=0;
    for(const auto& group:c.active_groups) {
      for(const auto& joint:group.joint_configs) {
        EXPECT_FALSE(joint.stopping_distance_enabled);
        if(joint.stopping_distance_enabled) ++protected_joints;
      }
      if(shared_profile && group.name.rfind("waist",0)==0) {
        if(mz2603) {
          EXPECT_EQ(group.type,force_control::GroupType::kAccelerationLimited);
          EXPECT_FALSE(group.playback_delay_sec);
          ASSERT_EQ(group.joint_configs.size(),1U);
          EXPECT_DOUBLE_EQ(group.joint_configs.front().limits.max_velocity,4.0);
          EXPECT_DOUBLE_EQ(group.joint_configs.front().limits.max_acceleration,group.name=="waist3"?40.0:30.0);
        } else if(!mz2603 && group.name=="waist1") {
          EXPECT_EQ(group.type,force_control::GroupType::kAccelerationLimited);
          ASSERT_TRUE(group.playback_delay_sec);
          EXPECT_DOUBLE_EQ(*group.playback_delay_sec,.065);
          ASSERT_EQ(group.joint_configs.size(),1U);
          EXPECT_DOUBLE_EQ(group.joint_configs.front().limits.max_velocity,.05);
          EXPECT_DOUBLE_EQ(group.joint_configs.front().limits.max_acceleration,.10);
        } else {
          EXPECT_EQ(group.type,force_control::GroupType::kLinearPosition);
          ASSERT_TRUE(group.playback_delay_sec);
          EXPECT_DOUBLE_EQ(*group.playback_delay_sec,0.);
          EXPECT_TRUE(group.joint_configs.empty());
        }
      }
      if(group.name!="left_arm" && group.name!="right_arm") continue;
      ASSERT_EQ(group.joints.size(),group.joint_configs.size());
      for(size_t i=0;i<group.joint_configs.size();++i) {
        const auto& limits=group.joint_configs[i].limits;
        const auto& name=group.joints[i];
        const bool faster_wrist=mz2603 && (name=="Rarm6_Joint" || name=="Rarm7_Joint");
        const double max_acceleration=shared_profile ? 60.0 : 20.0;
        EXPECT_DOUBLE_EQ(limits.max_velocity,faster_wrist ? 8.0 : 6.0);
        EXPECT_DOUBLE_EQ(limits.max_acceleration,faster_wrist ? 80.0 : max_acceleration);
      }
    }
    EXPECT_EQ(protected_joints,0U);
    const auto force=force_control::ForceConfigLoader::loadProcessor(
        *n,"forcectrl_processor",control_frequency,true);
    const bool target_feedforward = std::string(profile) == "MZ2603_V1.1";
    EXPECT_EQ(force.computed_torque_enabled, !target_feedforward);
    EXPECT_EQ(force.joint_gains.size(), target_feedforward ? 0U : 14U);
    if(shared_profile) {
      EXPECT_DOUBLE_EQ(c.acceleration_mpc.position_weight,3000.);
      EXPECT_DOUBLE_EQ(c.acceleration_mpc.velocity_weight,20.);
      EXPECT_DOUBLE_EQ(c.acceleration_mpc.acceleration_weight,mz2603?.012:.003);
      EXPECT_DOUBLE_EQ(c.acceleration_mpc.acceleration_change_weight,mz2603?.1:.06);
      for(const auto& entry:force.joint_gains) {
        EXPECT_DOUBLE_EQ(entry.second.kp,0.);
        EXPECT_DOUBLE_EQ(entry.second.kd,0.);
        EXPECT_DOUBLE_EQ(entry.second.max_command_acceleration,60.);
      }
    }
  }
}

TEST_F(ForceConfigTest, Mz2501V12StartsSharedTimelineWithItsOwnDynamics) {
  rclcpp::NodeOptions options;
  const std::string file=std::string(CONTROLLER_SOURCE_DIR)+
      "/config/MZ2501_V1.2/controller.yaml";
  options.arguments({"--ros-args","--params-file",file});
  auto n=std::make_shared<rclcpp::Node>("mpc_node",options);
  ASSERT_TRUE(n->declare_parameter<bool>("force_mode",false));
  ASSERT_TRUE(n->declare_parameter<bool>("batch_trajectory.enabled",false));
  auto profiles=force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state");
  EXPECT_DOUBLE_EQ(profiles.teleop.playback_delay_sec,.095);
  EXPECT_DOUBLE_EQ(profiles.model.playback_delay_sec,-.04);
  EXPECT_DOUBLE_EQ(*profiles.teleop.trajectory.prediction_horizon_sec,.06);
  EXPECT_DOUBLE_EQ(*profiles.model.trajectory.prediction_horizon_sec,.06);
  force_control::SharedTrajectory timeline(std::move(profiles));
  EXPECT_EQ(timeline.controlPeriod(),20000000);
  EXPECT_EQ(timeline.ownedJoints().size(),21U);
  EXPECT_DOUBLE_EQ(n->declare_parameter<double>(
      "whole_body_mpc.joint_limits.Rarm4_Joint.q_max",0.),.101);
  EXPECT_DOUBLE_EQ(n->declare_parameter<double>(
      "whole_body_mpc.joint_limits.Waist1_Joint.q_max",0.),.301);
  EXPECT_EQ(n->declare_parameter<std::string>(
      "whole_body_mpc.gripper_profile",""),"mapping_only");
  const auto force=force_control::ForceConfigLoader::loadProcessor(
      *n,"forcectrl_processor",50,true);
  ASSERT_EQ(force.inertial_parameters.size(),14U);
  EXPECT_DOUBLE_EQ(force.inertial_parameters.at("Rarm4_Joint")[0],.517777314825996);
}

void checkHotelWaistStreaming(const std::string& profile) {
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args","--params-file",std::string(CONTROLLER_SOURCE_DIR)+
      "/config/"+profile+"/controller.yaml"});
  auto n=std::make_shared<rclcpp::Node>("mpc_node",options);
  force_control::SharedTrajectory p(
      force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state"));
  using Source=force_control::SharedTrajectory::Source;
  constexpr force_control::TimeNs epoch=1792800000000000000LL,ms=1000000;
  auto wall=epoch,steady=1000*ms;
  sensor_msgs::msg::JointState fb;
  fb.name={"Waist1_Joint","Waist2_Joint","Waist3_Joint","Rarm4_Joint"};
  fb.position={.1,0,0,-.6};fb.velocity={0,0,0,0};
  p.observe(fb,steady);p.setSource(Source::Ik,steady,wall);
  auto out=p.process(wall,steady);
  const auto index=[&](const std::string& name) {
    return std::find(out.command.name.begin(),out.command.name.end(),name)-out.command.name.begin();
  };
  const auto w1=index("Waist1_Joint"),w2=index("Waist2_Joint"),w3=index("Waist3_Joint");
  ASSERT_LT(w1,static_cast<decltype(w1)>(out.command.name.size()));
  ASSERT_LT(w2,static_cast<decltype(w2)>(out.command.name.size()));
  ASSERT_LT(w3,static_cast<decltype(w3)>(out.command.name.size()));
  // IK and the controller both run at 50 Hz.
  constexpr double dt=.02;
  for(int sample=1;sample<=50;++sample) {
    auto previous=out;
    wall+=20*ms;steady+=20*ms;p.observe(fb,steady);
    trajectory_msgs::msg::JointTrajectory target;target.joint_names=fb.name;
    target.header.stamp.sec=wall/1000000000;target.header.stamp.nanosec=wall%1000000000;
    target.points.resize(1);
    target.points[0].positions={.1+sample*.0004,sample*.001,-sample*.001,-.6+sample*.0004};
    std::string error;ASSERT_TRUE(p.submit(target,Source::Ik,steady,error))<<error;
    out=p.process(wall,steady);
    ASSERT_EQ(out.command.name,previous.command.name);
    if(sample>=2) {
      const auto& d=p.diagnostics()[w1];EXPECT_FALSE(d.braking);
      ASSERT_EQ(d.reference.time_ns.size(),4U);
      EXPECT_EQ(d.reference.time_ns.front(),wall-65*ms);
    }
    const double a=out.acceleration.value[w1];EXPECT_LE(std::abs(a),.10+1e-6);
    EXPECT_LE(std::abs(out.command.velocity[w1]),.05+1e-6);
    EXPECT_NEAR(out.command.position[w1],previous.command.position[w1]+previous.command.velocity[w1]*dt+
        .5*a*dt*dt,1e-8);
    EXPECT_NEAR(out.command.velocity[w1],previous.command.velocity[w1]+a*dt,1e-8);
    EXPECT_DOUBLE_EQ(out.command.position[w2],sample*.001);
    EXPECT_DOUBLE_EQ(out.command.position[w3],-sample*.001);
    EXPECT_DOUBLE_EQ(out.command.velocity[w2],0);EXPECT_DOUBLE_EQ(out.command.velocity[w3],0);
    EXPECT_DOUBLE_EQ(out.acceleration.value[w2],0);EXPECT_DOUBLE_EQ(out.acceleration.value[w3],0);
  }
  EXPECT_GT(out.command.velocity[w1],.005);
  EXPECT_GT(out.command.position[w1],.11);
}
TEST_F(ForceConfigTest, Mz2501V12StreamingMovesWaist1AndKeepsWaist23Linear) {
  checkHotelWaistStreaming("MZ2501_V1.2");
}
TEST_F(ForceConfigTest, Mz2501V10StreamingMovesWaist1AndKeepsWaist23Linear) {
  checkHotelWaistStreaming("MZ2501_V1.0");
}
#endif

namespace {
std::vector<rclcpp::Parameter> profileParameters() {
  std::vector<rclcpp::Parameter> result;
  for(const auto* mode:{"teleop","model"}) {
    const auto p=std::string("trajectory_mpc.")+mode+".";
    result.emplace_back(p+"timing.control_period_sec",.02);
    result.emplace_back(p+"timing.sample_time_mode","timestamp_buffered");
    result.emplace_back(p+"timing.prediction_horizon_sec",.04);
    result.emplace_back(p+"timing.preview_buffer_margin_sec",0.);
    result.emplace_back(p+"active_joint_groups",std::vector<std::string>{"left_gripper"});
    result.emplace_back(p+"playback_delay_sec",.08);
  }
  return result;
}
}
TEST_F(ForceConfigTest, ProfilesLoadWeightsLimitsAndPeriodsIndependently) {
  auto parameters=profileParameters();
  for(auto& p:parameters)if(p.get_name()=="trajectory_mpc.model.timing.control_period_sec")
    p=rclcpp::Parameter(p.get_name(),.01);
  parameters.emplace_back("trajectory_mpc.model.acceleration_mpc.position_weight",1234.);
  parameters.emplace_back("trajectory_mpc.model.max_points",int64_t(64));
  auto n=node(parameters);const auto p=force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state");
  EXPECT_TRUE(p.independent);
  EXPECT_DOUBLE_EQ(p.teleop.trajectory.control_period_sec,.02);
  EXPECT_DOUBLE_EQ(p.model.trajectory.control_period_sec,.01);
  EXPECT_DOUBLE_EQ(p.model.trajectory.control_frequency_hz,100.);
  EXPECT_DOUBLE_EQ(p.teleop.trajectory.acceleration_mpc.position_weight,50.);
  EXPECT_DOUBLE_EQ(p.model.trajectory.acceleration_mpc.position_weight,1234.);
  EXPECT_EQ(p.model.trajectory.batch_max_points,64U);
  EXPECT_EQ(p.teleop.trajectory.batch_max_points,4096U);
  EXPECT_DOUBLE_EQ(force_control::ForceConfigLoader::loadControlPeriod(*n,"viservo.force_control"),.02);
}
TEST_F(ForceConfigTest, ProfilesInheritCommonLeavesAndOverrideOnlySelectedValues) {
  auto n=node({
    rclcpp::Parameter("trajectory_mpc.common.timing.control_period_sec",.01),
    rclcpp::Parameter("trajectory_mpc.common.timing.sample_time_mode","timestamp_buffered"),
    rclcpp::Parameter("trajectory_mpc.common.timing.prediction_horizon_sec",.04),
    rclcpp::Parameter("trajectory_mpc.common.timing.preview_buffer_margin_sec",0.),
    rclcpp::Parameter("trajectory_mpc.common.active_joint_groups",std::vector<std::string>{"left_arm"}),
    rclcpp::Parameter("trajectory_mpc.common.groups.left_arm.joints",std::vector<std::string>{"Larm1_Joint"}),
    rclcpp::Parameter("trajectory_mpc.common.joints.Larm1_Joint.max_velocity",2.),
    rclcpp::Parameter("trajectory_mpc.common.joints.Larm1_Joint.max_acceleration",4.),
    rclcpp::Parameter("trajectory_mpc.common.acceleration_mpc.position_weight",250.),
    rclcpp::Parameter("trajectory_mpc.common.acceleration_mpc.max_iterations",int64_t(321)),
    rclcpp::Parameter("trajectory_mpc.common.max_points",int64_t(256)),
    rclcpp::Parameter("trajectory_mpc.common.reference_trace.stride",int64_t(3)),
    rclcpp::Parameter("trajectory_mpc.teleop.playback_delay_sec",.08),
    rclcpp::Parameter("trajectory_mpc.model.playback_delay_sec",.09),
    rclcpp::Parameter("trajectory_mpc.model.acceleration_mpc.position_weight",1234.),
    rclcpp::Parameter("trajectory_mpc.model.joints.Larm1_Joint.max_velocity",.7)});
  // The publisher reads this before loading the complete profiles.
  EXPECT_DOUBLE_EQ(force_control::ForceConfigLoader::loadControlPeriod(*n,"viservo.force_control"),.01);
  const auto p=force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state");
  for(const auto* profile:{&p.teleop,&p.model}) {
    EXPECT_DOUBLE_EQ(profile->trajectory.control_period_sec,.01);
    EXPECT_EQ(profile->trajectory.acceleration_mpc.max_iterations,321);
    EXPECT_EQ(profile->trajectory.batch_max_points,256U);
    EXPECT_EQ(profile->trajectory.reference_trace_stride,3U);
    ASSERT_EQ(profile->trajectory.active_groups.size(),1U);
    const auto& group=profile->trajectory.active_groups.front();
    EXPECT_EQ(group.joints,std::vector<std::string>{"Larm1_Joint"});
    ASSERT_EQ(group.joint_configs.size(),1U);
    EXPECT_DOUBLE_EQ(group.joint_configs.front().limits.max_acceleration,4.);
  }
  EXPECT_DOUBLE_EQ(p.teleop.trajectory.acceleration_mpc.position_weight,250.);
  EXPECT_DOUBLE_EQ(p.model.trajectory.acceleration_mpc.position_weight,1234.);
  EXPECT_DOUBLE_EQ(p.teleop.trajectory.active_groups.front().joint_configs.front().limits.max_velocity,2.);
  EXPECT_DOUBLE_EQ(p.model.trajectory.active_groups.front().joint_configs.front().limits.max_velocity,.7);
  EXPECT_DOUBLE_EQ(p.teleop.playback_delay_sec,.08);
  EXPECT_DOUBLE_EQ(p.model.playback_delay_sec,.09);
}
TEST_F(ForceConfigTest, CommonDoesNotCaptureModeDependentDefaults) {
  auto n=node({
    rclcpp::Parameter("trajectory_mpc.common.timing.control_period_sec",.02),
    rclcpp::Parameter("trajectory_mpc.common.timing.sample_time_mode","timestamp_buffered"),
    rclcpp::Parameter("trajectory_mpc.common.timing.preview_buffer_margin_sec",0.),
    rclcpp::Parameter("trajectory_mpc.common.active_joint_groups",std::vector<std::string>{"left_gripper"}),
    rclcpp::Parameter("trajectory_mpc.teleop.timing.input_period_sec",.02),
    rclcpp::Parameter("trajectory_mpc.teleop.playback_delay_sec",.12),
    rclcpp::Parameter("trajectory_mpc.model.timing.input_period_sec",.04),
    rclcpp::Parameter("trajectory_mpc.model.playback_delay_sec",.16)});
  const auto p=force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state");
  EXPECT_DOUBLE_EQ(*p.teleop.trajectory.prediction_period_sec,.02);
  EXPECT_DOUBLE_EQ(*p.model.trajectory.prediction_period_sec,.04);
  EXPECT_DOUBLE_EQ(*p.teleop.trajectory.prediction_horizon_sec,.06);
  EXPECT_DOUBLE_EQ(*p.model.trajectory.prediction_horizon_sec,.12);
  EXPECT_FALSE(n->has_parameter("trajectory_mpc.common.timing.prediction_horizon_sec"));
}
TEST_F(ForceConfigTest, CommonControlPeriodDoesNotReplaceMissingMode) {
  auto n=node({
    rclcpp::Parameter("trajectory_mpc.common.timing.control_period_sec",.02),
    rclcpp::Parameter("trajectory_mpc.teleop.playback_delay_sec",.08)});
  EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state"),std::runtime_error);
}
TEST_F(ForceConfigTest, ProfilesLoadSignedDelaysWithoutPreviewOrConnectionCoupling) {
  for(double delay:{-30.,-1.,-.08,0.,.001,.04,.095,30.}) {
    SCOPED_TRACE(delay);
    auto parameters=profileParameters();
    for(auto& value:parameters) if(value.get_name().find("playback_delay_sec")!=std::string::npos)
      value=rclcpp::Parameter(value.get_name(),delay);
    auto n=node(parameters);
    const auto p=force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state");
    EXPECT_DOUBLE_EQ(p.teleop.playback_delay_sec,delay);
    EXPECT_DOUBLE_EQ(p.model.playback_delay_sec,delay);
    EXPECT_NO_THROW(force_control::SharedTrajectory timeline(p));
  }
}
TEST_F(ForceConfigTest, ProfilesRejectInvalidSignedDelays) {
  for(double delay:{-30.001,30.001,std::numeric_limits<double>::quiet_NaN(),
                    std::numeric_limits<double>::infinity(),-std::numeric_limits<double>::infinity()}) {
    auto parameters=profileParameters();
    for(auto& value:parameters) if(value.get_name()=="trajectory_mpc.model.playback_delay_sec")
      value=rclcpp::Parameter(value.get_name(),delay);
    auto n=node(parameters);
    EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state"),std::runtime_error);
  }
}
TEST_F(ForceConfigTest, ProfileTimingErrorNamesTheFailingMode) {
  auto parameters=profileParameters();
  for(auto& p:parameters)if(p.get_name()=="trajectory_mpc.model.playback_delay_sec")
    p=rclcpp::Parameter(p.get_name(),-30.001);
  auto n=node(parameters);
  try {
    (void)force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state");
    FAIL()<<"out-of-range delay must be rejected";
  } catch(const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("trajectory_mpc.model"),std::string::npos);
  }
}
TEST_F(ForceConfigTest, ProfilesRequireBothModesAndLegacyYamlStillWorks) {
  auto n=node({rclcpp::Parameter("trajectory_mpc.teleop.timing.control_period_sec",.02)});
  EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state"),std::runtime_error);
  auto legacy=node({rclcpp::Parameter("viservo.force_control.timing.sample_time_mode","timestamp_buffered"),
                    rclcpp::Parameter("batch_trajectory.shared_timeline.playback_delay_sec",.095)});
  const auto p=force_control::ForceConfigLoader::loadTrajectoryProfiles(*legacy,"/body_state");
  EXPECT_FALSE(p.independent);EXPECT_DOUBLE_EQ(p.teleop.playback_delay_sec,.095);
  EXPECT_DOUBLE_EQ(p.model.playback_delay_sec,.095);
}
TEST_F(ForceConfigTest, ProfilesRejectMixedLegacyTuning) {
  auto parameters=profileParameters();
  parameters.emplace_back("viservo.force_control.acceleration_mpc.position_weight",999.);
  auto n=node(parameters);
  EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state"),std::runtime_error);
}
#ifdef CONTROLLER_SOURCE_DIR
TEST_F(ForceConfigTest, EnabledMachineProfilesKeepSourceSpecificGripperDelays) {
  for (const auto& [machine, teleop_delay] : {
      std::pair{"MZ2501_V1.0", .095}, std::pair{"MZ2501_V1.2", .095},
      std::pair{"MZ2603_V1.0", .085}, std::pair{"MZ2603_V1.1", .08}}) {
    SCOPED_TRACE(machine);
    rclcpp::NodeOptions options;
    options.arguments({"--ros-args","--params-file",std::string(CONTROLLER_SOURCE_DIR)+"/config/"+machine+"/controller.yaml"});
    auto n=std::make_shared<rclcpp::Node>("gripper_profiles_test",options);
    const auto p=force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state");
    const bool mz2603 = std::string(machine).rfind("MZ2603", 0) == 0;
    EXPECT_DOUBLE_EQ(p.teleop.playback_delay_sec,teleop_delay);
    EXPECT_DOUBLE_EQ(p.model.playback_delay_sec,-.04);
    for (const auto* name:{"left_gripper","right_gripper"}) {
      const auto matches=[&](const auto& g){return g.name==name;};
      const auto teleop=std::find_if(p.teleop.trajectory.active_groups.begin(),p.teleop.trajectory.active_groups.end(),matches);
      const auto model=std::find_if(p.model.trajectory.active_groups.begin(),p.model.trajectory.active_groups.end(),matches);
      ASSERT_NE(teleop,p.teleop.trajectory.active_groups.end());
      ASSERT_NE(model,p.model.trajectory.active_groups.end());
      if (mz2603) {
        ASSERT_TRUE(teleop->playback_delay_sec);
        EXPECT_DOUBLE_EQ(*teleop->playback_delay_sec,0.);
        EXPECT_EQ(teleop->type,force_control::GroupType::kLinearPosition);
      } else {
        EXPECT_FALSE(teleop->playback_delay_sec);
        EXPECT_EQ(teleop->type,force_control::GroupType::kPassthrough);
      }
      ASSERT_TRUE(model->playback_delay_sec);
      EXPECT_DOUBLE_EQ(*model->playback_delay_sec,0.);
      EXPECT_EQ(model->type,force_control::GroupType::kPassthrough);
    }
  }
}

TEST_F(ForceConfigTest, EnabledMachineProfilesValidateBothModes) {
  for(const auto* machine:{"MZ2501_V1.0","MZ2501_V1.2","MZ2603_V1.0","MZ2603_V1.1"}) {
    SCOPED_TRACE(machine);
    const bool mz2603=std::string(machine).rfind("MZ2603",0)==0;
    rclcpp::NodeOptions options;
    options.arguments({"--ros-args","--params-file",std::string(CONTROLLER_SOURCE_DIR)+"/config/"+machine+"/controller.yaml"});
    auto n=std::make_shared<rclcpp::Node>("both_profiles_test",options);
    EXPECT_EQ(n->declare_parameter<int64_t>("shared_trajectory.parallelism", 1), mz2603 ? 4 : 1);
    auto p=force_control::ForceConfigLoader::loadTrajectoryProfiles(*n,"/body_state");
    for (const auto* profile : {&p.teleop, &p.model}) {
      EXPECT_DOUBLE_EQ(profile->trajectory.control_period_sec,mz2603?.005:.02);
      const auto& groups = profile->trajectory.active_groups;
      EXPECT_EQ(groups.size(), 9U);
      for (const auto axis : {1, 2}) {
        const std::string suffix = std::to_string(axis);
        const auto group = std::find_if(groups.begin(), groups.end(),
            [&](const auto& g) { return g.name == "head" + suffix; });
        ASSERT_NE(group, groups.end());
        EXPECT_EQ(group->type, force_control::GroupType::kLinearPosition);
        EXPECT_EQ(group->joints, std::vector<std::string>{"Head" + suffix + "_Joint"});
      }
    }
    EXPECT_DOUBLE_EQ(*p.model.trajectory.prediction_horizon_sec,.06);
    EXPECT_DOUBLE_EQ(p.model.playback_delay_sec,-.04);
    EXPECT_NO_THROW(force_control::SharedTrajectory timeline(std::move(p)));
  }
}
#endif


TEST_F(ForceConfigTest, RepeatLastRequiresReceiptClockAndBoundedWait) {
  for(const auto& extra:std::vector<std::vector<rclcpp::Parameter>>{
      {rclcpp::Parameter("trajectory.timing.missing_sample_policy","unknown")},
      {rclcpp::Parameter("trajectory.timing.missing_sample_policy","repeat_last")},
      {rclcpp::Parameter("trajectory.timing.missing_sample_policy","repeat_last"),rclcpp::Parameter("trajectory.timing.sample_time_mode","arrival_index"),rclcpp::Parameter("trajectory.timing.sample_wait_tolerance_sec",.02)}}){
    auto n=node(extra);EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectory(*n,"trajectory",50,"/body_state"),std::runtime_error);
  }
}

TEST_F(ForceConfigTest, PhysicalStoppingIsExplicitlyPerJoint) {
  auto n = node({rclcpp::Parameter("trajectory.active_joint_groups", std::vector<std::string>{"left_arm","right_arm"}),
                 rclcpp::Parameter("trajectory.joints.Larm4_Joint.stopping_distance_enabled", true),
                 rclcpp::Parameter("trajectory.joints.Rarm4_Joint.stopping_distance_enabled", true),
                 rclcpp::Parameter("urdf_path", std::string(CONTROLLER_SOURCE_DIR)+"/validation_tests/manual/fixtures/force_test_robot.urdf")});
  auto c=force_control::ForceConfigLoader::loadTrajectory(*n,"trajectory",50,"/body_state");
  for(const auto& group:c.active_groups) for(size_t i=0;i<group.joints.size();++i)
    EXPECT_EQ(group.joint_configs[i].stopping_distance_enabled,group.joints[i]=="Larm4_Joint"||group.joints[i]=="Rarm4_Joint");
}

TEST_F(ForceConfigTest, LoadsPhysicalLimitsWithInwardMarginAndRejectsInvalidConfiguration) {
  const std::vector<rclcpp::Parameter> base{
      rclcpp::Parameter("trajectory.active_joint_groups", std::vector<std::string>{"left_arm"}),
      rclcpp::Parameter("trajectory.joints.Larm4_Joint.stopping_distance_enabled", true),
      rclcpp::Parameter("urdf_path", std::string(CONTROLLER_SOURCE_DIR)+
                        "/validation_tests/manual/fixtures/force_test_robot.urdf")};
  auto parameters=base;
  parameters.emplace_back("trajectory.joints.Larm4_Joint.stopping_position_margin", .1);
  auto n=node(parameters);
  auto config=force_control::ForceConfigLoader::loadTrajectory(*n,"trajectory",50,"/body_state");
  const auto bounds=config.active_groups[0].joint_configs[3].position_bounds;
  ASSERT_TRUE(bounds);
  EXPECT_DOUBLE_EQ(bounds->lower,-2.9);
  EXPECT_DOUBLE_EQ(bounds->upper,2.9);
  EXPECT_FALSE(config.active_groups[0].joint_configs[0].position_bounds);
  for (double margin : {-.01, 3., 4.}) {
    auto bad_parameters=base;
    bad_parameters.emplace_back("trajectory.joints.Larm4_Joint.stopping_position_margin",margin);
    auto bad=node(bad_parameters);
    EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectory(*bad,"trajectory",50,"/body_state"),std::runtime_error);
  }
  auto missing_parameters=base;
  missing_parameters.back()=rclcpp::Parameter("urdf_path","/nonexistent/robot.urdf");
  auto missing=node(missing_parameters);
  EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectory(*missing,"trajectory",50,"/body_state"),std::runtime_error);
}

TEST_F(ForceConfigTest, TimestampBufferLoadsAndRejectsInvalidReserveOrRepeatPolicy) {
  const std::vector<rclcpp::Parameter> base{
    rclcpp::Parameter("trajectory.timing.sample_time_mode","timestamp_buffered"),
    rclcpp::Parameter("trajectory.timing.dt1_sec",.01),
    rclcpp::Parameter("trajectory.timing.preview_buffer_margin_sec",.02)};
  auto good=node(base);
  const auto c=force_control::ForceConfigLoader::loadTrajectory(*good,"trajectory",50,"/body_state");
  EXPECT_EQ(c.sample_time_mode,"timestamp_buffered");
  EXPECT_DOUBLE_EQ(c.preview_buffer_margin_sec,.02);
  for(double margin:{-.01,.3,2.}) {
    auto params=base;params.back()=rclcpp::Parameter("trajectory.timing.preview_buffer_margin_sec",margin);
    auto bad=node(params);
    EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectory(*bad,"trajectory",50,"/body_state"),std::runtime_error);
  }
  auto params=base;params.emplace_back("trajectory.timing.missing_sample_policy","repeat_last");
  auto bad=node(params);
  EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectory(*bad,"trajectory",50,"/body_state"),std::runtime_error);
  params=base;params.emplace_back("trajectory.acceleration_mpc.max_horizon_steps",2);
  auto short_horizon=node(params);
  EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectory(*short_horizon,"trajectory",50,"/body_state"),std::runtime_error);
}


TEST_F(ForceConfigTest, IndependentPredictionTimingAndCanonicalAliases) {
  auto n=node({
    rclcpp::Parameter("trajectory.timing.dt1_sec",.04),
    rclcpp::Parameter("trajectory.timing.dt2_sec",.01),
    rclcpp::Parameter("trajectory.timing.input_period_sec",.02),
    rclcpp::Parameter("trajectory.timing.control_period_sec",.02),
    rclcpp::Parameter("trajectory.timing.prediction_period_sec",.01),
    rclcpp::Parameter("trajectory.timing.prediction_horizon_sec",.06),
    rclcpp::Parameter("trajectory.timing.sample_time_mode","timestamp_buffered"),
    rclcpp::Parameter("trajectory.acceleration_mpc.max_horizon_steps",6)});
  // Same reader is used before publish_rate is configured by MpcController.
  EXPECT_DOUBLE_EQ(force_control::ForceConfigLoader::loadControlPeriod(*n,"trajectory"),.02);
  const auto c=force_control::ForceConfigLoader::loadTrajectory(*n,"trajectory",50,"/body_state");
  EXPECT_DOUBLE_EQ(c.input_period_sec,.02);
  EXPECT_DOUBLE_EQ(c.control_period_sec,.02);
  EXPECT_DOUBLE_EQ(*c.prediction_period_sec,.01);
  EXPECT_DOUBLE_EQ(*c.prediction_horizon_sec,.06);
}

TEST_F(ForceConfigTest, RejectsInvalidIndependentPredictionTiming) {
  const std::vector<rclcpp::Parameter> base={
    rclcpp::Parameter("trajectory.timing.sample_time_mode","timestamp_buffered"),
    rclcpp::Parameter("trajectory.timing.prediction_period_sec",.01),
    rclcpp::Parameter("trajectory.timing.prediction_horizon_sec",.06)};
  const std::vector<rclcpp::Parameter> invalid={
    rclcpp::Parameter("trajectory.timing.prediction_period_sec",0.),
    rclcpp::Parameter("trajectory.timing.prediction_period_sec",-.01),
    rclcpp::Parameter("trajectory.timing.prediction_period_sec",std::numeric_limits<double>::quiet_NaN()),
    rclcpp::Parameter("trajectory.timing.prediction_horizon_sec",.019),
    rclcpp::Parameter("trajectory.timing.prediction_horizon_sec",std::numeric_limits<double>::infinity()),
    rclcpp::Parameter("trajectory.timing.prediction_horizon_sec",.29),
    rclcpp::Parameter("trajectory.acceleration_mpc.max_horizon_steps",5),
    rclcpp::Parameter("trajectory.timing.sample_time_mode","header_stamp")};
  for(const auto& bad:invalid) {
    auto parameters=base;parameters.push_back(bad);auto n=node(parameters);
    EXPECT_THROW(force_control::ForceConfigLoader::loadTrajectory(*n,"trajectory",50,"/body_state"),
                 std::runtime_error) << bad.get_name();
  }
}

TEST_F(ForceConfigTest, LegacyTimingStillDerivesPredictionDefaults) {
  auto n=node({rclcpp::Parameter("trajectory.timing.dt1_sec",.025),
               rclcpp::Parameter("trajectory.timing.dt2_sec",.01)});
  const auto c=force_control::ForceConfigLoader::loadTrajectory(*n,"trajectory",100,"/body_state");
  EXPECT_DOUBLE_EQ(c.input_period_sec,.025);
  EXPECT_DOUBLE_EQ(c.control_period_sec,.01);
  EXPECT_DOUBLE_EQ(*c.prediction_period_sec,.025);
  EXPECT_DOUBLE_EQ(*c.prediction_horizon_sec,3*.025);
}

#ifdef CONTROLLER_SOURCE_DIR
TEST_F(ForceConfigTest, SingleMz2603YamlContainsMergedForceSettings) {
  rclcpp::NodeOptions options;
  const std::string root=std::string(CONTROLLER_SOURCE_DIR)+"/config/";
  options.arguments({"--ros-args","--params-file",root+"MZ2603_V1.0/controller.yaml"});
  auto n=std::make_shared<rclcpp::Node>("mpc_node",options);
  const auto c=force_control::ForceConfigLoader::loadTrajectory(*n,"viservo.force_control",200,"/body_state");
  EXPECT_DOUBLE_EQ(c.control_period_sec,.005);
  EXPECT_DOUBLE_EQ(c.input_period_sec,.02);
  EXPECT_DOUBLE_EQ(*c.prediction_period_sec,.02);
  EXPECT_DOUBLE_EQ(*c.prediction_horizon_sec,.06);
  EXPECT_EQ(c.sample_time_mode,"timestamp_buffered");
  EXPECT_DOUBLE_EQ(c.acceleration_mpc.acceleration_weight,.012);
  EXPECT_DOUBLE_EQ(c.acceleration_mpc.acceleration_change_weight,.1);
  const auto force=force_control::ForceConfigLoader::loadProcessor(
      *n,"forcectrl_processor",200,true);
  ASSERT_EQ(force.inertial_parameters.size(),14U);
  EXPECT_DOUBLE_EQ(force.inertial_parameters.at("Larm1_Joint")[0],2.2774203976431);
  EXPECT_DOUBLE_EQ(force.inertial_parameters.at("Rarm1_Joint")[0],1.69904493157293);
}
#endif

}  // namespace

TEST_F(ForceConfigTest, BatchThresholdIsSecondsAndCanOverrideDefault) {
  auto n=node({rclcpp::Parameter("viservo.force_control.timing.sample_time_mode","timestamp_buffered"),
               rclcpp::Parameter("batch_trajectory.connect_time_theshold",.06),
               rclcpp::Parameter("batch_trajectory.max_points",int64_t(512))});
  const auto c=force_control::ForceConfigLoader::loadBatchTrajectory(*n,50,"/body_state");
  EXPECT_DOUBLE_EQ(c.connect_time_theshold,.06);EXPECT_EQ(c.batch_max_points,512u);
  EXPECT_TRUE(c.reference_trace_path.empty());
  EXPECT_EQ(c.reference_trace_max_rows,20000u);EXPECT_EQ(c.reference_trace_stride,1u);
}
TEST_F(ForceConfigTest, BatchReferenceTraceRejectsUnboundedOrZeroBudgets) {
  for(const auto* key:{"max_rows","stride"}) for(int64_t value:{int64_t(0),int64_t(-1),int64_t(100001)}) {
    auto n=node({rclcpp::Parameter("viservo.force_control.timing.sample_time_mode","timestamp_buffered"),
                 rclcpp::Parameter(std::string("batch_trajectory.reference_trace.")+key,value)});
    EXPECT_THROW(force_control::ForceConfigLoader::loadBatchTrajectory(*n,50,"/body_state"),std::runtime_error);
  }
}
TEST_F(ForceConfigTest, BatchRejectsInvalidThresholdAndCapacity) {
  for(double value:{-.01,std::numeric_limits<double>::quiet_NaN(),31.}) {
    auto n=node({rclcpp::Parameter("viservo.force_control.timing.sample_time_mode","timestamp_buffered"),
                 rclcpp::Parameter("batch_trajectory.connect_time_theshold",value)});
    EXPECT_THROW(force_control::ForceConfigLoader::loadBatchTrajectory(*n,50,"/body_state"),std::runtime_error);
  }
  auto n=node({rclcpp::Parameter("viservo.force_control.timing.sample_time_mode","timestamp_buffered"),
               rclcpp::Parameter("batch_trajectory.max_points",int64_t(1))});
  EXPECT_THROW(force_control::ForceConfigLoader::loadBatchTrajectory(*n,50,"/body_state"),std::runtime_error);
}
#ifdef CONTROLLER_SOURCE_DIR
TEST_F(ForceConfigTest, Mz2603BatchYamlLoadsThroughRuntimeLoader) {
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args","--params-file",std::string(CONTROLLER_SOURCE_DIR)+"/config/MZ2603_V1.0/controller.yaml"});
  auto n=std::make_shared<rclcpp::Node>("batch_yaml_test",options);
  EXPECT_TRUE(n->declare_parameter<bool>("batch_trajectory.enabled",false));
  auto c=force_control::ForceConfigLoader::loadBatchTrajectory(*n,200,"/body_state");
  EXPECT_DOUBLE_EQ(c.control_period_sec,.005);
  EXPECT_DOUBLE_EQ(c.connect_time_theshold,.02);EXPECT_EQ(c.batch_max_points,4096u);
  EXPECT_DOUBLE_EQ(*c.prediction_horizon_sec,.06);EXPECT_DOUBLE_EQ(*c.prediction_period_sec,.02);
  EXPECT_EQ(c.active_groups.size(),9u);
}
#endif

TEST_F(ForceConfigTest, FeedbackTimeoutDefaultsToOneHundredMsAndHonorsOverrides) {
  for (double timeout : {0.1, 0.2}) {
    auto n=node({
      rclcpp::Parameter("trajectory.active_joint_groups",std::vector<std::string>{"left_gripper"}),
      rclcpp::Parameter("trajectory.body_state_timeout_sec",timeout),
      rclcpp::Parameter("forcectrl_processor.body_state_timeout_sec",timeout)});
    EXPECT_DOUBLE_EQ(force_control::ForceConfigLoader::loadTrajectory(
        *n,"trajectory",50.,"/body_state").body_state_timeout_sec,timeout);
    const auto processor=force_control::ForceConfigLoader::loadProcessor(
        *n,"forcectrl_processor",50.,false);
    EXPECT_DOUBLE_EQ(processor.body_state_timeout_sec,timeout);
    EXPECT_DOUBLE_EQ(processor.max_tracking_state_age_sec,timeout);
  }
  auto n=node({rclcpp::Parameter("trajectory.active_joint_groups",std::vector<std::string>{"left_gripper"})});
  EXPECT_DOUBLE_EQ(force_control::ForceConfigLoader::loadTrajectory(
      *n,"trajectory",50.,"/body_state").body_state_timeout_sec,.1);
  EXPECT_DOUBLE_EQ(force_control::ForceConfigLoader::loadProcessor(
      *n,"forcectrl_processor",50.,false).body_state_timeout_sec,.1);
}
