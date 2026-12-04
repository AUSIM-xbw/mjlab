#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>

#include "morphi_msgs/msg/fsm_state.hpp"
#include "wb_chain.h"
#include "force_control/forcectrl_processor.hpp"
#include "force_control/trajectory_batch_adapter.h"
#include <thread>
#include <chrono>

namespace {

class WbChainCharacterizationTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        if (!rclcpp::ok()) {
            int argc = 0;
            char** argv = nullptr;
            rclcpp::init(argc, argv);
        }
    }

    static void TearDownTestSuite() {
        if (rclcpp::ok()) rclcpp::shutdown();
    }

    void SetUp() override {
        node_ = std::make_shared<rclcpp::Node>("test_wb_chain_characterization");
    }

    WbParams makeParams(bool limits_ready = true) const {
        WbParams params;
        params.wb_dt = 0.1;
        params.wb_T = 3;
        params.wb_max_iter = 1;
        params.wb_max_mpc_time = 1.0;
        params.wb_du_threshold = 1e-6;
        params.wb_limits_ready = limits_ready;
        params.wb_finish_sign_time_offset = 100.0;
        params.wb_state_transition_time_offset = 100.0;
        params.wb_deadzone_scale_switch_time_offset = 100.0;
        params.body_joint_limit_map["Larm1_Joint"] =
            JointLimitConfig{-2.0, 2.0, 3.0, 10.0};
        params.body_joint_limit_map["Larm2_Joint"] =
            JointLimitConfig{-2.0, 2.0, 3.0, 10.0};
        params.wb_arm_matrix_q = {10.0};
        params.wb_arm_matrix_r = {0.1};
        params.wb_arm_matrix_rd = {0.1};
        params.wb_gripper_enable_staged = false;
        return params;
    }

    WbPubHandles makePublishers() const {
        WbPubHandles pubs;
        pubs.body_cmd_pub = node_->create_publisher<sensor_msgs::msg::JointState>(
            "/test/wb/body_cmd", 10);
        pubs.cmd_vel_pub = node_->create_publisher<geometry_msgs::msg::Twist>(
            "/test/wb/cmd_vel", 10);
        pubs.ref_path_pub = node_->create_publisher<nav_msgs::msg::Path>(
            "/test/wb/ref_path", 10);
        pubs.whole_body_base_path_pub = node_->create_publisher<nav_msgs::msg::Path>(
            "/test/wb/whole_body_base_path", 10);
        pubs.finish_sign_pub = node_->create_publisher<std_msgs::msg::Int8>(
            "/test/wb/finish", 10);
        return pubs;
    }

    std::unique_ptr<WbChain> makeChain(const WbParams& params) {
        return std::make_unique<WbChain>(
            params, makePublishers(), node_->get_clock(), node_->get_logger(),
            state_machine_, deadzone_scale_x10_,
            [this]() { ++transition_count_; });
    }

    std::unique_ptr<WbChain> makeBatchChain(bool external=false, bool clamp=false) {
        node_->declare_parameter<bool>("batch_trajectory.enabled",true);
        node_->declare_parameter<double>("batch_trajectory.connect_time_theshold",.02);
        node_->declare_parameter<std::string>("viservo.force_control.timing.sample_time_mode","timestamp_buffered");
        node_->declare_parameter<std::vector<std::string>>("viservo.force_control.active_joint_groups",{"left_arm"});
        node_->declare_parameter<std::vector<std::string>>("viservo.force_control.groups.left_arm.joints",{"Larm1_Joint","Larm2_Joint"});
        node_->declare_parameter<double>("viservo.force_control.acceleration_mpc.time_limit_sec",.05);
        auto params=makeParams();params.wb_dt=.02;params.wb_T=3;
        params.callback_use_comm_proxy_position_limits=clamp;
        params.callback_comm_proxy_position_limit_map["Larm1_Joint"]={-.05,.05};
        params.callback_comm_proxy_position_limit_map["Larm2_Joint"]={-.05,.05};
        const std::unordered_set<std::string> owned{"Larm1_Joint","Larm2_Joint"};
        return std::make_unique<WbChain>(params,makePublishers(),node_->get_clock(),node_->get_logger(),
            state_machine_,deadzone_scale_x10_,[this](){++transition_count_;},nullptr,node_.get(),external?&owned:nullptr);
    }
    trajectory_msgs::msg::JointTrajectory::SharedPtr batchMessage() {
        auto m=std::make_shared<trajectory_msgs::msg::JointTrajectory>();
        m->header.stamp.sec=100;m->joint_names={"Larm1_Joint","Larm2_Joint"};
        for(int t=0;t<=1000;t+=20) {
            trajectory_msgs::msg::JointTrajectoryPoint pt;
            pt.time_from_start.sec=100+t/1000;pt.time_from_start.nanosec=(t%1000)*1000000;
            pt.positions={.1*t/1000.,-.1*t/1000.};m->points.push_back(pt);
        }
        return m;
    }

    WbRuntimeData makeRuntime(bool with_base) const {
        WbRuntimeData runtime;
        runtime.traj.joint_names = with_base
            ? std::vector<std::string>{
                "base_x_joint", "base_y_joint", "base_yaw_joint", "Larm1_Joint"}
            : std::vector<std::string>{"Larm1_Joint"};
        for (size_t i = 0; i < runtime.traj.joint_names.size(); ++i) {
            runtime.joint_name_to_index[runtime.traj.joint_names[i]] = i;
        }
        runtime.body_joint_names = {"Larm1_Joint"};
        for (int k = 0; k < 3; ++k) {
            trajectory_msgs::msg::JointTrajectoryPoint point;
            point.positions.assign(runtime.traj.joint_names.size(), 0.0);
            point.velocities.assign(runtime.traj.joint_names.size(), 0.0);
            point.positions.back() = 0.4;
            point.time_from_start.sec = 0;
            point.time_from_start.nanosec = static_cast<uint32_t>(k * 100000000);
            runtime.traj.points.push_back(point);
        }
        return runtime;
    }

    std::shared_ptr<rclcpp::Node> node_;
    WorkChainStateMachine state_machine_{
        WorkChainState::IDLE, UpperHoldState::HOLD_OFF};
    std::atomic<int> deadzone_scale_x10_{10};
    int transition_count_ = 0;
};

TEST_F(WbChainCharacterizationTest, SharedOwnedInputIsClampedBeforeEarlyReturn) {
    auto chain=makeBatchChain(true,true);
    auto msg=batchMessage();
    const auto original=*msg;
    WbRuntimeData runtime; double start=0;
    ASSERT_TRUE(chain->validateTraj(msg,runtime,start));
    ASSERT_TRUE(runtime.external_joint_only);
    // The callback submits this complete message to SharedTrajectory, not rt.traj.
    force_control::TimedTrajectoryBatch decoded; std::string error;
    ASSERT_TRUE(force_control::decodeTrajectoryBatch(*msg,4096,decoded,error));
    EXPECT_EQ(msg->header,original.header);
    EXPECT_EQ(msg->joint_names,original.joint_names);
    ASSERT_EQ(decoded.positions.size(),original.points.size());
    for(size_t i=0;i<msg->points.size();++i) {
        EXPECT_EQ(msg->points[i].time_from_start,original.points[i].time_from_start);
        EXPECT_DOUBLE_EQ(decoded.positions[i][0],std::min(.05,original.points[i].positions[0]));
        EXPECT_DOUBLE_EQ(decoded.positions[i][1],std::max(-.05,original.points[i].positions[1]));
    }
}

TEST_F(WbChainCharacterizationTest, BatchInputUsesClampedPositionsAndOriginalClock) {
    auto chain=makeBatchChain(false,true);
    auto msg=batchMessage();
    const auto original=*msg;
    WbRuntimeData runtime; double start=0;
    ASSERT_TRUE(chain->validateTraj(msg,runtime,start));
    ASSERT_TRUE(runtime.batch_input);
    EXPECT_EQ(runtime.batch_input->header,original.header);
    for(size_t i=0;i<msg->points.size();++i) {
        EXPECT_EQ(runtime.batch_input->points[i].time_from_start,original.points[i].time_from_start);
        EXPECT_EQ(runtime.batch_input->points[i].positions,msg->points[i].positions);
    }
    EXPECT_DOUBLE_EQ(runtime.batch_input->points.back().positions[0],.05);
    EXPECT_DOUBLE_EQ(runtime.batch_input->points.back().positions[1],-.05);
}

TEST_F(WbChainCharacterizationTest, SharedOwnedOnlyPacketKeepsWbLifecycleWithoutSecondMpc) {
    auto chain=makeBatchChain(true);
    EXPECT_FALSE(chain->batchControlEnabled());
    auto msg=batchMessage();
    msg->joint_names.push_back("Head2_Joint");
    for (auto& point:msg->points) point.positions.push_back(std::numeric_limits<double>::quiet_NaN());
    msg->joint_names.push_back("unknown_joint");
    for (auto& point:msg->points) point.positions.push_back(std::numeric_limits<double>::infinity());
    WbRuntimeData runtime;double start=0;
    ASSERT_TRUE(chain->validateTraj(msg,runtime,start));
    EXPECT_TRUE(runtime.external_joint_only);
    EXPECT_TRUE(runtime.traj.joint_names.empty());
    chain->ingestPending(runtime,start);
    WbInput input;input.has_body_state=true;input.fsm_state_code=morphi_msgs::msg::FsmState::STATE_MODEL;
    EXPECT_EQ(chain->activateIfReady(start,false,true,input),ActivateResult::ACTIVATED);
    EXPECT_EQ(state_machine_.snapshot().chain,WorkChainState::WB_ACTIVE);
    sensor_msgs::msg::JointState command;geometry_msgs::msg::Twist velocity;
    FeedbackSnapshot feedback;feedback.has_body_state=true;
    chain->readControlInto(command,velocity,feedback);
    EXPECT_EQ(std::count(command.name.begin(),command.name.end(),"Larm1_Joint"),0);
    EXPECT_EQ(std::count(command.name.begin(),command.name.end(),"Head2_Joint"),0);
}

TEST_F(WbChainCharacterizationTest, SharedCalibrationOnlyPacketReachesExternalExecutor) {
    auto chain=makeBatchChain(true);
    auto msg=batchMessage();
    msg->joint_names.push_back("Head2_Joint");
    for (auto& point:msg->points) {
        point.positions.assign(3,std::numeric_limits<double>::quiet_NaN());
        point.velocities={.2,-.3,0};
    }
    WbRuntimeData runtime; double start=0;
    ASSERT_TRUE(chain->validateTraj(msg,runtime,start));
    EXPECT_TRUE(runtime.external_joint_only);
    EXPECT_TRUE(runtime.traj.joint_names.empty());
    EXPECT_EQ(runtime.traj.points.size(),msg->points.size());
    EXPECT_EQ(runtime.traj.points.back().time_from_start,msg->points.back().time_from_start);
}

TEST_F(WbChainCharacterizationTest, NormalizesPartialBaseAndClampsBodyJointValues) {
    auto chain = makeChain(makeParams());
    auto msg = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    msg->joint_names = {"Larm2_Joint", "base_x_joint", "Larm1_Joint", "unknown"};
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions = {3.0, 1.0, -3.0, 5.0};
    point.velocities = {9.0, 0.0, -9.0, 0.0};
    point.accelerations = {20.0, 0.0, -20.0, 0.0};
    msg->points.push_back(point);

    WbRuntimeData output;
    double start_sec = -1.0;
    ASSERT_TRUE(chain->validateTraj(msg, output, start_sec));

    EXPECT_EQ(output.traj.joint_names,
              (std::vector<std::string>{"Larm1_Joint", "Larm2_Joint"}));
    ASSERT_EQ(output.traj.points.size(), 3u);
    for (const auto& normalized : output.traj.points) {
        ASSERT_EQ(normalized.positions.size(), 2u);
        EXPECT_NEAR(normalized.positions[0], -2.0, 1e-12);
        EXPECT_NEAR(normalized.positions[1], 2.0, 1e-12);
        EXPECT_NEAR(normalized.velocities[0], -3.0, 1e-12);
        EXPECT_NEAR(normalized.velocities[1], 3.0, 1e-12);
        EXPECT_NEAR(normalized.accelerations[0], -10.0, 1e-12);
        EXPECT_NEAR(normalized.accelerations[1], 10.0, 1e-12);
    }
}

TEST_F(WbChainCharacterizationTest, ArmOnlyTrajectoryActivatesWithoutOdometry) {
    auto chain = makeChain(makeParams());
    chain->ingestPending(makeRuntime(false), node_->now().seconds());

    EXPECT_EQ(chain->activateIfReady(node_->now().seconds(), false, true),
              ActivateResult::ACTIVATED);
    EXPECT_EQ(state_machine_.snapshot().chain, WorkChainState::WB_ACTIVE);
    EXPECT_EQ(state_machine_.snapshot().hold, UpperHoldState::HOLD_OFF);
    EXPECT_FALSE(chain->pendingValid());
}

TEST_F(WbChainCharacterizationTest, ChassisTrajectoryWithoutOdometryIsAbandoned) {
    auto chain = makeChain(makeParams());
    chain->ingestPending(makeRuntime(true), node_->now().seconds());

    EXPECT_EQ(chain->activateIfReady(node_->now().seconds(), false, true),
              ActivateResult::FAILED);
    EXPECT_EQ(state_machine_.snapshot().chain, WorkChainState::IDLE);
    EXPECT_FALSE(chain->pendingValid());
}

TEST_F(WbChainCharacterizationTest, FailedSolveWritesReadableStandstillPlan) {
    auto params = makeParams(false);
    auto chain = makeChain(params);
    chain->ingestPending(makeRuntime(false), node_->now().seconds());
    ASSERT_EQ(chain->activateIfReady(node_->now().seconds(), false, true),
              ActivateResult::ACTIVATED);

    std::unordered_map<std::string, double> body_state{{"Larm1_Joint", 0.4}};
    WbInput input;
    input.has_body_state = true;
    input.fsm_state_code = morphi_msgs::msg::FsmState::STATE_MOTION;
    input.body_state_pos_map = &body_state;
    chain->tick(input);
    ASSERT_TRUE(chain->hasActivePlan());

    FeedbackSnapshot feedback;
    feedback.has_body_state = true;
    feedback.body_state_pos = body_state;
    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    chain->readControlInto(body_cmd, cmd_vel, feedback);

    ASSERT_EQ(body_cmd.name.size(), 9u);
    ASSERT_EQ(body_cmd.position.size(), body_cmd.name.size());
    ASSERT_EQ(body_cmd.velocity.size(), body_cmd.name.size());
    const auto arm_it = std::find(
        body_cmd.name.begin(), body_cmd.name.end(), "Larm1_Joint");
    ASSERT_NE(arm_it, body_cmd.name.end());
    const auto arm_index = static_cast<size_t>(
        std::distance(body_cmd.name.begin(), arm_it));
    EXPECT_NEAR(body_cmd.position[arm_index], 0.4, 1e-12);
    EXPECT_NEAR(body_cmd.velocity[arm_index], 0.0, 1e-12);
    EXPECT_NEAR(cmd_vel.linear.x, 0.0, 1e-12);
    EXPECT_NEAR(cmd_vel.linear.y, 0.0, 1e-12);
    EXPECT_NEAR(cmd_vel.angular.z, 0.0, 1e-12);
    for (const auto& hub_name : kHubJointNames) {
        const auto hub_it = std::find(body_cmd.name.begin(), body_cmd.name.end(), hub_name);
        ASSERT_NE(hub_it, body_cmd.name.end());
        const auto hub_index = static_cast<size_t>(
            std::distance(body_cmd.name.begin(), hub_it));
        EXPECT_NEAR(body_cmd.velocity[hub_index], 0.0, 1e-12);
    }
}

TEST_F(WbChainCharacterizationTest, ArmOnlySolveProducesFiniteReadablePlan) {
    auto chain = makeChain(makeParams());
    chain->ingestPending(makeRuntime(false), node_->now().seconds());
    ASSERT_EQ(chain->activateIfReady(node_->now().seconds(), false, true),
              ActivateResult::ACTIVATED);

    std::unordered_map<std::string, double> body_state{{"Larm1_Joint", 0.1}};
    WbInput input;
    input.has_body_state = true;
    input.fsm_state_code = morphi_msgs::msg::FsmState::STATE_MOTION;
    input.body_state_pos_map = &body_state;
    chain->tick(input);
    ASSERT_TRUE(chain->hasActivePlan());

    FeedbackSnapshot feedback;
    feedback.has_body_state = true;
    feedback.body_state_pos = body_state;
    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    chain->readControlInto(body_cmd, cmd_vel, feedback);

    const auto arm_it = std::find(
        body_cmd.name.begin(), body_cmd.name.end(), "Larm1_Joint");
    ASSERT_NE(arm_it, body_cmd.name.end());
    const auto arm_index = static_cast<size_t>(
        std::distance(body_cmd.name.begin(), arm_it));
    ASSERT_LT(arm_index, body_cmd.position.size());
    ASSERT_LT(arm_index, body_cmd.velocity.size());
    EXPECT_TRUE(std::isfinite(body_cmd.position[arm_index]));
    EXPECT_TRUE(std::isfinite(body_cmd.velocity[arm_index]));
    EXPECT_TRUE(std::isfinite(cmd_vel.linear.x));
    EXPECT_TRUE(std::isfinite(cmd_vel.linear.y));
    EXPECT_TRUE(std::isfinite(cmd_vel.angular.z));
}

}  // namespace

TEST_F(WbChainCharacterizationTest, BatchEntryRetainsSourceClockAndEmitsTimedAccelerationFrame) {
    auto chain=makeBatchChain();auto msg=batchMessage();
    WbRuntimeData data;double start=0;
    ASSERT_TRUE(chain->validateTraj(msg,data,start));ASSERT_TRUE(data.batch_input);
    EXPECT_EQ(data.batch_input->header.stamp.sec,100);
    sensor_msgs::msg::JointState measured;measured.name=msg->joint_names;
    measured.position={0,0};measured.velocity={0,0};chain->observeBatchBodyState(measured);
    FeedbackSnapshot fb;fb.has_body_state=true;fb.body_state_pos={{"Larm1_Joint",0},{"Larm2_Joint",0}};
    WbInput input;input.has_body_state=true;input.feedback=&fb;
    input.fsm_state_code=morphi_msgs::msg::FsmState::STATE_MOTION;
    chain->ingestPending(data,start);
    ASSERT_EQ(chain->activateIfReady(node_->now().seconds(),false,true,input),ActivateResult::ACTIVATED);
    ASSERT_TRUE(chain->batchControlActive());
    std::this_thread::sleep_for(std::chrono::milliseconds(21));chain->observeBatchBodyState(measured);
    sensor_msgs::msg::JointState cmd;geometry_msgs::msg::Twist vel;force_control::BodyCmdAux aux;
    chain->readControlInto(cmd,vel,fb,&aux);
    ASSERT_TRUE(aux.tracking_reference_required);ASSERT_TRUE(aux.tracking_reference);
    ASSERT_EQ(aux.acceleration.name.size(),2u);EXPECT_GT(cmd.position[0],0);
    EXPECT_EQ(aux.tracking_reference->position[0],cmd.position[0]);
    EXPECT_TRUE(std::isfinite(aux.acceleration.acceleration[0]));
    // A batch containing only committed/too-close nodes cannot replace it.
    msg->points.resize(2);ASSERT_TRUE(chain->validateTraj(msg,data,start));chain->ingestPending(data,start);
    EXPECT_EQ(chain->activateIfReady(node_->now().seconds(),false,true,input),ActivateResult::FAILED);
    EXPECT_TRUE(chain->batchControlActive());
    data.stop_requested=true;data.batch_input.reset();chain->ingestPending(data,start);
    EXPECT_EQ(chain->activateIfReady(node_->now().seconds(),false,true,input),ActivateResult::ACTIVATED);
    // Stops must brake in the owner of the integrated arm state, not transfer
    // arms to the chassis jerk executor (which never owned those variables).
    EXPECT_TRUE(chain->batchControlActive());
    chain->clearPlans();EXPECT_FALSE(chain->batchControlActive());
}
TEST_F(WbChainCharacterizationTest, BatchValidationRejectsDuplicateTimesBeforeLegacyFallback) {
    auto chain=makeBatchChain();auto msg=batchMessage();msg->points[2].time_from_start=msg->points[1].time_from_start;
    WbRuntimeData data;double start=0;EXPECT_FALSE(chain->validateTraj(msg,data,start));
    msg=batchMessage();msg->points[5].positions[0]=INFINITY;EXPECT_FALSE(chain->validateTraj(msg,data,start));
}

TEST_F(WbChainCharacterizationTest, BatchDecoderFiltersUnknownPositionsWithoutChangingTimeOrColumns) {
    auto msg=batchMessage();
    const auto original=*msg;
    msg->joint_names={"UnknownBefore", "Larm1_Joint", "UnknownBetween", "Larm2_Joint", "UnknownAfter"};
    for(auto& point:msg->points)
        point.positions={NAN,point.positions[0],INFINITY,point.positions[1],-INFINITY};
    force_control::TimedTrajectoryBatch decoded;std::string error;
    // The generic decoder remains strict unless an explicit supported list is supplied.
    EXPECT_FALSE(force_control::decodeTrajectoryBatch(*msg,4096,decoded,error));
    EXPECT_NE(error.find("nonfinite_position"),std::string::npos);
    ASSERT_TRUE(force_control::decodeTrajectoryBatch(*msg,4096,decoded,error,&kWbCanonicalJointOrder));
    EXPECT_EQ(decoded.names,original.joint_names);
    EXPECT_EQ(decoded.stamp_ns,100000000000LL);
    ASSERT_EQ(decoded.positions.size(),original.points.size());
    for(std::size_t i=0;i<original.points.size();++i) {
        EXPECT_EQ(decoded.positions[i],original.points[i].positions);
        const auto& t=original.points[i].time_from_start;
        EXPECT_EQ(decoded.times[i],std::int64_t(t.sec)*1000000000LL+t.nanosec);
    }
    EXPECT_TRUE(std::isnan(msg->points[0].positions[0])); // Caller-owned input stays unchanged.
}

TEST_F(WbChainCharacterizationTest, BatchUnknownNonfiniteJointsStillExecuteSupportedArm) {
    auto chain=makeBatchChain();auto msg=batchMessage();
    msg->joint_names={"UnknownBefore", "Larm1_Joint", "UnknownBetween", "Larm2_Joint", "UnknownAfter"};
    for(auto& point:msg->points)
        point.positions={NAN,point.positions[0],INFINITY,point.positions[1],-INFINITY};
    WbRuntimeData data;double start=0;
    ASSERT_TRUE(chain->validateTraj(msg,data,start));
    const std::vector<std::string> names={"Larm1_Joint","Larm2_Joint"};
    EXPECT_EQ(data.traj.joint_names,names);
    ASSERT_EQ(data.traj.points.size(),msg->points.size());
    for(std::size_t i=0;i<msg->points.size();++i) {
        ASSERT_EQ(data.traj.points[i].positions.size(),2u);
        EXPECT_EQ(data.traj.points[i].positions[0],msg->points[i].positions[1]);
        EXPECT_EQ(data.traj.points[i].positions[1],msg->points[i].positions[3]);
    }
    sensor_msgs::msg::JointState measured;measured.name=names;
    measured.position={0,0};measured.velocity={0,0};chain->observeBatchBodyState(measured);
    FeedbackSnapshot fb;fb.has_body_state=true;fb.body_state_pos={{"Larm1_Joint",0},{"Larm2_Joint",0}};
    WbInput input;input.has_body_state=true;input.feedback=&fb;
    input.fsm_state_code=morphi_msgs::msg::FsmState::STATE_MOTION;
    chain->ingestPending(data,start);
    ASSERT_EQ(chain->activateIfReady(node_->now().seconds(),false,true,input),ActivateResult::ACTIVATED);
    ASSERT_TRUE(chain->batchControlActive());
    std::this_thread::sleep_for(std::chrono::milliseconds(21));chain->observeBatchBodyState(measured);
    sensor_msgs::msg::JointState cmd;geometry_msgs::msg::Twist vel;force_control::BodyCmdAux aux;
    chain->readControlInto(cmd,vel,fb,&aux);
    ASSERT_TRUE(aux.tracking_reference);
    ASSERT_EQ(aux.tracking_reference->name,names);
    EXPECT_GT(aux.tracking_reference->position[0],0);
    EXPECT_LT(aux.tracking_reference->position[1],0);
    for(double q:aux.tracking_reference->position) EXPECT_TRUE(std::isfinite(q));
    for(double v:aux.tracking_reference->velocity) EXPECT_TRUE(std::isfinite(v));
    for(double a:aux.acceleration.acceleration) EXPECT_TRUE(std::isfinite(a));
}

TEST_F(WbChainCharacterizationTest, BatchUnknownFilteringDoesNotRelaxOtherValidation) {
    auto chain=makeBatchChain();
    const auto mixed=[&]() {
        auto msg=batchMessage();msg->joint_names.push_back("Unknown");
        for(auto& point:msg->points)point.positions.push_back(NAN);
        return msg;
    };
    WbRuntimeData data;double start=0;
    auto msg=mixed();msg->points[5].positions[0]=-INFINITY;
    EXPECT_FALSE(chain->validateTraj(msg,data,start));
    msg=mixed();msg->points[5].positions[1]=INFINITY;
    EXPECT_FALSE(chain->validateTraj(msg,data,start));
    msg=mixed();msg->points[5].positions.pop_back();
    EXPECT_FALSE(chain->validateTraj(msg,data,start));
    msg=mixed();msg->joint_names.push_back("Unknown");
    for(auto& point:msg->points)point.positions.push_back(NAN);
    EXPECT_FALSE(chain->validateTraj(msg,data,start));
    msg=mixed();msg->joint_names.back()="";
    EXPECT_FALSE(chain->validateTraj(msg,data,start));
    msg=mixed();msg->points[3].time_from_start=msg->points[2].time_from_start;
    EXPECT_FALSE(chain->validateTraj(msg,data,start));
    msg=mixed();msg->joint_names={"Unknown"};
    for(auto& point:msg->points)point.positions={NAN};
    EXPECT_FALSE(chain->validateTraj(msg,data,start));
}

TEST_F(WbChainCharacterizationTest, BatchKnownNanSentinelsDoNotBlockOtherJoints) {
    auto chain=makeBatchChain();auto msg=batchMessage();
    msg->joint_names={"base_x_joint", "Larm1_Joint", "base_y_joint", "Larm2_Joint", "base_yaw_joint", "Head2_Joint"};
    for(auto& point:msg->points)
        point.positions={NAN,point.positions[0],NAN,point.positions[1],NAN,NAN};
    WbRuntimeData data;double start=0;
    ASSERT_TRUE(chain->validateTraj(msg,data,start));
    const std::vector<std::string> names={"Larm1_Joint","Larm2_Joint"};
    EXPECT_EQ(data.traj.joint_names,names);
    ASSERT_TRUE(data.batch_input);
    EXPECT_EQ(data.batch_input->joint_names,names);
    EXPECT_EQ(data.batch_input->header.stamp,msg->header.stamp);
    for(std::size_t k=0;k<msg->points.size();++k) {
        EXPECT_EQ(data.batch_input->points[k].time_from_start,msg->points[k].time_from_start);
        EXPECT_EQ(data.batch_input->points[k].positions,
                  std::vector<double>({msg->points[k].positions[1],msg->points[k].positions[3]}));
    }
    ASSERT_EQ(data.traj.points.size(),msg->points.size());
    for(std::size_t i=0;i<msg->points.size();++i) {
        ASSERT_EQ(data.traj.points[i].positions.size(),2u);
        EXPECT_EQ(data.traj.points[i].positions[0],msg->points[i].positions[1]);
        EXPECT_EQ(data.traj.points[i].positions[1],msg->points[i].positions[3]);
    }
    sensor_msgs::msg::JointState measured;measured.name=names;
    measured.position={0,0};measured.velocity={0,0};chain->observeBatchBodyState(measured);
    FeedbackSnapshot fb;fb.has_body_state=true;fb.body_state_pos={{"Larm1_Joint",0},{"Larm2_Joint",0}};
    WbInput input;input.has_body_state=true;input.feedback=&fb;
    input.fsm_state_code=morphi_msgs::msg::FsmState::STATE_MOTION;
    chain->ingestPending(data,start);
    ASSERT_EQ(chain->activateIfReady(node_->now().seconds(),false,true,input),ActivateResult::ACTIVATED);
    ASSERT_TRUE(chain->batchControlActive());
    std::this_thread::sleep_for(std::chrono::milliseconds(21));chain->observeBatchBodyState(measured);
    sensor_msgs::msg::JointState cmd;geometry_msgs::msg::Twist vel;force_control::BodyCmdAux aux;
    chain->readControlInto(cmd,vel,fb,&aux);
    ASSERT_TRUE(aux.tracking_reference);
    ASSERT_EQ(aux.tracking_reference->name,names);
    EXPECT_GT(aux.tracking_reference->position[0],0);
    EXPECT_LT(aux.tracking_reference->position[1],0);
    for(double q:aux.tracking_reference->position) EXPECT_TRUE(std::isfinite(q));
    for(double v:aux.tracking_reference->velocity) EXPECT_TRUE(std::isfinite(v));
    for(double a:aux.acceleration.acceleration) EXPECT_TRUE(std::isfinite(a));
}

TEST_F(WbChainCharacterizationTest, BatchMixedNanColumnIsExcludedWithoutRejectingRemainingJoint) {
    auto chain=makeBatchChain();auto msg=batchMessage();
    msg->points[5].positions[0]=NAN;
    WbRuntimeData data;double start=0;
    ASSERT_TRUE(chain->validateTraj(msg,data,start));
    ASSERT_TRUE(data.batch_input);
    EXPECT_EQ(data.batch_input->joint_names,std::vector<std::string>({"Larm2_Joint"}));
    sensor_msgs::msg::JointState measured;measured.name={"Larm2_Joint"};measured.position={0};
    chain->observeBatchBodyState(measured);
    FeedbackSnapshot fb;fb.has_body_state=true;fb.body_state_pos={{"Larm2_Joint",0}};
    WbInput input;input.has_body_state=true;input.feedback=&fb;
    input.fsm_state_code=morphi_msgs::msg::FsmState::STATE_MOTION;
    chain->ingestPending(data,start);
    ASSERT_EQ(chain->activateIfReady(node_->now().seconds(),false,true,input),ActivateResult::ACTIVATED);
    std::this_thread::sleep_for(std::chrono::milliseconds(21));chain->observeBatchBodyState(measured);
    sensor_msgs::msg::JointState cmd;geometry_msgs::msg::Twist vel;force_control::BodyCmdAux aux;
    chain->readControlInto(cmd,vel,fb,&aux);
    EXPECT_EQ(std::find(cmd.name.begin(),cmd.name.end(),"Larm1_Joint"),cmd.name.end());
    ASSERT_EQ(cmd.name.front(),"Larm2_Joint");
    EXPECT_LT(cmd.position[0],0);
    ASSERT_TRUE(aux.tracking_reference);EXPECT_TRUE(aux.tracking_reference->partial_targets);
}
