#include <cmath>
#include <limits>
#include <memory>
#include <unordered_map>

#include <gtest/gtest.h>

#include "controller_inbox.h"

namespace {

TEST(ControllerInbox, StopTransitionsInvalidateTeleopInputsAndPublications) {
    ControllerInbox inbox;
    morphi_msgs::msg::FsmState state;
    state.state_code = 2; inbox.storeFsmState(state);
    const auto teleop = inbox.modelSession();
    auto target = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    EXPECT_TRUE(inbox.commitMotionInput(teleop.epoch, [&] { inbox.storeViservoJointPosition(target); }));
    for (const uint8_t code : {96, 97}) {
        const auto before = inbox.modelSession();
        state.state_code = code; inbox.storeFsmState(state);
        const auto stopped = inbox.modelSession();
        EXPECT_GT(stopped.epoch, before.epoch);
        EXPECT_GT(stopped.stop_revision, before.stop_revision);
        EXPECT_EQ(inbox.consumeViservoJointPosition(), nullptr);
        EXPECT_FALSE(inbox.publishForModelSession(before.epoch, [] { ADD_FAILURE(); }));
        EXPECT_FALSE(inbox.commitMotionInput(stopped.epoch, [] { ADD_FAILURE(); }));
        EXPECT_FALSE(inbox.commitModelInput(stopped.epoch, ModelControlGate::Source::Joint, [] { ADD_FAILURE(); }));
        EXPECT_TRUE(inbox.publishForModelSession(stopped.epoch, [] {}));
        inbox.storeFsmState(state); // Heartbeats never restart/reseed a stop.
        EXPECT_EQ(inbox.modelSession().epoch, stopped.epoch);
        EXPECT_EQ(inbox.modelSession().stop_revision, stopped.stop_revision);
    }
    state.state_code = 2; inbox.storeFsmState(state);
    const auto recovered = inbox.modelSession();
    EXPECT_FALSE(inbox.commitMotionInput(teleop.epoch, [] { ADD_FAILURE(); }));
    EXPECT_TRUE(inbox.commitMotionInput(recovered.epoch, [&] { inbox.storeViservoJointPosition(target); }));
    EXPECT_EQ(inbox.consumeViservoJointPosition(), target);
}

TEST(ControllerInbox, StopClearsEveryMotionSlotIncludingStopAndGripperTargets) {
    ControllerInbox inbox;
    morphi_msgs::msg::FsmState state;
    state.state_code = 5; inbox.storeFsmState(state);
    inbox.storeDdrPending(std::make_shared<PendingData<DdrRuntimeData>>());
    inbox.storeWbPending(std::make_shared<PendingData<WbRuntimeData>>());
    inbox.storeWbStop(std::make_shared<PendingData<WbRuntimeData>>());
    inbox.storeWbIkOverride(std::make_shared<trajectory_msgs::msg::JointTrajectory>());
    inbox.storeModelIk(std::make_shared<trajectory_msgs::msg::JointTrajectory>());
    inbox.storeViservoCmdVel(std::make_shared<geometry_msgs::msg::Twist>());
    sensor_msgs::msg::JointState grip;
    grip.name = {"Lgripper_Joint"}; grip.position = {.8};
    inbox.updateGripperControl(grip, 0, 1);
    state.state_code = 96; inbox.storeFsmState(state);
    EXPECT_EQ(inbox.consumeDdrPending(), nullptr);
    EXPECT_EQ(inbox.consumeWbPending(), nullptr);
    EXPECT_EQ(inbox.consumeWbStop(), nullptr);
    EXPECT_EQ(inbox.consumeWbIkOverride(), nullptr);
    EXPECT_EQ(inbox.consumeModelIk(), nullptr);
    EXPECT_EQ(inbox.consumeViservoCmdVel(), nullptr);
    for (double q : inbox.gripperControlSnapshot().position) EXPECT_TRUE(std::isnan(q));
}

TEST(ControllerInbox, ModelRecoveryRequiresNewInputAndReleasesPreviousOwner) {
    ControllerInbox inbox;
    morphi_msgs::msg::FsmState state;
    state.state_code = 5; inbox.storeFsmState(state);
    const auto old = inbox.modelSession();
    EXPECT_TRUE(inbox.commitModelInput(old.epoch, ModelControlGate::Source::Ik, [] {}));
    state.state_code = 96; inbox.storeFsmState(state);
    state.state_code = 5; inbox.storeFsmState(state);
    const auto current = inbox.modelSession();
    EXPECT_EQ(current.source, ModelControlGate::Source::None);
    EXPECT_FALSE(inbox.commitModelInput(old.epoch, ModelControlGate::Source::Ik, [] { ADD_FAILURE(); }));
    EXPECT_TRUE(inbox.commitModelInput(current.epoch, ModelControlGate::Source::Joint, [] {}));
}

TEST(ControllerInbox, ModelSessionRejectsMixedOwnersAndStalePublications) {
    ControllerInbox inbox;
    using Source = ModelControlGate::Source;
    morphi_msgs::msg::FsmState state;
    state.state_code = morphi_msgs::msg::FsmState::STATE_MODEL;
    inbox.storeFsmState(state);
    const auto first = inbox.modelSession();
    auto target = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    EXPECT_TRUE(inbox.commitModelInput(first.epoch, Source::Ik, [&]() { inbox.storeModelIk(target); }));
    EXPECT_FALSE(inbox.commitModelInput(first.epoch, Source::Joint, []() {}));
    EXPECT_EQ(inbox.modelSession().source, Source::Ik);
    EXPECT_TRUE(inbox.publishForModelSession(first.epoch, []() {}));
    state.state_code = morphi_msgs::msg::FsmState::STATE_NO_CONTROL;
    inbox.storeFsmState(state);
    EXPECT_EQ(inbox.consumeModelIk(), nullptr);
    EXPECT_FALSE(inbox.publishForModelSession(first.epoch, []() { ADD_FAILURE(); }));
    EXPECT_FALSE(inbox.commitModelInput(first.epoch, Source::Ik, []() { ADD_FAILURE(); }));
    state.state_code = morphi_msgs::msg::FsmState::STATE_MODEL;
    inbox.storeFsmState(state);
    const auto second = inbox.modelSession();
    EXPECT_GT(second.epoch, first.epoch);
    EXPECT_EQ(second.source, Source::None);
    EXPECT_TRUE(inbox.commitModelInput(second.epoch, Source::Joint, []() {}));
    EXPECT_FALSE(inbox.commitModelInput(second.epoch, Source::Ik, []() {}));
    EXPECT_EQ(inbox.modelSession().source, Source::Joint);
    EXPECT_TRUE(inbox.publishForModelSession(second.epoch, []() {}));
}

TEST(ControllerInbox, LatestPendingValueWinsAndConsumesOnce) {
    ControllerInbox inbox;
    auto first = std::make_shared<PendingData<WbRuntimeData>>();
    first->start_time_sec = 1.0;
    auto second = std::make_shared<PendingData<WbRuntimeData>>();
    second->start_time_sec = 2.0;

    inbox.storeWbPending(first);
    inbox.storeWbPending(second);

    auto consumed = inbox.consumeWbPending();
    ASSERT_NE(consumed, nullptr);
    EXPECT_DOUBLE_EQ(consumed->start_time_sec, 2.0);
    EXPECT_EQ(inbox.consumeWbPending(), nullptr);
}

TEST(ControllerInbox, ConsumableSlotsAreIndependent) {
    ControllerInbox inbox;
    auto ddr = std::make_shared<PendingData<DdrRuntimeData>>();
    ddr->start_time_sec = 1.0;
    auto wb = std::make_shared<PendingData<WbRuntimeData>>();
    wb->start_time_sec = 2.0;
    auto override = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    override->joint_names = {"Larm1_Joint"};
    auto cmd_vel = std::make_shared<geometry_msgs::msg::Twist>();
    cmd_vel->linear.x = 0.25;
    auto joint_position =
        std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    joint_position->joint_names = {"Rarm1_Joint"};

    inbox.storeDdrPending(ddr);
    inbox.storeWbPending(wb);
    inbox.storeWbIkOverride(override);
    inbox.storeViservoCmdVel(cmd_vel);
    inbox.storeViservoJointPosition(joint_position);

    EXPECT_EQ(inbox.consumeDdrPending(), ddr);
    EXPECT_EQ(inbox.consumeWbPending(), wb);
    EXPECT_EQ(inbox.consumeWbIkOverride(), override);
    EXPECT_EQ(inbox.consumeViservoCmdVel(), cmd_vel);
    EXPECT_EQ(inbox.consumeViservoJointPosition(), joint_position);
    EXPECT_EQ(inbox.consumeDdrPending(), nullptr);
    EXPECT_EQ(inbox.consumeWbPending(), nullptr);
    EXPECT_EQ(inbox.consumeWbIkOverride(), nullptr);
    EXPECT_EQ(inbox.consumeViservoCmdVel(), nullptr);
    EXPECT_EQ(inbox.consumeViservoJointPosition(), nullptr);
}

TEST(ControllerInbox, SnapshotsDoNotConsumeLatestState) {
    ControllerInbox inbox;
    auto odom = std::make_shared<MPCState>();
    odom->x = 1.25;
    inbox.storeOdom(odom);

    ASSERT_NE(inbox.odomSnapshot(), nullptr);
    EXPECT_DOUBLE_EQ(inbox.odomSnapshot()->x, 1.25);
    EXPECT_EQ(inbox.odomSnapshot(), odom);
}

TEST(ControllerInbox, FsmStateOverwritesAndReadsLatestCode) {
    ControllerInbox inbox;
    morphi_msgs::msg::FsmState state;
    state.state_code = 3;
    inbox.storeFsmState(state);
    EXPECT_EQ(inbox.fsmStateCode(), 3);

    state.state_code = 7;
    inbox.storeFsmState(state);
    EXPECT_EQ(inbox.fsmStateCode(), 7);
}

TEST(ControllerInbox, BodyStateMergePreservesUnmentionedJoints) {
    ControllerInbox inbox;
    sensor_msgs::msg::JointState first;
    first.name = {"joint_a"};
    first.position = {1.0};
    first.velocity = {2.0};
    inbox.mergeBodyState(first);

    sensor_msgs::msg::JointState second;
    second.name = {"joint_b"};
    second.position = {3.0};
    inbox.mergeBodyState(second);

    const auto snapshot = inbox.bodyStateSnapshot();
    ASSERT_NE(snapshot, nullptr);
    EXPECT_TRUE(snapshot->has_body_state);
    EXPECT_DOUBLE_EQ(snapshot->body_state_pos.at("joint_a"), 1.0);
    EXPECT_DOUBLE_EQ(snapshot->body_state_vel.at("joint_a"), 2.0);
    EXPECT_DOUBLE_EQ(snapshot->body_state_pos.at("joint_b"), 3.0);
    EXPECT_DOUBLE_EQ(snapshot->body_state_vel.at("joint_b"), 0.0);
}

TEST(ControllerInbox, GripperUpdateIsIncrementalClampedAndIgnoresUnknownJoints) {
    ControllerInbox inbox;
    sensor_msgs::msg::JointState update;
    update.name = {"Lgripper_Joint", "unknown"};
    update.position = {2.0, 0.4};
    update.velocity = {4.0, 5.0};
    inbox.updateGripperControl(update, 0.0, 1.0);

    const auto snapshot = inbox.gripperControlSnapshot();
    ASSERT_EQ(snapshot.name.size(), 2u);
    EXPECT_DOUBLE_EQ(snapshot.position[0], 1.0);
    EXPECT_DOUBLE_EQ(snapshot.velocity[0], 4.0);
    EXPECT_TRUE(std::isnan(snapshot.position[1]));
    EXPECT_TRUE(std::isnan(snapshot.velocity[1]));
}

TEST(ControllerInbox, GripperMissingOrNanVelocityBecomesZero) {
    ControllerInbox inbox;
    sensor_msgs::msg::JointState update;
    update.name = {"Rgripper_Joint"};
    update.position = {0.5};
    update.velocity = {std::numeric_limits<double>::quiet_NaN()};
    inbox.updateGripperControl(update, 0.0, 1.0);

    const auto snapshot = inbox.gripperControlSnapshot();
    ASSERT_EQ(snapshot.velocity.size(), 2u);
    EXPECT_DOUBLE_EQ(snapshot.velocity[1], 0.0);
}

TEST(ControllerInbox, CommandHistorySeparatesBodyAndCompleteChassis) {
    ControllerInbox inbox;
    sensor_msgs::msg::JointState command;
    command.name = {"Larm1_Joint"};
    command.position = {0.75};
    command.velocity = {0.2};
    for (const auto& name : kSteerJointNames) {
        command.name.push_back(name);
        command.position.push_back(0.1);
        command.velocity.push_back(0.2);
    }
    for (const auto& name : kHubJointNames) {
        command.name.push_back(name);
        command.position.push_back(0.3);
        command.velocity.push_back(0.4);
    }

    inbox.recordLastPublishedCommands(command);

    const auto body = inbox.lastBodyPointSnapshot();
    ASSERT_EQ(body->name.size(), 1u);
    EXPECT_EQ(body->name.front(), "Larm1_Joint");
    EXPECT_DOUBLE_EQ(body->position.front(), 0.75);
    EXPECT_DOUBLE_EQ(body->velocity.front(), 0.0);
    const auto chassis = inbox.lastChassisCommandSnapshot();
    ASSERT_NE(chassis, nullptr);
    EXPECT_EQ(chassis->name.size(), 8u);
}

TEST(ControllerInbox, FeedbackJointIsTrustedOnlyAfterDelay) {
    ControllerInbox inbox;
    std::unordered_map<std::string, double> feedback{{"Larm1_Joint", 0.25}};
    builtin_interfaces::msg::Time stamp;

    inbox.updateLastBodyPointFromFeedback(feedback, stamp, 1.0, 0.3);
    EXPECT_TRUE(inbox.lastBodyPointSnapshot()->name.empty());
    inbox.updateLastBodyPointFromFeedback(feedback, stamp, 1.31, 0.3);

    const auto body = inbox.lastBodyPointSnapshot();
    ASSERT_EQ(body->name.size(), 1u);
    EXPECT_EQ(body->name.front(), "Larm1_Joint");
    EXPECT_DOUBLE_EQ(body->position.front(), 0.25);
}

TEST(JointFeedbackCache, NanAndMissingSamplesNeverRefreshLastValidTime) {
    force_control::JointFeedbackCache cache(0.05);
    sensor_msgs::msg::JointState state;
    state.name={"joint_a","joint_b"};state.position={.2,.3};state.velocity={0,0};
    ASSERT_TRUE(cache.observe(state,0));
    state.position[0]=NAN;
    ASSERT_TRUE(cache.observe(state,20000000));
    ASSERT_TRUE(cache.observe(state,40000000));
    EXPECT_TRUE(cache.healthy("joint_a",50000000));
    EXPECT_FALSE(cache.healthy("joint_a",50000001));
    EXPECT_TRUE(cache.healthy("joint_b",60000000));
    EXPECT_EQ(cache.samples().at("joint_a").receipt_ns,0);
    EXPECT_DOUBLE_EQ(cache.samples().at("joint_a").position,.2);
    state.name={"joint_b"};state.position={.4};state.velocity={0};
    ASSERT_TRUE(cache.observe(state,60000000));
    EXPECT_FALSE(cache.healthy("joint_a",60000000));
}

TEST(JointFeedbackCache, FeedbackGroupsAndWaistDependenciesRemainIndependent) {
    force_control::JointFeedbackCache cache(0.05);
    sensor_msgs::msg::JointState state;
    state.name=kBodyCmdPublishJointOrder;
    state.position.assign(state.name.size(),.2);state.velocity.assign(state.name.size(),0);
    ASSERT_TRUE(cache.observe(state,0));
    auto index=[&](const std::string& name) {
        return std::find(state.name.begin(),state.name.end(),name)-state.name.begin();
    };
    state.position[index("Larm1_Joint")]=NAN;
    ASSERT_TRUE(cache.observe(state,60000000));
    EXPECT_FALSE(cache.healthy("Larm7_Joint",60000000));
    for (const char* name:{"Rarm1_Joint","Waist1_Joint","Lgripper_Joint","Rgripper_Joint",
                          "Head1_Joint","LFSteer_Joint"}) EXPECT_TRUE(cache.healthy(name,60000000));
    state.position[index("Larm1_Joint")]=.2;
    state.position[index("Waist2_Joint")]=NAN;
    ASSERT_TRUE(cache.observe(state,120000000));
    for (const char* name:{"Waist1_Joint","Waist2_Joint","Waist3_Joint","Larm1_Joint","Rarm7_Joint"})
        EXPECT_FALSE(cache.healthy(name,120000000));
    EXPECT_TRUE(cache.healthy("Lgripper_Joint",120000000));
    state.position[index("Waist2_Joint")]=.2;
    state.position[index("RFHub_Joint")]=NAN;
    ASSERT_TRUE(cache.observe(state,180000000));
    EXPECT_TRUE(cache.healthy("Larm1_Joint",180000000));
    EXPECT_FALSE(cache.healthy("LFSteer_Joint",180000000));
    EXPECT_FALSE(cache.healthy("LRHub_Joint",180000000));
}

TEST(ControllerInbox, NanFeedbackPreservesOriginalValidPositionAndTimestamp) {
    ControllerInbox inbox;
    sensor_msgs::msg::JointState state;
    state.name={"joint_a"};state.position={.2};state.velocity={.1};
    inbox.mergeBodyState(state);
    const auto before=inbox.bodyStateSnapshot();
    state.position[0]=NAN;state.velocity[0]=NAN;inbox.mergeBodyState(state);
    const auto after=inbox.bodyStateSnapshot();
    EXPECT_DOUBLE_EQ(after->body_state_pos.at("joint_a"),.2);
    EXPECT_DOUBLE_EQ(after->body_state_received_steady_sec.at("joint_a"),
                     before->body_state_received_steady_sec.at("joint_a"));
}

}  // namespace

TEST(ControllerInbox, ModelChassisUsesEpochWithoutClaimingUpperBodyOwner) {
    ControllerInbox inbox;
    geometry_msgs::msg::Twist velocity;
    velocity.linear.x = 0.2;
    const auto initial = inbox.modelSession();
    EXPECT_FALSE(inbox.storeModelChassisCmdVel(initial.epoch, velocity, 100));
    morphi_msgs::msg::FsmState state;
    state.state_code = morphi_msgs::msg::FsmState::STATE_MODEL;
    inbox.storeFsmState(state);
    const auto first = inbox.modelSession();
    ASSERT_TRUE(inbox.storeModelChassisCmdVel(first.epoch, velocity, 100));
    EXPECT_EQ(inbox.modelSession().source, ModelControlGate::Source::None);
    EXPECT_TRUE(inbox.commitModelInput(first.epoch, ModelControlGate::Source::Joint, [] {}));
    inbox.storeFsmState(state);
    ASSERT_TRUE(inbox.modelChassisCmdVel(first.epoch, 199, 100));
    EXPECT_DOUBLE_EQ(inbox.modelChassisCmdVel(first.epoch, 199, 100)->linear.x, 0.2);
    EXPECT_DOUBLE_EQ(inbox.modelChassisCmdVel(first.epoch, 200, 100)->linear.x, 0.0);
    inbox.stopModelChassisCmdVel();
    EXPECT_DOUBLE_EQ(inbox.modelChassisCmdVel(first.epoch, 150, 100)->linear.x, 0.0);
    state.state_code = morphi_msgs::msg::FsmState::STATE_NO_CONTROL;
    inbox.storeFsmState(state);
    EXPECT_FALSE(inbox.modelChassisCmdVel(first.epoch, 150, 100));
    state.state_code = morphi_msgs::msg::FsmState::STATE_MODEL;
    inbox.storeFsmState(state);
    const auto second = inbox.modelSession();
    EXPECT_FALSE(inbox.storeModelChassisCmdVel(first.epoch, velocity, 150));
    EXPECT_FALSE(inbox.modelChassisCmdVel(second.epoch, 150, 100));
    EXPECT_TRUE(inbox.storeModelChassisCmdVel(second.epoch, velocity, 150));
    EXPECT_TRUE(inbox.commitModelInput(second.epoch, ModelControlGate::Source::Ik, [] {}));
}
