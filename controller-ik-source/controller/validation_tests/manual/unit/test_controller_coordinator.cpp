#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "controller_coordinator.h"

namespace {

struct FakeDdrChain {
    FakeDdrChain(std::vector<std::string>& events_in, WorkChainStateMachine& state_machine_in)
        : events(events_in), state_machine(state_machine_in) {}

    std::vector<std::string>& events;
    WorkChainStateMachine& state_machine;
    ActivateResult activation = ActivateResult::NOT_READY;
    bool pending_ingested = false;
    bool reset_pending = false;
    bool ticked = false;

    void setSolveInputState(const MPCState&) { events.push_back("ddr_state"); }
    void ingestPending(const DdrRuntimeData&, double) {
        pending_ingested = true;
        events.push_back("ddr_ingest");
    }
    ActivateResult activateIfReady(double, bool) {
        events.push_back("ddr_activate");
        if (activation == ActivateResult::ACTIVATED) {
            state_machine.withLock([](auto& state) {
                state.activateDdr();
            });
        }
        return activation;
    }
    void resetPending() { reset_pending = true; }
    void tick(const DdrInput&) { ticked = true; }
};

struct FakeWbChain {
    FakeWbChain(std::vector<std::string>& events_in, WorkChainStateMachine& state_machine_in)
        : events(events_in), state_machine(state_machine_in) {}

    std::vector<std::string>& events;
    WorkChainStateMachine& state_machine;
    ActivateResult activation = ActivateResult::NOT_READY;
    bool pending_ingested = false;
    bool override_ingested = false;
    bool override_activated = false;
    bool reset_pending = false;
    bool reset_holding = false;
    bool ticked = false;
    bool hold_ticked = false;
    bool has_last_body_point = true;

    void setLastBodyCmdPoint(const sensor_msgs::msg::JointState&) {
        events.push_back("wb_body_point");
    }
    void setSolveInputState(const MPCState&) { events.push_back("wb_state"); }
    void ingestPending(const WbRuntimeData&, double) {
        pending_ingested = true;
        events.push_back("wb_ingest");
    }
    void ingestIkOverride(
        const std::shared_ptr<trajectory_msgs::msg::JointTrajectory>&) {
        override_ingested = true;
        events.push_back("wb_override_ingest");
    }
    ActivateResult activateIfReady(double, bool, bool, const WbInput&) {
        events.push_back("wb_activate");
        if (activation == ActivateResult::ACTIVATED) {
            state_machine.withLock([](auto& state) {
                state.activateWb();
            });
        }
        return activation;
    }
    void activateIkOverride() {
        override_activated = true;
        events.push_back("wb_override_activate");
    }
    void resetPending() { reset_pending = true; }
    void resetHolding() { reset_holding = true; }
    bool hasLastBodyCmdPoint() const { return has_last_body_point; }
    void holdTick(const WbInput&) {
        hold_ticked = true;
        events.push_back("wb_hold_tick");
    }
    void tick(const WbInput&) {
        ticked = true;
        events.push_back("wb_tick");
    }
};

struct FakeViservoChain {
    FakeViservoChain(std::vector<std::string>& events_in, WorkChainStateMachine& state_machine_in)
        : events(events_in), state_machine(state_machine_in) {}

    std::vector<std::string>& events;
    WorkChainStateMachine& state_machine;
    bool activate = false;
    bool cmd_vel_ingested = false;
    bool joint_position_ingested = false;
    bool model_ik_selected = false;
    std::vector<std::string> joint_names;
    bool reset_pending = false;
    bool ticked = false;

    void setLastBodyCmdPoint(const sensor_msgs::msg::JointState&) {
        events.push_back("vis_body_point");
    }
    void ingestCmdVel(const geometry_msgs::msg::Twist&) {
        cmd_vel_ingested = true;
        events.push_back("vis_cmd_ingest");
    }
    void ingestIkJointPosition(
        const trajectory_msgs::msg::JointTrajectory& trajectory) {
        joint_position_ingested = true;
        joint_names = trajectory.joint_names;
        events.push_back("vis_joint_ingest");
    }
    void activateIfReady(const ViservoInput& input) {
        model_ik_selected = input.model_ik_selected;
        events.push_back("vis_activate");
        if (activate) {
            state_machine.withLock([](auto& state) {
                state.activateViservo();
            });
        }
    }
    void resetPending() { reset_pending = true; }
    void tick(const ViservoInput&) { ticked = true; }
};

struct Fixture {
    std::vector<std::string> events;
    WorkChainStateMachine state_machine;
    ControllerInbox inbox;
    FakeDdrChain ddr;
    FakeWbChain wb;
    FakeViservoChain viservo;
    ControllerCoordinator coordinator;

    Fixture(WorkChainState initial_chain = WorkChainState::IDLE,
            UpperHoldState initial_hold = UpperHoldState::HOLD_OFF)
        : state_machine(initial_chain, initial_hold),
          ddr{events, state_machine}, wb{events, state_machine},
          viservo{events, state_machine} {}

    ControllerCoordinator::TickResult run() {
        return coordinator.runTick(
            inbox, ddr, wb, viservo, 1.0, state_machine,
            [this](const trajectory_msgs::msg::JointTrajectory&) {
                events.push_back("vis_joint_callback");
            },
            [this](const ControllerCoordinator::TickResult&) {
                events.push_back("before_tick");
            });
    }
};

TEST(ControllerCoordinator, WbActivationHasPriorityAndTicksOnlyWb) {
    Fixture fixture;
    fixture.wb.activation = ActivateResult::ACTIVATED;
    fixture.ddr.activation = ActivateResult::ACTIVATED;
    fixture.viservo.activate = true;

    const auto result = fixture.run();

    EXPECT_EQ(result.chain_state, WorkChainState::WB_ACTIVE);
    EXPECT_TRUE(fixture.wb.ticked);
    EXPECT_FALSE(fixture.ddr.ticked);
    EXPECT_FALSE(fixture.viservo.ticked);
    EXPECT_TRUE(fixture.ddr.reset_pending);
    EXPECT_TRUE(fixture.viservo.reset_pending);
    EXPECT_EQ(std::count(fixture.events.begin(), fixture.events.end(),
                         "ddr_activate"), 0);
    EXPECT_EQ(std::count(fixture.events.begin(), fixture.events.end(),
                         "vis_activate"), 0);
}

TEST(ControllerCoordinator, ModelConsumesOnlyDedicatedIkAndDiscardsAutoChassis) {
    Fixture fixture;
    morphi_msgs::msg::FsmState state;
    state.state_code = morphi_msgs::msg::FsmState::STATE_MODEL;
    fixture.inbox.storeFsmState(state);
    const auto session = fixture.inbox.modelSession();
    auto model = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    model->joint_names = {"Larm1_Joint"};
    ASSERT_TRUE(fixture.inbox.commitModelInput(session.epoch, ModelControlGate::Source::Ik,
        [&]() { fixture.inbox.storeModelIk(model); }));
    auto automatic = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    automatic->joint_names = {"Rarm1_Joint"};
    fixture.inbox.storeViservoJointPosition(automatic);
    fixture.inbox.storeViservoCmdVel(std::make_shared<geometry_msgs::msg::Twist>());
    fixture.run();
    EXPECT_TRUE(fixture.viservo.model_ik_selected);
    EXPECT_EQ(fixture.viservo.joint_names, model->joint_names);
    EXPECT_FALSE(fixture.viservo.cmd_vel_ingested);
}

TEST(ControllerCoordinator, FailedWbActivationAlsoStopsLowerPriorityChains) {
    Fixture fixture;
    fixture.wb.activation = ActivateResult::FAILED;
    fixture.ddr.activation = ActivateResult::ACTIVATED;
    fixture.viservo.activate = true;

    const auto result = fixture.run();

    EXPECT_EQ(result.chain_state, WorkChainState::IDLE);
    EXPECT_EQ(std::count(fixture.events.begin(), fixture.events.end(),
                         "ddr_activate"), 0);
    EXPECT_EQ(std::count(fixture.events.begin(), fixture.events.end(),
                         "vis_activate"), 0);
}

TEST(ControllerCoordinator, DdrActivationClearsWbAndViservoState) {
    Fixture fixture;
    fixture.ddr.activation = ActivateResult::ACTIVATED;

    const auto result = fixture.run();

    EXPECT_EQ(result.chain_state, WorkChainState::DDR_ACTIVE);
    EXPECT_TRUE(fixture.ddr.ticked);
    EXPECT_TRUE(fixture.wb.reset_pending);
    EXPECT_TRUE(fixture.wb.reset_holding);
    EXPECT_TRUE(fixture.viservo.reset_pending);
}

TEST(ControllerCoordinator, ViservoActivationClearsWbAndDdrState) {
    Fixture fixture;
    fixture.viservo.activate = true;

    const auto result = fixture.run();

    EXPECT_EQ(result.chain_state, WorkChainState::VISERVO_ACTIVE);
    EXPECT_TRUE(fixture.viservo.ticked);
    EXPECT_TRUE(fixture.wb.reset_pending);
    EXPECT_TRUE(fixture.wb.reset_holding);
    EXPECT_TRUE(fixture.ddr.reset_pending);
}

TEST(ControllerCoordinator, ConsumesAndIngestsAllSlotsBeforeActivation) {
    Fixture fixture;
    auto ddr = std::make_shared<PendingData<DdrRuntimeData>>();
    auto wb = std::make_shared<PendingData<WbRuntimeData>>();
    auto override = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    auto cmd_vel = std::make_shared<geometry_msgs::msg::Twist>();
    auto joint_position =
        std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    fixture.inbox.storeDdrPending(ddr);
    fixture.inbox.storeWbPending(wb);
    fixture.inbox.storeWbIkOverride(override);
    fixture.inbox.storeViservoCmdVel(cmd_vel);
    fixture.inbox.storeViservoJointPosition(joint_position);

    fixture.run();

    EXPECT_TRUE(fixture.ddr.pending_ingested);
    EXPECT_TRUE(fixture.wb.pending_ingested);
    EXPECT_TRUE(fixture.wb.override_ingested);
    EXPECT_TRUE(fixture.wb.override_activated);
    EXPECT_TRUE(fixture.viservo.cmd_vel_ingested);
    EXPECT_TRUE(fixture.viservo.joint_position_ingested);
    const auto activation = std::find(fixture.events.begin(),
                                      fixture.events.end(), "wb_activate");
    EXPECT_LT(std::find(fixture.events.begin(), fixture.events.end(),
                        "ddr_ingest"), activation);
    EXPECT_LT(std::find(fixture.events.begin(), fixture.events.end(),
                        "wb_ingest"), activation);
    EXPECT_LT(std::find(fixture.events.begin(), fixture.events.end(),
                        "vis_joint_ingest"), activation);

    fixture.events.clear();
    fixture.run();
    EXPECT_EQ(std::count(fixture.events.begin(), fixture.events.end(),
                         "ddr_ingest"), 0);
    EXPECT_EQ(std::count(fixture.events.begin(), fixture.events.end(),
                         "wb_ingest"), 0);
    EXPECT_EQ(std::count(fixture.events.begin(), fixture.events.end(),
                         "vis_joint_ingest"), 0);
}

TEST(ControllerCoordinator, HoldTickRunsBeforeActiveChainTick) {
    Fixture fixture{WorkChainState::WB_ACTIVE, UpperHoldState::HOLD_ON};
    fixture.run();

    EXPECT_TRUE(fixture.wb.hold_ticked);
    EXPECT_TRUE(fixture.wb.ticked);
    EXPECT_LT(std::find(fixture.events.begin(), fixture.events.end(),
                        "before_tick"),
              std::find(fixture.events.begin(), fixture.events.end(),
                        "wb_hold_tick"));
    EXPECT_LT(std::find(fixture.events.begin(), fixture.events.end(),
                        "wb_hold_tick"),
              std::find(fixture.events.begin(), fixture.events.end(),
                        "wb_tick"));
}

TEST(ControllerCoordinator, SharedIdleHoldSkipsWbUntilDdrActivates) {
    Fixture fixture{WorkChainState::IDLE, UpperHoldState::HOLD_ON};
    fixture.coordinator.setSharedIdleHoldEnabled(true);
    auto result = fixture.run();
    EXPECT_FALSE(fixture.wb.hold_ticked);
    EXPECT_FALSE(fixture.coordinator.usesWbHold(result.chain_state, result.hold_state));

    fixture.ddr.activation = ActivateResult::ACTIVATED;
    result = fixture.run();
    EXPECT_TRUE(fixture.wb.hold_ticked);
    EXPECT_TRUE(fixture.ddr.ticked);
    EXPECT_TRUE(fixture.coordinator.usesWbHold(result.chain_state, result.hold_state));
}

TEST(ControllerCoordinator, IdleHoldWithoutSharedExecutorStillTicksWb) {
    Fixture fixture{WorkChainState::IDLE, UpperHoldState::HOLD_ON};
    fixture.run();
    EXPECT_TRUE(fixture.wb.hold_ticked);
}

}  // namespace
