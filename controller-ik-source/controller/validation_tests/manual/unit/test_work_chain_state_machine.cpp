#include <gtest/gtest.h>

#include "work_chain_state_machine.h"

TEST(WorkChainStateMachine, StartsIdleWithUpperHoldEnabled) {
    WorkChainStateMachine machine;

    const auto state = machine.snapshot();

    EXPECT_EQ(state.chain, WorkChainState::IDLE);
    EXPECT_EQ(state.hold, UpperHoldState::HOLD_ON);
}

TEST(WorkChainStateMachine, AcceptsOnlyIdleOrCurrentChain) {
    WorkChainStateMachine machine;
    EXPECT_TRUE(machine.accepts(WorkChainState::DDR_ACTIVE));
    EXPECT_TRUE(machine.accepts(WorkChainState::WB_ACTIVE));
    EXPECT_TRUE(machine.accepts(WorkChainState::VISERVO_ACTIVE));

    machine.withLock([](auto& state) {
        state.activateWb();
    });

    EXPECT_FALSE(machine.accepts(WorkChainState::DDR_ACTIVE));
    EXPECT_TRUE(machine.accepts(WorkChainState::WB_ACTIVE));
    EXPECT_FALSE(machine.accepts(WorkChainState::VISERVO_ACTIVE));
}

TEST(WorkChainStateMachine, WbActivationDisablesUpperHold) {
    WorkChainStateMachine machine;

    machine.withLock([](auto& state) {
        state.activateWb();
    });

    const auto state = machine.snapshot();
    EXPECT_EQ(state.chain, WorkChainState::WB_ACTIVE);
    EXPECT_EQ(state.hold, UpperHoldState::HOLD_OFF);
}

TEST(WorkChainStateMachine, DdrActivationPreservesUpperHold) {
    WorkChainStateMachine machine;

    machine.withLock([](auto& state) {
        state.activateDdr();
    });

    const auto state = machine.snapshot();
    EXPECT_EQ(state.chain, WorkChainState::DDR_ACTIVE);
    EXPECT_EQ(state.hold, UpperHoldState::HOLD_ON);
}

TEST(WorkChainStateMachine, FinishCanEnableUpperHold) {
    WorkChainStateMachine machine;
    machine.withLock([](auto& state) {
        state.activateWb();
        state.finishToIdle(true);
    });

    const auto state = machine.snapshot();
    EXPECT_EQ(state.chain, WorkChainState::IDLE);
    EXPECT_EQ(state.hold, UpperHoldState::HOLD_ON);
}

TEST(WorkChainStateMachine, DdrFinishPreservesHoldState) {
    WorkChainStateMachine machine{
        WorkChainState::DDR_ACTIVE, UpperHoldState::HOLD_OFF};

    machine.withLock([](auto& state) {
        state.finishToIdle(false);
    });

    const auto state = machine.snapshot();
    EXPECT_EQ(state.chain, WorkChainState::IDLE);
    EXPECT_EQ(state.hold, UpperHoldState::HOLD_OFF);
}
