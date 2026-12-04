#include "model_control_gate.h"
#include <gtest/gtest.h>

TEST(ModelControlGate, OneOwnerPerModelEpoch) {
    using Source = ModelControlGate::Source;
    ModelControlGate gate;
    EXPECT_FALSE(gate.accept(Source::Ik));
    gate.setModel(true);
    const auto first = gate.epoch();
    EXPECT_TRUE(gate.accept(Source::Ik));
    EXPECT_TRUE(gate.accept(Source::Ik));
    EXPECT_FALSE(gate.accept(Source::Joint));
    gate.setModel(true);  // Repeated FSM messages must not release the owner.
    EXPECT_EQ(gate.epoch(), first);
    EXPECT_FALSE(gate.accept(Source::Joint));
    gate.setModel(false);
    EXPECT_NE(gate.epoch(), first);
    EXPECT_FALSE(gate.accept(Source::Ik));
    gate.setModel(true);
    EXPECT_TRUE(gate.accept(Source::Joint));
    EXPECT_FALSE(gate.accept(Source::Ik));
    gate.setModel(false);
    gate.setModel(true);  // Even a quick exit/re-entry invalidates old inbox epochs.
    EXPECT_EQ(gate.source(), Source::None);
    EXPECT_GT(gate.epoch(), first + 2);
    EXPECT_FALSE(gate.accept(Source::None));
    EXPECT_TRUE(gate.accept(Source::Ik));
}
