#ifndef CONTROLLER_COORDINATOR_H_
#define CONTROLLER_COORDINATOR_H_

#include <mutex>
#include <unordered_map>
#include <utility>

#include "controller_inbox.h"
#include "ddr_chain.h"
#include "mpc_common.h"
#include "viservo_chain.h"
#include "wb_chain.h"
#include "wb_relative_frame.h"

class ControllerCoordinator {
public:
    void setWbRelativeFrame(const WbRelativeFrame* frame) {
        wb_relative_frame_ = frame;
    }
    void setSharedIdleHoldEnabled(bool enabled) {
        shared_idle_hold_enabled_ = enabled;
    }
    bool usesWbHold(WorkChainState chain, UpperHoldState hold) const {
        return hold == UpperHoldState::HOLD_ON &&
               !(chain == WorkChainState::IDLE && shared_idle_hold_enabled_);
    }
    struct TickResult {
        WorkChainState chain_state = WorkChainState::IDLE;
        UpperHoldState hold_state = UpperHoldState::HOLD_OFF;
    };

    template <typename DdrChainT, typename WbChainT, typename ViservoChainT,
              typename JointPositionConsumedCallback,
              typename BeforeActiveTickCallback>
    TickResult runTick(
        ControllerInbox& inbox,
        DdrChainT& ddr_chain,
        WbChainT& wb_chain,
        ViservoChainT& viservo_chain,
        double now_sec,
        WorkChainStateMachine& state_machine,
        JointPositionConsumedCallback&& on_joint_position_consumed,
        BeforeActiveTickCallback&& before_active_tick) const {
        MPCState now_state;
        const auto odom = inbox.odomSnapshot();
        const bool has_odom = static_cast<bool>(odom);
        if (odom) now_state = *odom;

        const auto body_state = inbox.bodyStateSnapshot();
        const bool has_body_state = body_state && body_state->has_body_state;
        const std::unordered_map<std::string, double> empty_body_state;
        const auto& body_state_pos =
            has_body_state ? body_state->body_state_pos : empty_body_state;

        const auto last_body_point = inbox.lastBodyPointSnapshot();
        if (last_body_point) {
            wb_chain.setLastBodyCmdPoint(*last_body_point);
            viservo_chain.setLastBodyCmdPoint(*last_body_point);
        }

        ddr_chain.setSolveInputState(now_state);
        wb_chain.setSolveInputState(wb_relative_frame_
            ? wb_relative_frame_->selectWbSolveState(now_state) : now_state);

        const auto ddr_pending = inbox.consumeDdrPending();
        if (ddr_pending) {
            ddr_chain.ingestPending(ddr_pending->traj,
                                    ddr_pending->start_time_sec);
        }
        const auto wb_pending = inbox.consumeWbPending();
        if (wb_pending) {
            wb_chain.ingestPending(wb_pending->traj,
                                   wb_pending->start_time_sec);
        }
        const auto wb_stop = inbox.consumeWbStop();
        if (wb_stop) wb_chain.ingestPending(wb_stop->traj, wb_stop->start_time_sec);
        const auto wb_ik_override = inbox.consumeWbIkOverride();
        if (wb_ik_override) wb_chain.ingestIkOverride(wb_ik_override);

        const auto session = inbox.modelSession();
        const uint8_t fsm_code = session.state_code;
        ViservoInput viservo_input;
        viservo_input.has_body_state = has_body_state;
        viservo_input.body_state_pos_map = &body_state_pos;
        viservo_input.fsm_state_code = fsm_code;
        viservo_input.model_ik_selected = session.state_code == morphi_msgs::msg::FsmState::STATE_MODEL &&
            session.source == ModelControlGate::Source::Ik;

        const auto viservo_cmd_vel = inbox.consumeViservoCmdVel();
        if (viservo_cmd_vel && fsm_code != morphi_msgs::msg::FsmState::STATE_MODEL)
            viservo_chain.ingestCmdVel(*viservo_cmd_vel);
        auto viservo_joint_position =
            inbox.consumeViservoJointPosition();
        const auto model_ik = inbox.consumeModelIk();
        if (fsm_code == morphi_msgs::msg::FsmState::STATE_MODEL)
            viservo_joint_position = viservo_input.model_ik_selected ? model_ik : nullptr;
        if (viservo_joint_position) {
            std::forward<JointPositionConsumedCallback>(
                on_joint_position_consumed)(*viservo_joint_position);
            viservo_chain.ingestIkJointPosition(*viservo_joint_position);
        }

        FeedbackSnapshot wb_feedback;
        if (body_state) wb_feedback = *body_state;
        wb_feedback.has_odom = has_odom;
        wb_feedback.base_x = now_state.x;
        wb_feedback.base_y = now_state.y;
        wb_feedback.base_yaw = now_state.theta;
        WbInput wb_input;
        wb_input.has_odom = has_odom;
        wb_input.has_body_state = has_body_state;
        wb_input.fsm_state_code = fsm_code;
        wb_input.body_state_pos_map = &body_state_pos;
        wb_input.feedback = &wb_feedback;

        if (wb_chain.activateIfReady(now_sec, has_odom, has_body_state, wb_input) ==
            ActivateResult::NOT_READY) {
            if (ddr_chain.activateIfReady(now_sec, has_odom) ==
                ActivateResult::NOT_READY) {
                viservo_chain.activateIfReady(viservo_input);
            }
        }
        wb_chain.activateIkOverride();

        TickResult result;
        const auto state_snapshot = state_machine.snapshot();
        result.chain_state = state_snapshot.chain;
        result.hold_state = state_snapshot.hold;

        clearInactiveChains(result.chain_state, ddr_chain, wb_chain,
                            viservo_chain);
        std::forward<BeforeActiveTickCallback>(before_active_tick)(result);

        DdrInput ddr_input;
        ddr_input.has_odom = has_odom;
        ddr_input.body_state_pos_map = &body_state_pos;

        if (usesWbHold(result.chain_state, result.hold_state) &&
            wb_chain.hasLastBodyCmdPoint()) {
            wb_chain.holdTick(wb_input);
        }
        if (result.chain_state == WorkChainState::DDR_ACTIVE) {
            ddr_chain.tick(ddr_input);
        } else if (result.chain_state == WorkChainState::WB_ACTIVE) {
            wb_chain.tick(wb_input);
        } else if (result.chain_state == WorkChainState::VISERVO_ACTIVE) {
            viservo_chain.tick(viservo_input);
        }
        const auto completed = state_machine.snapshot();
        result.chain_state = completed.chain;
        result.hold_state = completed.hold;
        return result;
    }

private:
    bool shared_idle_hold_enabled_ = false;
    const WbRelativeFrame* wb_relative_frame_ = nullptr;
    template <typename DdrChainT, typename WbChainT, typename ViservoChainT>
    static void clearInactiveChains(WorkChainState state,
                                    DdrChainT& ddr_chain,
                                    WbChainT& wb_chain,
                                    ViservoChainT& viservo_chain) {
        switch (state) {
            case WorkChainState::WB_ACTIVE:
                ddr_chain.resetPending();
                viservo_chain.resetPending();
                break;
            case WorkChainState::DDR_ACTIVE:
                wb_chain.resetPending();
                wb_chain.resetHolding();
                viservo_chain.resetPending();
                break;
            case WorkChainState::VISERVO_ACTIVE:
                wb_chain.resetPending();
                wb_chain.resetHolding();
                ddr_chain.resetPending();
                break;
            case WorkChainState::IDLE:
                break;
        }
    }
};

#endif  // CONTROLLER_COORDINATOR_H_
