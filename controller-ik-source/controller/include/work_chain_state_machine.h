#ifndef MPC_CONTROLLER_WORK_CHAIN_STATE_MACHINE_H_
#define MPC_CONTROLLER_WORK_CHAIN_STATE_MACHINE_H_

#include <mutex>
#include <utility>

#include "mpc_common.h"

class WorkChainStateMachine {
public:
    struct Snapshot {
        WorkChainState chain = WorkChainState::IDLE;
        UpperHoldState hold = UpperHoldState::HOLD_OFF;
    };

    class LockedState {
    public:
        WorkChainState chain() const { return owner_.chain_; }
        UpperHoldState hold() const { return owner_.hold_; }

        bool accepts(WorkChainState target) const {
            return owner_.chain_ == WorkChainState::IDLE ||
                   owner_.chain_ == target;
        }

        void activateDdr() {
            owner_.chain_ = WorkChainState::DDR_ACTIVE;
        }

        void activateWb() {
            owner_.chain_ = WorkChainState::WB_ACTIVE;
            owner_.hold_ = UpperHoldState::HOLD_OFF;
        }

        void activateViservo() {
            owner_.chain_ = WorkChainState::VISERVO_ACTIVE;
            owner_.hold_ = UpperHoldState::HOLD_OFF;
        }

        void finishToIdle(bool enable_upper_hold) {
            owner_.chain_ = WorkChainState::IDLE;
            if (enable_upper_hold) owner_.hold_ = UpperHoldState::HOLD_ON;
        }

    private:
        friend class WorkChainStateMachine;
        explicit LockedState(WorkChainStateMachine& owner) : owner_(owner) {}
        WorkChainStateMachine& owner_;
    };

    WorkChainStateMachine(
        WorkChainState initial_chain = WorkChainState::IDLE,
        UpperHoldState initial_hold = UpperHoldState::HOLD_ON)
        : chain_(initial_chain), hold_(initial_hold) {}

    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return {chain_, hold_};
    }

    bool accepts(WorkChainState target) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return chain_ == WorkChainState::IDLE || chain_ == target;
    }

    template <typename Function>
    decltype(auto) withLock(Function&& function) {
        std::lock_guard<std::mutex> lock(mutex_);
        LockedState state(*this);
        return std::forward<Function>(function)(state);
    }

private:
    mutable std::mutex mutex_;
    WorkChainState chain_;
    UpperHoldState hold_;
};

#endif  // MPC_CONTROLLER_WORK_CHAIN_STATE_MACHINE_H_
