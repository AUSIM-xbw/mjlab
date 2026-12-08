#define MORPHILOG_MODULE "motor_operation"
#include "app/comm_proxy_node.h"
#include <morphilog.h>
#include <algorithm>
#include <cmath>

namespace {
MotorOperationRequest requestFrom(const morphi_msgs::action::MotorOperation::Goal& goal)
{
    return {static_cast<MotorOperationType>(goal.type), goal.joint_names, goal.mode,
            goal.pos_limit_enabled};
}
}

void CommProxyNode::initializeMotorOperations(const CommProxyRuntimeConfig::MotorOperationConfig& config)
{
    motor_operation_config_ = config;
    if (!config.enabled) return;
    if (config.transfer_timeout_ms <= 0 ||
        !std::isfinite(config.set_zero_max_linear_velocity) || config.set_zero_max_linear_velocity <= 0 ||
        !std::isfinite(config.set_zero_max_velocity) || config.set_zero_max_velocity <= 0)
        throw std::invalid_argument("Motor-operation timeouts and zero velocity thresholds must be finite and positive");
    exchange_loop_.enableMotorOperationArbitration();
    if (config.enabled) {
        motor_operation_server_ = rclcpp_action::create_server<MotorOperationAction>(this, "/motor_operation",
            [this](const rclcpp_action::GoalUUID&, std::shared_ptr<const MotorOperationAction::Goal> goal) {
                auto error = command_cache_.validateMotorOperation(requestFrom(*goal));
                if (error.empty()) {
                    if (motor_operation_reserved_goal_) error = "GOAL_BUSY";
                    else if (isMotorDebugActive()) error = "MOTOR_DEBUG_ACTIVE";
                }
                if (!error.empty()) {
                    LOG_WARN("Reject motor_operation: %s (type=%u, mode=%s, active=%d, reserved=%d)",
                        error.c_str(), static_cast<unsigned int>(goal->type), goal->mode.c_str(),
                        static_cast<bool>(motor_operation_goal_), motor_operation_reserved_goal_.has_value());
                    return rclcpp_action::GoalResponse::REJECT;
                }
                // rclcpp_action may return on a goal-response timeout without
                // invoking the accepted callback. Do not reserve a goal here.
                return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
            },
            [this](std::shared_ptr<MotorOperationGoal> goal) {
                return motor_operation_reserved_goal_ && goal->get_goal_id() == *motor_operation_reserved_goal_
                    ? rclcpp_action::CancelResponse::ACCEPT : rclcpp_action::CancelResponse::REJECT;
            },
            [this](std::shared_ptr<MotorOperationGoal> goal) {
                // This runs in the same mutually exclusive callback group as
                // admission and the timer, after the goal response was sent.
                motor_operation_reserved_goal_ = goal->get_goal_id();
                motor_operation_goal_ = std::move(goal);
            });
    }
    // All Action callbacks and this timer share the default mutually exclusive
    // callback group. No detached workers or blocking waits on the ROS executor.
    motor_operation_timer_ = create_wall_timer(std::chrono::milliseconds(20),
        [this]() { handleMotorOperationTimer(); });
    publishMotorInfo();
}

std::vector<MotorCacheSnapshot> CommProxyNode::motorOperationFeedback(const std::vector<std::string>& names)
{
    const auto now = std::chrono::steady_clock::now();
    std::vector<MotorCacheSnapshot> result;
    for (const auto& name : names) {
        const auto slot = *topology_.findByJointName(name);
        result.push_back(motor_cache_.getMotorSnapshots(topology_.canId(slot.group),
            {topology_.protocolMotorId(slot.group, slot.motor_index)}, now).front());
    }
    return result;
}

void CommProxyNode::finishMotorOperation(const MotorOperationResult& applied, bool canceled)
{
    exchange_loop_.synchronizeMotorOperation([&]() { command_cache_.commitMotorOperation(); }, false);
    motor_operation_rolling_back_ = false;
    auto result = std::make_shared<MotorOperationAction::Result>();
    result->success = applied.success;
    result->error_code = applied.error_code;
    result->message = applied.message;
    const auto states = command_cache_.motorOperationStatus();
    for (const auto& name : motor_operation_goal_->get_goal()->joint_names) {
        for (const auto& state : states) {
            if (state.joint_name != name) continue;
            morphi_msgs::msg::MotorOperationJointResult joint;
            joint.joint_name = name;
            if (motor_operation_goal_->get_goal()->type == MotorOperationAction::Goal::SET_ZERO &&
                result->results.size() < motor_zero_results_.size())
                joint = motor_zero_results_[result->results.size()];
            else {
                joint.success = applied.success;
                joint.error_code = applied.error_code;
                joint.message = applied.message;
            }
            joint.effective_mode = motorOperationModeName(state.effective_mode);
            joint.pos_limit_enabled = state.pos_limit_enabled;
            result->results.push_back(joint);
        }
    }
    if (canceled) motor_operation_goal_->canceled(result);
    else if (result->success) motor_operation_goal_->succeed(result);
    else motor_operation_goal_->abort(result);
    motor_operation_goal_.reset();
    motor_operation_reserved_goal_.reset();
    motor_operation_pending_result_.reset();
    motor_zero_transaction_.reset();
    motor_zero_results_.clear();
    motor_zero_index_ = 0;
    publishMotorInfo();
}

void CommProxyNode::synchronizeParallelOperationModes(const std::vector<std::string>& names)
{
    for (auto* mechanism : parallel_adapters_) {
        if (std::find(names.begin(), names.end(), mechanism->actuatorJoint(0)) != names.end())
            mechanism->setRuntimeControlMode(command_cache_.configuredMotorMode(
                {mechanism->group(), mechanism->slots()[0]}));
    }
}

void CommProxyNode::rollbackMotorOperation(const MotorOperationResult& result)
{
    motor_operation_transfer_baseline_ = exchange_loop_.synchronizeMotorOperation([&]() {
        command_cache_.rollbackMotorOperation();
        synchronizeParallelOperationModes(motor_operation_goal_->get_goal()->joint_names);
    }, true);
    motor_operation_pending_result_ = result;
    motor_operation_rolling_back_ = true;
    motor_operation_transfer_deadline_ = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(motor_operation_config_.transfer_timeout_ms);
    exchange_loop_.requestImmediateSend();
}

void CommProxyNode::handleMotorOperationTimer()
{
    for (const auto group : topology_.commandOrder()) {
        std::vector<uint8_t> ids;
        for (int i = 0; i < topology_.motorCount(group); ++i) ids.push_back(topology_.protocolMotorId(group, i));
        const auto time = std::chrono::steady_clock::now();
        command_cache_.refreshMotorOperationFeedback(group,
            motor_cache_.getMotorSnapshots(topology_.canId(group), ids, time), time);
    }
    if (motor_operation_goal_ && motor_operation_goal_->get_goal()->type == MotorOperationAction::Goal::SET_ZERO) {
        handleMotorZeroTimer();
        return;
    }
    if (motor_operation_goal_) {
        const auto& goal = *motor_operation_goal_->get_goal();
        const bool canceled = motor_operation_goal_->is_canceling();
        if (canceled || isMotorDebugActive()) {
            exchange_loop_.synchronizeMotorOperation([&]() {
                command_cache_.rollbackMotorOperation();
                synchronizeParallelOperationModes(goal.joint_names);
                if (!canceled) command_cache_.stopMotorOperations("INHIBITED", goal.joint_names);
            });
            exchange_loop_.requestImmediateSend();
            finishMotorOperation({false, canceled ? "CANCELED" : "INHIBITED", "Pending policy restored; body_cmd remains available; hardware state unverified", {}, {}}, canceled);
        } else if (motor_operation_rolling_back_) {
            const auto transfer = exchange_loop_.motorOperationTransferState();
            if (transfer.first > motor_operation_transfer_baseline_ && transfer.second) {
                auto result = *motor_operation_pending_result_;
                result.message += "; previous policy restored and control frame sent (no motor mode readback)";
                finishMotorOperation(result);
            } else if (std::chrono::steady_clock::now() >= motor_operation_transfer_deadline_) {
                auto result = *motor_operation_pending_result_;
                result.error_code = "ROLLBACK_UNCONFIRMED";
                result.message += "; previous host policy restored, but its transfer could not be confirmed";
                finishMotorOperation(result);
            }
        } else if (!motor_operation_pending_result_) {
            MotorOperationResult result;
            motor_operation_transfer_baseline_ = exchange_loop_.synchronizeMotorOperation([&]() {
                const auto request = requestFrom(goal);
                const auto feedback = motorOperationFeedback(goal.joint_names);
                result = command_cache_.applyMotorOperation(request, feedback, true);
                if (result.success && (goal.type == MotorOperationAction::Goal::SWITCH_MODE ||
                                       goal.type == MotorOperationAction::Goal::RESTORE_MODE)) {
                    synchronizeParallelOperationModes(goal.joint_names);
                }
            }, true);
            if (!result.success) {
                finishMotorOperation(result);
            } else {
                exchange_loop_.requestImmediateSend();
                motor_operation_pending_result_ = result;
                motor_operation_transfer_deadline_ = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(motor_operation_config_.transfer_timeout_ms);
                auto feedback = std::make_shared<MotorOperationAction::Feedback>();
                feedback->stage = "WAITING_FOR_SPI_TRANSFER";
                feedback->total_count = static_cast<uint32_t>(goal.joint_names.size());
                motor_operation_goal_->publish_feedback(feedback);
            }
        } else {
            const auto transfer = exchange_loop_.motorOperationTransferState();
            if (exchange_loop_.motorOperationTransferFailedSince(motor_operation_transfer_baseline_)) {
                rollbackMotorOperation({false, "SPI_TRANSFER_FAILED", "Control write or mode configuration failed", {}, {}});
            } else if (transfer.first > motor_operation_transfer_baseline_ && transfer.second) {
                auto result = *motor_operation_pending_result_;
                for (const auto& state : command_cache_.motorOperationStatus()) {
                    if (std::find(goal.joint_names.begin(), goal.joint_names.end(), state.joint_name) != goal.joint_names.end() &&
                        !state.error_code.empty()) {
                        result.success = false;
                        result.error_code = state.error_code;
                        result.message = "Motor stopped while applying policy: " + state.error_code;
                    }
                }
                if (result.success) finishMotorOperation(result);
                else rollbackMotorOperation(result);
            } else if (transfer.first > motor_operation_transfer_baseline_ ||
                       std::chrono::steady_clock::now() >= motor_operation_transfer_deadline_) {
                rollbackMotorOperation({false, "SPI_TRANSFER_FAILED", "Control write confirmation timed out", {}, {}});
            }
        }
    }
    // Independent from MPC activity and its watchdog. Also refreshes stopped
    // Action targets after completion so no stale target can be resurrected.
    if (command_cache_.hasMotorOperations())
        exchange_loop_.requestPeriodicSend();
}

std::string CommProxyNode::checkMotorZeroFeedback(const std::vector<std::string>& names)
{
    const auto feedback = motorOperationFeedback(names);
    for (size_t i = 0; i < names.size(); ++i) {
        const auto& fb = feedback[i];
        const auto* config = motor_state_.getMotorState(names[i]);
        if (!fb.fresh || fb.errcode != 0 || !std::isfinite(fb.pos) ||
            !std::isfinite(fb.vel) || !std::isfinite(fb.tor)) return "FEEDBACK_UNAVAILABLE";
        const double max_velocity = config->motor_type == "DaYan"
            ? motor_operation_config_.set_zero_max_linear_velocity : motor_operation_config_.set_zero_max_velocity;
        if (std::abs(fb.vel) > max_velocity) return "MOTOR_MOVING";
        if (std::abs(fb.tor) > config->zero_effort_limit) return "EFFORT_LIMIT";
    }
    return {};
}

void CommProxyNode::handleMotorZeroTimer()
{
    const auto& names = motor_operation_goal_->get_goal()->joint_names;
    const bool canceled = motor_operation_goal_->is_canceling();
    const bool inhibited = isMotorDebugActive();
    if (motor_zero_results_.empty()) {
        for (const auto& name : names) {
            morphi_msgs::msg::MotorOperationJointResult result;
            result.joint_name = name;
            result.error_code = "NOT_EXECUTED";
            result.message = "Zero write not sent";
            motor_zero_results_.push_back(result);
        }
        const auto error = canceled || inhibited ? std::string{} : checkMotorZeroFeedback(names);
        if (!error.empty()) {
            finishMotorOperation({false, error, "Zero preflight failed; no writes sent", {}, {}});
            return;
        }
    }
    const bool expired = motor_zero_transaction_ &&
        std::chrono::steady_clock::now() >= motor_operation_transfer_deadline_;
    if (motor_zero_transaction_) {
        if (canceled || inhibited || expired) motor_zero_transaction_->cancelPending();
        auto status = motor_zero_transaction_->status.load();
        if (status == MotorZeroStatus::Continue && !canceled && !inhibited && !expired) {
            const auto error = checkMotorZeroFeedback({names[motor_zero_index_]});
            if (!error.empty() || !exchange_loop_.continueMotorZero(motor_zero_transaction_)) {
                motor_zero_results_[motor_zero_index_].error_code = "ZERO_UNCONFIRMED";
                motor_zero_results_[motor_zero_index_].message = "Sequence interrupted; preceding steps may have changed zero";
                finishMotorOperation({false, error.empty() ? "SPI_BUSY" : error,
                                      motor_zero_results_[motor_zero_index_].message, {}, {}});
            }
            return;
        }
        if (status == MotorZeroStatus::NeedsFeedback && !canceled && !inhibited && !expired) {
            const auto fb = motorOperationFeedback({names[motor_zero_index_]}).front();
            if (fb.update_time <= motor_zero_transaction_->completed_at) return;
            const auto error = checkMotorZeroFeedback({names[motor_zero_index_]});
            if (!error.empty()) {
                motor_zero_results_[motor_zero_index_].error_code = "ZERO_UNCONFIRMED";
                motor_zero_results_[motor_zero_index_].message = "Zero sent; post-write feedback is unsafe";
                finishMotorOperation({false, error, motor_zero_results_[motor_zero_index_].message, {}, {}});
                return;
            }
            if (std::abs(fb.pos) > MotorZeroTransaction::position_tolerance) return;
            status = MotorZeroStatus::Acknowledged;
        }
        auto& joint = motor_zero_results_[motor_zero_index_];
        if (status == MotorZeroStatus::Acknowledged) {
            joint.success = true;
            joint.error_code.clear();
            joint.message = motor_zero_transaction_->family == MotorZeroFamily::DaMiao
                ? "MCU sent zero; fresh physical feedback verified within 0.01 rad (no dedicated motor ACK)"
                : motor_zero_transaction_->family == MotorZeroFamily::TaiHu
                ? "Runtime offset readback and zero position verified; Flash not saved"
                : "Motor acknowledged current-position zero write";
            ++motor_zero_index_;
            motor_zero_transaction_.reset();
        } else if (status != MotorZeroStatus::Pending && status != MotorZeroStatus::InFlight &&
                   status != MotorZeroStatus::Continue && status != MotorZeroStatus::NeedsFeedback) {
            joint.error_code = status == MotorZeroStatus::Rejected ? "ZERO_REJECTED" :
                (status == MotorZeroStatus::Canceled && !motor_zero_transaction_->write_attempted.load())
                    ? "NOT_EXECUTED" : "ZERO_UNCONFIRMED";
            joint.message = status == MotorZeroStatus::Rejected
                ? (motor_zero_transaction_->family == MotorZeroFamily::TaiHu
                    ? "Offset count overflow; zero write not sent" : "Motor rejected zero write")
                : joint.error_code == "NOT_EXECUTED" ? "Queued zero write canceled before send"
                : "Zero verification incomplete; write may have taken effect; do not retry automatically";
            const auto error = canceled ? "CANCELED" : inhibited ? "INHIBITED" :
                expired ? "ZERO_TIMEOUT" : joint.error_code;
            finishMotorOperation({false, error, joint.message, {}, {}}, canceled);
            return;
        } else if (canceled || inhibited || expired) {
            // SPI may already have delivered the write. The ticket outlives the
            // Action, so a late reply cannot complete or mutate another Goal.
            joint.error_code = "ZERO_UNCONFIRMED";
            joint.message = "Zero sequence interrupted; write may have taken effect and cannot be rolled back";
            finishMotorOperation({false, canceled ? "CANCELED" : inhibited ? "INHIBITED" : "ZERO_TIMEOUT",
                                  joint.message, {}, {}}, canceled);
            return;
        } else return;
    }
    if (canceled || inhibited) {
        finishMotorOperation({false, canceled ? "CANCELED" : "INHIBITED",
                              "Remaining writes canceled; acknowledged zero writes are retained", {}, {}}, canceled);
        return;
    }
    if (motor_zero_index_ == names.size()) {
        finishMotorOperation({true, {}, "All requested motors passed protocol-specific zero verification", {}, {}});
        return;
    }
    const auto& name = names[motor_zero_index_];
    if (const auto error = checkMotorZeroFeedback({name}); !error.empty()) {
        finishMotorOperation({false, error, "Remaining zero writes not sent", {}, {}});
        return;
    }
    const auto slot = *topology_.findByJointName(name);
    // Invalidate only Action targets/holds in the old coordinate system.
    // BODY_CMD keeps its existing last-writer behavior and all normal callbacks.
    exchange_loop_.synchronizeMotorOperation([&]() { command_cache_.stopMotorOperations({}, {name}); });
    const auto* config = motor_state_.getMotorState(name);
    const auto family = config->motor_type == "DaMiao" ? MotorZeroFamily::DaMiao :
        config->motor_type == "DaYan" ? MotorZeroFamily::DaYan :
        config->motor_type == "TaiHu" ? MotorZeroFamily::TaiHu : MotorZeroFamily::Encos;
    motor_zero_transaction_ = exchange_loop_.requestMotorZero(
        static_cast<uint8_t>(topology_.canId(slot.group)), topology_.protocolMotorId(slot.group, slot.motor_index),
        family, config->position_resolution);
    if (!motor_zero_transaction_) {
        finishMotorOperation({false, "SPI_BUSY", "Zero transaction channel busy; write not queued", {}, {}});
        return;
    }
    motor_operation_transfer_deadline_ = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(motor_operation_config_.transfer_timeout_ms);
    auto feedback = std::make_shared<MotorOperationAction::Feedback>();
    feedback->stage = "WAITING_FOR_ZERO_VERIFICATION";
    feedback->current_joint = name;
    feedback->completed_count = static_cast<uint32_t>(motor_zero_index_);
    feedback->total_count = static_cast<uint32_t>(names.size());
    motor_operation_goal_->publish_feedback(feedback);
}
