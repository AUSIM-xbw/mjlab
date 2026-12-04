#include "wb_trajectory_manager.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <unordered_map>

#include "wb_chain.h"

WbTrajectoryManager::WbTrajectoryManager(
    const WbParams& params,
    rclcpp::Clock::SharedPtr clock,
    rclcpp::Logger logger,
    WorkChainStateMachine& state_machine,
    std::atomic<int>& chassis_goal_deadzone_scale_x10,
    bool accept_future_references)
    : params_(params), clock_(std::move(clock)), logger_(logger),
      state_machine_(state_machine),
      chassis_goal_deadzone_scale_x10_(chassis_goal_deadzone_scale_x10),
      accept_future_references_(accept_future_references) {}

void WbTrajectoryManager::ingestPending(const WbRuntimeData& data, double start_sec) {
    pending_.set(data, start_sec);
    const auto& idx = pending_.traj.joint_name_to_index;
    const auto bx = idx.find("base_x_joint");
    const auto by = idx.find("base_y_joint");
    const auto byaw = idx.find("base_yaw_joint");
    if (bx != idx.end() && by != idx.end() && byaw != idx.end() &&
        !pending_.traj.traj.points.empty()) {
        const auto& last = pending_.traj.traj.points.back();
        const size_t need = std::max({bx->second, by->second, byaw->second});
        if (last.positions.size() > need) {
            pending_.setGoal(last.positions[bx->second], last.positions[by->second],
                             last.positions[byaw->second]);
        }
    }
}

ActivateResult WbTrajectoryManager::activateIfReady(
    double now_sec, bool has_odom, bool has_body_state,
    bool& finish_sign_published,
    const std::function<bool(const PendingData<WbRuntimeData>&)>& admit) {
    // Jerk references are effective at receipt; only point intervals matter.
    // The legacy WB solver retains the original start-time gate.
    if (!pendingReady(now_sec)) {
        return ActivateResult::NOT_READY;
    }
    const bool pending_has_base = std::any_of(
        kUpstreamChassisJointNames.begin(), kUpstreamChassisJointNames.end(),
        [this](const std::string& joint_name) {
            return pending_.traj.joint_name_to_index.count(joint_name) != 0;
        });
    if ((pending_has_base && !has_odom) || !has_body_state) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[state] WB pending not activated: has_base=%d has_odom=%d has_body_state=%d. pending abandoned",
            pending_has_base ? 1 : 0, has_odom ? 1 : 0, has_body_state ? 1 : 0);
        pending_.reset();
        return ActivateResult::FAILED;
    }
    WorkChainState rejected_state = WorkChainState::IDLE;
    bool admission_failed = false;
    const bool activated = state_machine_.withLock(
        [this, &finish_sign_published, &rejected_state, &admission_failed, &admit, now_sec](auto& state) {
        if (!pending_.traj.stop_requested && !state.accepts(WorkChainState::WB_ACTIVE)) {
            rejected_state = state.chain();
            return false;
        }
        // The numerical executor must accept the reference before business
        // clocks, finish flags, running data or the chain state are changed.
        if (admit && !admit(pending_)) {
            admission_failed = true;
            return false;
        }
        running_ = pending_;
        if (accept_future_references_ && running_.traj.received_steady_sec < 0.0)
            running_.traj.received_steady_sec = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        ++running_revision_;
        last_reference_update_sec_ = accept_future_references_
            ? running_.traj.received_steady_sec : now_sec;
        chassis_goal_deadzone_scale_x10_.store(10, std::memory_order_relaxed);
        state.activateWb();
        finish_sign_published = false;
        pending_.reset();
        holding_.reset();
        if (running_.traj.stop_requested) {
            ik_override_pending_.reset();
            ik_override_active_.reset();
        }
        return true;
    });
    if (!activated) {
        if (admission_failed) {
            pending_.reset();
            RCLCPP_WARN(logger_, "[state] WB reference rejected by numerical executor; running reference retained");
            return ActivateResult::FAILED;
        }
        RCLCPP_WARN(logger_,
            "[state] skip WB pending activation due to state mismatch: state=%d",
            static_cast<int>(rejected_state));
        return ActivateResult::FAILED;
    }
    RCLCPP_INFO(logger_,
        "\033[34m[state] activate WB pending success -> WB_ACTIVE, HOLD_OFF.\033[0m");
    return ActivateResult::ACTIVATED;
}

void WbTrajectoryManager::ingestIkOverride(
    const std::shared_ptr<trajectory_msgs::msg::JointTrajectory>& ik) {
    ik_override_pending_ = ik;
    RCLCPP_INFO_THROTTLE(logger_, *clock_, 1000,
        "[wb_ik] ingest override pending: joints=%zu",
        ik ? ik->joint_names.size() : 0);
}

void WbTrajectoryManager::activateIkOverride() {
    if (!ik_override_pending_) return;
    state_machine_.withLock([this](auto& state) {
        if (state.chain() == WorkChainState::WB_ACTIVE) {
            ik_override_active_ = ik_override_pending_;
            RCLCPP_INFO(logger_, "[wb_ik] activated: active ik joints=%zu",
                ik_override_active_->joint_names.size());
        }
    });
    ik_override_pending_.reset();
}

void WbTrajectoryManager::applyActiveIkOverride() {
    if (!ik_override_active_) return;
    if (!running_.valid) {
        ik_override_active_.reset();
        return;
    }
    auto& traj = running_.traj.traj;
    const auto& name_to_idx = running_.traj.joint_name_to_index;
    const int point_count = static_cast<int>(traj.points.size());
    if (point_count == 0) {
        ik_override_active_.reset();
        return;
    }

    const double now_sec = clock_->now().seconds();
    const double t_cur = accept_future_references_
        ? std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count()
            - running_.traj.received_steady_sec
        : now_sec - running_.start_time_sec;
    int start_idx = static_cast<int>(std::floor((t_cur - 1.0) / params_.wb_dt));
    start_idx = std::clamp(start_idx, 0, point_count - 1);
    int cur_idx = static_cast<int>(std::floor(t_cur / params_.wb_dt));
    cur_idx = std::clamp(cur_idx, 0, point_count - 1);
    if (accept_future_references_) {
        // Same freeze-all-non-base policy, using the force sampler's real times.
        const double first = pointTimeSec(traj.points.front());
        const auto at_or_before = [&](double elapsed) {
            int index = 0;
            for (int k = 1; k < point_count; ++k) {
                if (pointTimeSec(traj.points[k]) - first > elapsed) break;
                index = k;
            }
            return index;
        };
        start_idx = at_or_before(t_cur - 1.0);
        cur_idx = at_or_before(t_cur);
    }

    const auto& ik = *ik_override_active_;
    const auto& ik_point = ik.points.front();
    std::unordered_map<std::string, double> ik_pos;
    for (size_t i = 0; i < ik.joint_names.size(); ++i) {
        ik_pos[ik.joint_names[i]] = ik_point.positions[i];
    }
    for (const auto& [joint_name, source_index] : name_to_idx) {
        if (std::find(kUpstreamChassisJointNames.begin(),
                      kUpstreamChassisJointNames.end(), joint_name) !=
            kUpstreamChassisJointNames.end()) {
            continue;
        }
        const auto ik_it = ik_pos.find(joint_name);
        double fill_position;
        if (ik_it != ik_pos.end()) {
            fill_position = ik_it->second;
        } else {
            if (source_index >= traj.points[cur_idx].positions.size()) continue;
            fill_position = traj.points[cur_idx].positions[source_index];
        }
        for (int k = start_idx; k < point_count; ++k) {
            auto& point = traj.points[k];
            if (source_index < point.positions.size()) {
                point.positions[source_index] = fill_position;
            }
            if (source_index < point.velocities.size()) {
                point.velocities[source_index] = 0.0;
            }
        }
    }
    RCLCPP_INFO(logger_,
        "[wb_ik override] applied: start_idx=%d cur_idx=%d N=%d ik_joints=%zu",
        start_idx, cur_idx, point_count, ik.joint_names.size());
    ++running_revision_; // target changed; execution episode and business clock did not
    ik_override_active_.reset();
}
