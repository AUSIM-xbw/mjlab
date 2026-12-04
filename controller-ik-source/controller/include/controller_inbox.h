#ifndef CONTROLLER_INBOX_H_
#define CONTROLLER_INBOX_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "builtin_interfaces/msg/time.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "morphi_msgs/msg/fsm_state.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "trajectory_msgs/msg/joint_trajectory.hpp"

#include "mpc_common.h"
#include "model_control_gate.h"
#include "model_chassis_command.h"
#include "force_control/joint_feedback_cache.hpp"

class ControllerInbox {
public:
    ControllerInbox();

    void storeOdom(std::shared_ptr<MPCState> value);
    std::shared_ptr<MPCState> odomSnapshot() const;

    void storeDdrPending(std::shared_ptr<PendingData<DdrRuntimeData>> value);
    std::shared_ptr<PendingData<DdrRuntimeData>> consumeDdrPending();
    void storeWbPending(std::shared_ptr<PendingData<WbRuntimeData>> value);
    std::shared_ptr<PendingData<WbRuntimeData>> consumeWbPending();
    void storeWbStop(std::shared_ptr<PendingData<WbRuntimeData>> value);
    std::shared_ptr<PendingData<WbRuntimeData>> consumeWbStop();

    void configureBodyStateTimeout(double timeout_sec);
    void mergeBodyState(const sensor_msgs::msg::JointState& value);
    std::shared_ptr<FeedbackSnapshot> bodyStateSnapshot() const;

    void storeWbIkOverride(
        std::shared_ptr<trajectory_msgs::msg::JointTrajectory> value);
    std::shared_ptr<trajectory_msgs::msg::JointTrajectory> consumeWbIkOverride();

    void storeViservoCmdVel(std::shared_ptr<geometry_msgs::msg::Twist> value);
    std::shared_ptr<geometry_msgs::msg::Twist> consumeViservoCmdVel();
    void storeViservoJointPosition(
        std::shared_ptr<trajectory_msgs::msg::JointTrajectory> value);
    std::shared_ptr<trajectory_msgs::msg::JointTrajectory>
    consumeViservoJointPosition();

    void storeFsmState(const morphi_msgs::msg::FsmState& value);
    uint8_t fsmStateCode() const;

    struct ModelSession {
        uint8_t state_code{0};
        ModelControlGate::Source source{ModelControlGate::Source::None};
        uint64_t epoch{0};
        uint64_t stop_revision{0};
    };
    enum class StopMode { Normal, Hold, Disable };
    // Numeric FSM wire values also work with older generated message headers.
    static StopMode stopMode(uint8_t code) {
        return code == 97 ? StopMode::Disable : code == 96 ? StopMode::Hold : StopMode::Normal;
    }
    ModelSession modelSession() const;
    // 独立于上肢 joint/IK 来源选择；提交、采样与清理共用 FSM 锁和 epoch。
    bool storeModelChassisCmdVel(uint64_t epoch, const geometry_msgs::msg::Twist& value,
                                 int64_t received_ns);
    std::optional<geometry_msgs::msg::Twist> modelChassisCmdVel(
        uint64_t epoch, int64_t now_ns, int64_t timeout_ns) const;
    void stopModelChassisCmdVel();
    void storeModelIk(std::shared_ptr<trajectory_msgs::msg::JointTrajectory> value);
    std::shared_ptr<trajectory_msgs::msg::JointTrajectory> consumeModelIk();

    // Commit validated inputs and final publications under the existing FSM lock.
    // A MODEL exit/re-entry or FSM stop transition invalidates the old session.
    template <typename Callback>
    bool commitModelInput(uint64_t epoch, ModelControlGate::Source source, Callback&& commit) {
        std::lock_guard<std::mutex> lock(fsm_mutex_);
        if (epoch != command_epoch_ || stopMode(fsm_state_.state_code) != StopMode::Normal) return false;
        const bool model = fsm_state_.state_code == morphi_msgs::msg::FsmState::STATE_MODEL;
        if (!model && source == ModelControlGate::Source::Ik) return false;
        if (model && !model_gate_.accept(source)) return false;
        commit();
        return true;
    }
    template <typename Callback>
    bool publishForModelSession(uint64_t epoch, Callback&& publish) const {
        std::lock_guard<std::mutex> lock(fsm_mutex_);
        if (epoch != command_epoch_) return false;
        publish();
        return true;
    }
    template <typename Callback>
    bool commitMotionInput(uint64_t epoch, Callback&& commit) {
        std::lock_guard<std::mutex> lock(fsm_mutex_);
        if (epoch != command_epoch_ || stopMode(fsm_state_.state_code) != StopMode::Normal) return false;
        commit();
        return true;
    }

    void updateGripperControl(const sensor_msgs::msg::JointState& value,
                              double input_min,
                              double input_max);
    sensor_msgs::msg::JointState gripperControlSnapshot() const;
    void replaceGripperControl(const sensor_msgs::msg::JointState& value);

    void updateLastBodyPointFromFeedback(
        const std::unordered_map<std::string, double>& body_state_pos,
        const builtin_interfaces::msg::Time& stamp,
        double now_sec,
        double trust_delay_sec);
    void recordLastPublishedCommands(const sensor_msgs::msg::JointState& body_cmd);
    std::shared_ptr<sensor_msgs::msg::JointState> lastBodyPointSnapshot() const;
    std::shared_ptr<sensor_msgs::msg::JointState> lastChassisCommandSnapshot() const;

private:
    template <typename T>
    class LatestSlot {
    public:
        void store(std::shared_ptr<T> value) {
            std::lock_guard<std::mutex> lock(mutex_);
            value_ = std::move(value);
        }

        std::shared_ptr<T> snapshot() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return value_;
        }

        std::shared_ptr<T> consume() {
            std::lock_guard<std::mutex> lock(mutex_);
            auto value = value_;
            value_.reset();
            return value;
        }

    private:
        mutable std::mutex mutex_;
        std::shared_ptr<T> value_;
    };

    struct PendingBodyPoint {
        double first_seen_sec = 0.0;
        double position = 0.0;
    };

    LatestSlot<MPCState> odom_;
    LatestSlot<PendingData<DdrRuntimeData>> ddr_pending_;
    LatestSlot<PendingData<WbRuntimeData>> wb_pending_;
    LatestSlot<PendingData<WbRuntimeData>> wb_stop_;
    LatestSlot<FeedbackSnapshot> body_state_;
    mutable std::mutex body_state_mutex_;
    force_control::JointFeedbackCache valid_body_state_;
    LatestSlot<trajectory_msgs::msg::JointTrajectory> wb_ik_override_;
    LatestSlot<geometry_msgs::msg::Twist> viservo_cmd_vel_;
    LatestSlot<trajectory_msgs::msg::JointTrajectory> viservo_joint_position_;

    mutable std::mutex fsm_mutex_;
    morphi_msgs::msg::FsmState fsm_state_;
    ModelControlGate model_gate_;
    uint64_t command_epoch_{0}, stop_revision_{0};
    ModelChassisCommand model_chassis_command_;
    LatestSlot<trajectory_msgs::msg::JointTrajectory> model_ik_;

    mutable std::mutex gripper_mutex_;
    sensor_msgs::msg::JointState gripper_control_;

    mutable std::mutex body_history_mutex_;
    sensor_msgs::msg::JointState last_body_point_;
    std::unordered_map<std::string, PendingBodyPoint> pending_body_points_;

    mutable std::mutex chassis_history_mutex_;
    std::shared_ptr<sensor_msgs::msg::JointState> last_chassis_command_;
};

#endif  // CONTROLLER_INBOX_H_
