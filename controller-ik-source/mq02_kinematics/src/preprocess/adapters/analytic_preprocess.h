#pragma once
#include "preprocess/input_adapter.h"
#include "preprocess/gripper_pose_window.h"
#include "preprocess/target_pose_stream_history.h"
#include "common/solver_io_description.h"
#include "common/robot_model/global_params.h"
#include <Eigen/Dense>
#include "common/analytic_transport_types.h"
#include <yaml-cpp/yaml.h>
#include <condition_variable>
#include <chrono>
namespace ik {
struct DecodedPose {
    struct Position { double x = 0, y = 0, z = 0; } position;
    struct Orientation { double x = 0, y = 0, z = 0, w = 1; } orientation;
};
struct AnalyticPoseEvent : DecodedInput {
    std::vector<DecodedPose> poses;
    transport::Time stamp;
    std::chrono::steady_clock::time_point received_at;
    bool from_model = false;
    // Replay supplies the decision clock in the same domain as the feedback.
    // Live callbacks check freshness against the host's current steady clock.
    std::optional<std::chrono::steady_clock::time_point> guard_time;
};
struct AnalyticJointEvent : DecodedInput {
    enum class Kind { Body, Gripper };
    Kind kind = Kind::Body;
    std::vector<std::string> name;
    std::vector<double> position;
    std::chrono::steady_clock::time_point received_at;
    bool from_model = false;
};
class AnalyticPreprocess final : public InputAdapter {
public:
    struct BodyStateSnapshot {
        // 固定 qpos 顺序：腰部 3、左臂 7、右臂 7，均为反馈关节空间。
        Eigen::VectorXf qpos;
        uint64_t sequence = 0;
        bool latest_message_valid = false;
        std::chrono::steady_clock::time_point received_at;
    };

    struct TargetPoseSnapshot {
        // 与本次消费的目标内容同锁取出；未提供表示没有 pose 源事件。
        std::optional<transport::Time> source_stamp;
        bool from_model = false;
        bool resync_required = false;
        // Receiver-side release/gap events survive latest-value pose coalescing.
        std::array<bool, 2> arm_history_interrupted = {{false, false}};
        // 回零许可与头控共用同一帧 steady 接收时间，不能各自计时。
        std::chrono::steady_clock::time_point received_at{};
        std::array<Eigen::Matrix4f, 3> target_poses;
        std::array<bool, 2> arm_pose_valid = {{false, false}};
        // 原始末端位置不含解析腕点偏置；与本帧有效性和接收时间一起消费。
        std::array<Eigen::Vector3f, 2> raw_hand_positions = {
            Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN()),
            Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN())};
        bool waist_orientation_valid = false;
        bool waist_height_valid = false;
        float waist_height = 0.0f;
        Eigen::Vector2f target_gripper = Eigen::Vector2f::Ones();
    };

    // Per-source receiver latch, used only by the optional return gate. It owns
    // no target history; main consumes the interruption with the next pose.
    struct ArmTargetHistoryLatch {
        // The caller holds the pose mutex. Reuse the existing strict gap and
        // backward-clock policy while retaining invalid-arm events independently.
        void receivedPose(const std::array<bool, 2>& valid,
                          std::chrono::steady_clock::time_point now,
                          double timeout_sec)
        {
            stream_.receivedPose(now, timeout_sec);
            const bool gap = stream_.takeResyncRequest();
            for (std::size_t arm = 0; arm < interrupted_.size(); ++arm) {
                interrupted_[arm] = interrupted_[arm] || gap || !valid[arm];
            }
        }

        // Only pose consumption transfers the latch; gripper-only publication
        // must leave it pending until main can reset the corresponding window.
        std::array<bool, 2> take()
        {
            const auto result = interrupted_;
            interrupted_ = {{false, false}};
            return result;
        }

        // Discard/reception transitions break continuity even without a gap.
        void clear()
        {
            stream_.clear();
            interrupted_ = {{true, true}};
        }

    private:

        TargetPoseStreamHistory stream_;
        std::array<bool, 2> interrupted_ = {{false, false}};
    };


    AnalyticPreprocess(const WaistIoDescription& waist, float z_offset, bool teacher_mode = false);
    void push(const DecodedInput& event) override;
    PreparedInput prepare(Preprocess::TimeNs ros_now, Preprocess::TimeNs steady_now) override;
    void configureReturnGateEvents(const YAML::Node&);
    void loadTargetPoseTransforms(const YAML::Node&);
    void loadTargetPoseTransforms(const std::array<std::string, 3>&);
    bool waitForTargetPoseUntil(std::chrono::steady_clock::time_point);
    bool takeTargetPose(TargetPoseSnapshot&);
    void discardTargetPose();
    bool setTargetPoseReceptionEnabled(bool enabled);
    void configureTargetPoseResync(double timeout_sec);
    void configureTargetPoseJumpFilter(double position_m, double orientation_rad, bool arm_base = false);
    bool getBodyStateSnapshot(BodyStateSnapshot&, bool require_latest_valid = true);
    bool takeTargetGripper(Eigen::Vector2f&);
    bool takeTargetGripper(Eigen::Vector2f&, bool& from_model);
    bool getInitialBodyState(Eigen::VectorXf&, Eigen::VectorXf&, Eigen::VectorXf&);
    bool getCurrentBodyState(Eigen::VectorXf&, Eigen::VectorXf&, Eigen::VectorXf&);
    std::vector<BodyStateSnapshot> feedbackHistory() const;
private:
    friend class SkeletonPreprocess;
    void configure() override;
    bool selectTarget(TargetPoseSnapshot&, Preprocess::PreparedFrame&, Preprocess::TimeNs, Preprocess::TimeNs);
    static bool bodyFromView(const Preprocess::FeedbackView&, BodyStateSnapshot&, bool);
    static const char* sourceName(std::size_t source) { return source ? "model" : "primary"; }
    static std::string gripperChannel(std::size_t source) { return std::string(sourceName(source)) + "/gripper"; }
    bool gripperPending(std::size_t source) const;
    void ingestPose(const AnalyticPoseEvent&);
    void ingestGripper(const AnalyticJointEvent&);
    void ingestBody(const AnalyticJointEvent&);
    Eigen::Matrix4f poseToMatrix4f(const DecodedPose&);
    Eigen::Matrix4f loadTargetPoseTransform(const std::string&, const Eigen::Matrix4f&) const;
    Eigen::Matrix4f loadTargetPoseTransform(const YAML::Node&, const Eigen::Matrix4f&, const char*) const;
    const WaistIoDescription waist_io_;
    const bool teacher_mode_;
    bool return_gate_events_enabled_ = false;
    double return_gate_gap_timeout_sec_ = 0.2;
    struct PoseRecord {
        std::optional<transport::Time> source_stamp;
        std::array<Eigen::Matrix4f, 3> poses;
        std::array<Eigen::Vector3f, 2> raw_hand_positions;
        std::array<bool, 3> pose_valid = {{false, false, false}};
        float waist_height = 0.0f;
        std::chrono::steady_clock::time_point received_at{};
        bool waist_height_valid = false;
    };
    // Admission references, not a second pending-target queue. Only a whole
    // accepted frame advances these raw EE values, even if FIFO later coalesces it.
    struct JumpHistory {
        std::array<std::optional<Eigen::Matrix4d>, 2> accepted;
        std::optional<std::chrono::steady_clock::time_point> last_arrival;
        std::optional<std::chrono::steady_clock::time_point> last_warning;
    };
    bool validateArmTargetJumps(const AnalyticPoseEvent&, JumpHistory&,
        std::array<std::optional<Eigen::Matrix4d>, 2>&);
    bool feedbackRawArmTargets(const std::array<bool, 2>&, std::array<Eigen::Matrix4d, 2>&,
        std::chrono::steady_clock::time_point);
    bool jump_filter_enabled_ = false;
    bool jump_arm_base_ = false;
    double jump_position_m_ = 0.09;
    double jump_orientation_rad_ = std::acos(-1.0)/6;
    struct SourceEvents {
        JumpHistory jump;
        std::uint64_t consumed_gripper = 0;
        std::uint64_t attempted_pose = 0;
        GripperPoseWindow gripper_pose_window;
        TargetPoseStreamHistory stream_history;
        ArmTargetHistoryLatch arm_history;
    };
    bool target_pose_reception_enabled_ = true;
    std::chrono::steady_clock::time_point target_pose_reception_started_at_{};
    std::array<SourceEvents, 2> events_;
    double target_pose_resync_timeout_sec_ = 0.3;
    std::size_t next_source_ = 0;
    std::array<Eigen::Matrix4f, 3> target_pose_link8_T_ee_;
    float target_pose_z_offset_;

    std::condition_variable_any target_pose_condition_;
    uint64_t body_state_sequence_ = 0;

};
struct AnalyticPublication : PublicationInput {
    AnalyticPreprocess::TargetPoseSnapshot target;
    AnalyticPreprocess::BodyStateSnapshot feedback;
};
}
