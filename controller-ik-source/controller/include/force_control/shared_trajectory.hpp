#pragma once
#include "force_control/config.hpp"
#include "force_control/brake_diagnostics.hpp"
#include "force_control/batch_trajectory.h"
#include "force_control/linear_position_trajectory.hpp"
#include "force_control/trajectory_frames.hpp"
#include "force_control/joint_feedback_cache.hpp"
#ifndef FORCE_CONTROL_STANDALONE
#include "force_control/trajectory_processor.hpp"
#endif
#include <cstddef>
#include <functional>
#include <unordered_set>
#include <unordered_map>
#include <fstream>
#include <memory>

namespace force_control {
// One owner and absolute source timeline, with group-specific sampling delays.
// Caller serializes callbacks and process()
// with publication: a source switch never invalidates an already issued frame.
class SharedTrajectory {
 public:
  enum class Source { None, Ik, Batch, AutoIk, ModelIk, Policy };
  enum class AccelerationStatus : std::uint8_t { Invalid, Tracking, Hold, Braking, Reused };
  struct AccelerationSample {
    std::string name;
    double acceleration;
    AccelerationStatus status;
    TimeNs reference_time_ns;
    PlanningState start;
    TimeNs integration_period_ns;
    double previous_acceleration;
    transport::Time feedback_stamp;
  };
  struct JointDiagnostic {
    std::string name;
    TimeNs playback_ns{}, frozen_ns{};
    PlanningState state;
    double acceleration{};
    ReferenceGrid reference;
    bool braking{};
  };
  // Parallelism includes the calling (publishing) thread.
  SharedTrajectory(TrajectoryConfig config, double playback_delay_sec, std::size_t parallelism = 1);
  explicit SharedTrajectory(TrajectoryProfiles profiles, std::size_t parallelism = 1);
  ~SharedTrajectory();
  void setTargetPositionBounds(const std::string& name, PositionBounds bounds);
  void setSource(Source source, TimeNs steady_now, TimeNs absolute_now = 0,
                 TimeNs source_event_stamp = 0);
  void observe(const transport::JointState& feedback, TimeNs steady_now);
  bool submit(const transport::JointTrajectory& message, Source source,
              TimeNs steady_now, std::string& error);
  bool submitAcceleration(const TrajectoryOutput::Acceleration& acceleration,
                          TimeNs stamp, TimeNs absolute_now, TimeNs steady_now,
                          std::string& error);
  void stop();
  // Discard every unexecuted target and seed a new hold from feedback on recovery.
  void reset();
  TrajectoryOutput process(TimeNs absolute_now, TimeNs steady_now);
#if defined(FORCE_CONTROL_STANDALONE) || defined(MZ2603_VALIDATE_ROS_TRANSPORT)
  // Offline attribution only. An external reference replaces a complete
  // solver grid on exact timestamp equality, independently per joint.
  using DiagnosticGrids = std::unordered_map<std::string, ReferenceGrid>;
  TrajectoryOutput processDiagnostic(TimeNs absolute_now, TimeNs steady_now,
                                     const DiagnosticGrids& grids);
#endif
  // Offline imitation: replace the just-planned endpoint with the executed
  // acceleration command, without resetting IK, curve or solver history.
  struct ExecutedAcceleration {
    std::string name;
    PlanningState end;
    double acceleration;
  };
  void commitExecutedAcceleration(
      std::uint64_t sequence, const std::vector<ExecutedAcceleration>& executed);
  // Offline sidecar only: accept a verified standalone integration or hold
  // even when the independently scheduled IK controller chose another mode.
  void commitExecutedAcceleration(
      std::uint64_t sequence, const std::vector<ExecutedAcceleration>& executed,
      bool independent_execution);
  const std::unordered_set<std::string>& ownedJoints() const { return owned_; }
  const std::vector<JointDiagnostic>& diagnostics() const { return diagnostics_; }
  // Read under the same serialization as process(); copy before releasing it.
  // A coalesced process call retains the previous epoch/sequence unchanged.
  const BrakeFrame& brakeFrame() const { return brake_frame_; }
  BatchAccelerationMpc::Statistics solverStatistics() const { return batch_solver_.statistics(); }
  // One entry for each acceleration-controlled joint, including invalid joints.
  std::vector<AccelerationSample> accelerationSamples() const;
  bool sample(const std::string& name, TimeNs time, ReferenceSample& out) const;
  std::optional<double> timePastEnd(TimeNs steady_now) const;
  TimeNs playbackTime() const { return playback_; }
  TimeNs controlPeriod() const { return dt_; }
  TimeNs controlPeriod(Source source) const;
  const char* profileName() const { return !profiles_ ? "LEGACY" : active_profile_ ? "MODEL" : "TELEOP"; }
  Source source() const { return source_; }
 private:
#if defined(FORCE_CONTROL_STANDALONE) || defined(MZ2603_VALIDATE_ROS_TRANSPORT)
  const DiagnosticGrids* diagnostic_grids_{nullptr};
#endif
  bool independent_execution_{false};
  struct Joint {
    std::string name;
    GroupType type;
    TimeNs timeout;
    std::optional<PositionBounds> bounds;
    std::shared_ptr<AccelerationMpc> solver;
    BatchTrajectory curve;
    PlanningState state;
    double acceleration{0};
    bool selected{false}, seeded{false}, has_curve{false}, streaming{false};
    // Reconnect a short streaming gap at the last issued braking endpoint.
    bool stream_braking{false};
    // Missing targets retain execution/hold; feedback loss requires a new seed.
    bool awaiting_first_target{true};
    std::optional<double> startup_hold_position;
    TimeNs receipt{0};
    Source curve_source{Source::None};
    std::uint64_t generation{0};
    std::vector<PositionKnot> pending;
    bool calibration{false};
    // Absolute-time, zero-order-held velocity commands (q stores velocity).
    std::vector<PositionKnot> calibration_velocity;
    TimeNs playback_delay{0};
    LinearPositionTrajectory linear{4096};
    std::optional<TimeNs> target_end;
    std::shared_ptr<AccelerationMpc> transition_solver;
    std::optional<PositionBounds> target_position_bounds;
    double policy_acceleration{};
  };
  struct JointProfile {
    GroupType type;
    TimeNs timeout, playback_delay;
    std::optional<PositionBounds> bounds;
    std::shared_ptr<AccelerationMpc> solver;
  };
  struct JointStep {
    TimeNs time{};
    ReferenceGrid reference;
    bool braking{true};
    std::optional<BrakeDiagnostic> brake;
    AccelerationStatus acceleration_status{AccelerationStatus::Invalid};
    PlanningState acceleration_start;
    TimeNs integration_period_ns{};
    double previous_acceleration{};
    bool pending_solve{false}, committed_ahead{false}, profile_braking{false};
    bool policy_tracking{false};
    bool brake_called{false}, solve_attempted{false}, stream_shortage_braking{false};
    TimeNs first_period{};
    BrakeDiagnostic brake_diagnostic;
    AccelerationMpcResult result;
  };
  class JointWorkers;
  void stepJoint(Joint& joint, TimeNs absolute_now, TimeNs now, JointStep& step) const;
  void finishJoint(Joint& joint, JointStep& step) const;
  void stepJointLane(std::size_t lane, std::size_t lanes, TimeNs absolute_now, TimeNs now);
  static std::size_t profileIndex(Source source);
  void configureTiming(double playback_delay_sec);
  void openTrace(bool truncate);
  void applyProfile(std::size_t index);
  bool admitWithProfile(std::size_t index, const std::function<bool()>& admit, std::string& error);
  bool submitActive(const transport::JointTrajectory& message, Source source,
                    TimeNs steady_now, std::string& error);
  bool feedbackValid(const Joint& joint, TimeNs now) const;
  void clearInvalidFeedback(TimeNs now);
  void invalidate();
  TrajectoryConfig config_;
  std::optional<TrajectoryProfiles> profiles_;
  std::array<std::vector<JointProfile>, 2> joint_profiles_;
  std::size_t active_profile_{0};
  std::vector<Joint> joints_;
  std::unordered_set<std::string> owned_;
  std::vector<std::string> names_;
  JointFeedbackCache feedback_;
  std::vector<TimeNs> grid_;
  std::vector<JointDiagnostic> diagnostics_;
  BrakeFrame brake_frame_;
  Source source_{Source::None};
  TimeNs dt_, horizon_, delay_, threshold_, playback_{0};
  TimeNs switch_receipt_{0}, last_stamp_{0};
  TimeNs last_ros_{0}, last_steady_{0}, source_start_absolute_{0};
  TimeNs last_policy_stamp_{0};
  std::optional<TimeNs> policy_receipt_;
  bool started_{false}, stopped_{false};
  std::uint64_t epoch_{1}, sequence_{0}, generation_{0};
  TrajectoryOutput output_;
  std::ofstream trace_;
  std::size_t trace_rows_{0};
  std::array<std::size_t, 2> profile_trace_rows_{};
  std::array<bool, 2> trace_initialized_{{true,false}};
  std::vector<JointStep> joint_steps_;
  BatchAccelerationMpc batch_solver_;
  std::vector<BatchAccelerationMpc::Request> solve_requests_;
  std::vector<std::size_t> solve_indices_;
  std::vector<AccelerationMpcResult> solve_results_;
  std::unique_ptr<JointWorkers> joint_workers_;
};
}
