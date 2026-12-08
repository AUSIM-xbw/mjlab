#include "force_control/trajectory_processor.hpp"
#include "force_control/discrete_trajectory.h"
#include "force_control/acceleration_mpc.h"
#include "force_control/trajectory_batch_adapter.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

// ROS/lifecycle adapter only. Interpolation and QP implementations have no ROS
// dependency and are independently compiled by validation_tests/force_preview.
namespace {
using namespace force_control;
TimeNs steadyNow() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
TimeNs ns(double seconds) { return static_cast<TimeNs>(std::llround(seconds * 1e9)); }
std::atomic<std::uint64_t> nextTrajectoryEpoch{0};
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
}

class TrajectoryProcessor::Impl {
 public:
  Impl(TrajectoryConfig config, rclcpp::Clock::SharedPtr clock,
       rclcpp::Logger logger, TrajectoryProcessor::SteadyNow now)
      : config_(std::move(config)), clock_(std::move(clock)), logger_(logger),
        now_(now ? std::move(now) : TrajectoryProcessor::SteadyNow(steadyNow)) {
    if (!std::isfinite(config_.connect_time_theshold) || config_.connect_time_theshold < 0 ||
        config_.connect_time_theshold > 30 || config_.batch_max_points < 2 ||
        config_.batch_max_points > 100000 ||
        !std::isfinite(config_.input_period_sec) || config_.input_period_sec < 1e-6 ||
        config_.input_period_sec > 10 || !std::isfinite(config_.control_period_sec) ||
        config_.control_period_sec < 1e-6 || config_.control_period_sec > 10 ||
        !std::isfinite(config_.body_state_timeout_sec) || config_.body_state_timeout_sec <= 0 ||
        !std::isfinite(config_.stamp_tolerance_sec) || config_.stamp_tolerance_sec < 0 ||
        config_.stamp_tolerance_sec >= .5 * config_.input_period_sec ||
        (config_.sample_time_mode != "header_stamp" && config_.sample_time_mode != "arrival_index" &&
         config_.sample_time_mode != "timestamp_buffered") ||
        !std::isfinite(config_.preview_buffer_margin_sec) || config_.preview_buffer_margin_sec < 0 ||
        config_.preview_buffer_margin_sec > 1.0 ||
        (config_.missing_sample_policy != "brake" && config_.missing_sample_policy != "repeat_last") ||
        !std::isfinite(config_.sample_wait_tolerance_sec) || config_.sample_wait_tolerance_sec < 0 ||
        (repeatLast() && (config_.sample_time_mode != "arrival_index" ||
                         config_.sample_wait_tolerance_sec >= config_.input_period_sec))) {
      throw std::invalid_argument("invalid trajectory adapter timing");
    }
    const double prediction_period = config_.prediction_period_sec.value_or(config_.input_period_sec);
    const double prediction_horizon = config_.prediction_horizon_sec.value_or(3 * config_.input_period_sec);
    if (!std::isfinite(prediction_period) || prediction_period < 1e-6 || prediction_period > 10 ||
        !std::isfinite(prediction_horizon) || prediction_horizon < 1e-6 || prediction_horizon > 30)
      throw std::invalid_argument("invalid prediction period/horizon");
    dt1_ = ns(config_.input_period_sec);
    dt2_ = ns(config_.control_period_sec);
    prediction_dt_ = ns(prediction_period);
    horizon_ = ns(prediction_horizon);
    if (dt2_ > horizon_) throw std::invalid_argument("prediction horizon must cover control period");
    if (!timestampBuffered() && (prediction_dt_ != dt1_ || horizon_ != 3 * dt1_))
      throw std::invalid_argument("independent prediction timing requires timestamp_buffered mode");
    // Include both evaluation samples and every actuator-update boundary.
    prediction_grid_ = AccelerationMpc::predictionTimeGrid(
        0, horizon_, prediction_dt_, dt2_, config_.acceleration_mpc.max_horizon_steps);
    for (const auto& group : config_.active_groups)
      if (group.type == GroupType::kLinearPosition || group.playback_delay_sec)
        throw std::invalid_argument("linear_position and group playback delays require the shared absolute timeline");
    // Batch inputs may intentionally omit individual arm joints. Each scalar
    // MPC already solves independently; separate ownership/feedback gates too.
    if (config_.batch_joint_selection) {
      std::vector<GroupConfig> selected;
      for (const auto& group:config_.active_groups) {
        if (group.type!=GroupType::kPassthrough && group.joint_configs.size()!=group.joints.size())
          throw std::invalid_argument("missing per-joint MPC limits");
        for (std::size_t i=0;i<group.joints.size();++i) {
          auto single=group; single.name=group.name+"/"+group.joints[i];
          single.joints={group.joints[i]}; single.joint_configs.clear();
          if (group.type!=GroupType::kPassthrough) single.joint_configs={group.joint_configs[i]};
          selected.push_back(std::move(single));
        }
      }
      config_.active_groups=std::move(selected);
    }
    std::unordered_set<std::string> seen;
    for (const auto& cfg : config_.active_groups) {
      if (cfg.joints.empty() || !std::isfinite(cfg.target_timeout_sec) || cfg.target_timeout_sec <= 0)
        throw std::invalid_argument("invalid trajectory group");
      if (timestampBuffered() && cfg.type != GroupType::kPassthrough &&
          prediction_horizon + config_.preview_buffer_margin_sec >= cfg.target_timeout_sec)
        throw std::invalid_argument("preview startup coverage must be below target timeout");
      Group group;
      group.config = cfg;
      group.offset = names_.size();
      if (cfg.type != GroupType::kPassthrough && cfg.joint_configs.size() != cfg.joints.size())
        throw std::invalid_argument("missing per-joint MPC limits");
      for (std::size_t i = 0; i < cfg.joints.size(); ++i) {
        if (!seen.insert(cfg.joints[i]).second) throw std::invalid_argument("duplicate owned joint");
        names_.push_back(cfg.joints[i]);
        group.state.push_back({0, 0, 0});
        group.command_state.push_back({0, 0, 0});
        group.previous_acceleration.push_back(0);
        group.passthrough.push_back(0);
        if (cfg.type != GroupType::kPassthrough) {
          group.reference.emplace_back(dt1_, timestampBuffered() ? 128 : 16, timestampBuffered());
          auto tuning = config_.acceleration_mpc;
          tuning.dt2_ns = dt2_;
          tuning.max_velocity = cfg.joint_configs[i].limits.max_velocity;
          tuning.max_acceleration = cfg.joint_configs[i].limits.max_acceleration;
          tuning.stopping_distance_enabled = cfg.joint_configs[i].stopping_distance_enabled;
          const auto& bounds = cfg.joint_configs[i].position_bounds;
          if (tuning.stopping_distance_enabled &&
              (!bounds || !std::isfinite(bounds->lower) || !std::isfinite(bounds->upper) ||
               bounds->lower >= bounds->upper))
            throw std::invalid_argument("missing/invalid physical stopping limits: " + cfg.joints[i]);
          group.solver.emplace_back(tuning);
        }
      }
      groups_.push_back(std::move(group));
    }
    if (names_.empty()) throw std::invalid_argument("no active trajectory joints");
    if (!config_.reference_trace_max_rows || config_.reference_trace_max_rows>100000 ||
        !config_.reference_trace_stride || config_.reference_trace_stride>1000)
      throw std::invalid_argument("invalid bounded reference trace settings");
    if (!config_.reference_trace_path.empty()) {
      reference_trace_.open(config_.reference_trace_path);
      if (reference_trace_) {
        reference_trace_ << "epoch,sequence,steady_ns,joint,phase_ns,origin_ns,header_ns,committed_end_ns,"
                            "sample_ns,source_ns,ref_q,ref_v,cmd_time_ns,cmd_q,cmd_v,cmd_a,status\n";
        reference_trace_ << std::setprecision(17);
        RCLCPP_INFO(logger_, "Temporary batch reference trace: %s (at most %zu rows, stride %zu)",
            config_.reference_trace_path.c_str(),config_.reference_trace_max_rows,config_.reference_trace_stride);
      } else {
        RCLCPP_WARN(logger_, "Cannot open temporary reference trace: %s; tracing disabled",
                    config_.reference_trace_path.c_str());
      }
    }
    if (config_.sample_time_mode == "arrival_index") {
      RCLCPP_WARN(logger_, "force sample clock=arrival_index, missing_sample_policy=%s",
                  config_.missing_sample_policy.c_str());
    }
  }

  void submit(const sensor_msgs::msg::JointState& message) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unordered_map<std::string, double> measured;
    for (std::size_t i = 0; i < message.name.size(); ++i) {
      if (!measured.emplace(message.name[i],
              i < message.position.size() ? message.position[i] : kNaN).second) return;
    }
    measured_ = std::move(measured);
    body_receipt_ = now_();
    has_body_ = true;
  }

  void submit(const trajectory_msgs::msg::JointTrajectory& message) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (batch_origin_ || !active_ || message.points.empty() ||
        message.points.front().positions.size() != message.joint_names.size()) return;
    std::unordered_map<std::string, double> target;
    for (std::size_t i = 0; i < message.joint_names.size(); ++i) {
      if (!target.emplace(message.joint_names[i], message.points.front().positions[i]).second) return;
    }
    const TimeNs receipt = now_();
    const TimeNs stamp = static_cast<TimeNs>(message.header.stamp.sec) * 1000000000LL +
                         message.header.stamp.nanosec;
    for (auto& group : groups_) {
      // Feedback recovery deliberately discards targets from the invalid epoch.
      if (!group.seeded) continue;
      std::vector<double> q;
      for (const auto& joint : group.config.joints) {
        const auto found = target.find(joint);
        if (found == target.end() || !std::isfinite(found->second)) break;
        q.push_back(found->second);
      }
      if (q.size() != group.config.joints.size()) continue;
      if (group.config.type == GroupType::kPassthrough) {
        group.passthrough = std::move(q);
        group.target_receipt = receipt;
        continue;
      }
      if (timestampBuffered()) {
        submitTimestamped(group, stamp, receipt, q);
        continue;
      }
      if (repeatLast()) {
        // Only real, group-complete targets refresh the watchdog. A late
        // callback cannot revive a stale slot epoch before process() sees it.
        if (group.has_target && (receipt < group.target_receipt ||
            receipt - group.target_receipt > ns(group.config.target_timeout_sec))) {
          resetReference(group);
        }
        if (!group.has_target) {
          if (!appendSample(group, q)) { resetReference(group); continue; }
          group.slot_origin = receipt;
          group.slot_target = q;
          group.has_target = true;
        } else {
          if (group.inputs.size() >= kInputCapacity) {
            resetReference(group);
            RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000, "IK receipt queue full: braking");
            continue;
          }
          group.inputs.push_back({receipt, std::move(q)});
        }
        group.target_receipt = receipt;
        continue;
      }
      TimeNs sample_time = group.next_sample;
      if (config_.sample_time_mode == "header_stamp") {
        if (stamp <= 0) {
          RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000, "IK requires a nonzero sampling header.stamp");
          continue;
        }
        if (!group.stamp_origin) group.stamp_origin = stamp;
        if (stamp < *group.stamp_origin) continue;
        const TimeNs elapsed = stamp - *group.stamp_origin;
        const auto index = static_cast<TimeNs>(std::llround(static_cast<double>(elapsed) / dt1_));
        sample_time = index * dt1_;
        if (sample_time < group.next_sample) continue;  // Duplicate/out-of-order.
        if (std::abs(elapsed - sample_time) > ns(config_.stamp_tolerance_sec) ||
            sample_time != group.next_sample) {
          // Missing sample or a publisher clock change: do not compress time or
          // splice across a gap. Brake while a new four-point epoch is collected.
          resetReference(group);
          group.stamp_origin = stamp;
          sample_time = 0;
          RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000, "IK sample clock gap: restarting preview epoch");
        }
      }
      bool accepted = true;
      for (std::size_t i = 0; i < q.size(); ++i)
        accepted = group.reference[i].push({sample_time, q[i]}) && accepted;
      if (!accepted) {
        resetReference(group);
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000, "IK preview input rejected/queue full: braking");
        continue;
      }
      group.next_sample = sample_time + dt1_;
      group.target_receipt = receipt;
      group.has_target = true;
    }
  }

  bool submitBatch(const trajectory_msgs::msg::JointTrajectory& message,
                   const std::function<bool()>& admit_other) {
    TimedTrajectoryBatch batch; std::string error;
    if (!timestampBuffered() ||
        !decodeTrajectoryBatch(message, config_.batch_max_points, batch, error, &names_)) {
      RCLCPP_WARN(logger_, "[batch trajectory] rejected: %s", error.c_str()); return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_) return false;
    const auto origin=batch_origin_.value_or(batch.times.front());
    if (batch_origin_ && batch.stamp_ns<batch_last_stamp_) return false;
    std::unordered_map<std::string,std::size_t> indices;
    for (std::size_t i=0;i<batch.names.size();++i) indices.emplace(batch.names[i],i);
    TimeNs shared_phase=0;
    for (const auto& group:groups_) if(group.batch_mode) shared_phase=std::max(shared_phase,group.phase);
    struct Staged { Group* group; std::vector<BatchTrajectory> curves; SpliceResult result; };
    std::vector<Staged> staged;
    for (auto& group:groups_) {
      std::size_t present=0;
      for (const auto& name:group.config.joints) present+=indices.count(name);
      // Topology remains fixed throughout an execution epoch. A partial arm
      // cannot update half its joints; absent groups retain their ownership.
      if (!present) { if (group.batch_mode && !config_.batch_joint_selection) return false; else continue; }
      if (present!=group.config.joints.size() || !group.seeded ||
          (batch_origin_ && !group.batch_mode && !config_.batch_joint_selection)) return false;
      Staged item{&group,{}, {}};
      for (std::size_t j=0;j<group.config.joints.size();++j) {
        std::vector<PositionKnot> knots;
        const auto index=indices.at(group.config.joints[j]);
        for (std::size_t k=0;k<batch.times.size();++k)
          knots.push_back({batch.times[k]-origin,batch.positions[k][index]});
        auto curve=group.batch_mode ? group.batch_reference[j] : BatchTrajectory(config_.batch_max_points);
        if (group.batch_mode) {
          auto result=curve.replaceFuture(knots,ns(config_.connect_time_theshold));
          if (!result.accepted) return false;
          if (j && (result.connect_ns!=item.result.connect_ns ||
                    result.boundary_ns!=item.result.boundary_ns)) return false;
          item.result=result;
        } else if (batch_origin_) {
          // A newly selected joint joins the current playback clock from fresh
          // feedback, without replaying this batch's overlapping past points.
          if (!curve.initialize({{shared_phase,group.state[j].q},
                                 {shared_phase+dt2_,group.state[j].q}}) ||
              !curve.replaceFuture(knots,ns(config_.connect_time_theshold)).accepted) return false;
        } else if (!curve.initialize(knots)) return false;
        item.curves.push_back(std::move(curve));
      }
      staged.push_back(std::move(item));
    }
    if (staged.empty()) return false;
    // Lock excludes process()/freeze advancement through admission + commit.
    if (admit_other && !admit_other()) return false;
    if (config_.batch_joint_selection) {
      batch_selected_.clear();
      for (auto& group:groups_) {
        if (indices.count(group.config.joints.front())) batch_selected_.insert(group.config.joints.front());
        else { resetReference(group); group.seeded=false; }
      }
    }
    for (auto& item:staged) {
      auto& group=*item.group;
      if (!group.batch_mode) {
        resetReference(group);
        group.phase=shared_phase;
        group.playing=true;
      }
      group.batch_mode=true;
      group.batch_reference=std::move(item.curves);
      group.has_target=true;
      group.target_receipt=now_();
      if (item.result.accepted)
        RCLCPP_INFO(logger_, "[batch splice] group=%s boundary=%.6f connect=%.6f skipped=%zu",
          group.config.name.c_str(),item.result.boundary_ns*1e-9,
          item.result.connect_ns*1e-9,item.result.skipped_points);
    }
    batch_origin_=origin; batch_last_stamp_=batch.stamp_ns;
    return true;
  }

  std::optional<double> batchTimePastEndSec() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::optional<TimeNs> elapsed;
    for (const auto& group:groups_) if (group.batch_mode) {
      const auto value=group.phase-group.batch_reference.front().endTime();
      elapsed=elapsed ? std::min(*elapsed,value) : value;
    }
    if (!elapsed) return std::nullopt;
    // phase denotes the issued endpoint, ahead of actual execution by the
    // remaining portion of the current published control interval.
    return (*elapsed-std::max<TimeNs>(0,frame_begin_+dt2_-now_()))*1e-9;
  }

  void requestBatchStop() {
    std::lock_guard<std::mutex> lock(mutex_);
    // Drop references, not integrated q/v: subsequent ticks use the same
    // bounded brake fallback as streaming input exhaustion.
    for (auto& group:groups_) resetReference(group);
    batch_origin_.reset(); batch_last_stamp_=0;
  }
  bool batchStopComplete() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& group:groups_) if (group.config.type!=GroupType::kPassthrough)
      for (std::size_t i=0;i<group.state.size();++i)
        if (std::abs(group.state[i].v)>1e-6 || std::abs(group.previous_acceleration[i])>1e-6) return false;
    return true;
  }

  void setActive(bool active) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (active == active_) return;
    active_ = active;
    solve_failures_.clear();
    epoch_=++nextTrajectoryEpoch;
    batch_selected_.clear();
    batch_origin_.reset(); batch_last_stamp_=0;
    next_tick_.reset();
    for (auto& group : groups_) {
      resetReference(group);
      group.seeded = false;
      for (auto& solver : group.solver) solver.reset();
    }
  }

  TrajectoryProcessor::Output process() {
    std::lock_guard<std::mutex> lock(mutex_);
    const TimeNs now = now_();
    auto output = blank();
    if (!active_) return output;
    // Gate early calls; late calls preserve the trajectory and advance one step.
    const TimeNs jitter = std::min<TimeNs>(dt2_ / 10, 1000000);
    bool integrate = !next_tick_ || now + jitter >= *next_tick_;
    if (integrate) next_tick_ = next_tick_ ? *next_tick_ + dt2_ : now + dt2_;
    if (integrate) { frame_begin_ = now; ++sequence_; solve_failures_.clear(); }
    if (batch_origin_) {
      bool valid=has_body_ && now>=body_receipt_ && now-body_receipt_<=ns(config_.body_state_timeout_sec);
      for (const auto& group:groups_) if (group.batch_mode)
        for (const auto& name:group.config.joints) {
          const auto it=measured_.find(name);
          valid=valid && it!=measured_.end() && std::isfinite(it->second);
        }
      if (!valid) {
        for (auto& group:groups_) { resetReference(group); group.seeded=false; }
        batch_origin_.reset(); batch_last_stamp_=0;
      }
    }
    for (auto& group : groups_) {
      group.prepared.pending=false;
      std::vector<double> measured;
      if (has_body_ && now >= body_receipt_ && now - body_receipt_ <= ns(config_.body_state_timeout_sec)) {
        for (const auto& joint : group.config.joints) {
          const auto found = measured_.find(joint);
          if (found == measured_.end() || !std::isfinite(found->second)) break;
          measured.push_back(found->second);
        }
      }
      if (measured.size() != group.config.joints.size()) {
        resetReference(group);
        group.seeded = false;
        continue;
      }
      if (!group.seeded) {
        resetReference(group);
        for (std::size_t i = 0; i < measured.size(); ++i) {
          group.state[i] = {0, measured[i], 0};
          group.command_state[i] = group.state[i];
          group.previous_acceleration[i] = 0;
          group.passthrough[i] = measured[i];
          if (i < group.solver.size()) {
            group.solver[i].reset();
          }
        }
        group.seeded = true;
      } else if (integrate && (group.batch_mode || group.config.type != GroupType::kPassthrough)) {
        if (!step(group, now)) {
          resetReference(group);
          group.seeded = false;
          continue;
        }
      }
    }
    solve_requests_.clear();
    for (auto& group:groups_) if (group.prepared.pending) {
      for (std::size_t i=0;i<group.state.size();++i) {
        auto& grid=group.prepared.grids[i];
        if (grid.time_ns.empty()) continue;
        auto start=group.state[i]; start.time_ns=group.phase;
        solve_requests_.push_back({&group.solver[i],start,&grid,group.previous_acceleration[i]});
      }
    }
    batch_solver_.solve(solve_requests_,solve_results_);
    std::size_t solved_index=0;
    for (auto& group:groups_) {
      if (group.prepared.pending) {
        for (std::size_t i=0;i<group.state.size();++i)
          if (!group.prepared.grids[i].time_ns.empty()) {
            auto& candidate=solve_results_[solved_index++];
            if (candidate.status!=AccelerationMpcStatus::kSolved)
              solve_failures_.push_back({group.config.joints[i],candidate.status,candidate.diagnostics});
            group.prepared.result[i]=std::move(candidate);
          }
        if (!finishStep(group)) {
          resetReference(group); group.seeded=false;
        }
      }
      if (!group.seeded) continue;
      for (std::size_t i = 0; i < group.state.size(); ++i) {
        const auto index = group.offset + i;
        output.command.position[index] = group.config.type == GroupType::kPassthrough
            ? group.passthrough[i] : group.command_state[i].q;
        output.command.velocity[index] = group.config.type == GroupType::kPassthrough ? 0 : group.command_state[i].v;
        output.command.effort[index] = 0;
        output.acceleration.value[index] = group.config.type == GroupType::kPassthrough
            ? 0 : group.previous_acceleration[i];
      }
    }
    if (config_.batch_joint_selection) {
      // Omit uncontrolled joints altogether, including the acceleration frame.
      // A failed selected joint remains NaN, preserving feedback fault handling.
      for (std::size_t i=output.command.name.size();i-- > 0;) {
        if (batch_selected_.count(output.command.name[i])) continue;
        output.command.name.erase(output.command.name.begin()+i);
        output.acceleration.name.erase(output.acceleration.name.begin()+i);
        for (auto* values:{&output.command.position,&output.command.velocity,
                          &output.command.effort,&output.acceleration.value}) values->erase(values->begin()+i);
      }
    }
    output.reference = {epoch_, sequence_, frame_begin_, frame_begin_ + dt2_,
                        output.command.name, output.command.position,
                        output.command.velocity, output.acceleration.value};
    output.reference.partial_targets=config_.batch_joint_selection;
    return output;
  }

  std::vector<TrajectoryProcessor::SolveFailure> solveFailures() {
    std::lock_guard<std::mutex> lock(mutex_);
    return solve_failures_;
  }
 private:
  std::ofstream reference_trace_;
  std::size_t reference_trace_rows_{0};
  void traceReference(const std::string& joint, TimeNs phase, TimeNs committed_end,
                      const ReferenceGrid& grid, const AccelerationMpcResult& result) {
    if (!reference_trace_.is_open() || grid.time_ns.empty()) return;
    if (reference_trace_rows_+grid.time_ns.size()<=config_.reference_trace_max_rows) {
      for (std::size_t k=0;k<grid.time_ns.size();++k) {
        reference_trace_ << epoch_ << ',' << sequence_ << ',' << frame_begin_ << ',' << joint << ','
          << phase << ',' << batch_origin_.value_or(0) << ',' << batch_last_stamp_ << ',' << committed_end << ','
          << grid.time_ns[k] << ',' << batch_origin_.value_or(0)+grid.time_ns[k] << ','
          << grid.q[k] << ',' << grid.v[k] << ',' << result.next.time_ns << ','
          << result.next.q << ',' << result.next.v << ',' << result.acceleration << ','
          << static_cast<int>(result.status) << '\n';
      }
      reference_trace_rows_+=grid.time_ns.size();
    } else {
      reference_trace_.close();
      RCLCPP_INFO(logger_, "Temporary batch reference trace completed: %zu rows",reference_trace_rows_);
      return;
    }
    if (!reference_trace_ || reference_trace_rows_>=config_.reference_trace_max_rows) {
      reference_trace_.close();
      RCLCPP_INFO(logger_, "Temporary batch reference trace stopped: %zu rows",reference_trace_rows_);
    }
  }
  struct Group {
    Group() = default;
    Group(Group&&) = default;
    Group& operator=(Group&&) = default;
    Group(const Group&) = delete;
    Group& operator=(const Group&) = delete;
    struct ReceivedTarget { TimeNs receipt; std::vector<double> q; };
    struct PreparedStep {
      bool pending{false}, tracking{false}, tracing{false};
      std::vector<ReferenceGrid> grids;
      std::vector<std::optional<PositionBounds>> bounds;
      std::vector<AccelerationMpcResult> result;
      std::vector<bool> solved;
    } prepared;
    GroupConfig config;
    std::size_t offset{0};
    bool batch_mode{false};
    std::vector<BatchTrajectory> batch_reference;
    std::vector<DiscreteTrajectory> reference;
    std::vector<AccelerationMpc> solver;
    std::vector<PlanningState> state, command_state;
    std::vector<double> previous_acceleration, passthrough;
    bool seeded{false}, playing{false}, has_target{false};
    TimeNs phase{0}, next_sample{0}, target_receipt{0};
    std::optional<TimeNs> stamp_origin;
    TimeNs last_stamp{0};
    TimeNs slot_origin{0};
    std::deque<ReceivedTarget> inputs;
    std::vector<double> slot_target;
  };
  static constexpr std::size_t kInputCapacity = 16;

  bool repeatLast() const { return config_.missing_sample_policy == "repeat_last"; }
  bool timestampBuffered() const { return config_.sample_time_mode == "timestamp_buffered"; }
  void submitTimestamped(Group& group, TimeNs stamp, TimeNs receipt,
                         const std::vector<double>& q) {
    // Source stamps supply relative durations only; no ROS/steady clock epoch
    // comparison. Watchdogs always use the local monotonic receipt clock.
    if (stamp <= 0) {
      RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000, "Timestamp preview requires nonzero IK header.stamp");
      return;
    }
    const auto timeout = ns(group.config.target_timeout_sec);
    if (group.has_target) {
      if (receipt < group.target_receipt || receipt-group.target_receipt > timeout ||
          stamp-group.last_stamp > timeout || group.last_stamp-stamp > timeout) {
        resetReference(group);
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000, "IK timestamp/receipt discontinuity: rebuilding preview");
      } else if (stamp <= group.last_stamp || stamp-group.last_stamp < 1000) {
        // Duplicate/reordered/degenerate nodes never refresh the watchdog.
        return;
      }
    }
    if (!group.stamp_origin) group.stamp_origin = stamp;
    const TimeNs sample_time = stamp - *group.stamp_origin;
    bool accepted = true;
    for (std::size_t i = 0; i < q.size(); ++i)
      accepted = group.reference[i].push({sample_time, q[i]}) && accepted;
    if (!accepted) {
      resetReference(group);
      RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000, "Timestamp preview capacity exceeded: braking");
      return;
    }
    group.last_stamp = stamp;
    group.target_receipt = receipt;
    group.has_target = true;
  }
  bool appendSample(Group& group, const std::vector<double>& q) {
    for (std::size_t i = 0; i < q.size(); ++i) {
      if (!group.reference[i].push({group.next_sample, q[i]})) return false;
    }
    group.next_sample += dt1_;
    return true;
  }
  bool fillDueSlots(Group& group, TimeNs now) {
    const TimeNs elapsed = now - group.slot_origin;
    const TimeNs grace = ns(config_.sample_wait_tolerance_sec);
    // Batched at dt2: finalize EVERY expired dt1 slot, never create future
    // copies. Later arrivals cannot be applied retroactively to earlier slots.
    while (elapsed >= group.next_sample + grace) {
      const TimeNs deadline = group.slot_origin + group.next_sample + grace;
      if (!group.inputs.empty() && group.inputs.front().receipt <= deadline) {
        group.slot_target = std::move(group.inputs.front().q);
        group.inputs.pop_front();
      }
      if (!appendSample(group, group.slot_target)) return false;
    }
    return true;
  }
  static void resetReference(Group& group) {
    group.batch_mode=false; group.batch_reference.clear();
    for (auto& reference : group.reference) reference.reset();
    group.playing = group.has_target = false;
    group.phase = group.next_sample = 0;
    group.stamp_origin.reset();
    group.last_stamp = 0;
    group.inputs.clear();
    group.slot_target.clear();
    group.slot_origin = 0;
  }
  bool step(Group& group, TimeNs now) {
    if (!group.batch_mode && group.has_target && (now < group.target_receipt ||
        now - group.target_receipt > ns(group.config.target_timeout_sec))) resetReference(group);
    if (repeatLast() && group.has_target && !fillDueSlots(group, now)) {
      resetReference(group);
      RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000, "IK slot refill failed: braking");
    }
    if (group.batch_mode && group.config.type == GroupType::kPassthrough) {
      for (std::size_t i=0;i<group.passthrough.size();++i) {
        ReferenceSample sample;
        if (!group.batch_reference[i].advanceTo(group.phase) ||
            !group.batch_reference[i].sample(group.phase+dt2_,sample) ||
            !group.batch_reference[i].freezeThrough(group.phase+dt2_)) return false;
        group.passthrough[i]=sample.q;
      }
      group.playing=true; group.phase+=dt2_; return true;
    }
    bool tracking = group.has_target && (group.batch_mode || group.reference.front().ready());
    TimeNs effective_horizon = horizon_;
    if (timestampBuffered() && tracking && !group.batch_mode) {
      // All joints in a group must cover the same complete control interval.
      TimeNs common_end = group.reference.front().endTime();
      for (const auto& reference : group.reference) {
        if (!reference.ready()) { tracking = false; break; }
        common_end = std::min(common_end, reference.endTime());
      }
      const TimeNs available = common_end - group.phase;
      const TimeNs required = group.playing ? dt2_ :
          horizon_ + ns(config_.preview_buffer_margin_sec);
      if (!tracking || available < required) {
        tracking = false;
        if (group.playing) {
          // Only close the epoch when even the next issued interval is unknown.
          resetReference(group);
          RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000,
              "IK timestamp preview cannot cover next control interval: braking and rebuffering");
        }
      } else if (available < horizon_) {
        // Retain real data and the playback clock during brief input jitter.
        // Round DOWN to a control boundary; never sample an unknown tail.
        effective_horizon = (available / dt2_) * dt2_;
      }
    }
    if (tracking && !group.playing) {
      group.phase = 0;
      group.playing = true;
    }
    std::vector<TimeNs> timestamp_grid;
    if (timestampBuffered() && tracking) {
      // The configured grid already includes every control boundary. Preserve
      // its prediction samples/equalities and remove only the unavailable tail.
      for (auto offset : prediction_grid_) {
        if (offset > effective_horizon) break;
        timestamp_grid.push_back(group.phase + offset);
      }
    }
    auto& prepared=group.prepared;
    prepared.tracking=tracking;
    prepared.tracing=group.batch_mode && reference_trace_.is_open() &&
                     sequence_%config_.reference_trace_stride==0;
    prepared.grids.clear(); prepared.grids.resize(group.state.size());
    prepared.bounds.clear(); prepared.bounds.resize(group.state.size());
    prepared.result.clear(); prepared.result.resize(group.state.size());
    auto& bounds=prepared.bounds;
    for (std::size_t i = 0; i < group.state.size(); ++i) {
      auto& grid=prepared.grids[i];
      if (group.config.joint_configs[i].stopping_distance_enabled) {
        bounds[i] = group.config.joint_configs[i].position_bounds;
        grid.position_bounds = bounds[i];
      }
      auto& reference = group.reference[i];
      if (tracking && group.batch_mode) {
        auto& batch=group.batch_reference[i];
        if (!batch.advanceTo(group.phase)) return false;
        grid.time_ns=timestamp_grid;
        for (auto time:grid.time_ns) {
          ReferenceSample sample;
          if (!batch.sample(time,sample)) { grid={}; break; }
          grid.q.push_back(sample.q); grid.v.push_back(sample.v);
        }
      } else if (tracking && reference.advanceTo(group.phase) &&
          reference.endTime() - group.phase >= dt2_) {
        if (timestampBuffered()) {
          grid.time_ns = timestamp_grid;
        } else {
          grid.time_ns = AccelerationMpc::predictionTimeGrid(group.phase, reference.endTime(), dt1_, dt2_,
                                                    config_.acceleration_mpc.max_horizon_steps);
        }
        for (auto time : grid.time_ns) {
          ReferenceSample sample;
          if (!reference.sample(time, sample)) { grid = {}; break; }
          grid.q.push_back(sample.q);
          grid.v.push_back(sample.v);
        }
      }
    }
    prepared.pending=true;
    return true;
  }
  bool finishStep(Group& group) {
    auto& prepared=group.prepared;
    auto& result=prepared.result;
    const auto& bounds=prepared.bounds;
    auto& solved=prepared.solved;
    solved.resize(result.size());
    for (std::size_t i=0;i<result.size();++i) {
      if (result[i].boundary_infeasible) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000,
            "Physical joint stopping limits infeasible for %s: bounded braking, no position clipping",
            group.config.joints[i].c_str());
      }
      solved[i]=prepared.tracking && result[i].status==AccelerationMpcStatus::kSolved;
    }
    // The batch already propagates a common failure to all participating
    // axes. A rejected axis brakes without discarding healthy sibling plans.
    for (std::size_t i = 0; i < result.size(); ++i) {
      if (!solved[i]) {
        auto start = group.state[i]; start.time_ns = group.phase;
        result[i] = group.solver[i].brake(start, bounds[i]);
      }
      if ((result[i].status != AccelerationMpcStatus::kSolved &&
           result[i].status != AccelerationMpcStatus::kBraking) ||
          !std::isfinite(result[i].next.q) || !std::isfinite(result[i].next.v) ||
          !std::isfinite(result[i].acceleration)) return false;
    }
    for (std::size_t i = 0; i < result.size(); ++i) {
      if (timestampBuffered() && (solved[i] || group.batch_mode)) {
        if (group.batch_mode) {
          if (!group.batch_reference[i].freezeThrough(group.phase+dt2_)) return false;
        } else if (!group.reference[i].freezeThrough(group.phase+dt2_)) return false;
      }
      // Publish the target at the END of the upcoming dt2 interval. Its
      // feedforward acceleration is the held control over that interval,
      // never the acceleration from the following prediction block.
      group.state[i] = result[i].next;
      group.command_state[i] = result[i].next;
      group.previous_acceleration[i] = result[i].acceleration;
      if (prepared.tracing) traceReference(group.config.joints[i],group.phase,
          group.batch_reference[i].boundary(),prepared.grids[i],result[i]);
    }
    if (group.playing) group.phase += dt2_;
    // Once playback exhausted known data, close the epoch instead of replaying
    // stale references when the producer eventually returns.
    // Repeat mode extends the reference on the next tick. Do not discard its
    // slot clock, queued real targets or frozen segment at a temporary boundary.
    // Timestamped input can extend an exactly consumed endpoint BETWEEN ticks.
    // Decide whether to brake at the next tick, after those callbacks arrive.
    if (!timestampBuffered() && !repeatLast() && group.playing &&
        group.phase >= group.reference.front().endTime())
      resetReference(group);
    return true;
  }
  TrajectoryProcessor::Output blank() const {
    TrajectoryProcessor::Output output;
    output.command.header.stamp = clock_->now();
    output.command.name = names_;
    output.command.position.assign(names_.size(), kNaN);
    output.command.velocity.assign(names_.size(), kNaN);
    output.command.effort.assign(names_.size(), kNaN);
    output.acceleration.name = names_;
    output.acceleration.value.assign(names_.size(), kNaN);
    return output;
  }
  TrajectoryConfig config_;
  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Logger logger_;
  TrajectoryProcessor::SteadyNow now_;
  TimeNs dt1_{0}, dt2_{0}, prediction_dt_{0}, horizon_{0}, body_receipt_{0};
  std::vector<TimeNs> prediction_grid_;
  TimeNs frame_begin_{0};
  std::uint64_t epoch_{0}, sequence_{0};
  bool active_{false}, has_body_{false};
  std::optional<TimeNs> next_tick_;
  std::vector<std::string> names_;
  std::vector<Group> groups_;
  BatchAccelerationMpc batch_solver_;
  std::vector<BatchAccelerationMpc::Request> solve_requests_;
  std::vector<AccelerationMpcResult> solve_results_;
  std::vector<TrajectoryProcessor::SolveFailure> solve_failures_;
  std::optional<TimeNs> batch_origin_;
  TimeNs batch_last_stamp_{0};
  std::unordered_set<std::string> batch_selected_;
  std::unordered_map<std::string, double> measured_;
  std::mutex mutex_;
};

TrajectoryProcessor::TrajectoryProcessor(force_control::TrajectoryConfig config,
    rclcpp::Clock::SharedPtr clock, rclcpp::Logger logger, SteadyNow now)
    : impl_(std::make_unique<Impl>(std::move(config),std::move(clock),logger,std::move(now))) {}
TrajectoryProcessor::~TrajectoryProcessor() = default;
void TrajectoryProcessor::submit(Input input) {
  std::visit([this](auto&& message) { impl_->submit(message); },input);
}
void TrajectoryProcessor::setActive(bool active) { impl_->setActive(active); }
TrajectoryProcessor::Output TrajectoryProcessor::process() { return impl_->process(); }

bool TrajectoryProcessor::submitBatch(const trajectory_msgs::msg::JointTrajectory& message,
    const std::function<bool()>& admit_other) { return impl_->submitBatch(message,admit_other); }

std::optional<double> TrajectoryProcessor::batchTimePastEndSec() { return impl_->batchTimePastEndSec(); }

void TrajectoryProcessor::requestBatchStop() { impl_->requestBatchStop(); }
bool TrajectoryProcessor::batchStopComplete() { return impl_->batchStopComplete(); }

std::vector<TrajectoryProcessor::SolveFailure> TrajectoryProcessor::solveFailures() const {
  return impl_->solveFailures();
}
