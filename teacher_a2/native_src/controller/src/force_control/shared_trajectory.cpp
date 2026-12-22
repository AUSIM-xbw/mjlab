#include "force_control/shared_trajectory.hpp"
#include <chrono>
#include "force_control/trajectory_batch_adapter.h"
#include <osqp.h>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <iomanip>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace force_control {
namespace {
TimeNs ns(double s) {
  if (!std::isfinite(s) || std::abs(s)>1e8) throw std::invalid_argument("invalid time seconds");
  return static_cast<TimeNs>(std::llround(s*1e9));
}
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
}

// One synchronous batch at a time. The caller executes lane zero while the
// other lanes each write distinct Joint and JointStep elements.
class SharedTrajectory::JointWorkers {
 public:
  JointWorkers(SharedTrajectory& trajectory, std::size_t lanes)
      : trajectory_(trajectory), lanes_(lanes) {
    threads_.reserve(lanes_ - 1);
    try {
      for (std::size_t lane = 1; lane < lanes_; ++lane)
        threads_.emplace_back(&JointWorkers::work, this, lane);
    } catch (...) {
      stop();
      throw;
    }
  }

  ~JointWorkers() { stop(); }

  void run(TimeNs absolute_now, TimeNs now) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      absolute_now_ = absolute_now;
      now_ = now;
      remaining_ = threads_.size();
      failure_ = nullptr;
      ++batch_;
    }
    work_ready_.notify_all();
    const auto caller_failure = runLane(0, absolute_now, now);
    std::unique_lock<std::mutex> lock(mutex_);
    batch_done_.wait(lock, [this] { return remaining_ == 0; });
    if (caller_failure) std::rethrow_exception(caller_failure);
    if (failure_) std::rethrow_exception(failure_);
  }

 private:
  std::exception_ptr runLane(std::size_t lane, TimeNs absolute_now, TimeNs now) noexcept {
    try {
      trajectory_.stepJointLane(lane, lanes_, absolute_now, now);
      return nullptr;
    } catch (...) {
      return std::current_exception();
    }
  }

  void work(std::size_t lane) {
    std::uint64_t last_batch = 0;
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
      work_ready_.wait(lock, [this, &last_batch] { return stopping_ || batch_ != last_batch; });
      if (stopping_) return;
      last_batch = batch_;
      const auto absolute_now = absolute_now_;
      const auto now = now_;
      lock.unlock();
      const auto failure = runLane(lane, absolute_now, now);
      lock.lock();
      if (failure && !failure_) failure_ = failure;
      if (--remaining_ == 0) batch_done_.notify_one();
    }
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    work_ready_.notify_all();
    for (auto& thread : threads_) thread.join();
  }

  SharedTrajectory& trajectory_;
  const std::size_t lanes_;
  std::mutex mutex_;
  std::condition_variable work_ready_, batch_done_;
  std::vector<std::thread> threads_;
  std::uint64_t batch_{0};
  std::size_t remaining_{0};
  TimeNs absolute_now_{0}, now_{0};
  bool stopping_{false};
  std::exception_ptr failure_;
};

SharedTrajectory::SharedTrajectory(TrajectoryConfig config, double delay, std::size_t parallelism)
    : config_(std::move(config)), dt_(ns(config_.control_period_sec)),
      horizon_(ns(config_.prediction_horizon_sec.value_or(3*config_.input_period_sec))),
      delay_(ns(delay)), threshold_(ns(config_.connect_time_theshold)) {
  if (parallelism < 1 || parallelism > 4)
    throw std::invalid_argument("shared trajectory parallelism must be in [1, 4]");
#if defined(OSQP_ENABLE_INTERRUPT) || !defined(OSQP_ENABLE_PROFILING)
  if (parallelism > 1)
    throw std::invalid_argument("parallel shared trajectory requires OSQP built with "
                                "OSQP_ENABLE_INTERRUPT=OFF and OSQP_ENABLE_PROFILING=ON");
#endif
  feedback_.setTimeout(config_.body_state_timeout_sec);
  configureTiming(delay);
  for (const auto& group:config_.active_groups) {
    if (!std::isfinite(group.target_timeout_sec) || group.target_timeout_sec<=0 ||
        (group.type==GroupType::kAccelerationLimited && group.joint_configs.size()!=group.joints.size()))
      throw std::invalid_argument("invalid shared trajectory group");
    for (std::size_t i=0;i<group.joints.size();++i) {
      if (!owned_.insert(group.joints[i]).second) throw std::invalid_argument("duplicate shared joint");
      auto tuning=config_.acceleration_mpc; tuning.dt2_ns=dt_;
      std::optional<PositionBounds> bounds;
      if (group.type==GroupType::kAccelerationLimited) {
        const auto& joint=group.joint_configs[i];
        tuning=joint.solverConfig(tuning);
        if (joint.stopping_distance_enabled) bounds=joint.position_bounds;
        if (joint.stopping_distance_enabled && (!bounds || !std::isfinite(bounds->lower) ||
            !std::isfinite(bounds->upper) || bounds->lower>=bounds->upper))
          throw std::invalid_argument("missing physical stopping limits");
      } else tuning.stopping_distance_enabled=false;
      joints_.push_back({group.joints[i],group.type,ns(group.target_timeout_sec),bounds,
                        std::make_shared<AccelerationMpc>(tuning),BatchTrajectory(config_.batch_max_points,
                          group.type!=GroupType::kAccelerationLimited ? BatchTrajectory::Interpolation::Linear
                                                           : BatchTrajectory::Interpolation::Cubic),{}});
      if (group.playback_delay_sec && (!std::isfinite(*group.playback_delay_sec) || *group.playback_delay_sec<0 ||
          *group.playback_delay_sec>30))
        throw std::invalid_argument("invalid group playback delay");
      joints_.back().playback_delay=ns(group.playback_delay_sec.value_or(delay));
      joints_.back().linear=LinearPositionTrajectory(config_.batch_max_points);
      names_.push_back(group.joints[i]);
    }
  }
  if (joints_.empty() || !std::isfinite(config_.body_state_timeout_sec) || config_.body_state_timeout_sec<=0)
    throw std::invalid_argument("invalid shared feedback configuration");
  openTrace(true);
  joint_steps_.resize(joints_.size());
  if (parallelism > 1) joint_workers_ = std::make_unique<JointWorkers>(*this, parallelism);
}

SharedTrajectory::~SharedTrajectory() = default;

void SharedTrajectory::configureTiming(double delay) {
  dt_=ns(config_.control_period_sec);
  horizon_=ns(config_.prediction_horizon_sec.value_or(3*config_.input_period_sec));
  delay_=ns(delay); threshold_=ns(config_.connect_time_theshold);
  if (!std::isfinite(delay) || std::abs(delay)>30 || dt_<=0 || horizon_<dt_ ||
      threshold_<0 || config_.batch_max_points<2 || config_.batch_max_points>100000 ||
      config_.sample_time_mode!="timestamp_buffered")
    throw std::invalid_argument("shared timeline requires timestamp_buffered, valid timing/capacity and playback delay in [-30, 30] seconds");
  grid_=AccelerationMpc::predictionTimeGrid(0,horizon_,
      ns(config_.prediction_period_sec.value_or(config_.input_period_sec)),dt_,
      config_.acceleration_mpc.max_horizon_steps);
}
void SharedTrajectory::openTrace(bool truncate) {
  trace_.close(); trace_.clear();
  if (config_.reference_trace_path.empty()) return;
  if (!config_.reference_trace_max_rows || config_.reference_trace_max_rows>100000 ||
      !config_.reference_trace_stride || config_.reference_trace_stride>1000)
    throw std::invalid_argument("invalid bounded shared trace");
  if (trace_rows_>=config_.reference_trace_max_rows) return;
  trace_.open(config_.reference_trace_path,truncate ? std::ios::out : std::ios::app);
  if (trace_.tellp()==0)
    trace_ << "epoch,sequence,source,steady_ns,joint,playback_ns,frozen_ns,sample_ns,ref_q,ref_v,cmd_q,cmd_v,cmd_a,braking\n";
  trace_ << std::setprecision(17);
}

SharedTrajectory::SharedTrajectory(TrajectoryProfiles profiles, std::size_t parallelism)
    : SharedTrajectory(profiles.teleop.trajectory, profiles.teleop.playback_delay_sec, parallelism) {
  if (!profiles.independent) return;
  // Reuse the existing constructor's complete per-joint validation and solver
  // setup. Only the active execution state below ever advances or publishes.
  auto validation=profiles.model.trajectory;
  validation.reference_trace_path.clear();
  std::unique_ptr<SharedTrajectory> model;
  try {
    model=std::make_unique<SharedTrajectory>(std::move(validation),profiles.model.playback_delay_sec);
  } catch (const std::exception& error) {
    throw std::invalid_argument(std::string("trajectory_mpc.model: ")+error.what());
  }
  if (owned_!=model->owned_)
    throw std::invalid_argument("trajectory_mpc teleop/model must own the same joint set");
  const auto& trace_config=profiles.model.trajectory;
  if (!trace_config.reference_trace_path.empty() &&
      (!trace_config.reference_trace_max_rows || trace_config.reference_trace_max_rows>100000 ||
       !trace_config.reference_trace_stride || trace_config.reference_trace_stride>1000))
    throw std::invalid_argument("trajectory_mpc.model: invalid bounded shared trace");
  trace_initialized_[1]=trace_config.reference_trace_path==profiles.teleop.trajectory.reference_trace_path;
  for (const auto& joint:joints_) {
    const auto it=std::find_if(model->joints_.begin(),model->joints_.end(),
        [&](const Joint& other){return other.name==joint.name;});
    for (std::size_t mode=0;mode<2;++mode) {
      const auto& item=mode ? *it : joint;
      joint_profiles_[mode].push_back({item.type,item.timeout,item.playback_delay,item.bounds,item.solver});
    }
  }
  profiles_=std::move(profiles);
}

std::size_t SharedTrajectory::profileIndex(Source source) {
  // Tune by trajectory type; keep source identity for FSM ownership checks.
  return source==Source::Batch ? 1 : 0;
}
void SharedTrajectory::setTargetPositionBounds(const std::string& name, PositionBounds bounds) {
  if (!std::isfinite(bounds.lower) || !std::isfinite(bounds.upper) || bounds.lower > bounds.upper)
    throw std::invalid_argument("invalid target position limits for " + name);
  const auto joint = std::find_if(joints_.begin(), joints_.end(),
      [&](const Joint& item) { return item.name == name; });
  if (joint == joints_.end()) throw std::invalid_argument("unknown shared joint " + name);
  joint->target_position_bounds = bounds;
}
TimeNs SharedTrajectory::controlPeriod(Source source) const {
  if (!profiles_ || source==Source::None) return dt_;
  const auto& profile=profileIndex(source) ? profiles_->model : profiles_->teleop;
  return ns(profile.trajectory.control_period_sec);
}

void SharedTrajectory::applyProfile(std::size_t index) {
  const auto old_capacity=config_.batch_max_points;
  const auto next_absolute=playback_+delay_;
  const auto& profile=index ? profiles_->model : profiles_->teleop;
  config_=profile.trajectory;
  feedback_.setTimeout(config_.body_state_timeout_sec);
  configureTiming(profile.playback_delay_sec);
  playback_=next_absolute-delay_;
  for (std::size_t i=0;i<joints_.size();++i) {
    auto& joint=joints_[i];const auto& settings=joint_profiles_[index][i];
    const auto old_tuning=joint.solver->config();
    const bool rebase=joint.playback_delay!=settings.playback_delay ||
        joint.type!=settings.type || old_capacity!=config_.batch_max_points;
    joint.type=settings.type; joint.timeout=settings.timeout;
    joint.bounds=settings.bounds; joint.playback_delay=settings.playback_delay;
    joint.solver=settings.solver; joint.solver->reset();
    if (rebase) {
      joint.curve=BatchTrajectory(config_.batch_max_points,
          joint.type==GroupType::kAccelerationLimited ? BatchTrajectory::Interpolation::Cubic
                                                     : BatchTrajectory::Interpolation::Linear);
      joint.linear=LinearPositionTrajectory(config_.batch_max_points);
      joint.has_curve=false; joint.target_end.reset(); joint.pending.clear();
      joint.state.time_ns=next_absolute-joint.playback_delay;
    }
    joint.transition_solver.reset();
    joint.stream_braking=false;
    if (joint.seeded && joint.type==GroupType::kAccelerationLimited) {
      auto tuning=joint.solver->config();
      if (std::abs(joint.state.v)>tuning.max_velocity+1e-9 || (rebase && std::abs(joint.state.v)>1e-9)) {
        // A lower speed cap cannot be imposed instantaneously on the issued
        // state. Brake continuously with the smaller acceleration allowance;
        // retain the new curve so tracking resumes once the state is admissible.
        tuning.max_velocity=std::max({old_tuning.max_velocity,tuning.max_velocity,std::abs(joint.state.v)});
        tuning.max_acceleration=std::min(old_tuning.max_acceleration,tuning.max_acceleration);
        joint.transition_solver=std::make_shared<AccelerationMpc>(tuning);
      }
      if (joint.bounds) {
        const auto result=(joint.transition_solver ? joint.transition_solver : joint.solver)->brake(joint.state,joint.bounds);
        if (result.boundary_infeasible)
          throw std::invalid_argument("profile starting state is not stoppable: "+joint.name);
      }
    }
  }
  active_profile_=index;
}

void SharedTrajectory::invalidate() {
  policy_receipt_.reset();
  last_policy_stamp_=0;
  for (auto& joint:joints_) {
    joint.has_curve=false; joint.seeded=false; joint.pending.clear();
    joint.stream_braking=false;
    joint.solver->reset(); joint.startup_hold_position.reset();
    joint.transition_solver.reset();
    joint.target_end.reset();
    // Forget the velocity request, but retain its execution mode so recovery
    // after a clock jump produces measured q and zero v, not MPC braking.
    joint.calibration_velocity.clear();
  }
  ++epoch_; output_={}; diagnostics_.clear(); brake_frame_={}; last_stamp_=0;
}
void SharedTrajectory::setSource(Source source, TimeNs now, TimeNs absolute_now, TimeNs event_stamp) {
  if (source==source_) {
    if (source==Source::Policy && event_stamp>source_start_absolute_) {
      source_start_absolute_=event_stamp;
      policy_receipt_.reset();
      last_policy_stamp_=0;
    }
    return;
  }
  const bool disabling=source==Source::None;
  const bool switching_policy=source==Source::Policy || source_==Source::Policy;
  policy_receipt_.reset();
  last_policy_stamp_=0;
  source_start_absolute_=event_stamp;
  source_=source; ++generation_; switch_receipt_=now; last_stamp_=0; stopped_=false;
  for (auto& joint:joints_) {
    joint.pending.clear();
    joint.stream_braking=false;
    if (joint.type==GroupType::kLinearPosition && joint.seeded) {
      // Keep the issued endpoint but cancel the old source's unissued tail.
      joint.linear.seed({joint.state.time_ns,joint.state.q});
      joint.has_curve=false;
    }
    // Do not keep a velocity-only request alive after its FSM owner leaves.
    joint.calibration_velocity.clear();
    if (switching_policy && joint.type==GroupType::kAccelerationLimited) {
      joint.has_curve=false;
      joint.calibration=false; joint.target_end.reset();
      joint.transition_solver.reset();
    }
  }
  // No active source means hold the issued pose, not disable healthy joints.
  if (disabling) for (auto& joint:joints_) {
    joint.has_curve=false; joint.calibration=false;
  }
  if (!started_ && absolute_now>delay_) {
    // Establish the clock at activation so a one-shot batch arriving before the
    // first publisher tick can be admitted from already available feedback.
    playback_=absolute_now-delay_; started_=true;
    last_ros_=absolute_now; last_steady_=now;
  }
}
void SharedTrajectory::observe(const transport::JointState& msg, TimeNs now) {
  // Detect a gap even when recovery arrives before the next process() call.
  clearInvalidFeedback(now);
  feedback_.observe(msg,now);
}
bool SharedTrajectory::feedbackValid(const Joint& joint, TimeNs now) const {
  return feedback_.healthy(joint.name,now);
}
void SharedTrajectory::clearInvalidFeedback(TimeNs now) {
  for (auto& joint:joints_) if (!feedbackValid(joint,now)) {
    if (source_==Source::Policy && joint.type==GroupType::kAccelerationLimited)
      policy_receipt_.reset();
    joint.selected=false; joint.seeded=false; joint.has_curve=false;
    joint.stream_braking=false;
    joint.awaiting_first_target=true; joint.startup_hold_position.reset();
    joint.target_end.reset();
    joint.state={0,nan,nan}; joint.acceleration=nan;
    joint.pending.clear(); joint.calibration=false; joint.calibration_velocity.clear();
    joint.transition_solver.reset();
    joint.solver->reset();
  }
}
void SharedTrajectory::stop() {
  stopped_=true;
  policy_receipt_.reset();
  for (auto& joint:joints_) {
    joint.has_curve=false; joint.pending.clear(); joint.calibration_velocity.clear();
    joint.stream_braking=false;
  }
}
void SharedTrajectory::reset() {
  independent_execution_=false;
  invalidate();
  for (auto& joint:joints_) {
    joint.selected=false; joint.awaiting_first_target=true;
    joint.calibration=false; joint.state={0,nan,nan}; joint.acceleration=nan;
  }
  source_=Source::None; stopped_=false; started_=false;
  source_start_absolute_=0;
}
bool SharedTrajectory::submit(const transport::JointTrajectory& input,
                              Source source, TimeNs now, std::string& error) {
  const auto index=profileIndex(source);
  if (!profiles_ || index==active_profile_ || source!=source_ || source==Source::None || stopped_)
    return submitActive(input,source,now,error);
  // A profile and its first target are one admission transaction. Invalid or
  // wholly disabled input must not retime the running execution state.
  auto message=input;
  if (source!=Source::Batch) {
    if (message.points.size()!=1) { error="IK_requires_one_point"; return false; }
    message.points.front().time_from_start.sec=message.header.stamp.sec;
    message.points.front().time_from_start.nanosec=message.header.stamp.nanosec;
  }
  TimedTrajectoryBatch decoded;
  const auto& profile=index ? profiles_->model : profiles_->teleop;
  if (!decodeTrajectoryBatch(message,profile.trajectory.batch_max_points,decoded,error,&names_,true)) {
    if (error!="no_controlled_joints") return false;
    return submitActive(input,source,now,error);
  }
  const auto healthy=[&](const std::string& name){return feedback_.healthy(name,now);};
  if (!std::any_of(decoded.names.begin(),decoded.names.end(),healthy) &&
      !std::any_of(decoded.calibration_names.begin(),decoded.calibration_names.end(),healthy))
    return submitActive(input,source,now,error);
  clearInvalidFeedback(now);
  return admitWithProfile(index, [&] { return submitActive(input,source,now,error); }, error);
}

bool SharedTrajectory::admitWithProfile(std::size_t index, const std::function<bool()>& admit,
                                        std::string& error) {
  const auto saved_index=active_profile_;
  const auto saved_playback=playback_;
  auto saved_joints=joints_;
  try {
    applyProfile(index);
    if (admit()) {
      profile_trace_rows_[saved_index]=trace_rows_;
      trace_rows_=profile_trace_rows_[index];openTrace(!trace_initialized_[index]);
      trace_initialized_[index]=true;
      return true;
    }
  } catch (const std::exception& exception) {
    error=std::string(index ? "trajectory_mpc.model: " : "trajectory_mpc.teleop: ")+exception.what();
  }
  active_profile_=saved_index;
  config_=(saved_index ? profiles_->model : profiles_->teleop).trajectory;
  configureTiming((saved_index ? profiles_->model : profiles_->teleop).playback_delay_sec);
  playback_=saved_playback;joints_=std::move(saved_joints);
  return false;
}
bool SharedTrajectory::submitActive(const transport::JointTrajectory& input,
                                    Source source, TimeNs now, std::string& error) {
  if (source!=source_ || source==Source::None || stopped_) { error="inactive_source"; return false; }
  auto message=input;
  const bool streaming=source!=Source::Batch;
  if (streaming) {
    if (message.points.size()!=1) { error="IK_requires_one_point"; return false; }
    message.points[0].time_from_start.sec=message.header.stamp.sec;
    message.points[0].time_from_start.nanosec=message.header.stamp.nanosec;
  }
  TimedTrajectoryBatch batch;
  if (!decodeTrajectoryBatch(message,config_.batch_max_points,batch,error,&names_,true)) {
    if (error!="no_controlled_joints" || batch.uncontrolled_names.empty()) return false;
  }
  if (batch.stamp_ns<source_start_absolute_) { error="packet_predates_source_switch"; return false; }
  if (last_stamp_ && (batch.stamp_ns<last_stamp_ || (streaming && batch.stamp_ns==last_stamp_))) { error="duplicate_or_old_source_stamp"; return false; }
  if (!started_) { error="waiting_for_execution_clock"; return false; }
  std::unordered_map<std::string,std::size_t> indices;
  for (std::size_t i=0;i<batch.names.size();++i) indices[batch.names[i]]=i;
  std::unordered_map<std::string,std::size_t> calibration_indices;
  for (std::size_t i=0;i<batch.calibration_names.size();++i) {
    const auto& name=batch.calibration_names[i];
    calibration_indices[name]=i;
  }
  if (source==Source::Policy) {
    for (const auto& joint:joints_) if (joint.type==GroupType::kAccelerationLimited) {
      indices.erase(joint.name);
      calibration_indices.erase(joint.name);
    }
  }
  clearInvalidFeedback(now);
  struct Update {
    std::size_t joint{0}; BatchTrajectory curve; std::vector<PositionKnot> pending; bool connected{false};
    std::optional<LinearPositionTrajectory> linear;
  };
  std::vector<Update> updates;
  bool waiting=false;
  for (std::size_t i=0;i<joints_.size();++i) {
    auto& joint=joints_[i];
    const auto index=indices.find(joint.name);
    if (index==indices.end()) continue;
    if (!feedbackValid(joint,now)) continue; // A failed group cannot veto healthy groups.
    const bool linear=joint.type==GroupType::kLinearPosition;
    const TimeNs joint_time=linear ? last_ros_+(now-last_steady_)-joint.playback_delay
                                   : playback_+delay_-joint.playback_delay;
    if (!joint.seeded || joint.calibration) {
      const auto& measured=feedback_.samples().at(joint.name);
      joint.state={joint_time,measured.position,0};
      joint.acceleration=0;
      joint.solver->reset(); joint.seeded=true;
    }
    std::vector<PositionKnot> knots=streaming && !linear?joint.pending:std::vector<PositionKnot>{};
    for (std::size_t k = 0; k < batch.times.size(); ++k) {
      double position = batch.positions[k][index->second];
      if (joint.target_position_bounds) {
        const auto& bounds = *joint.target_position_bounds;
        position = std::clamp(position, bounds.lower, bounds.upper);
      }
      knots.push_back({batch.times[k], position});
    }
    if (linear) {
      auto timeline=joint.linear;
      if (!joint.has_curve && !timeline.seed({joint.state.time_ns,joint.state.q})) {
        error="invalid_linear_anchor joint="+joint.name; return false;
      }
      if (!timeline.replace(knots)) { error="invalid_linear_position joint="+joint.name; return false; }
      updates.push_back({i,joint.curve,{},true,std::move(timeline)});
      continue;
    }
    // Keep one earlier node for the streaming endpoint's secant, never invent a zero-v end.
    while (knots.size()>2 && knots[1].time_ns<=joint_time) knots.erase(knots.begin());
    if (knots.size()>config_.batch_max_points) { error="shared_input_capacity"; return false; }
    auto curve=joint.curve;
    if (!joint.has_curve || joint.calibration) {
      // A braking q/v belongs to its already issued endpoint. Relabeling it at
      // the window start would move the connection anchor backwards in time.
      const auto anchor_time=streaming && joint.stream_braking &&
          now-joint.receipt<=joint.timeout ? joint.state.time_ns : joint_time;
      curve.seed({anchor_time,joint.state.q},joint.state.v);
    }
    // Position-only linear interpolation needs only the frozen anchor and one
    // new point. Cubic streaming still needs slope history from two IK points.
    if (streaming && knots.size()<2 && joint.type!=GroupType::kPassthrough) {
      waiting=true;
      updates.push_back({i,std::move(curve),std::move(knots),false});
      continue;
    }
    // Grippers always hold the final position, including single-point IK input.
    auto result=curve.replaceFuture(knots,threshold_,
        !streaming || joint.type==GroupType::kPassthrough);
    if (!result.accepted) {
      // Valid streaming input may need a later timestamp. Retain its slope
      // history, but do not refresh the executed-reference watchdog.
      if (streaming) { waiting=true; updates.push_back({i,joint.curve,std::move(knots),false}); continue; }
      error="no_connectable_future joint="+joint.name;
      return false;
    }
    updates.push_back({i,std::move(curve),streaming?std::move(knots):std::vector<PositionKnot>{},true});
  }
  // Stage all changes before committing. Partial NaN columns never poison other joints.
  for (auto& update:updates) {
    auto& joint=joints_[update.joint];
    joint.calibration=false; joint.calibration_velocity.clear();
    joint.pending=std::move(update.pending);
    if (!update.connected) continue;
    joint.stream_braking=false;
    joint.curve=std::move(update.curve); joint.has_curve=true;
    if (update.linear) joint.linear=std::move(*update.linear);
    joint.target_end=update.linear?joint.linear.endTime():joint.curve.endTime();
    joint.awaiting_first_target=false; joint.startup_hold_position.reset();
    joint.selected=true; joint.streaming=streaming; joint.curve_source=source;
    joint.receipt=now; joint.generation=generation_;
  }
  for (auto& joint:joints_) {
    const auto it=calibration_indices.find(joint.name);
    if (it==calibration_indices.end() || !feedbackValid(joint,now)) continue;
    joint.calibration_velocity.clear();
    for (std::size_t k=0;k<batch.times.size();++k)
      joint.calibration_velocity.push_back({batch.times[k],batch.calibration_velocities[k][it->second]});
    joint.calibration=true; joint.has_curve=false; joint.pending.clear();
    joint.stream_braking=false;
    joint.solver->reset(); joint.selected=true; joint.seeded=true;
    joint.awaiting_first_target=false; joint.startup_hold_position.reset();
    joint.streaming=streaming; joint.curve_source=source;
    joint.receipt=now; joint.generation=generation_;
  }
  // Omitted/NaN position columns retain their valid window or last issued pose.
  last_stamp_=batch.stamp_ns;
  error=waiting?"buffering_stream_connection":"";
  return true;
}

bool SharedTrajectory::submitAcceleration(const TrajectoryOutput::Acceleration& input,
    TimeNs stamp, TimeNs absolute_now, TimeNs now, std::string& error) {
  if (source_!=Source::Policy || stopped_) { error="inactive_policy_source"; return false; }
  if (stamp<=0 || stamp<source_start_absolute_ || stamp<=last_policy_stamp_ || stamp>absolute_now) {
    error="invalid_policy_stamp"; return false;
  }
  if (!started_ || input.name.empty() || input.name.size()!=input.value.size()) {
    error="invalid_policy_frame"; return false;
  }
  std::unordered_map<std::string,double> values;
  values.reserve(input.name.size());
  for (std::size_t i=0;i<input.name.size();++i) {
    if (!std::isfinite(input.value[i]) || !values.emplace(input.name[i],input.value[i]).second) {
      error="invalid_policy_acceleration"; return false;
    }
  }
  std::size_t expected=0;
  for (std::size_t i=0;i<joints_.size();++i) {
    const auto& joint=joints_[i];
    const auto type=profiles_ ? joint_profiles_[0][i].type : joint.type;
    if (type!=GroupType::kAccelerationLimited) continue;
    ++expected;
    const auto timeout=profiles_ ? joint_profiles_[0][i].timeout : joint.timeout;
    if (!values.count(joint.name) || absolute_now-stamp>timeout || !feedbackValid(joint,now)) {
      error="missing_policy_joint_or_stale_input"; return false;
    }
  }
  if (expected!=values.size()) { error="unknown_policy_joint"; return false; }
  if (profiles_ && active_profile_!=0 && !admitWithProfile(0, [] { return true; }, error))
    return false;
  for (auto& joint:joints_) if (joint.type==GroupType::kAccelerationLimited)
    joint.policy_acceleration=values.at(joint.name);
  last_policy_stamp_=stamp;
  policy_receipt_=now;
  error.clear();
  return true;
}

void SharedTrajectory::stepJointLane(
    std::size_t lane, std::size_t lanes, TimeNs absolute_now, TimeNs now) {
  for (std::size_t i = lane; i < joints_.size(); i += lanes)
    stepJoint(joints_[i], absolute_now, now, joint_steps_[i]);
}

void SharedTrajectory::stepJoint(
    Joint& joint, TimeNs absolute_now, TimeNs now, JointStep& step) const {
  step.brake.reset();
  step.pending_solve=false;
  step.braking=true;
  step.brake_called=step.solve_attempted=step.stream_shortage_braking=false;
  step.brake_diagnostic={};
  step.result={};
  step.acceleration_status=AccelerationStatus::Invalid;
  step.integration_period_ns=0;
  const bool linear=joint.type==GroupType::kLinearPosition;
  // Each group samples the same real clock, offset by its configured delay.
  const TimeNs joint_time=linear ? absolute_now-joint.playback_delay
                                 : playback_+delay_-joint.playback_delay;
  step.time=joint_time;
  const auto measured=feedback_.samples().find(joint.name);
  const bool valid=feedbackValid(joint,now);
  const bool mpc=joint.type==GroupType::kAccelerationLimited;
  const bool policy_joint=source_==Source::Policy && mpc;
  const bool policy_tracking=step.policy_tracking=valid && policy_joint && !stopped_ && policy_receipt_ &&
      now-*policy_receipt_<=joint.timeout;
  if (policy_tracking) {
    joint.awaiting_first_target=false;
    joint.selected=true;
  }
  const bool startup_hold=valid && joint.awaiting_first_target && !stopped_;
  if (!valid) {
    joint.seeded=false; joint.has_curve=false; joint.pending.clear();
    joint.calibration_velocity.clear();
    joint.startup_hold_position.reset();
  } else if (startup_hold) {
    // Capture once, not on every feedback update: a disturbed arm must return
    // to this pose rather than following its own measured drift.
    if (!joint.startup_hold_position) joint.startup_hold_position=measured->second.position;
    if (!joint.seeded) joint.solver->reset();
    if (!independent_execution_ || !mpc || !joint.seeded) {
      joint.state={joint_time,*joint.startup_hold_position,0}; joint.acceleration=0;
    }
    joint.seeded=true; joint.selected=true; joint.streaming=false;
    joint.generation=generation_;
    if (!joint.has_curve) {
      joint.has_curve=linear ? joint.linear.seed({joint_time,joint.state.q}) :
          joint.curve.initialize({{joint_time,joint.state.q},{joint_time+dt_,joint.state.q}});
    }
  } else if (!joint.seeded || !joint.selected) {
    joint.state={joint_time,measured->second.position,0}; joint.acceleration=0;
    joint.solver->reset(); joint.seeded=true;
  }
  if (!joint.selected) return;
  const TimeNs endpoint=joint_time+dt_;
  // q/v belong to the last issued endpoint, not to a relabeled nominal tick.
  // Preserve that state and vary only the first control block's duration.
  if (!mpc) joint.state.time_ns=joint_time;
  const bool committed_ahead=step.committed_ahead=mpc && joint.seeded && endpoint<=joint.state.time_ns;
  const TimeNs first_period=step.first_period=committed_ahead ? dt_ : endpoint-joint.state.time_ns;
  auto& reference=step.reference;
  reference.time_ns.clear();
  reference.q.clear();
  reference.v.clear();
  reference.position_bounds=joint.bounds;
  reference.first_control_period_ns=mpc ? std::optional<TimeNs>(first_period) : std::nullopt;
  const bool passthrough=joint.type==GroupType::kPassthrough;
  bool tracking=!policy_joint && joint.seeded && joint.has_curve && !stopped_ && !joint.calibration;
  if (!passthrough && !linear && joint.target_end && joint_time>=*joint.target_end)
    tracking=false;
  // Position-only grippers consume all accepted points and hold the endpoint;
  // the arm preview watchdog must not cut their trajectory short.
  if (!passthrough && !linear && ((joint.generation!=generation_ && now-switch_receipt_>joint.timeout) ||
      (joint.streaming && now-joint.receipt>joint.timeout))) tracking=false;
  TimeNs available=horizon_;
  if (tracking && !linear && joint.streaming) available=std::min(horizon_,joint.curve.endTime()-joint_time);
  if (!passthrough && !linear && !committed_ahead && tracking && available>=dt_) {
    const auto effective=available>=horizon_?horizon_:(available/dt_)*dt_;
    // The fixed initial state may precede (late tick) or slightly follow
    // (early tick) the real-time window start. Never rewrite its frozen time.
    std::vector<TimeNs> samples{joint.state.time_ns};
    for (auto offset:grid_) {
      if (offset>effective) break;
      if (offset>0 && joint_time+offset>samples.back()) samples.push_back(joint_time+offset);
    }
    for (auto time:samples) {
      ReferenceSample sample;
      if (!joint.curve.sample(time,sample)) { reference.time_ns.clear(); break; }
      reference.time_ns.push_back(time);
      reference.q.push_back(sample.q); reference.v.push_back(sample.v);
    }
  }
  auto& brake_called=step.brake_called;
  auto& solve_attempted=step.solve_attempted;
  auto& stream_shortage_braking=step.stream_shortage_braking;
  auto& brake_diagnostic=step.brake_diagnostic;
  if (joint.seeded) {
    step.acceleration_start=joint.state;
    step.previous_acceleration=joint.acceleration;
    brake_diagnostic.before=joint.state;
    brake_diagnostic.previous_acceleration=joint.acceleration;
    auto& result=step.result;
    const bool profile_braking=step.profile_braking=joint.transition_solver && !startup_hold && !joint.calibration &&
        (std::abs(joint.state.v)>joint.solver->config().max_velocity+1e-9 ||
         (reference.time_ns.size()<2 && std::abs(joint.state.v)>1e-9));
    if (committed_ahead) {
      result.status=AccelerationMpcStatus::kSolved;
      result.next=joint.state; result.acceleration=joint.acceleration;
    } else if (startup_hold) {
      // Publish an ordinary finite q/v/a frame so computed torque (including
      // gravity compensation) runs through the same postprocessor as tracking.
      result.status=AccelerationMpcStatus::kSolved;
      result.next={joint_time+dt_,*joint.startup_hold_position,0};
      result.acceleration=0;
    } else if (profile_braking) {
      brake_called=true;
      brake_diagnostic.reason=BrakeReason::kProfileTransition;
      brake_diagnostic.trigger_steady_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
      result=joint.transition_solver->brake(joint.state,joint.bounds,first_period);
    } else if (joint.calibration) {
      // Position follows fresh feedback every tick, never integrates the
      // requested speed. The force processor receives this exact q/v/a frame.
      double target_velocity=0;
      const auto& plan=joint.calibration_velocity;
      if (!stopped_ && joint.generation==generation_ && !plan.empty() &&
          (!joint.streaming || now-joint.receipt<=joint.timeout) &&
          absolute_now<=plan.back().time_ns+joint.timeout) {
        const auto next=std::upper_bound(plan.begin(),plan.end(),absolute_now,
            [](TimeNs time,const PositionKnot& knot){return time<knot.time_ns;});
        if (next!=plan.begin()) target_velocity=std::prev(next)->q;
      }
      result.status=AccelerationMpcStatus::kSolved;
      result.next={joint_time+dt_,measured->second.position,target_velocity};
      result.acceleration=0;
    } else if (linear) {
      result.status=AccelerationMpcStatus::kSolved;
      result.next={joint_time+dt_,joint.state.q,0};
      result.acceleration=0;
      if (tracking) {
        for (auto time:{joint_time,joint_time+dt_}) {
          ReferenceSample sample;
          if (!joint.linear.sample(time,sample)) continue;
          reference.time_ns.push_back(time);
          reference.q.push_back(sample.q); reference.v.push_back(0);
          if (time==joint_time+dt_) result.next.q=sample.q;
        }
      }
    } else if (passthrough) {
      // No MPC window, slope target or braking: sample at the next control
      // tick, clamping beyond the last knot to its position. With no curve,
      // retain the last issued command (e.g. after an explicit stop).
      result.status=AccelerationMpcStatus::kSolved;
      result.next={joint_time+dt_,joint.state.q,0};
      result.acceleration=0;
      if (tracking) {
        for (auto time:{joint_time,joint_time+dt_}) {
          ReferenceSample sample;
          if (!joint.curve.sample(time,sample)) break;
          reference.time_ns.push_back(time);
          reference.q.push_back(sample.q); reference.v.push_back(0);
          if (time==joint_time+dt_) result.next.q=sample.q;
        }
      }
    } else if (policy_tracking) {
      result=joint.solver->applyAcceleration(
          joint.state,joint.policy_acceleration,joint.bounds,first_period);
    } else if (reference.time_ns.size()>=2) {
      solve_attempted=true;
#if defined(FORCE_CONTROL_STANDALONE) || defined(MZ2603_VALIDATE_ROS_TRANSPORT)
      if (diagnostic_grids_) {
        const auto it=diagnostic_grids_->find(joint.name);
        if (it!=diagnostic_grids_->end()) {
          const auto& grid=it->second;
          const auto from=std::lower_bound(grid.time_ns.begin(),grid.time_ns.end(),reference.time_ns.front());
          const auto offset=static_cast<std::size_t>(from-grid.time_ns.begin());
          const auto size=reference.time_ns.size();
          if (size<=grid.time_ns.size()-offset &&
              std::equal(reference.time_ns.begin(),reference.time_ns.end(),from)) {
            std::copy_n(grid.q.begin()+offset,size,reference.q.begin());
            std::copy_n(grid.v.begin()+offset,size,reference.v.begin());
          }
        }
      }
#endif
      step.pending_solve=true;
      return; // The frame owner solves every prepared axis in one block QP.
    } else if (!stopped_ && joint.state.v!=0.0 &&
               (policy_joint || (joint.streaming && joint.generation==generation_ &&
                                 now-joint.receipt<=joint.timeout))) {
      // A temporary streaming gap must not reset the issued velocity. Keep
      // braking from the last q/v/time until a connectable target arrives.
      // The existing receipt watchdog still owns the hard timeout below.
      if (!joint.stream_braking) joint.solver->reset();
      joint.stream_braking=true;
      stream_shortage_braking=true;
      brake_called=true;
      brake_diagnostic.reason=BrakeReason::kStreamReferenceShortage;
      brake_diagnostic.trigger_steady_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
      result=joint.solver->brake(joint.state,joint.bounds,first_period);
      joint.has_curve=false;
    } else if (!stopped_) {
      // Preserve hard-timeout, batch exhaustion and zero-speed hold behavior.
      result.status=AccelerationMpcStatus::kSolved;
      result.next={joint_time+dt_,joint.state.q,0};
      result.acceleration=0;
      joint.has_curve=false;
      joint.stream_braking=false;
    }
    finishJoint(joint,step);
  }
}

void SharedTrajectory::finishJoint(Joint& joint, JointStep& step) const {
  const auto joint_time=step.time, first_period=step.first_period;
  const bool linear=joint.type==GroupType::kLinearPosition;
  const auto committed_ahead=step.committed_ahead, profile_braking=step.profile_braking;
  const auto stream_shortage_braking=step.stream_shortage_braking;
  const auto solve_attempted=step.solve_attempted;
  auto& brake_called=step.brake_called;
  auto& brake_diagnostic=step.brake_diagnostic;
  auto& reference=step.reference;
  auto& result=step.result;
  const bool braking=result.status!=AccelerationMpcStatus::kSolved;
  if (braking && !profile_braking && !stream_shortage_braking) {
    // Preserve the failed solve before the unchanged braking fallback
    // replaces it. Explicit stop has no preceding solve and is separate.
    brake_called=true;
    brake_diagnostic.reason=stopped_ ? BrakeReason::kExplicitStop
                                     : BrakeReason::kSolverFailure;
    brake_diagnostic.solve_attempted=solve_attempted;
    brake_diagnostic.solve_status=result.status;
    brake_diagnostic.solver=result.diagnostics;
    // Read the real trigger clock only on failure, after the original
    // solve timing is captured. Frame entry is earlier for later axes.
    brake_diagnostic.trigger_steady_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    result=joint.solver->brake(joint.state,joint.bounds,first_period);
    joint.has_curve=false; // next splice anchors the continuing command state
  } else if (!committed_ahead && joint.has_curve && linear) {
    if (!joint.linear.commit(joint_time+dt_)) joint.has_curve=false;
  } else if (!committed_ahead && joint.has_curve) {
    joint.curve.freezeThrough(joint_time+dt_);
    joint.curve.advanceTo(joint_time+dt_);
  }
  if (!profile_braking) joint.transition_solver.reset();
  if (std::isfinite(result.next.q) && std::isfinite(result.next.v) && std::isfinite(result.acceleration) &&
      (result.status==AccelerationMpcStatus::kSolved || result.status==AccelerationMpcStatus::kBraking)) {
    if (brake_called) step.acceleration_status=AccelerationStatus::Braking;
    else if (committed_ahead) step.acceleration_status=AccelerationStatus::Reused;
    else if (solve_attempted || step.policy_tracking) step.acceleration_status=AccelerationStatus::Tracking;
    else step.acceleration_status=AccelerationStatus::Hold;
    if (step.acceleration_status==AccelerationStatus::Tracking ||
        step.acceleration_status==AccelerationStatus::Braking)
      step.integration_period_ns=result.next.time_ns-joint.state.time_ns;
    joint.state=result.next; joint.acceleration=result.acceleration;
  } else { joint.seeded=false; joint.has_curve=false; }
  if (brake_called) {
    // These are actual command-path calls, not the profile feasibility
    // probe or the legacy diagnostic's default braking=true on invalid data.
    brake_diagnostic.joint=joint.name;
    brake_diagnostic.brake_status=result.status;
    brake_diagnostic.brake_failure_reason=result.diagnostics.failure_reason;
    brake_diagnostic.after=result.next;
    brake_diagnostic.acceleration=result.acceleration;
    brake_diagnostic.first_period_ns=first_period;
    brake_diagnostic.reference_points=reference.time_ns.size();
    if (!reference.time_ns.empty()) {
      brake_diagnostic.reference_begin_ns=reference.time_ns.front();
      brake_diagnostic.reference_end_ns=reference.time_ns.back();
    }
    brake_diagnostic.command_valid=joint.seeded;
    step.brake=std::move(brake_diagnostic);
  }
  step.braking=braking;
}

// Advance the original per-joint command path, then retain scalar evidence for
// actual brake calls. Evidence never changes solver admission or control state;
// the publisher consumes it once per epoch/sequence and logs after unlocking.
#if defined(FORCE_CONTROL_STANDALONE) || defined(MZ2603_VALIDATE_ROS_TRANSPORT)
TrajectoryOutput SharedTrajectory::processDiagnostic(TimeNs absolute_now,
    TimeNs steady_now, const DiagnosticGrids& grids) {
  struct Clear {
    const DiagnosticGrids*& slot;
    ~Clear() { slot=nullptr; }
  } clear{diagnostic_grids_};
  diagnostic_grids_=&grids;
  return process(absolute_now,steady_now);
}
#endif

TrajectoryOutput SharedTrajectory::process(TimeNs absolute_now, TimeNs now) {
  if (!started_) {
    if (absolute_now<=delay_) return {};
    playback_=absolute_now-delay_; started_=true;
    last_ros_=absolute_now; last_steady_=now;
  }
  const bool clock_jump=std::abs((absolute_now-last_ros_)-(now-last_steady_))>ns(config_.body_state_timeout_sec);
  if (clock_jump) {
    invalidate();
  } else if (output_.reference.sequence &&
             now-output_.reference.begin_ns<=
                 (output_.reference.end_ns-output_.reference.begin_ns)/2) {
    // Coalesce duplicate callbacks within half the issued period, including
    // source changes. Allow ordinary early/late publication jitter to advance
    // by its actual duration rather than waiting on a drifting nominal grid.
    return output_;
  }
  // Publication owns the nominal cadence. Reference time must never accumulate
  // its scheduling error: every accepted tick is anchored to the real clock.
  playback_=absolute_now-delay_;
  last_ros_=absolute_now; last_steady_=now;
  output_={}; diagnostics_.clear(); ++sequence_;
  brake_frame_.context={epoch_,sequence_,absolute_now,now,profileName(),
                        static_cast<int>(source_)};
  brake_frame_.joints.clear();
  clearInvalidFeedback(now);
  if (joint_workers_) joint_workers_->run(absolute_now, now);
  else stepJointLane(0, 1, absolute_now, now);
  solve_requests_.clear(); solve_indices_.clear();
  for (std::size_t i=0;i<joints_.size();++i) if (joint_steps_[i].pending_solve) {
    auto& joint=joints_[i];
    solve_indices_.push_back(i);
    solve_requests_.push_back({joint.solver.get(),joint.state,&joint_steps_[i].reference,joint.acceleration});
  }
  batch_solver_.solve(solve_requests_,solve_results_);
  for (std::size_t i=0;i<solve_indices_.size();++i) {
    auto index=solve_indices_[i];
    joint_steps_[index].result=std::move(solve_results_[i]);
    finishJoint(joints_[index],joint_steps_[index]);
  }

  for (std::size_t i = 0; i < joints_.size(); ++i) {
    const auto& joint=joints_[i];
    if (!joint.selected) continue;
    auto& step=joint_steps_[i];
    if (step.brake) brake_frame_.joints.push_back(std::move(*step.brake));
    const auto joint_time=step.time;
    const auto& reference=step.reference;
    const bool braking=step.braking;
    const bool linear=joint.type==GroupType::kLinearPosition;
    output_.command.name.push_back(joint.name);
    output_.command.position.push_back(joint.seeded?joint.state.q:nan);
    output_.command.velocity.push_back(joint.seeded?joint.state.v:nan);
    output_.command.effort.push_back(joint.seeded?0:nan);
    output_.acceleration.name.push_back(joint.name);
    output_.acceleration.value.push_back(joint.seeded?joint.acceleration:nan);
    diagnostics_.push_back({joint.name,joint_time,joint.has_curve?(linear?joint.linear.boundary():joint.curve.boundary()):joint_time+dt_,
                           joint.state,joint.acceleration,reference,braking});
    if (trace_.is_open() && sequence_%config_.reference_trace_stride==0) {
      for (std::size_t k=0;k<reference.time_ns.size() && trace_rows_<config_.reference_trace_max_rows;++k) {
        trace_ << epoch_ << ',' << sequence_ << ',' << static_cast<int>(source_) << ',' << now << ','
               << joint.name << ',' << joint_time << ',' << joint_time+dt_ << ',' << reference.time_ns[k] << ','
               << reference.q[k] << ',' << reference.v[k] << ',' << joint.state.q << ',' << joint.state.v << ','
               << joint.acceleration << ',' << braking << '\n';
        ++trace_rows_;
      }
      if (trace_rows_>=config_.reference_trace_max_rows) trace_.close();
    }
  }
  output_.reference={epoch_,sequence_,now,now+dt_,output_.command.name,
      output_.command.position,output_.command.velocity,output_.acceleration.value,true};
  playback_+=dt_;
  return output_;
}

void SharedTrajectory::commitExecutedAcceleration(
    std::uint64_t sequence, const std::vector<ExecutedAcceleration>& executed) {
  commitExecutedAcceleration(sequence,executed,false);
}

void SharedTrajectory::commitExecutedAcceleration(
    std::uint64_t sequence, const std::vector<ExecutedAcceleration>& executed,
    bool independent_execution) {
  if (!sequence || sequence != output_.reference.sequence || source_ != Source::Ik)
    throw std::invalid_argument("Execution receipt does not match the IK decision");
  std::size_t count=0;
  for (const auto& joint : joints_)
    if (joint.type==GroupType::kAccelerationLimited) ++count;
  if (executed.size()!=count)
    throw std::invalid_argument("Incomplete acceleration execution receipt");
  std::vector<std::pair<std::size_t, const ExecutedAcceleration*>> updates;
  for (std::size_t i=0;i<joints_.size();++i) {
    const auto& joint=joints_[i];
    if (joint.type!=GroupType::kAccelerationLimited) continue;
    const auto it=std::find_if(executed.begin(),executed.end(),
        [&](const auto& value){return value.name==joint.name;});
    const auto& step=joint_steps_[i];
    if (it==executed.end() || !joint.seeded || !joint.selected ||
        step.acceleration_status==AccelerationStatus::Invalid ||
        it->end.time_ns!=joint.state.time_ns ||
        !std::isfinite(it->end.q) || !std::isfinite(it->end.v) ||
        !std::isfinite(it->acceleration))
      throw std::invalid_argument("Invalid execution receipt for "+joint.name);
    auto expected=joint.state;
    auto expected_a=joint.acceleration;
    const auto period=it->end.time_ns-step.acceleration_start.time_ns;
    const bool student_hold=independent_execution && period>0 &&
        it->end.q==step.acceleration_start.q && it->end.v==0 && it->acceleration==0;
    // An already-issued endpoint may be re-used without any elapsed time.
    // Its q/v and previous acceleration must stay exactly as committed.
    const bool student_integrates=independent_execution &&
        !(step.acceleration_status==AccelerationStatus::Reused && period==0);
    if (student_hold) {
      expected=it->end; expected_a=0;
    } else if (student_integrates) {
      const auto& begin=step.acceleration_start;
      const double dt=period*1e-9;
      if (period!=5000000 || std::abs(it->acceleration)>120.0+1e-9 ||
          std::abs(it->end.v)>joint.solver->config().max_velocity+1.e-9)
        throw std::invalid_argument("Invalid P2 independent receipt for "+joint.name);
      expected=it->end;
      expected.v=begin.v+it->acceleration*dt;
      expected.q=begin.q+dt*(begin.v+0.5*it->acceleration*dt);
      expected_a=it->acceleration;
    } else if (step.acceleration_status==AccelerationStatus::Tracking) {
      const auto applied=joint.solver->applyAcceleration(step.acceleration_start,
          it->acceleration,joint.bounds,independent_execution ? period : step.integration_period_ns);
      if (applied.status!=AccelerationMpcStatus::kSolved)
        throw std::invalid_argument("Infeasible execution receipt for "+joint.name);
      expected=applied.next;
      expected_a=applied.acceleration;
    }
    // The original receipt API keeps fallback decisions controller-owned.
    if (std::abs(expected.q-it->end.q)>1e-10 ||
        std::abs(expected.v-it->end.v)>1e-10 ||
        std::abs(expected_a-it->acceleration)>1e-10)
      throw std::invalid_argument("Execution receipt differs from the applied step: "+joint.name);
    updates.emplace_back(i,&*it);
  }
  independent_execution_=independent_execution;
  for (const auto& update:updates) {
    auto& joint=joints_[update.first];
    const auto& value=*update.second;
    joint.state=value.end;
    joint.acceleration=value.acceleration;
    const auto slot=static_cast<std::size_t>(std::find(output_.command.name.begin(),
        output_.command.name.end(),joint.name)-output_.command.name.begin());
    output_.command.position[slot]=value.end.q;
    output_.command.velocity[slot]=value.end.v;
    output_.acceleration.value[slot]=value.acceleration;
    output_.reference.position[slot]=value.end.q;
    output_.reference.velocity[slot]=value.end.v;
    output_.reference.acceleration[slot]=value.acceleration;
    for (auto& diagnostic:diagnostics_) if (diagnostic.name==joint.name) {
      diagnostic.state=value.end;
      diagnostic.acceleration=value.acceleration;
      break;
    }
  }
}

std::vector<SharedTrajectory::AccelerationSample> SharedTrajectory::accelerationSamples() const {
  std::vector<AccelerationSample> samples;
  for (std::size_t i=0;i<joints_.size();++i) {
    const auto& joint=joints_[i];
    if (joint.type!=GroupType::kAccelerationLimited) continue;
    const auto& step=joint_steps_[i];
    const bool valid=joint.selected && joint.seeded &&
        step.acceleration_status!=AccelerationStatus::Invalid;
    const auto feedback=feedback_.samples().find(joint.name);
    samples.push_back({joint.name,valid ? joint.acceleration : nan,
        valid ? step.acceleration_status : AccelerationStatus::Invalid,
        step.time, valid ? step.acceleration_start : PlanningState{0,nan,nan},
        valid ? step.integration_period_ns : 0,valid ? step.previous_acceleration : nan,
        feedback==feedback_.samples().end() ? transport::Time{} : feedback->second.stamp});
  }
  return samples;
}
std::optional<double> SharedTrajectory::timePastEnd(TimeNs now) const {
  if (source_!=Source::Batch || stopped_) return std::nullopt;
  std::optional<TimeNs> elapsed;
  for (const auto& joint:joints_) if (joint.selected && !joint.awaiting_first_target &&
                                     joint.generation==generation_) {
    if (joint.calibration) {
      if (!joint.seeded || joint.calibration_velocity.empty() || joint.generation!=generation_) return std::nullopt;
      const auto value=last_ros_+(now-last_steady_)-joint.calibration_velocity.back().time_ns;
      elapsed=elapsed?std::min(*elapsed,value):value;
      continue;
    }
    if (!joint.seeded || !joint.target_end) return std::nullopt;
    const auto value=joint.type==GroupType::kLinearPosition
        ? last_ros_+(now-last_steady_)-joint.playback_delay-*joint.target_end
        : playback_+delay_-joint.playback_delay-*joint.target_end-std::max<TimeNs>(0,output_.reference.end_ns-now);
    elapsed=elapsed?std::min(*elapsed,value):value;
  }
  return elapsed?std::optional<double>(*elapsed*1e-9):std::nullopt;
}
bool SharedTrajectory::sample(const std::string& name,TimeNs time,ReferenceSample& out) const {
  for (const auto& joint:joints_) if (joint.name==name && joint.has_curve)
    return joint.type==GroupType::kLinearPosition ? joint.linear.sample(time,out) : joint.curve.sample(time,out);
  return false;
}
}
