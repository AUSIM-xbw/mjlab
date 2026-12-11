#include "acceleration_execution.hpp"

#include <mutex>

namespace {
using namespace mz2603_offline;
thread_local std::string last_error;

template <typename Operation>
int checked(const Operation& operation) {
  try {
    operation();
    return 0;
  } catch (const std::exception& error) {
    last_error = error.what();
  } catch (...) {
    last_error = "Unknown acceleration executor error";
  }
  return -1;
}
}  // namespace

struct Mz2603AccelerationExecutor {
  Mz2603AccelerationExecutor(const YAML::Node& params,const char* urdf,
                             const double* limits,const double* effective=nullptr,
                             double recovery=0.0)
      : axes(makeAxes(params,limits,effective)),
        force(forceConfig(params,urdf)), recovery_limit(recovery) {}

  static std::vector<JointMpc> makeAxes(const YAML::Node& params,const double* limits,
                                       const double* effective) {
    auto config=teleopConfig(params,limits);
    if (effective) {
      for (auto& group:config.active_groups) {
        for (std::size_t i=0;i<group.joint_configs.size();++i) {
          const auto axis=bodyIndex(group.joints[i]);
          if (axis==kWaistRollAxis) continue;
          const auto j=axis<kWaistRollAxis?axis:axis-1;
          const double lower=effective[2*j], upper=effective[2*j+1];
          if (!std::isfinite(lower) || !std::isfinite(upper) || lower>=upper)
            throw std::invalid_argument("Invalid effective limits for "+group.joints[i]);
          group.joint_configs[i].stopping_distance_enabled=true;
          group.joint_configs[i].position_bounds=fc::PositionBounds{lower,upper};
        }
      }
    }
    return executionAxes(config);
  }

  // Recover towards the offending face without editing q or v. Widen only that
  // face within the recovery budget. Both the opposite face and stopping
  // within the widened envelope still use the native bounded integrator.
  fc::AccelerationMpcResult advance(const JointMpc& joint,fc::PlanningState start,
                                   double a,TimeNs period,int32_t& flag) const {
    auto result=joint.solver.applyAcceleration(start,a,joint.bounds,period);
    flag=std::abs(result.acceleration-a)>1e-8?1:0;
    if (recovery_limit==0.0) return result;
    const auto bounds=joint.bounds.value();
    if (start.q<bounds.lower-recovery_limit || start.q>bounds.upper+recovery_limit) {
      result.status=fc::AccelerationMpcStatus::kInvalidInput;
      result.diagnostics.failure_reason="nominal_state_outside_recoverable_envelope";
      return result;
    }
    if (!result.boundary_infeasible) {
      if (start.q<bounds.lower-1e-10 || start.q>bounds.upper+1e-10) flag=2;
      return result;
    }
    const double amax=joint.solver.config().max_acceleration;
    const auto toward_upper=joint.solver.applyAcceleration(
        start,amax,fc::PositionBounds{bounds.lower-recovery_limit,bounds.upper},period);
    const auto toward_lower=joint.solver.applyAcceleration(
        start,-amax,fc::PositionBounds{bounds.lower,bounds.upper+recovery_limit},period);
    const bool recover_lower=toward_upper.status==fc::AccelerationMpcStatus::kSolved;
    const bool recover_upper=toward_lower.status==fc::AccelerationMpcStatus::kSolved;
    if (recover_lower!=recover_upper) {
      const auto& chosen=recover_lower?toward_upper:toward_lower;
      const double lower=recover_lower?bounds.lower-recovery_limit:bounds.lower;
      const double upper=recover_upper?bounds.upper+recovery_limit:bounds.upper;
      // Also check the interior extremum if velocity reverses within the block.
      double turning_q=start.q;
      if (start.v*chosen.next.v<0.0)
        turning_q-=0.5*start.v*start.v/chosen.acceleration;
      if (turning_q>=lower-1e-10 && turning_q<=upper+1e-10) {
        flag=2;
        return chosen;
      }
    }
    result.diagnostics.failure_reason="nominal_state_outside_recoverable_envelope";
    return result;
  }

  void calculate(const double* q,const double* v,const double* a,const int64_t* start_ns,
                 const int64_t* period_ns,const double* hold_q,const double* hold_v,
                 const double* hold_a,const int64_t* hold_endpoint_ns,
                 Mz2603AccelerationCommand16& out,int32_t* flags) const {
    for (const auto& joint:axes) {
      const auto axis=joint.axis;
      const auto i=axis<kWaistRollAxis?axis:axis-1;
      int32_t flag=0;
      if (period_ns[i]>0) {
        if (start_ns[i] < -kReplayEpochNs ||
            start_ns[i] > std::numeric_limits<TimeNs>::max() - kReplayEpochNs)
          throw std::invalid_argument("Integration start lies outside the replay clock");
        const auto step=advance(joint,{kReplayEpochNs+start_ns[i],q[i],v[i]},
                                a[i],period_ns[i],flag);
        if (step.status!=fc::AccelerationMpcStatus::kSolved)
          throw std::invalid_argument(
              "Cannot integrate "+whole_body::actuatedBodyJointNames()[axis]+
              ": "+step.diagnostics.failure_reason);
        out.position[i]=step.next.q;
        out.velocity[i]=step.next.v;
        out.acceleration[i]=step.acceleration;
        out.endpoint_ns[i]=step.next.time_ns-kReplayEpochNs;
      } else {
        if (!hold_q || recovery_limit>0.0)
          throw std::invalid_argument("Constrained execution requires a positive period");
        out.position[i]=hold_q[i];
        out.velocity[i]=hold_v[i];
        out.acceleration[i]=hold_a[i];
        out.endpoint_ns[i]=hold_endpoint_ns[i];
      }
      if (flags) flags[i]=flag;
    }
  }

  std::vector<JointMpc> axes;
  fc::TargetFeedforward force;
  double recovery_limit;
  std::mutex mutex;
};

extern "C" {
const char* mz2603_executor_error(void) { return last_error.c_str(); }
int mz2603_executor_abi_version(void) { return 2; }
const char* mz2603_executor_joint_name_16(int32_t index) {
  return rollHeldJointName(index);
}
Mz2603AccelerationExecutor* mz2603_executor_create_16(
    const char* mpc_yaml,const char* urdf,const double* urdf_limits) {
  Mz2603AccelerationExecutor* executor=nullptr;
  checked([&] {
    const auto params=YAML::LoadFile(mpc_yaml)["/**"]["ros__parameters"];
    const auto limits=expandRollHeldLimits(urdf_limits);
    executor=new Mz2603AccelerationExecutor(params,urdf,limits.data());
  });
  return executor;
}

Mz2603AccelerationExecutor* mz2603_executor_create_constrained_16(
    const char* mpc_yaml,const char* urdf,const double* urdf_limits,
    const double* effective_limits,double recovery_limit_rad) {
  Mz2603AccelerationExecutor* executor=nullptr;
  checked([&] {
    if (!effective_limits || !std::isfinite(recovery_limit_rad) ||
        recovery_limit_rad<=0.0)
      throw std::invalid_argument("Expected effective limits and a positive recovery budget");
    const auto params=YAML::LoadFile(mpc_yaml)["/**"]["ros__parameters"];
    const auto limits=expandRollHeldLimits(urdf_limits);
    executor=new Mz2603AccelerationExecutor(
        params,urdf,limits.data(),effective_limits,recovery_limit_rad);
  });
  return executor;
}

void mz2603_executor_destroy(Mz2603AccelerationExecutor* executor) { delete executor; }

int mz2603_executor_step_16(Mz2603AccelerationExecutor* executor,
    const double* q,const double* v,const double* a,const int64_t* start_ns,
    const int64_t* period_ns,const double* hold_q,const double* hold_v,
    const double* hold_a,const int64_t* hold_endpoint_ns,
    Mz2603AccelerationCommand16* out) {
  return mz2603_executor_step_report_16(executor,q,v,a,start_ns,period_ns,
      hold_q,hold_v,hold_a,hold_endpoint_ns,out,nullptr);
}

int mz2603_executor_preview_16(Mz2603AccelerationExecutor* executor,
    const double* q,const double* v,const double* a,const int64_t* start_ns,
    const int64_t* period_ns,Mz2603AccelerationCommand16* out,int32_t* flags) {
  return checked([&] {
    const std::lock_guard<std::mutex> lock(executor->mutex);
    executor->calculate(q,v,a,start_ns,period_ns,nullptr,nullptr,nullptr,nullptr,
                        *out,flags);
  });
}

int mz2603_executor_step_report_16(Mz2603AccelerationExecutor* executor,
    const double* q,const double* v,const double* a,const int64_t* start_ns,
    const int64_t* period_ns,const double* hold_q,const double* hold_v,
    const double* hold_a,const int64_t* hold_endpoint_ns,
    Mz2603AccelerationCommand16* out,int32_t* flags) {
  return checked([&] {
    const std::lock_guard<std::mutex> lock(executor->mutex);
    executor->calculate(q,v,a,start_ns,period_ns,hold_q,hold_v,hold_a,hold_endpoint_ns,
                        *out,flags);
    fc::transport::JointState command;
    command.name=whole_body::actuatedBodyJointNames();
    command.position.resize(kMpcJoints);
    command.velocity.resize(kMpcJoints);
    command.effort.resize(kMpcJoints);
    std::array<double,kMpcJoints> applied{}, effort{};
    for (const auto& joint:executor->axes) {
      const auto axis=joint.axis;
      const auto i=axis<kWaistRollAxis?axis:axis-1;
      command.position[axis]=out->position[i];
      command.velocity[axis]=out->velocity[i];
      applied[axis]=out->acceleration[i];
    }
    // Waist3 remains zero in the full Pinocchio model.
    finishAccelerationCommand(executor->force,command,applied.data(),effort.data());
    selectRollHeld(effort.data(),out->effort);
  });
}
}  // extern "C"
