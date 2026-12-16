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
                             const double* limits)
      : axes(executionAxes(teleopConfig(params,limits))),
        force(forceConfig(params,urdf)) {}
  std::vector<JointMpc> axes;
  fc::TargetFeedforward force;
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
void mz2603_executor_destroy(Mz2603AccelerationExecutor* executor) { delete executor; }

int mz2603_executor_step_16(Mz2603AccelerationExecutor* executor,
    const double* q,const double* v,const double* a,const int64_t* start_ns,
    const int64_t* period_ns,const double* hold_q,const double* hold_v,
    const double* hold_a,const int64_t* hold_endpoint_ns,
    Mz2603AccelerationCommand16* out) {
  return checked([&] {
    const std::lock_guard<std::mutex> lock(executor->mutex);
    fc::transport::JointState command;
    command.name=whole_body::actuatedBodyJointNames();
    command.position.resize(kMpcJoints);
    command.velocity.resize(kMpcJoints);
    command.effort.resize(kMpcJoints);
    std::array<double,kMpcJoints> applied{}, effort{};
    for (const auto& joint:executor->axes) {
      const auto axis=joint.axis;
      const auto i=axis<kWaistRollAxis?axis:axis-1;
      if (period_ns[i]>0) {
        if (start_ns[i] < -kReplayEpochNs ||
            start_ns[i] > std::numeric_limits<TimeNs>::max() - kReplayEpochNs)
          throw std::invalid_argument("Integration start lies outside the replay clock");
        const auto step=joint.solver.applyAcceleration(
            {kReplayEpochNs + start_ns[i],q[i],v[i]},a[i],joint.bounds,period_ns[i]);
        if (step.status!=fc::AccelerationMpcStatus::kSolved)
          throw std::invalid_argument("Cannot integrate "+command.name[axis]+
                                      ": "+step.diagnostics.failure_reason);
        command.position[axis]=step.next.q;
        command.velocity[axis]=step.next.v;
        applied[axis]=step.acceleration;
        out->endpoint_ns[i]=step.next.time_ns-kReplayEpochNs;
      } else {
        command.position[axis]=hold_q[i];
        command.velocity[axis]=hold_v[i];
        applied[axis]=hold_a[i];
        out->endpoint_ns[i]=hold_endpoint_ns[i];
      }
    }
    // Waist3 remains zero in the full Pinocchio model.
    finishAccelerationCommand(executor->force,command,applied.data(),effort.data());
    selectRollHeld(command.position.data(),out->position);
    selectRollHeld(command.velocity.data(),out->velocity);
    selectRollHeld(applied.data(),out->acceleration);
    selectRollHeld(effort.data(),out->effort);
  });
}
}  // extern "C"
