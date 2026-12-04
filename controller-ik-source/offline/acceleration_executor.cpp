#include "acceleration_execution.hpp"

#include <limits>
#include <mutex>

namespace {
using namespace mz2603_offline;

static_assert(kRollHeldJoints == MZ2603_EXECUTOR_AXES_16);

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
  Mz2603AccelerationExecutor(const YAML::Node& params, const char* urdf,
                              const double* limits, bool hold_roll)
      : hold_roll(hold_roll),
        axes_(jointMpcAxes(teleopConfig(params, limits), hold_roll)),
        force_(forceConfig(params, urdf)) {}

  void reset() {
    time_ = 0;
    position_ = {};
    velocity_ = {};
    force_.resetReference();
  }

  void step(const double* a, const double* q, const double* dq, TimeNs period,
            Mz2603AccelerationCommand& out) {
    if (!validControlPeriod(period))
      throw std::invalid_argument("dt_ns must be a multiple of 5 ms from 5 ms to 80 ms");
    if (time_ > std::numeric_limits<TimeNs>::max() - period)
      throw std::overflow_error("Acceleration integration time overflow");
    const bool first = time_ == 0;
    if (first && (!q || !dq))
      throw std::invalid_argument("Expected initial body position and velocity");
    integrateAccelerationCommand(axes_, force_, first ? q : position_.data(),
                                 first ? dq : velocity_.data(), a,
                                 time_, period, out);
    std::copy_n(out.position, kMpcJoints, position_.begin());
    std::copy_n(out.velocity, kMpcJoints, velocity_.begin());
    time_ += period;
  }

  const bool hold_roll;
  std::mutex mutex;

 private:
  std::vector<JointMpc> axes_;
  fc::TargetFeedforward force_;
  std::array<double, kMpcJoints> position_{}, velocity_{};
  TimeNs time_{};
};

namespace {
Mz2603AccelerationExecutor* createExecutor(
    const char* mpc_yaml, const char* urdf, const double* limits, bool hold_roll) {
  Mz2603AccelerationExecutor* result = nullptr;
  checked([&] {
    if (!mpc_yaml || !urdf || !limits)
      throw std::invalid_argument("Expected controller configuration and URDF limits");
    const auto params = YAML::LoadFile(mpc_yaml)["/**"]["ros__parameters"];
    if (hold_roll) {
      const auto model_limits = expandRollHeldLimits(limits);
      result = new Mz2603AccelerationExecutor(params, urdf, model_limits.data(), true);
    } else {
      result = new Mz2603AccelerationExecutor(params, urdf, limits, false);
    }
  });
  return result;
}
}  // namespace

extern "C" {
const char* mz2603_executor_error(void) { return last_error.c_str(); }

const char* mz2603_executor_joint_name(int32_t index) {
  if (index < 0 || static_cast<std::size_t>(index) >= kMpcJoints) return nullptr;
  return bodyNames()[index].c_str();
}

Mz2603AccelerationExecutor* mz2603_executor_create(
    const char* mpc_yaml, const char* urdf, const double* urdf_limits) {
  return createExecutor(mpc_yaml, urdf, urdf_limits, false);
}

void mz2603_executor_destroy(Mz2603AccelerationExecutor* executor) { delete executor; }

int mz2603_executor_reset(Mz2603AccelerationExecutor* executor) {
  return checked([&] {
    if (!executor) throw std::invalid_argument("Expected an acceleration executor");
    const std::lock_guard<std::mutex> lock(executor->mutex);
    executor->reset();
  });
}

int mz2603_executor_body_cmd_from_acceleration(
    Mz2603AccelerationExecutor* executor, const double* a, const double* q,
    const double* dq, Mz2603AccelerationCommand* out) {
  return mz2603_executor_body_cmd_from_acceleration_v2(
      executor, a, q, dq, kControlPeriodNs, out);
}

int mz2603_executor_body_cmd_from_acceleration_v2(
    Mz2603AccelerationExecutor* executor, const double* a, const double* q,
    const double* dq, int64_t dt_ns, Mz2603AccelerationCommand* out) {
  return checked([&] {
    if (!executor || executor->hold_roll || !a || !out)
      throw std::invalid_argument(
          "Expected a 17-axis executor, acceleration and output");
    const std::lock_guard<std::mutex> lock(executor->mutex);
    executor->step(a, q, dq, dt_ns, *out);
  });
}

const char* mz2603_executor_joint_name_16(int32_t index) {
  return rollHeldJointName(index);
}

Mz2603AccelerationExecutor* mz2603_executor_create_16(
    const char* mpc_yaml, const char* urdf, const double* urdf_limits) {
  return createExecutor(mpc_yaml, urdf, urdf_limits, true);
}

int mz2603_executor_body_cmd_from_acceleration_16(
    Mz2603AccelerationExecutor* executor, const double* a, const double* q,
    const double* dq, int64_t dt_ns, Mz2603AccelerationCommand16* out) {
  return checked([&] {
    if (!executor || !executor->hold_roll || !a || !out)
      throw std::invalid_argument(
          "Expected a 16-axis executor, acceleration and output");
    std::array<double, kMpcJoints> model_q{}, model_dq{}, model_a{};
    expandRollHeld(a, model_a.data());
    if (q) expandRollHeld(q, model_q.data());
    if (dq) expandRollHeld(dq, model_dq.data());
    // The unmapped roll state and acceleration stay zero for target feedforward.
    Mz2603AccelerationCommand model{};
    const std::lock_guard<std::mutex> lock(executor->mutex);
    executor->step(model_a.data(), q ? model_q.data() : nullptr,
                   dq ? model_dq.data() : nullptr, dt_ns, model);
    selectRollHeld(model.position, out->position);
    selectRollHeld(model.velocity, out->velocity);
    selectRollHeld(model.effort, out->effort);
    selectRollHeld(model.acceleration, out->acceleration);
  });
}
}  // extern "C"
