#pragma once

#ifdef FORCE_CONTROL_STANDALONE
#include "force_control/trajectory_frames.hpp"
#else
#include <builtin_interfaces/msg/time.hpp>
#endif

namespace ik::transport {

#ifdef FORCE_CONTROL_STANDALONE
using force_control::transport::Time;
#else
using Time = builtin_interfaces::msg::Time;
#endif

}  // namespace ik::transport
