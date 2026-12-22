// Link-time observer for a separate probe of the unmodified executor objects.
// Calls into the original function, captures a copy of its named input vector.
#include "force_control/forcectrl_core.hpp"
#include <algorithm>
#include <array>
namespace fc = force_control;
#define FFSYM "_ZN13force_control17TargetFeedforward7processENS_16JointCommandViewERKNS_10BodyCmdAuxEPNS_22ForceTorqueDiagnosticsE"
using Entry = bool(fc::TargetFeedforward*, fc::JointCommandView,
                   const fc::BodyCmdAux&, fc::ForceTorqueDiagnostics*) noexcept;
extern "C" Entry original asm("__real_" FFSYM);
extern "C" Entry observe asm("__wrap_" FFSYM);
static thread_local std::array<double, 17> last;
static thread_local int count;
bool observe(fc::TargetFeedforward* self, fc::JointCommandView cmd,
             const fc::BodyCmdAux& aux, fc::ForceTorqueDiagnostics* diag) noexcept {
  const auto& a = aux.acceleration.acceleration;
  if (a.size() == last.size() && !aux.tracking_reference &&
      cmd.name == aux.acceleration.name) {
    std::copy(a.begin(), a.end(), last.begin());
    ++count;
  }
  return original(self, cmd, aux, diag);
}
extern "C" int read_feedforward(double* out) {
  std::copy(last.begin(), last.end(), out);
  return count;
}
