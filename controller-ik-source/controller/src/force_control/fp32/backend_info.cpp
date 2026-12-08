#include "backend_info.h"
#include "types.h"
#include "qdldl_interface.h"
#include <type_traits>
static_assert(sizeof(OSQPFloat)==4,"Private OSQP must use FP32");
static_assert(std::is_same<OSQPInt,long long>::value,"Private OSQP must use 64-bit indices");
static_assert(std::is_same<QDLDL_float,OSQPFloat>::value,"QDLDL and OSQP value types must match");
static_assert(std::is_same<QDLDL_int,OSQPInt>::value,"QDLDL and OSQP index types must match");
FqNeonStats fq_neon_osqp_stats(const OSQPSolver* solver) {
  if(!solver || !solver->work || !solver->work->linsys_solver)return {};
  const auto* linear=reinterpret_cast<const qdldl_solver*>(solver->work->linsys_solver);
  return fq_neon_stats(linear->neon_cache);
}
