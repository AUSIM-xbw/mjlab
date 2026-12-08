#pragma once
#include "block_neon.h"
#include <osqp.h>
FqNeonStats fq_neon_osqp_stats(const OSQPSolver* solver);
