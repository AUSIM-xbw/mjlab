#pragma once
#include "solver/analytic_ik/analytic_types.h"
namespace ik {
// Startup selection only. Solver lifetime and frame routing remain unchanged.
std::string analyticImplementation(const YAML::Node& config);
std::unique_ptr<Solver> makeAnalyticSolver(const YAML::Node& config);
}
