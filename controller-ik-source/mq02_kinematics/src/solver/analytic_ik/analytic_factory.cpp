#include "solver/analytic_ik/analytic_factory.h"
#include "solver/analytic_ik/hotel/hotel_analytic_solver.h"
#include "solver/analytic_ik/express/express_analytic_solver.h"
namespace ik {
std::string analyticImplementation(const YAML::Node& root) {
    const auto section = root["analytic_ik"];
    // Legacy files select the existing hotel backend. A WBS schema must never
    // silently enter that implementation when its selector was omitted.
    if (!section) {
        if (root["wbs_solver"]) throw std::invalid_argument("wbs_solver requires analytic_ik.implementation: express");
        return "hotel";
    }
    if (!section.IsMap() || !section["implementation"] || section.size() != 1)
        throw std::invalid_argument("analytic_ik requires only implementation: hotel or express");
    const auto value = section["implementation"].as<std::string>();
    if (value != "hotel" && value != "express") throw std::invalid_argument("unknown analytic_ik implementation: " + value);
    if ((value == "express") != bool(root["wbs_solver"]))
        throw std::invalid_argument("analytic_ik implementation does not match wbs_solver schema");
    return value;
}
std::unique_ptr<Solver> makeAnalyticSolver(const YAML::Node& root) {
    if (analyticImplementation(root) == "express") return std::make_unique<ExpressAnalyticSolver>();
    return std::make_unique<HotelAnalyticSolver>();
}
}
