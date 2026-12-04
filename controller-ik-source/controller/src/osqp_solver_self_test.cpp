#include <cmath>
#include <iostream>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "osqp_solver.h"

namespace {
bool near(double a, double b, double tol) {
    return std::abs(a - b) <= tol;
}
}

int main() {
    constexpr double kTol = 1e-3;

    OsqpSolver solver;
    OsqpSolver::Settings settings;
    settings.verbosity = false;
    settings.warm_start = true;
    settings.max_iteration = 10000;
    settings.abs_tolerance = 1e-6;
    settings.rel_tolerance = 1e-6;
    if (!solver.configure(settings)) {
        std::cerr << "configure failed\n";
        return 1;
    }

    const int nvar = 2;
    const int ncons = 2;
    if (!solver.setDimensions(nvar, ncons)) {
        std::cerr << "setDimensions failed\n";
        return 1;
    }

    Eigen::SparseMatrix<double> H(nvar, nvar);
    H.insert(0, 0) = 2.0;
    H.insert(1, 1) = 2.0;

    Eigen::SparseMatrix<double> A(ncons, nvar);
    A.insert(0, 0) = 1.0;
    A.insert(1, 1) = 1.0;

    // Case 1:
    // min 0.5*x'Hx + g'x, H=2I, g=[-2,-5], s.t. 0<=x<= [2,2]
    // unconstrained optimum [1,2.5], constrained optimum [1,2]
    Eigen::VectorXd g1(nvar);
    g1 << -2.0, -5.0;
    Eigen::VectorXd lb1(ncons), ub1(ncons);
    lb1 << 0.0, 0.0;
    ub1 << 2.0, 2.0;

    if (!solver.setProblemData(H, g1, A, lb1, ub1)) {
        std::cerr << "setProblemData case1 failed\n";
        return 1;
    }

    Eigen::VectorXd sol1;
    if (!solver.solve(sol1)) {
        std::cerr << "solve case1 failed\n";
        return 1;
    }

    const bool case1_ok = near(sol1[0], 1.0, kTol) && near(sol1[1], 2.0, kTol);
    std::cout << "case1 sol = [" << sol1[0] << ", " << sol1[1] << "] expected [1, 2]\n";
    if (!case1_ok) {
        std::cerr << "case1 mismatch\n";
        return 2;
    }

    // Case 2 (update path):
    // keep H and A, update g and bounds
    // g=[-4,-1] => unconstrained optimum [2,0.5]
    Eigen::VectorXd g2(nvar);
    g2 << -4.0, -1.0;
    Eigen::VectorXd lb2(ncons), ub2(ncons);
    lb2 << 0.0, 0.0;
    ub2 << 2.0, 2.0;
    if (!solver.setGradient(g2) || !solver.setBounds(lb2, ub2)) {
        std::cerr << "set data case2 failed\n";
        return 1;
    }

    Eigen::VectorXd sol2;
    if (!solver.solve(sol2)) {
        std::cerr << "solve case2 failed\n";
        return 1;
    }

    const bool case2_ok = near(sol2[0], 2.0, kTol) && near(sol2[1], 0.5, kTol);
    std::cout << "case2 sol = [" << sol2[0] << ", " << sol2[1] << "] expected [2, 0.5]\n";
    if (!case2_ok) {
        std::cerr << "case2 mismatch\n";
        return 3;
    }

    std::cout << "osqp_solver_self_test PASS\n";
    return 0;
}

