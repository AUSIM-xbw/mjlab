#ifndef _OSQP_SOLVER_H_
#define _OSQP_SOLVER_H_

#include <memory>

#include <Eigen/Sparse>
#include <Eigen/Dense>

#include <OsqpEigen/OsqpEigen.h>

class OsqpSolver {
public:
    struct Settings {
        bool verbosity = false;
        bool warm_start = true;
        int max_iteration = 10000;
        double abs_tolerance = 1e-5;
        double rel_tolerance = 1e-5;
    };

    OsqpSolver() = default;

    bool configure(const Settings& settings) {
        settings_ = settings;
        configured_ = true;
        if (solver_) {
            applySettings();
        }
        return true;
    }

    bool setDimensions(int nvar, int ncons) {
        if (nvar <= 0 || ncons <= 0) {
            return false;
        }
        const bool changed = (nvar_ != nvar) || (ncons_ != ncons);
        nvar_ = nvar;
        ncons_ = ncons;
        if (changed) {
            ready_ = false;
            reset_requested_ = true;
        }
        return true;
    }

    bool setHessian(const Eigen::SparseMatrix<double>& H) {
        if (nvar_ <= 0 || H.rows() != nvar_ || H.cols() != nvar_) {
            return false;
        }
        H_ = H;
        has_h_ = true;
        return true;
    }

    bool setGradient(const Eigen::VectorXd& g) {
        if (nvar_ <= 0 || g.size() != nvar_) {
            return false;
        }
        g_ = g;
        has_g_ = true;
        return true;
    }

    bool setConstraintMatrix(const Eigen::SparseMatrix<double>& A) {
        if (nvar_ <= 0 || ncons_ <= 0 || A.rows() != ncons_ || A.cols() != nvar_) {
            return false;
        }
        A_ = A;
        has_a_ = true;
        return true;
    }

    bool setBounds(const Eigen::VectorXd& lb, const Eigen::VectorXd& ub) {
        if (ncons_ <= 0 || lb.size() != ncons_ || ub.size() != ncons_) {
            return false;
        }
        lb_ = lb;
        ub_ = ub;
        has_bounds_ = true;
        return true;
    }

    bool setProblemData(const Eigen::SparseMatrix<double>& H,
                        const Eigen::VectorXd& g,
                        const Eigen::SparseMatrix<double>& A,
                        const Eigen::VectorXd& lb,
                        const Eigen::VectorXd& ub) {
        return setHessian(H) && setGradient(g) && setConstraintMatrix(A) && setBounds(lb, ub);
    }

    void requestReset() {
        reset_requested_ = true;
    }

    bool isReady() const {
        return ready_;
    }

    bool isResetPending() const {
        return reset_requested_;
    }

    bool didLastSolveReset() const {
        return last_solve_used_reset_;
    }

    bool hasProblemData() const {
        return has_h_ && has_g_ && has_a_ && has_bounds_;
    }

    bool solve(Eigen::VectorXd& solution_out) {
        last_solve_used_reset_ = false;
        if (!hasProblemData()) {
            return false;
        }
        if (!ensureSolver()) {
            return false;
        }

        const auto flag = solver_->solveProblem();
        if (flag != OsqpEigen::ErrorExitFlag::NoError) {
            return false;
        }
        solution_out = solver_->getSolution();
        return solution_out.size() == nvar_;
    }

private:
    bool ensureSolver() {
        if (!configured_) {
            configure(Settings{});
        }
        const bool need_reset = reset_requested_ || !ready_ || !solver_;
        last_solve_used_reset_ = need_reset;
        if (need_reset) {
            solver_ = std::make_unique<OsqpEigen::Solver>();
            applySettings();
            solver_->data()->setNumberOfVariables(nvar_);
            solver_->data()->setNumberOfConstraints(ncons_);
            if (!solver_->data()->setHessianMatrix(H_)) return false;
            if (!solver_->data()->setGradient(g_)) return false;
            if (!solver_->data()->setLinearConstraintsMatrix(A_)) return false;
            if (!solver_->data()->setLowerBound(lb_)) return false;
            if (!solver_->data()->setUpperBound(ub_)) return false;
            if (!solver_->initSolver()) return false;
            ready_ = true;
            reset_requested_ = false;
            return true;
        }

        if (!solver_->updateHessianMatrix(H_)) return false;
        if (!solver_->updateGradient(g_)) return false;
        if (!solver_->updateLinearConstraintsMatrix(A_)) return false;
        if (!solver_->updateBounds(lb_, ub_)) return false;
        return true;
    }

    void applySettings() {
        solver_->settings()->setVerbosity(settings_.verbosity);
        solver_->settings()->setWarmStart(settings_.warm_start);
        solver_->settings()->setMaxIteration(settings_.max_iteration);
        solver_->settings()->setAbsoluteTolerance(settings_.abs_tolerance);
        solver_->settings()->setRelativeTolerance(settings_.rel_tolerance);
    }

private:
    Settings settings_;
    bool configured_ = false;
    bool ready_ = false;
    bool reset_requested_ = true;
    bool last_solve_used_reset_ = false;
    int nvar_ = 0;
    int ncons_ = 0;

    Eigen::SparseMatrix<double> H_;
    Eigen::VectorXd g_;
    Eigen::SparseMatrix<double> A_;
    Eigen::VectorXd lb_;
    Eigen::VectorXd ub_;

    bool has_h_ = false;
    bool has_g_ = false;
    bool has_a_ = false;
    bool has_bounds_ = false;

    std::unique_ptr<OsqpEigen::Solver> solver_;
};

#endif
