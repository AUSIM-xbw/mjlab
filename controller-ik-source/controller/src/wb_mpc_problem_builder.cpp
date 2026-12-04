#include "wb_mpc_problem_builder.h"

#include "wb_chain.h"

#include <algorithm>

namespace {

int baseJointKind(const std::string& name) {
    if (name == "base_x_joint") return 0;
    if (name == "base_y_joint") return 1;
    if (name == "base_yaw_joint") return 2;
    return -1;
}

int gripperJointKind(const std::string& name) {
    for (size_t i = 0; i < kGripperJointNames.size(); ++i) {
        if (name == kGripperJointNames[i]) return static_cast<int>(i);
    }
    return -1;
}

double weightOrBack(const std::vector<double>& weights, int index, double fallback) {
    if (weights.empty()) return fallback;
    if (index < static_cast<int>(weights.size())) return weights[static_cast<size_t>(index)];
    return weights.back();
}

}  // namespace

mpc_base::MpcWeights WbMpcProblemBuilder::buildWeights(
    const std::vector<std::string>& qp_joint_order,
    int horizon) const {
    const int N = std::max(1, horizon);
    const int nx = static_cast<int>(qp_joint_order.size());
    const int nu = nx;

    auto weightRChassis = [&](int idx) {
        return weightOrBack(params_.wb_chassis_matrix_r, idx, 1.0);
    };
    auto weightRdChassis = [&](int idx) {
        return weightOrBack(params_.wb_chassis_matrix_rd, idx, 0.1);
    };
    auto weightRArm = [&](int idx) {
        return weightOrBack(params_.wb_arm_matrix_r, idx, 1.0);
    };
    auto weightRdArm = [&](int idx) {
        return weightOrBack(params_.wb_arm_matrix_rd, idx, 0.1);
    };
    auto weightQChassis = [&](int idx) {
        return weightOrBack(params_.wb_chassis_matrix_q, idx, 1.0);
    };
    auto weightQArm = [&](int idx) {
        return weightOrBack(params_.wb_arm_matrix_q, idx, 1.0);
    };

    mpc_base::MpcWeights w;
    w.R.resize(nu);
    w.Rd.resize(nu);

    const bool use_per_step = params_.wb_gripper_enable_staged;
    if (use_per_step) {
        w.Q_per_step.resize(static_cast<size_t>(N));

        auto selectGripperWeight = [&](int k) -> double {
            const auto& boundaries = params_.wb_gripper_stage_boundaries;
            if (boundaries.size() != 2) {
                return params_.wb_gripper_matrix_q.empty()
                    ? 1000000.0 : params_.wb_gripper_matrix_q[0];
            }
            const int a = boundaries[0];
            const int b = boundaries[1];
            if (k < a) {
                return params_.wb_gripper_matrix_q_stage_0.empty()
                    ? 1000000.0 : params_.wb_gripper_matrix_q_stage_0[0];
            }
            if (k < b) {
                return params_.wb_gripper_matrix_q_stage_1.empty()
                    ? 1000000.0 : params_.wb_gripper_matrix_q_stage_1[0];
            }
            return params_.wb_gripper_matrix_q_stage_2.empty()
                ? 1000000.0 : params_.wb_gripper_matrix_q_stage_2[0];
        };

        for (int k = 0; k < N; ++k) {
            w.Q_per_step[static_cast<size_t>(k)] = Eigen::VectorXd::Zero(nx);
            int arm_sub = 0;
            for (int i = 0; i < nx; ++i) {
                const auto& joint_name = qp_joint_order[static_cast<size_t>(i)];
                const int bk = baseJointKind(joint_name);
                const int gk = gripperJointKind(joint_name);
                if (bk >= 0) {
                    w.Q_per_step[static_cast<size_t>(k)](i) = weightQChassis(bk);
                } else if (gk >= 0) {
                    w.Q_per_step[static_cast<size_t>(k)](i) = selectGripperWeight(k);
                } else {
                    const bool is_terminal = (k == N - 1);
                    const bool has_arm_terminal = !params_.wb_arm_matrix_q_terminal.empty();
                    if (is_terminal && has_arm_terminal) {
                        const int idx = arm_sub;
                        w.Q_per_step[static_cast<size_t>(k)](i) =
                            idx < static_cast<int>(params_.wb_arm_matrix_q_terminal.size())
                                ? params_.wb_arm_matrix_q_terminal[static_cast<size_t>(idx)]
                                : params_.wb_arm_matrix_q_terminal.back();
                    } else {
                        w.Q_per_step[static_cast<size_t>(k)](i) = weightQArm(arm_sub);
                    }
                    ++arm_sub;
                }
            }
        }
        // Required by mpc_base even when per-step Q is active.
        w.Q = Eigen::VectorXd::Ones(nx);
        w.Q_terminal = Eigen::VectorXd::Ones(nx);
    } else {
        w.Q.resize(nx);
        auto getGripperQ = [&]() -> double {
            return params_.wb_gripper_matrix_q.empty()
                ? 1.0 : params_.wb_gripper_matrix_q[0];
        };
        int arm_sub = 0;
        for (int i = 0; i < nx; ++i) {
            const int bk = baseJointKind(qp_joint_order[static_cast<size_t>(i)]);
            const int gk = gripperJointKind(qp_joint_order[static_cast<size_t>(i)]);
            if (bk >= 0) {
                w.Q(i) = weightQChassis(bk);
            } else if (gk >= 0) {
                w.Q(i) = getGripperQ();
            } else {
                w.Q(i) = weightQArm(arm_sub++);
            }
        }

        const bool has_arm_terminal = !params_.wb_arm_matrix_q_terminal.empty();
        const bool has_gripper_terminal = !params_.wb_gripper_matrix_q_terminal.empty();
        if (has_arm_terminal || has_gripper_terminal) {
            auto weightQTerminalArm = [&](int idx) -> double {
                if (!has_arm_terminal) return 1.0;
                if (idx < static_cast<int>(params_.wb_arm_matrix_q_terminal.size())) {
                    return params_.wb_arm_matrix_q_terminal[static_cast<size_t>(idx)];
                }
                return params_.wb_arm_matrix_q_terminal.back();
            };
            auto getGripperQTerminal = [&]() -> double {
                return has_gripper_terminal
                    ? params_.wb_gripper_matrix_q_terminal[0] : 1.0;
            };
            w.Q_terminal.resize(nx);
            arm_sub = 0;
            for (int i = 0; i < nx; ++i) {
                const int bk = baseJointKind(qp_joint_order[static_cast<size_t>(i)]);
                const int gk = gripperJointKind(qp_joint_order[static_cast<size_t>(i)]);
                if (bk >= 0) {
                    w.Q_terminal(i) = w.Q(i);
                } else if (gk >= 0) {
                    w.Q_terminal(i) = has_gripper_terminal
                        ? getGripperQTerminal() : w.Q(i);
                } else {
                    w.Q_terminal(i) = has_arm_terminal
                        ? weightQTerminalArm(arm_sub++) : w.Q(i);
                }
            }
        }
    }

    auto getGripperR = [&]() -> double {
        return params_.wb_gripper_matrix_r.empty()
            ? 1.0 : params_.wb_gripper_matrix_r[0];
    };
    auto getGripperRd = [&]() -> double {
        return params_.wb_gripper_matrix_rd.empty()
            ? 1.0 : params_.wb_gripper_matrix_rd[0];
    };
    int arm_sub = 0;
    for (int i = 0; i < nu; ++i) {
        const int bk = baseJointKind(qp_joint_order[static_cast<size_t>(i)]);
        const int gk = gripperJointKind(qp_joint_order[static_cast<size_t>(i)]);
        if (bk >= 0) {
            w.R(i) = weightRChassis(bk);
            w.Rd(i) = weightRdChassis(bk);
        } else if (gk >= 0) {
            w.R(i) = getGripperR();
            w.Rd(i) = getGripperRd();
        } else {
            w.R(i) = weightRArm(arm_sub);
            w.Rd(i) = weightRdArm(arm_sub);
            ++arm_sub;
        }
    }
    return w;
}

void WbMpcProblemBuilder::reshapeReferences(
    const Eigen::VectorXd& state_reference,
    const Eigen::VectorXd& control_reference,
    int horizon,
    int state_dim,
    Eigen::MatrixXd& state_matrix,
    Eigen::MatrixXd& control_matrix) const {
    // The solver consumes one state/control column per horizon step. Keep the
    // original flat-vector ordering and dimensions used by WbChain.
    state_matrix.resize(state_dim, horizon);
    control_matrix.resize(state_dim, horizon);
    for (int k = 0; k < horizon; ++k) {
        state_matrix.col(k) = state_reference.segment(k * state_dim, state_dim);
        control_matrix.col(k) = control_reference.segment(k * state_dim, state_dim);
    }
}
