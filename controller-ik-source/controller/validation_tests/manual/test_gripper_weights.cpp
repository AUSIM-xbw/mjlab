#include <iostream>
#include <vector>
#include <string>
#include <cassert>

// 模拟 gripper_kind 和 base_kind 函数
int base_kind(const std::string& n) {
    if (n == "base_x_joint") return 0;
    if (n == "base_y_joint") return 1;
    if (n == "base_yaw_joint") return 2;
    return -1;
}

int gripper_kind(const std::string& n) {
    if (n == "Lgripper_Joint") return 0;
    if (n == "Rgripper_Joint") return 1;
    return -1;
}

// 模拟权重参数
struct WeightParams {
    std::vector<double> wb_chassis_matrix_q = {100.0, 100.0, 10.0};
    std::vector<double> wb_arm_matrix_q = {10.0};
    std::vector<double> wb_gripper_matrix_q = {5.0};
    std::vector<double> wb_gripper_matrix_q_terminal = {30.0};
    std::vector<double> wb_arm_matrix_q_terminal = {50.0};
};

// 测试用例 1：完整关节列表（底盘 + 手臂 + 夹爪）
void test_case_1_full_joints() {
    std::cout << "\n=== Test Case 1: 完整关节列表 ===\n";

    std::vector<std::string> qp_joint_order = {
        "base_x_joint", "base_y_joint", "base_yaw_joint",  // 底盘
        "Waist1_Joint", "Waist2_Joint",                     // 手臂
        "Larm1_Joint", "Larm2_Joint",
        "Lgripper_Joint", "Rgripper_Joint",                 // 夹爪
        "Head1_Joint"                                        // 头部
    };

    WeightParams p;
    int nx = qp_joint_order.size();
    std::vector<double> Q(nx);

    // 权重分配逻辑
    int arm_sub = 0;
    for (int i = 0; i < nx; ++i) {
        const int bk = base_kind(qp_joint_order[i]);
        const int gk = gripper_kind(qp_joint_order[i]);

        if (bk >= 0) {
            Q[i] = p.wb_chassis_matrix_q[bk];
            std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q=" << Q[i] << " (chassis)\n";
        } else if (gk >= 0) {
            Q[i] = p.wb_gripper_matrix_q[0];
            std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q=" << Q[i] << " (gripper)\n";
        } else {
            Q[i] = (arm_sub < (int)p.wb_arm_matrix_q.size()) ? p.wb_arm_matrix_q[arm_sub] : p.wb_arm_matrix_q.back();
            std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q=" << Q[i] << " (arm, arm_sub=" << arm_sub << ")\n";
            ++arm_sub;
        }
    }

    // 验证
    assert(Q[0] == 100.0);  // base_x
    assert(Q[1] == 100.0);  // base_y
    assert(Q[2] == 10.0);   // base_yaw
    assert(Q[3] == 10.0);   // Waist1 (arm_sub=0)
    assert(Q[4] == 10.0);   // Waist2 (arm_sub=1, 用 back())
    assert(Q[5] == 10.0);   // Larm1 (arm_sub=2, 用 back())
    assert(Q[6] == 10.0);   // Larm2 (arm_sub=3, 用 back())
    assert(Q[7] == 5.0);    // Lgripper (gripper)
    assert(Q[8] == 5.0);    // Rgripper (gripper)
    assert(Q[9] == 10.0);   // Head1 (arm_sub=4, 用 back())

    std::cout << "✅ Test Case 1 通过！\n";
}

// 测试用例 2：无底盘（arm-only 轨迹）
void test_case_2_no_chassis() {
    std::cout << "\n=== Test Case 2: 无底盘 (arm-only) ===\n";

    std::vector<std::string> qp_joint_order = {
        "Waist1_Joint", "Waist2_Joint",
        "Larm1_Joint",
        "Lgripper_Joint", "Rgripper_Joint",
        "Head1_Joint"
    };

    WeightParams p;
    int nx = qp_joint_order.size();
    std::vector<double> Q(nx);

    int arm_sub = 0;
    for (int i = 0; i < nx; ++i) {
        const int bk = base_kind(qp_joint_order[i]);
        const int gk = gripper_kind(qp_joint_order[i]);

        if (bk >= 0) {
            Q[i] = p.wb_chassis_matrix_q[bk];
        } else if (gk >= 0) {
            Q[i] = p.wb_gripper_matrix_q[0];
            std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q=" << Q[i] << " (gripper)\n";
        } else {
            Q[i] = (arm_sub < (int)p.wb_arm_matrix_q.size()) ? p.wb_arm_matrix_q[arm_sub] : p.wb_arm_matrix_q.back();
            std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q=" << Q[i] << " (arm, arm_sub=" << arm_sub << ")\n";
            ++arm_sub;
        }
    }

    // 验证：arm_sub 从 0 开始，gripper 不占用 arm 索引
    assert(Q[0] == 10.0);  // Waist1 (arm_sub=0)
    assert(Q[1] == 10.0);  // Waist2 (arm_sub=1, 用 back())
    assert(Q[2] == 10.0);  // Larm1 (arm_sub=2, 用 back())
    assert(Q[3] == 5.0);   // Lgripper (gripper)
    assert(Q[4] == 5.0);   // Rgripper (gripper)
    assert(Q[5] == 10.0);  // Head1 (arm_sub=3, 用 back())

    std::cout << "✅ Test Case 2 通过！arm_sub 索引正确（gripper 不占用）\n";
}

// 测试用例 3：只有一个夹爪
void test_case_3_single_gripper() {
    std::cout << "\n=== Test Case 3: 只有一个夹爪 ===\n";

    std::vector<std::string> qp_joint_order = {
        "Waist1_Joint",
        "Lgripper_Joint",  // 只有左夹爪
        "Head1_Joint"
    };

    WeightParams p;
    int nx = qp_joint_order.size();
    std::vector<double> Q(nx);

    int arm_sub = 0;
    for (int i = 0; i < nx; ++i) {
        const int bk = base_kind(qp_joint_order[i]);
        const int gk = gripper_kind(qp_joint_order[i]);

        if (bk >= 0) {
            Q[i] = p.wb_chassis_matrix_q[bk];
        } else if (gk >= 0) {
            Q[i] = p.wb_gripper_matrix_q[0];
            std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q=" << Q[i] << " (gripper)\n";
        } else {
            Q[i] = (arm_sub < (int)p.wb_arm_matrix_q.size()) ? p.wb_arm_matrix_q[arm_sub] : p.wb_arm_matrix_q.back();
            std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q=" << Q[i] << " (arm, arm_sub=" << arm_sub << ")\n";
            ++arm_sub;
        }
    }

    assert(Q[0] == 10.0);  // Waist1 (arm)
    assert(Q[1] == 5.0);   // Lgripper (gripper)
    assert(Q[2] == 10.0);  // Head1 (arm)

    std::cout << "✅ Test Case 3 通过！单个夹爪正确处理\n";
}

// 测试用例 4：无夹爪
void test_case_4_no_gripper() {
    std::cout << "\n=== Test Case 4: 无夹爪 ===\n";

    std::vector<std::string> qp_joint_order = {
        "base_x_joint", "base_y_joint", "base_yaw_joint",
        "Waist1_Joint", "Larm1_Joint", "Head1_Joint"
    };

    WeightParams p;
    int nx = qp_joint_order.size();
    std::vector<double> Q(nx);

    int arm_sub = 0;
    for (int i = 0; i < nx; ++i) {
        const int bk = base_kind(qp_joint_order[i]);
        const int gk = gripper_kind(qp_joint_order[i]);

        if (bk >= 0) {
            Q[i] = p.wb_chassis_matrix_q[bk];
            std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q=" << Q[i] << " (chassis)\n";
        } else if (gk >= 0) {
            Q[i] = p.wb_gripper_matrix_q[0];
        } else {
            Q[i] = (arm_sub < (int)p.wb_arm_matrix_q.size()) ? p.wb_arm_matrix_q[arm_sub] : p.wb_arm_matrix_q.back();
            std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q=" << Q[i] << " (arm, arm_sub=" << arm_sub << ")\n";
            ++arm_sub;
        }
    }

    assert(Q[0] == 100.0);  // base_x
    assert(Q[1] == 100.0);  // base_y
    assert(Q[2] == 10.0);   // base_yaw
    assert(Q[3] == 10.0);   // Waist1
    assert(Q[4] == 10.0);   // Larm1
    assert(Q[5] == 10.0);   // Head1

    std::cout << "✅ Test Case 4 通过！无夹爪场景正常工作\n";
}

// 测试用例 5：Q_terminal 逻辑
void test_case_5_q_terminal() {
    std::cout << "\n=== Test Case 5: Q_terminal 逻辑 ===\n";

    std::vector<std::string> qp_joint_order = {
        "base_x_joint",
        "Waist1_Joint",
        "Lgripper_Joint",
        "Head1_Joint"
    };

    WeightParams p;
    int nx = qp_joint_order.size();
    std::vector<double> Q(nx), Q_terminal(nx);

    bool has_arm_terminal = !p.wb_arm_matrix_q_terminal.empty();
    bool has_gripper_terminal = !p.wb_gripper_matrix_q_terminal.empty();

    std::cout << "  has_arm_terminal: " << has_arm_terminal << "\n";
    std::cout << "  has_gripper_terminal: " << has_gripper_terminal << "\n";

    // 先构建普通 Q
    int arm_sub = 0;
    for (int i = 0; i < nx; ++i) {
        const int bk = base_kind(qp_joint_order[i]);
        const int gk = gripper_kind(qp_joint_order[i]);

        if (bk >= 0) {
            Q[i] = p.wb_chassis_matrix_q[bk];
        } else if (gk >= 0) {
            Q[i] = p.wb_gripper_matrix_q[0];
        } else {
            Q[i] = p.wb_arm_matrix_q[0];
            ++arm_sub;
        }
    }

    // 构建 Q_terminal
    arm_sub = 0;
    for (int i = 0; i < nx; ++i) {
        const int bk = base_kind(qp_joint_order[i]);
        const int gk = gripper_kind(qp_joint_order[i]);

        if (bk >= 0) {
            Q_terminal[i] = Q[i];  // 底盘复用 Q
            std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q_terminal=" << Q_terminal[i] << " (chassis, 复用Q)\n";
        } else if (gk >= 0) {
            if (has_gripper_terminal) {
                Q_terminal[i] = p.wb_gripper_matrix_q_terminal[0];
                std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q_terminal=" << Q_terminal[i] << " (gripper terminal)\n";
            } else {
                Q_terminal[i] = Q[i];
                std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q_terminal=" << Q_terminal[i] << " (gripper, 回退到Q)\n";
            }
        } else {
            if (has_arm_terminal) {
                Q_terminal[i] = p.wb_arm_matrix_q_terminal[0];
                std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q_terminal=" << Q_terminal[i] << " (arm terminal)\n";
                ++arm_sub;
            } else {
                Q_terminal[i] = Q[i];
                std::cout << "  [" << i << "] " << qp_joint_order[i] << " -> Q_terminal=" << Q_terminal[i] << " (arm, 回退到Q)\n";
                ++arm_sub;
            }
        }
    }

    assert(Q_terminal[0] == 100.0);  // base_x 复用 Q
    assert(Q_terminal[1] == 50.0);   // Waist1 用 arm terminal
    assert(Q_terminal[2] == 30.0);   // Lgripper 用 gripper terminal
    assert(Q_terminal[3] == 50.0);   // Head1 用 arm terminal

    std::cout << "✅ Test Case 5 通过！Q_terminal 逻辑正确\n";
}

int main() {
    std::cout << "========================================\n";
    std::cout << "夹爪独立权重功能测试\n";
    std::cout << "========================================\n";

    try {
        test_case_1_full_joints();
        test_case_2_no_chassis();
        test_case_3_single_gripper();
        test_case_4_no_gripper();
        test_case_5_q_terminal();

        std::cout << "\n========================================\n";
        std::cout << "🎉 所有测试通过！\n";
        std::cout << "========================================\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n❌ 测试失败: " << e.what() << "\n";
        return 1;
    }
}
