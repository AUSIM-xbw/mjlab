//
// Created by robot on 2025/12/17.
//

#ifndef UTIL_H
#define UTIL_H
#include <fstream>
#include <casadi/casadi.hpp>
#include <Eigen/Dense>

casadi::DM eigenToCasadi(const Eigen::MatrixXf& eigen_mat) {
    // 获取矩阵维度
    int rows = eigen_mat.rows();
    int cols = eigen_mat.cols();

    // 创建 casadi::DM 矩阵
    casadi::DM casadi_mat(rows, cols);

    // 将 Eigen 矩阵数据复制到 casadi::DM
    // Eigen 默认是列优先存储，casadi::DM 也是列优先
    std::vector<double> data(rows * cols);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            data[j * rows + i] = static_cast<double>(eigen_mat(i, j));
        }
    }

    casadi_mat = casadi::DM::reshape(casadi::DM(data), rows, cols);

    return casadi_mat;
}

Eigen::MatrixXf casadiToEigen(const casadi::DM& casadi_mat) {
    // 获取矩阵维度
    int rows = casadi_mat.rows();
    int cols = casadi_mat.columns();

    // 创建 Eigen 矩阵
    Eigen::MatrixXf eigen_mat(rows, cols);

    // 将 casadi::DM 数据复制到 Eigen 矩阵
    std::vector<double> data = casadi_mat.get_elements();

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            eigen_mat(i, j) = static_cast<float>(data[j * rows + i]);
        }
    }

    return eigen_mat;
}


#endif //UTIL_H
