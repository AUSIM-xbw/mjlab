//
// Created by robot on 2025/12/16.
//

#ifndef TRANSFORM_H
#define TRANSFORM_H

#include <Eigen/Dense>

Eigen::Matrix4f transform(const Eigen::Matrix4f& wT1, const Eigen::Matrix4f& wT2) {
    return wT1.inverse() * wT2;
}

#endif //TRANSFORM_H
