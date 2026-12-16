//
// Created by robot on 2025/12/21.
//

#include "common/robot_model/transform_utils.h"

#include <cmath>
#include <tuple>

 std::pair<Eigen::Matrix4f, float> vectorToPoseMatrix(const Eigen::VectorXf& vec) {
     // 检查输入向量维度
     if (vec.size() != 8) {
         throw std::invalid_argument("Input vector must have 7 dimensions");
     }

     // 提取四元数分量 [qw, qx, qy, qz]
     float qw = vec(0);
     float qx = vec(1);
     float qy = vec(2);
     float qz = vec(3);

     // 提取位置分量 [x, y, z]
     float x = vec(4);
     float y = vec(5);
     float z = vec(6);

     // 创建四元数对象（Eigen的Quaternionf构造函数顺序是 w, x, y, z）
     Eigen::Quaternionf q(qw, qx, qy, qz);

     // 归一化四元数
     q.normalize();

     // 将四元数转换为旋转矩阵
     Eigen::Matrix3f rotation = q.toRotationMatrix();

     // 构建4x4齐次变换矩阵
     Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();

     // 填充旋转部分（左上角3x3）
     pose.block<3, 3>(0, 0) = rotation;

     // 填充平移部分（右上角3x1）
     pose(0, 3) = x;
     pose(1, 3) = y;
     pose(2, 3) = z;

     /* gripper */
     float gripper_cmd = vec(7);

     return {pose, gripper_cmd};
 }

std::pair<float, float> bodyWaistRotationToPitchYaw(const Eigen::Matrix4f& bodyTwaist) {
    const Eigen::Matrix3f rotation = bodyTwaist.block<3, 3>(0, 0);

    const float pitch = std::atan2(rotation(0, 2), rotation(2, 2));
    const float yaw = -std::atan2(rotation(1, 0), rotation(1, 1));

    return {pitch, yaw};
}

std::tuple<float, float, float> bodyWaistRotationToRollPitchYaw(const Eigen::Matrix4f& bodyTwaist) {
    const Eigen::Matrix3f R = bodyTwaist.block<3, 3>(0, 0);
    // ZYX intrinsic Euler angles: R = Rz(yaw) * Ry(pitch) * Rx(roll)
    // （与 kinematic.cpp 中 forward() 的物流版旋转合成顺序保持一致）
    const float pitch = std::asin(-R(2, 0));
    const float roll = std::atan2(R(2, 1), R(2, 2));
    const float yaw = std::atan2(R(1, 0), R(0, 0));
    return {roll, pitch, yaw};
}
