//
// Created by robot on 2025/12/16.
//

#ifndef TRANSFORM_H
#define TRANSFORM_H

#include <Eigen/Geometry>
#include <Eigen/Dense>
#include <tuple>

std::pair<Eigen::Matrix4f, float> vectorToPoseMatrix(const Eigen::VectorXf& vec);

// MQ02 waist forward uses bodyTwaist = T * Roty(pitch) * Rotz(yaw).
// This extracts the matching pitch/yaw pair from the target rotation.
std::pair<float, float> bodyWaistRotationToPitchYaw(const Eigen::Matrix4f& bodyTwaist);

// 物流版腰部：从 bodyTwaist 提取 Rotz(yaw)*Roty(pitch)*Rotx(roll) 的 ZYX intrinsic Euler 角
// （对应 Waist1=yaw, Waist2=pitch, Waist3=roll），返回顺序仍是 (roll, pitch, yaw)。
// 必须与 WaistKinematic::forward() 的 rotation 分支组合顺序保持一致，
// 否则正解/反解不是同一个旋转，回归测试 bodyWaistRollPitchYawRoundTripsThroughForward 锁定。
std::tuple<float, float, float> bodyWaistRotationToRollPitchYaw(const Eigen::Matrix4f& bodyTwaist);


#endif //TRANSFORM_H
