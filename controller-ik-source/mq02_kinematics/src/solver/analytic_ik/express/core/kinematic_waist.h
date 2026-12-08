// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include "common/analytic_feedback_geometry.h"
#include <string>
#include <yaml-cpp/yaml.h>
#include <vector>
#include <Eigen/Dense>
#include "waist_heuristic_sample.h"
#include "waist_motion_sampling.h"

namespace ik::express_core {
//
// Created by robot on 2025/12/16.
//



enum class WaistType { kLift, kRotation };

class WaistKinematic {
public:
    ik::WaistFeedbackGeometry feedbackGeometry() const;
  WaistKinematic(
    const std::string & yamlFilePath, float leftOffset = 0.0f, float rightOffset = 0.0f) {
    init(yamlFilePath);
    setShoulderOffsets(leftOffset, rightOffset);
  }

    WaistKinematic(const YAML::Node& config, float leftOffset = 0, float rightOffset = 0) {
        init(config);
        setShoulderOffsets(leftOffset, rightOffset);
    }

  // Postmultiply each raw shoulder frame by its local Ry mounting rotation.
  // Repeated calls replace the offsets rather than accumulating rotations.
  void setShoulderOffsets(float leftOffset, float rightOffset);

  void forward(
    float & baseX, float & baseY, float & baseYaw,
    float & height, float & pitch, float & yaw,
    Eigen::Matrix4f & leftBodyTshoulder,
    Eigen::Matrix4f & rightBodyTshoulder,
    Eigen::Matrix4f & bodyTwaist);

  // Per-instance limits used by offline tools. Existing nodes keep YAML limits
  // unless they explicitly call this method.
  bool setRuntimeWaistLimits(
    float heightLower, float heightUpper,
    float pitchLower, float pitchUpper,
    float yawLower, float yawUpper);

  void forward(
    float & height, float & pitch, float & yaw,
    Eigen::Matrix4f & leftBodyTshoulder,
    Eigen::Matrix4f & rightBodyTshoulder,
    Eigen::Matrix4f & bodyTwaist);

private:
  void init(const std::string & yamlFilePath);
    void init(const YAML::Node& config);

  Eigen::Matrix4f leftWaistTshoulder;   // left shoulder 在 waist 中的固定坐标系
  Eigen::Matrix4f rightWaistTshoulder;   // right shoulder 在 waist 中的固定坐标系
  Eigen::Matrix4f rawLeftWaistTshoulder;
  Eigen::Matrix4f rawRightWaistTshoulder;

  float baseXLowerBound = 0.0f;
  float baseXUpperBound = 0.0f;
  float baseXSearchLowerBound = 0.0f;
  float baseXSearchUpperBound = 0.0f;
  float baseXSearchStep = 0.05f;

  float baseYLowerBound = 0.0f;
  float baseYUpperBound = 0.0f;
  float baseYSearchLowerBound = 0.0f;
  float baseYSearchUpperBound = 0.0f;
  float baseYSearchStep = 0.05f;

  float baseYawLowerBound = 0.0f;
  float baseYawUpperBound = 0.0f;
  float baseYawSearchLowerBound = 0.0f;
  float baseYawSearchUpperBound = 0.0f;
  float baseYawSearchStep = 0.05f;

  float heightLowerBound = 0.0f;
  float heightUpperBound = 0.0f;
  float heightSearchLowerBound = 0.0f;
  float heightSearchUpperBound = 0.0f;
  float heightSearchStep = 0.05f;

  float pitchLowerBound = 0.0f;
  float pitchUpperBound = 0.0f;
  float pitchSearchLowerBound = 0.0f;
  float pitchSearchUpperBound = 0.0f;
  float pitchSearchStep = 0.1f;

  float yawLowerBound = 0.0f;
  float yawUpperBound = 0.0f;
  float yawSearchLowerBound = 0.0f;
  float yawSearchUpperBound = 0.0f;
  float yawSearchStep = 0.1f;

  int maxWaistSample = 100;
  bool parallelWaistSampling = false;
  int waistSamplingWorkers = 4;

  float baseLinkZWaist = 0.0f;
  float baseLinkXWaist = 0.0f;
  float pitchRollAxisDistance = 0.0f;
  WaistType waistType = WaistType::kLift;

public:
  // A runtime whose wire format has no chassis slots can restrict its own
  // model instance. Sampling/scoring and other model instances are unchanged.
  void fixRuntimeChassis() {
    baseXLowerBound = baseXUpperBound = 0.0f;
    baseYLowerBound = baseYUpperBound = 0.0f;
    baseYawLowerBound = baseYawUpperBound = 0.0f;
    baseXSearchLowerBound = baseXSearchUpperBound = 0.0f;
    baseYSearchLowerBound = baseYSearchUpperBound = 0.0f;
    baseYawSearchLowerBound = baseYawSearchUpperBound = 0.0f;
  }
  bool isRotationWaist() const { return waistType == WaistType::kRotation; }
  // Existing height/pitch/yaw fields are Waist1/2/3 slots. Rotation models
  // carry yaw/pitch/roll (rad); lift models carry height(m)/pitch/yaw(rad).
  float getBaseXLowerBound() const {return baseXLowerBound;}
  float getBaseXUpperBound() const {return baseXUpperBound;}
  float getBaseXSearchLowerBound() const {return baseXSearchLowerBound;}
  float getBaseXSearchUpperBound() const {return baseXSearchUpperBound;}
  float getBaseXSearchStep() const {return baseXSearchStep;}
  float getBaseYLowerBound() const {return baseYLowerBound;}
  float getBaseYUpperBound() const {return baseYUpperBound;}
  float getBaseYSearchLowerBound() const {return baseYSearchLowerBound;}
  float getBaseYSearchUpperBound() const {return baseYSearchUpperBound;}
  float getBaseYSearchStep() const {return baseYSearchStep;}
  float getBaseYawLowerBound() const {return baseYawLowerBound;}
  float getBaseYawUpperBound() const {return baseYawUpperBound;}
  float getBaseYawSearchLowerBound() const {return baseYawSearchLowerBound;}
  float getBaseYawSearchUpperBound() const {return baseYawSearchUpperBound;}
  float getBaseYawSearchStep() const {return baseYawSearchStep;}
  float getHeightLowerBound() const {return heightLowerBound;}
  float getHeightUpperBound() const {return heightUpperBound;}
  float getHeightSearchLowerBound() const {return heightSearchLowerBound;}
  float getHeightSearchUpperBound() const {return heightSearchUpperBound;}
  float getHeightSearchStep() const {return heightSearchStep;}
  float getPitchLowerBound() const {return pitchLowerBound;}
  float getPitchUpperBound() const {return pitchUpperBound;}
  float getPitchSearchLowerBound() const {return pitchSearchLowerBound;}
  float getPitchSearchUpperBound() const {return pitchSearchUpperBound;}
  float getPitchSearchStep() const {return pitchSearchStep;}
  float getYawLowerBound() const {return yawLowerBound;}
  float getYawUpperBound() const {return yawUpperBound;}
  float getYawSearchLowerBound() const {return yawSearchLowerBound;}
  float getYawSearchUpperBound() const {return yawSearchUpperBound;}
  float getYawSearchStep() const {return yawSearchStep;}
  int getMaxWaistSample() const {return maxWaistSample;}
  bool parallelWaistSamplingEnabled() const { return parallelWaistSampling; }
  int getWaistSamplingWorkers() const { return waistSamplingWorkers; }
  bool yawMidpointUsesMeasuredWrists() const { return yawMidpointUsesMeasuredWrists_; }
  bool yawTargetFromHandMidpoint() const { return yawTargetFromHandMidpoint_; }
  const whole_body::WaistMotionConfig& getWaistMotionConfig() const { return waistMotion; }
  const whole_body::WaistTargetDynamicConfig& getWaistTargetDynamicConfig() const
  {
    return waistTargetDynamic;
  }
  const std::array<Eigen::Vector3f, 2>& getZeroWaistShoulderPositions() const
  {
    return zeroWaistShoulders;
  }
  const whole_body::WaistHeuristicWeights & getWaistHeuristicWeights() const
  {
    return waistHeuristicWeights;
  }
  const whole_body::WaistHeuristicTargets & getWaistHeuristicTargets() const
  {
    return waistHeuristicTargets;
  }

  std::vector < int > waistJointDirection;
  // waist joint names
  std::vector < std::string > waistJointName;

private:
  whole_body::WaistHeuristicWeights waistHeuristicWeights;
  whole_body::WaistTargetDynamicConfig waistTargetDynamic;
  whole_body::WaistMotionConfig waistMotion;
  std::array<Eigen::Vector3f, 2> zeroWaistShoulders;
  whole_body::WaistHeuristicTargets waistHeuristicTargets;
  bool yawTargetFromHandMidpoint_ = false;
  bool yawMidpointUsesMeasuredWrists_ = false;
};
}  // namespace ik::express_core
