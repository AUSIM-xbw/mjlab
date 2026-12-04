#include "force_control/computed_torque_controller.h"
#include "force_control/forcectrl_processor.hpp"
#include <gtest/gtest.h>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <algorithm>
#include <cmath>

using namespace force_control;
namespace {
std::vector<std::string> arms() {
  std::vector<std::string> out;
  for(char s:{'L','R'})for(int i=1;i<=7;++i)out.push_back(std::string(1,s)+"arm"+std::to_string(i)+"_Joint");
  return out;
}
const std::vector<std::string> context={"Waist1_Joint","Waist2_Joint","Waist3_Joint"};
class ComputedTorqueTest:public ::testing::Test {
 protected:
  void SetUp() override {
    model=std::make_shared<pinocchio::Model>();
    pinocchio::urdf::buildModel(FORCE_COUPLED_URDF,*model);
    for(auto& n:arms())gains[n]={25,10,20};
    input.q_actual=Eigen::VectorXd::Constant(14,.1);
    input.v_actual=Eigen::VectorXd::LinSpaced(14,-.3,.4);
    input.q_target=input.q_actual;
    input.v_target=input.v_actual;
    input.a_target=Eigen::VectorXd::Constant(14,.2);
    input.q_context=Eigen::Vector3d(.1,.2,.3);
    input.v_context=Eigen::Vector3d(.3,-.2,.1);
    input.a_context=Eigen::Vector3d(.1,.2,-.1);
  }
  void assemble(Eigen::VectorXd& q,Eigen::VectorXd& v,Eigen::VectorXd& a,
                const Eigen::VectorXd& corrected) {
    q=pinocchio::neutral(*model);
    v=Eigen::VectorXd::Zero(model->nv);a=v;
    const auto names=arms();
    for(std::size_t i=0;i<names.size();++i) {
      const auto& j=model->joints[model->getJointId(names[i])];
      q[j.idx_q()]=input.q_target[i];v[j.idx_v()]=input.v_target[i];a[j.idx_v()]=corrected[i];
    }
    for(int i=0;i<3;++i) {
      const auto& j=model->joints[model->getJointId(context[i])];
      q[j.idx_q()]=input.q_context[i];v[j.idx_v()]=input.v_context[i];a[j.idx_v()]=input.a_context[i];
    }
  }
  std::shared_ptr<pinocchio::Model> model;
  std::unordered_map<std::string,JointTrackingGains> gains;
  TorqueTrackingInput input;
};

TEST_F(ComputedTorqueTest, ZeroErrorMatchesIndependentFullModelRnea) {
  ComputedTorqueController core(model,arms(),context,gains);
  auto result=core.compute(input);ASSERT_TRUE(result.valid);
  Eigen::VectorXd q,v,a;assemble(q,v,a,input.a_target);
  pinocchio::Data data(*model);const Eigen::VectorXd expected=pinocchio::rnea(*model,data,q,v,a);
  const auto names=arms();
  for(std::size_t i=0;i<names.size();++i)
    EXPECT_NEAR(result.torque_unlimited[i],expected[model->joints[model->getJointId(names[i])].idx_v()],1e-11);
}

TEST_F(ComputedTorqueTest, FeedbackTorqueDifferenceEqualsTargetMassTimesAccelerationCorrection) {
  ComputedTorqueController core(model,arms(),context,gains);
  auto before=core.compute(input);ASSERT_TRUE(before.valid);
  // Keep target dynamics fixed and change only measured feedback.
  input.q_actual.array()-=.001;input.v_actual.array()+=.002;
  auto after=core.compute(input);ASSERT_TRUE(after.valid);
  Eigen::VectorXd q,v,a;assemble(q,v,a,input.a_target);
  pinocchio::Data data(*model);
  Eigen::MatrixXd mass=pinocchio::crba(*model,data,Eigen::Ref<const Eigen::VectorXd>(q));
  mass.triangularView<Eigen::StrictlyLower>()=mass.transpose().triangularView<Eigen::StrictlyLower>();
  auto delta=Eigen::VectorXd::Zero(model->nv).eval();
  const auto names=arms();
  for(std::size_t i=0;i<names.size();++i)
    delta[model->joints[model->getJointId(names[i])].idx_v()]=.005;
  const Eigen::VectorXd expected=mass*delta;
  for(std::size_t i=0;i<names.size();++i)
    EXPECT_NEAR(after.torque_unlimited[i]-before.torque_unlimited[i],
        expected[model->joints[model->getJointId(names[i])].idx_v()],1e-10);
}

TEST_F(ComputedTorqueTest, NonzeroErrorMatchesMassAndBiasAtTargetState) {
  input.q_target=Eigen::VectorXd::LinSpaced(14,-.25,.35);
  input.v_target=Eigen::VectorXd::LinSpaced(14,.8,-.6);
  ComputedTorqueController core(model,arms(),context,gains);
  const auto result=core.compute(input);ASSERT_TRUE(result.valid);
  const Eigen::VectorXd corrected=input.a_target+25*(input.q_target-input.q_actual)
                                              +10*(input.v_target-input.v_actual);
  ASSERT_LT(corrected.cwiseAbs().maxCoeff(),20.0);
  EXPECT_TRUE(result.a_command.isApprox(corrected,1e-12));
  Eigen::VectorXd q,v,a;assemble(q,v,a,corrected);
  pinocchio::Data data(*model);
  Eigen::MatrixXd mass=pinocchio::crba(*model,data,Eigen::Ref<const Eigen::VectorXd>(q));
  mass.triangularView<Eigen::StrictlyLower>()=mass.transpose().triangularView<Eigen::StrictlyLower>();
  const Eigen::VectorXd bias=pinocchio::nonLinearEffects(*model,data,q,v);
  const Eigen::VectorXd expected=mass*a+bias;
  const auto names=arms();
  for(std::size_t i=0;i<names.size();++i) {
    const auto& joint=model->joints[model->getJointId(names[i])];
    EXPECT_NEAR(result.torque_unlimited[i],expected[joint.idx_v()],1e-10);
    q[joint.idx_q()]=input.q_actual[i];v[joint.idx_v()]=input.v_actual[i];
  }
  const Eigen::VectorXd old_torque=pinocchio::rnea(*model,data,q,v,a);
  double old_difference=0;
  for(const auto& name:names) {
    const auto index=model->joints[model->getJointId(name)].idx_v();
    old_difference+=std::abs(expected[index]-old_torque[index]);
  }
  EXPECT_GT(old_difference,.01);  // Fixture must distinguish the old law.
}

TEST_F(ComputedTorqueTest, ZeroFeedbackGainsMakeTorqueIndependentOfMeasuredState) {
  for(auto& entry:gains) { entry.second.kp=0;entry.second.kd=0; }
  ComputedTorqueController core(model,arms(),context,gains);
  const auto before=core.compute(input);ASSERT_TRUE(before.valid);
  input.q_actual.array()+=.3;input.v_actual.array()-=.7;
  const auto after=core.compute(input);ASSERT_TRUE(after.valid);
  EXPECT_TRUE(after.torque_unlimited.isApprox(before.torque_unlimited,1e-12));
}

TEST_F(ComputedTorqueTest, ContextVelocityAndAccelerationAffectArmTorque) {
  ComputedTorqueController core(model,arms(),context,gains);
  input.v_context.setZero();input.a_context.setZero();
  const auto stationary=core.compute(input);ASSERT_TRUE(stationary.valid);
  input.v_context=Eigen::Vector3d(1,2,3);
  const auto moving=core.compute(input);ASSERT_TRUE(moving.valid);
  EXPECT_GT((moving.torque_unlimited-stationary.torque_unlimited).norm(),.01);
  input.a_context=Eigen::Vector3d(1,2,3);
  const auto accelerating=core.compute(input);ASSERT_TRUE(accelerating.valid);
  EXPECT_GT((accelerating.torque_unlimited-moving.torque_unlimited).norm(),.01);
  input.a_context.resize(0);EXPECT_FALSE(core.compute(input).valid);
}

TEST_F(ComputedTorqueTest, ProcessorWritesEffortFromSeparateArmAndWaistRnea) {
  ForcectrlConfig config;
  config.enabled = config.computed_torque_enabled = config.waist_feedforward_enabled = true;
  config.dynamics_mode = "full_dynamics";
  config.urdf_path = FORCE_COUPLED_URDF;
  config.context_joints = context;
  config.dynamics_calibration_enabled = true;
  for (const auto& name : arms()) {
    config.joint_gains[name] = {0, 0, 20};
    const auto id = model->getJointId(name);
    const auto parameters = (1.2 * model->inertias[id].toDynamicParameters()).eval();
    auto& calibrated = config.inertial_parameters[name];
    std::copy_n(parameters.data(), calibrated.size(), calibrated.begin());
    model->inertias[id] = pinocchio::Inertia::FromDynamicParameters(parameters);
  }

  input.q_target = Eigen::VectorXd::LinSpaced(14, -0.30, 0.25);
  input.v_target = Eigen::VectorXd::LinSpaced(14, 0.60, -0.30);
  // Opposing shoulder accelerations exercise both signs of the effort cap.
  input.a_target[0] = 18.0;
  input.a_target[7] = -18.0;
  Eigen::VectorXd q_ref, dq_ref, ddq_ref;
  assemble(q_ref, dq_ref, ddq_ref, input.a_target);

  auto q_measured = pinocchio::neutral(*model).eval();
  Eigen::VectorXd dq_measured = Eigen::VectorXd::Zero(model->nv);
  const auto arm_names = arms();
  for (std::size_t i = 0; i < arm_names.size(); ++i) {
    const auto& joint = model->joints[model->getJointId(arm_names[i])];
    q_measured[joint.idx_q()] = input.q_actual[i];
    dq_measured[joint.idx_v()] = input.v_actual[i];
  }
  for (std::size_t i = 0; i < context.size(); ++i) {
    const auto& joint = model->joints[model->getJointId(context[i])];
    q_measured[joint.idx_q()] = -0.15 * (i + 1);
    dq_measured[joint.idx_v()] = 0.45 * (i + 1);
  }

  pinocchio::Data data(*model);
  const Eigen::VectorXd expected_waist =
      pinocchio::rnea(*model, data, q_ref, dq_ref, ddq_ref);

  sensor_msgs::msg::JointState measured, reference;
  measured.name = arm_names;
  measured.name.insert(measured.name.end(), context.begin(), context.end());
  for (const auto& name : measured.name) {
    const auto& joint = model->joints[model->getJointId(name)];
    measured.position.push_back(q_measured[joint.idx_q()]);
    measured.velocity.push_back(dq_measured[joint.idx_v()]);
  }
  reference.name.assign(measured.name.rbegin(), measured.name.rend());
  JointAccelerationFrame acceleration;
  acceleration.name = measured.name;
  for (const auto& name : acceleration.name) {
    acceleration.acceleration.push_back(ddq_ref[model->joints[model->getJointId(name)].idx_v()]);
  }
  for (const auto& name : reference.name) {
    const auto& joint = model->joints[model->getJointId(name)];
    reference.position.push_back(q_ref[joint.idx_q()]);
    reference.velocity.push_back(dq_ref[joint.idx_v()]);
    reference.effort.push_back(0.0);
  }

  constexpr std::int64_t now = 1'000'000'000;
  for (const bool use_target_waist : {false, true}) {
    config.use_target_waist_context = use_target_waist;
    auto q_arms = q_ref;
    auto dq_arms = dq_ref;
    auto ddq_arms = ddq_ref;
    for (const auto& name : context) {
      const auto& joint = model->joints[model->getJointId(name)];
      if (!use_target_waist) {
        q_arms[joint.idx_q()] = q_measured[joint.idx_q()];
        dq_arms[joint.idx_v()] = 0.0;
      }
      ddq_arms[joint.idx_v()] = 0.0;
    }
    const Eigen::VectorXd expected_arms =
        pinocchio::rnea(*model, data, q_arms, dq_arms, ddq_arms);

    for (const bool time_stamped : {false, true}) {
      SCOPED_TRACE(use_target_waist);
      SCOPED_TRACE(time_stamped);
      ForcectrlProcessor processor(config, [now] { return now; });
      processor.observeBodyState(measured);
      auto command = reference;
      BodyCmdAux aux;
      aux.acceleration = acceleration;
      if (time_stamped) {
        // The matching timed frame supplies acceleration when both are present.
        std::fill(aux.acceleration.acceleration.begin(), aux.acceleration.acceleration.end(), 0.0);
        aux.tracking_reference_required = true;
        aux.tracking_reference = ForceControlFrame{
            1, 1, now, now + 20'000'000, measured.name, {}, {}, acceleration.acceleration};
        for (const auto& name : measured.name) {
          const auto i = std::find(reference.name.begin(), reference.name.end(), name) -
              reference.name.begin();
          aux.tracking_reference->position.push_back(reference.position[i]);
          aux.tracking_reference->velocity.push_back(reference.velocity[i]);
        }
      }
      processor.process(command, aux);
      EXPECT_EQ(command.name, reference.name);
      EXPECT_EQ(command.position, reference.position);
      EXPECT_EQ(command.velocity, reference.velocity);
      ASSERT_EQ(command.effort.size(), command.name.size());
      for (std::size_t i = 0; i < command.name.size(); ++i) {
        const auto& name = command.name[i];
        const auto idx = model->joints[model->getJointId(name)].idx_v();
        const double limit = model->effortLimit[idx];
        const auto& expected = std::find(context.begin(), context.end(), name) != context.end()
            ? expected_waist : expected_arms;
        EXPECT_NEAR(command.effort[i], std::clamp(expected[idx], -limit, limit), 1e-11) << name;
      }
    }
  }
}
}  // namespace
