#include <gtest/gtest.h>

#include <array>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <set>
#include <vector>

#include <rcl/time.h>
#include <rclcpp/rclcpp.hpp>

#include "ddr_chain.h"

namespace
{
struct RecordedPiece {
  std::string phase;
  double duration = 0.0;
  std::array<double, 12> coefficients{};
};

struct RecordedTrajectory {
  std::string bag;
  int index = -1;
  double start_time = 0.0;
  bool piecewise = true;
  Eigen::Vector3d start = Eigen::Vector3d::Zero();
  bool has_r1 = false;
  double r1_end = 0.0;
  bool has_r2 = false;
  double r2_start = 0.0;
  std::vector<double> t_pts;
  std::vector<RecordedPiece> pieces;
  std::array<double, 12> legacy_boundary{};
  std::vector<Eigen::Vector2d> inner_points;
};

std::vector<std::string> splitCsv(const std::string & line)
{
  std::vector<std::string> fields;
  std::stringstream stream(line);
  std::string field;
  while (std::getline(stream, field, ',')) fields.push_back(field);
  return fields;
}

std::vector<RecordedTrajectory> loadFixture()
{
  std::ifstream input(CONTROLLER_0915_TRAJECTORY_FIXTURE);
  if (!input) throw std::runtime_error("cannot open 0915 controller fixture");
  std::vector<RecordedTrajectory> result;
  RecordedTrajectory * current = nullptr;
  std::string line;
  while (std::getline(input, line)) {
    const auto f = splitCsv(line);
    if (f.empty() || f[0] == "format") continue;
    if (f[0] == "trajectory") {
      result.emplace_back();
      current = &result.back();
      current->bag = f.at(1);
      current->index = std::stoi(f.at(2));
      current->start_time = std::stod(f.at(4));
      current->piecewise = f.at(5) == "piecewise";
      current->start << std::stod(f.at(6)), std::stod(f.at(7)), std::stod(f.at(8));
      current->has_r1 = std::stoi(f.at(9)) != 0;
      current->r1_end = std::stod(f.at(10));
      current->has_r2 = std::stoi(f.at(11)) != 0;
      current->r2_start = std::stod(f.at(12));
      const size_t t_count = static_cast<size_t>(std::stoul(f.at(14)));
      for (size_t i = 0; i < t_count; ++i) current->t_pts.push_back(std::stod(f.at(15 + i)));
    } else if (f[0] == "piece") {
      RecordedPiece piece;
      piece.phase = f.at(2);
      piece.duration = std::stod(f.at(3));
      for (size_t i = 0; i < piece.coefficients.size(); ++i) {
        piece.coefficients[i] = std::stod(f.at(4 + i));
      }
      current->pieces.push_back(piece);
    } else if (f[0] == "legacy_boundary") {
      for (size_t i = 0; i < current->legacy_boundary.size(); ++i) {
        current->legacy_boundary[i] = std::stod(f.at(1 + i));
      }
    } else if (f[0] == "inner") {
      current->inner_points.emplace_back(std::stod(f.at(1)), std::stod(f.at(2)));
    }
  }
  return result;
}

morphi_msgs::msg::NavPolyTraj::SharedPtr makeMessage(
  const RecordedTrajectory & source, const double rebased_start_time)
{
  auto msg = std::make_shared<morphi_msgs::msg::NavPolyTraj>();
  const double integral = std::floor(rebased_start_time);
  msg->traj_start_time.sec = static_cast<int32_t>(integral);
  msg->traj_start_time.nanosec = static_cast<uint32_t>(
    std::llround((rebased_start_time - integral) * 1.0e9));
  msg->start_position.x = source.start.x();
  msg->start_position.y = source.start.y();
  msg->start_position.z = source.start.z();
  msg->use_piecewise_minco = source.piecewise;
  msg->has_start_rotation = source.has_r1;
  msg->start_rotation_end_time = source.r1_end;
  msg->has_terminal_rotation = source.has_r2;
  msg->terminal_rotation_start_time = source.r2_start;
  msg->t_pts = source.t_pts;
  if (source.piecewise) {
    for (const auto & piece : source.pieces) {
      msg->piece_durations.push_back(piece.duration);
      msg->piece_coefficients.insert(
        msg->piece_coefficients.end(), piece.coefficients.begin(), piece.coefficients.end());
    }
  } else {
    const auto & b = source.legacy_boundary;
    msg->init_p.x = b[0]; msg->init_p.y = b[1];
    msg->init_v.x = b[2]; msg->init_v.y = b[3];
    msg->init_a.x = b[4]; msg->init_a.y = b[5];
    msg->tail_p.x = b[6]; msg->tail_p.y = b[7];
    msg->tail_v.x = b[8]; msg->tail_v.y = b[9];
    msg->tail_a.x = b[10]; msg->tail_a.y = b[11];
    for (const auto & point : source.inner_points) {
      geometry_msgs::msg::Vector3 p;
      p.x = point.x(); p.y = point.y();
      msg->innerpoints.push_back(p);
    }
  }
  return msg;
}

double polynomialDerivative(const std::array<double, 12> & c, int row, double t, int order)
{
  double value = 0.0;
  for (int column = 0; column < 6; ++column) {
    int power = 5 - column;
    double factor = 1.0;
    for (int i = 0; i < order; ++i) factor *= power--;
    if (power >= 0) value += c[static_cast<size_t>(row * 6 + column)] * factor * std::pow(t, power);
  }
  return value;
}

int phaseRank(const std::string & phase)
{
  static const std::map<std::string, int> ranks{{"R1", 0}, {"D1", 1}, {"M", 2}, {"D2", 3}, {"R2", 4}};
  return ranks.at(phase);
}

void setClock(const rclcpp::Clock::SharedPtr & clock, double seconds)
{
  ASSERT_EQ(rcl_set_ros_time_override(
    clock->get_clock_handle(), static_cast<rcl_time_point_value_t>(std::llround(seconds * 1.0e9))),
    RCL_RET_OK);
}

DdrParams makeParams()
{
  DdrParams p;
  p.dt = 0.05; p.T = 10; p.delay_num = 1; p.du_th = 0.01;
  p.max_iter = 2; p.max_mpc_time = 1.0;
  p.Q = {200.0, 200.0, 0.0, 10.0}; p.R = {40.0, 0.5}; p.Rd = {40.0, 0.05};
  p.max_omega = 1.0; p.max_speed = 0.5; p.min_speed = -0.5;
  p.max_accel = 1.0; p.max_domega = 2.0;
  p.max_cv = p.max_accel * p.dt; p.max_comega = p.max_domega * p.dt;
  p.state_seq_res = 0.05; p.integral_appr_resInt = 5;
  return p;
}
}  // namespace

TEST(Recorded0915PiecewiseExecution, EveryRecordedTrajectoryPreservesPieceOrderAndProducesPlans)
{
  const auto trajectories = loadFixture();
  ASSERT_EQ(trajectories.size(), 42U);
  EXPECT_EQ(std::count_if(trajectories.begin(), trajectories.end(),
    [](const auto & t) {return t.piecewise;}), 41);

  int argc = 0; char ** argv = nullptr;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("recorded_0915_piecewise_execution_test");
  auto clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
  ASSERT_EQ(rcl_enable_ros_time_override(clock->get_clock_handle()), RCL_RET_OK);
  WorkChainStateMachine state_machine{
    WorkChainState::IDLE, UpperHoldState::HOLD_OFF};
  std::atomic<int> deadzone{10};
  DdrPubHandles pubs;
  pubs.body_cmd_pub = node->create_publisher<sensor_msgs::msg::JointState>("body_cmd", 1);
  pubs.cmd_vel_pub = node->create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 1);
  pubs.ref_path_pub = node->create_publisher<nav_msgs::msg::Path>("ref_path", 1);
  pubs.cmd_path_pub = node->create_publisher<nav_msgs::msg::Path>("cmd_path", 1);
  pubs.ref_vel_pub = node->create_publisher<geometry_msgs::msg::PoseStamped>("ref_velocity", 1);
  pubs.sequence_pub = node->create_publisher<sensor_msgs::msg::PointCloud2>("sequence", 1);
  pubs.finish_sign_pub = node->create_publisher<std_msgs::msg::Int8>("finish_sign", 1);
  DdrChain chain(
    makeParams(), pubs, clock, node->get_logger(), state_machine, deadzone, []() {});
  geometry_msgs::msg::PoseStamped::SharedPtr last_reference;
  const auto reference_subscription = node->create_subscription<geometry_msgs::msg::PoseStamped>(
    "ref_velocity", 10,
    [&last_reference](geometry_msgs::msg::PoseStamped::SharedPtr message) {
      last_reference = std::move(message);
    });

  DdrInput input; input.has_odom = true;
  FeedbackSnapshot feedback; feedback.has_odom = true;
  size_t trajectory_ordinal = 0;
  for (const auto & source : trajectories) {
    SCOPED_TRACE(source.bag + " plan " + std::to_string(source.index));
    // The bag contains historical epoch timestamps. Rebase each message and
    // the controllable ROS clock to a deterministic current test timeline;
    // all piece durations and R1/D1/M/D2/R2 boundaries remain relative to
    // traj_start_time and therefore must not be shifted independently.
    const double test_start_time = 1000.0 + 100.0 * trajectory_ordinal++;
    setClock(clock, test_start_time);
    DdrRuntimeData runtime;
    double parsed_start = 0.0;
    ASSERT_TRUE(chain.validateTraj(makeMessage(source, test_start_time), runtime, parsed_start));
    EXPECT_NEAR(parsed_start, test_start_time, 1.0e-9);
    ASSERT_GT(runtime.duration, 0.0);

    std::vector<std::pair<std::string, double>> phase_midpoints;
    std::set<std::string> seen_phases;
    if (source.piecewise) {
      double elapsed = 0.0;
      int previous_rank = -1;
      for (const auto & piece : source.pieces) {
        const int rank = phaseRank(piece.phase);
        EXPECT_GE(rank, previous_rank) << "phase order regressed at elapsed=" << elapsed;
        previous_rank = rank;
        const double local = 0.5 * piece.duration;
        const double global = elapsed + local;
        const Eigen::Vector2d velocity = runtime.traj.getVstate(global);
        const Eigen::Vector2d acceleration = runtime.traj.getAstate(global);
        EXPECT_NEAR(velocity.x(), polynomialDerivative(piece.coefficients, 0, local, 1), 1.0e-9);
        EXPECT_NEAR(velocity.y(), polynomialDerivative(piece.coefficients, 1, local, 1), 1.0e-9);
        EXPECT_NEAR(acceleration.x(), polynomialDerivative(piece.coefficients, 0, local, 2), 1.0e-8);
        EXPECT_NEAR(acceleration.y(), polynomialDerivative(piece.coefficients, 1, local, 2), 1.0e-8);
        EXPECT_TRUE(runtime.traj.getPstate(global).allFinite());
        if (seen_phases.insert(piece.phase).second) {
          phase_midpoints.emplace_back(piece.phase, global);
        }
        elapsed += piece.duration;
      }
      EXPECT_NEAR(elapsed, runtime.duration, 1.0e-8);
      if (source.has_r1) {
        const auto r1 = std::find_if(phase_midpoints.begin(), phase_midpoints.end(),
          [](const auto & phase) {return phase.first == "R1";});
        ASSERT_NE(r1, phase_midpoints.end());
        EXPECT_LT(r1->second, source.r1_end);
      }
      if (source.has_r2) {
        const auto r2 = std::find_if(phase_midpoints.begin(), phase_midpoints.end(),
          [](const auto & phase) {return phase.first == "R2";});
        ASSERT_NE(r2, phase_midpoints.end());
        EXPECT_GT(r2->second, source.r2_start);
      }
    } else {
      phase_midpoints.emplace_back("M", 0.5 * runtime.duration);
    }

    chain.ingestPending(runtime, parsed_start);
    ASSERT_EQ(chain.activateIfReady(parsed_start, true), ActivateResult::ACTIVATED);
    for (const auto & [phase, midpoint] : phase_midpoints) {
      SCOPED_TRACE("phase " + phase);
      // readControlInto() selects the delay-compensated command whose reference
      // is two dt steps ahead. Keep that reference at the phase midpoint, but
      // feed the solver odometry sampled at the actual solve instant. Supplying
      // midpoint odometry here would give MPC a future robot state.
      const double controller_elapsed = midpoint - 2.0 * makeParams().dt;
      const Eigen::Vector3d reference = runtime.traj.getPstate(controller_elapsed);
      MPCState odom;
      odom.x = reference.x(); odom.y = reference.y(); odom.theta = reference.z();
      odom.v = runtime.traj.getVstate(controller_elapsed).y();
      chain.setSolveInputState(odom);
      chain.setPublishInputState(odom);
      setClock(clock, parsed_start + controller_elapsed);
      last_reference.reset();
      chain.tick(input);
      rclcpp::spin_some(node);
      ASSERT_TRUE(last_reference)
        << "DdrChain did not publish the reference state used for this solve";

      // This is the direct no-skip gate. /mpc/Ref_velocity is published by
      // getRefPoints() from the controller's actual running time, before the
      // R1/R2 output masks are applied. A legacy +R1+D1 time offset therefore
      // cannot be hidden by the pure-rotation linear-velocity filter.
      const Eigen::Vector3d expected_position = runtime.traj.getPstate(controller_elapsed);
      const Eigen::Vector2d expected_velocity = runtime.traj.getVstate(controller_elapsed);
      const Eigen::Vector2d expected_acceleration = runtime.traj.getAstate(controller_elapsed);
      EXPECT_NEAR(last_reference->pose.position.x, expected_position.x(), 1.0e-8);
      EXPECT_NEAR(last_reference->pose.position.y, expected_position.y(), 1.0e-8);
      EXPECT_NEAR(last_reference->pose.position.z, expected_position.z(), 1.0e-8);
      EXPECT_NEAR(last_reference->pose.orientation.w, expected_velocity.x(), 1.0e-8);
      EXPECT_NEAR(last_reference->pose.orientation.x, expected_velocity.y(), 1.0e-8);
      EXPECT_NEAR(last_reference->pose.orientation.y, expected_acceleration.x(), 1.0e-8);
      EXPECT_NEAR(last_reference->pose.orientation.z, expected_acceleration.y(), 1.0e-8);
      if (phase == "D1") {
        EXPECT_NEAR(expected_velocity.norm(), 0.0, 1.0e-9);
        EXPECT_NEAR(expected_acceleration.norm(), 0.0, 1.0e-8);
      }
      geometry_msgs::msg::Twist command;
      sensor_msgs::msg::JointState body_command;
      chain.readControlInto(body_command, command, feedback);
      EXPECT_TRUE(std::isfinite(command.linear.x));
      EXPECT_TRUE(std::isfinite(command.angular.z));
      if (phase == "R1" || phase == "R2") {
        EXPECT_DOUBLE_EQ(command.linear.x, 0.0);
      }
      std::cout << source.bag << " plan=" << source.index << " phase=" << phase
                << " t=" << midpoint << " plan_v=" << command.linear.x
                << " plan_w=" << command.angular.z << std::endl;
    }
  }
  EXPECT_EQ(rcl_disable_ros_time_override(clock->get_clock_handle()), RCL_RET_OK);
  rclcpp::shutdown();
}
