#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

#include <rcl/time.h>
#include <rclcpp/rclcpp.hpp>

#include "ddr_chain.h"

namespace
{
constexpr double kStartTimeSec = 10.0;
// Cropped from the second /planner/traj_poly message in debug_bag/0911_2.
// Its first R1 and D1 pieces are intentionally omitted, leaving M + D2 + R2.
constexpr double kMDurationSec = 2.158860729994221;
constexpr double kD2DurationSec = 1.0;
constexpr double kR2DurationSec = 4.734691715279676;
constexpr double kR2StartSec = kMDurationSec + kD2DurationSec;
constexpr double kTotalDurationSec = kR2StartSec + kR2DurationSec;

void setClock(const rclcpp::Clock::SharedPtr & clock, const double seconds)
{
  const auto nanoseconds = static_cast<rcl_time_point_value_t>(
    std::llround(seconds * 1.0e9));
  ASSERT_EQ(rcl_set_ros_time_override(clock->get_clock_handle(), nanoseconds), RCL_RET_OK);
}

morphi_msgs::msg::NavPolyTraj::SharedPtr makeRecordedMPlusD2PlusR2(
  const double start_time_sec, const bool with_r1 = false)
{
  auto msg = std::make_shared<morphi_msgs::msg::NavPolyTraj>();
  msg->traj_start_time.sec = static_cast<int32_t>(std::floor(start_time_sec));
  msg->traj_start_time.nanosec = static_cast<uint32_t>(
    std::llround((start_time_sec - std::floor(start_time_sec)) * 1.0e9));
  msg->start_position.x = 7.79594780315501;
  msg->start_position.y = 3.3850546722503276;
  msg->start_position.z = -4.260377039438796;
  msg->use_piecewise_minco = true;
  msg->has_terminal_rotation = true;
  msg->terminal_rotation_start_time = kR2StartSec;
  msg->piece_durations = {
    0.43137614284199344, 0.4321173949187969, 0.43260431616247896,
    0.43125652456777874, 0.43150635150317285, 1.0, 4.734691715279676
  };
  // Exact row-major [yaw c5..c0, s c5..c0] values from pieces 2..8.
  msg->piece_coefficients = {
    -0.010466958525696134, 0.014740224350550607, -0.00517685714805869,
    0.0, 0.0, -4.260377039438796,
    0.6974770703442438, -1.3609549931387643, 1.0168561052775602,
    0.0, 0.0, 0.0,
    0.006512155134918549, -0.007835756629958973, 0.0007799881593130442,
    0.0013560033457513697, 3.0706591746533556e-05, -4.260438530319389,
    -0.21856052737211742, 0.14341984849040376, -0.03357512366839632,
    0.3563037767926338, 0.25143589433519736, 0.0449176741223841,
    -0.005398200196519344, 0.006234320931081376, -0.0006040282853448561,
    -0.001157185136233291, 0.0002458349403739791, -4.260284215983179,
    0.2146476135584151, -0.3287991801101852, -0.19378639137105172,
    0.29710878572159527, 0.5487445886230582, 0.21909700971396856,
    0.005474069008660559, -0.005442102591535676, 8.140586071622945e-05,
    0.0006888835177887595, -2.0892659806808635e-05, -4.260306773123375,
    -0.010694252602278511, 0.13548824028654585, -0.3610406852293151,
    -0.14981185947391118, 0.6281164020565896, 0.48813655757938446,
    -0.0091491393729168, 0.006361537288060016, 0.0008744302842964649,
    -0.0008880674158489587, -0.00018053622493755767, -4.260287716734876,
    0.6711815009126798, 0.11242840923600307, -0.14720933991815008,
    -0.47430235077938276, 0.3390786658654764, 0.7067228038937565,
    0.0, 0.0, 0.0, 0.0, 0.0, -4.260377039438796,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.7668345953128494,
    0.004440462066427407, -0.0525605473948188, 0.16590532553387563,
    -3.469446951953614e-18, 4.336808689942018e-19, -4.260377039438796,
    -3.3138638598242834e-19, 6.830537673274468e-17, -6.220471696542172e-16,
    1.4432899320127035e-15, 2.7755575615628914e-17, 0.7668345953128494
  };
  if(with_r1){
    // Prepend a one-second smooth in-place rotation and a 0.5 s D1 hold.
    // The fixed odometry used by the test is deliberately offset from the
    // endpoint, so an unfiltered MPC would otherwise request translation.
    constexpr double r1_start = -3.0;
    constexpr double r1_end = -4.260377039438796;
    const double delta = r1_end - r1_start;
    std::vector<double> r1_coeff = {
      6.0 * delta, -15.0 * delta, 10.0 * delta, 0.0, 0.0, r1_start,
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.0, 0.0, r1_end,
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    msg->piece_coefficients.insert(msg->piece_coefficients.begin(),
                                   r1_coeff.begin(), r1_coeff.end());
    msg->piece_durations.insert(msg->piece_durations.begin(), {1.0, 0.5});
    msg->start_position.z = r1_start;
    msg->has_start_rotation = true;
    msg->start_rotation_end_time = 1.0;
    msg->terminal_rotation_start_time += 1.5;
  }
  return msg;
}

DdrParams makeParams()
{
  DdrParams p;
  p.dt = 0.05;
  p.T = 16;
  p.delay_num = 1;
  p.du_th = 0.01;
  p.max_iter = 3;
  p.max_mpc_time = 1.0;
  p.Q = {200.0, 200.0, 0.0, 10.0};
  p.R = {40.0, 0.5};
  p.Rd = {40.0, 0.05};
  p.max_omega = 1.0;
  p.max_speed = 0.5;
  p.min_speed = -0.5;
  p.max_accel = 1.0;
  p.max_domega = 2.0;
  p.max_cv = p.max_accel * p.dt;
  p.max_comega = p.max_domega * p.dt;
  p.state_seq_res = 0.05;
  p.integral_appr_resInt = 5;
  return p;
}
}  // namespace

TEST(DdrR2OutputIntegration, FixedOffsetOdomKeepsMLinearMotionButR2OutputIsPureRotation)
{
  int argc = 0;
  char ** argv = nullptr;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("ddr_r2_output_integration_test");
  auto clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
  ASSERT_EQ(rcl_enable_ros_time_override(clock->get_clock_handle()), RCL_RET_OK);
  setClock(clock, kStartTimeSec);

  WorkChainState work_chain_state = WorkChainState::IDLE;
  std::mutex state_machine_mutex;
  std::atomic<int> deadzone_scale_x10{10};
  DdrPubHandles publishers;
  publishers.body_cmd_pub = node->create_publisher<sensor_msgs::msg::JointState>("body_cmd", 1);
  publishers.cmd_vel_pub = node->create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 1);
  publishers.ref_path_pub = node->create_publisher<nav_msgs::msg::Path>("ref_path", 1);
  publishers.cmd_path_pub = node->create_publisher<nav_msgs::msg::Path>("cmd_path", 1);
  publishers.ref_vel_pub = node->create_publisher<geometry_msgs::msg::PoseStamped>("ref_velocity", 1);
  publishers.sequence_pub =
    node->create_publisher<sensor_msgs::msg::PointCloud2>("sequence", 1);
  publishers.finish_sign_pub = node->create_publisher<std_msgs::msg::Int8>("finish_sign", 1);
  const DdrParams params = makeParams();
  DdrChain chain(
    params, publishers, clock, node->get_logger(),
    work_chain_state, state_machine_mutex, deadzone_scale_x10, []() {});

  DdrRuntimeData runtime;
  double parsed_start_sec = 0.0;
  ASSERT_TRUE(chain.validateTraj(
    makeRecordedMPlusD2PlusR2(kStartTimeSec), runtime, parsed_start_sec));
  ASSERT_TRUE(runtime.has_terminal_rotation);
  EXPECT_DOUBLE_EQ(runtime.terminal_rotation_start_time, kR2StartSec);
  chain.ingestPending(runtime, parsed_start_sec);
  ASSERT_EQ(chain.activateIfReady(kStartTimeSec, true), ActivateResult::ACTIVATED);

  // The odometry remains frozen at the initial pose and is intentionally
  // offset from the final pose.  Thus an unfiltered MPC has a persistent
  // reason to command translation even during terminal rotation.
  MPCState fixed_odom;
  fixed_odom.x = 7.79594780315501;
  fixed_odom.y = 3.3850546722503276;
  fixed_odom.theta = -4.260377039438796;
  fixed_odom.v = 0.0;
  chain.setSolveInputState(fixed_odom);
  chain.setPublishInputState(fixed_odom);
  const Eigen::Vector3d endpoint = runtime.traj.getPstate(runtime.duration);
  ASSERT_GT(std::hypot(endpoint.x() - fixed_odom.x, endpoint.y() - fixed_odom.y), 0.70);

  DdrInput input;
  input.has_odom = true;
  FeedbackSnapshot feedback;
  feedback.has_odom = true;
  sensor_msgs::msg::JointState body_cmd;
  geometry_msgs::msg::Twist cmd_vel;

  std::vector<double> m_linear_commands;
  std::vector<double> r2_linear_commands;
  std::vector<double> r2_angular_commands;
  std::vector<double> post_duration_linear_commands;
  std::vector<double> r2_end_boundary_linear_commands;

  // Advance reference time deterministically.  No Gazebo, wall-clock sleeps,
  // subscriptions, or moving odometry are involved; every sample executes the
  // real trajectory reader, LTV-QP solver, R2 mask, and plan reader.
  // Include the controller's one-second post-duration grace period.
  const int sample_count = static_cast<int>(std::floor((kTotalDurationSec + 1.1) / params.dt));
  for (int sample = 0; sample < sample_count; ++sample) {
    const double elapsed = static_cast<double>(sample) * params.dt;
    setClock(clock, kStartTimeSec + elapsed);
    // Model the node receiving the same stationary odometry on every cycle.
    chain.setSolveInputState(fixed_odom);
    chain.setPublishInputState(fixed_odom);
    chain.tick(input);
    cmd_vel = geometry_msgs::msg::Twist();
    chain.readControlInto(body_cmd, cmd_vel, feedback);

    // readControlInto selects delay_num at the solve instant; that command's
    // matching reference is elapsed + (delay_num + 1)*dt.
    const double command_reference_time =
      (clock->now().seconds() - kStartTimeSec) +
      static_cast<double>(params.delay_num + 1) * params.dt;
    if (command_reference_time < kMDurationSec - 1e-9) {
      m_linear_commands.push_back(cmd_vel.linear.x);
    } else if (command_reference_time >= kR2StartSec + 0.5 * params.dt) {
      r2_linear_commands.push_back(cmd_vel.linear.x);
      r2_angular_commands.push_back(cmd_vel.angular.z);
      if (command_reference_time >= kTotalDurationSec - 0.15 &&
          command_reference_time <= kTotalDurationSec + 0.15) {
        r2_end_boundary_linear_commands.push_back(cmd_vel.linear.x);
      }
      if(command_reference_time > kTotalDurationSec){
        post_duration_linear_commands.push_back(cmd_vel.linear.x);
      }
    }
  }

  ASSERT_FALSE(m_linear_commands.empty());
  ASSERT_FALSE(r2_linear_commands.empty());
  ASSERT_EQ(r2_linear_commands.size(), r2_angular_commands.size());
  ASSERT_FALSE(post_duration_linear_commands.empty());
  EXPECT_GT(*std::max_element(m_linear_commands.begin(), m_linear_commands.end()), 0.02)
    << "M must still produce forward commands with fixed odometry";
  for (const double v : r2_linear_commands) {
    EXPECT_DOUBLE_EQ(v, 0.0) << "every output step whose reference is R2 must have v=0";
  }
  for(const double v : post_duration_linear_commands){
    EXPECT_DOUBLE_EQ(v, 0.0)
      << "R2 filtering must remain active during the post-duration grace period";
  }
  ASSERT_FALSE(r2_end_boundary_linear_commands.empty());
  for(const double v : r2_end_boundary_linear_commands){
    EXPECT_DOUBLE_EQ(v, 0.0)
      << "R2 end boundary must not leak a delayed M linear command";
  }
  EXPECT_GT(
    *std::max_element(r2_angular_commands.begin(), r2_angular_commands.end()), 0.02)
    << "R2 angular control must survive linear-velocity filtering";

  // A newly activated trajectory owns fresh semantic flags. Verify that a
  // following plan without R2 does not inherit the preceding terminal mask.
  const double next_start_sec = kStartTimeSec + kTotalDurationSec + 1.2;
  auto next_msg = makeRecordedMPlusD2PlusR2(next_start_sec);
  next_msg->has_terminal_rotation = false;
  next_msg->terminal_rotation_start_time = 0.0;
  DdrRuntimeData next_runtime;
  double next_parsed_start_sec = 0.0;
  ASSERT_TRUE(chain.validateTraj(next_msg, next_runtime, next_parsed_start_sec));
  EXPECT_FALSE(next_runtime.has_terminal_rotation);
  chain.ingestPending(next_runtime, next_parsed_start_sec);
  setClock(clock, next_start_sec);
  ASSERT_EQ(chain.activateIfReady(next_start_sec, true), ActivateResult::ACTIVATED);
  std::vector<double> next_m_linear_commands;
  for(int sample = 0; sample < 10; ++sample){
    setClock(clock, next_start_sec + static_cast<double>(sample) * params.dt);
    chain.setSolveInputState(fixed_odom);
    chain.setPublishInputState(fixed_odom);
    chain.tick(input);
    cmd_vel = geometry_msgs::msg::Twist();
    chain.readControlInto(body_cmd, cmd_vel, feedback);
    next_m_linear_commands.push_back(cmd_vel.linear.x);
  }
  double next_m_max_abs_v = 0.0;
  for(const double v : next_m_linear_commands){
    next_m_max_abs_v = std::max(next_m_max_abs_v, std::abs(v));
  }
  EXPECT_GT(next_m_max_abs_v, 0.02)
    << "a new non-R2 plan must not inherit the previous plan's R2 mask";

  EXPECT_EQ(rcl_disable_ros_time_override(clock->get_clock_handle()), RCL_RET_OK);
  rclcpp::shutdown();
}

TEST(DdrR1OutputIntegration, FixedOffsetOdomProducesPureAngularOutputDuringR1)
{
  int argc = 0;
  char ** argv = nullptr;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("ddr_r1_output_integration_test");
  auto clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
  ASSERT_EQ(rcl_enable_ros_time_override(clock->get_clock_handle()), RCL_RET_OK);
  setClock(clock, kStartTimeSec);

  WorkChainState work_chain_state = WorkChainState::IDLE;
  std::mutex state_machine_mutex;
  std::atomic<int> deadzone_scale_x10{10};
  DdrPubHandles publishers;
  publishers.body_cmd_pub = node->create_publisher<sensor_msgs::msg::JointState>("body_cmd", 1);
  publishers.cmd_vel_pub = node->create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 1);
  publishers.ref_path_pub = node->create_publisher<nav_msgs::msg::Path>("ref_path", 1);
  publishers.cmd_path_pub = node->create_publisher<nav_msgs::msg::Path>("cmd_path", 1);
  publishers.ref_vel_pub = node->create_publisher<geometry_msgs::msg::PoseStamped>("ref_velocity", 1);
  publishers.sequence_pub = node->create_publisher<sensor_msgs::msg::PointCloud2>("sequence", 1);
  publishers.finish_sign_pub = node->create_publisher<std_msgs::msg::Int8>("finish_sign", 1);
  const DdrParams params = makeParams();
  DdrChain chain(
    params, publishers, clock, node->get_logger(), work_chain_state,
    state_machine_mutex, deadzone_scale_x10, []() {});

  DdrRuntimeData runtime;
  double parsed_start_sec = 0.0;
  ASSERT_TRUE(chain.validateTraj(
    makeRecordedMPlusD2PlusR2(kStartTimeSec, true), runtime, parsed_start_sec));
  ASSERT_TRUE(runtime.has_start_rotation);
  EXPECT_DOUBLE_EQ(runtime.start_rotation_end_time, 1.0);
  ASSERT_TRUE(runtime.has_terminal_rotation);
  EXPECT_DOUBLE_EQ(runtime.terminal_rotation_start_time, kR2StartSec + 1.5);
  chain.ingestPending(runtime, parsed_start_sec);
  ASSERT_EQ(chain.activateIfReady(kStartTimeSec, true), ActivateResult::ACTIVATED);

  // Keep odometry spatially offset from the R1 reference for every solve.
  // Without the R1 mask, the MPC therefore has a reason to translate while
  // following the initial rotation.
  MPCState fixed_odom;
  fixed_odom.x = 7.79594780315501 + 0.30;
  fixed_odom.y = 3.3850546722503276 - 0.20;
  fixed_odom.theta = -3.0;
  fixed_odom.v = 0.0;
  chain.setSolveInputState(fixed_odom);
  chain.setPublishInputState(fixed_odom);

  DdrInput input;
  input.has_odom = true;
  FeedbackSnapshot feedback;
  feedback.has_odom = true;
  sensor_msgs::msg::JointState body_cmd;
  geometry_msgs::msg::Twist cmd_vel;
  std::vector<double> r1_linear_commands;
  std::vector<double> r1_angular_commands;
  std::vector<double> m_linear_commands;

  constexpr double kR1DurationSec = 1.0;
  constexpr double kD1DurationSec = 0.5;
  const double full_duration = kTotalDurationSec + kR1DurationSec + kD1DurationSec;
  const int sample_count = static_cast<int>(std::floor(full_duration / params.dt));
  for(int sample = 0; sample < sample_count; ++sample){
    const double elapsed = static_cast<double>(sample) * params.dt;
    setClock(clock, kStartTimeSec + elapsed);
    chain.setSolveInputState(fixed_odom);
    chain.setPublishInputState(fixed_odom);
    chain.tick(input);
    cmd_vel = geometry_msgs::msg::Twist();
    chain.readControlInto(body_cmd, cmd_vel, feedback);

    const double command_reference_time = elapsed +
      static_cast<double>(params.delay_num + 1) * params.dt;
    if(command_reference_time <= kR1DurationSec - 0.5 * params.dt){
      r1_linear_commands.push_back(cmd_vel.linear.x);
      r1_angular_commands.push_back(cmd_vel.angular.z);
    }else if(command_reference_time >= kR1DurationSec + kD1DurationSec + 0.1 &&
             command_reference_time < kR1DurationSec + kD1DurationSec + kMDurationSec - 0.1){
      m_linear_commands.push_back(cmd_vel.linear.x);
    }
  }

  ASSERT_FALSE(r1_linear_commands.empty());
  ASSERT_EQ(r1_linear_commands.size(), r1_angular_commands.size());
  for(const double v : r1_linear_commands){
    EXPECT_DOUBLE_EQ(v, 0.0)
      << "every output step whose reference is pure R1 must have v=0";
  }
  double max_abs_r1_omega = 0.0;
  for(const double omega : r1_angular_commands){
    max_abs_r1_omega = std::max(max_abs_r1_omega, std::abs(omega));
  }
  EXPECT_GT(max_abs_r1_omega, 0.02)
    << "R1 angular control must survive linear-velocity filtering";
  ASSERT_FALSE(m_linear_commands.empty());
  double max_abs_m_velocity = 0.0;
  for(const double v : m_linear_commands){
    max_abs_m_velocity = std::max(max_abs_m_velocity, std::abs(v));
  }
  EXPECT_GT(max_abs_m_velocity, 0.02)
    << "the R1 filter must not suppress the later M interval";

  EXPECT_EQ(rcl_disable_ros_time_override(clock->get_clock_handle()), RCL_RET_OK);
  rclcpp::shutdown();
}
