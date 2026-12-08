cmake_minimum_required(VERSION 3.8)
project(mpc_controller)

if(POLICY CMP0074)
  cmake_policy(SET CMP0074 NEW)
endif()
if(POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)
endif()
set(CMAKE_POLICY_DEFAULT_CMP0074 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0144 NEW)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -g")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Include code coverage configuration
include(cmake/CodeCoverage.cmake)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(morphi_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(pinocchio REQUIRED)
find_package(urdf REQUIRED)
find_package(Threads REQUIRED)
find_package(osqp REQUIRED CONFIG)
find_package(PCL REQUIRED)
find_package(OsqpEigen REQUIRED)
find_package(rcutils REQUIRED)
find_package(traj_opt REQUIRED)

# mpc_base: installed under mpc_ws/install via colcon, or set CMAKE_PREFIX_PATH
find_package(mpc_base REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/TeacherAcceleration.msg"
  DEPENDENCIES std_msgs builtin_interfaces
)
rosidl_get_typesupport_target(teacher_acceleration_typesupport
  ${PROJECT_NAME} rosidl_typesupport_cpp)


if(TARGET osqp::osqp)
  set(FORCE_OSQP_TARGET osqp::osqp)
elseif(TARGET osqp::osqpstatic)
  set(FORCE_OSQP_TARGET osqp::osqpstatic)
elseif(TARGET osqpstatic)
  set(FORCE_OSQP_TARGET osqpstatic)
elseif(TARGET osqp)
  set(FORCE_OSQP_TARGET osqp)
else()
  message(FATAL_ERROR "Force control requires an OSQP v1 CMake target")
endif()

set(MORPHILOG_PREFERRED_ROOT "/usr/local" CACHE PATH "Preferred morphilog install root")
set(MORPHILOG_FALLBACK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../logger" CACHE PATH
  "Fallback morphilog source/build root used when the preferred install root is unavailable")
find_path(MORPHILOG_INCLUDE_DIR
  NAMES morphilog.h log_manager.h
  PATHS
    "${MORPHILOG_PREFERRED_ROOT}/include"
    "${MORPHILOG_FALLBACK_ROOT}/include")
find_library(MORPHILOG_LIBRARY
  NAMES morphilog libmorphilog.a
  PATHS
    "${MORPHILOG_PREFERRED_ROOT}/lib"
    "${MORPHILOG_FALLBACK_ROOT}/build")
if(NOT MORPHILOG_INCLUDE_DIR OR NOT MORPHILOG_LIBRARY)
  message(FATAL_ERROR "morphilog not found. Please build/install logger first.")
endif()

include_directories(
  include
  ${EIGEN3_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${MORPHILOG_INCLUDE_DIR}
)

add_library(force_control_config STATIC
  src/force_control/config.cpp
)
target_include_directories(force_control_config PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
ament_target_dependencies(force_control_config
  rclcpp ament_index_cpp urdf
)

set(CONTROLLER_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
include(cmake/ForceQpBackend.cmake)
add_library(force_preview_core STATIC
  src/force_control/discrete_trajectory.cpp
  src/force_control/batch_trajectory.cpp
  src/force_control/linear_position_trajectory.cpp
  ${FORCE_ACCELERATION_SOURCE})
target_include_directories(force_preview_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(force_preview_core PUBLIC Eigen3::Eigen ${FORCE_ACCELERATION_TARGET})

add_library(force_control_trajectory STATIC
  src/force_control/trajectory_processor.cpp
  src/force_control/shared_trajectory.cpp
  src/force_control/trajectory_batch_adapter.cpp
)
target_include_directories(force_control_trajectory PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(force_control_config force_preview_core)

target_link_libraries(force_control_trajectory
  PUBLIC
    force_preview_core
    rclcpp::rclcpp
    ${sensor_msgs_TARGETS}
    ${trajectory_msgs_TARGETS}
    Eigen3::Eigen
  PRIVATE
    ${FORCE_OSQP_TARGET}
    Threads::Threads
)

add_library(forcectrl_processor STATIC
  src/force_control/forcectrl_processor.cpp
  src/force_control/computed_torque_controller.cpp
)
target_include_directories(forcectrl_processor PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(forcectrl_processor
  PUBLIC
    Eigen3::Eigen
    ${sensor_msgs_TARGETS}
    ${trajectory_msgs_TARGETS}
  PRIVATE
    pinocchio::pinocchio
    Threads::Threads
)

# Keep the controller cores consumable by the standalone validation packages.
# The executable below owns the complete runtime wiring; these targets expose
# only the DDR and VIservo implementations plus their direct helpers.
add_library(mpc_controller_ddr_core STATIC
  src/mpc_common.cpp
  src/ddr_chain.cpp
  src/piecewise_trajectory_decoder.cpp
  src/rotation_reference_filter.cpp
  src/pure_rotation_steer_policy.cpp
  src/four_wis_kinematics.cpp
)
target_include_directories(mpc_controller_ddr_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)
ament_target_dependencies(mpc_controller_ddr_core
  rclcpp std_msgs nav_msgs visualization_msgs geometry_msgs sensor_msgs
  trajectory_msgs morphi_msgs traj_opt tf2 tf2_geometry_msgs pcl_conversions)
target_link_libraries(mpc_controller_ddr_core
  mpc_base::mpc_base traj_opt::traj_opt ${PCL_LIBRARIES} pthread)

add_library(mpc_controller_viservo_core STATIC
  src/viservo_chain.cpp
  src/direct_cmd_vel_smoother.cpp
  src/joint_feedback_policy.cpp
  src/viservo_body_command_limiter.cpp
)
target_include_directories(mpc_controller_viservo_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIRS}
)
ament_target_dependencies(mpc_controller_viservo_core
  rclcpp geometry_msgs sensor_msgs trajectory_msgs morphi_msgs)
target_link_libraries(mpc_controller_viservo_core
  mpc_controller_ddr_core force_control_trajectory)

# The complete WB jerk implementation intentionally lives in one source/header pair.
add_library(mpc_controller_wb_jerk STATIC src/wb_jerk_mpc.cpp)
target_include_directories(mpc_controller_wb_jerk PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include)
ament_target_dependencies(mpc_controller_wb_jerk
  rclcpp std_msgs nav_msgs geometry_msgs sensor_msgs trajectory_msgs traj_opt)
target_link_libraries(mpc_controller_wb_jerk Eigen3::Eigen mpc_base::mpc_base Threads::Threads)

add_executable(mpc
  src/main.cpp
  src/mpc.cpp
  src/mpc_command_post_processing.cpp
  src/mpc_ros_io.cpp
  src/mpc_common.cpp
  src/ddr_chain.cpp
  src/piecewise_trajectory_decoder.cpp
  src/rotation_reference_filter.cpp
  src/pure_rotation_steer_policy.cpp
  src/wb_chain.cpp
  src/wb_mpc_solver.cpp
  src/wb_mpc_problem_builder.cpp
  src/wb_command_publisher.cpp
  src/wb_trajectory_validator.cpp
  src/wb_trajectory_manager.cpp
  src/wb_relative_frame.cpp
  src/controller_command_pipeline.cpp
  src/model_x_steer_controller.cpp
  src/joint_feedback_policy.cpp
  src/direct_cmd_vel_smoother.cpp
  src/controller_inbox.cpp
  src/controller_parameter_loader.cpp
  src/chassis_parameter_loader.cpp
  src/mpc_chain_parameter_loading.cpp
  src/mpc_parameter_wiring.cpp
  src/viservo_chain.cpp
  src/viservo_body_command_limiter.cpp
  src/wheel_odom.cpp
  src/four_wis_kinematics.cpp
)

ament_target_dependencies(mpc
  rclcpp
  rcl_interfaces
  std_msgs
  nav_msgs
  visualization_msgs
  geometry_msgs
  sensor_msgs
  trajectory_msgs
  morphi_msgs
  traj_opt
  tf2
  tf2_geometry_msgs
  pcl_conversions
)

target_link_libraries(mpc
  mpc_controller_wb_jerk
  force_control_config
  force_control_trajectory
  forcectrl_processor
  ${teacher_acceleration_typesupport}
  mpc_controller_ddr_core
  mpc_controller_viservo_core
  mpc_base::mpc_base
  traj_opt::traj_opt
  ${PCL_LIBRARIES}
  ${MORPHILOG_LIBRARY}
  ${CMAKE_DL_LIBS}
  pthread
)

install(TARGETS force_preview_core mpc_controller_ddr_core mpc_controller_viservo_core force_control_trajectory
  EXPORT export_mpc_controller_targets
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)

install(TARGETS mpc
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
)

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

if(BUILD_TESTING)
  # Existing --wrap tests inspect the system FP64 OSQP ABI. Keep them as the
  # FP64 reference suite; separately exercise the installed/private FP32 path.
  set(FORCE_REFERENCE_TEST_TARGET force_preview_core)
  if(FORCE_QP_FP32_NEON)
    add_library(force_preview_fp64_reference STATIC
      src/force_control/discrete_trajectory.cpp src/force_control/batch_trajectory.cpp
      src/force_control/linear_position_trajectory.cpp src/force_control/acceleration_mpc.cpp)
    target_include_directories(force_preview_fp64_reference PUBLIC include)
    target_link_libraries(force_preview_fp64_reference PUBLIC Eigen3::Eigen ${FORCE_OSQP_TARGET})
    set(FORCE_REFERENCE_TEST_TARGET force_preview_fp64_reference)
    add_executable(test_force_fp32_backend validation_tests/force_fp32/test_backend.cpp)
    target_include_directories(test_force_fp32_backend PRIVATE include)
    target_link_libraries(test_force_fp32_backend PRIVATE force_preview_core Threads::Threads ${FORCE_OSQP_TARGET})
    add_test(NAME test_force_fp32_backend COMMAND test_force_fp32_backend)
  endif()
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_ddr_trajectory_age_monitor
    validation_tests/manual/unit/test_ddr_trajectory_age_monitor.cpp)
  if(TARGET test_ddr_trajectory_age_monitor)
    target_include_directories(test_ddr_trajectory_age_monitor PRIVATE include)
  endif()

  ament_add_gtest(test_gripper_command
    validation_tests/manual/unit/test_gripper_command.cpp)
  if(TARGET test_gripper_command)
    target_include_directories(test_gripper_command PRIVATE include)
    ament_target_dependencies(test_gripper_command sensor_msgs)
  endif()

  ament_add_gtest(test_wb_jerk_components
    validation_tests/manual/unit/test_wb_jerk_components.cpp
    src/direct_cmd_vel_smoother.cpp
    src/joint_feedback_policy.cpp
    src/mpc_common.cpp)
  if(TARGET test_wb_jerk_components)
    target_include_directories(test_wb_jerk_components PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS})
    ament_target_dependencies(test_wb_jerk_components
      rclcpp geometry_msgs sensor_msgs trajectory_msgs mpc_base)
    target_link_libraries(test_wb_jerk_components
      mpc_controller_wb_jerk
      mpc_base::mpc_base)
  endif()

  find_package(Python3 REQUIRED COMPONENTS Interpreter)

  add_executable(force_torque_demo validation_tests/force_preview/force_torque_demo.cpp)
  target_link_libraries(force_torque_demo
    force_control_config force_control_trajectory forcectrl_processor)

  ament_add_gtest(test_force_preview
    validation_tests/force_preview/test_batch_trajectory.cpp
    validation_tests/force_preview/test_batch_acceleration_mpc.cpp
    validation_tests/force_preview/test_preview.cpp
  )
  if(TARGET test_force_preview)
    target_link_libraries(test_force_preview ${FORCE_REFERENCE_TEST_TARGET})
    set_property(TARGET test_force_preview APPEND_STRING PROPERTY LINK_FLAGS " -Wl,--wrap=osqp_solve -Wl,--wrap=osqp_warm_start")
  endif()

  ament_add_gtest(test_ddi_snapshot_trigger_serialization
    validation_tests/manual/unit/test_ddi_snapshot_trigger_serialization.cpp)
  if(TARGET test_ddi_snapshot_trigger_serialization)
    ament_target_dependencies(test_ddi_snapshot_trigger_serialization
      rclcpp morphi_msgs)
  endif()

  ament_add_gtest(test_force_config
    validation_tests/manual/unit/test_force_config.cpp
  )
  if(TARGET test_force_config)
    target_link_libraries(test_force_config force_control_config force_control_trajectory)
    target_compile_definitions(test_force_config PRIVATE
      CONTROLLER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  endif()

  ament_add_gtest(test_shared_trajectory
    validation_tests/manual/unit/test_shared_trajectory.cpp
    validation_tests/manual/unit/test_shared_calibration.cpp
    validation_tests/manual/unit/test_shared_linear_position.cpp)
  if(TARGET test_shared_trajectory)
    target_link_libraries(test_shared_trajectory force_control_trajectory)
  endif()

  ament_add_gtest(test_gripper_mapping
    validation_tests/manual/unit/test_gripper_mapping.cpp)
  if(TARGET test_gripper_mapping)
    ament_target_dependencies(test_gripper_mapping sensor_msgs)
  endif()

  ament_add_gtest(test_shared_gripper
    validation_tests/manual/unit/test_shared_gripper.cpp
    src/controller_parameter_loader.cpp)
  if(TARGET test_shared_gripper)
    target_link_libraries(test_shared_gripper force_control_trajectory)
  endif()

  ament_add_gtest(test_force_trajectory_processor
    validation_tests/manual/unit/test_force_trajectory_processor.cpp
  )
  if(TARGET test_force_trajectory_processor)
    target_link_libraries(test_force_trajectory_processor force_control_trajectory)
  endif()

  ament_add_gtest(test_forcectrl_processor
    validation_tests/manual/unit/test_forcectrl_processor.cpp
  )
  if(TARGET test_forcectrl_processor)
    target_link_libraries(test_forcectrl_processor forcectrl_processor)
    target_compile_definitions(test_forcectrl_processor PRIVATE
      FORCE_TEST_URDF="${CMAKE_CURRENT_SOURCE_DIR}/validation_tests/manual/fixtures/force_test_robot.urdf"
      FORCE_COUPLED_URDF="${CMAKE_CURRENT_SOURCE_DIR}/validation_tests/manual/fixtures/force_coupled_robot.urdf")
  endif()

  ament_add_gtest(test_computed_torque_core
    validation_tests/manual/unit/test_computed_torque_core.cpp)
  if(TARGET test_computed_torque_core)
    target_link_libraries(test_computed_torque_core forcectrl_processor pinocchio::pinocchio)
    target_compile_definitions(test_computed_torque_core PRIVATE
      FORCE_COUPLED_URDF="${CMAKE_CURRENT_SOURCE_DIR}/validation_tests/manual/fixtures/force_coupled_robot.urdf")
  endif()

  ament_add_gtest(test_calibration_force_integration
    validation_tests/manual/unit/test_calibration_force_integration.cpp)
  if(TARGET test_calibration_force_integration)
    target_link_libraries(test_calibration_force_integration
      force_control_trajectory forcectrl_processor pinocchio::pinocchio)
    target_compile_definitions(test_calibration_force_integration PRIVATE
      FORCE_TEST_URDF="${CMAKE_CURRENT_SOURCE_DIR}/validation_tests/manual/fixtures/force_test_robot.urdf")
  endif()

  ament_add_gtest(test_viservo_force_integration
    validation_tests/manual/integration/test_viservo_force_integration.cpp
    src/viservo_chain.cpp
    src/direct_cmd_vel_smoother.cpp
    src/four_wis_kinematics.cpp
    src/mpc_common.cpp
    src/joint_feedback_policy.cpp
    src/viservo_body_command_limiter.cpp
  )
  if(TARGET test_viservo_force_integration)
    target_include_directories(test_viservo_force_integration PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_viservo_force_integration
      rclcpp geometry_msgs sensor_msgs trajectory_msgs morphi_msgs mpc_base traj_opt
    )
    target_link_libraries(test_viservo_force_integration
      force_control_trajectory mpc_base::mpc_base traj_opt::traj_opt
    )
  endif()

  ament_add_gtest(model_control_gate_test validation_tests/manual/model_control_gate_test.cpp)
  target_include_directories(model_control_gate_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  ament_add_gtest(model_ik_viservo_test
    validation_tests/manual/model_ik_viservo_test.cpp
    src/viservo_chain.cpp src/direct_cmd_vel_smoother.cpp src/four_wis_kinematics.cpp
    src/mpc_common.cpp src/joint_feedback_policy.cpp src/viservo_body_command_limiter.cpp)
  if(TARGET model_ik_viservo_test)
    target_include_directories(model_ik_viservo_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIRS})
    ament_target_dependencies(model_ik_viservo_test rclcpp geometry_msgs sensor_msgs trajectory_msgs morphi_msgs mpc_base traj_opt)
    target_link_libraries(model_ik_viservo_test force_control_trajectory mpc_base::mpc_base traj_opt::traj_opt)
  endif()

  add_test(
    NAME test_mpc_deterministic_scenarios
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validation_tests/manual/unit/test_mpc_deterministic_scenarios.py
  )
  get_filename_component(MORPHI_MSGS_PREFIX
    "${morphi_msgs_DIR}/../../.." ABSOLUTE)
  set_tests_properties(test_mpc_deterministic_scenarios PROPERTIES
    ENVIRONMENT
      "PYTHONPATH=${MORPHI_MSGS_PREFIX}/lib/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages:$ENV{PYTHONPATH};LD_LIBRARY_PATH=${MORPHI_MSGS_PREFIX}/lib:$ENV{LD_LIBRARY_PATH}"
  )

  add_test(
    NAME test_nav_poly_traj_contract
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validation_tests/manual/unit/test_nav_poly_traj_contract.py
  )
  set_tests_properties(test_nav_poly_traj_contract PROPERTIES
    ENVIRONMENT
      "PYTHONPATH=${MORPHI_MSGS_PREFIX}/lib/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages:$ENV{PYTHONPATH};LD_LIBRARY_PATH=${MORPHI_MSGS_PREFIX}/lib:$ENV{LD_LIBRARY_PATH}"
  )

  add_test(
    NAME test_controller_config_profiles
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tools/validate_controller_configs.py
      --root ${CMAKE_CURRENT_SOURCE_DIR}
  )

  add_test(
    NAME test_controller_config_validator
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validation_tests/manual/unit/test_controller_config_validator.py
  )

  ament_add_gtest(test_traj_anal_copy
    validation_tests/ut/mpc_controller_ut/test/traj_anal_copy_test.cpp
  )
  if(TARGET test_traj_anal_copy)
    target_include_directories(test_traj_anal_copy PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_traj_anal_copy traj_opt)
    target_link_libraries(test_traj_anal_copy traj_opt::traj_opt)
  endif()

  ament_add_gtest(test_piecewise_traj_anal
    validation_tests/ut/mpc_controller_ut/test/piecewise_traj_anal_test.cpp
    src/rotation_reference_filter.cpp
  )
  if(TARGET test_piecewise_traj_anal)
    target_include_directories(test_piecewise_traj_anal PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_piecewise_traj_anal traj_opt)
    target_link_libraries(test_piecewise_traj_anal traj_opt::traj_opt)
  endif()

  ament_add_gtest(test_piecewise_trajectory
    validation_tests/manual/unit/test_piecewise_trajectory.cpp
    src/piecewise_trajectory_decoder.cpp
  )
  if(TARGET test_piecewise_trajectory)
    target_include_directories(test_piecewise_trajectory PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_piecewise_trajectory morphi_msgs traj_opt)
    target_link_libraries(test_piecewise_trajectory traj_opt::traj_opt)
  endif()

  ament_add_gtest(test_rotation_reference_filter
    validation_tests/manual/unit/test_rotation_reference_filter.cpp
    src/rotation_reference_filter.cpp
  )
  if(TARGET test_rotation_reference_filter)
    target_include_directories(test_rotation_reference_filter PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
  endif()

  ament_add_gtest(test_pure_rotation_steer_policy
    validation_tests/manual/unit/test_pure_rotation_steer_policy.cpp
    src/pure_rotation_steer_policy.cpp
  )
  if(TARGET test_pure_rotation_steer_policy)
    target_include_directories(test_pure_rotation_steer_policy PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
  endif()

  ament_add_gtest(test_ddr_piecewise_integration
    validation_tests/manual/integration/test_ddr_piecewise_integration.cpp
    src/ddr_chain.cpp
    src/piecewise_trajectory_decoder.cpp
    src/rotation_reference_filter.cpp
    src/pure_rotation_steer_policy.cpp
    src/four_wis_kinematics.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_ddr_piecewise_integration)
    target_include_directories(test_ddr_piecewise_integration PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
      ${PCL_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_ddr_piecewise_integration
      rclcpp std_msgs nav_msgs visualization_msgs geometry_msgs sensor_msgs
      trajectory_msgs morphi_msgs traj_opt tf2 tf2_geometry_msgs pcl_conversions
      mpc_base
    )
    target_link_libraries(test_ddr_piecewise_integration
      mpc_base::mpc_base traj_opt::traj_opt ${PCL_LIBRARIES}
    )
    target_compile_definitions(test_ddr_piecewise_integration PRIVATE
      CONTROLLER_0917_ROTATION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/validation_tests/manual/fixtures/hotel/bag_steer_2_abnormal_rotation_0917.csv")
  endif()

  ament_add_gtest(test_recorded_0915_piecewise_execution
    validation_tests/manual/integration/test_recorded_0915_piecewise_execution.cpp
    src/ddr_chain.cpp
    src/piecewise_trajectory_decoder.cpp
    src/rotation_reference_filter.cpp
    src/pure_rotation_steer_policy.cpp
    src/four_wis_kinematics.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_recorded_0915_piecewise_execution)
    set_tests_properties(test_recorded_0915_piecewise_execution PROPERTIES RUN_SERIAL TRUE)
    target_include_directories(test_recorded_0915_piecewise_execution PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
      ${PCL_INCLUDE_DIRS}
    )
    target_compile_definitions(test_recorded_0915_piecewise_execution PRIVATE
      CONTROLLER_0915_TRAJECTORY_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/validation_tests/manual/fixtures/hotel/piecewise_trajectories_0915.csv")
    ament_target_dependencies(test_recorded_0915_piecewise_execution
      rclcpp std_msgs nav_msgs visualization_msgs geometry_msgs sensor_msgs
      trajectory_msgs morphi_msgs traj_opt tf2 tf2_geometry_msgs pcl_conversions
      mpc_base
    )
    target_link_libraries(test_recorded_0915_piecewise_execution
      mpc_base::mpc_base traj_opt::traj_opt ${PCL_LIBRARIES}
    )
  endif()

  ament_add_gtest(test_ddr_rotation_output_integration
    validation_tests/manual/integration/test_ddr_rotation_output_integration.cpp
    src/ddr_chain.cpp
    src/piecewise_trajectory_decoder.cpp
    src/rotation_reference_filter.cpp
    src/pure_rotation_steer_policy.cpp
    src/four_wis_kinematics.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_ddr_rotation_output_integration)
    target_include_directories(test_ddr_rotation_output_integration PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
      ${PCL_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_ddr_rotation_output_integration
      rclcpp std_msgs nav_msgs visualization_msgs geometry_msgs sensor_msgs
      trajectory_msgs morphi_msgs traj_opt tf2 tf2_geometry_msgs pcl_conversions
      mpc_base
    )
    target_link_libraries(test_ddr_rotation_output_integration
      mpc_base::mpc_base traj_opt::traj_opt ${PCL_LIBRARIES}
    )
  endif()

  # P1-7: FourWIS Kinematics 单元测试
  ament_add_gtest(test_four_wis_kinematics
    validation_tests/manual/unit/test_four_wis_kinematics.cpp
    src/four_wis_kinematics.cpp
  )
  if(TARGET test_four_wis_kinematics)
    target_include_directories(test_four_wis_kinematics PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
  endif()

  # P1-7: FourWIS Kinematics 集成测试（使用真实 rosbag 数据）
  # 测试数据由 tools/extract_integration_test_data.py 生成
  ament_add_gtest(test_four_wis_integration
    validation_tests/manual/integration/test_four_wis_integration.cpp
    src/four_wis_kinematics.cpp
  )
  if(TARGET test_four_wis_integration)
    target_include_directories(test_four_wis_integration PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/validation_tests/manual/integration/test_data
      ${EIGEN3_INCLUDE_DIRS}
    )
  endif()

  ament_add_gtest(test_wb_command_publisher
    validation_tests/manual/unit/test_wb_command_publisher.cpp
    src/wb_command_publisher.cpp
    src/direct_cmd_vel_smoother.cpp
    src/wb_relative_frame.cpp
    src/four_wis_kinematics.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_wb_command_publisher)
    target_include_directories(test_wb_command_publisher PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_wb_command_publisher
      rclcpp std_msgs nav_msgs geometry_msgs sensor_msgs trajectory_msgs mpc_base traj_opt
    )
    target_link_libraries(test_wb_command_publisher
      mpc_base::mpc_base
      traj_opt::traj_opt
    )
  endif()

  ament_add_gtest(test_wb_mpc_solver
    validation_tests/manual/unit/test_wb_mpc_solver.cpp
    src/wb_mpc_solver.cpp
  )
  if(TARGET test_wb_mpc_solver)
    target_include_directories(test_wb_mpc_solver PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_wb_mpc_solver
      rclcpp std_msgs nav_msgs geometry_msgs sensor_msgs trajectory_msgs mpc_base traj_opt
    )
    target_link_libraries(test_wb_mpc_solver
      mpc_base::mpc_base
      traj_opt::traj_opt
    )
  endif()

  ament_add_gtest(test_wb_mpc_problem_builder
    validation_tests/manual/unit/test_wb_mpc_problem_builder.cpp
    src/wb_mpc_problem_builder.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_wb_mpc_problem_builder)
    target_include_directories(test_wb_mpc_problem_builder PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_wb_mpc_problem_builder
      rclcpp std_msgs nav_msgs geometry_msgs sensor_msgs trajectory_msgs mpc_base traj_opt
    )
    target_link_libraries(test_wb_mpc_problem_builder
      mpc_base::mpc_base
      traj_opt::traj_opt
    )
  endif()

  ament_add_gtest(test_wb_chain_characterization
    validation_tests/manual/unit/test_wb_chain_characterization.cpp
    src/wb_chain.cpp
    src/joint_feedback_policy.cpp
    src/wb_mpc_solver.cpp
    src/wb_mpc_problem_builder.cpp
    src/wb_command_publisher.cpp
    src/direct_cmd_vel_smoother.cpp
    src/wb_trajectory_validator.cpp
    src/wb_relative_frame.cpp
    src/wb_trajectory_manager.cpp
    src/four_wis_kinematics.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_wb_chain_characterization)
    target_include_directories(test_wb_chain_characterization PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_wb_chain_characterization
      rclcpp std_msgs nav_msgs geometry_msgs sensor_msgs trajectory_msgs
      morphi_msgs tf2 tf2_geometry_msgs mpc_base traj_opt
    )
    target_link_libraries(test_wb_chain_characterization
      force_control_config force_control_trajectory
      mpc_controller_wb_jerk
      mpc_base::mpc_base
      traj_opt::traj_opt
    )
  endif()

  ament_add_gtest(test_wb_relative_frame
    validation_tests/manual/unit/test_wb_relative_frame.cpp
    src/wb_relative_frame.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_wb_relative_frame)
    target_include_directories(test_wb_relative_frame PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_wb_relative_frame
      sensor_msgs geometry_msgs nav_msgs trajectory_msgs traj_opt
    )
    target_link_libraries(test_wb_relative_frame traj_opt::traj_opt)
  endif()

  ament_add_gtest(test_wb_trajectory_validator
    validation_tests/manual/unit/test_wb_trajectory_validator.cpp
    src/wb_trajectory_validator.cpp
    src/wb_relative_frame.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_wb_trajectory_validator)
    target_include_directories(test_wb_trajectory_validator PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_wb_trajectory_validator
      rclcpp std_msgs sensor_msgs geometry_msgs nav_msgs trajectory_msgs
      tf2 tf2_geometry_msgs traj_opt
    )
    target_link_libraries(test_wb_trajectory_validator
      traj_opt::traj_opt
    )
  endif()

  ament_add_gtest(test_wb_trajectory_manager
    validation_tests/manual/unit/test_wb_trajectory_manager.cpp
    src/wb_trajectory_manager.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_wb_trajectory_manager)
    target_include_directories(test_wb_trajectory_manager PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_wb_trajectory_manager
      rclcpp std_msgs sensor_msgs geometry_msgs nav_msgs trajectory_msgs traj_opt
    )
    target_link_libraries(test_wb_trajectory_manager
      traj_opt::traj_opt
    )
  endif()

  ament_add_gtest(test_controller_command_pipeline
    validation_tests/manual/unit/test_controller_command_pipeline.cpp
    src/controller_command_pipeline.cpp
    src/model_x_steer_controller.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_controller_command_pipeline)
    target_include_directories(test_controller_command_pipeline PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_controller_command_pipeline
      rclcpp std_msgs sensor_msgs geometry_msgs nav_msgs trajectory_msgs traj_opt
    )
    target_link_libraries(test_controller_command_pipeline
      traj_opt::traj_opt
    )
  endif()

  ament_add_gtest(test_model_x_steer_controller
    validation_tests/manual/unit/test_model_x_steer_controller.cpp
    src/model_x_steer_controller.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_model_x_steer_controller)
    target_include_directories(test_model_x_steer_controller PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_model_x_steer_controller
      sensor_msgs geometry_msgs nav_msgs trajectory_msgs traj_opt
    )
    target_link_libraries(test_model_x_steer_controller traj_opt::traj_opt)
  endif()

  ament_add_gtest(test_safe_publish
    validation_tests/manual/unit/test_safe_publish.cpp
  )
  if(TARGET test_safe_publish)
    target_include_directories(test_safe_publish PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    ament_target_dependencies(test_safe_publish
      rclcpp std_msgs sensor_msgs geometry_msgs nav_msgs
    )
  endif()

  ament_add_gtest(test_direct_cmd_vel_smoother
    validation_tests/manual/unit/test_direct_cmd_vel_smoother.cpp
    src/direct_cmd_vel_smoother.cpp
  )
  if(TARGET test_direct_cmd_vel_smoother)
    target_include_directories(test_direct_cmd_vel_smoother PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    ament_target_dependencies(test_direct_cmd_vel_smoother geometry_msgs)
  endif()

  ament_add_gtest(test_viservo_direct_cmd_vel_smoothing
    validation_tests/manual/integration/test_viservo_direct_cmd_vel_smoothing.cpp
    src/viservo_chain.cpp
    src/direct_cmd_vel_smoother.cpp
    src/four_wis_kinematics.cpp
    src/mpc_common.cpp
    src/joint_feedback_policy.cpp
    src/viservo_body_command_limiter.cpp
  )
  if(TARGET test_viservo_direct_cmd_vel_smoothing)
    target_include_directories(test_viservo_direct_cmd_vel_smoothing PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_viservo_direct_cmd_vel_smoothing
      rclcpp geometry_msgs sensor_msgs trajectory_msgs morphi_msgs mpc_base traj_opt
    )
    target_link_libraries(test_viservo_direct_cmd_vel_smoothing
      force_control_trajectory
      mpc_base::mpc_base
      traj_opt::traj_opt
    )
  endif()

  ament_add_gtest(test_viservo_body_command_limiter
    validation_tests/manual/unit/test_viservo_body_command_limiter.cpp
    src/viservo_body_command_limiter.cpp
    src/joint_feedback_policy.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_viservo_body_command_limiter)
    target_include_directories(test_viservo_body_command_limiter PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_viservo_body_command_limiter
      sensor_msgs geometry_msgs trajectory_msgs traj_opt
    )
    target_link_libraries(test_viservo_body_command_limiter traj_opt::traj_opt)
  endif()

  ament_add_gtest(test_model_chassis_command
    validation_tests/manual/unit/test_model_chassis_command.cpp)
  if(TARGET test_model_chassis_command)
    target_include_directories(test_model_chassis_command PRIVATE include)
    ament_target_dependencies(test_model_chassis_command geometry_msgs)
  endif()

  ament_add_gtest(test_controller_inbox
    validation_tests/manual/unit/test_controller_inbox.cpp
    src/controller_inbox.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_controller_inbox)
    target_include_directories(test_controller_inbox PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_controller_inbox
      rclcpp std_msgs sensor_msgs geometry_msgs nav_msgs trajectory_msgs morphi_msgs traj_opt
    )
    target_link_libraries(test_controller_inbox
      traj_opt::traj_opt
    )
  endif()

  ament_add_gtest(test_controller_parameter_loader
    validation_tests/manual/unit/test_controller_parameter_loader.cpp
    src/controller_parameter_loader.cpp
    src/chassis_parameter_loader.cpp
  )
  if(TARGET test_controller_parameter_loader)
    target_include_directories(test_controller_parameter_loader PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    ament_target_dependencies(test_controller_parameter_loader rclcpp sensor_msgs)
  endif()

  ament_add_gtest(test_controller_coordinator
    validation_tests/manual/unit/test_controller_coordinator.cpp
    src/controller_inbox.cpp
    src/wb_relative_frame.cpp
    src/mpc_common.cpp
  )
  if(TARGET test_controller_coordinator)
    target_include_directories(test_controller_coordinator PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_controller_coordinator
      rclcpp std_msgs sensor_msgs geometry_msgs nav_msgs trajectory_msgs
      morphi_msgs tf2 tf2_geometry_msgs traj_opt mpc_base
    )
    target_link_libraries(test_controller_coordinator
      traj_opt::traj_opt
      mpc_base::mpc_base
    )
  endif()

  ament_add_gtest(test_work_chain_state_machine
    validation_tests/manual/unit/test_work_chain_state_machine.cpp
  )
  if(TARGET test_work_chain_state_machine)
    target_include_directories(test_work_chain_state_machine PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${EIGEN3_INCLUDE_DIRS}
    )
    ament_target_dependencies(test_work_chain_state_machine
      rclcpp std_msgs sensor_msgs geometry_msgs nav_msgs trajectory_msgs
      morphi_msgs traj_opt
    )
    target_link_libraries(test_work_chain_state_machine
      traj_opt::traj_opt
    )
  endif()

  get_target_property(MPC_RUNTIME_CONTRACT_SOURCES mpc SOURCES)
  list(REMOVE_ITEM MPC_RUNTIME_CONTRACT_SOURCES src/main.cpp)
  ament_add_gtest(test_mpc_runtime_contract
    validation_tests/manual/unit/test_mpc_runtime_callbacks.cpp
    validation_tests/manual/unit/test_model_chassis_runtime.cpp
    validation_tests/manual/unit/test_mpc_runtime_parameters.cpp
    validation_tests/manual/unit/test_mpc_runtime_commands.cpp
    validation_tests/manual/unit/test_wheel_odom_runtime.cpp
    ${MPC_RUNTIME_CONTRACT_SOURCES}
    TIMEOUT 600
  )
  if(TARGET test_mpc_runtime_contract)
    set_tests_properties(test_mpc_runtime_contract PROPERTIES RUN_SERIAL TRUE)
    ament_target_dependencies(test_mpc_runtime_contract
      rclcpp std_msgs nav_msgs visualization_msgs geometry_msgs sensor_msgs
      trajectory_msgs morphi_msgs traj_opt tf2 tf2_geometry_msgs pcl_conversions)
    target_link_libraries(test_mpc_runtime_contract
      mpc_controller_wb_jerk
      force_control_config force_control_trajectory forcectrl_processor
      ${teacher_acceleration_typesupport}
      mpc_controller_ddr_core mpc_controller_viservo_core
      mpc_base::mpc_base traj_opt::traj_opt ${PCL_LIBRARIES}
      ${MORPHILOG_LIBRARY} pthread)
    target_compile_definitions(test_mpc_runtime_contract PRIVATE
      MPC_RUNTIME_URDF="${CMAKE_CURRENT_SOURCE_DIR}/validation_tests/manual/fixtures/force_test_robot.urdf"
      MPC_RUNTIME_PROFILE="${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2501_V1.2/controller.yaml")
  endif()

  # Add coverage targets (defined in cmake/CodeCoverage.cmake)
  add_coverage_target()
endif()

ament_export_targets(export_mpc_controller_targets HAS_LIBRARY_TARGET NAMESPACE mpc_controller::)
ament_export_include_directories(include)
ament_export_dependencies(
  rclcpp std_msgs nav_msgs visualization_msgs geometry_msgs sensor_msgs trajectory_msgs
  morphi_msgs traj_opt tf2 tf2_geometry_msgs pcl_conversions mpc_base Eigen3 osqp Threads
  rosidl_default_runtime)

ament_package()
