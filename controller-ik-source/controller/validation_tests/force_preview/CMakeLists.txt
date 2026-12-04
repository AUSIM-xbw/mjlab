cmake_minimum_required(VERSION 3.16)
project(force_preview_validation LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()
find_package(Eigen3 REQUIRED)
find_package(osqp REQUIRED CONFIG)
find_package(GTest REQUIRED)
get_filename_component(CONTROLLER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
add_library(force_preview_core
  ${CONTROLLER_ROOT}/src/force_control/discrete_trajectory.cpp
  ${CONTROLLER_ROOT}/src/force_control/batch_trajectory.cpp
  ${CONTROLLER_ROOT}/src/force_control/linear_position_trajectory.cpp
  ${CONTROLLER_ROOT}/src/force_control/acceleration_mpc.cpp)
target_include_directories(force_preview_core PUBLIC ${CONTROLLER_ROOT}/include)
target_link_libraries(force_preview_core PUBLIC Eigen3::Eigen osqp::osqp)
target_compile_options(force_preview_core PRIVATE -Wall -Wextra -Wpedantic)
add_executable(force_preview_tests test_preview.cpp test_batch_trajectory.cpp)
target_link_libraries(force_preview_tests PRIVATE force_preview_core GTest::gtest_main)
add_test(NAME force_preview_tests COMMAND force_preview_tests)
add_executable(force_batch_demo batch_demo.cpp)
target_link_libraries(force_batch_demo PRIVATE force_preview_core)
add_executable(force_preview_demo preview_demo.cpp)
target_link_libraries(force_preview_demo PRIVATE force_preview_core)
option(FORCE_BUILD_ROS_TESTS "Build the real ROS adapter/config regression tests" OFF)
if(FORCE_BUILD_ROS_TESTS)
  find_package(ament_cmake REQUIRED)
  find_package(rclcpp REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(trajectory_msgs REQUIRED)
  find_package(ament_index_cpp REQUIRED)
  find_package(urdf REQUIRED)
  find_package(Threads REQUIRED)
  add_library(force_preview_ros
    ${CONTROLLER_ROOT}/src/force_control/trajectory_processor.cpp
  ${CONTROLLER_ROOT}/src/force_control/shared_trajectory.cpp
  ${CONTROLLER_ROOT}/src/force_control/trajectory_batch_adapter.cpp
    ${CONTROLLER_ROOT}/src/force_control/config.cpp
    ${CONTROLLER_ROOT}/src/controller_parameter_loader.cpp)
  target_link_libraries(force_preview_ros force_preview_core Threads::Threads)
  ament_target_dependencies(force_preview_ros rclcpp sensor_msgs trajectory_msgs ament_index_cpp urdf)
  add_executable(force_preview_ros_tests
    ${CONTROLLER_ROOT}/validation_tests/manual/unit/test_force_trajectory_processor.cpp
    ${CONTROLLER_ROOT}/validation_tests/manual/unit/test_shared_trajectory.cpp
    ${CONTROLLER_ROOT}/validation_tests/manual/unit/test_shared_calibration.cpp
    ${CONTROLLER_ROOT}/validation_tests/manual/unit/test_shared_linear_position.cpp
    ${CONTROLLER_ROOT}/validation_tests/manual/unit/test_force_config.cpp
    ${CONTROLLER_ROOT}/validation_tests/manual/unit/test_shared_gripper.cpp
    ${CONTROLLER_ROOT}/validation_tests/manual/unit/test_gripper_mapping.cpp)
  target_link_libraries(force_preview_ros_tests PRIVATE force_preview_ros GTest::gtest_main)
  target_compile_definitions(force_preview_ros_tests PRIVATE CONTROLLER_SOURCE_DIR="${CONTROLLER_ROOT}")
  add_test(NAME force_preview_ros_tests COMMAND force_preview_ros_tests)
  add_executable(force_batch_ros_replay batch_ros_replay.cpp)
  target_link_libraries(force_batch_ros_replay PRIVATE force_preview_ros)
endif()
option(FORCE_BUILD_TORQUE_TESTS "Build Pinocchio torque and calibration integration tests" OFF)
if(FORCE_BUILD_TORQUE_TESTS)
  if(NOT FORCE_BUILD_ROS_TESTS)
    message(FATAL_ERROR "FORCE_BUILD_TORQUE_TESTS requires FORCE_BUILD_ROS_TESTS")
  endif()
  find_package(pinocchio REQUIRED)
  add_library(force_preview_torque
    ${CONTROLLER_ROOT}/src/force_control/forcectrl_processor.cpp
    ${CONTROLLER_ROOT}/src/force_control/computed_torque_controller.cpp
    ${CONTROLLER_ROOT}/src/force_control/acceleration_command.cpp)
  target_link_libraries(force_preview_torque PUBLIC force_preview_ros pinocchio::pinocchio Threads::Threads)
  add_executable(force_preview_torque_tests
    ${CONTROLLER_ROOT}/validation_tests/manual/unit/test_forcectrl_processor.cpp
    ${CONTROLLER_ROOT}/validation_tests/manual/unit/test_computed_torque_core.cpp
    ${CONTROLLER_ROOT}/validation_tests/manual/unit/test_calibration_force_integration.cpp
    ${CONTROLLER_ROOT}/validation_tests/manual/unit/test_acceleration_command.cpp)
  target_link_libraries(force_preview_torque_tests PRIVATE force_preview_torque GTest::gtest_main)
  target_compile_definitions(force_preview_torque_tests PRIVATE
    FORCE_TEST_URDF="${CONTROLLER_ROOT}/validation_tests/manual/fixtures/force_test_robot.urdf"
    FORCE_COUPLED_URDF="${CONTROLLER_ROOT}/validation_tests/manual/fixtures/force_coupled_robot.urdf")
  add_test(NAME force_preview_torque_tests COMMAND force_preview_torque_tests)
endif()
