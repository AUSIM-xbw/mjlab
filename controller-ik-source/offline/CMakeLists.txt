cmake_minimum_required(VERSION 3.18)
project(mz2603_offline_cores LANGUAGES CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(CTest)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
if(TARGET yaml-cpp::yaml-cpp)
  set(YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
  set(YAML_CPP_TARGET yaml-cpp)
endif()
find_path(MORPHILOG_INCLUDE_DIR NAMES morphilog.h REQUIRED)
find_library(MORPHILOG_LIBRARY NAMES morphilog REQUIRED)

set(IK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../mq02_kinematics")
file(GLOB EXPRESS_CORE_SOURCES CONFIGURE_DEPENDS
  "${IK_ROOT}/src/solver/analytic_ik/express/core/*.cpp")
add_library(mz2603_express_core STATIC ${EXPRESS_CORE_SOURCES})
target_compile_features(mz2603_express_core PUBLIC cxx_std_17)
target_include_directories(mz2603_express_core
  PUBLIC "${IK_ROOT}/src" "${IK_ROOT}/include"
  PRIVATE "${MORPHILOG_INCLUDE_DIR}")
target_link_libraries(mz2603_express_core
  PUBLIC Eigen3::Eigen ${YAML_CPP_TARGET}
  PRIVATE "${MORPHILOG_LIBRARY}" Threads::Threads)

set(FORCE_BUILD_ROS_TESTS OFF)
set(FORCE_BUILD_TORQUE_TESTS OFF)
add_subdirectory("../controller/validation_tests/force_preview" force_preview)

if(BUILD_TESTING)
  add_executable(mz2603_offline_core_smoke core_smoke.cpp)
  target_link_libraries(mz2603_offline_core_smoke
    PRIVATE mz2603_express_core force_preview_core)
  add_test(NAME mz2603_offline_core_smoke COMMAND mz2603_offline_core_smoke
    "${IK_ROOT}/config/MZ2603_V1.1/analytic_ik_service_node.yaml")
  add_test(NAME mz2603_teacher_a1_smoke COMMAND mz2603_offline_core_smoke
    "${CMAKE_CURRENT_SOURCE_DIR}/../../configs/mz2603_teacher_a1/analytic_ik_service_node.yaml")
endif()

option(MZ2603_BUILD_DISTILLATION "Build the offline distillation runtime" OFF)
option(MZ2603_VALIDATE_ROS_TRANSPORT "Build the replay runtime with ROS message types" OFF)
if(MZ2603_BUILD_DISTILLATION)
  add_library(mz2603_measured_arm_angles SHARED measured_arm_angles.cpp)
  target_link_libraries(mz2603_measured_arm_angles PRIVATE mz2603_express_core)
  find_package(pinocchio CONFIG REQUIRED)
  set(CONTROLLER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../controller")
  add_library(mz2603_target_feedforward STATIC
    "${CONTROLLER_ROOT}/src/force_control/forcectrl_processor.cpp")
  target_compile_features(mz2603_target_feedforward PUBLIC cxx_std_17)
  target_compile_definitions(mz2603_target_feedforward PRIVATE FORCE_CONTROL_TARGET_ONLY)
  target_include_directories(mz2603_target_feedforward
    PUBLIC "${CONTROLLER_ROOT}/include")
  target_link_libraries(mz2603_target_feedforward PRIVATE pinocchio::pinocchio)
  # Share the actual ROS nodes' controller and IK implementations. Only their
  # message storage types are different in the in-process build.
  add_library(mz2603_streaming_core STATIC
    "${CONTROLLER_ROOT}/src/force_control/shared_trajectory.cpp"
    "${CONTROLLER_ROOT}/src/force_control/trajectory_batch_adapter.cpp"
    "${IK_ROOT}/src/common/solver.cpp"
    "${IK_ROOT}/src/common/robot_model/transform_utils.cpp"
    "${IK_ROOT}/src/preprocess/preprocess.cpp"
    "${IK_ROOT}/src/preprocess/input_adapter.cpp"
    "${IK_ROOT}/src/preprocess/adapters/analytic_preprocess.cpp"
    "${IK_ROOT}/src/solver/analytic_ik/express/express_analytic_solver.cpp"
    "${IK_ROOT}/src/postprocess/analytic/analytic_postprocess.cpp")
  if(MZ2603_VALIDATE_ROS_TRANSPORT)
    find_package(rclcpp REQUIRED)
    find_package(sensor_msgs REQUIRED)
    find_package(trajectory_msgs REQUIRED)
    target_compile_definitions(mz2603_streaming_core PUBLIC MZ2603_VALIDATE_ROS_TRANSPORT)
    target_link_libraries(mz2603_streaming_core PUBLIC
      rclcpp::rclcpp
      sensor_msgs::sensor_msgs__rosidl_generator_cpp
      trajectory_msgs::trajectory_msgs__rosidl_generator_cpp)
  else()
    target_compile_definitions(mz2603_streaming_core PUBLIC FORCE_CONTROL_STANDALONE)
  endif()
  target_include_directories(mz2603_streaming_core PRIVATE "${MORPHILOG_INCLUDE_DIR}")
  target_link_libraries(mz2603_streaming_core
    PUBLIC mz2603_express_core force_preview_core Threads::Threads)
  add_library(mz2603_distillation_native SHARED distillation_native.cpp)
  target_link_libraries(mz2603_distillation_native
    PRIVATE mz2603_streaming_core mz2603_target_feedforward)

  if(BUILD_TESTING AND NOT MZ2603_VALIDATE_ROS_TRANSPORT)
    add_executable(mz2603_elbow_outward_test
      "${IK_ROOT}/test/express_elbow_outward_test.cpp")
    target_compile_definitions(mz2603_elbow_outward_test PRIVATE
      PROJECT_SOURCE_DIR="${IK_ROOT}")
    target_link_libraries(mz2603_elbow_outward_test PRIVATE mz2603_streaming_core)
    add_test(NAME mz2603_elbow_outward_test COMMAND mz2603_elbow_outward_test)

    add_executable(mz2603_student_receipt_test student_receipt_test.cpp)
    target_link_libraries(mz2603_student_receipt_test PRIVATE mz2603_streaming_core)
    add_test(NAME mz2603_student_receipt_test COMMAND mz2603_student_receipt_test)
  endif()

  add_library(mz2603_acceleration_executor SHARED acceleration_executor.cpp)
  target_compile_definitions(mz2603_acceleration_executor PRIVATE FORCE_CONTROL_STANDALONE)
  target_include_directories(mz2603_acceleration_executor PRIVATE "${IK_ROOT}/src")
  target_link_libraries(mz2603_acceleration_executor PRIVATE
    force_preview_core mz2603_target_feedforward ${YAML_CPP_TARGET} Threads::Threads)
endif()
