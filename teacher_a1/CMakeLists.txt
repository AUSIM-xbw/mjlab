cmake_minimum_required(VERSION 3.18)
project(mz2603_teacher_a1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
find_package(osqp CONFIG REQUIRED)
find_package(pinocchio CONFIG REQUIRED)
find_path(MORPHILOG_INCLUDE_DIR NAMES morphilog.h REQUIRED)
find_library(MORPHILOG_LIBRARY NAMES morphilog REQUIRED)
if(TARGET yaml-cpp::yaml-cpp)
  set(YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
  set(YAML_CPP_TARGET yaml-cpp)
endif()

set(IK native/mq02_kinematics/src)
set(EXPRESS ${IK}/solver/analytic_ik/express)
set(FC native/controller/src/force_control)

add_library(mz2603_express_core STATIC
  ${EXPRESS}/core/kinematic.cpp
  ${EXPRESS}/core/kinematic_waist.cpp
  ${EXPRESS}/core/parallel_waist_sampling.cpp
  ${EXPRESS}/core/self_collision_check.cpp
  ${EXPRESS}/core/waist_heuristic_sample.cpp
  ${EXPRESS}/core/whole_body_manipulability.cpp
  ${EXPRESS}/core/whole_body_sampling.cpp)
target_include_directories(mz2603_express_core
  PUBLIC ${IK} PRIVATE "${MORPHILOG_INCLUDE_DIR}")
target_link_libraries(mz2603_express_core PUBLIC Eigen3::Eigen ${YAML_CPP_TARGET}
  PRIVATE "${MORPHILOG_LIBRARY}" Threads::Threads)

add_library(force_preview_core STATIC
  ${FC}/discrete_trajectory.cpp
  ${FC}/batch_trajectory.cpp
  ${FC}/linear_position_trajectory.cpp
  ${FC}/acceleration_mpc.cpp)
target_include_directories(force_preview_core PUBLIC native/controller/include)
target_link_libraries(force_preview_core PUBLIC Eigen3::Eigen osqp::osqp)

add_library(mz2603_target_feedforward STATIC ${FC}/forcectrl_processor.cpp)
target_compile_definitions(mz2603_target_feedforward PRIVATE FORCE_CONTROL_TARGET_ONLY)
target_include_directories(mz2603_target_feedforward PUBLIC native/controller/include)
target_link_libraries(mz2603_target_feedforward PRIVATE pinocchio::pinocchio)

add_library(mz2603_streaming_core STATIC
  ${FC}/shared_trajectory.cpp
  ${FC}/trajectory_batch_adapter.cpp
  ${IK}/common/solver.cpp
  ${IK}/common/robot_model/transform_utils.cpp
  ${IK}/preprocess/preprocess.cpp
  ${IK}/preprocess/input_adapter.cpp
  ${IK}/preprocess/adapters/analytic_preprocess.cpp
  ${EXPRESS}/express_analytic_solver.cpp
  ${IK}/postprocess/analytic/analytic_postprocess.cpp)
target_compile_definitions(mz2603_streaming_core PUBLIC FORCE_CONTROL_STANDALONE)
target_include_directories(mz2603_streaming_core PRIVATE "${MORPHILOG_INCLUDE_DIR}")
target_link_libraries(mz2603_streaming_core
  PUBLIC mz2603_express_core force_preview_core Threads::Threads)

add_library(mz2603_distillation_native SHARED native/offline/distillation_native.cpp)
target_link_libraries(mz2603_distillation_native
  PRIVATE mz2603_streaming_core mz2603_target_feedforward)

add_library(mz2603_acceleration_executor SHARED native/offline/acceleration_executor.cpp)
target_compile_definitions(mz2603_acceleration_executor PRIVATE FORCE_CONTROL_STANDALONE)
target_include_directories(mz2603_acceleration_executor PRIVATE ${IK})
target_link_libraries(mz2603_acceleration_executor PRIVATE
  force_preview_core mz2603_target_feedforward ${YAML_CPP_TARGET} Threads::Threads)
