cmake_minimum_required(VERSION 3.8)
project(analytic_ik_service)

# The input core has no ROS/model dependency and can be verified on its own.
option(IK_PREPROCESS_ONLY "Build only the standalone preprocessing core and its tests" OFF)
find_package(Threads REQUIRED)
add_library(ik_preprocess STATIC src/preprocess/preprocess.cpp src/preprocess/input_adapter.cpp)
target_compile_features(ik_preprocess PUBLIC cxx_std_17)
target_include_directories(ik_preprocess PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(ik_preprocess PUBLIC Threads::Threads)
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(ik_preprocess PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(IK_PREPROCESS_ONLY)
  include(CTest)
  if(BUILD_TESTING)
    add_executable(preprocess_test test/preprocess_test.cpp)
    target_link_libraries(preprocess_test PRIVATE ik_preprocess)
    add_test(NAME analytic_ik_service_preprocess COMMAND preprocess_test)
    set_tests_properties(analytic_ik_service_preprocess PROPERTIES TIMEOUT 30)
  endif()
  return()
endif()

# ROS 2 Humble loads Python extensions from the system interpreter.
# If CMake picks up an active Conda Python here, rosidl_generator_py emits
# ABI-tagged modules that rclpy (Python 3.10) cannot import at runtime.
if(DEFINED ENV{ROS_DISTRO} AND EXISTS "/usr/bin/python3")
  if(DEFINED Python3_EXECUTABLE AND NOT Python3_EXECUTABLE STREQUAL "/usr/bin/python3")
    message(STATUS
      "Overriding Python3_EXECUTABLE=${Python3_EXECUTABLE} with /usr/bin/python3 for ROS 2 compatibility")
    unset(PYTHON_EXECUTABLE CACHE)
    unset(PYTHON_INCLUDE_DIR CACHE)
    unset(PYTHON_LIBRARY CACHE)
    unset(PYTHON_LIBRARY_DEBUG CACHE)
    unset(Python3_EXECUTABLE CACHE)
    unset(_Python3_EXECUTABLE CACHE)
  endif()

  set(Python3_EXECUTABLE "/usr/bin/python3" CACHE FILEPATH
    "Python executable used by ROS 2 interface generators" FORCE)
  set(PYTHON_EXECUTABLE "/usr/bin/python3" CACHE FILEPATH
    "Python executable used by rosidl_generator_py" FORCE)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(morphi_msgs REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosbag2_storage REQUIRED)

find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(ament_index_cpp REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/TeacherIkResult.msg"
  DEPENDENCIES std_msgs builtin_interfaces)
rosidl_get_typesupport_target(teacher_ik_typesupport
  ${PROJECT_NAME} rosidl_typesupport_cpp)


# ─────────────────────────────────────────────────────────────────────────────
# whole-body (WBC) chain dependencies
#
# The vendored embodied_robot_model core needs Pinocchio + TinyXML2; the vendored
# ROS-side helpers need PCL + tf2_eigen + urdf. Pinocchio may come from a cmeel
# prefix (as in the standalone package) or from the ROS prefix, so the cmeel path
# is only prepended when it exists.
# ─────────────────────────────────────────────────────────────────────────────
set(PINOCCHIO_CMEEL_PREFIX
  "/home/robot/miniconda3/envs/agile_env/lib/python3.11/site-packages/cmeel.prefix")
if(EXISTS "${PINOCCHIO_CMEEL_PREFIX}")
  list(APPEND CMAKE_PREFIX_PATH "${PINOCCHIO_CMEEL_PREFIX}")
endif()

find_package(pinocchio CONFIG REQUIRED)
find_package(TinyXML2 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io)
find_package(tf2_eigen REQUIRED)
find_package(urdf REQUIRED)
find_package(visualization_msgs REQUIRED)

set(MORPHILOG_WORKSPACE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../logger" CACHE PATH
  "Workspace morphilog source/build root")
set(MORPHILOG_FALLBACK_ROOT "/usr/local" CACHE PATH
  "Fallback morphilog install root used when the workspace logger is unavailable")

set(MORPHILOG_SEARCH_ROOTS
  "${MORPHILOG_WORKSPACE_ROOT}"
  "${MORPHILOG_FALLBACK_ROOT}"
)

unset(MORPHILOG_INCLUDE_DIR)
unset(MORPHILOG_INCLUDE_DIR CACHE)
unset(MORPHILOG_LIBRARY)
unset(MORPHILOG_LIBRARY CACHE)

foreach(MORPHILOG_ROOT IN LISTS MORPHILOG_SEARCH_ROOTS)
  if(MORPHILOG_INCLUDE_DIR AND MORPHILOG_LIBRARY)
    break()
  endif()

  set(MORPHILOG_INCLUDE_DIR_CANDIDATE "${MORPHILOG_ROOT}/include")
  set(MORPHILOG_LIBRARY_CANDIDATES
    "${MORPHILOG_ROOT}/build/libmorphilog.a"
    "${MORPHILOG_ROOT}/lib/libmorphilog.a"
  )

  foreach(MORPHILOG_LIBRARY_CANDIDATE IN LISTS MORPHILOG_LIBRARY_CANDIDATES)
    if(EXISTS "${MORPHILOG_INCLUDE_DIR_CANDIDATE}/log_manager.h"
        AND EXISTS "${MORPHILOG_INCLUDE_DIR_CANDIDATE}/morphilog.h"
        AND EXISTS "${MORPHILOG_LIBRARY_CANDIDATE}")
      set(MORPHILOG_INCLUDE_DIR "${MORPHILOG_INCLUDE_DIR_CANDIDATE}")
      set(MORPHILOG_LIBRARY "${MORPHILOG_LIBRARY_CANDIDATE}")
      break()
    endif()
  endforeach()

  if(MORPHILOG_INCLUDE_DIR AND MORPHILOG_LIBRARY)
    break()
  endif()
endforeach()

if(NOT MORPHILOG_INCLUDE_DIR OR NOT MORPHILOG_LIBRARY)
  message(FATAL_ERROR "morphilog not found. Build/install logger first.")
endif()

message(STATUS "Using morphilog include dir: ${MORPHILOG_INCLUDE_DIR}")
message(STATUS "Using morphilog library: ${MORPHILOG_LIBRARY}")

include_directories(
        ${PROJECT_SOURCE_DIR}/include/
        ${PROJECT_SOURCE_DIR}/src/
        ${PROJECT_SOURCE_DIR}/include/planner/
        ${MORPHILOG_INCLUDE_DIR}
)

set(ANALYTIC_IK_SERVICE_NODE_SOURCES
  src/main.cpp
  src/runtime/application.cpp
  src/runtime/analytic_runner.cpp
  src/runtime/skeleton_runner.cpp
  src/runtime/startup/startup.cpp
  src/runtime/startup/rosbag_playback.cpp
  src/runtime/startup/command_bootstrap.cpp
  src/runtime/reset/reset_types.cpp
  src/runtime/reset/reset_coordinator.cpp
  src/transport/ros/reset_action.cpp
)

add_library(ik_postprocess_analytic STATIC src/postprocess/analytic/analytic_postprocess.cpp)
target_compile_features(ik_postprocess_analytic PUBLIC cxx_std_17)
target_link_libraries(ik_postprocess_analytic yaml-cpp Eigen3::Eigen ${MORPHILOG_LIBRARY})
ament_target_dependencies(ik_postprocess_analytic sensor_msgs trajectory_msgs)

add_library(ik_preprocess_analytic STATIC src/preprocess/adapters/analytic_preprocess.cpp)
target_link_libraries(ik_preprocess_analytic ik_solver_analytic)
ament_target_dependencies(ik_preprocess_analytic builtin_interfaces)

add_library(ik_analytic_transport STATIC
  src/transport/ros/analytic_node.cpp
  src/transport/ros/analytic_input.cpp
  src/transport/ros/analytic_output.cpp)
target_link_libraries(ik_analytic_transport ik_preprocess_analytic ik_postprocess_analytic ik_solver_core yaml-cpp Eigen3::Eigen ${MORPHILOG_LIBRARY})
target_link_libraries(ik_analytic_transport ${teacher_ik_typesupport})
ament_target_dependencies(ik_analytic_transport rclcpp std_msgs sensor_msgs trajectory_msgs geometry_msgs tf2 tf2_ros)

add_executable(analytic_ik_service_node
  ${ANALYTIC_IK_SERVICE_NODE_SOURCES}
)

add_executable(auto_analytic_ik_service_node
  ${ANALYTIC_IK_SERVICE_NODE_SOURCES}
)

# Geometry/selection has no ROS dependency. Keep the legacy core target as a
# compatibility facade for TF users; the new backends link the pure core.
add_library(ik_kinematics STATIC src/solver/analytic_ik/hotel/core/kinematic.cpp src/solver/analytic_ik/hotel/core/self_collision_check.cpp)
target_compile_features(ik_kinematics PUBLIC cxx_std_17)
target_include_directories(ik_kinematics PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(ik_kinematics PUBLIC Eigen3::Eigen yaml-cpp ${MORPHILOG_LIBRARY})
add_library(ik_solver_core STATIC src/transport/ros/tf_search_utils.cpp)

add_library(ik_common STATIC src/common/solver.cpp
  src/common/candidate_evaluator.cpp)
target_compile_features(ik_common PUBLIC cxx_std_17)
target_include_directories(ik_common PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(ik_common PUBLIC ik_preprocess ik_kinematics)

file(GLOB EXPRESS_CORE_SOURCES CONFIGURE_DEPENDS src/solver/analytic_ik/express/core/*.cpp)
add_library(ik_express_core STATIC ${EXPRESS_CORE_SOURCES})
target_compile_features(ik_express_core PUBLIC cxx_std_17)
target_link_libraries(ik_express_core PUBLIC Eigen3::Eigen yaml-cpp ${MORPHILOG_LIBRARY} pthread)

add_library(ik_solver_analytic STATIC
  src/solver/analytic_ik/hotel/hotel_analytic_solver.cpp
  src/solver/analytic_ik/analytic_factory.cpp
  src/solver/analytic_ik/express/express_analytic_solver.cpp src/common/robot_model/transform_utils.cpp)
target_link_libraries(ik_solver_analytic PUBLIC ik_common ik_express_core)


# Reuse the Skill's unchanged core snapshot; no runtime dependency on a user's
# checkout or on BVH/CSV readers. SOURCE.json pins every copied source file.
add_library(human2robot_retarget_core STATIC
  third_party/human2robot/src/retarget_types.cpp
  third_party/human2robot/src/human2robot_transform.cpp
  third_party/human2robot/src/human2robot_constraint.cpp
  third_party/human2robot/src/analytic_ik_adapter.cpp
)
target_compile_features(human2robot_retarget_core PUBLIC cxx_std_17)
target_include_directories(human2robot_retarget_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/human2robot/include)
target_link_libraries(human2robot_retarget_core PUBLIC Eigen3::Eigen yaml-cpp)

# Pose-level lazy-base filter (deadzone + hysteresis + 2nd-order critically damped
# spring-damper) that shapes the retarget chassis pose stream into a velocity
# command. It now comes from the vendored robot model instead of its own copy, so
# there is exactly one lazy_base_filter in the tree.
add_library(lazy_base_filter STATIC
  third_party/embodied_robot_model/src/lazy_base_filter.cpp
)
target_compile_features(lazy_base_filter PUBLIC cxx_std_17)
target_include_directories(lazy_base_filter PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/embodied_robot_model/include)

# ─────────────────────────────────────────────────────────────────────────────
# Vendored robot model + whole-body IK core (third_party/embodied_robot_model).
# Compiled into this package so analytic_ik_service carries no external package
# dependency on embodied_robot_model. Headers keep the embodied_robot_model/
# include prefix; every copied file is pinned in SOURCE.json.
# ─────────────────────────────────────────────────────────────────────────────
add_library(embodied_robot_model_core STATIC
  third_party/embodied_robot_model/src/collision_avoidance_task.cpp
  third_party/embodied_robot_model/src/esdf_map.cpp
  third_party/embodied_robot_model/src/lazy_base_filter.cpp
  third_party/embodied_robot_model/src/nullspace_solver.cpp
  third_party/embodied_robot_model/src/reference_task.cpp
  third_party/embodied_robot_model/src/robot_model.cpp
  third_party/embodied_robot_model/src/tracking_task.cpp
  third_party/embodied_robot_model/src/utility.cpp
  third_party/embodied_robot_model/src/whole_body_ik.cpp
)
target_compile_features(embodied_robot_model_core PUBLIC cxx_std_17)
target_include_directories(embodied_robot_model_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/embodied_robot_model/include)
target_link_libraries(embodied_robot_model_core
  PUBLIC
    Eigen3::Eigen
    yaml-cpp
    tinyxml2::tinyxml2
  PRIVATE
    pinocchio::pinocchio
)
if(EXISTS "${PINOCCHIO_CMEEL_PREFIX}/lib")
  set_target_properties(embodied_robot_model_core PROPERTIES
    BUILD_RPATH "${PINOCCHIO_CMEEL_PREFIX}/lib"
    INSTALL_RPATH "${PINOCCHIO_CMEEL_PREFIX}/lib"
    INSTALL_RPATH_USE_LINK_PATH TRUE
  )
endif()

# Whole-body runtime mode: the ported deploy node plus the ROS-side helpers it
# needs (environment map, realtime reference, point cloud). Only reached when the
# selected general section has run_whole_body: true.
add_library(whole_body_mode STATIC
  src/runtime/wbc_runtime.cpp
  src/runtime/wbc_runner.cpp
  src/transport/ros/wbc_node.cpp
  src/transport/ros/wbc_input.cpp
  src/transport/ros/wbc_output.cpp
  src/common/config/wbc_input_config.cpp
  src/transport/ros/environment/environment_map.cpp
  src/transport/ros/environment/realtime_reference.cpp
  src/transport/ros/environment/whole_body_ik_point_cloud.cpp
)
target_compile_features(whole_body_mode PUBLIC cxx_std_17)
target_include_directories(whole_body_mode PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(whole_body_mode
  embodied_robot_model_core
  ${MORPHILOG_LIBRARY}
  ${PCL_LIBRARIES}
  pthread
)
ament_target_dependencies(whole_body_mode
  rclcpp
  geometry_msgs
  sensor_msgs
  std_msgs
  tf2
  tf2_ros
  tf2_eigen
  trajectory_msgs
  nav_msgs
  urdf
  visualization_msgs
  ament_index_cpp
)

add_library(ik_retarget_algorithms STATIC src/solver/skeleton_wbc/retarget.cpp src/solver/skeleton_wbc/retarget_solver.cpp)
target_include_directories(ik_retarget_algorithms PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(ik_retarget_algorithms PUBLIC human2robot_retarget_core ik_kinematics)

add_library(ik_solver_skeleton STATIC src/solver/skeleton_wbc/skeleton_wbc_solver.cpp)
target_link_libraries(ik_solver_skeleton PUBLIC ik_common ik_retarget_algorithms)
add_library(ik_solver_jacobian STATIC src/solver/jacobian_wbc/jacobian_wbc_solver.cpp)
target_link_libraries(ik_solver_jacobian PUBLIC ik_common embodied_robot_model_core)
add_library(ik_postprocess_wbc STATIC src/postprocess/wbc/wbc_postprocess.cpp)
target_link_libraries(ik_postprocess_wbc ik_solver_jacobian ${MORPHILOG_LIBRARY})
ament_target_dependencies(ik_postprocess_wbc rclcpp trajectory_msgs)
add_library(ik_preprocess_wbc STATIC
  src/preprocess/adapters/wbc_preprocess.cpp
  src/preprocess/adapters/realtime_reference.cpp)
target_link_libraries(ik_preprocess_wbc ik_solver_jacobian ${MORPHILOG_LIBRARY})
ament_target_dependencies(ik_preprocess_wbc rclcpp)
target_link_libraries(whole_body_mode ik_preprocess_wbc ik_solver_jacobian ik_postprocess_wbc)

add_library(ik_postprocess_skeleton STATIC src/postprocess/skeleton/skeleton_output.cpp)
target_link_libraries(ik_postprocess_skeleton ik_retarget_algorithms lazy_base_filter)
ament_target_dependencies(ik_postprocess_skeleton trajectory_msgs)

add_library(ik_preprocess_skeleton STATIC src/preprocess/adapters/skeleton_preprocess.cpp)
target_link_libraries(ik_preprocess_skeleton ik_preprocess_analytic ik_solver_skeleton lazy_base_filter)
ament_target_dependencies(ik_preprocess_skeleton std_msgs)

add_library(pico_retarget STATIC
  src/transport/ros/skeleton_input.cpp
  src/transport/ros/skeleton_output.cpp
  src/common/config/skeleton_runtime_config.cpp
  src/runtime/chassis/retarget_chassis.cpp)
target_include_directories(pico_retarget PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pico_retarget
  ik_preprocess_skeleton
  ik_postprocess_skeleton
  ik_retarget_algorithms
  lazy_base_filter
  human2robot_retarget_core
  ik_solver_core
  ${MORPHILOG_LIBRARY}
)
ament_target_dependencies(pico_retarget
  rclcpp
  geometry_msgs
  trajectory_msgs
  diagnostic_msgs
  nav_msgs
)

target_link_libraries(analytic_ik_service_node
      pico_retarget ik_analytic_transport
      ik_solver_analytic ik_solver_skeleton
      whole_body_mode
      yaml-cpp
      Eigen3::Eigen
      ${MORPHILOG_LIBRARY}
      pthread
)

target_link_libraries(auto_analytic_ik_service_node
      pico_retarget ik_analytic_transport
      ik_solver_analytic ik_solver_skeleton
      whole_body_mode
      yaml-cpp
      Eigen3::Eigen
      ${MORPHILOG_LIBRARY}
      pthread
)

target_compile_definitions(analytic_ik_service_node PRIVATE
      MORPHILOG_MODULE="mq02_ik_solver_node"
)

target_compile_definitions(auto_analytic_ik_service_node PRIVATE
      MORPHILOG_MODULE="auto_analytic_ik_service_node"
      MQ02_PACKAGE_NAME="auto_analytic_ik_service"
      MQ02_GENERAL_CONFIG_SECTION="auto_general_config"
)

target_include_directories(ik_solver_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIRS}
)

target_link_libraries(ik_solver_core
  ik_kinematics
  yaml-cpp
  Eigen3::Eigen
)

ament_target_dependencies(ik_solver_core
  geometry_msgs
  rclcpp
  sensor_msgs
  tf2
  tf2_ros
)

ament_target_dependencies(analytic_ik_service_node
    rclcpp
    rclcpp_action
    std_msgs
        nav_msgs
        sensor_msgs
        trajectory_msgs
        geometry_msgs
        tf2
        tf2_ros
        ament_index_cpp
        morphi_msgs
        rosbag2_cpp
        rosbag2_storage
)

# 安装C++可执行文件（让ros2 run能找到）
ament_target_dependencies(auto_analytic_ik_service_node
    rclcpp
    rclcpp_action
    std_msgs
        nav_msgs
        sensor_msgs
        trajectory_msgs
        geometry_msgs
        tf2
        tf2_ros
        ament_index_cpp
        morphi_msgs
        rosbag2_cpp
        rosbag2_storage
)

install(TARGETS
  analytic_ik_service_node
  DESTINATION lib/${PROJECT_NAME}
)

install(TARGETS
  auto_analytic_ik_service_node
  DESTINATION lib/auto_analytic_ik_service
)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY config
  DESTINATION share/auto_analytic_ik_service
)

install(CODE
  "file(MAKE_DIRECTORY \"\${CMAKE_INSTALL_PREFIX}/share/ament_index/resource_index/packages\")
   file(MAKE_DIRECTORY \"\${CMAKE_INSTALL_PREFIX}/share/auto_analytic_ik_service\")
   file(WRITE \"\${CMAKE_INSTALL_PREFIX}/share/ament_index/resource_index/packages/auto_analytic_ik_service\" \"\")
   file(WRITE \"\${CMAKE_INSTALL_PREFIX}/share/auto_analytic_ik_service/package.xml\" \"<?xml version=\\\"1.0\\\"?>\\n<package format=\\\"3\\\">\\n  <name>auto_analytic_ik_service</name>\\n  <version>0.0.0</version>\\n  <description>Auto analytic IK service runtime package</description>\\n  <maintainer email=\\\"frank.sun@morphi.com\\\">robot</maintainer>\\n  <license>TODO: License declaration</license>\\n  <buildtool_depend>ament_cmake</buildtool_depend>\\n  <depend>analytic_ik_service</depend>\\n  <export>\\n    <build_type>ament_cmake</build_type>\\n  </export>\\n</package>\\n\")"
)

install(DIRECTORY bag
  DESTINATION share/${PROJECT_NAME}
)

install(TARGETS
  ik_solver_core ik_kinematics
  EXPORT export_ik_solver_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
  INCLUDES DESTINATION include
)

install(TARGETS ik_preprocess EXPORT export_ik_preprocess ARCHIVE DESTINATION lib)
install(FILES src/preprocess/preprocess.h src/preprocess/input_adapter.h DESTINATION include/preprocess)
install(FILES src/common/solver.h src/common/solver_io_description.h DESTINATION include/common)
ament_export_targets(export_ik_preprocess HAS_LIBRARY_TARGET)
ament_export_dependencies(Threads)

# Preserve the existing exported header surface under its canonical module paths.
set(IK_EXPORTED_HEADERS
  src/common/robot_model/kinematic.h
  src/common/robot_model/kinematic_utils.h
  src/common/robot_model/kinematic_solver_params.h
  src/common/constraints/self_collision_check.h
  src/common/constraints/arm67_joint_limit.hpp
  src/solver/analytic_ik/hotel/core/self_collision_check.h
  src/common/config/analytic_ik_config.h
  src/common/config/general_config.h
  src/common/robot_model/global_params.h
  src/solver/analytic_ik/hotel/core/kinematic.h
  src/solver/analytic_ik/hotel/core/kinematic_solver_params.h
  src/solver/analytic_ik/hotel/core/kinematic_utils.h
  src/runtime/loop_timing.h
  src/runtime/startup/rosbag_initial_state.h
  src/transport/ros/tf_search_utils.h)
foreach(header IN LISTS IK_EXPORTED_HEADERS)
  file(RELATIVE_PATH module_header "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/${header}")
  get_filename_component(module_directory "${module_header}" DIRECTORY)
  install(FILES "${header}" DESTINATION "include/${module_directory}")
endforeach()

ament_export_targets(export_ik_solver_core HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(
  Eigen3
  yaml-cpp
  sensor_msgs
  trajectory_msgs
  geometry_msgs
  rclcpp
  tf2
  tf2_ros
)

if(BUILD_TESTING)
  # Compile the same driver against a pinned baseline for exact output and
  # paired timing comparisons; this target is not a self-generated oracle.
  add_executable(express_compute_replay test/express_compute_replay.cpp)
  target_link_libraries(express_compute_replay PRIVATE ik_express_core)
  add_executable(express_waist_queue_replay test/express_waist_queue_replay.cpp)
  target_link_libraries(express_waist_queue_replay PRIVATE ik_express_core)
  add_executable(express_j1_replay test/express_j1_replay.cpp)
  target_link_libraries(express_j1_replay PRIVATE ik_express_core)

  add_executable(express_yaw_frequency_test test/express_yaw_frequency_test.cpp)
  target_link_libraries(express_yaw_frequency_test PRIVATE ik_express_core)
  add_test(NAME express_yaw_frequency_test COMMAND express_yaw_frequency_test ${CMAKE_CURRENT_SOURCE_DIR})
  add_executable(express_pitch_score_replay test/express_pitch_score_replay.cpp)
  target_link_libraries(express_pitch_score_replay PRIVATE ik_express_core)
  add_executable(express_yaw_frequency_replay test/express_yaw_frequency_replay.cpp)
  target_link_libraries(express_yaw_frequency_replay PRIVATE ik_solver_analytic)

  add_executable(express_elbow_outward_test test/express_elbow_outward_test.cpp)
  target_compile_definitions(express_elbow_outward_test PRIVATE PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(express_elbow_outward_test PRIVATE ik_solver_analytic)
  add_test(NAME analytic_ik_service_express_elbow_outward COMMAND express_elbow_outward_test)
  set_tests_properties(analytic_ik_service_express_elbow_outward PROPERTIES TIMEOUT 120)

  add_executable(preprocess_test test/preprocess_test.cpp)
  target_link_libraries(preprocess_test PRIVATE ik_preprocess)
  add_test(NAME analytic_ik_service_preprocess COMMAND preprocess_test)
  set_tests_properties(analytic_ik_service_preprocess PROPERTIES TIMEOUT 30)

  add_executable(analytic_isolation_test test/analytic_isolation/solver_contract_test.cpp)
  target_compile_definitions(analytic_isolation_test PRIVATE PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(analytic_isolation_test PRIVATE ik_solver_analytic ik_postprocess_analytic)
  add_test(NAME analytic_isolation_test COMMAND analytic_isolation_test)
  set_tests_properties(analytic_isolation_test PROPERTIES TIMEOUT 120)

  add_executable(solver_backends_test test/solver_backends_test.cpp)
  target_compile_definitions(solver_backends_test PRIVATE PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(solver_backends_test PRIVATE ik_solver_analytic ik_solver_skeleton ik_solver_jacobian)
  add_test(NAME analytic_ik_service_solver_backends COMMAND solver_backends_test)
  set_tests_properties(analytic_ik_service_solver_backends PROPERTIES TIMEOUT 120)

  add_executable(main_runtime_contract_test test/main_runtime_contract_test.cpp)
  target_link_libraries(main_runtime_contract_test ik_solver_core yaml-cpp Eigen3::Eigen ${MORPHILOG_LIBRARY})
  ament_target_dependencies(main_runtime_contract_test
    rclcpp rclcpp_action std_msgs sensor_msgs geometry_msgs morphi_msgs)
  target_include_directories(main_runtime_contract_test PRIVATE include)
  add_test(NAME main_runtime_contract_test COMMAND main_runtime_contract_test
    $<TARGET_FILE:analytic_ik_service_node>
    ${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2603_V1.0/analytic_ik_service_node.yaml)
  set_tests_properties(main_runtime_contract_test PROPERTIES TIMEOUT 90
    ENVIRONMENT "ROS_LOCALHOST_ONLY=1;ROS_DOMAIN_ID=228")
  add_executable(whole_body_runtime_contract_test test/whole_body_runtime_contract_test.cpp)
  target_link_libraries(whole_body_runtime_contract_test whole_body_mode)
  add_test(NAME whole_body_runtime_contract_test COMMAND whole_body_runtime_contract_test
    ${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2501_V1.0/analytic_ik_service_node.yaml
    ${CMAKE_CURRENT_SOURCE_DIR}/../robot_urdf/urdf/MZ2501_V1.0/robot_description.urdf)
  set_tests_properties(whole_body_runtime_contract_test PROPERTIES TIMEOUT 90
    ENVIRONMENT "ROS_LOCALHOST_ONLY=1;ROS_DOMAIN_ID=227")
  add_executable(rotation_euler_contract_test test/rotation_euler_contract_test.cpp)
  target_include_directories(rotation_euler_contract_test PRIVATE include)
  target_link_libraries(rotation_euler_contract_test Eigen3::Eigen)
  add_test(NAME rotation_euler_contract_test COMMAND rotation_euler_contract_test)
  add_executable(matrix_conversion_contract_test test/matrix_conversion_contract_test.cpp)
  target_include_directories(matrix_conversion_contract_test PRIVATE include)
  target_link_libraries(matrix_conversion_contract_test Eigen3::Eigen)
  add_test(NAME matrix_conversion_contract_test COMMAND matrix_conversion_contract_test)
  add_executable(pipeline_config_test test/pipeline_config_test.cpp)
  target_link_libraries(pipeline_config_test yaml-cpp)
  add_test(NAME pipeline_config_test COMMAND pipeline_config_test ${CMAKE_CURRENT_SOURCE_DIR})
  add_executable(whole_body_config_contract_test test/whole_body_config_contract_test.cpp)
  target_link_libraries(whole_body_config_contract_test whole_body_mode)
  add_test(NAME whole_body_config_contract_test COMMAND whole_body_config_contract_test)
  add_executable(tf_searcher_contract_test test/tf_searcher_contract_test.cpp)
  target_link_libraries(tf_searcher_contract_test ik_solver_core ${MORPHILOG_LIBRARY})
  add_test(NAME tf_searcher_contract_test COMMAND tf_searcher_contract_test)
  set_tests_properties(tf_searcher_contract_test PROPERTIES TIMEOUT 15 ENVIRONMENT "ROS_LOCALHOST_ONLY=1")
  add_executable(retarget_chassis_contract_test test/retarget_chassis_contract_test.cpp)
  target_link_libraries(retarget_chassis_contract_test pico_retarget)
  add_test(NAME retarget_chassis_contract_test COMMAND retarget_chassis_contract_test)
  add_executable(whole_body_helpers_test test/whole_body_helpers_test.cpp)
  target_link_libraries(whole_body_helpers_test whole_body_mode Eigen3::Eigen)
  add_test(NAME whole_body_helpers_test COMMAND whole_body_helpers_test)
  add_executable(whole_body_point_cloud_test test/whole_body_point_cloud_test.cpp)
  target_link_libraries(whole_body_point_cloud_test whole_body_mode Eigen3::Eigen)
  ament_target_dependencies(whole_body_point_cloud_test rclcpp sensor_msgs tf2_ros)
  add_test(NAME whole_body_point_cloud_test COMMAND whole_body_point_cloud_test)
  add_executable(postprocess_publication_test test/postprocess_publication_test.cpp)
  target_link_libraries(postprocess_publication_test ik_postprocess_analytic)
  add_test(NAME postprocess_publication_test COMMAND postprocess_publication_test)

  add_executable(reset_feedback_contract_test test/reset_feedback_contract_test.cpp
    src/runtime/reset/reset_types.cpp src/runtime/startup/startup.cpp)
  target_link_libraries(reset_feedback_contract_test pico_retarget ik_solver_analytic ik_solver_skeleton whole_body_mode yaml-cpp Eigen3::Eigen ${MORPHILOG_LIBRARY} pthread)
  ament_target_dependencies(reset_feedback_contract_test
    rclcpp rclcpp_action std_msgs sensor_msgs trajectory_msgs geometry_msgs tf2 tf2_ros ament_index_cpp morphi_msgs rosbag2_cpp rosbag2_storage)
  add_test(NAME reset_feedback_contract_test COMMAND reset_feedback_contract_test)
  add_executable(geometry_boundary_test test/geometry_boundary_test.cpp src/common/robot_model/transform_utils.cpp)
  target_include_directories(geometry_boundary_test PRIVATE include ${EIGEN3_INCLUDE_DIRS})
  target_link_libraries(geometry_boundary_test Eigen3::Eigen)
  add_test(NAME geometry_boundary_test COMMAND geometry_boundary_test)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()

  add_executable(retarget_test test/retarget_test.cpp)
  target_compile_definitions(retarget_test PRIVATE PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(retarget_test pico_retarget)
  add_test(NAME analytic_ik_service_retarget COMMAND retarget_test)
  add_test(NAME analytic_ik_service_retarget_v1_0 COMMAND retarget_test --model MZ2501_V1.0)

  add_executable(retarget_timestamp_test test/retarget_timestamp_test.cpp)
  target_compile_definitions(retarget_timestamp_test PRIVATE PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(retarget_timestamp_test pico_retarget)
  add_test(NAME analytic_ik_service_retarget_timestamp COMMAND retarget_timestamp_test)
  set_tests_properties(analytic_ik_service_retarget_timestamp PROPERTIES
    TIMEOUT 15 ENVIRONMENT "ROS_LOCALHOST_ONLY=1")

  # Use the production action server with independent synthetic body feedback.
  # Each model incurs the node's normal 20-second hardware startup delay.
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME analytic_ik_service_pipeline_startup
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/pipeline_startup_test.py
      --source ${CMAKE_CURRENT_SOURCE_DIR}
      --executable $<TARGET_FILE:analytic_ik_service_node>
      --auto-executable $<TARGET_FILE:auto_analytic_ik_service_node>)
  set_tests_properties(analytic_ik_service_pipeline_startup PROPERTIES
    TIMEOUT 75 LABELS pytest ENVIRONMENT "PYTHONNOUSERSITE=1")
  add_test(NAME analytic_ik_service_retarget_integration
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/retarget_integration_test.py
      --source ${CMAKE_CURRENT_SOURCE_DIR}
      --executable $<TARGET_FILE:analytic_ik_service_node>
      --fixture-generator $<TARGET_FILE:retarget_test>)
  set_tests_properties(analytic_ik_service_retarget_integration PROPERTIES
    TIMEOUT 30 LABELS pytest ENVIRONMENT "PYTHONNOUSERSITE=1")
  add_test(NAME analytic_ik_service_retarget_integration_v1_0
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/retarget_integration_test.py
      --source ${CMAKE_CURRENT_SOURCE_DIR}
      --executable $<TARGET_FILE:analytic_ik_service_node>
      --fixture-generator $<TARGET_FILE:retarget_test>
      --model MZ2501_V1.0)
  set_tests_properties(analytic_ik_service_retarget_integration_v1_0 PROPERTIES
    TIMEOUT 30 LABELS pytest ENVIRONMENT "PYTHONNOUSERSITE=1")

  foreach(model MZ2501_V1.0 MZ2501_V1.2)
    string(REPLACE "." "_" test_model ${model})
    set(unchecked_test analytic_ik_service_retarget_unchecked_${test_model})
    add_test(NAME ${unchecked_test}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/retarget_integration_test.py
        --source ${CMAKE_CURRENT_SOURCE_DIR}
        --executable $<TARGET_FILE:analytic_ik_service_node>
        --fixture-generator $<TARGET_FILE:retarget_test>
        --model ${model} --no-check-timestamp)
    set_tests_properties(${unchecked_test} PROPERTIES TIMEOUT 30 LABELS pytest ENVIRONMENT "PYTHONNOUSERSITE=1")
    set(test_name analytic_ik_service_retarget_integration_chassis_waist_${test_model})
    add_test(NAME ${test_name}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/retarget_integration_test.py
        --source ${CMAKE_CURRENT_SOURCE_DIR}
        --executable $<TARGET_FILE:analytic_ik_service_node>
        --fixture-generator $<TARGET_FILE:retarget_test>
        --model ${model} --solver-mode chassis-waist)
    set_tests_properties(${test_name} PROPERTIES TIMEOUT 30 LABELS pytest ENVIRONMENT "PYTHONNOUSERSITE=1")
  endforeach()

  # V1.2 now shares the symmetric raw-URDF calibration with the independent
  # integration fixture. These checks require normal successful exit codes.

  add_executable(general_config_switch_test test/general_config_switch_test.cpp)
  target_compile_definitions(general_config_switch_test PRIVATE PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_include_directories(general_config_switch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${MORPHILOG_INCLUDE_DIR})
  target_link_libraries(general_config_switch_test yaml-cpp Eigen3::Eigen ${MORPHILOG_LIBRARY})
  add_test(NAME analytic_ik_service_general_config_switch COMMAND general_config_switch_test)
  add_executable(head_control_test test/head_control_test.cpp)
  target_include_directories(head_control_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${MORPHILOG_INCLUDE_DIR})
  target_link_libraries(head_control_test yaml-cpp Eigen3::Eigen ${MORPHILOG_LIBRARY})
  add_test(NAME analytic_ik_service_head_control COMMAND head_control_test)
  # Real normal/auto processes share their startup delay in an isolated ROS domain.
  add_test(NAME analytic_ik_service_head_follow_hand
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/head_follow_hand_test.py
      --source ${CMAKE_CURRENT_SOURCE_DIR}
      --executable $<TARGET_FILE:analytic_ik_service_node>
      --auto-executable $<TARGET_FILE:auto_analytic_ik_service_node>)
  set_tests_properties(analytic_ik_service_head_follow_hand PROPERTIES
    TIMEOUT 90 LABELS pytest ENVIRONMENT "PYTHONNOUSERSITE=1")
  add_test(
    NAME analytic_ik_service_reset_to_home
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/test/reset_to_home_test.py
      --source ${CMAKE_CURRENT_SOURCE_DIR}
      --executable $<TARGET_FILE:analytic_ik_service_node>
  )
  set_tests_properties(analytic_ik_service_reset_to_home PROPERTIES
    TIMEOUT 100 LABELS pytest
    ENVIRONMENT "AMENT_PREFIX_PATH=${CMAKE_CURRENT_BINARY_DIR}/ament_cmake_index:$ENV{AMENT_PREFIX_PATH}")

  # Parallel isolated fixtures share the node's 20-second startup wait.
  add_test(
    NAME analytic_ik_service_waist1_control
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/test/waist1_control_test.py
      --source ${CMAKE_CURRENT_SOURCE_DIR}
      --executable $<TARGET_FILE:analytic_ik_service_node>
  )
  set_tests_properties(analytic_ik_service_waist1_control PROPERTIES TIMEOUT 90 LABELS pytest)
  # Independent URDF link9 FK and ideal feedback exercise both held-arm sides.
  add_test(
    NAME analytic_ik_service_passive_waist
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/test/passive_waist_test.py
      --source ${CMAKE_CURRENT_SOURCE_DIR}
      --executable $<TARGET_FILE:analytic_ik_service_node>
  )
  # Includes independent node restarts for single/dual FK-target equivalence.
  set_tests_properties(analytic_ik_service_passive_waist PROPERTIES TIMEOUT 180 LABELS pytest)

  add_executable(cpu_affinity_test test/cpu_affinity_test.cpp)
  target_compile_features(cpu_affinity_test PRIVATE cxx_std_17)
  target_include_directories(cpu_affinity_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  target_link_libraries(cpu_affinity_test pthread)
  add_test(
    NAME analytic_ik_service_cpu_affinity
    COMMAND cpu_affinity_test
  )
  set_tests_properties(analytic_ik_service_cpu_affinity PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 10
  )

  add_executable(loop_timing_test
    test/loop_timing_test.cpp
  )
  target_include_directories(loop_timing_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  target_link_libraries(loop_timing_test
    ${MORPHILOG_LIBRARY}
  )
  add_test(
    NAME analytic_ik_service_loop_timing
    COMMAND loop_timing_test
  )

  add_executable(self_collision_check_test
    test/self_collision_check_test.cpp
    src/solver/analytic_ik/hotel/core/self_collision_check.cpp
  )
  target_include_directories(self_collision_check_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  target_link_libraries(self_collision_check_test
    yaml-cpp
    Eigen3::Eigen
    ${MORPHILOG_LIBRARY}
  )
  add_test(
    NAME analytic_ik_service_self_collision_check
    COMMAND self_collision_check_test
  )

  add_executable(chassis_collision_test test/chassis_collision_test.cpp)
  target_compile_definitions(chassis_collision_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_include_directories(chassis_collision_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(chassis_collision_test
    ik_solver_core yaml-cpp Eigen3::Eigen ${MORPHILOG_LIBRARY})
  add_test(NAME analytic_ik_service_chassis_collision
    COMMAND chassis_collision_test)

  add_executable(gripper_collision_test test/gripper_collision_test.cpp)
  target_compile_definitions(gripper_collision_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_include_directories(gripper_collision_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(gripper_collision_test
    ik_solver_core yaml-cpp Eigen3::Eigen ${MORPHILOG_LIBRARY})
  add_test(NAME analytic_ik_service_gripper_collision
    COMMAND gripper_collision_test)

  add_executable(rosbag_initial_state_test
    test/rosbag_initial_state_test.cpp
  )
  target_include_directories(rosbag_initial_state_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  ament_target_dependencies(rosbag_initial_state_test
    sensor_msgs
  )
  target_link_libraries(rosbag_initial_state_test
    Eigen3::Eigen
    ${MORPHILOG_LIBRARY}
  )
  add_test(
    NAME analytic_ik_service_rosbag_initial_state
    COMMAND rosbag_initial_state_test
  )

  add_executable(gripper_pose_window_test test/gripper_pose_window_test.cpp)
  target_include_directories(gripper_pose_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME analytic_ik_service_gripper_pose_window COMMAND gripper_pose_window_test)

  add_executable(target_pose_stream_history_test test/target_pose_stream_history_test.cpp)
  target_include_directories(target_pose_stream_history_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME analytic_ik_service_target_pose_stream_history COMMAND target_pose_stream_history_test)
  add_test(NAME analytic_ik_service_target_pose_resync
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/target_pose_resync_test.py
      --source ${CMAKE_CURRENT_SOURCE_DIR}
      --executable $<TARGET_FILE:analytic_ik_service_node>)
  set_tests_properties(analytic_ik_service_target_pose_resync PROPERTIES
    TIMEOUT 90 LABELS pytest ENVIRONMENT "PYTHONNOUSERSITE=1")

  add_executable(ros_wrapper_gripper_test
    test/ros_wrapper_gripper_test.cpp
  )
  target_compile_definitions(ros_wrapper_gripper_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_include_directories(ros_wrapper_gripper_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIRS}
  )
  target_link_libraries(ros_wrapper_gripper_test
    ik_analytic_transport
    ik_solver_core
    yaml-cpp
    Eigen3::Eigen
    ${MORPHILOG_LIBRARY}
  )
  ament_target_dependencies(ros_wrapper_gripper_test
    rclcpp
    std_msgs
    sensor_msgs
    trajectory_msgs
    geometry_msgs
    tf2
    tf2_ros
  )
  add_test(
    NAME analytic_ik_service_ros_wrapper_gripper
    COMMAND ros_wrapper_gripper_test
  )

  add_executable(kinematic_forward_consistency_test
    test/kinematic_forward_consistency_test.cpp
    src/common/robot_model/transform_utils.cpp
  )
  target_compile_definitions(kinematic_forward_consistency_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_include_directories(kinematic_forward_consistency_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIRS}
  )
  target_link_libraries(kinematic_forward_consistency_test
    ik_solver_core
    yaml-cpp
    Eigen3::Eigen
    ${MORPHILOG_LIBRARY}
  )
  add_test(
    NAME analytic_ik_service_kinematic_forward_consistency
    COMMAND kinematic_forward_consistency_test
  )

  foreach(ik_regression approximate_branch_selection arm_command_continuity
      passive_arm_continuity arm_distance_preference analytic_fallback)
    add_executable(${ik_regression}_test test/${ik_regression}_test.cpp)
    target_compile_definitions(${ik_regression}_test PRIVATE
      PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_include_directories(${ik_regression}_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIRS})
    target_link_libraries(${ik_regression}_test
      ik_solver_core yaml-cpp Eigen3::Eigen ${MORPHILOG_LIBRARY})
    add_test(NAME analytic_ik_service_${ik_regression}
      COMMAND ${ik_regression}_test)
  endforeach()

  add_executable(mz2603_urdf_consistency_test
    test/mz2603_urdf_consistency_test.cpp
  )
  target_compile_definitions(mz2603_urdf_consistency_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_link_libraries(mz2603_urdf_consistency_test
    ik_solver_core
    yaml-cpp
    Eigen3::Eigen
    ${MORPHILOG_LIBRARY}
  )
  add_test(
    NAME analytic_ik_service_mz2603_urdf_consistency
    COMMAND mz2603_urdf_consistency_test
  )
  add_test(
    NAME analytic_ik_service_mz2501_v1_2_urdf_consistency
    COMMAND mz2603_urdf_consistency_test --mz2501-v1.2
  )

  add_executable(passive_waist_smoothing_replay test/passive_waist_smoothing_replay.cpp)
  target_link_libraries(passive_waist_smoothing_replay
    ik_solver_core yaml-cpp Eigen3::Eigen ${MORPHILOG_LIBRARY})

  add_executable(passive_joint_smoothing_test test/passive_joint_smoothing_test.cpp)
  target_compile_definitions(passive_joint_smoothing_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(passive_joint_smoothing_test
    ik_solver_core yaml-cpp Eigen3::Eigen ${MORPHILOG_LIBRARY})
  add_test(NAME analytic_ik_service_passive_joint_smoothing COMMAND passive_joint_smoothing_test)

  add_executable(waist_ik_sampling_test
    test/waist_ik_sampling_test.cpp
  )
  target_compile_definitions(waist_ik_sampling_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_include_directories(waist_ik_sampling_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIRS}
  )
  target_link_libraries(waist_ik_sampling_test
    ik_solver_core
    yaml-cpp
    Eigen3::Eigen
    ${MORPHILOG_LIBRARY}
  )
  add_test(
    NAME analytic_ik_service_waist_ik_sampling
    COMMAND waist_ik_sampling_test
  )
  add_test(
    NAME analytic_ik_service_attraction_command_space
    COMMAND waist_ik_sampling_test --attraction-command-space
  )
  add_test(
    NAME analytic_ik_service_waist_command_limits
    COMMAND waist_ik_sampling_test --waist-command-limits
  )

  add_executable(chassis_waist_sampling_test
    test/chassis_waist_sampling_test.cpp
  )
  target_compile_definitions(chassis_waist_sampling_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_include_directories(chassis_waist_sampling_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIRS}
  )
  target_link_libraries(chassis_waist_sampling_test
    ik_solver_core
    yaml-cpp
    Eigen3::Eigen
    ${MORPHILOG_LIBRARY}
  )
  add_test(
    NAME analytic_ik_service_chassis_waist_sampling
    COMMAND chassis_waist_sampling_test
  )
  add_test(NAME analytic_ik_service_target_pose_guard_node
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/target_pose_guard_node_test.py
      --executable $<TARGET_FILE:analytic_ik_service_node>
      --auto-executable $<TARGET_FILE:auto_analytic_ik_service_node>
      --source ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(analytic_ik_service_target_pose_guard_node PROPERTIES TIMEOUT 100 LABELS pytest)

  add_executable(target_pose_guard_test test/target_pose_guard_test.cpp)
  target_compile_definitions(target_pose_guard_test PRIVATE PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(target_pose_guard_test ik_preprocess_analytic)
  add_test(NAME analytic_ik_service_target_pose_guard COMMAND target_pose_guard_test)
  set_tests_properties(analytic_ik_service_target_pose_guard PROPERTIES TIMEOUT 30)

  add_executable(preprocess_pipeline_test test/preprocess_pipeline_test.cpp)
  target_link_libraries(preprocess_pipeline_test ik_preprocess_skeleton ik_preprocess_wbc)
  ament_target_dependencies(preprocess_pipeline_test rclcpp)
  add_test(NAME analytic_ik_service_preprocess_pipeline COMMAND preprocess_pipeline_test)
  set_tests_properties(analytic_ik_service_preprocess_pipeline PROPERTIES TIMEOUT 30)

  add_executable(realtime_reference_test
    test/realtime_reference_test.cpp src/transport/ros/environment/realtime_reference.cpp
    src/preprocess/adapters/realtime_reference.cpp)
  target_include_directories(realtime_reference_test PRIVATE include)
  target_link_libraries(realtime_reference_test Eigen3::Eigen)
  ament_target_dependencies(realtime_reference_test rclcpp sensor_msgs)
  add_test(NAME realtime_reference_test COMMAND realtime_reference_test)

  add_executable(environment_map_test test/environment_map_test.cpp)
  target_link_libraries(environment_map_test whole_body_mode)
  add_test(NAME environment_map_test COMMAND environment_map_test)
  set_tests_properties(environment_map_test PROPERTIES TIMEOUT 10)

  add_executable(analytic_node_event_test test/analytic_node_event_test.cpp)
  add_dependencies(analytic_node_event_test analytic_ik_service_node)
  target_link_libraries(analytic_node_event_test yaml-cpp Eigen3::Eigen)
  ament_target_dependencies(analytic_node_event_test rclcpp sensor_msgs geometry_msgs trajectory_msgs)
  add_test(NAME analytic_node_event_test COMMAND analytic_node_event_test
    $<TARGET_FILE:analytic_ik_service_node> ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(analytic_node_event_test PROPERTIES TIMEOUT 75)
  add_test(NAME express_node_event_test COMMAND analytic_node_event_test
    $<TARGET_FILE:analytic_ik_service_node> ${CMAKE_CURRENT_SOURCE_DIR} express)
  set_tests_properties(express_node_event_test PROPERTIES TIMEOUT 75)


  add_executable(wbc_config_validation_test test/wbc_config_validation_test.cpp)
  target_compile_definitions(wbc_config_validation_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(wbc_config_validation_test whole_body_mode)
  ament_target_dependencies(wbc_config_validation_test rclcpp)
  add_test(NAME wbc_config_validation_test COMMAND wbc_config_validation_test)
  set_tests_properties(wbc_config_validation_test PROPERTIES TIMEOUT 60)

  add_executable(wbc_runtime_additional_test test/wbc_runtime_additional_test.cpp)
  target_compile_definitions(wbc_runtime_additional_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(wbc_runtime_additional_test whole_body_mode)
  ament_target_dependencies(wbc_runtime_additional_test rclcpp geometry_msgs sensor_msgs trajectory_msgs tf2_ros)
  add_test(NAME wbc_runtime_additional_test COMMAND wbc_runtime_additional_test)
  set_tests_properties(wbc_runtime_additional_test PROPERTIES TIMEOUT 30)

  add_executable(analytic_reset_action_test test/analytic_reset_action_test.cpp)
  add_dependencies(analytic_reset_action_test analytic_ik_service_node)
  target_link_libraries(analytic_reset_action_test yaml-cpp)
  ament_target_dependencies(analytic_reset_action_test rclcpp rclcpp_action sensor_msgs morphi_msgs)
  add_test(NAME analytic_reset_action_test COMMAND analytic_reset_action_test
    $<TARGET_FILE:analytic_ik_service_node> ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(analytic_reset_action_test PROPERTIES TIMEOUT 75)

  add_executable(analytic_passive_node_test test/analytic_passive_node_test.cpp)
  add_dependencies(analytic_passive_node_test analytic_ik_service_node)
  target_link_libraries(analytic_passive_node_test Eigen3::Eigen yaml-cpp)
  ament_target_dependencies(analytic_passive_node_test rclcpp sensor_msgs geometry_msgs)
  add_test(NAME analytic_passive_node_test COMMAND analytic_passive_node_test
    $<TARGET_FILE:analytic_ik_service_node> ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(analytic_passive_node_test PROPERTIES TIMEOUT 75)

  add_executable(wbc_joint_runtime_test test/wbc_joint_runtime_test.cpp)
  target_compile_definitions(wbc_joint_runtime_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(wbc_joint_runtime_test whole_body_mode tinyxml2::tinyxml2)
  ament_target_dependencies(wbc_joint_runtime_test rclcpp geometry_msgs sensor_msgs std_msgs trajectory_msgs tf2_ros)
  add_test(NAME analytic_ik_service_wbc_joint_runtime COMMAND wbc_joint_runtime_test)
  set_tests_properties(analytic_ik_service_wbc_joint_runtime PROPERTIES
    TIMEOUT 90 ENVIRONMENT "ROS_LOCALHOST_ONLY=1;ROS_DOMAIN_ID=193")

  add_executable(wbc_joint_compatibility_test test/wbc_joint_compatibility_test.cpp)
  target_compile_definitions(wbc_joint_compatibility_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(wbc_joint_compatibility_test embodied_robot_model_core)
  add_test(NAME analytic_ik_service_wbc_joint_compatibility
    COMMAND wbc_joint_compatibility_test)
  set_tests_properties(analytic_ik_service_wbc_joint_compatibility PROPERTIES TIMEOUT 60)

  # Whole-body IK command limits: iteration_step_scale and the integration step
  # (request.time_step) that FindBlockedJoints and ClampCommandToJointLimits read.
  # Deliberately does NOT link ${MORPHILOG_LIBRARY}: the test never includes
  # log_manager.h, and morphilog's init_for_node silently fails in a bare test
  # process (see the stderr rationale at the top of the test).
  add_executable(wbc_iteration_timebase_test
    test/wbc_iteration_timebase_test.cpp
  )
  target_compile_definitions(wbc_iteration_timebase_test PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_link_libraries(wbc_iteration_timebase_test
    embodied_robot_model_core
    yaml-cpp
    Eigen3::Eigen
  )
  add_test(NAME analytic_ik_service_wbc_iteration_timebase
    COMMAND wbc_iteration_timebase_test)
  add_test(NAME analytic_ik_service_wbc_iteration_timebase_alpha
    COMMAND wbc_iteration_timebase_test --alpha)
  add_test(NAME analytic_ik_service_wbc_timebase_publish_step
    COMMAND wbc_iteration_timebase_test --publish-step)
  # Uses the in-repository URDF fixture; missing inputs fail the test.
  set_tests_properties(
    analytic_ik_service_wbc_iteration_timebase
    analytic_ik_service_wbc_iteration_timebase_alpha
    analytic_ik_service_wbc_timebase_publish_step
    PROPERTIES TIMEOUT 120
  )
endif()

# Local RViz adapter uses the same FIFO and Solver boundary as production.
add_executable(rviz_solver_bridge tools/rviz_interact/solver_bridge.cpp)
target_link_libraries(rviz_solver_bridge PRIVATE ik_preprocess_analytic)
set(IK_RVIZ_DESCRIPTION_SOURCE "" CACHE PATH "Optional mq02_urdf source for RViz passive waist display")
if(IK_RVIZ_DESCRIPTION_SOURCE)
  add_executable(rviz_waist_bridge tools/rviz_interact/waist_bridge.cpp
    ${IK_RVIZ_DESCRIPTION_SOURCE}/src/parallel_waist_kinematics.cpp)
  target_include_directories(rviz_waist_bridge PRIVATE ${IK_RVIZ_DESCRIPTION_SOURCE}/src)
  target_link_libraries(rviz_waist_bridge yaml-cpp)
  ament_target_dependencies(rviz_waist_bridge urdf tf2)
endif()

ament_export_dependencies(rosidl_default_runtime)
ament_package()
