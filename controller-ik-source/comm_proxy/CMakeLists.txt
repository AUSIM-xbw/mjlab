cmake_minimum_required(VERSION 3.16)
project(comm_proxy)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ==================== 编译器配置 ====================
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ==================== 依赖包检查 ====================
# ROS2 基础包
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(rclpy REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(morphi_msgs REQUIRED)

# ROS2 消息类型
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

# YAML 依赖
find_package(yaml-cpp REQUIRED)
find_package(tinyxml2_vendor REQUIRED)
find_package(TinyXML2 REQUIRED)
find_package(Eigen3 REQUIRED)

# The in-process solver is part of comm_proxy and is always built from this
# repository, so deployment does not depend on another ROS package.
add_subdirectory(
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/parallel_joint_kinematics"
  "${CMAKE_CURRENT_BINARY_DIR}/parallel_joint_kinematics")

if(NOT PARALLEL_JOINT_SOURCES OR NOT PARALLEL_JOINT_INCLUDE_DIR)
  message(FATAL_ERROR "bundled parallel_joint_kinematics sources are unavailable")
endif()

find_path(MORPHILOG_INCLUDE_DIR morphilog.h
  PATHS /usr/local/include /opt/local/include
)
find_library(MORPHILOG_LIBRARY morphilog
  PATHS /usr/local/lib /opt/local/lib
)

if(MORPHILOG_INCLUDE_DIR AND MORPHILOG_LIBRARY)
  set(MORPHILOG_FOUND TRUE)
else()
  message(FATAL_ERROR "morphilog not found. Please build/install logger first.")
endif()

include_directories(
  include
  ${PARALLEL_JOINT_INCLUDE_DIR}
  ${YAML_CPP_INCLUDE_DIRS}
  ${CMAKE_CURRENT_SOURCE_DIR}/../logger/include
  ${MORPHILOG_INCLUDE_DIR}
)

# ==================== 公共包含与链接 ====================
set(COMMON_INCLUDE_DIRS
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  ${MORPHILOG_INCLUDE_DIR}
  $<INSTALL_INTERFACE:include>
)

set(COMMON_LINK_LIBS
  yaml-cpp
  tinyxml2::tinyxml2
  ${MORPHILOG_LIBRARY}
  pthread
)

# ==================== SPI 通信代理节点 ====================
set(SPI_SOURCES
  src/app/comm_proxy_node.cpp
  src/app/motor_operation_action.cpp
  src/app/comm_proxy_runtime.cpp
  src/data/command_cache.cpp
  src/data/motor_operation.cpp
  src/data/motor_topology.cpp
  src/data/motor_cache.cpp
  src/data/unified_motor_state.cpp
  src/data/velocity_position_servo.cpp
  src/data/common_utils.cpp
  src/data/config_loader.cpp
  src/data/urdf_joint_limits.cpp
  src/kinematics/parallel_mechanism_adapter.cpp
  src/adapter/parallel_mechanism_control_adapter.cpp
  src/kinematics/parallel_waist_command_tracker.cpp
  ${PARALLEL_JOINT_SOURCES}
  src/physical/spi_bus.cpp
  src/physical/damiao_mode_config.cpp
  src/physical/spi_exchange_loop.cpp
  src/physical/spi_feedback_processor.cpp
  src/physical/spi_frame_builder.cpp
)

add_executable(comm_proxy_node
  src/comm_proxy_main.cpp
  ${SPI_SOURCES}
)
set_target_properties(comm_proxy_node PROPERTIES OUTPUT_NAME comm_proxy)
target_include_directories(comm_proxy_node PUBLIC ${COMMON_INCLUDE_DIRS})
ament_target_dependencies(comm_proxy_node rclcpp rclcpp_action std_msgs sensor_msgs ament_index_cpp morphi_msgs)
target_link_libraries(comm_proxy_node ${COMMON_LINK_LIBS} Eigen3::Eigen)

if(BUILD_TESTING)
  enable_testing()
  find_package(ament_cmake_gtest REQUIRED)
  add_library(comm_proxy_ut_core STATIC ${SPI_SOURCES})
  target_include_directories(comm_proxy_ut_core PUBLIC ${COMMON_INCLUDE_DIRS})
  ament_target_dependencies(comm_proxy_ut_core rclcpp rclcpp_action std_msgs sensor_msgs ament_index_cpp morphi_msgs)
  target_link_libraries(comm_proxy_ut_core ${COMMON_LINK_LIBS} Eigen3::Eigen)
  add_executable(collection_command_test tests/collection_command_test.cpp)
  target_link_libraries(collection_command_test comm_proxy_ut_core)
  add_test(NAME collection_command_test COMMAND collection_command_test
    "${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2603_V1.0/comm_proxy_config.yaml")
  ament_add_gtest(comm_data_contract_test tests/comm_data_contract_test.cpp
    tests/motor_config_boundary_test.cpp tests/spi_script_syscalls.cpp)
  target_include_directories(comm_data_contract_test PRIVATE tests)
  target_compile_definitions(comm_data_contract_test PRIVATE
    COMM_UT_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2603_V1.0/comm_proxy_config.yaml")
  target_link_libraries(comm_data_contract_test comm_proxy_ut_core)
  target_link_options(comm_data_contract_test PRIVATE "-Wl,--wrap=ioctl" "-Wl,--wrap=open" "-Wl,--wrap=open64")
  ament_add_gtest_executable(comm_runtime_contract_test tests/comm_runtime_contract_test.cpp tests/spi_script_syscalls.cpp)
  target_include_directories(comm_runtime_contract_test PRIVATE tests)
  target_compile_definitions(comm_runtime_contract_test PRIVATE
    COMM_UT_URDF="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mz2501_joint_limits.urdf"
    COMM_UT_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2501_V1.1/comm_proxy_config.yaml"
    COMM_UT_PARALLEL_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2603_V1.0/comm_proxy_config.yaml")
  target_link_libraries(comm_runtime_contract_test comm_proxy_ut_core ${CMAKE_DL_LIBS})
  target_link_options(comm_runtime_contract_test PRIVATE "-Wl,--wrap=ioctl" "-Wl,--wrap=open" "-Wl,--wrap=open64")
  include(GoogleTest)
  gtest_discover_tests(comm_runtime_contract_test TEST_PREFIX "comm_runtime."
    XML_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/test_results/comm_proxy"
    PROPERTIES TIMEOUT 60 LABELS gtest)
  set(FIXED_HEIGHT_TEST_SOURCES ${SPI_SOURCES})
  list(REMOVE_ITEM FIXED_HEIGHT_TEST_SOURCES
    src/app/comm_proxy_runtime.cpp src/physical/spi_bus.cpp)
  add_executable(fixed_height_test tests/fixed_height_test.cpp ${FIXED_HEIGHT_TEST_SOURCES})
  target_include_directories(fixed_height_test PRIVATE ${COMMON_INCLUDE_DIRS})
  ament_target_dependencies(fixed_height_test rclcpp rclcpp_action std_msgs sensor_msgs ament_index_cpp morphi_msgs)
  target_link_libraries(fixed_height_test ${COMMON_LINK_LIBS} Eigen3::Eigen)
  add_test(NAME fixed_height_command_test COMMAND fixed_height_test
    "${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2501_V1.2/comm_proxy_config.yaml" command)
  foreach(scenario feedback feedback_offline feedback_disabled feedback_disabled_offline)
    add_test(NAME fixed_height_${scenario}_test COMMAND fixed_height_test
      "${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2501_V1.2/comm_proxy_config.yaml" ${scenario})
    set_tests_properties(fixed_height_${scenario}_test PROPERTIES
      ENVIRONMENT "ROS_DOMAIN_ID=193;ROS_LOCALHOST_ONLY=1" RUN_SERIAL TRUE TIMEOUT 15)
  endforeach()
  # Config-driven structural test: enumerates comm_proxy.parallel_mechanisms
  # and checks the cmd/state path of every configured mechanism in every
  # supported control mode.
  add_executable(parallel_mechanism_test
    tests/parallel_mechanism_test.cpp
    src/data/config_loader.cpp
    src/data/common_utils.cpp
    src/data/motor_cache.cpp
    src/data/motor_topology.cpp
    src/data/unified_motor_state.cpp
    src/kinematics/parallel_mechanism_adapter.cpp
    src/adapter/parallel_mechanism_control_adapter.cpp
    src/kinematics/parallel_waist_command_tracker.cpp
    ${PARALLEL_JOINT_SOURCES}
  )
  target_include_directories(parallel_mechanism_test PRIVATE ${COMMON_INCLUDE_DIRS})
  target_link_libraries(parallel_mechanism_test ${COMMON_LINK_LIBS} Eigen3::Eigen)
  add_test(
    NAME parallel_mechanism_test
    COMMAND parallel_mechanism_test
      "${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2603_V1.0/comm_proxy_config.yaml"
  )

  add_executable(parallel_waist_command_tracker_test
    tests/parallel_waist_command_tracker_test.cpp
    src/kinematics/parallel_waist_command_tracker.cpp
  )
  target_include_directories(parallel_waist_command_tracker_test PRIVATE ${COMMON_INCLUDE_DIRS})
  add_test(
    NAME parallel_waist_command_tracker_test
    COMMAND parallel_waist_command_tracker_test
  )

  add_executable(parallel_mit_control_test
    tests/parallel_mit_control_test.cpp
  )
  target_link_libraries(parallel_mit_control_test comm_proxy_ut_core)
  add_test(NAME parallel_mit_control_test COMMAND parallel_mit_control_test
    "${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2603_V1.0/comm_proxy_config.yaml")

  add_executable(velocity_position_servo_test
    tests/velocity_position_servo_test.cpp
    src/data/velocity_position_servo.cpp
  )
  target_include_directories(velocity_position_servo_test PRIVATE ${COMMON_INCLUDE_DIRS})
  add_test(
    NAME velocity_position_servo_test
    COMMAND velocity_position_servo_test
  )

  add_executable(parallel_waist_safety_test
    tests/parallel_waist_safety_test.cpp
    src/data/config_loader.cpp
    src/data/command_cache.cpp
    src/data/motor_operation.cpp
    src/data/motor_cache.cpp
    src/data/motor_topology.cpp
    src/data/unified_motor_state.cpp
    src/data/velocity_position_servo.cpp
    src/data/common_utils.cpp
    src/kinematics/parallel_mechanism_adapter.cpp
    src/adapter/parallel_mechanism_control_adapter.cpp
    src/kinematics/parallel_waist_command_tracker.cpp
    src/physical/spi_frame_builder.cpp
    ${PARALLEL_JOINT_SOURCES}
  )
  target_include_directories(parallel_waist_safety_test PRIVATE ${COMMON_INCLUDE_DIRS})
  target_link_libraries(parallel_waist_safety_test ${COMMON_LINK_LIBS} Eigen3::Eigen)
  add_test(
    NAME parallel_waist_safety_test
    COMMAND parallel_waist_safety_test
      "${CMAKE_CURRENT_SOURCE_DIR}/config/MZ2603_V1.0/comm_proxy_config.yaml"
  )


endif()


# ==================== 安装目标配置 ====================

# 安装可执行文件
install(TARGETS
  comm_proxy_node
  DESTINATION lib/${PROJECT_NAME}
)

# ==================== 安装资源文件 ====================

# 安装启动脚本
install(DIRECTORY scripts/launch/
  DESTINATION share/${PROJECT_NAME}/launch
  FILES_MATCHING PATTERN "*.launch.py"
)

# 安装配置文件
install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
  FILES_MATCHING PATTERN "*.yaml"
)

# ==================== Python 节点配置 ====================

# 安装 Python 包
ament_python_install_package(scripts
  PACKAGE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/scripts
)

# 安装 Python 脚本
install(PROGRAMS
  scripts/move_to_pose.py
  scripts/bag_replay.py
  scripts/keyboard_vel_cmd.py
  scripts/rc_vel_cmd.py
  scripts/chassis_vel_cmd.py
  scripts/waist_body_cmd_test.py
  scripts/spi_query_logger.py
  scripts/plot_spi_query_log.py
  DESTINATION lib/${PROJECT_NAME}
)

# ==================== 包导出 ====================
ament_package()
