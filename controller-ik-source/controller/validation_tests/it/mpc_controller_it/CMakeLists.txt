cmake_minimum_required(VERSION 3.8)
project(mpc_controller_it)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_gtest REQUIRED)
find_package(mpc_controller REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(morphi_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)

ament_add_gtest(test_ddr_r2_output_integration
  test/ddr_r2_output_integration_test.cpp)
ament_add_gtest(test_recorded_0915_piecewise_execution
  test/recorded_0915_piecewise_execution_test.cpp)
ament_add_gtest(test_recorded_0917_abnormal_rotation
  test/recorded_0917_abnormal_rotation_test.cpp)
ament_add_gtest(test_wb_idle_viservo_zero_transition
  test/wb_idle_viservo_zero_transition_test.cpp)

foreach(test_target IN ITEMS
    test_ddr_r2_output_integration
    test_recorded_0915_piecewise_execution
    test_recorded_0917_abnormal_rotation
    test_wb_idle_viservo_zero_transition)
  if(TARGET ${test_target})
    ament_target_dependencies(${test_target}
      mpc_controller rclcpp std_msgs nav_msgs visualization_msgs geometry_msgs
      sensor_msgs trajectory_msgs morphi_msgs tf2 tf2_geometry_msgs pcl_conversions)
    target_link_libraries(${test_target}
      mpc_controller::mpc_controller_ddr_core)
  endif()
endforeach()

if(TARGET test_wb_idle_viservo_zero_transition)
  target_link_libraries(test_wb_idle_viservo_zero_transition
    mpc_controller::mpc_controller_viservo_core)
endif()

target_compile_definitions(test_recorded_0915_piecewise_execution PRIVATE
  CONTROLLER_0915_TRAJECTORY_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/data/0915/piecewise_trajectories.csv")

target_compile_definitions(test_recorded_0917_abnormal_rotation PRIVATE
  CONTROLLER_0917_ROTATION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/data/0917/bag_steer_2_abnormal_rotation.csv")

ament_package()
