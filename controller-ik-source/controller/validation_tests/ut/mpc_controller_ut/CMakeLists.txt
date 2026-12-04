cmake_minimum_required(VERSION 3.8)
project(mpc_controller_ut)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_gtest REQUIRED)
find_package(mpc_controller REQUIRED)
find_package(traj_opt REQUIRED)
find_package(Eigen3 REQUIRED)

ament_add_gtest(test_traj_anal_copy test/traj_anal_copy_test.cpp)
ament_add_gtest(test_piecewise_traj_anal
  test/piecewise_traj_anal_test.cpp
  ../../../src/rotation_reference_filter.cpp)

foreach(test_target IN ITEMS test_traj_anal_copy test_piecewise_traj_anal)
  if(TARGET ${test_target})
    target_include_directories(${test_target} PRIVATE ${EIGEN3_INCLUDE_DIRS})
    ament_target_dependencies(${test_target} mpc_controller traj_opt)
    target_link_libraries(${test_target} traj_opt::traj_opt)
  endif()
endforeach()

ament_package()
