cmake_minimum_required(VERSION 3.16)

project(parallel_joint_kinematics_sources LANGUAGES CXX)

# Export source metadata to the parent comm_proxy target. No library target is
# created, so the solver is compiled directly into the final executable.
set(PARALLEL_JOINT_INCLUDE_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PARENT_SCOPE)
set(PARALLEL_JOINT_SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/src/config.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/config_loader.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solver.cpp"
  PARENT_SCOPE)
