# The BSP supplies a patched static SDK, separate from public FP64 OSQP.
# Never search the generic OSQP prefix or fetch/build dependencies here.
set(FORCE_QP_SDK_ROOT "${CMAKE_SYSROOT}/usr/local/force-qp-fp32" CACHE PATH
  "BSP FP32/index64 OSQP SDK with NEON workspace hooks v1")
set(_sdk_id "osqp-1.0.0-qdldl-0.1.8-fp32-i64-neon-hooks-v1")
foreach(_file lib/libosqpstatic.a include/osqp/osqp.h
    include/osqp/osqp_configure.h include/private/types.h
    include/private/qdldl_interface.h include/private/qdldl_types.h
    include/private/block_neon.h sdk-id.txt
    licenses/OSQP_LICENSE licenses/QDLDL_LICENSE licenses/OSQP_NOTICE licenses/AMD_LICENSE)
  if(NOT EXISTS "${FORCE_QP_SDK_ROOT}/${_file}")
    message(FATAL_ERROR "Missing BSP force QP SDK file: ${FORCE_QP_SDK_ROOT}/${_file}. See DEPLOY_RK3588.md; use FORCE_QP_FP32_NEON=OFF for FP64.")
  endif()
endforeach()
file(READ "${FORCE_QP_SDK_ROOT}/sdk-id.txt" _sdk_actual)
string(STRIP "${_sdk_actual}" _sdk_actual)
if(NOT _sdk_actual STREQUAL _sdk_id)
  message(FATAL_ERROR "Incompatible force QP SDK: ${_sdk_actual}; required ${_sdk_id}")
endif()
file(SHA256 "${FORCE_QP_SDK_ROOT}/include/private/block_neon.h" _sdk_hook_hash)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/block_neon.h" _controller_hook_hash)
if(NOT _sdk_hook_hash STREQUAL _controller_hook_hash)
  message(FATAL_ERROR "BSP/controller NEON hook header mismatch; rebuild BSP SDK for this hook ABI")
endif()
add_library(force_qp_osqp_sdk STATIC IMPORTED)
set_target_properties(force_qp_osqp_sdk PROPERTIES
  IMPORTED_LOCATION "${FORCE_QP_SDK_ROOT}/lib/libosqpstatic.a"
  INTERFACE_INCLUDE_DIRECTORIES "${FORCE_QP_SDK_ROOT}/include/osqp;${FORCE_QP_SDK_ROOT}/include/private")
add_library(force_acceleration_fp32 SHARED
  ../acceleration_mpc.cpp block_neon.cpp backend_info.cpp)
target_compile_features(force_acceleration_fp32 PRIVATE cxx_std_17)
target_compile_definitions(force_acceleration_fp32 PRIVATE FORCE_QP_FP32_NEON=1)
target_compile_options(force_acceleration_fp32 PRIVATE -O3)
set_source_files_properties(block_neon.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(force_acceleration_fp32 PRIVATE
  ${CONTROLLER_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(force_acceleration_fp32 PRIVATE force_qp_osqp_sdk Eigen3::Eigen m)
set_target_properties(force_acceleration_fp32 PROPERTIES
  VERSION 1.0.0 SOVERSION 1
  LINK_FLAGS "-Wl,--exclude-libs,ALL -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map -Wl,-z,defs")
set_property(TARGET force_acceleration_fp32 APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/exports.map)
install(TARGETS force_acceleration_fp32 EXPORT export_mpc_controller_targets
  LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY "${FORCE_QP_SDK_ROOT}/licenses/"
  DESTINATION share/mpc_controller/licenses)
