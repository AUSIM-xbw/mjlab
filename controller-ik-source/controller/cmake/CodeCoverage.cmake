# Code Coverage Configuration
# Usage: set ENABLE_COVERAGE=ON when configuring CMake
#
# This module adds coverage flags and defines a 'coverage' target
# that runs tests and generates HTML reports.

option(ENABLE_COVERAGE "Enable code coverage" OFF)

if(ENABLE_COVERAGE)
  message(STATUS "Code coverage enabled")

  # Force Debug build for accurate coverage
  set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "Build type" FORCE)

  # Add coverage flags
  set(COVERAGE_COMPILER_FLAGS "--coverage -fprofile-arcs -ftest-coverage")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${COVERAGE_COMPILER_FLAGS}")
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${COVERAGE_COMPILER_FLAGS}")
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} --coverage")

  # Find coverage tools
  find_program(LCOV_PATH lcov)
  find_program(GENHTML_PATH genhtml)
  find_program(GCOVR_PATH gcovr)

  if(LCOV_PATH AND GENHTML_PATH)
    message(STATUS "Found lcov: ${LCOV_PATH}")
    message(STATUS "Found genhtml: ${GENHTML_PATH}")
  else()
    message(WARNING "lcov or genhtml not found. Install with: sudo apt install lcov")
  endif()

  if(GCOVR_PATH)
    message(STATUS "Found gcovr: ${GCOVR_PATH}")
  else()
    message(WARNING "gcovr not found. Install with: sudo apt install gcovr")
  endif()
endif()

# Define coverage target (only available when BUILD_TESTING is ON)
function(add_coverage_target)
  if(NOT ENABLE_COVERAGE)
    return()
  endif()

  if(NOT BUILD_TESTING)
    message(WARNING "BUILD_TESTING is OFF, coverage target will not be available")
    return()
  endif()

  if(NOT LCOV_PATH OR NOT GENHTML_PATH)
    message(WARNING "lcov/genhtml not found, coverage target will not be created")
    return()
  endif()

  # Coverage target that runs tests and generates reports
  add_custom_target(coverage
    # Create coverage directory
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/coverage

    # Reset coverage counters
    COMMAND ${LCOV_PATH} --directory . --zerocounters
    COMMAND ${CMAKE_COMMAND} -E echo "Running tests..."

    # Run tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure

    # Capture coverage data
    COMMAND ${CMAKE_COMMAND} -E echo "Capturing coverage data..."
    COMMAND ${LCOV_PATH} --directory . --capture --output-file ${CMAKE_BINARY_DIR}/coverage/coverage.info

    # Filter out system headers and test files
    COMMAND ${LCOV_PATH}
      --remove ${CMAKE_BINARY_DIR}/coverage/coverage.info
      '/usr/*'
      '*/test/*'
      '*/build/*'
      '*/install/*'
      --output-file ${CMAKE_BINARY_DIR}/coverage/coverage_filtered.info

    # Generate HTML report
    COMMAND ${CMAKE_COMMAND} -E echo "Generating HTML report..."
    COMMAND ${GENHTML_PATH}
      ${CMAKE_BINARY_DIR}/coverage/coverage_filtered.info
      --output-directory ${CMAKE_BINARY_DIR}/coverage/html
      --title "${PROJECT_NAME} Coverage Report"
      --legend
      --demangle-cpp

    # Print summary
    COMMAND ${LCOV_PATH} --summary ${CMAKE_BINARY_DIR}/coverage/coverage_filtered.info
    COMMAND ${CMAKE_COMMAND} -E echo ""
    COMMAND ${CMAKE_COMMAND} -E echo "=========================================="
    COMMAND ${CMAKE_COMMAND} -E echo "Coverage report generated at:"
    COMMAND ${CMAKE_COMMAND} -E echo "${CMAKE_BINARY_DIR}/coverage/html/index.html"
    COMMAND ${CMAKE_COMMAND} -E echo "=========================================="

    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Generating code coverage report..."
  )

  # Optional: Add a target for quick text summary using gcovr
  if(GCOVR_PATH)
    add_custom_target(coverage-summary
      COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
      COMMAND ${GCOVR_PATH}
        -r ${CMAKE_SOURCE_DIR}
        --exclude='.*test.*'
        --exclude='.*build.*'
        --print-summary
        ${CMAKE_BINARY_DIR}
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
      COMMENT "Generating coverage summary (text)..."
    )
  endif()

  message(STATUS "Coverage targets added:")
  message(STATUS "  - 'coverage': Full HTML report")
  if(GCOVR_PATH)
    message(STATUS "  - 'coverage-summary': Quick text summary")
  endif()
endfunction()
