# Stage 8 core coverage summary

Date: 2026-09-20 (Asia/Shanghai)

## Method

- Independent build directory:
  `/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase7_coverage/build/mpc_controller`
- CMake options: `BUILD_TESTING=ON`, `ENABLE_COVERAGE=ON`.
- Compiler: GCC/G++ 13.3.0, Debug, `--coverage -fprofile-arcs -ftest-coverage`.
- Test result: 26/26 CTest targets passed in 7.14 seconds.
- `lcov` and `gcovr` are not installed, so the report was extracted directly
  from GCC 13.3.0 `gcov -b -c` output. Generated `.gcda`, `.gcno` and `.gcov`
  files remain outside the source tree.

## Force migration scope

| Production source | Lines | Branches executed | Branches taken at least once |
|---|---:|---:|---:|
| `src/force_control/config.cpp` | 78.46% of 311 | 78.65% of 684 | 41.96% of 684 |
| `src/force_control/trajectory_processor.cpp` | 77.36% of 2416 | 77.46% of 2342 | 47.57% of 2342 |
| `src/force_control/forcectrl_processor.cpp` | 64.25% of 621 | 62.79% of 946 | 35.84% of 946 |
| `src/viservo_chain.cpp` in the Force integration target | 40.42% of 428 | 17.96% of 1626 | 9.41% of 1626 |

The migration plan defines no numeric coverage threshold. These values therefore
close the requirement to measure and archive core coverage; they do not imply a
coverage-policy pass beyond the associated 26-target regression being green.
