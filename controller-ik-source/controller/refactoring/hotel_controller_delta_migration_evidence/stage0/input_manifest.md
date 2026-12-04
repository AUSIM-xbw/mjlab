# Stage 0 immutable input manifest

Date: 2026-09-20 (Asia/Shanghai)

| Role | Repository / file | Fixed identity |
|---|---|---|
| target Controller | `controller_reconstruction_0909/src/controller` | branch `0918-merged`, migration start `9bf0bf1` |
| hotel Controller oracle | `zhz_code_0613/src/controller` | `7944c67`, tree `b26900fa3f7c135246cf1926a75511a97d06029b` |
| Force/config oracle | `controller_br_feature_ut/src/controller` | `1492b8d`, tree `dcdf05b73794c6a049c92411bd2774904c50fc6e` |
| common ancestor | Controller history | `1dbf5d9` |
| target messages | `controller_reconstruction_0909/src/msgs/morphi_msgs` | `br_develop_hotel@f1e3fb72d714330a039dfa7f1997333ae31c612d` |
| message source | `NavPolyTraj.msg` | SHA-256 `9cc52aea15c128434b3e4001b009343bd01b7149c67d851dab61f87197fa8116` |
| planner producer | `zhz_code_0613/src/ddr_nav` | `8ca9449`; contract commits `76ed8b4`, `5d850c7`, `1f59f2e` |
| 0915 fixture | `test/fixtures/hotel/piecewise_trajectories_0915.csv` | 1073 lines; SHA-256 `415afbed251c86de9b8693e0db169ce67c3751287ba0d531c8e99adc7117a8e3` |
| 0917 fixture | `test/fixtures/hotel/bag_steer_2_abnormal_rotation_0917.csv` | 2 lines; SHA-256 `01915205084d86c5eb79460ff65b780841f07765d841e946de483369a4280bdc` |

The planner working-tree modifications in `jps_planner.cpp` and
`optimizer.cpp` are user-owned and excluded from the fixed producer baseline.
The user-owned untracked Controller handoff document is likewise excluded from
all migration commits.
