#!/usr/bin/env bash
set -e
source /opt/ros/humble/setup.bash
export PYTHONNOUSERSITE=1
repo_dir=$(cd -- "$(dirname -- "$0")/../.." && pwd)
build_dir=${IK_RVIZ_BUILD_DIR:-/tmp/mq02-solver-boundary-build}
description_dir=${IK_RVIZ_DESCRIPTION_DIR:-/home/robot/Documents/WorkSpace_moqi/ros2_ws_whole_body/src/mq02_urdf}
exec /usr/bin/python3 "$repo_dir/tools/rviz_interact/run.py" \
  --model MZ2501_V1.2 \
  --config "$repo_dir/config/MZ2501_V1.2/analytic_ik_service_node.yaml" \
  --urdf "$description_dir/urdf/MZ2501_V1.2/robot_description.urdf" \
  --description-root "$description_dir" \
  --binary "$build_dir/rviz_solver_bridge" "$@"
