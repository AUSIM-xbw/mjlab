#!/usr/bin/env bash
set -e
source /opt/ros/humble/setup.bash
export PYTHONNOUSERSITE=1
repo_dir=$(cd -- "$(dirname -- "$0")/../.." && pwd)
build_dir=${IK_RVIZ_BUILD_DIR:-/tmp/mq02-solver-boundary-build}
description_dir=${IK_RVIZ_DESCRIPTION_DIR:-/tmp/ik-mz2603-express-description}
exec /usr/bin/python3 "$repo_dir/tools/rviz_interact/run.py" \
  --config "$repo_dir/config/MZ2603_V1.1/analytic_ik_service_node.yaml" \
  --urdf "$description_dir/urdf/MZ2603_V1.1/robot_description.urdf" \
  --description-root "$description_dir" \
  --binary "$build_dir/rviz_solver_bridge" \
  --waist-binary "$build_dir/rviz_waist_bridge" "$@"
