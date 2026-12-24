# Source the A2/P2 environment, then restore the caller's working directory.
export MV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace_cwd=$PWD
source "${MZ2603_A2_ENV:-/data/mz2603_a2_p2_ON5V1Mqi/env.sh}"
cd "$workspace_cwd"
export MZ="$Z/assets/P2" IK="$Z/assets/P2/analytic_ik_service_node.yaml"
export EC="$Z/runtime/controller-ik-source/mq02_kinematics/src/solver/analytic_ik/express/core"
export JSROOT="${JSROOT:-$MV/node_modules}"
export LD_LIBRARY_PATH="$Z/native:$HOME/miniconda3/lib:/opt/openrobots/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$MV/work"

engine_build() {
  local flags="$Z/native/CMakeFiles/mz2603_express_core.dir/flags.make"
  local includes
  read -r -a includes <<< "$(sed -n 's/^CXX_INCLUDES = //p' "$flags")"
  g++ -std=c++17 -O3 -DNDEBUG -fopenmp "${includes[@]}" -I"$EC" \
    "$MV/src/$1.cpp" -L"$Z/native" -L"$HOME/miniconda3/lib" \
    -Wl,-rpath,"$Z/native" -Wl,-rpath,"$HOME/miniconda3/lib" \
    -lmz2603_distillation_native -lyaml-cpp -o "$MV/work/$1"
}
