#!/usr/bin/env bash
set -eu
mj="$(uv run --offline --no-sync --with rosbags python -c 'import mujoco, pathlib; print(pathlib.Path(mujoco.__file__).parent)')"
mkdir -p "$TT/build"
g++ -O3 -ffp-contract=off -std=c++17 -shared -fopenmp -fPIC -I"$mj/include" "$XT/frames.cpp" "$mj"/libmujoco.so.* -Wl,-rpath,"$mj" -o "$TT/build/frames.so"
