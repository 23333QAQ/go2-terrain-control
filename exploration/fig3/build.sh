#!/usr/bin/env bash
set -euo pipefail
: "${P:?Set P to the Fig.3 experiment directory}"
: "${MJ:?Set MJ to the MuJoCo package directory}"
cd "$(dirname "$0")"
mkdir -p "$P/tmp"
export TMPDIR="$P/tmp"
g++ -O3 -std=c++17 -fopenmp -fPIC -shared -I"$MJ/include" sim.cpp \
    "$MJ/libmujoco.so.4.2.0" -Wl,-rpath,"$MJ" -o "$P/sim.so.part"
mv "$P/sim.so.part" "$P/sim.so"
