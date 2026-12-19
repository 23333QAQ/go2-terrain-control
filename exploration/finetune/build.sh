#!/bin/bash
set -eu
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -fopenmp -fPIC -shared -I"$MJ/include" sim.cpp "$MJ/libmujoco.so.4.2.0" -Wl,-rpath,"$MJ" -o "${1:-$R/sim.so}"
