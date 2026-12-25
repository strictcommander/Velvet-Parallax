#!/usr/bin/env bash
# 从项目根目录编译 v8.4 的 CPU 缩图程序，显式指定服务器的 AVX2 指令集。
set -euo pipefail
test -f flightlab/src/area.cpp
grep -q -w avx2 /proc/cpuinfo
mkdir -p flightlab/tmp flightlab/work/native
test ! -e flightlab/work/native/area.so
export TMPDIR="$PWD/flightlab/tmp"
g++ -O3 -std=c++17 -mavx2 -shared -fPIC flightlab/src/area.cpp -o flightlab/work/native/area.so
