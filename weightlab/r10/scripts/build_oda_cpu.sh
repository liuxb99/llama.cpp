#!/bin/bash
# R10 L1 — ODA CPU build (ucrt64 gcc 16.1.0 + Ninja).
# WL9-21/G-R-2: build identity = fork git sha + build flags (recorded below).
# Usage: bash weightlab/r10/scripts/build_oda_cpu.sh [repo_dir]
#
# TOOLCHAIN NOTE (2026-12-21): ucrt64 gcc 16.1.0 exits 1 with ZERO output when the
# inherited PATH is polluted (e.g. D:\dev\msys64\mingw64\bin shadows its tools, and
# the stray bare 'C' entry in PATH). Prepending C:\msys64\ucrt64/bin + system32
# fixes it (verified: gcc -c probe -> exit 0). Hence the PATH sanitize below.
set -e
REPO="${1:-D:/AI-llama-cpp/llama-wl-r10-driver}"
BUILD="$REPO/build-r10"
RAW="${R10_RAW:-D:/AI-llama-cpp/r10-evidence-raw/l1}"
GIT="C:/Program Files/Git/cmd/git.exe"
COMMIT="$("$GIT" -C "$REPO" rev-parse HEAD)"
export PATH="/c/msys64/ucrt64/bin:/c/Windows/system32:/c/Program Files/CMake/bin:/usr/bin"
CC="C:/msys64/ucrt64/bin/gcc.exe"
FLAGS="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CPU=ON -DGGML_CPU_REPACK=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_ALL_WARNINGS=ON -DLLAMA_BUILD_APP=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DWL_DRIVER_GIT_SHA=$COMMIT"
mkdir -p "$RAW"
echo "== R10 L1 CPU configure =="
echo "commit=$COMMIT"
echo "compiler=$CC (ucrt64 gcc 16.1.0)"
echo "flags=$FLAGS"
cmake -S "$REPO" -B "$BUILD" -G Ninja $FLAGS > "$RAW/oda_cpu_configure.log" 2>&1 || { echo CONFIGURE_FAIL; tail -50 "$RAW/oda_cpu_configure.log"; exit 1; }
echo "== build =="
ninja -C "$BUILD" > "$RAW/oda_cpu_build.log" 2>&1 || { echo BUILD_FAIL; tail -50 "$RAW/oda_cpu_build.log"; exit 1; }
echo "BUILD_OK exe=$BUILD/bin/wl-driver.exe"
echo "BUILD_ID sha=$COMMIT flags=$FLAGS"