#!/usr/bin/env bash
set -euo pipefail
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install cmake ninja scikit-build-core
python -m pip install --only-binary=:all: 'numpy<3'
AVX=OFF; AVX2=OFF; FMA=OFF; F16C=OFF
if [[ -r /proc/cpuinfo ]]; then
  grep -qw avx /proc/cpuinfo && AVX=ON || true
  grep -qw avx2 /proc/cpuinfo && AVX2=ON || true
  grep -qw fma /proc/cpuinfo && FMA=ON || true
  grep -qw f16c /proc/cpuinfo && F16C=ON || true
fi
export CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=$AVX -DGGML_AVX2=$AVX2 -DGGML_AVX512=OFF -DGGML_FMA=$FMA -DGGML_F16C=$F16C -DGGML_OPENMP=ON"
export FORCE_CMAKE=1
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
python -m pip install --no-build-isolation --no-deps --no-binary=:all: --no-cache-dir llama-cpp-python==0.3.38
python -m pip install -e . --no-deps
