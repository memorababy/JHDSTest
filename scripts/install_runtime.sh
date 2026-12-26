#!/usr/bin/env bash
set -euo pipefail

python -m pip install --upgrade pip

if [[ -r /proc/cpuinfo ]] && grep -qw avx2 /proc/cpuinfo; then
  export CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_AVX512=OFF -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_OPENMP=ON"
else
  export CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_OPENMP=ON"
fi

export FORCE_CMAKE=1
export CMAKE_BUILD_PARALLEL_LEVEL=4
python -m pip install -r requirements.txt
python -m pip install cmake ninja scikit-build-core
          pip install --only-binary=:all: 'numpy<3'
python -m pip install --no-build-isolation --no-deps --no-binary=:all: --no-cache-dir llama-cpp-python==0.3.38
python -m pip install -e . --no-deps
