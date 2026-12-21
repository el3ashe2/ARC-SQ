#!/usr/bin/env bash
# Build the optional ARC-SQ v5 C++ CPU kernels (scalar / AVX2 / AVX-512 variants).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p csrc/build
CXX=${CXX:-g++}
COMMON="-O3 -fopenmp -shared -fPIC -std=c++17 -fno-math-errno"
$CXX $COMMON csrc/arc_cpu.cpp -o csrc/build/arc_cpu_scalar.so
if echo "x" | $CXX -mavx2 -mfma -x c++ - -o /dev/null >/dev/null 2>&1 <<'EOF'
int main(){return 0;}
EOF
then
  $CXX $COMMON -mavx2 -mfma -DARC_CPU_AVX2 csrc/arc_cpu.cpp -o csrc/build/arc_cpu_avx2.so
fi
if echo "x" | $CXX -mavx512f -mavx512vl -mavx512dq -mavx2 -mfma -x c++ - -o /dev/null >/dev/null 2>&1 <<'EOF'
int main(){return 0;}
EOF
then
  $CXX $COMMON -mavx512f -mavx512vl -mavx512dq -mavx2 -mfma -DARC_CPU_AVX2 csrc/arc_cpu.cpp -o csrc/build/arc_cpu_avx512.so
fi
ls -la csrc/build/
