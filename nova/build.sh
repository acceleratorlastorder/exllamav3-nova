#!/usr/bin/env bash
# Build the companion SM86 kernels. Do not modify an installed wheel.
set -euo pipefail
cd "$(dirname "$0")/.."
out=exllamav3/_nova
mkdir -p "$out"
nvcc="${NVCC:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}"
if [[ ! -x "$nvcc" ]]; then nvcc=$(command -v nvcc); fi
flags=(-std=c++17 -O3 -lineinfo -arch=sm_86 --cudart=shared)
if [[ -n "${CXX:-}" ]]; then flags+=(-ccbin "$CXX"); fi
stage=$(mktemp -d "$out/tmp.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for source in nova/kernels/*.cu; do
    target=$(basename "$source" .cu)
    extra=()
    case "$target" in early|prefill) extra+=(--use_fast_math);; esac
    echo "Building $target"
    "$nvcc" "${flags[@]}" "${extra[@]}" -Xcompiler=-fPIC,-fvisibility=hidden -shared "$source" -o "$stage/$target.so"
done
mv "$stage"/*.so "$out/"
