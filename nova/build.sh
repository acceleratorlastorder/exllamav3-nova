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
    case "$target" in
        early|prefill) extra+=(--use_fast_math);;
        verify_moe)
            # Reuse the checkout's mul1, rotation and expert grouping helpers.
            # Only the headers require PyTorch. No libtorch symbols are linked.
            torch_include=$("${PYTHON:-python3}" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "include")')
            extra+=(--use_fast_math --expt-relaxed-constexpr -Iexllamav3/exllamav3_ext -I"$torch_include")
            ;;
    esac
    echo "Building $target"
    "$nvcc" "${flags[@]}" "${extra[@]}" -Xcompiler=-fPIC,-fvisibility=hidden -shared "$source" -o "$stage/$target.so"
done
mv "$stage"/*.so "$out/"
