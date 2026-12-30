#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source nova/sm86.env
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
nvcc="${NVCC:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}"
if [[ ! -x "$nvcc" ]]; then nvcc=$(command -v nvcc); fi
flags=(-arch=sm_86 -O3 -std=c++17)
if [[ -n "${CXX:-}" ]]; then flags+=(-ccbin "$CXX"); fi
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
run_splitk_check() {
    local torch_include
    torch_include=$("$python" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "include")')
    "$nvcc" "${flags[@]}" --use_fast_math --expt-relaxed-constexpr -lineinfo \
        -Xcudafe --diag_suppress=20012 -Iexllamav3/exllamav3_ext -I"$torch_include" \
        nova/checks/splitk/check_splitk.cu -o "$scratch/splitk"
    "$scratch/splitk" "$@"
}
if [[ "${1:-}" == --splitk ]]; then
    shift
    run_splitk_check "$@"
    exit
fi
"$python" -c 'import exllamav3, pathlib; assert pathlib.Path(exllamav3.__file__).resolve().parent == pathlib.Path("exllamav3").resolve()'
"$python" nova/checks/guard_tests.py .
"$python" nova/checks/check_streamed.py
"$python" nova/checks/rows_stress.py
"$python" nova/checks/check_conv.py
"$python" nova/checks/check_residual.py --no-timing
EXL3_NOVA_VERIFY=1 "$python" nova/checks/check_verify.py
EXL3_NOVA_VERIFY=1 "$python" nova/checks/check_verify_moe.py
if [[ "${EXL3_NOVA_GDN5:-0}" == 1 ]]; then
    EXL3_NOVA_GDN5=0 "$python" nova/checks/check_gdn5.py
    "$python" nova/checks/check_gdn5.py
fi
if [[ "${EXL3_NOVA_SCAN:-0}" == 1 ]]; then
    EXL3_NOVA_SCAN=0 "$python" nova/checks/check_scan.py
    "$python" nova/checks/check_scan.py
fi
if [[ "${EXL3_NOVA_QKVZ:-0}" == 1 ]]; then
    "$python" nova/checks/check_qkvz.py
fi
if [[ "${EXL3_NOVA_DRAFT_GRAPH:-0}" == 1 ]]; then
    "$python" nova/checks/check_mtp_graph.py
fi
if [[ "${EXL3_NOVA_WORKERS:-0}" == 1 ]]; then
    "$python" nova/checks/check_workers.py
fi
if [[ "${EXL3_NOVA_PIPELINE:-0}" == 1 ]]; then
    "$python" nova/checks/check_workers.py --pipeline
fi
if [[ "${EXL3_NOVA_GATE:-0}" == 1 ]]; then
    "$python" nova/checks/check_gate.py
fi
if [[ "${EXL3_NOVA_SPLITK:-0}" == 1 ]]; then
    run_splitk_check
fi
for test in nova/checks/*.cu; do
    "$nvcc" "${flags[@]}" "$test" -o "$scratch/check"
    "$scratch/check"
done
