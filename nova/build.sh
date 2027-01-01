#!/usr/bin/env bash
# Build the companion SM86 kernels. Do not modify an installed wheel.
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python3}" nova/build.py "$@"
