#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "FOXHOUND verification audit"
echo "Project root: ${ROOT}"
echo

if [ -f "${ROOT}/papers/2407.05383.pdf" ]; then
    echo "PASS paper PDF present"
else
    echo "FAIL paper PDF missing"
fi

if git ls-remote --heads https://github.com/wuyou3474/BDTrack.git >/dev/null 2>&1; then
    echo "PASS reference repo reachable"
else
    echo "FAIL reference repo unreachable"
fi

bash "${ROOT}/scripts/download_data.sh"
