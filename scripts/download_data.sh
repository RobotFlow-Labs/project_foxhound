#!/bin/bash
# FOXHOUND dataset audit script.
# Downloads stay disabled until the download gate is explicitly opened.
set -euo pipefail

SHARED="/Volumes/AIFlowDev/RobotFlowLabs/datasets"
DOWNLOAD_GATE="${FOXHOUND_DOWNLOAD_GATE:-CLOSED}"

echo "Checking shared volume at ${SHARED}..."
if [ ! -d "${SHARED}" ]; then
    echo "WARNING: Shared volume not mounted at ${SHARED}"
    echo "Mount the external drive first, or set DATASET_DIR env var"
    exit 1
fi

declare -a DATASETS=(
    "MegaUAV-1.8M"
    "UAV123"
    "UAV123@10fps"
    "VisDrone2018"
    "UAVDT"
    "DroneVehicle"
    "SeaDronesSee"
    "UAVTrack112_L"
)

echo
echo "Auditing shared dataset volume..."
for dataset in "${DATASETS[@]}"; do
    if find "${SHARED}" -maxdepth 2 -iname "${dataset}" | head -n 1 | grep -q .; then
        echo "FOUND   ${dataset}"
    else
        echo "MISSING ${dataset}"
    fi
done

echo
if [ "${DOWNLOAD_GATE}" != "OPEN" ]; then
    echo "Download gate is ${DOWNLOAD_GATE}. No downloads will be attempted."
    echo "Open it explicitly with: FOXHOUND_DOWNLOAD_GATE=OPEN bash scripts/download_data.sh"
    exit 0
fi

echo "Download gate is OPEN, but FOXHOUND intentionally does not auto-download datasets yet."
echo "Reason: benchmark mirrors and license flows differ by dataset."
echo "Use ASSETS.md and PRD-01 for the exact acquisition plan."
