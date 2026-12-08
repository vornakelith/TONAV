#!/usr/bin/env bash
set -euo pipefail
DEPLOY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$DEPLOY_DIR/../.." && pwd)"
UNITREE_SOURCE="${UNITREE_SOURCE:-$PROJECT_ROOT/../unitree_ros2/cyclonedds_ws/src/unitree}"
[[ -d "$UNITREE_SOURCE/unitree_go" && -d "$UNITREE_SOURCE/unitree_api" ]] || { echo 'Unitree message source not found' >&2; exit 1; }
command -v docker >/dev/null || { echo 'Docker not installed. Run install-host.sh with sudo first.' >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo 'Docker daemon inaccessible. Run this build script with sudo if necessary.' >&2; exit 1; }
if [[ -d "$PROJECT_ROOT/checkpoints/huggingface" ]]; then
    python3 -B "$DEPLOY_DIR/repair_dino_cache.py"
else
    echo 'DINO cache not present; skipping cache repair. Download the pinned model before model checks.'
fi
docker buildx build --load --progress=plain --network host \
    --build-arg HTTP_PROXY --build-arg HTTPS_PROXY --build-arg ALL_PROXY --build-arg NO_PROXY \
    --build-arg http_proxy --build-arg https_proxy --build-arg all_proxy --build-arg no_proxy \
    --build-context "unitree=$UNITREE_SOURCE" \
    -f "$DEPLOY_DIR/Dockerfile" -t internnav-real:local "$PROJECT_ROOT"
