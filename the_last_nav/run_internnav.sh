#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
NAV_DIR="$PROJECT_ROOT/the_last_nav"
UNITREE_SETUP="${UNITREE_SETUP:-$PROJECT_ROOT/../unitree_ros2/setup.sh}"
UNITREE_INTERFACE="${UNITREE_INTERFACE:-eno1}"
CONDA_BIN="${CONDA_EXE:-$(command -v conda || true)}"

# Keep the InternVLA configuration identical to run_all.sh by default so the
# only ablated component is the final-metre approach module.
VISIBLE_GPU_IDS="${VISIBLE_GPU_IDS:-0,1}"
INTERNVLA_DEVICE="${INTERNVLA_DEVICE:-auto}"
INTERNVLA_PORT="${INTERNVLA_PORT:-5801}"

if (( $# == 0 )); then
    echo 'Usage: run_internnav.sh [--execute | --dry-run] [client options]' >&2
    exit 2
fi
CLIENT_MOTION_ARGS=()
case "$1" in
    --execute)
        CLIENT_MOTION_ARGS=(--execute)
        echo 'InternNav-only: robot motion enabled.'
        ;;
    --dry-run) CLIENT_MOTION_ARGS=(--dry-run) ;;
    *)
        echo 'Usage: run_internnav.sh [--execute | --dry-run] [client options]' >&2
        exit 2
        ;;
esac
shift

SERVER_PID=""
STALE_PATTERNS=(
    "scripts/realworld/http_internvla_server.py"
    "scripts/realworld/http_internvla_client.py"
    "$NAV_DIR/connect_sys.py"
    "$NAV_DIR/execute.py"
    "$NAV_DIR/dino_detection.py"
    "$NAV_DIR/tracking.py"
)

stop_stale_processes() {
    local signal pattern
    for signal in TERM KILL; do
        for pattern in "${STALE_PATTERNS[@]}"; do
            pkill -"$signal" -f "$pattern" 2>/dev/null || true
        done
        if [[ "$signal" == "TERM" ]]; then
            sleep 1
        fi
    done
}

validate_unitree_interface() {
    local carrier=""
    local address=""

    if [[ ! -d "/sys/class/net/$UNITREE_INTERFACE" ]]; then
        echo "Unitree network interface not found: $UNITREE_INTERFACE" >&2
        echo "Set UNITREE_INTERFACE to the interface connected to the robot." >&2
        exit 1
    fi

    if [[ -r "/sys/class/net/$UNITREE_INTERFACE/carrier" ]]; then
        read -r carrier < "/sys/class/net/$UNITREE_INTERFACE/carrier" || true
    fi
    if [[ "$carrier" != "1" ]]; then
        echo "Unitree network interface $UNITREE_INTERFACE has no carrier." >&2
        echo "Connect/enable the robot Ethernet link, then check:" >&2
        echo "  ip link show $UNITREE_INTERFACE" >&2
        echo "  ip -4 addr show $UNITREE_INTERFACE" >&2
        exit 1
    fi

    address="$(ip -o -4 addr show dev "$UNITREE_INTERFACE" 2>/dev/null || true)"
    if [[ -z "$address" ]]; then
        echo "Unitree network interface $UNITREE_INTERFACE has no IPv4 address." >&2
        echo "Configure an IPv4 address for the robot network first." >&2
        exit 1
    fi
}

setup_unitree_ros() {
    set +u
    # This full setup also selects rmw_cyclonedds_cpp. Sourcing only the
    # workspace install/setup.bash does not provide the required DDS config.
    source "$UNITREE_SETUP"
    set -u

    export RMW_IMPLEMENTATION="rmw_cyclonedds_cpp"
    export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"$UNITREE_INTERFACE\" priority=\"default\" multicast=\"default\" /></Interfaces></General></Domain></CycloneDDS>"
    echo "Unitree DDS interface: $UNITREE_INTERFACE"
}

stop_group() {
    local pid="$1"
    [[ -n "$pid" ]] || return 0
    kill -INT -- "-$pid" 2>/dev/null || true
    sleep 1
    kill -TERM -- "-$pid" 2>/dev/null || true
    sleep 0.5
    kill -KILL -- "-$pid" 2>/dev/null || true
}

cleanup() {
    trap - INT TERM EXIT
    echo "Stopping InternNav-only ablation..."
    stop_group "$SERVER_PID"
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

for required in "$UNITREE_SETUP" "$CONDA_BIN"; do
    [[ -e "$required" ]] || {
        echo "Required file not found: $required" >&2
        exit 1
    }
done

cd "$PROJECT_ROOT"

# Validate the physical robot link before loading the large InternVLA model.
validate_unitree_interface

# Remove leftovers first so a previous bridge cannot receive STOP and launch
# DINO/SAM2 during this ablation.
stop_stale_processes

export CUDA_VISIBLE_DEVICES="$VISIBLE_GPU_IDS"
export INTERNVLA_SERVER_URL="http://127.0.0.1:${INTERNVLA_PORT}/eval_dual"
echo "InternNav-only ablation: final-metre bridge, DINO and SAM2 are disabled."
echo "Visible physical GPUs: $VISIBLE_GPU_IDS; InternVLA device: $INTERNVLA_DEVICE"

echo "[1/2] Starting InternVLA server..."
setsid env -u PYTHONHOME -u PYTHONPATH \
    "$CONDA_BIN" run --no-capture-output -n internvla \
    python -u scripts/realworld/http_internvla_server.py \
    --device "$INTERNVLA_DEVICE" \
    --port "$INTERNVLA_PORT" &
SERVER_PID=$!

setup_unitree_ros

echo "Waiting for InternVLA server on port $INTERNVLA_PORT..."
for ((attempt = 1; attempt <= 600; attempt++)); do
    kill -0 "$SERVER_PID" 2>/dev/null || {
        echo "InternVLA server exited during startup" >&2
        exit 1
    }
    if (echo > "/dev/tcp/127.0.0.1/$INTERNVLA_PORT") 2>/dev/null; then
        break
    fi
    [[ "$attempt" -lt 600 ]] || {
        echo "Timed out waiting for InternVLA server" >&2
        exit 1
    }
    sleep 1
done

echo "[2/2] Starting InternNav real-world client; press Ctrl+C to stop."
/usr/bin/python3 -u scripts/realworld/http_internvla_client.py \
    --status_topic /internnav/status \
    --realsense \
    "${CLIENT_MOTION_ARGS[@]}" \
    "$@"
# ./the_last_nav/run_internnav.sh
