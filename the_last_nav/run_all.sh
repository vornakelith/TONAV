#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
NAV_DIR="$PROJECT_ROOT/the_last_nav"
UNITREE_SETUP="${UNITREE_SETUP:-$PROJECT_ROOT/../unitree_ros2/setup.sh}"
UNITREE_INTERFACE="${UNITREE_INTERFACE:-eno1}"
CONDA_BIN="${CONDA_EXE:-$(command -v conda || true)}"
VISIBLE_GPU_IDS="${VISIBLE_GPU_IDS:-0}"
INTERNVLA_DEVICE="${INTERNVLA_DEVICE:-auto}"
DINO_DEVICE="${DINO_DEVICE:-auto}"
SAM2_DEVICE="${SAM2_DEVICE:-auto}"
SAM2_CONDA_ENV="${SAM2_CONDA_ENV:-sam2}"
SAM2_CHECKPOINT="${SAM2_CHECKPOINT:-$PROJECT_ROOT/third_party/sam2/checkpoints/sam2.1_hiera_small.pt}"
MAX_KALMAN_ONLY_TIME="${MAX_KALMAN_ONLY_TIME:-0.50}"

CLIENT_MOTION_ARGS=()
APPROACH_MOTION_ARGS=()
NAV_ONLY=false
if (( $# == 0 )) || (( $# > 2 )) || { (( $# == 2 )) && [[ "$2" != --nav-only ]]; }; then
    echo 'Usage: run_all.sh [--execute | --dry-run] [--nav-only]' >&2
    exit 2
fi
if (( $# == 2 )); then
    NAV_ONLY=true
fi
case "$1" in
    --execute)
        CLIENT_MOTION_ARGS=(--execute)
        APPROACH_MOTION_ARGS=(--execute --auto-arm)
        echo 'Full pipeline: robot motion enabled.'
        ;;
    --dry-run)
        CLIENT_MOTION_ARGS=(--dry-run)
        echo 'Full pipeline DRY RUN: inference and visualization only; motion commands disabled.'
        ;;
    *) echo 'Usage: run_all.sh [--execute | --dry-run] [--nav-only]' >&2; exit 2 ;;
esac
if [[ "$NAV_ONLY" == true ]]; then
    echo 'InternNav only: exit and release model resources after STOP; final-metre approach disabled.'
fi

SERVER_PID=""
HANDOFF_FILE=""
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
    # The top-level Unitree setup configures both the ROS overlay and
    # CycloneDDS. The workspace install/setup.bash alone is insufficient.
    source "$UNITREE_SETUP"
    set -u

    export RMW_IMPLEMENTATION="rmw_cyclonedds_cpp"
    export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"$UNITREE_INTERFACE\" priority=\"default\" multicast=\"default\" /></Interfaces></General></Domain></CycloneDDS>"
    echo "Unitree DDS interface: $UNITREE_INTERFACE"
}

stop_group() {
    local pid="$1"
    [[ -n "$pid" ]] || return 0
    kill -0 -- "-$pid" 2>/dev/null || return 0
    kill -INT -- "-$pid" 2>/dev/null || true
    for _ in {1..25}; do
        kill -0 -- "-$pid" 2>/dev/null || return 0
        sleep 0.2
    done
    kill -TERM -- "-$pid" 2>/dev/null || true
    for _ in {1..25}; do
        kill -0 -- "-$pid" 2>/dev/null || return 0
        sleep 0.2
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
}

report_exit_status() {
    local label="$1"
    local status="$2"
    if ((status >= 128)); then
        echo "$label terminated by signal $((status - 128)) (exit $status)." >&2
    else
        echo "$label exited with status $status." >&2
    fi
    echo "Recent kernel memory/GPU errors:" >&2
    if command -v rg >/dev/null 2>&1; then
        tail -n 300 /var/log/kern.log 2>/dev/null \
            | rg -i 'out of memory|oom-kill|killed process|nvrm|xid' \
            | tail -n 20 >&2 || true
    else
        tail -n 300 /var/log/kern.log 2>/dev/null \
            | grep -Ei 'out of memory|oom-kill|killed process|nvrm|xid' \
            | tail -n 20 >&2 || true
    fi
    free -h >&2 || true
    nvidia-smi >&2 || true
}

cleanup() {
    trap - INT TERM EXIT
    echo "Stopping InternNav and final-metre executor..."
    stop_group "$SERVER_PID"
    [[ -z "$SERVER_PID" ]] || wait "$SERVER_PID" 2>/dev/null || true
    if [[ -n "$HANDOFF_FILE" && -f "$HANDOFF_FILE" ]]; then
        rm -f -- "$HANDOFF_FILE"
    fi
}
trap cleanup INT TERM EXIT

REQUIRED_FILES=("$UNITREE_SETUP" "$CONDA_BIN")
if [[ "$NAV_ONLY" == false ]]; then
    REQUIRED_FILES+=("$SAM2_CHECKPOINT")
fi
for required in "${REQUIRED_FILES[@]}"; do
    [[ -e "$required" ]] || {
        echo "Required file not found: $required" >&2
        exit 1
    }
done

cd "$PROJECT_ROOT"

# Fail before loading InternVLA when the physical robot link is unavailable.
validate_unitree_interface
stop_stale_processes
HANDOFF_FILE="$(mktemp /tmp/internnav_stop.XXXXXX.json)"

# Expose the selected physical GPUs. InternVLA uses device_map="auto" to
# place its model across the visible cards. DINO and SAM2 also select CUDA
# automatically when the final-metre executor starts.
export CUDA_VISIBLE_DEVICES="$VISIBLE_GPU_IDS"
echo "Visible physical GPUs: $VISIBLE_GPU_IDS (automatic device selection enabled)."

echo "[1/3] Starting InternVLA server with automatic multi-GPU placement..."
setsid env -u PYTHONHOME -u PYTHONPATH \
    "$CONDA_BIN" run --no-capture-output -n internvla \
    python -u scripts/realworld/http_internvla_server.py \
    --device "$INTERNVLA_DEVICE" &
SERVER_PID=$!

setup_unitree_ros

echo "Waiting for InternVLA server on port 5801..."
for ((attempt = 1; attempt <= 600; attempt++)); do
    kill -0 "$SERVER_PID" 2>/dev/null || {
        echo "InternVLA server exited during startup" >&2
        exit 1
    }
    if (echo > /dev/tcp/127.0.0.1/5801) 2>/dev/null; then
        break
    fi
    [[ "$attempt" -lt 600 ]] || {
        echo "Timed out waiting for InternVLA server" >&2
        exit 1
    }
    sleep 1
done

echo "[2/3] Running InternNav until STOP; press Ctrl+C to stop everything."
set +e
/usr/bin/python3 -u scripts/realworld/http_internvla_client.py \
    --status_topic /internnav/status \
    --stop_handoff_file "$HANDOFF_FILE" \
    --realsense "${CLIENT_MOTION_ARGS[@]}"
CLIENT_STATUS=$?
set -e

if [[ ! -s "$HANDOFF_FILE" ]]; then
    report_exit_status "InternNav client" "$CLIENT_STATUS"
    echo "No STOP handoff was produced; final-metre executor will not start." >&2
    [[ "$CLIENT_STATUS" -ne 0 ]] || CLIENT_STATUS=1
    exit "$CLIENT_STATUS"
fi

if [[ "$NAV_ONLY" == true ]]; then
    echo 'InternNav STOP received; navigation finished. Releasing model resources.'
    exit 0
fi

TARGET="$(/usr/bin/python3 "$NAV_DIR/connect_sys.py" --extract-target-from "$HANDOFF_FILE")"
echo "STOP received for target: '$TARGET'"
echo "Releasing InternVLA server and GPU/RAM before final-metre startup..."
stop_group "$SERVER_PID"
wait "$SERVER_PID" 2>/dev/null || true
SERVER_PID=""
echo "InternVLA client and server are fully stopped."

echo "[3/3] Starting final-metre DINO/SAM2 executor..."
set +e
/usr/bin/python3 -u "$NAV_DIR/execute.py" \
    --realsense "${APPROACH_MOTION_ARGS[@]}" \
    --dino-device "$DINO_DEVICE" \
    --sam2-device "$SAM2_DEVICE" \
    --sam2-conda-env "$SAM2_CONDA_ENV" \
    --sam2-checkpoint "$SAM2_CHECKPOINT" \
    --max-kalman-only-time "$MAX_KALMAN_ONLY_TIME" \
    --target-hint "$TARGET"
APPROACH_STATUS=$?
set -e

if [[ "$APPROACH_STATUS" -ne 0 ]]; then
    report_exit_status "Final-metre executor" "$APPROACH_STATUS"
fi
exit "$APPROACH_STATUS"
