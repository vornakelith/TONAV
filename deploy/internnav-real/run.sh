#!/usr/bin/env bash
set -euo pipefail
DEPLOY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$DEPLOY_DIR/../.." && pwd)"
RUN_UID="${SUDO_UID:-$(id -u)}"
RUN_GID="${SUDO_GID:-$(id -g)}"
RUN_HOME="$(getent passwd "$RUN_UID" | cut -d: -f6)"
for directory in "$PROJECT_ROOT/output2" "$PROJECT_ROOT/output2/ros_logs"; do
    if [[ ! -d "$directory" ]]; then
        mkdir -p "$directory"
        if [[ $EUID == 0 ]]; then
            chown "$RUN_UID:$RUN_GID" "$directory"
        fi
    fi
done
CHECKPOINT_DIR="${INTERNVLA_CHECKPOINT_DIR:-$PROJECT_ROOT/checkpoints/InternVLA-N1-DualVLN}"
if [[ -z ${INTERNVLA_CHECKPOINT_DIR:-} && -f "$PROJECT_ROOT/checkpoints/InternVLA-N1-DualVLN-verified/.verified.json" ]]; then
    CHECKPOINT_DIR="$PROJECT_ROOT/checkpoints/InternVLA-N1-DualVLN-verified"
fi
DOCKER_ARGS=(run --rm --init --entrypoint /bin/bash --network host --gpus device=0 --shm-size 8g
    --user "$RUN_UID:$RUN_GID"
    --env "UNITREE_INTERFACE=${UNITREE_INTERFACE:-eno1}"
    --env "INTERNVLA_TRAJECTORY_VIS_INTERVAL=${INTERNVLA_TRAJECTORY_VIS_INTERVAL:-3}"
    --env ROS_LOG_DIR=/workspace/InternNav/output2/ros_logs
    --mount "type=bind,src=$PROJECT_ROOT,dst=/workspace/InternNav,readonly"
    --mount "type=bind,src=$PROJECT_ROOT/output2,dst=/workspace/InternNav/output2")
if [[ "${1:-check}" != "check" ]]; then
    DOCKER_ARGS+=(--mount "type=bind,src=$CHECKPOINT_DIR,dst=/workspace/InternNav/checkpoints/InternVLA-N1-DualVLN,readonly")
fi
[[ ! -t 0 || ! -t 1 ]] || DOCKER_ARGS+=(-it)
if [[ -d /dev/bus/usb ]]; then
    DOCKER_ARGS+=(--mount type=bind,src=/dev/bus/usb,dst=/dev/bus/usb --device-cgroup-rule 'c 189:* rmw')
fi
for device in /dev/video*; do
    [[ ! -e "$device" ]] || DOCKER_ARGS+=(--device "$device")
done
for group in video plugdev; do
    gid="$(getent group "$group" | cut -d: -f3)"
    [[ -z "$gid" ]] || DOCKER_ARGS+=(--group-add "$gid")
done
if [[ -n ${DISPLAY:-} ]]; then
    DOCKER_ARGS+=(--env "DISPLAY=$DISPLAY" --mount type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix,readonly)
    authority="${XAUTHORITY:-$RUN_HOME/.Xauthority}"
    if [[ -f "$authority" ]]; then
        DOCKER_ARGS+=(--env XAUTHORITY=/tmp/host.Xauthority --mount "type=bind,src=$authority,dst=/tmp/host.Xauthority,readonly")
    fi
fi
docker "${DOCKER_ARGS[@]}" internnav-real:local /workspace/InternNav/deploy/internnav-real/entrypoint.sh "$@"
