#!/usr/bin/env bash
set -eo pipefail
mkdir -p "$HOME" "$ROS_LOG_DIR"
source /opt/deploy/unitree-setup.sh
case "${1:-check}" in
    check) exec /usr/bin/python3 /opt/deploy/check_environment.py ;;
    check-models) exec /opt/conda/envs/internvla/bin/python /opt/deploy/check_models.py ;;
    server)
        shift
        exec env -u PYTHONPATH /opt/conda/envs/internvla/bin/python scripts/realworld/http_internvla_server.py --device cuda:0 "$@" ;;
    approach)
        shift
        exec /usr/bin/python3 the_last_nav/execute.py --realsense "$@" ;;
    full|nav)
        mode="$1"
        shift
        [[ $# == 1 && ( $1 == --execute || $1 == --dry-run ) ]] || {
            echo "Usage: $mode --execute (robot motion) | $mode --dry-run (no motion)" >&2
            exit 2
        }
        if [[ "$mode" == nav ]]; then
            exec bash the_last_nav/run_all.sh "$@" --nav-only
        fi
        exec bash the_last_nav/run_all.sh "$@" ;;
    *) exec "$@" ;;
esac
