#!/usr/bin/env bash
set -euo pipefail

deploy_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$deploy_dir/../.." && pwd)"

if [[ -f "$deploy_dir/.env" ]]; then
    set -a
    source "$deploy_dir/.env"
    set +a
fi

python_bin="${PYTHON_BIN:-python3}"
if ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "Python interpreter not found: $python_bin" >&2
    exit 1
fi

exec "$python_bin" -B "$repo_dir/scripts/instruction_generation/qwen_api_generate_no_pp_cot.py" "$@"
