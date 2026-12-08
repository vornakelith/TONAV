"""Allocate short, unique directories for navigation visualization runs."""

from datetime import datetime
from pathlib import Path
import re


def create_run_directory(output_root, started_at=None):
    """Create MMDDHH_<index>, with increasing indices within each output root."""
    root = Path(output_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    prefix = (started_at or datetime.now()).strftime('%m%d%H')
    indices = []
    for path in root.iterdir():
        match = re.fullmatch(r'\d{6}_(\d+)', path.name)
        if match is not None:
            indices.append(int(match.group(1)))
    index = max(indices, default=-1) + 1
    while True:
        run_dir = root / f'{prefix}_{index}'
        try:
            run_dir.mkdir()
        except FileExistsError:
            index += 1
        else:
            return run_dir
