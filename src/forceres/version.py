"""Which code version is running, so every result can be traced back to a commit."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def code_version(root: Path = REPO_ROOT) -> str:
    """Commit id, with "-dirty" for uncommitted changes.

    The GPU server has no git history; there `scripts/sync_server.sh push` writes CODE_VERSION.
    """
    stamp = root / "CODE_VERSION"
    if stamp.exists():
        return stamp.read_text().strip()
    try:
        cmd = ["git", "describe", "--always", "--dirty", "--abbrev=12"]
        return subprocess.run(
            cmd, cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
