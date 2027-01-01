"""What BorrowGPU remembers on this computer."""

from __future__ import annotations

import json
import os
from pathlib import Path

CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "borrowgpu"
KEY = CACHE / "key.json"  # of the last connection
RELAY = CACHE / "relay.json"  # while one runs here


def read(file: Path) -> dict:
    return json.loads(file.read_text()) if file.exists() else {}


def write(file: Path, content: dict) -> None:
    """Only for this user: whoever has the key can use the tab."""
    file.parent.mkdir(parents=True, exist_ok=True)
    file.touch(mode=0o600)
    file.chmod(0o600)
    file.write_text(json.dumps(content))
