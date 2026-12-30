from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from arrowpetit.agent.file_io import process_file_lock, read_json, write_json
from arrowpetit.agent.runtime_paths import data_directory
from arrowpetit.paths import app_root

ROOT = app_root()
STATE_PATH = data_directory(ROOT) / "config" / "account_state.json"


def account_state_path(root: Path | None = None) -> Path:
    if root is None:
        return STATE_PATH
    return Path(root) / "config" / "account_state.json"


@contextmanager
def account_state_lock(root: Path | None = None) -> Generator[None, None, None]:
    """Cross-process lock guarding read-modify-write updates to account_state.json."""
    with process_file_lock(account_state_path(root).with_suffix(".lock")):
        yield


def load_account_state(root: Path | None = None) -> dict[str, Any]:
    path = account_state_path(root)
    data = read_json(path, default={"current_uid": None, "accounts": {}})
    return dict(data) if isinstance(data, dict) else {"current_uid": None, "accounts": {}}


def save_account_state(state: dict[str, Any], root: Path | None = None) -> None:
    path = account_state_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, state)
