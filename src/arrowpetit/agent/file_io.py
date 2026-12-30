"""Shared atomic JSON snapshots and cross-process file locks; task owners decide how failures surface."""
from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import tempfile
import time

# Resolved once so tests can simulate Windows without patching os.name globally.
_WINDOWS = os.name == "nt"


def read_json(path, default=None):
    """Read a UTF-8 JSON file, returning a fresh copy of default when absent or unreadable."""
    target = Path(path)
    if not target.is_file():
        return copy.deepcopy(default)
    try:
        return json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return copy.deepcopy(default)


def write_json(path, data):
    """Publish a complete UTF-8 snapshot, leaving the old file intact on failure."""
    path = Path(path)
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, filename = tempfile.mkstemp(prefix=path.name+".", suffix=".tmp", dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        # Windows readers/scanners may briefly deny deletion of either file.
        # Retry only the atomic publish, keeping the fsynced snapshot and old
        # destination intact. Persistent access failures still reach callers
        # after at most 0.75 seconds of backoff; successful writes never wait.
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                if (not _WINDOWS or getattr(error, "winerror", None) not in {5, 32, 33}
                        or attempt == 4):
                    raise
                time.sleep(.05 * (2 ** attempt))
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def process_file_lock(
    path: Path | str,
    *,
    marker: bool = True,
    on_windows_error: Callable[[], Exception] | None = None,
) -> Generator[None, None, None]:
    """Hold an exclusive cross-process lock at path, creating its parent directory.

    marker=True writes the historical one-byte marker used by account_state and
    stats_ledger; marker=False leaves the file empty for peers such as the Rust
    cuisine store. Windows can lock byte 0 beyond the end of either file.
    on_windows_error may translate a Windows lock-acquisition failure into a domain exception.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if marker:
            handle.seek(0, 2)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
        handle.seek(0)
        if _WINDOWS:
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            except OSError as error:
                if on_windows_error is None:
                    raise
                raise on_windows_error() from error
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if _WINDOWS:
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
