"""The file a scan reports to, which the client reads while the task runs.

``session`` tells the runs apart, ``status`` is ``running`` until one of ``succeeded``, ``failed``
and ``stopped``, ``lines`` is the progress shown to the player. What was found depends on the scan.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from arrowpetit.agent.cuisine_record import certain_account_key
from arrowpetit.agent.file_io import write_json
from arrowpetit.agent.message_log import write_message
from arrowpetit.agent.navigation.models import GameWindowClosed
from arrowpetit.agent.next.l3 import MacroFailed
from arrowpetit.agent.runtime_paths import data_directory
from arrowpetit.agent.task_control import TaskStopped
from arrowpetit.paths import app_root

MAX_LINES = 120
UID_LOOKS = 5


def cache_path(*parts: str) -> Path:
    return data_directory(app_root()).joinpath("cache", *parts)


class ScanReport:
    """Every note rewrites the file, so the client can show progress."""

    def __init__(self, label: str, session: str, path: Path):
        self.label = label
        self._session = session
        self._path = path
        self._status = "running"
        self._lines: list[str] = []

    def found(self) -> dict[str, Any]:
        """What this scan has found so far."""
        return {}

    def note(self, text: str) -> None:
        self.publish(text, required=False)

    def finish(self, status: str, text: str) -> None:
        self._status = status
        self.publish(text, required=True)

    def publish(self, text: str, *, required: bool) -> None:
        self._lines.append(text)
        write_message(f"{self.label} · {text}", None)  # kept for the log export even if the client goes away
        try:
            write_json(self._path, {"session": self._session, "status": self._status,
                                    "lines": self._lines[-MAX_LINES:], **self.found()})
        except PermissionError:
            # The client had the file open the whole time: the next note writes it again.
            if required:
                raise


class Macros(Protocol):
    @property
    def stopped(self) -> bool: ...

    def log(self, text: str) -> None: ...


class AccountMacros(Protocol):
    def account_key(self) -> str | None: ...


def scan_account(macros: AccountMacros, note: Callable[[str], None]) -> str:
    """Whose game a scan reads, settled before it starts: what it finds goes there whatever the client
    has open when it is saved. The UID the game shows, or without any the account the client treats as
    current, and then ``note`` says so.

    A UID that is not the current account's has to read the same twice: one digit read wrong must not
    start a record of its own. When it does not, nothing is scanned: somebody else may be logged in,
    and what is theirs must not go into the current account's record."""
    current = certain_account_key()
    seen: set[str] = set()
    for _ in range(UID_LOOKS):
        shown = macros.account_key()
        if shown is None:
            continue
        if shown == current or shown in seen:
            return shown
        seen.add(shown)
    if seen or current is None:
        raise MacroFailed("不知道现在登录的是哪个账号：没有读清游戏右下角的 UID。请回到主界面，让 UID 露出来，再扫描一次。")
    note("没有读到游戏右下角的 UID，结果会存到客户端当前的账号。")
    return current


def run_scan(macros: Macros, report: ScanReport, scan: Callable[[], str]) -> bool:
    """Run ``scan``, which returns the last line of a run that worked, and leave a final state
    whatever happens: the client waits for one."""
    label = report.label

    def finish(status: str, text: str) -> None:
        try:
            report.finish(status, text)
        except OSError as error:
            write_message(f"{label}终态写入失败：{error}", None)

    try:
        report.finish("succeeded", scan())
        return True
    except TaskStopped as error:
        finish("stopped", str(error).strip() or f"{label}已停止。")
        raise
    except Exception as error:
        # A closed window and a lost connection end here too.
        if not isinstance(error, (GameWindowClosed, MacroFailed)) and _stopped(macros):
            finish("stopped", f"{label}已停止。")
            raise TaskStopped(f"{label}已停止。") from error
        finish("failed", str(error))
        macros.log(f"{label}失败：{error}")
        return False


def _stopped(macros: Macros) -> bool:
    try:
        return macros.stopped
    except Exception:  # the connection that would tell is the one that broke
        return False
