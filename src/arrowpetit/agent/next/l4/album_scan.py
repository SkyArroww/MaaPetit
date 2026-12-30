"""同步万象收藏: read which items of the album are collected, for the client to save.

Plan: see whose album it is → home page → for each section asked for → for each of its tabs → title counts →
(skip what needs no reading) → top to bottom → names. The game is only looked at, scrolled and paged.

The result goes to ``cache/album-sync.json`` (``scan_report``), and the client matches it against
its own handbook. Only the pictures of 家具 and 服饰 are kept here, in ``cache/album-pictures``: the
backpack scan (``bag_scan``) names items by them.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

from arrowpetit.agent.cuisine_record import certain_account_key, knows_other_accounts
from arrowpetit.agent.message_log import write_message
from arrowpetit.agent.next.l3 import (
    ALBUM_SECTIONS,
    AlbumMacros,
    AlbumReading,
    AlbumSection,
    AlbumTab,
    AlbumTitle,
    MacroFailed,
    pictures_for,
    save_pictures,
)

from .scan_report import ScanReport, cache_path, run_scan, scan_account

LABEL = "图鉴同步"
TITLE_READS = 5  # readings of a tab's title before its count is given up as unclear
ALL_TABS = tuple(tab.key for section in ALBUM_SECTIONS for tab in section.tabs)


def report_path() -> Path:
    """Where the client looks (``read_album_sync`` in ``account_state.rs``)."""
    return cache_path("album-sync.json")


def pictures_path(tab: str) -> Path:
    """The pictures kept of the collected items of a 家具 or 服饰 tab, for the backpack scan."""
    return cache_path("album-pictures", f"{tab}.npz")


@dataclass(frozen=True)
class AlbumPlan:
    """What to read. Raises ``ValueError`` from ``parse`` when the parameters make no sense."""

    session: str
    tabs: frozenset[str]
    speed: int = 1  # 0 slowest to 3 fastest
    # Collected and total per tab in the client: a tab whose title says the same is not read.
    known: Mapping[str, tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def parse(cls, params: Mapping[str, Any]) -> "AlbumPlan":
        session = str(params.get("session", ""))
        if not re.fullmatch(r"[a-f0-9]{32}", session):
            raise ValueError("图鉴同步缺少有效的会话编号。")
        tabs = params.get("tabs")
        chosen = frozenset(tabs if isinstance(tabs, list) else ()) & frozenset(ALL_TABS)
        if not chosen:
            raise ValueError("请至少选择一个万象收藏分类。")
        speed = params.get("speed")
        known: dict[str, tuple[int, int]] = {}
        counts = params.get("known_counts")
        for tab, value in (counts if isinstance(counts, dict) else {}).items():
            owned, total = (value.get("owned"), value.get("total")) if isinstance(value, dict) else (None, None)
            if type(owned) is int and type(total) is int and 0 <= owned <= total and total > 0:
                known[tab] = owned, total
        return cls(session, chosen, max(0, min(3, speed)) if type(speed) is int else 1, known)

    def sections(self) -> list[tuple[AlbumSection, list[AlbumTab]]]:
        picked = ((section, [tab for tab in section.tabs if tab.key in self.tabs]) for section in ALBUM_SECTIONS)
        return [(section, tabs) for section, tabs in picked if tabs]

    def unchanged(self, tab: AlbumTab, title: AlbumTitle) -> bool:
        """Whether the client already has as many. A changed catalog or an unclear title never says so."""
        return title.clear and self.known.get(tab.key) == (title.collected, title.total)


class AlbumReport(ScanReport):
    """What the album scan reports: whose album it is, as far as could be told, and whether that is certain
    (``_look_at_account``); whether this computer knows other accounts too, which is only looked up once it is;
    names per tab, with the counts of its title; and the tabs it skipped."""

    def __init__(self, plan: AlbumPlan, path: Path | None = None):
        super().__init__(LABEL, plan.session, path or report_path())
        self.account: str | None = None
        self.account_certain = False
        self.other_accounts = True
        self._results: dict[str, dict[str, Any]] = {}
        self._skipped: dict[str, int] = {}

    @property
    def empty(self) -> bool:
        """Whether no tab was read."""
        return not self._results

    def found(self) -> dict[str, Any]:
        return {"account": self.account, "account_certain": self.account_certain,
                "other_accounts": self.other_accounts, "results": self._results, "skipped": self._skipped}

    def read(self, tab: AlbumTab, reading: AlbumReading, text: str) -> None:
        self._results[tab.key] = {"count": reading.count, "total": reading.total, "names": reading.names}
        self.publish(text, required=True)

    def skip(self, tab: AlbumTab, count: int, text: str) -> None:
        self._skipped[tab.key] = count
        self.publish(text, required=True)


def scan_album(macros: AlbumMacros, plan: AlbumPlan, report: AlbumReport) -> None:
    """Run the plan, one tab after the other. Raises ``MacroFailed``; what was read before stays reported."""
    report.note("正在连接万象收藏…")
    try:
        # Not in the words of ``scan_account``: where the result goes is not settled by an assumption here.
        report.account = scan_account(macros, lambda _: report.note("没有读到游戏右下角的 UID。"))
    except MacroFailed:  # it could be any of several accounts: what is kept for all of them can still be added
        report.note("没有读清游戏右下角的 UID。")
    if report.account is not None and report.account == certain_account_key():
        _look_at_account(macros, report)
    sections = plan.sections()
    left_out: list[str] = []
    for index, (section, tabs) in enumerate(sections):
        macros.open_section(section, report.note)
        for tab in tabs:
            if not _scan_tab(macros, plan, report, section, tab):
                left_out.append(tab.title)
            _look_at_account(macros, report)
        if index + 1 < len(sections):
            macros.leave_section()
    if not report.account_certain and not report.empty:
        report.note("没有认准右下角的 UID，这次只补充，不列出该取消的标记。")
    if left_out:
        text = f"有分类没有同步，本地进度不变：{'、'.join(left_out)}。可以再同步一次。"
        if report.empty:
            raise MacroFailed(text)
        report.note(text)


def _look_at_account(macros: AlbumMacros, report: AlbumReport) -> None:
    """Make certain of ``report.account``. One that was only assumed, or may have been misread, the client saves
    nothing to before it has asked, and takes nothing off. The account the client has as current is certain once
    a page shows it. Another one takes two pages: those of the album stand still, so that two looks at one of them
    see one picture. It has to read the same twice before the next tab can make it certain. Looked at once a tab
    was read: at the end of its list no item stands behind the UID."""
    if report.account_certain:
        return
    shown = macros.account_key()
    if shown is not None and shown == report.account:
        report.account_certain, report.other_accounts = True, knows_other_accounts(shown)
    elif shown is not None and macros.account_key() == shown:
        report.account = shown
        report.note("读到了游戏右下角的 UID。")


def _scan_tab(macros: AlbumMacros, plan: AlbumPlan, report: AlbumReport, section: AlbumSection, tab: AlbumTab) -> bool:
    """Read one tab into the report. False when its count stays unclear, or more names were read than
    it says: then nothing is reported, for a count taken for 0 would clear what the user has, and one
    too low would hide a miss."""
    title = macros.open_tab(tab)
    if plan.unchanged(tab, title) and (section.grouped or pictures_for(pictures_path(tab.key)) == title.collected):
        title = macros.read_title_again()  # nothing is skipped on one reading alone
        if plan.unchanged(tab, title):
            report.skip(tab, title.collected, f"{tab.title} · 游戏与本地均为 {title.collected}，跳过滚动扫描")
            return True
    nothing_of: int | None = None  # the total, when the reading before was a clear 0
    for _ in range(TITLE_READS):
        if title.clear and (title.collected > 0 or title.total == nothing_of):
            break
        # A digit may have been missed: 0 counts only when read twice in a row, of the same total.
        nothing_of = title.total if title.clear else None
        title = macros.read_title_again()
    else:
        report.note(f"{tab.title} · 标题里的收集数量认不清（{title.text}），跳过，本地进度不变")
        return False
    if title.collected == 0:
        report.read(tab, AlbumReading(0, title.total), f"{tab.title} · 当前未收集，已跳过滚动。")
        return True
    report.note(f"开始扫描 {tab.title} · 已收集 {title.collected}")
    reading = macros.read_tab(plan.speed, report.note)
    if reading.overcounted:
        report.note(f"{tab.title} · 认出 {len(reading.names)} 件已收集，标题写着 {reading.count} 件，这一栏没有采用，请重新同步")
        return False
    if reading.pictures:
        try:
            save_pictures(pictures_path(tab.key), reading.pictures.items(), reading.count)
        except OSError as error:  # the names are what was asked for
            write_message(f"{LABEL} · {tab.title}的图标没有存下来：{error}", None)
    report.read(tab, reading, _summary(tab, reading))
    return True


def _summary(tab: AlbumTab, reading: AlbumReading) -> str:
    read = sum(bool(name) for name in reading.names)
    text = f"{tab.title} · 已缓存识别结果（读出 {read} / 已收集 {len(reading.names)} / 图鉴 {reading.count}）"
    if reading.seen is not None and reading.seen != reading.total:
        text += f"。列表里数到 {reading.seen} 件，标题写着 {reading.total} 件"
    return text


def album_scan_task(macros: AlbumMacros, params: Mapping[str, Any]) -> bool:
    """The task ``arrowpetit.next.album_scan`` (registered in ``next.wiring``)."""
    try:
        plan = AlbumPlan.parse(params)
    except ValueError as error:
        macros.log(f"{LABEL}未开始：{error}")
        return False
    report = AlbumReport(plan)

    def scan() -> str:
        scan_album(macros, plan, report)
        return "扫描完成，正在匹配手册。"

    return run_scan(macros, report, scan)


__all__ = ["ALL_TABS", "AlbumPlan", "AlbumReport", "album_scan_task", "pictures_path", "report_path", "scan_album"]
