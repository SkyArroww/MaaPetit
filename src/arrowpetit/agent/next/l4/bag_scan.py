"""扫描背包: what is in the backpack and how many, tab by tab, for the client to show and count with.

Plan: see whose backpack it is → open it → for each tab asked for → top to bottom → name the cells by their
pictures and their order → select the ones that could be two items and read their names on the
card → read the numbers. Selecting an item changes nothing in the game.
Nothing is guessed: a cell whose name could not be read either is only counted as not recognised,
and its picture is kept with the diagnostics. The pictures of the selected cells are kept too
(``cache/bag-pictures``), so the next scan knows them. They, the icon pack and what 同步万象收藏 kept
all make for fewer cells to select; the scan runs without any of them.

The result goes to ``cache/bag-scan.json`` (``scan_report``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from arrowpetit.agent.message_log import write_message
from arrowpetit.agent.next.l3 import (
    ALBUM_SECTIONS,
    BAG_TABS,
    BagItem,
    BagMacros,
    BagReading,
    BagTab,
    MacroFailed,
    load_pictures,
    newest,
    save_pictures,
)

from .album_scan import pictures_path
from .scan_report import ScanReport, cache_path, run_scan, scan_account

LABEL = "背包扫描"
KEPT_PICTURES = 4  # of one name: a thing can come in two colours or with marks on it


def report_path() -> Path:
    """Where the client looks (``read_bag_scan`` in ``account_state.rs``)."""
    return cache_path("bag-scan.json")


@dataclass(frozen=True)
class BagPlan:
    """What to read. Raises ``ValueError`` from ``parse`` when the parameters make no sense."""

    session: str
    tabs: tuple[BagTab, ...]

    @classmethod
    def parse(cls, params: Mapping[str, Any]) -> "BagPlan":
        session = str(params.get("session", ""))
        if not re.fullmatch(r"[a-f0-9]{32}", session):
            raise ValueError("背包扫描缺少有效的会话编号。")
        wanted = params.get("tabs")
        tabs = tuple(tab for tab in BAG_TABS if isinstance(wanted, list) and tab.key in wanted)
        if not tabs:
            raise ValueError("请至少选择一个背包分类。")
        return cls(session, tabs)


def opened_path(tab: str) -> Path:
    """The pictures kept of the cells of a tab whose names were read on their cards."""
    return cache_path("bag-pictures", f"{tab}.npz")


class BagReport(ScanReport):
    """What the backpack scan reports: the ``account`` it belongs to, and per tab how many cells, how
    many not recognised, and the items in the order of the list. ``count`` is null when the number
    was not certain. Goods also have the game's ``id``, and creatures their ``stars``."""

    def __init__(self, plan: BagPlan, path: Path | None = None):
        super().__init__(LABEL, plan.session, path or report_path())
        self.account: str | None = None
        self._results: dict[str, dict[str, Any]] = {}

    def found(self) -> dict[str, Any]:
        return {"account": self.account, "results": self._results}

    @staticmethod
    def _item(tab: BagTab, item: BagItem) -> dict[str, Any]:
        entry: dict[str, Any] = {"name": item.name, "count": item.count}
        if item.id is not None:
            entry["id"] = item.id
        if tab.stars:
            entry["stars"] = item.stars
        return entry

    def read(self, tab: BagTab, reading: BagReading, text: str) -> None:
        # What may be there although no page showed it counts as one more cell that was not recognised, so
        # the client takes nothing on this tab for used up.
        unseen = 0 if reading.whole else 1
        self._results[tab.key] = {
            "cells": reading.cells + unseen, "unknown": reading.unknown + unseen,
            "items": [self._item(tab, item) for item in reading.items],
        }
        self.publish(text, required=True)


def album_pictures(tab: BagTab):
    """What the album scan kept of the section of the same name, if there is one."""
    return {name: picture for section in ALBUM_SECTIONS if section.key == tab.key
            for part in section.tabs for name, picture in load_pictures(pictures_path(part.key))}


def scan_bag(macros: BagMacros, plan: BagPlan, report: BagReport) -> None:
    """Run the plan, one tab after the other. Raises ``MacroFailed``; what was read before stays reported."""
    report.account = scan_account(macros, report.note)
    for tab in plan.tabs:
        report.note(f"开始扫描背包的「{tab.title}」")
        opened = load_pictures(opened_path(tab.key))
        reading = macros.read_tab(tab, album_pictures(tab), opened, report.note)
        if reading.opened:
            opened = newest([*opened, *reading.opened], KEPT_PICTURES)
            try:
                save_pictures(opened_path(tab.key), opened, len(opened))
            except OSError as error:  # the counts are what was asked for
                write_message(f"{LABEL} · {tab.title}点开过的格子没有存下来：{error}", None)
        report.read(tab, reading, _summary(tab, reading))


def _summary(tab: BagTab, reading: BagReading) -> str:
    text = f"{tab.title} · 共 {reading.cells} 格，认出 {len(reading.items)} 格"
    if reading.unknown:
        text += f"，{reading.unknown} 格没认准"
    unread = sum(item.count is None for item in reading.items)
    if unread:
        text += f"，{unread} 格的数量没看清"
    return text if reading.whole else text + "。没能确认这一栏都看全了，先算 1 格没认准，可以再扫一次"


def bag_scan_task(macros: BagMacros, params: Mapping[str, Any]) -> bool:
    """The task ``arrowpetit.next.bag_scan`` (registered in ``next.wiring``)."""
    try:
        plan = BagPlan.parse(params)
    except ValueError as error:
        macros.log(f"{LABEL}未开始：{error}")
        return False
    report = BagReport(plan)

    def scan() -> str:
        scan_bag(macros, plan, report)
        return "背包扫描完成。"

    return run_scan(macros, report, scan)


__all__ = ["BagPlan", "BagReport", "bag_scan_task", "report_path", "scan_bag"]
