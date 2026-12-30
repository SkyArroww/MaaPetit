"""扫描料理库存（重构版）: read every ingredient stack in free cooking into the account record.

Plan: free cooking → 全部 → read the list top to bottom → write the inventory.
The game is looked at and scrolled. A stack whose icon is not recognised is selected to read its
name and taken out of the tray again; no ingredient is used.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2

from arrowpetit.agent.cooking_text import CookingText
from arrowpetit.agent.cuisine_record import (
    Collected,
    CuisineRecordError,
    MaterialIndex,
    default_account_key,
    read_collected,
    replace_inventory,
)
from arrowpetit.agent.diagnostics import save_image
from arrowpetit.agent.img_types import Frame
from arrowpetit.agent.next.l3 import LIST_COLUMNS, RANK_COLOURS, Cell, CookingMacros, MacroFailed, PageReading
from arrowpetit.agent.runtime_paths import data_directory
from arrowpetit.paths import app_root


MAX_PICTURES = 30  # saved per run


@dataclass(frozen=True)
class Failure:
    """A stack whose icon or count was not read, the first time it shows up."""

    kind: str  # "icon" or "count"
    key: tuple[object, ...]  # the stack's slot (row, column) in the list
    label: str
    image: Frame | None = field(compare=False, repr=False)


def _stars(stars: int) -> str:
    return f"{stars} 星" if stars else ""


@dataclass
class Stack:
    """What the pages say about one slot of the list. Two readings that disagree are not guessed between."""

    rank: int
    stars: int
    name: str | None
    count: int | None
    conflict: str | None = None  # why two readings could not be merged

    def merge(self, cell: Cell) -> None:
        if cell.rank != self.rank:
            self.conflict = "品质不同"
        if self.name is None:
            self.name = cell.name
        elif cell.name is not None and cell.name != self.name:
            self.conflict = f"名字不同（{self.name} / {cell.name}）"
        if not self.stars:
            self.stars = cell.stars
        elif cell.stars and cell.stars != self.stars:
            self.conflict = f"星级不同（{self.stars} / {cell.stars}）"
        if self.count is None:
            self.count = cell.count
        elif cell.count is not None and cell.count != self.count:
            self.conflict = f"数量不同（{self.count} / {cell.count}）"

    @property
    def read(self) -> bool:
        return self.conflict is None and self.name is not None and self.count is not None


@dataclass
class InventoryTally:
    """Stacks seen across overlapping pages, one per slot of the list.

    A stack shown on two pages has one slot, so the overlap is counted once and two stacks
    that look alike (same ingredient, stars and quality) are both counted.
    """

    stacks: dict[tuple[int, int], Stack] = field(default_factory=dict)
    pictures: dict[tuple[int, int], Frame] = field(default_factory=dict)
    reported: set[tuple[int, int]] = field(default_factory=set)
    pages: int = 0

    def add(self, reading: PageReading) -> list[Failure]:
        """Record a page; return stacks that failed for the first time."""
        self.pages = max(self.pages, reading.page)
        new: list[Failure] = []
        for cell, slot in zip(reading.cells, reading.slots):
            stack = self.stacks.get(slot)
            if stack is None:
                stack = self.stacks[slot] = Stack(cell.rank, cell.stars, cell.name, cell.count)
            else:
                stack.merge(cell)
            if cell.image is not None and slot not in self.pictures:
                self.pictures[slot] = cell.image
            if stack.read or slot in self.reported:
                continue
            self.reported.add(slot)
            detail = "、".join(filter(None, [f"{RANK_COLOURS[stack.rank]}底", _stars(stack.stars)]))
            if stack.conflict:
                label = f"一格食材两次读到的{stack.conflict}（{detail}）"
                new.append(Failure("count", slot, label, self.pictures.get(slot)))
            elif stack.name is None:
                count = "" if stack.count is None else f"，数量 {stack.count}"
                new.append(Failure("icon", slot, f"一格食材图标没认出（{detail}{count}）", self.pictures.get(slot)))
            else:
                stars = f"（{_stars(stack.stars)}）" if stack.stars else ""
                new.append(Failure("count", slot, f"{stack.name}{stars}的数量没读清", self.pictures.get(slot)))
        return new

    @property
    def named(self) -> int:
        return sum(stack.read for stack in self.stacks.values())

    @property
    def failed(self) -> int:
        return len(self.stacks) - self.named

    @property
    def unnamed(self) -> int:
        return sum(stack.conflict is None and stack.name is None for stack in self.stacks.values())

    @property
    def uncounted(self) -> int:
        return sum(stack.conflict is None and stack.name is not None and stack.count is None
                   for stack in self.stacks.values())

    @property
    def conflicts(self) -> int:
        return sum(stack.conflict is not None for stack in self.stacks.values())

    def gaps(self) -> list[tuple[int, int]]:
        """Slots before the last stack seen that no page showed whole: a stack the rings missed."""
        if not self.stacks:
            return []
        last = max(self.stacks)
        return [(row, column) for row in range(last[0] + 1) for column in range(LIST_COLUMNS)
                if (row, column) < last and (row, column) not in self.stacks]

    def open_pictures(self) -> list[Frame]:
        """Pictures of stacks that are still unread, oldest first."""
        return [image for slot, image in self.pictures.items()
                if slot in self.stacks and not self.stacks[slot].read]

    def recount(self, read: Callable[[Frame], int | None]) -> list[tuple[str, int, int]]:
        """Second read of named stacks with no count, from their pictures; returns (name, stars, count) resolved."""
        resolved = []
        for slot, stack in sorted(self.stacks.items()):
            if stack.conflict or stack.name is None or stack.count is not None:
                continue
            image = self.pictures.get(slot)
            value = read(image) if image is not None else None
            if value is not None:
                stack.count = value
                resolved.append((stack.name, stack.stars, value))
        return resolved

    def items(self, materials: MaterialIndex) -> tuple[dict[str, list[int]], list[dict[str, object]], list[str]]:
        """(material id → counts per star (1★, 2★, 3★) or one count without stars, stacks left
        unread for the record, names without a material id).

        An ingredient with stars on any of its stacks keeps a count per star; a stack of it
        whose stars were not seen cannot go to a level, so it stays unread."""
        read: dict[str, list[Stack]] = {}
        unresolved: list[dict[str, object]] = []
        unknown: list[str] = []
        for _slot, stack in sorted(self.stacks.items()):
            material = None if stack.name is None or stack.conflict else materials.material_id(stack.name, stack.rank)
            entry: dict[str, object] = {"rank": stack.rank, "stars": min(stack.stars, 3),
                                        "count": None if stack.conflict else stack.count}
            if material is None:
                if stack.name is not None and not stack.conflict:
                    unknown.append(stack.name)
                    entry["name"] = stack.name
                unresolved.append(entry)
            elif stack.count is None:
                unresolved.append({**entry, "material": str(material)})
            else:
                read.setdefault(str(material), []).append(stack)
        items: dict[str, list[int]] = {}
        for key, stacks in read.items():
            if not any(stack.stars for stack in stacks):
                items[key] = [sum(stack.count or 0 for stack in stacks)]
                continue
            counts = [0, 0, 0]
            for stack in stacks:
                if stack.stars:
                    counts[min(stack.stars, 3) - 1] += stack.count or 0
                else:
                    unresolved.append({"rank": stack.rank, "stars": 0, "count": stack.count, "material": key})
            items[key] = counts
        unresolved += [{"rank": None, "stars": 0, "count": None} for _ in self.gaps()]
        return items, unresolved, unknown


class FailurePictures:
    """Saves the pictures of unread stacks under debug/cooking_inventory_scan/<run>/ for the log."""

    def __init__(self, root: Path | None = None):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.relative = Path("debug") / "cooking_inventory_scan" / stamp
        self.folder = (root or data_directory(app_root())) / self.relative
        self.saved = 0

    def __call__(self, page: int, failure: Failure) -> str | None:
        if failure.image is None or self.saved >= MAX_PICTURES:
            return None
        self.saved += 1
        name = f"p{page:02d}-{failure.kind}-{self.saved:02d}.png"
        try:
            save_image(self.folder / name, failure.image, full_frame=False)  # crops of the list: no UID
        except (OSError, ValueError, cv2.error):
            return None
        return (self.relative / name).as_posix()


def explain_gaps(gaps: Iterable[tuple[int, int]], spans: Mapping[int, tuple[int, int]]) -> list[str]:
    """One log line per list row with slots no page found a stack in, saying which pages' range
    of recognised rows takes that row in (``spans``: page → first and last row of its stacks; a
    whole first or last row a page missed is outside its range). In a page's range: its ring was
    not found there. In none: the rows between two pages were likely miscounted, or a page missed
    its first or last row whole."""
    lines = []
    by_row: dict[int, list[int]] = {}
    for row, column in gaps:
        by_row.setdefault(row, []).append(column + 1)
    for row, columns in sorted(by_row.items()):
        where = f"第 {row + 1} 行第 {'、'.join(map(str, sorted(columns)))} 格没有找到格子"
        pages = sorted(page for page, (low, high) in spans.items() if low <= row <= high)
        if pages:
            lines.append(f"{where}：第 {'、'.join(map(str, pages))} 屏认出的行范围包括这一行，可能是格子的外圈没认出来。")
        else:
            lines.append(f"{where}：没有哪一屏认出的行范围包括这一行，可能是翻页时行数算错了，也可能是某一屏首尾整行都没认出来。")
    return lines


def _progress(tally: InventoryTally, page: int | None = None,
              t: CookingText = CookingText()) -> str:
    head = t("扫描料理库存") + " · " + (t("第 {n} 屏", n=page) if page else t("完成"))
    text = f"{head}\n{t('已识别 {n} 格', n=tally.named)} · {t('未识别 {n} 格', n=tally.failed)}"
    if tally.failed:
        text += "\n" + t("下面是没认出的格子：")
    return text


@dataclass(frozen=True)
class InventoryScan:
    """What a scan found and how much of the list it covered."""

    key: str
    items: dict[str, list[int]]
    unresolved: list[dict[str, object]]  # stacks seen but not fully read, for the record
    complete: bool  # the pages cover the whole list, with positive evidence for its end
    reason: str | None  # why the pages do not cover the whole list
    seen: int  # stacks seen
    warnings: list[str]


def scan_inventory(macros: CookingMacros, show: Callable[..., None], materials: MaterialIndex,
                   collected: Callable[[str], Collected | None] = read_collected,
                   save: Callable[[int, Failure], str | None] | None = None,
                   t: CookingText = CookingText(),
                   ) -> InventoryScan:
    """Run the plan and return what it read. Raises ``MacroFailed``."""
    show(t("扫描料理库存") + " · " + t("进入自由烹饪"))
    macros.enter_free_cooking()
    # Unread UID: the record the client has open (the user's choice for this case).
    key = macros.account_key() or default_account_key()
    # Unnamed icons get a second look among this account's possible ingredients.
    macros.expect_ingredients(materials.candidates(collected(key)))
    show(t("扫描料理库存") + " · " + t("切换到「全部」"))
    macros.open_all_category()
    tally = InventoryTally()
    walk = macros.inventory_pages(materials.candidates())
    spans: dict[int, tuple[int, int]] = {}  # page → first and last row of the stacks it showed
    for reading in walk:
        rows = [row for row, _ in reading.slots]
        if rows:
            spans[reading.page] = (min(rows), max(rows))
        for failure in tally.add(reading):
            path = save(reading.page, failure) if save else None
            macros.log(f"第 {reading.page} 屏：{failure.label}" + (f"，截图：{path}" if path else "") + "。")
        show(_progress(tally, reading.page, t), tally.open_pictures())
    for name, stars, value in tally.recount(macros.read_count):
        stars_text = f"（{_stars(stars)}）" if stars else ""
        macros.log(f"按这次扫描读到的数字形状补读：{name}{stars_text}的数量为 {value}。")
    show(_progress(tally, t=t), tally.open_pictures())
    for line in explain_gaps(tally.gaps(), spans):
        macros.log(line)
    items, unresolved, unknown = tally.items(materials)
    warnings = _warnings(tally, unknown)
    if not walk.complete:
        warnings.insert(0, f"没有覆盖整个列表：{walk.reason}")
    return InventoryScan(key, items, unresolved, walk.complete, walk.reason, len(tally.stacks), warnings)


def write_refusal(scan: InventoryScan) -> str | None:
    """Why the scan must not be written, or None to write it.

    Unread stacks do not stop a write: they go into the record as unknown, never as none. A
    scan that did not cover the whole list is written too, marked partial, so the levels it
    did not see keep their counts. Only a partial scan that saw no stack at all has nothing
    to write.
    """
    if not scan.complete and not scan.seen:
        return f"库存扫描没有读到任何格子：{scan.reason}"
    return None


def _warnings(tally: InventoryTally, unknown: Iterable[str]) -> list[str]:
    warnings = []
    if tally.unnamed:
        warnings.append(f"{tally.unnamed} 格食材图标没认出，记为未知")
    if tally.uncounted:
        warnings.append(f"{tally.uncounted} 格数量没读清，记为未知")
    if tally.conflicts:
        warnings.append(f"{tally.conflicts} 格在相邻两屏读到的内容不同，记为未知")
    gaps = len(tally.gaps())
    if gaps:
        warnings.append(f"{gaps} 个位置没有找到格子，记为未知")
    unknown = sorted(set(unknown))
    if unknown:
        warnings.append("没有对应编号的食材（记为未知）：" + "、".join(unknown))
    return warnings


def inventory_scan_task(macros: CookingMacros) -> bool:
    """The task ``arrowpetit.next.cooking_inventory_scan`` (registered in ``next.wiring``)."""
    t = CookingText.load()
    pictures = FailurePictures()
    with macros.overlay() as show:
        try:
            scan = scan_inventory(macros, show, MaterialIndex.load(), save=pictures, t=t)
        except MacroFailed as error:
            macros.log(f"库存扫描未完成，没有写入记录：{error}")
            show(f"{t('库存扫描未完成')}\n{t.detail(str(error))}")
            return False
        refusal = write_refusal(scan)
        if refusal:
            macros.log(f"{refusal}。没有写入记录。")
            show(f"{t('库存扫描未完成')}\n{t.detail(refusal, '没有读到任何格子')}")
            return False
        try:
            replace_inventory(scan.key, scan.items, unresolved=scan.unresolved, complete=scan.complete)
        except (CuisineRecordError, OSError) as error:
            macros.log(f"库存写入失败：{error}")
            return False
        account = "当前账号" if scan.key.startswith("CN:") else "默认记录（未识别到账号）"
        if scan.complete:
            summary = f"库存扫描完成：{len(scan.items)} 种食材，已写入{account}的料理记录。"
        else:
            summary = (f"库存扫描只覆盖了列表的一部分：已更新看到的 {len(scan.items)} 种食材，"
                       f"没看到的保留上次的数量并标为未覆盖，已写入{account}的料理记录。")
        warnings = list(scan.warnings)
        if pictures.saved:
            warnings.append(f"没认出的格子截图在 {pictures.relative.as_posix()}")
        macros.log(summary + ("" if not warnings else "注意：" + "；".join(warnings) + "。"))
        if t.words:
            summary = t(account) + " · " + t("inventorySaved" if scan.complete else "inventoryPartial", n=len(scan.items))
        show(summary if scan.complete else f"{summary}\n{t.detail(str(scan.reason))}")
    return True
