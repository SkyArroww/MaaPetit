"""L2 for the backpack (背包): which tab is open, what one cell and the card of an item say, and single
closed-loop actions. The grid of items is in ``bag_grid``, the number on a cell in ``bag_numbers``.

The panel slides in from the right: the open tab's name at the top, tab icons down the right edge,
and four columns of discs that follow a shallow curve. Items have no names there. A stack shows its
number at the lower right of the disc, one item shows none, and 服装 never stacks. In 生物 one to
three small stars at the upper left are the creature's own.

A click on a cell only selects it: a bright ring goes round it, and a card left of the grid shows
its name. Nothing is worn, placed or used by that, only by the buttons further down the card, which
nothing here ever clicks.

Like the album (``l2.album``), everything is measured on the *uniform* picture. The panel hangs on
the right edge; the tab icons and the curve are centred on the height.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re

import cv2
import numpy as np

from arrowpetit.agent.img_types import Frame
from arrowpetit.agent.next.l1 import BasicOps, Command, Observation
from arrowpetit.agent.task_control import TaskStopped
from arrowpetit.agent.zh_text import normalize_zh_ocr

from .album import uniform_picture
from .bag_grid import (
    PANEL,
    ROW_PITCH,
    SAME_CELL,
    BagRow,
    Move,
    bag_rows,
    cell_difference,
    ends_below,
    rest_at_end,
    stands_still,
)
from .bag_numbers import read_number
from .cooking_ingredients import star_mask
from .cooking_inventory import DetectionFailed, StaleBudget
from .item_pictures import CELL, cell_disc


@dataclass(frozen=True)
class BagTab:
    key: str      # its name in the report
    title: str    # its name in the game's title
    y: int        # its icon on a 720 px high picture
    stacks: bool  # an item takes one cell and a number, not a cell for every piece
    stars: bool = False  # its items have stars


BAG_TABS = (  # from the top
    BagTab("consumables", "消耗品", 215, True),
    BagTab("planting", "种植及材料", 273, True),
    BagTab("creatures", "生物", 331, True, stars=True),
    BagTab("clothing", "服装", 389, False),
    BagTab("furniture", "家具", 447, True),
    BagTab("others", "其他", 505, True),
)
TAB_X = 1222

HEADER_ROI = (840, 0, 270, 82)
FOOTER_ROI = (840, 625, 360, 95)
SORT_WORDS = ("默认顺序", "出售价格", "按品质", "按数量", "按获取", "排序")  # the button at the foot of every tab
# 格连商店's page for selling has the same panel. A click on a cell there puts the stack on the list of what to sell.
SHOP_ROI = (20, 0, 220, 65)
SHOP = "格连商店"
HUD_ROI = (950, 0, 330, 120)
HUD_WORDS = ("星湾", "络米足迹", "背包", "街市导览")
ENTRY_ROI = (1060, 0, 220, 110)
ENTRY = "背包"
OPEN_TRIES = 4
TAB_TRIES = 4

# Drags end in a hold, so the list does not run on. Four of its seven or eight rows at a time.
DRAG_X = 1030
DRAG_ROWS = 4
DRAG_DOWN = (520, 520 - round(ROW_PITCH * DRAG_ROWS))
DRAG_UP = (220, 540)
WHEEL_TICKS = 2
WHEEL_STEP = 65  # about as far as a tick moves the list; on 格连商店's page it was 70
# How far off these can be. A drag is lost only at its start; the wheel was never measured on this page.
DRAG_OFF, WHEEL_OFF = ROW_PITCH / 2, ROW_PITCH
# The card: its name and the kind of item below it. The ring round a selected cell, on the cell.
CARD_ROI = (590, 200, 270, 78)
CARD_KIND = 245  # the name is above, the kind of the item below
CARD_LOOKS, CARD_TRIES = 8, 2
RING_COLOUR, RING_DELTA = (226, 254, 254), 14
RING_SHOWN = 0.6  # of it; the cursor may cover some
PARK = (700, 360)  # beside the panel, where the cursor covers no item
_off = np.hypot(*np.mgrid[-34:35, -34:35])
_SELECTED = (_off > 30.5) & (_off < 32.5)
_ringed = np.hypot(*np.mgrid[-CELL // 2:CELL // 2, -CELL // 2:CELL // 2])
_SELECTED_CELL = (_ringed > 30.5) & (_ringed < 32.0)  # what a cell's picture shows of the ring
# The stars of a creature, from the first on, and how many of the 25 pixels there are cream when one
# is: 11 or more for 517 stars on a recording, 2 at most without one. They may stand a little off.
STARS = ((-17, -23), (-23, -17), (-10, -26))
STAR_STEPS = (-1.0, -0.5, 0.0, 0.5, 1.0)
MIN_STAR = 7

SHEET_COLUMNS, SHEET_ROWS = 10, 5  # of the picture kept of cells that could not be named


class BagVision:
    """L2 for the backpack. Holds only an L1 ``BasicOps``."""

    def __init__(self, ops: BasicOps):
        self._ops = ops
        self._wheel = False  # the wheel moved the list when a drag did not

    # ── passthroughs for the layer above ────────────────────────────────
    @property
    def stopped(self) -> bool:
        return self._ops.stopped

    def log(self, text: str) -> None:
        self._ops.log(text)

    def check(self) -> None:
        if self._ops.stopped:
            raise TaskStopped("背包扫描已停止。")

    def account_key(self) -> str | None:
        """The account whose UID the game shows now, or None. The open backpack covers it."""
        self.check()
        return self._ops.account_key(self._ops.observe())

    # ── detections ──────────────────────────────────────────────────────
    @staticmethod
    def _aim(observation: Observation, x: float, y: float) -> tuple[int, int]:
        """A place of the panel (on 1280x720, from the right edge and halfway down), in the capture."""
        sx, sy = observation.scales
        width, height = observation.frame.shape[1], observation.frame.shape[0]
        return round(width - (1280 - x) * sx), round(height / 2 + (y - 360) * sy)

    def _text(self, observation: Observation, roi: tuple[int, int, int, int]) -> str:
        hits = self._ops.read(observation.frame, roi, min_score=0.0, anchor="hud")
        return normalize_zh_ocr("".join(hit.text for hit in hits)).replace(" ", "")

    def _refuse_shop(self, observation: Observation) -> None:
        """Raise on the page of 格连商店. Asked when the panel is open, before every click and move on it."""
        if SHOP in self._text(observation, SHOP_ROI):
            raise DetectionFailed("现在打开的是格连商店的出售页，不能在这里扫描。请关掉商店，回到能走动的主界面，再重试。")

    def is_open(self, observation: Observation) -> bool:
        title = re.sub(r"[^\u4e00-\u9fff]", "", self._text(observation, HEADER_ROI))
        if not any(tab.title == title for tab in BAG_TABS):  # other pages show such words among others
            foot = self._text(observation, FOOTER_ROI)
            if not any(word in foot for word in SORT_WORDS):
                return False
        self._refuse_shop(observation)
        return True

    def on_main_screen(self, observation: Observation) -> bool:
        text = self._text(observation, HUD_ROI)
        return any(word in text for word in HUD_WORDS)

    def shows(self, observation: Observation, tab: BagTab) -> bool:
        return tab.title in self._text(observation, HEADER_ROI)

    def rows(self, observation: Observation) -> list[BagRow]:
        return bag_rows(uniform_picture(observation.frame, observation.scales))

    def at_end(self, observation: Observation, rows: Sequence[BagRow], *, top: bool, stopped: bool) -> bool:
        """Whether the list goes no further up (``top``) or down. A row where a list comes to rest shows that only
        when the last move was ``stopped`` there: by chance about every 14th place looks the same."""
        picture = uniform_picture(observation.frame, observation.scales)
        return ends_below(rows, picture) or stopped and rest_at_end(rows, picture.shape[0], top=top)

    def count(self, cell: Frame, views: Sequence[Frame] = ()) -> int | None:
        """How many the cell says there are, or None when that is not certain. ``views``, all pictures
        taken of the cell, have to agree. One that shows a number counts more than one that shows
        none, where the cursor may cover it; two must show none for a single item, or ``cell`` itself."""
        own = self._number(cell)
        read = [own if view is cell else self._number(view) for view in views]  # ``cell`` is one of them
        said = [number for number in read if number is not None] if read else [own]
        numbers = {number for number in said if number is not None and number > 1}
        if numbers:
            return numbers.pop() if len(numbers) == 1 else None
        return 1 if own == 1 or len(said) > 1 else None

    def _number(self, cell: Frame) -> int | None:
        def read(picture: Frame, part: tuple[int, int, int, int]) -> tuple[str, float]:
            hits = self._ops.read(picture, part, zoom=2.0, min_score=0.0)
            return (hits[0].text.strip(), hits[0].score) if hits else ("", 0.0)

        return read_number(cell, read)

    @staticmethod
    def quality(cell: Frame) -> int:
        """The quality the disc of the cell shows, 1 to 5."""
        return cell_disc(cell)[0]

    @classmethod
    def stars(cls, cell: Frame, views: Sequence[Frame] = ()) -> int:
        """How many stars the cell shows, 1 to 3; 0 when that is not certain. What ``views``, all pictures
        taken of the cell, agree on counts when the cell itself does not tell."""
        own = cls._stars(cell)
        said = {own} if own else {cls._stars(view) for view in views} - {0}
        return said.pop() if len(said) == 1 else 0

    @staticmethod
    def _stars(cell: Frame) -> int:
        """The stars on one picture. 0 for a selected cell as well, whose ring has the colour of the stars
        and passes through them."""
        if star_mask(cell)[_SELECTED_CELL].mean() >= 255 * RING_SHOWN:
            return 0
        pixels, middle = cell.astype(np.float32), CELL // 2
        for count, (x, y) in enumerate(STARS):
            shown = max(cv2.countNonZero(star_mask(
                cv2.getRectSubPix(pixels, (5, 5), (middle + x + dx, middle + y + dy)).round().astype(np.uint8)))
                for dx in STAR_STEPS for dy in STAR_STEPS)
            if shown < MIN_STAR:
                return count
        return len(STARS)

    def keep_cells(self, reason: str, cells: Sequence[Frame], details: dict[str, object]) -> None:
        """Keep a picture of ``cells``, twice as large and row by row, for a later look at them."""
        sheet = np.full((720, 1280, 3), PANEL, np.uint8)
        for index, cell in enumerate(cells[:SHEET_COLUMNS * SHEET_ROWS]):
            row, column = divmod(index, SHEET_COLUMNS)
            size = 2 * CELL
            sheet[row * size:(row + 1) * size, column * size:(column + 1) * size] = cv2.resize(
                cell, (size, size), interpolation=cv2.INTER_NEAREST)
        self._ops.diagnostic("bag_scan", reason, Observation(sheet), details)

    def is_selected(self, observation: Observation, centre: tuple[int, int]) -> bool:
        """Whether the bright ring is round the cell at ``centre`` of the uniform picture."""
        picture = uniform_picture(observation.frame, observation.scales)
        half, (x, y) = _SELECTED.shape[0] // 2, centre
        around = picture[y - half:y + half + 1, x - half:x + half + 1].astype(np.int16)
        if around.shape[:2] != _SELECTED.shape:
            return False
        return bool(np.mean(np.abs(around[_SELECTED] - RING_COLOUR).max(axis=1) < RING_DELTA) >= RING_SHOWN)

    def card(self, observation: Observation, zoom: float = 2.0) -> tuple[str, ...]:
        """What the top of the card says, from above: the item's name, "" when it was not read, then
        its kind. A rare character in a name scores low."""
        x, y, w, h = CARD_ROI
        (left, top), (right, bottom) = self._aim(observation, x, y), self._aim(observation, x + w, y + h)
        # The picture is squeezed: L1 undoes the width of ultrawide screens itself, not the height of 16:10.
        hits = self._ops.read(observation.frame, (left, top, right - left, bottom - top), zoom=zoom,
                              width_scale=observation.scales[1], min_score=0.3)
        placed = sorted((hit.box[1], text) for hit in hits
                        if hit.box is not None and (text := normalize_zh_ocr(hit.text).strip()))
        texts = tuple(text for _, text in placed)
        return ("", *texts) if placed and placed[0][0] >= self._aim(observation, x, CARD_KIND)[1] else texts

    # ── closed-loop actions ─────────────────────────────────────────────
    def read_card(self, centre: tuple[int, int], cell: Frame, zoom: float = 2.0) -> tuple[str, ...]:
        """Select the cell at ``centre`` of the uniform picture and read its card (``card``). One
        that is selected is only read.

        Empty when ``cell`` is not what is there now, or its card did not show. Two looks in a row
        must read the same with the ring round the cell, more of them when it is what the card
        said before."""
        looks = StaleBudget(self._ops, "点开背包里的物品")
        half = CELL // 2
        observation = self._ops.observe()
        before = () if self.is_selected(observation, centre) else self.card(observation, zoom)
        for _ in range(CARD_TRIES):
            while not self.is_selected(observation, centre):
                self.check()
                picture = uniform_picture(observation.frame, observation.scales)
                x, y = centre
                now = picture[y - half:y + half, x - half:x + half]
                if now.shape != cell.shape or cell_difference(now, cell) > SAME_CELL:
                    return ()
                self._refuse_shop(observation)
                sx, sy = observation.scales
                if not self._ops.click(round(x * sx), round(y * sy), post_delay=0.2, basis=observation).stale:
                    break
                observation = looks.look_again()
            same, last = 0, ()
            for _ in range(CARD_LOOKS):
                self.check()
                observation = self._ops.observe()
                texts = self.card(observation, zoom) if self.is_selected(observation, centre) else ()
                same = same + 1 if texts and texts == last else 0
                if same >= (3 if texts == before else 1):
                    return texts
                last = texts
                self._ops.wait(0.12)
        return ()

    def open(self) -> Observation:
        """Open the backpack from the main screen, or go on with an open one."""
        observation = self._ops.observe()
        for attempt in range(OPEN_TRIES):
            self.check()
            if self.is_open(observation):
                return observation
            if not self.on_main_screen(observation):
                self._ops.wait(0.4)  # a page may still be fading over
                observation = self._ops.observe()
                if self.is_open(observation):
                    return observation
                if not self.on_main_screen(observation):
                    raise DetectionFailed("没有找到背包，请在游戏里回到能走动的主界面，或先打开背包，再重试。")
            self._press_entry(observation, by_key=attempt % 2 == 0)
            for _ in range(4):
                self.check()
                observation = self._ops.observe()
                if self.is_open(observation):
                    return observation
                self._ops.wait(0.25)
        raise DetectionFailed("背包没有打开，请先在游戏里打开背包，再重试。")

    def _press_entry(self, observation: Observation, *, by_key: bool) -> None:
        """The backpack key, or its button on the main screen when the key did nothing."""
        if not by_key:
            for hit in self._ops.read(observation.frame, ENTRY_ROI, min_score=0.0, anchor="hud"):
                if hit.box is not None and ENTRY in normalize_zh_ocr(hit.text.replace(" ", "")):
                    x, y, w, h = hit.box
                    self._ops.click(x + w // 2, y + h // 2, post_delay=0.8, basis=observation)
                    return  # sent, uncertain or stale: the next look decides
        self._ops.press("backpack", post_delay=0.8)

    def open_tab(self, tab: BagTab, observation: Observation) -> Observation:
        """Open one tab of the open backpack, and wait until its grid stands still."""
        looks = StaleBudget(self._ops, f"切换到背包的「{tab.title}」")
        tries = 0
        while not self.shows(observation, tab):
            self.check()
            if tries == TAB_TRIES:
                raise DetectionFailed(f"没有找到背包的「{tab.title}」，请确认游戏使用简体中文，并保持背包打开。")
            self._refuse_shop(observation)
            command = self._ops.click(*self._aim(observation, TAB_X, tab.y), post_delay=0.65, basis=observation)
            if command.stale:
                observation = looks.look_again()
                continue
            tries += 1
            observation = self._ops.observe()
        return self.settle()

    def scroll(self, observation: Observation, *, upward: bool, other_way: bool = False) -> Move:
        """Move the list once, by a drag or the wheel. Returns how far that is, in pixels of the uniform
        picture. The caller looks where it ended.

        ``other_way``: the last try moved nothing, so use the way it did not use."""
        looks, wheel = StaleBudget(self._ops, "翻动背包"), self._wheel != other_way
        while True:
            self.check()
            self._refuse_shop(observation)
            command = self._move(observation, upward=upward, wheel=wheel)
            if not command.stale:
                break
            observation = looks.look_again()
        if command.not_sent:
            wheel = not wheel
            command = self._move(self._ops.observe(), upward=upward, wheel=wheel)
            if command.not_sent:
                raise DetectionFailed("翻动背包失败，请确认游戏窗口在前台。")
        start, end = DRAG_UP if upward else DRAG_DOWN
        if wheel:
            return Move(WHEEL_TICKS * WHEEL_STEP * (-1 if upward else 1), WHEEL_OFF)
        return Move(start - end, DRAG_OFF)

    def _move(self, observation: Observation, *, upward: bool, wheel: bool) -> Command:
        if wheel:
            x, y = self._aim(observation, DRAG_X, 360)
            return self._ops.wheel(x, y, dy=120 if upward else -120, ticks=WHEEL_TICKS, basis=observation)
        start, end = (self._aim(observation, DRAG_X, y) for y in (DRAG_UP if upward else DRAG_DOWN))
        return self._ops.drag(start, end, duration_ms=450, end_hold_ms=260, post_delay=0.3, basis=observation)

    def prefer_other_way(self) -> None:
        """The way ``scroll`` was told to try instead moved the list: use it from now on."""
        self._wheel = not self._wheel

    def settle(self) -> Observation:
        """Move the cursor off the grid and wait until the list stands still."""
        observation = self._ops.observe()
        if self._ops.can_move:
            self._ops.move(*self._aim(observation, *PARK), basis=observation)
            observation = self._ops.observe()
        for _ in range(14):
            self.check()
            self._ops.wait(0.12)
            latest = self._ops.observe()
            if self._still(observation, latest):
                return latest
            observation = latest
        return observation

    def _still(self, before: Observation, after: Observation) -> bool:
        a, b = (uniform_picture(seen.frame, seen.scales) for seen in (before, after))
        if a.shape != b.shape:
            raise DetectionFailed("扫描期间游戏窗口尺寸发生变化，请保持窗口大小稳定后重试。")
        return stands_still(a, b)
