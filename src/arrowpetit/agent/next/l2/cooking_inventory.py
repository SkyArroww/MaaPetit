"""L2 cooking-screen detections and the ingredient list's closed-loop actions.

Ported from the stable edition at e13f8338:

- ``recipe_explore``: ``inventory_thumb``, ``tab_position``,
  ``select_inventory_tab``, ``scroll_inventory``, ``visible_count``,
  ``toggle_cooking_mode`` and ``_ExploreSession.free_screen`` / ``is_catalog``.
- ``recipe_vision.inventory``: cell finding, split from identification so that
  cells we cannot name are still counted and reported.

Icon identification, star and digit checks are the pure functions of ``cooking_ingredients``
(``IngredientAtlas.identify``, ``stack_stars``, ``quantity_has_digit``, ``stack_count``,
``minus_centers``).

Every input here is aimed from an observation and names it (``basis``). When L1 refuses one as
stale, the action looks again and decides from the new picture (``StaleBudget``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import cast

import cv2
import numpy as np

from arrowpetit.agent.diagnostics import diagnostic_image
from arrowpetit.agent.game_view import hud_x
from arrowpetit.agent.img_types import Frame

from arrowpetit.agent.next.l1 import BasicOps, Command, Observation
from arrowpetit.agent.next.l1.ops import text_key
from arrowpetit.agent.task_control import TaskStopped

from .cooking_ingredients import (
    INVENTORY_TABS,
    SWATCHES,
    IngredientAtlas,
    category_index,
    minus_centers,
    quantity_has_digit,
    quantity_ink_end,
    stack_count,
    stack_stars,
)
from .cooking_resources import IngredientPictures

# Free cooking: the list area, its scroll track and the category strip (720p panel coordinates).
LIST_AREA = (79, 136, 377, 658)  # left, top, right, bottom
TRACK_X = 385
TRACK_TOP, TRACK_BOTTOM = 140, 616
CLIP_BOTTOM = TRACK_BOTTOM - 16  # a ring reaching below this line is cut by the list's lower edge
STRIP_TOP, STRIP_BOTTOM, STRIP_FIRST, STRIP_STEP = 133, 596, 180, 65
STRIP_REACH = 10  # how far past the strip's edges a selected box may reach
STRIP_ARROW_MARGIN, STRIP_EDGE_MARGIN = 20, 12  # a category this near an arrow, or the strip's plain edge, is out of view
CATEGORY_ROI = (99, 111, 145, 29)
MODE_ROI = (65, 654, 153, 44)  # bottom-left button text, HUD anchored
CATALOG_ROI = (1038, 12, 115, 35)  # 烹饪能力, top right, HUD anchored
EXPLORE_ROI = (128, 14, 96, 28)  # 探索菜肴 over the dish name on the 探索菜肴 page, top left
EXPLORE_BACK = (1220, 39)  # the back arrow of the 探索菜肴 page, top right (x HUD anchored)
TOGGLE_POINT = (36, 34)  # x, distance from the bottom edge
ALL_CATEGORY = "全部"
GIANT_WORDS = ("巨型", "巨大", "特大")

# The list grid (720p panel coordinates), measured on a recording of the 全部 list: four columns,
# rows 171, 241, 310, 380, 449, 519, 589 at the top of the list, rings about 58 px across. The
# list draws stacks between VIEW_TOP and VIEW_BOTTOM; a ring cut there is "clipped" (cell_centers).
COLUMN_X = (136, 204, 272, 340)
COLUMN_PITCH = 68
ROW_PITCH = 69.7
FIRST_ROW_Y = 171  # centre of the first row with the list at its top
RING_RADIUS = 29
# A stack is a disc in its quality's colour. A crab's claws and legs reach over the edge and cut
# the disc into pieces, so its outline is no ring; but a spot of the grid that shows the colour
# along most of the disc's rim, and none of it just outside, holds a stack. On two recordings the
# crabs show 0.75 to 0.88 of the rim, stacks with a selection badge at most 0.6.
RIM_SHARE = 0.68
_RIM_Y, _RIM_X = np.ogrid[-36:37, -36:37]
_RIM_DISTANCE = np.hypot(_RIM_X, _RIM_Y)
RIM = (_RIM_DISTANCE >= RING_RADIUS - 5) & (_RIM_DISTANCE <= RING_RADIUS - 1)
OUTSIDE = (_RIM_DISTANCE >= RING_RADIUS + 2) & (_RIM_DISTANCE <= RING_RADIUS + 6)
VIEW_TOP, VIEW_BOTTOM = 136, 611
# Content height one thumb length moves, measured on recordings: 7.9 to 8.2 px per thumb px
# with a 63 px thumb (a little more than the visible band, which the proportion alone would give).
SCROLL_VIEW = 508
LIST_BACKGROUND = (212, 234, 236)  # BGR of the cream list panel
TRACK_COLOR, THUMB_COLOR = (204, 225, 228), (184, 207, 212)
# Centres of whole rings lie within WHOLE_SPAN of each other. A page move of at most
# WHOLE_SPAN - ROW_PITCH leaves at least one row whole on both pages, so the next page can be
# placed against the one before (``CookingMacros`` aligns them). The drag aims half a row short.
WHOLE_SPAN = VIEW_BOTTOM - VIEW_TOP - 2 * RING_RADIUS
MAX_PAGE_SHIFT = WHOLE_SPAN - ROW_PITCH
PAGE_SHIFT = MAX_PAGE_SHIFT - ROW_PITCH / 2
MIN_THUMB_DRAG = 10  # thumb px: shorter drags may not register


@dataclass(frozen=True)
class ListLayout:
    """Where the stack list sits. Free cooking has it at the constants above; the 探索菜肴 page
    and the cooking screen's slot lists draw the same list with its top ``top`` px
    lower, the band it shows ending ``bottom`` px lower and the scroll track ``track_end`` px
    lower; ``scan_bottom`` is where the thumb search stops and ``strip_end`` how much lower the
    category strip's down arrow sits (screenshots of 2026-12-20: the columns, the row pitch and
    the track column stay; the whole left side moves down, and the strip shows six categories
    and its arrow at 636 where free cooking shows seven and the arrow at 596)."""

    top: int = 0
    bottom: int = 0
    track_end: int = 0
    scan_bottom: int = 657
    strip_end: int = 0

    @property
    def list_area(self) -> tuple[int, int, int, int]:
        left, top, right, bottom = LIST_AREA
        return left, top + self.top, right, bottom + self.bottom

    @property
    def view(self) -> tuple[int, int]:
        return VIEW_TOP + self.top, VIEW_BOTTOM + self.bottom

    @property
    def track(self) -> tuple[int, int]:
        return TRACK_TOP + self.top, TRACK_BOTTOM + self.track_end

    @property
    def clip_bottom(self) -> int:
        return CLIP_BOTTOM + self.bottom

    @property
    def strip(self) -> tuple[int, int, int]:
        """The category strip's top, bottom and first category centre."""
        return STRIP_TOP + self.top, STRIP_BOTTOM + self.strip_end, STRIP_FIRST + self.top

    @property
    def category_roi(self) -> tuple[int, int, int, int]:
        x, y, w, h = CATEGORY_ROI
        return x, y + self.top, w, h

    @property
    def scroll_view(self) -> float:
        """Content one thumb length moves: ``SCROLL_VIEW`` for the band free cooking shows."""
        top, bottom = self.view
        return SCROLL_VIEW * (bottom - top) / (VIEW_BOTTOM - VIEW_TOP)

    @property
    def max_page_shift(self) -> float:
        top, bottom = self.view
        return bottom - top - 2 * RING_RADIUS - ROW_PITCH

    @property
    def page_shift(self) -> float:
        return self.max_page_shift - ROW_PITCH / 2


FREE_LIST = ListLayout()
EXPLORE_LIST = ListLayout(70, 46, 39, 662, 40)
# A slot's list begins where free cooking's does and ends where the 探索菜肴 page's does. With free
# cooking's end a walk may stop a page early, and it never sees the last row.
SLOT_LIST = ListLayout(bottom=46, track_end=39, scan_bottom=662)
# The most units one stack shows. The recorded lists have many stacks at 99 (several
# ingredients) and none above; one unit shows no number at all, so a count drawn on a stack
# is 2 to 99 without a leading zero.
MAX_STACK = 99
SCROLL_METHODS = ("拖动滑块", "滚轮", "前台滚轮", "拖动列表")
# Fresh pictures one action may take after L1 refused its input as stale (``Command.stale``).
STALE_LOOKS = 2
STILL_DELTA = 0.4  # mean change between two pictures of a list that stands still
BADGE_TO_CELL = (-13, 24)  # a stack's centre from its minus badge
DETAIL_NAME_AREA = (422, 193, 655, 231)  # panel corners of the name on the selected stack's card
CARD_LOOKS = 10  # at a stack just clicked, for its badge and its card
TAKE_OUT_TRIES = 3
SAME_STACK = 12  # mean change up to which a spot still shows the stack it showed before
SAME_CENTRE = 20  # px between a stack's centre and the one its badge tells; the next stack is 68 away
# Rare characters of ingredient names, as OCR reads them on the card (女神鸟尾蛤, 彩石鳑鲏, 玫瑰鿕).
MISREAD = str.maketrans("乌螃皱", "鸟鳑鲏", "鿕θ")


def shown_count(text: str) -> int | None:
    """The count a stack's number says, or None when the game never draws that number."""
    if text.isascii() and text.isdecimal() and not text.startswith("0") and 2 <= int(text) <= MAX_STACK:
        return int(text)
    return None


def thumb_step(length: int, layout: ListLayout = FREE_LIST) -> int:
    """How far to drag a thumb ``length`` px long for one page down.

    Aims at ``PAGE_SHIFT`` and drags at least ``MIN_THUMB_DRAG``, but never so far that the
    content could move more than ``MAX_PAGE_SHIFT`` with the thumb read a pixel off: a short
    thumb (a long list) moves a lot of content per pixel."""
    view = layout.scroll_view
    aim = max(MIN_THUMB_DRAG, round(layout.page_shift * length / view))
    return max(1, min(aim, math.floor(layout.max_page_shift * length / view) - 1))


class DetectionFailed(RuntimeError):
    """A closed-loop action could not confirm its result. The message is user-facing."""


class TrayNotEmpty(DetectionFailed):
    """A stack this tool selected may still be in the tray."""


class StaleBudget:
    """The fresh looks one closed-loop action may take after L1 refuses its input as stale.

    A stale refusal sent nothing: the picture the input was aimed from no longer holds (focus
    came back, another component sent an input). The action looks again and decides again from
    the new picture, never from the old coordinates; past the limit it fails like any action
    that could not confirm its result (``DetectionFailed``)."""

    def __init__(self, ops: BasicOps, action: str, limit: int = STALE_LOOKS):
        self._ops = ops
        self._action = action
        self._left = limit

    def look_again(self) -> Observation:
        """A fresh observation to decide from, or ``DetectionFailed`` once the looks are spent."""
        if self._left <= 0:
            raise DetectionFailed(f"{self._action}时画面一再过期（游戏窗口失焦后恢复，或有别的操作），"
                                  "没有按旧画面继续操作。请保持游戏在前台后重试。")
        self._left -= 1
        return self._ops.observe()


RANK_COLOURS = ("白", "蓝", "紫", "金")


@dataclass(frozen=True)
class Cell:
    rank: int  # background colour, an index into RANK_COLOURS
    name: str | None  # ingredient name, None when the icon was not recognised
    stars: int  # 0 when the stack has no star marks
    count: int | None  # None when the number could not be confirmed
    center: tuple[int, int]
    clipped: str | None = None  # "top" or "bottom" when the list edge cuts the stack
    # The stack (80x80, centre at 40,40) when its icon or count was not read; for logs and a second read.
    image: Frame | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class PageCells:
    cells: tuple[Cell, ...]
    selected: int  # stacks already moved to the tray (orange minus badge)


def _mask(image: Frame, low, high) -> Frame:
    return cv2.inRange(image, np.asarray(low, dtype=np.uint8), np.asarray(high, dtype=np.uint8))


def inventory_thumb(panel: Frame, layout: ListLayout = FREE_LIST) -> tuple[int, int] | None:
    """The list's scroll thumb as (top, bottom), or None when no thumb is visible."""
    top, bottom = layout.list_area[1] - 1, layout.scan_bottom
    column = panel[top:bottom, TRACK_X, :3].astype(np.int16)
    target = np.array([184, 207, 212], dtype=np.int16)
    rows = np.flatnonzero(np.max(np.abs(column - target), axis=1) <= 9)
    if len(rows) >= 12 and rows[-1] - rows[0] < len(rows) + 8:
        return int(rows[0]) + top, int(rows[-1]) + top
    return None


def has_empty_track(panel: Frame, layout: ListLayout = FREE_LIST) -> bool:
    track_top, track_bottom = layout.track
    track = panel[track_top + 76:track_bottom + 8, TRACK_X, :3].astype(np.int16)
    return np.count_nonzero(np.max(np.abs(track - TRACK_COLOR), axis=1) <= 3) > 80


def track_absent(panel: Frame, layout: ListLayout = FREE_LIST) -> bool:
    """No scroll track and no thumb anywhere in the track column: a list that fits one screen."""
    track_top, track_bottom = layout.track
    column = panel[track_top - 5:track_bottom + 1, TRACK_X, :3].astype(np.int16)
    track = np.max(np.abs(column - TRACK_COLOR), axis=1) <= 3
    thumb = np.max(np.abs(column - THUMB_COLOR), axis=1) <= 9
    return int(np.count_nonzero(track | thumb)) < 6


def blank(panel: Frame, left: int, top: int, right: int, bottom: int) -> bool:
    """Only plain list background in the box (panel coordinates)."""
    box = panel[max(top, 0):bottom, max(left, 0):right, :3].astype(np.int16)
    if box.size == 0:
        return False
    plain = np.max(np.abs(box - LIST_BACKGROUND), axis=2) <= 12
    return float(plain.mean()) >= 0.98


def badges(panel: Frame, layout: ListLayout = FREE_LIST) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """(minus button, its stack's centre) for every stack in use, in panel coordinates."""
    left, top, right, bottom = layout.list_area
    return [((left + 20 + x, top + y), (left + 20 + x + BADGE_TO_CELL[0], top + y + BADGE_TO_CELL[1]))
            for x, y in minus_centers(panel[top:bottom, left + 20:right + 1])]


def grid_column(x: float) -> int | None:
    """The list column (0 to 3) a stack centre sits in, or None when it is off the grid."""
    column = round((x - COLUMN_X[0]) / COLUMN_PITCH)
    if 0 <= column < len(COLUMN_X) and abs(x - COLUMN_X[column]) <= 14:
        return column
    return None


def grid_row(y: float, reference: float) -> int | None:
    """Rows below the row centred at ``reference`` (negative above), or None between rows."""
    rows = (y - reference) / ROW_PITCH
    return round(rows) if abs(rows - round(rows)) <= 0.3 else None


def strip_icons(panel: Frame, layout: ListLayout = FREE_LIST) -> list[int]:
    """Centres of the category icons drawn on the strip, top to bottom.

    Every icon stands out from the cream list background; a run of such rows at least 12 px tall
    is one icon. The 探索菜肴 page of 2026-12-20 16:21 showed seven of the eight categories
    (水果类 to 其他, 全部 scrolled out above) at 222, 286, ... 610 and no arrows."""
    strip_top, strip_bottom, _ = layout.strip
    top = max(0, strip_top - 40)
    band = panel[top:strip_bottom, 45:85].astype(np.int16)
    differs = np.abs(band - np.array(LIST_BACKGROUND, np.int16)).max(axis=2) > 45
    rows = (differs.sum(axis=1) > 4).tolist() + [False]
    centres: list[int] = []
    start = None
    for y, on in enumerate(rows):
        if on and start is None:
            start = y
        elif not on and start is not None:
            if y - start >= 12:
                centres.append(top + (start + y - 1) // 2)
            start = None
    return centres


def strip_position(panel: Frame, current: int | None, target: int,
                   layout: ListLayout = FREE_LIST) -> tuple[int, bool] | None:
    """Return (y, is_arrow) on the category strip, in panel coordinates (``tab_position``, free mode)."""
    strip_top, strip_bottom, strip_first = layout.strip

    def arrow(y: int) -> bool:
        hsv = cv2.cvtColor(panel[y - 8:y + 8, 56:76], cv2.COLOR_BGR2HSV)
        return cv2.countNonZero(_mask(hsv, (15, 32, 215), (42, 255, 255))) >= 90

    up, down = arrow(strip_top), arrow(strip_bottom)
    first = strip_first
    if up and not down:
        first = strip_bottom - 29 - 7 * STRIP_STEP
    selected = False
    if current is not None:
        # The selected box of a category at the strip's edge reaches a little past it (the
        # 探索菜肴 page draws 水果类 at 222, its box from 198, with the strip from 203).
        top = max(0, strip_top - STRIP_REACH)
        mask = _mask(panel[top:strip_bottom + STRIP_REACH, 33:95], (0, 30, 55), (75, 94, 123))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if 44 <= w <= 55 and 44 <= h <= 55 and abs(x + w // 2 - 31) <= 4:
                first = top + y + h // 2 - current * STRIP_STEP
                selected = True
                break
    if not selected and not up and not down and current in (0, len(INVENTORY_TABS) - 1):
        # The strip scrolls without arrows and the selected category is out of view. With one
        # category hidden that can only mean the strip sits at its other end: 全部 selected and
        # out of view shows 水果类 at the top, 其他 out of view shows 全部 there.
        icons = strip_icons(panel, layout)
        steps = [b - a for a, b in zip(icons, icons[1:])]
        if len(icons) == len(INVENTORY_TABS) - 1 and all(abs(step - STRIP_STEP) <= 8 for step in steps):
            shown = target - (1 if current == 0 else 0)
            if 0 <= shown < len(icons):
                return icons[shown], False
            # The hidden one: scroll the strip toward it (the caller drags it like an arrow).
            return (strip_top, True) if shown < 0 else (strip_bottom, True)
    y = first + target * STRIP_STEP
    # Out of view: scroll toward it, by its arrow or, on a strip without arrows (the 探索菜肴
    # page), by dragging the strip (the caller drags for both). A category under an arrow cannot
    # be clicked; without one the strip ends at its own edge.
    if y < strip_top + (STRIP_ARROW_MARGIN if up else STRIP_EDGE_MARGIN):
        return strip_top, True
    if y > strip_bottom - (STRIP_ARROW_MARGIN if down else STRIP_EDGE_MARGIN):
        return strip_bottom, True
    return y, False


def _swatch_mask(area: Frame, rank: int) -> Frame:
    """Where the picture shows the disc colour of one quality."""
    color = SWATCHES[rank]
    mask = _mask(area, tuple(v - 20 for v in color), tuple(v + 20 for v in color))
    if rank == 0:
        # A dimmed cream panel can enter the white stack's RGB range.
        mask[cv2.subtract(area[:, :, 2], area[:, :, 0]) > 18] = 0
    return mask


def _covered_rings(panel: Frame, rings: Sequence[tuple[int, tuple[int, int], str | None]],
                   layout: ListLayout) -> list[tuple[int, tuple[int, int], str | None]]:
    """Whole stacks at the grid's free spots whose icon cuts the ring (``RIM_SHARE``).

    The rings already found say where the grid is; without two that agree nothing is looked for.
    A cut rim fits several places a pixel or two apart, and the star marks are read at fixed
    distances from the centre, so the centre given is the grid's, not the best fit.
    """
    whole = [(center, column) for _, center, clipped in rings
             if clipped is None and (column := grid_column(center[0])) is not None]
    if len(whole) < 2:
        return []
    start = whole[0][0][1]
    offsets = [(center[1] - start + ROW_PITCH / 2) % ROW_PITCH - ROW_PITCH / 2 for center, _ in whole]
    middle = float(np.median(offsets))
    if sum(abs(offset - middle) <= 3 for offset in offsets) < max(2, len(whole) / 2):
        return []
    right = float(np.median([center[0] - COLUMN_X[column] for center, column in whole]))
    top, bottom = layout.view
    first = start + middle
    first -= math.floor((first - top - RING_RADIUS) / ROW_PITCH) * ROW_PITCH
    masks = [_swatch_mask(panel, rank) > 0 for rank in range(len(SWATCHES))]
    height, width = panel.shape[:2]
    reach = RIM.shape[0] // 2
    found: list[tuple[int, tuple[int, int], str | None]] = []
    for row in range(math.floor((bottom - RING_RADIUS - first) / ROW_PITCH) + 1):
        y = round(first + row * ROW_PITCH)
        for column_x in COLUMN_X:
            x = round(column_x + right)
            if any(abs(center[0] - x) <= 14 and abs(center[1] - y) <= 14 for _, center, _ in rings):
                continue
            best: tuple[float, int] | None = None
            for rank, mask in enumerate(masks):
                for u in range(x - 1, x + 2):
                    for v in range(y - 1, y + 2):
                        if not (reach <= u < width - reach and reach <= v < height - reach):
                            continue
                        spot = mask[v - reach:v + reach + 1, u - reach:u + reach + 1]
                        share = float(spot[RIM].mean())
                        if (best is None or share > best[0]) and share >= RIM_SHARE and spot[OUTSIDE].mean() <= 0.1:
                            best = share, rank
            if best is not None:
                found.append((best[1], (x, y), None))
    return found


def cell_centers(panel: Frame, layout: ListLayout = FREE_LIST) -> list[tuple[int, tuple[int, int], str | None]]:
    """Every stack ring in the list as (rank, centre, clipped), whatever its icon.

    ``clipped`` is "top" or "bottom" when the list edge cuts the ring by four pixels or more.
    """
    left, top, right, bottom = layout.list_area
    area = panel[top:bottom, left:right]
    found: list[tuple[int, tuple[int, int], str | None]] = []
    for rank in range(len(SWATCHES)):
        mask = _swatch_mask(area, rank)
        # Antennae and claws split the ring. Bridge small gaps, then fit the outer arc.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (36 <= min(w, h) and 53 <= max(w, h) <= 62):
                continue
            if min(w, h) < 55 or abs(w - h) > 3:
                (cx, cy), radius = cv2.minEnclosingCircle(contour)
                if not (27 <= radius <= 31 and 27 <= cx <= area.shape[1] - 27 and 27 <= cy <= area.shape[0] - 27):
                    continue
                # The last row may lose a few pixels along its bottom edge.
                if w >= 55 and h < w and abs(y + radius - cy) <= 1.5:
                    cx, cy = x + w // 2, y + round(radius)
                center = (left + round(cx), top + round(cy))
            else:
                center = (left + x + w // 2, top + y + h // 2)
            clipped = None
            if h <= w - 4:
                if y <= 1:
                    clipped = "top"
                elif top + y + h >= layout.clip_bottom:
                    clipped = "bottom"
            if not any(abs(center[0] - u) < 12 and abs(center[1] - v) < 12 for _, (u, v), _ in found):
                found.append((rank, center, clipped))
    found += _covered_rings(panel, found, layout)
    return sorted(found, key=lambda item: (item[1][1] // 20, item[1][0]))


def _atlas_name(atlas: IngredientAtlas, image: Frame, center: tuple[float, float], color) -> str | None:
    return cast(str | None, atlas.identify(image, center, color))


def identify(panel: Frame, atlas: IngredientAtlas, center: tuple[int, int], rank: int) -> str | None:
    color = SWATCHES[rank]
    name = _atlas_name(atlas, panel, center, color)
    if name is None:
        # Artwork can sit below the ring centre.
        name = _atlas_name(atlas, panel, (center[0], center[1] + 2), color)
    if name is None:
        name = _offset_icon(panel, atlas, center, color)
    if name is None or any(word in name for word in GIANT_WORDS):
        return None
    return name


def _offset_icon(panel: Frame, atlas: IngredientAtlas, center: tuple[int, int], color) -> str | None:
    # recipe_vision._offset_icon: only the artwork sample moves, never the click/OCR centre.
    x, y = center
    matches: list[tuple[str, int, int]] = []
    for dx, dy in ((-1, 0), (1, 0), (-2, 0), (2, 0), (0, -1), (0, -2), (0, 1), (-1, 1), (1, 1), (-1, -1), (1, -1)):
        name = _atlas_name(atlas, panel, (x + dx, y + dy), color)
        if name is not None:
            matches.append((name, dx, dy))
    if not matches:
        return None
    name, dx, dy = matches[0]
    if len(matches) >= 2:
        return name if all(hit[0] == name for hit in matches) else None
    if abs(dx) + abs(dy) != 1:
        return None
    for step in (0.5, 1.5):
        patch = cv2.getRectSubPix(panel, (67, 67), (x + step * dx, y + step * dy))
        if _atlas_name(atlas, patch, (33, 33), color) != name:
            return None
    return name


class RankMatcher:
    """Second look at a stack the strict atlas match left unnamed.

    The cooking list draws a thick dark outline that the atlas icons lack, so pale or busy
    icons (红衫鱼, 罗非鱼, 胡萝卜, the 风铃草 colours) can miss the strict thresholds. Here a
    stack is compared only with the ingredients it can be: the same rarity as its background,
    and, when 万象收藏 was synced, ones the account has collected. The comparison uses the
    icon minus the background, skips the star and count corners, and needs a clear lead
    over the runner-up.
    """

    MIN_SIMILARITY = 0.5
    MIN_LEAD = 0.04
    SIDES = range(50, 68, 2)
    OFFSETS = ((0, 0), (0, 2), (0, -2), (2, 0), (-2, 0), (0, 4))

    def __init__(self, names: Sequence[str], icons: Frame, candidates: Mapping[int, Collection[str]]):
        weight = np.ones((24, 24, 1), np.float32)
        weight[15:, 14:] = 0  # count digits
        weight[:5, :9] = 0  # star marks
        self._weight = weight
        self._ranks: dict[int, tuple[list[str], Frame, Frame]] = {}
        for rank, color in enumerate(SWATCHES):
            allowed = candidates.get(rank, ())
            index = [i for i, name in enumerate(names)
                     if name in allowed and not any(word in name for word in GIANT_WORDS)]
            if len(index) < 2:
                continue  # a lone candidate has no runner-up to lead
            background = np.asarray(color, np.float32)
            rgba = icons[index].astype(np.float32)
            alpha = rgba[..., 3:] / 255
            composite = rgba[..., :3] * alpha + background * (1 - alpha)
            small = np.stack([cv2.resize(icon, (24, 24), interpolation=cv2.INTER_AREA) for icon in composite])
            vectors = ((small - background) * weight).reshape(len(index), -1)
            self._ranks[rank] = ([names[i] for i in index], vectors, np.linalg.norm(vectors, axis=1))

    def identify(self, panel: Frame, center: tuple[int, int], rank: int) -> str | None:
        entry = self._ranks.get(rank)
        if entry is None:
            return None
        names, vectors, norms = entry
        background = np.asarray(SWATCHES[rank], np.float32)
        best = np.full(len(names), -np.inf, np.float32)
        x, y = center
        for side in self.SIDES:
            half = side // 2
            for dx, dy in self.OFFSETS:
                crop = panel[y + dy - half:y + dy + half, x + dx - half:x + dx + half]
                if crop.shape[:2] != (side, side):
                    continue
                sample = cv2.resize(crop.astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA)
                vector = ((sample - background) * self._weight).reshape(-1)
                length = float(np.linalg.norm(vector))
                if length:
                    best = np.maximum(best, vectors @ vector / (norms * length + 1e-6))
        first, second = np.argsort(-best)[:2]
        if best[first] < self.MIN_SIMILARITY or best[first] - best[second] < self.MIN_LEAD:
            return None
        return names[int(first)]


CROP = 40  # half-size of a stack crop


def stack_crop(panel: Frame, center: tuple[int, int]) -> Frame:
    """An 80x80 crop around a stack. Nothing is masked: the list shows no UID, and the scan
    reads the counts from these crops."""
    x, y = center
    image, _ = diagnostic_image(panel, roi=(x - CROP, y - CROP, 2 * CROP, 2 * CROP), full_frame=False)
    return image


class DigitReader:
    """Reads a stack count from digit shapes this scan already read without doubt.

    OCR can fail when a fin or a leg overlaps the count, or read the overlap as a digit. The
    game draws counts at fixed spots: one digit centred 19.5 px right of the ring centre, two
    digits at 14 and 22, all 16.5 px below it. Each digit's look is learned from stacks OCR
    read cleanly in this scan, then compared there. It answers only when all ten digits were
    learned and the match is clear.
    """

    WIDTH, HEIGHT = 10, 14
    CENTER_Y, SINGLE, TENS, UNITS = 16.5, 19.5, 14.0, 22.0
    MIN_SAMPLES, MAX_SAMPLES = 2, 40

    def __init__(self) -> None:
        self._samples: dict[str, list[Frame]] = defaultdict(list)
        self._templates: dict[str, Frame] | None = None

    def _patch(self, gray: Frame, dx: float, dy: float = 0.0) -> Frame:
        return cv2.getRectSubPix(gray, (self.WIDTH, self.HEIGHT), (CROP + dx, CROP + self.CENTER_Y + dy))

    @staticmethod
    def _gray(crop: Frame) -> Frame:
        return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def learn(self, crop: Frame, count: int) -> None:
        digits = str(count)
        if shown_count(digits) is None:
            return  # no stack shows this number: a misread, not a sample
        gray = self._gray(crop)
        spots = (self.SINGLE,) if len(digits) == 1 else (self.TENS, self.UNITS)
        for digit, spot in zip(digits, spots):
            samples = self._samples[digit]
            if len(samples) < self.MAX_SAMPLES:
                samples.append(self._patch(gray, spot))
                self._templates = None

    def ready(self) -> bool:
        return all(len(self._samples[str(d)]) >= self.MIN_SAMPLES for d in range(10))

    def _best(self, gray: Frame, spot: float) -> tuple[str, float]:
        if self._templates is None:
            self._templates = {d: np.median(np.stack(v), axis=0) for d, v in self._samples.items()}
        best = ("", -1.0)
        for dx in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for dy in (-1.0, 0.0, 1.0):
                patch = self._patch(gray, spot + dx, dy)
                patch = patch - patch.mean()
                norm = float(np.linalg.norm(patch))
                if not norm:
                    continue
                for digit, template in self._templates.items():
                    centred = template - template.mean()
                    score = float((patch * centred).sum() / (norm * np.linalg.norm(centred) + 1e-6))
                    if score > best[1]:
                        best = (digit, score)
        return best

    def read(self, crop: Frame, has_digit: bool | None) -> int | None:
        """The count, 1 for a stack with no digits, or None when unsure.

        A reading the game never draws (a leading zero, a lone 0 or 1) is a misread: None."""
        if not self.ready():
            return None
        gray = self._gray(crop)
        single, single_score = self._best(gray, self.SINGLE)
        tens, tens_score = self._best(gray, self.TENS)
        units, units_score = self._best(gray, self.UNITS)
        if tens_score >= 0.65 and units_score >= 0.65:
            return shown_count(tens + units)
        if single_score >= 0.8 and tens_score < 0.55:
            return shown_count(single)
        # Single items show no number. Only when nothing there looks like a digit.
        if has_digit is not True and single_score < 0.68 and tens_score < 0.5 and units_score < 0.68:
            return 1
        return None


class CookingInventoryVision:
    """L2 for the cooking screens' ingredient list. Holds an L1 ``BasicOps`` and the shared,
    read-only ingredient pictures (``cooking_resources.ingredient_pictures``)."""

    def __init__(self, ops: BasicOps, pictures: IngredientPictures):
        self._ops = ops
        self._pictures = pictures
        self._matcher: RankMatcher | None = None
        self._digits = DigitReader()
        self._scroll_method: str | None = None  # the way that last moved the list
        self.layout = FREE_LIST  # where the list sits: free cooking, the 探索菜肴 page or a slot's list

    def set_candidates(self, candidates: Mapping[int, Collection[str]] | None) -> None:
        """Names a stack of each background rank can be. Enables ``RankMatcher`` for unnamed stacks."""
        pictures = self._pictures
        self._matcher = RankMatcher(pictures.names, pictures.icons, candidates) if candidates is not None else None

    # ── passthroughs for the layer above ────────────────────────────────
    @property
    def stopped(self) -> bool:
        return self._ops.stopped

    def observe(self) -> Observation:
        return self._ops.observe()

    def wait(self, seconds: float) -> None:
        self._ops.wait(seconds)

    def log(self, text: str) -> None:
        self._ops.log(text)

    def overlay(self):
        return self._ops.overlay()

    def account_key(self, observation: Observation) -> str | None:
        return self._ops.account_key(observation)

    # ── detections ──────────────────────────────────────────────────────
    def _text(self, observation: Observation, roi: tuple[int, int, int, int], *, hud: str | None = None) -> list[str]:
        """OCR a reference ROI; ``hud`` is "bottom_left" or "top_right" for HUD-anchored text."""
        x, y, w, h = roi
        sx, sy = observation.scales
        if hud == "bottom_left":
            # x from the left edge, y from the bottom edge.
            roi = (round(x * sx), 720 - round((720 - y) * sy), round(w * sx), round(h * sy))
        elif hud == "top_right":
            # x from the right edge (``hud_x``), y from the top edge.
            roi = (hud_x(x, sx), round(y * sy), round(w * sx), round(h * sy))
        elif hud == "top_left":
            roi = (round(x * sx), round(y * sy), round(w * sx), round(h * sy))
        return [text_key(hit.text) for hit in self._ops.read(observation.frame, roi)]

    def mode(self, observation: Observation) -> str | None:
        """``"free"`` in free cooking, ``"catalog"`` on the recipe list, ``"explore"`` on the
        探索菜肴 page of a dish, else None."""
        texts = self._text(observation, MODE_ROI, hud="bottom_left")
        if any("退出自由烹饪" in text for text in texts):
            return "free"
        if any("自由烹饪" in text for text in texts) or any(
                "烹饪能力" in text for text in self._text(observation, CATALOG_ROI, hud="top_right")):
            return "catalog"
        if any("探索菜肴" in text for text in self._text(observation, EXPLORE_ROI, hud="top_left")):
            return "explore"
        return None

    def category(self, observation: Observation) -> str:
        hits = self._ops.read(observation.panel(), self.layout.category_roi, zoom=2.0,
                              width_scale=observation.scales[0])
        return next((text_key(hit.text) for hit in hits), "")

    def thumb(self, observation: Observation) -> tuple[int, int] | None:
        return inventory_thumb(observation.panel(), self.layout)

    @staticmethod
    def content_shift(before: tuple[int, int], after: tuple[int, int]) -> float:
        """How far the list content moved up (panel px) for a thumb move, by proportion.

        One thumb length moves the content by about ``SCROLL_VIEW``. Only an estimate, coarse
        by a thumb pixel at each end: the layer above checks it against the stacks themselves.
        """
        length = before[1] - before[0] + 1
        return (after[0] - before[0]) * SCROLL_VIEW / max(length, 1)

    def fits_one_screen(self, observation: Observation, cells: Sequence[Cell]) -> bool:
        """Positive evidence that a list without a scroll thumb shows all of itself.

        All of: no track or thumb at all; no stack cut by the list edges; plain background right
        of the last stack and for a whole row below the lowest one (or across the whole list
        when there is no stack). One missing piece is not proof, so the answer is False.
        """
        panel = observation.panel()
        if inventory_thumb(panel, self.layout) is not None or not track_absent(panel, self.layout):
            return False
        if any(cell.clipped for cell in cells):
            return False
        # The four columns only: the category strip reaches into LIST_AREA on the left.
        left, right = COLUMN_X[0] - RING_RADIUS - 6, COLUMN_X[-1] + RING_RADIUS + 6
        view_top, view_bottom = self.layout.view
        if not cells:
            return blank(panel, left, view_top, right, view_bottom)
        last = max(cells, key=lambda cell: (cell.center[1] // 20, cell.center[0]))
        x, y = last.center
        below = y + RING_RADIUS + 4
        if not (below + ROW_PITCH <= view_bottom and blank(panel, left, below, right, round(below + ROW_PITCH))):
            return False
        # A last row that fills all four columns leaves no room on the right to look at.
        return grid_column(x) == len(COLUMN_X) - 1 or blank(panel, x + RING_RADIUS + 4, y - RING_RADIUS, right, y + RING_RADIUS)

    def _count(self, panel: Frame, center: tuple[int, int], width_scale: float) -> tuple[int | None, bool | None, bool]:
        """Stack size, the no-digit check and whether OCR read the number outright.

        A stack with no ink where every count ends is a single item. Check that first: OCR
        can read a crab leg in the count area as a digit.
        """

        texts: list[str] = []

        def read(image: Frame, roi: tuple[int, int, int, int]) -> str:
            hits = self._ops.read(image, roi, zoom=2.0, width_scale=width_scale)
            texts.append(next((text_key(hit.text) for hit in hits), ""))
            return texts[-1]

        has_digit = cast(bool | None, quantity_has_digit(panel, center))
        if has_digit is False:
            return 1, has_digit, False
        count = int(stack_count(panel, center, read, unreadable=-1))
        # A number no stack shows (0, 1, a leading zero, more than MAX_STACK) is a misread.
        cut = False  # OCR gave one digit of two
        if count >= 0 and shown_count(texts[-1]) == count:
            end = quantity_ink_end(panel, center)
            if end is not None and count >= 10 and end <= 22 and count % 10 != 1:
                # The ink ends where a single digit does: what reads as the tens is a leg or a claw.
                x, y = center
                units = shown_count(read(panel, (x + 13, y + 8, 20, 18)))
                return (units if units == count % 10 else None), has_digit, False
            cut = end is not None and count < 10 and end >= 23  # the ink goes on to where two digits end
            if not cut:
                return count, has_digit, True
        if has_digit is None:
            return None, has_digit, False
        # The icon can intrude on the crop. Keep the tens digit and need two crops to agree.
        x, y = center
        first = read(panel, (x + 11, y + 8, 22, 18))
        value = shown_count(first)
        if value is not None and not (cut and value < 10) and first == read(panel, (x + 12, y + 8, 21, 18)):
            return value, has_digit, False
        return None, has_digit, False

    def count_at(self, panel: Frame, center: tuple[int, int], width_scale: float) -> int | None:
        """Units in the stack at ``center`` (panel coordinates), or None when unreadable."""
        count, has_digit, _ = self._count(panel, center, width_scale)
        if count is None:
            count = self.read_count(stack_crop(panel, center))
        return count

    def read_count(self, image: Frame) -> int | None:
        """Second read of a stack OCR could not count, from the digits learned so far (``DigitReader``)."""
        return self._digits.read(image, cast(bool | None, quantity_has_digit(image, (CROP, CROP))))

    def cells(self, observation: Observation) -> PageCells:
        panel = observation.panel()
        selected = len(badges(panel, self.layout))
        cells = []
        for rank, center, clipped in cell_centers(panel, self.layout):
            if self._ops.stopped:
                raise TaskStopped("任务已停止")  # never hand back half a page as if it were whole
            name = identify(panel, self._pictures.atlas, center, rank)
            if name is None and self._matcher is not None and not clipped:
                name = self._matcher.identify(panel, center, rank)
            stars = stack_stars(panel, center)
            count, has_digit, by_ocr = self._count(panel, center, observation.scales[0])
            image = None
            if not clipped and (by_ocr and has_digit or name is None or count is None):
                image = stack_crop(panel, center)
                if by_ocr and has_digit and count is not None:
                    self._digits.learn(image, count)
                    if name is not None:
                        image = None  # read cleanly: nothing to show or reread
            cells.append(Cell(rank, name, stars, count, center, clipped, image))
        return PageCells(tuple(cells), selected)

    def card_name(self, observation: Observation) -> str:
        """The name on the card of the stack just selected, as ``text_key`` gives it; "" without one."""
        (left, top), (right, bottom) = (observation.panel_point(*DETAIL_NAME_AREA[i:i + 2]) for i in (0, 2))
        sx, sy = observation.scales
        hits = self._ops.read(observation.frame, (left, top, right - left, bottom - top), zoom=2.0,
                              width_scale=sy / sx, min_score=0.3)
        return next((key for hit in hits if (key := text_key(hit.text))), "")

    # ── commands and closed-loop actions ───────────────────────────────
    def _check(self) -> None:
        if self._ops.stopped:
            raise TaskStopped("任务已停止")

    def read_card(self, observation: Observation, cell: Cell,
                  names: Collection[str]) -> tuple[str | None, str, Observation]:
        """Select the whole stack ``cell`` of ``observation``, read its name on the card that opens,
        and take it out of the tray again with the minus on it: nothing is used. Nothing may be in
        the tray before.

        Gives the name when two looks running read the same one of ``names``, what was read last
        (``card_name``), and a picture with nothing selected to go on from. The card is this
        stack's when the only minus in the list is the one on it; with a minus anywhere else the
        click went to another stack, and nothing is told about this one. A stack the tool does not
        take gets no minus; its card counts only when it says something else than before the click.
        With a minus, a card that still says the same is looked at for longer: the minus can show
        before the card changes. Raises ``DetectionFailed`` when nothing was clicked, and
        ``TrayNotEmpty`` when the stack may still be in the tray."""
        x, y = cell.center
        around = slice(y - RING_RADIUS, y + RING_RADIUS), slice(x - RING_RADIUS, x + RING_RADIUS)
        picture = observation.panel()[around]
        before = self.card_name(observation)
        looks = StaleBudget(self._ops, "点开食材")
        self._check()
        while self._ops.click(*observation.panel_point(x, y), post_delay=0.2, basis=observation).stale:
            observation = looks.look_again()
            if cv2.absdiff(observation.panel()[around], picture).mean() > SAME_STACK:
                return None, "", observation
            self._check()
        known = {text_key(name).translate(MISREAD): name for name in names}
        selected, astray, name, last = False, False, None, ""
        for _ in range(CARD_LOOKS):
            self._check()
            observation = self._ops.observe()
            text = self.card_name(observation)
            used = [centre for _, centre in badges(observation.panel(), self.layout)]
            selected = selected or bool(used)
            astray = len(used) > 1 or any(max(abs(a - x), abs(b - y)) > SAME_CENTRE for a, b in used)
            if astray:
                break
            name = known.get(text.translate(MISREAD)) if text == last else None
            last = text
            if selected and name is not None and text != before:
                break
            self._ops.wait(0.12)
        if selected:
            try:
                observation = self._empty_tray(observation)
            except DetectionFailed as error:
                raise TrayNotEmpty(f"{error}请手动清空托盘后再扫描。") from error
        if astray:
            self._ops.log("点开时选中的是别的格子，已取出来，这一格不记名字。")
            return None, "", observation
        if not selected and last == before:
            name = None
        return name, last, observation

    def _empty_tray(self, observation: Observation) -> Observation:
        """Click the minus on the list's stacks until two looks running show none."""
        looks = StaleBudget(self._ops, "取出托盘里的食材")
        for _ in range(TAKE_OUT_TRIES):
            found = badges(observation.panel(), self.layout)
            if found:
                self._check()
                while found and self._ops.click(*observation.panel_point(*found[0][0]), post_delay=0.2,
                                                basis=observation).stale:
                    observation = looks.look_again()
                    found = badges(observation.panel(), self.layout)
                    self._check()
                self._uncover()
            clear = 0
            for _ in range(6):
                self._check()
                observation = self._ops.observe()
                clear = 0 if badges(observation.panel(), self.layout) else clear + 1
                if clear == 2:
                    return observation
                self._ops.wait(0.12)
        raise DetectionFailed("点开的食材没能从托盘里取出来。")

    def _uncover(self) -> None:
        """Move the cursor from a minus it hides, and off the stacks, to the list's header."""
        if self._ops.can_move:
            observation = self._ops.observe()
            self._ops.move(*observation.panel_point(*self.layout.category_roi[:2]), basis=observation)

    def toggle_mode(self, observation: Observation) -> Command:
        """Click the bottom-left mode button seen on ``observation``; ``stale`` when that picture
        no longer holds (nothing sent: look again before deciding)."""
        return self._ops.click(*observation.hud_point(*TOGGLE_POINT), basis=observation)

    def leave_explore(self, observation: Observation) -> Command:
        """Click the back arrow of the 探索菜肴 page seen on ``observation``."""
        sx, sy = observation.scales
        return self._ops.click(hud_x(EXPLORE_BACK[0], sx), round(EXPLORE_BACK[1] * sy), basis=observation)

    def select_category(self, target: int, label: str) -> Observation:
        """Click a category on the strip until its label shows (``select_inventory_tab``, free mode)."""
        def shows(read: str) -> bool:
            # The header can come back with a stray mark after the label (an underline as "_").
            return bool(read) and (read == text_key(label) or text_key(label) in read)

        observation = self._ops.observe()
        looks = StaleBudget(self._ops, f"切换到「{label}」")
        attempt = 0
        while attempt < 5:
            current_label = self.category(observation)
            if shows(current_label):
                return observation
            current = category_index(current_label)
            point = strip_position(observation.panel(), current, target, self.layout)
            if self._ops.stopped:
                raise TaskStopped("任务已停止")
            if point is None:
                break
            y, is_arrow = point
            if is_arrow:
                direction = 1 if y < 300 else -1
                command = self._ops.drag(observation.panel_point(64, 390),
                                         observation.panel_point(64, 390 + direction * 178),
                                         duration_ms=265, end_hold_ms=110, basis=observation)
                if command.stale:
                    observation = looks.look_again()
                    continue
                attempt += 1
                observation = self._ops.observe()
                continue
            x, y = observation.panel_point(63, y)
            if attempt % 2:
                # Every other try goes through the foreground click (the stable edition's retry).
                command = self._ops.native_click(x, y, basis=observation)
                if command.stale:
                    observation = looks.look_again()
                    continue
                if command.uncertain:
                    # It may have landed: click again only if the header shows it did not, and aim
                    # that click from the picture that shows it.
                    observation = self._ops.observe()
                    point = strip_position(observation.panel(), current, target, self.layout)
                    if self.category(observation) != current_label or point is None or point[1]:
                        attempt += 1
                        continue  # something changed: decide again from this picture
                    x, y = observation.panel_point(63, point[0])
                if not command.sent:
                    if self._ops.stopped:
                        raise TaskStopped("任务已停止")
                    command = self._ops.click(x, y, basis=observation)
            else:
                command = self._ops.click(x, y, basis=observation)
            if command.stale:
                observation = looks.look_again()
                continue
            attempt += 1
            observation = self._ops.observe()
            if shows(self.category(observation)):
                return observation
            self._ops.wait(0.2)
            observation = self._ops.observe()
        if shows(self.category(observation)):
            return observation
        raise DetectionFailed(f"未能切换到「{label}」，当前识别为「{self.category(observation) or '无'}」。")

    def _scroll_gesture(self, method: str, basis: Observation, thumb: tuple[int, int], upward: bool) -> Command:
        """One way to move the list a page, aimed from ``basis`` (whose thumb is ``thumb``)."""
        top, bottom = thumb
        mid = (top + bottom) // 2
        track_top, track_bottom = self.layout.track
        end = track_top - 5 if upward else min(track_bottom, mid + thumb_step(bottom - top + 1, self.layout))
        dy = 120 if upward else -120
        # Three ticks: the stable edition's four keep a row of overlap, not a whole row on both pages.
        ticks = 8 if upward else 3
        point = basis.panel_point(204, 382)
        if method == "拖动滑块":
            return self._ops.drag(basis.panel_point(TRACK_X, mid), basis.panel_point(TRACK_X, end),
                                  duration_ms=450, basis=basis)
        if method == "滚轮":
            return self._ops.wheel(*point, dy=dy, ticks=ticks, basis=basis)
        if method == "前台滚轮":
            return self._ops.native_wheel(*point, delta=dy * ticks, basis=basis)
        return self._ops.drag(basis.panel_point(237, 425), basis.panel_point(237, 610 if upward else 240),
                              duration_ms=520, basis=basis)

    def scroll(self, observation: Observation, *, upward: bool = False,
               order: Sequence[str] = SCROLL_METHODS) -> Observation | None:
        """Move the list one page. Returns the new observation, or None at the end.

        Advances only after seeing the thumb move the requested way (``scroll_inventory``).
        A page down moves the content at most ``MAX_PAGE_SHIFT``, so one row stays whole on
        both pages. Without a thumb this returns None going down; the inventory walk asks
        ``fits_one_screen`` before taking that as the end.

        The ways in ``order`` are tried in turn (``SCROLL_METHODS`` unless given), the one that
        last moved the list first. The log names each way that did not move it, and the way that
        did whenever it is not the one that worked before (``scroll_inventory`` logs every move).
        """
        thumb = self.thumb(observation)
        if not thumb:
            if has_empty_track(observation.panel(), self.layout):
                raise DetectionFailed("检测到食材滚动轨道，但未识别到滑块，尚未查完。")
            return observation if upward else None
        lo, hi = thumb
        track_top, track_bottom = self.layout.track
        if upward and lo <= track_top:
            return observation
        if not upward and hi >= track_bottom - 2:
            return None
        # The free-cooking list ignores the wheel on some setups, and every attempt moves the
        # real cursor (seize input), so drag the scrollbar first and keep whatever worked.
        methods = sorted(order, key=lambda name: name != self._scroll_method)
        looks = StaleBudget(self._ops, "翻动食材列表")
        # Each gesture is aimed from the latest picture: ``observation`` first, then the one that
        # showed the previous way did not move the list (its thumb where ``observation`` had it).
        basis, aim = observation, thumb
        while methods:
            method = methods[0]
            if self._ops.stopped:
                raise TaskStopped("任务已停止")
            command = self._scroll_gesture(method, basis, aim, upward)
            if self._ops.stopped:
                raise TaskStopped("任务已停止")
            if command.stale:
                basis = looks.look_again()
                aim = self.thumb(basis) or aim
                continue
            methods.pop(0)
            if command.not_sent:
                self._ops.log(f"食材列表{method}没有发出，换一种方式。")
                continue
            # Uncertain is not "nothing happened": a wheel sends tick by tick and can fail after
            # some ticks took effect. Look at the thumb, and change method only once it is seen
            # to stand still. Should both move after all, the shift check below refuses the page.
            refreshed = self._ops.observe()
            after = self.thumb(refreshed)
            # At an edge the thumb can briefly shrink before the list springs back.
            for attempt in range(3):
                if after and abs((after[1] - after[0]) - (hi - lo)) <= 4 and (after != thumb or attempt):
                    break
                self._ops.wait(0.14)
                refreshed = self._ops.observe()
                after = self.thumb(refreshed)
            if not after or abs((after[1] - after[0]) - (hi - lo)) > 4:
                raise DetectionFailed("食材滚动条发生异常变化，无法确认查找进度。")
            delta = after[0] - lo
            shift = (after[0] - thumb[0]) * self.layout.scroll_view / max(thumb[1] - thumb[0] + 1, 1)
            if not upward and shift > self.layout.max_page_shift:
                raise DetectionFailed("食材滚动跨度超过一屏减一行，可能漏过一行。")
            if delta * (-1 if upward else 1) > 0:
                if method != self._scroll_method:
                    self._ops.log(f"食材列表用{method}翻页（滑块 {lo} → {after[0]}）。")
                self._scroll_method = method
                return refreshed
            if delta:
                raise DetectionFailed("食材列表向反方向移动。")
            note = "" if command.sent else "（输入没有确认发出）"
            self._ops.log(f"食材列表{method}没有滚动{note}，换一种方式。")
            basis, aim = refreshed, after
        raise DetectionFailed(f"食材列表未滚动（滑块 {lo}–{hi}），尚未查完。请保持游戏在前台。")

    def push_down(self, observation: Observation) -> Observation | None:
        """Move a list whose thumb is at the bottom of its track the last bit down, and wait until
        it stands still. The thumb tells the end only to a pixel or two, and in a long list that
        is enough to leave half of the last row below the edge. None when it could not be moved."""
        looks = StaleBudget(self._ops, "翻动食材列表")
        while True:
            thumb = self.thumb(observation)
            if thumb is None:
                return None
            command = self._scroll_gesture(self._scroll_method or SCROLL_METHODS[0], observation, thumb, upward=False)
            if self._ops.stopped:
                raise TaskStopped("任务已停止")
            if not command.stale:
                break
            observation = looks.look_again()
        if command.not_sent:
            return None
        left, top, right, bottom = self.layout.list_area
        area = slice(top, bottom), slice(left, right)
        latest = self._ops.observe()
        for _ in range(8):  # it can run past its end and spring back
            self._ops.wait(0.14)
            before, latest = latest, self._ops.observe()
            if cv2.absdiff(before.panel()[area], latest.panel()[area]).mean() < STILL_DELTA:
                break
        return latest
