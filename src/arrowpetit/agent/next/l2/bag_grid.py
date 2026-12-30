"""L2 for the grid of the open backpack: where its cells are, and the pages of a tab joined to one list.

Four columns of discs follow a shallow curve. Everything is measured on the *uniform* picture
(``album.uniform_picture``); the panel hangs on its right edge, and the curve is centred on the height.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from arrowpetit.agent.img_types import Frame

from .bag_numbers import plain_number
from .cooking_inventory import DetectionFailed
from .item_pictures import CELL, softened

COLUMNS = (919.1, 988.1, 1058.1, 1128.4)  # disc centres halfway down
CURVE, SLANT = 2.03e-4, -0.0123           # how they move with the height, from halfway down
GRID = (850, 1190)                        # left and right
GRID_TOP, GRID_FOOT = 45, 80              # from the top, from the bottom
# Where the first row rests with the list at its top, and the last one, from the bottom, with a
# longer list at its end. The list fades out at both edges: nearer to them than ``FADES`` (from the
# top, from the bottom) a disc has lost some of its height.
REST_TOP, REST_FOOT = 102, 112.4
REST_DELTA = 2.5
FADES = 71, 98
# Further than this from the bottom a row that the edge cuts off shows as well as any: on four pictures the
# list went down to 74 to 88 from there.
CUT_FOOT = 88
WHOLE_TOP, WHOLE_FOOT = 96, 106  # centres of discs that can be read
ROW_PITCH = 68.8
DISC_SIZE = (52, 68)
PANEL = (205, 225, 230)
PANEL_DELTA = 9
STABLE_DELTA = 1.2  # of a list that stands still
# One cell in two pictures, both softened (a cell moves by parts of a pixel): the middle difference
# was 6 at most, of two different cells 26 or more.
SOFTEN = 2.0
SAME_CELL = 12.0
MIN_SHARED = 5  # cells two pages must share
MIN_AGREE = 0.7
UNDER_CURSOR = 2  # cells it can change at most on a page that stands still
SPRING = 2      # rows a page may start above the one before

_y, _x = np.mgrid[-CELL // 2:CELL // 2, -CELL // 2:CELL // 2]
_far = _x ** 2 + _y ** 2
_DISC = _far < 26 ** 2
_RING = (_far < 28 ** 2) & (_far > 24 ** 2)


@dataclass(frozen=True, eq=False)
class BagRow:
    """One row of the grid as one picture shows it."""

    y: float
    cells: dict[int, Frame]  # column -> 64x64 picture with the disc in the middle
    centres: dict[int, tuple[int, int]]  # column -> its place on the uniform picture


# ── pictures ────────────────────────────────────────────────────────────
def column_x(column: int, y: float, size: tuple[int, int]) -> float:
    """The centre of a column at the height ``y`` of a uniform picture of ``size`` (height, width)."""
    height, width = size
    down = y - height / 2
    return width - 1280 + COLUMNS[column] + CURVE * down * down + SLANT * down


def _discs(picture: Frame) -> tuple[list[tuple[float, float]], Frame]:
    """The centres of the discs that stand apart, and the colour of the panel behind them."""
    height, width = picture.shape[:2]
    left, top = GRID[0] + width - 1280, GRID_TOP
    area = picture[top:height - GRID_FOOT, left:GRID[1] + width - 1280].astype(np.int16)
    sample = area[::7, ::7].reshape(-1, 3)
    near = sample[np.abs(sample - np.array(PANEL, np.int16)).max(axis=1) < 14]
    panel = np.median(near, axis=0) if len(near) else np.array(PANEL, np.float64)
    other = (np.abs(area - panel).max(axis=2) > PANEL_DELTA).astype(np.uint8)
    other = cv2.morphologyEx(other, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    found = []
    for outline in cv2.findContours(other, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(outline)
        if DISC_SIZE[0] <= w <= DISC_SIZE[1] and DISC_SIZE[0] <= h <= DISC_SIZE[1]:
            middle = top + y + h / 2
            if top + y + h > height - FADES[1]:  # placed by its upper edge
                middle = top + y + w / 2
            elif top + y < FADES[0]:             # by its lower one
                middle = top + y + h - w / 2
            found.append((left + x + w / 2, middle))
    return found, panel


def bag_rows(picture: Frame) -> list[BagRow]:
    """The rows that show whole, top to bottom.

    Discs that stand apart place the rows. The other cells of a row follow from its height, so a
    badge or the cursor over the edge of a disc does not lose it."""
    size = picture.shape[0], picture.shape[1]
    discs, panel = _discs(picture)
    known: list[tuple[float, float, int]] = []
    for x, y in discs:
        offsets = [x - column_x(column, y, size) for column in range(len(COLUMNS))]
        column = min(range(len(offsets)), key=lambda index: abs(offsets[index]))
        if abs(offsets[column]) <= 12:
            known.append((x, y, column))
    if not known:
        return []
    slip = float(np.median([x - column_x(column, y, size) for x, y, column in known]))
    heights: list[list[float]] = []
    for y in sorted(y for _, y, _ in known):
        if heights and y - heights[-1][-1] < 14:
            heights[-1].append(y)
        else:
            heights.append([y])
    rows = [float(np.mean(group)) for group in heights]
    for above, below in zip(rows[:], rows[1:]):
        missed = round((below - above) / ROW_PITCH) - 1
        rows += [above + (below - above) * step / (missed + 1) for step in range(1, missed + 1)]

    half = CELL // 2
    result = []
    for row in sorted(rows):
        if not WHOLE_TOP <= row <= size[0] - WHOLE_FOOT:
            continue
        cells, centres = {}, {}
        for column in range(len(COLUMNS)):
            own = [(x, y) for x, y, at in known if at == column and abs(y - row) < 14]
            x, y = own[0] if own else (column_x(column, row, size) + slip, row)
            cx, cy = round(x), round(y)
            cell = picture[cy - half:cy + half, cx - half:cx + half]
            if cell.shape[:2] != (CELL, CELL):
                continue
            if not own and np.mean(np.abs(cell[_RING] - panel).max(axis=1) > PANEL_DELTA) < 0.6:
                continue  # nothing but the panel: the list ends before this cell
            cells[column], centres[column] = cell.copy(), (cx, cy)
        if cells:
            result.append(BagRow(row, cells, centres))
    return result


def rest_at_end(rows: Sequence[BagRow], height: int, *, top: bool) -> bool:
    """Whether ``rows`` stand as they do with the list at its top, or at its end, on a picture of
    ``height``. A list in the middle can stand so by chance, and a short one never does at its end."""
    if not rows:
        return False
    off = rows[0].y - REST_TOP if top else height - rows[-1].y - REST_FOOT
    return abs(off) <= REST_DELTA


def ends_below(rows: Sequence[BagRow], picture: Frame) -> bool:
    """Whether nothing but the panel shows where a row after the last one of ``rows`` would begin. So it is
    where a list ends that does not fill the page, and on an empty tab. Nothing can be seen there with a longer
    list at its end: it stands too low (``rest_at_end``)."""
    size = picture.shape[0], picture.shape[1]
    row = rows[-1].y + ROW_PITCH if rows else REST_TOP
    half = DISC_SIZE[0] // 2
    top, foot = round(row) - half, min(round(row) + half, size[0] - CUT_FOOT)
    if foot - top < 4:
        return False
    left, right = round(column_x(0, row, size)) - half, round(column_x(len(COLUMNS) - 1, row, size)) + half
    seen = np.abs(picture[top:foot, left:right].astype(np.int16) - np.array(PANEL, np.int16)).max(axis=2)
    return float(np.mean(seen < 14)) > 0.97  # one disc covers more


def stands_still(before: Frame, after: Frame) -> bool:
    """Whether the grid is the same on two uniform pictures of one size."""
    right = after.shape[1] - 1280
    area = slice(GRID_TOP, after.shape[0] - GRID_FOOT), slice(GRID[0] + 30 + right, GRID[1] + right)
    return float(cv2.absdiff(before[area], after[area]).mean()) < STABLE_DELTA


def cell_difference(a: Frame, b: Frame) -> float:
    soft = [softened(cell, SOFTEN)[_DISC] for cell in (a, b)]
    return float(np.abs(soft[0] - soft[1]).mean())


def same_place(before: Sequence[BagRow], after: Sequence[BagRow]) -> bool | None:
    """Whether the grid did not move between two pictures. None when it may have, all the same: by whole rows, through
    cells that look alike, with so few others that the cursor can have changed them."""
    if len(before) != len(after) or any(abs(a.y - b.y) > 3 for a, b in zip(before, after)):
        return False
    one, other = [row.cells for row in before], [row.cells for row in after]

    def unlike(a: Sequence[dict[int, Frame]], b: Sequence[dict[int, Frame]]) -> float:
        against = _against(a, b)
        return 1 - against.count(0) / len(against) if len(against) >= MIN_SHARED else 1.0

    here = _against(one, other)
    wrong = len(here) - here.count(0)
    if wrong > (1 - MIN_AGREE) * len(here):
        return False
    if wrong and any(min(unlike(one[by:], other), unlike(one, other[by:])) < wrong / len(here) for by in range(1, len(one))):
        return False if wrong > UNDER_CURSOR else None
    return True


def _against(a: Sequence[dict[int, Frame]], b: Sequence[dict[int, Frame]]) -> list[int]:
    """What speaks against every cell that two runs of rows share being the same one in both (``_unlike``)."""
    return [_unlike(one[column], other[column]) for one, other in zip(a, b) for column in one.keys() & other.keys()]


def _unlike(one: Frame, other: Frame) -> int:
    """0 when two pictures can show one cell. 1 when it looks different, as it also does with the cursor over it.
    2 when only the number is another one: stacks of one item differ by nothing else, nor do seedlings."""
    if cell_difference(one, other) > SAME_CELL:
        return 1
    numbers = plain_number(one), plain_number(other)
    return 0 if None in numbers or numbers[0] == numbers[1] else 2


def _nearest_the_middle(views: Sequence[Frame]) -> Frame:
    middle = np.median(np.stack(views), axis=0)
    return min(views, key=lambda view: float(np.abs(view - middle).mean()))


@dataclass(frozen=True)
class Move:
    """How a list was moved: about ``by`` pixels down, at most ``off`` more or less."""

    by: float = 0.0
    off: float = 0.0

    def __add__(self, other: Move) -> Move:
        return Move(self.by + other.by, self.off + other.off)

    def unanswered(self) -> Move:
        """The same when nothing shows for it yet. A game that is stuck may do all of it when it goes on, or nothing."""
        return Move(self.by / 2, abs(self.by) / 2 + self.off)

    def cut_short(self, went: float) -> bool:
        """The list ``went`` clearly less far, as at its end."""
        return went < self.by - self.off


class BagList:
    """The rows of one tab, joined from its pages top to bottom; every cell keeps each picture of it.

    A page is placed by the cells it shares with the ones before. In a run of cells that are all the same it
    fits in several places; the one counts then that is nearest to how far the list was moved. ``loose`` are
    the rows of which there may be more or fewer all the same: those of a page that fits twice within what the
    move can be off, and of the last page, whose move can end anywhere on the way until the list goes on."""

    def __init__(self) -> None:
        self._rows: list[dict[int, list[Frame]]] = []
        self._page: Sequence[BagRow] = ()
        self._top = 0  # the row the last page started with
        self._open: set[int] = set()  # rows that stay loose, whatever page comes next
        self._last = range(0)  # the loose ones of the last page
        self.went = 0.0  # how far down the last page stood from the one before, in pixels

    def __len__(self) -> int:
        return sum(len(row) for row in self._rows)

    @property
    def loose(self) -> frozenset[int]:
        return frozenset(self._open.union(self._last))

    def add(self, page: Sequence[BagRow], move: Move = Move()) -> None:
        """Add the next page further down, after ``move``. The rows it shares with the ones before place
        it; a page may start a little above the last one, when the list springs back."""
        if not page:
            return
        start = 0
        if self._rows:
            fits = self._fits(page, max(0, self._top - SPRING), len(self._rows), move.by)
            self.went, start = fits[0]

            def shared(places: list[int]) -> range:
                rows = min(len(page), len(self._rows) - min(places)) if len(places) > 1 else 0
                return range(start, start + rows)

            if self.went <= 0:  # no further down, so the move before may have been cut short all the same
                self._open.update(self._last)
            if move.by + move.off > (len(self._rows) - self._top) * ROW_PITCH and self._alike(start):
                self._open.update(range(start, len(self._rows)))  # it may have gone past all rows seen so far
            self._open.update(shared([row for went, row in fits if abs(went - move.by) <= move.off]))
            self._last = shared([row for went, row in fits if 0 < went <= move.by + ROW_PITCH / 2])
        self._page, self._top = page, start
        for index, row in enumerate(page):
            if start + index == len(self._rows):
                self._rows.append({})
            for column, cell in row.cells.items():
                self._rows[start + index].setdefault(column, []).append(cell)

    def _alike(self, first: int) -> bool:
        """Whether the cells from the row ``first`` on all look the same, so that others could be in their place."""
        cells = [views[-1] for row in self._rows[first:] for views in row.values()]
        return all(cell_difference(cells[0], cell) <= SAME_CELL for cell in cells[1:])

    def _fits(self, page: Sequence[BagRow], first: int, end: int, moved: float) -> list[tuple[float, int]]:
        """Where ``page`` can belong: how far down the list went then, and the row from ``first`` up to
        ``end`` that it starts with. The place nearest to ``moved`` is first."""
        latest = [{column: views[-1] for column, views in row.items()} for row in self._rows]
        fits = []
        for row in range(first, end):
            against = _against(latest[row:], [shown.cells for shown in page])
            if len(against) >= min(MIN_SHARED, len(self)) and against.count(0) >= MIN_AGREE * len(against):
                fits.append((sum(against), (row - self._top) * ROW_PITCH + self._page[0].y - page[0].y, row))
        if not fits:
            raise DetectionFailed("背包两屏之间接不上，请不要操作游戏，保持窗口大小不变后重试。")
        least = min(fits)[0]
        return sorted(((went, row) for against, went, row in fits if against <= least + 1),
                      key=lambda fit: abs(fit[0] - moved))

    def find_above(self, page: Sequence[BagRow], move: Move = Move()) -> int:
        """The row ``page`` starts with, on the way back up the list, after ``move``."""
        by = move.by if same_place(self._page, page) is False else 0.0  # the game may not have answered
        fits = self._fits(page, max(0, self._top - len(page)), min(self._top + SPRING, len(self._rows)), by)
        self._page, self._top = page, fits[0][1]
        return self._top

    def views(self, place: tuple[int, int]) -> list[Frame]:
        """Every picture taken of the cell at (row, column)."""
        row, column = place
        return self._rows[row][column]

    def cells(self) -> dict[tuple[int, int], Frame]:
        """One picture per cell by its (row, column), in the order of the list: of those taken of it
        the one nearest to their middle. The middle itself would be blurred, for a cell never stands
        twice at the same part of a pixel."""
        return {(index, column): _nearest_the_middle(row[column])
                for index, row in enumerate(self._rows) for column in sorted(row)}
