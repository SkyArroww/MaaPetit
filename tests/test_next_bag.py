"""The backpack scan (``arrowpetit.next.bag_scan``), from the parameters to the report.

A small stand-in for the game sits below L1: it draws the backpack's curved grid, answers keys,
clicks, drags and the wheel, and "reads" text it knows is there. The items are made up; how well
real ones are told apart was measured on recordings, which are not part of the repository.
"""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from arrowpetit.agent.game_view import GameViewport
from arrowpetit.agent.img_types import OCRHit
from arrowpetit.agent.next.l1.runtime_adapter import RuntimeOps
from arrowpetit.agent.next.l2 import (
    BAG_TABS,
    BagList,
    BagNames,
    BagVision,
    DetectionFailed,
    ItemMatcher,
    LivingItems,
    Look,
    SeenCells,
    bag_goods,
    cell_picture,
    save_pictures,
)
from arrowpetit.agent.next.l2 import backpack, bag_grid, bag_numbers, cooking_resources, item_names, item_pictures
from arrowpetit.agent.next.l2.item_pictures import DISC_COLOURS, album_picture, icon_picture, load_pictures
from arrowpetit.agent.next.l3 import BagMacros
from arrowpetit.agent.next.l4 import bag_scan, scan_report
from arrowpetit.agent.next.l4.bag_scan import BagPlan, bag_scan_task
from arrowpetit.agent.stats_accounts import compute_uid_ocr_roi
from arrowpetit.agent.task_control import TaskStopped
from arrowpetit.agent.vision import read_image
from arrowpetit.agent.zh_text import normalize_zh_ocr

ROOT = Path(__file__).resolve().parents[1]
SESSION = "0123456789abcdef" * 2
VIEWS = [(1920, 1080), (2560, 1600), (3440, 1440)]
FIRST_ROW = 101
LAST_ROW = 608  # where the last row comes to rest in the game, on a 720 px high picture
FAR = np.hypot(*np.mgrid[-32:32, -32:32])
UID_ROI = compute_uid_ocr_roi((720, 1280))
# What the shimmering disc looks like at three moments, from its left side to its right (BGR).
SHIMMERS = (((225, 205, 195), (247, 188, 193)), ((243, 213, 193), (229, 232, 205)), ((201, 219, 238), (196, 232, 249)))


def icon(seed: int) -> np.ndarray:
    """A made-up item with a transparent background, and a dark outline as the game draws them."""
    rng = np.random.default_rng(seed)
    image = np.zeros((160, 160, 4), np.uint8)
    for _ in range(6):
        shape = (rng.normal(80, 34, (4, 2))).clip(12, 148).astype(np.int32)
        colour = tuple(int(v) for v in rng.integers(30, 250, 3)) + (255,)
        cv2.fillConvexPoly(image, cv2.convexHull(shape), colour)
        cv2.polylines(image, [cv2.convexHull(shape)], True, (40, 45, 60, 255), 3)
    return image


def quality_of(seed: int) -> int:
    return seed % 5 + 1


def shimmering(size: int, moment: int) -> np.ndarray:
    """The colour of the shimmering disc at every x of a picture ``size`` wide."""
    left, right = (np.array(colour, np.float32) for colour in SHIMMERS[moment])
    return left + (right - left) * np.linspace(0, 1, size, dtype=np.float32)[None, :, None]


def draw_cell(seed: int, count: int = 1, moment: int = 0, stars: int = 0,
              colours=((50, 60, 75), (215, 232, 236))) -> np.ndarray:
    """An item on its disc and the panel, with its number, in ``colours``, and stars."""
    quality = quality_of(seed)
    disc = shimmering(64, moment) if quality == item_pictures.SHIMMER else DISC_COLOURS[quality - 1]
    cell = icon_picture(icon(seed)).on(disc)
    cell[FAR > 29.4] = backpack.PANEL
    if count > 1:
        digits = str(count)
        for digit, x in zip(digits, (19.5,) if len(digits) == 1 else (14.5, 21.8)):
            glyph = cv2.warpAffine(bag_numbers._GLYPHS[digit], np.float32([[1, 0, x % 1 + 2], [0, 1, 2.5]]), (14, 18),
                                   borderValue=15)
            left, top = 32 + int(x) - 6, 32 + 8
            area = cell[top:top + 18, left:left + 14]
            ink = np.clip((13 - glyph) / 10, 0, 1)
            edge = cv2.dilate(ink, np.ones((3, 3)))[:, :, None]  # the light outline around every digit
            area[:] = area * (1 - edge) + np.array(colours[1]) * edge
            area[:] = area * (1 - ink[:, :, None]) + np.array(colours[0]) * ink[:, :, None]
    for dx, dy in ((-17, -23), (-23, -17), (-10, -26))[:stars]:
        cv2.circle(cell, (32 + dx, 32 + dy), 4, (150, 175, 170), -1)
        cv2.circle(cell, (32 + dx, 32 + dy), 3, (215, 252, 253), -1)
    return np.clip(cell, 0, 255).astype(np.uint8)


def name(seed: int) -> str:
    return f"物品{seed}"


def living(seeds) -> LivingItems:
    """The items of a small game, in the backpack's default order."""
    seeds = list(seeds)
    return LivingItems(tuple(name(seed) for seed in seeds), np.array([quality_of(seed) for seed in seeds], np.uint8),
                       tuple(cv2.imencode(".png", icon(seed))[1].tobytes() for seed in seeds))


ITEMS = {"furniture": living(range(100)), "clothing": living(range(100, 120))}


class Bag:
    """What ``RuntimeOps`` uses of a ``Runtime``, played by a small backpack."""

    def __init__(self, tabs: dict[str, list[tuple[int, int]]], *, page="world", view=(1920, 1080)):
        self.tabs, self.page, self.view, self.tab = tabs, page, view, "消耗品"
        self.frame_viewport = viewport = GameViewport(view, top=0, height=view[1])
        self.capture_horizontal_scale = viewport.horizontal_scale
        self.size = round(1280 / viewport.horizontal_scale), round(720 / viewport.vertical_scale)
        self.y = 0.0
        self.last_row = LAST_ROW
        self.stopped = False
        self.keys: list[str | int] = []
        self.clicks: list[tuple[int, int]] = []
        self.key_works = self.drag_works = True
        self.deaf = 0  # as many of the next moves change nothing
        self.wheels = self.moves = 0
        self.tick = 55  # how far one tick of the wheel moves the list
        self.logs: list[str] = []
        self.kept: list[tuple[str, np.ndarray, dict]] = []
        self.on_move = lambda: None
        self.cover: tuple[int, int] | None = None  # something over a place of the uniform picture
        self.selected: int | None = None
        self.opened: list[str] = []  # the items whose cards were opened
        self.for_sale: list[str] = []  # the items chosen on the page "sell", 格连商店's, which has the same panel
        self.uids: list[str] = []  # what the UID on the main screen reads as, look by look; the last one stays
        self.card_says = lambda seed: (name(seed), "摆件·其他")
        self._cells = {pair: draw_cell(*pair) for items in tabs.values() for pair in items}

    # ── the picture ─────────────────────────────────────────────────────
    def _end(self) -> float:
        rows = -(-len(self.tabs.get(self.tab, [])) // 4)
        return max(0.0, (rows - 1) * bag_grid.ROW_PITCH + FIRST_ROW - (self.size[1] - 720 + self.last_row))

    def capture(self):
        width, height = self.size
        image = np.full((height, width, 3), (90, 140, 120), np.uint8)
        if self.page in ("bag", "sell"):
            left = width - 1280 + 870
            image[:, left:] = backpack.PANEL
            for index, pair in enumerate(self.tabs.get(self.tab, [])):
                y = FIRST_ROW + index // 4 * bag_grid.ROW_PITCH - self.y
                if not 50 < y < height - 50:
                    continue
                x = round(bag_grid.column_x(index % 4, y, (height, width)))
                area = image[round(y) - 32:round(y) + 32, x - 32:x + 32]
                shown = FAR < 31
                area[shown] = self._cells[pair][shown]
                if index == self.selected:
                    cv2.circle(image, (x, round(y)), 32, backpack.RING_COLOUR, 4)
            image[:64, left:] = image[height - 82:, left:] = backpack.PANEL
            fade = np.linspace(0, 1, 8)[:, None, None]  # the list fades out at both edges
            for rows, shown in ((slice(64, 72), fade), (slice(height - 90, height - 82), fade[::-1])):
                image[rows, left:] = image[rows, left:] * shown + np.array(backpack.PANEL) * (1 - shown)
            if self.cover:
                x, y = self.cover
                image[y:y + 26, x:x + 20] = (60, 220, 250)
        return cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)

    def ocr(self, *, roi=(0, 0, 1280, 720), frame=None, anchor="auto", **_):
        if frame.shape != (720, 1280, 3):
            return self._read_card(frame.shape[0] / backpack.CARD_ROI[3]) if frame.shape[0] > 100 else self._read_number(frame)
        if tuple(roi) == UID_ROI:
            uid = (self.uids.pop(0) if len(self.uids) > 1 else self.uids[0]) if self.uids and self.page == "world" else ""
            return [OCRHit(f"UID:{uid}", (1100, 690, 120, 20), 1.0)] if uid else []
        words = {backpack.HUD_ROI: ["星湾", "背包"] if self.page == "world" else [],
                 backpack.ENTRY_ROI: ["背包"] if self.page == "world" else [],
                 backpack.SHOP_ROI: ["格连商店"] if self.page == "sell" else [],
                 backpack.HEADER_ROI: [self.tab, "2461"] if self.page in ("bag", "sell") else [],
                 backpack.FOOTER_ROI: ["默认顺序"] if self.page in ("bag", "sell") else []}[tuple(roi)]
        return [OCRHit(word, (1200, 40, 40, 20), 1.0) for word in words]

    def _read_card(self, zoom):
        if self.page not in ("bag", "sell") or self.selected is None:
            return []
        texts = self.card_says(self.tabs[self.tab][self.selected][0])
        return [OCRHit(text, (60, round((15 + 39 * line) * zoom), 100, 20), 1.0) for line, text in enumerate(texts)][::-1]

    def _read_number(self, picture):
        """The number of the cell the picture was cut from; artwork without one reads as a poor 7."""
        small = cv2.resize(picture, (23, 18), interpolation=cv2.INTER_AREA).astype(np.int16)[:, :21]
        count = min(self._cells, key=lambda pair: np.abs(self._cells[pair][40:58, 42:63] - small).mean())[1]
        return [OCRHit(str(count) if count > 1 else "7", (0, 0, 10, 10), 1.0 if count > 1 else 0.5)]

    # ── the input ───────────────────────────────────────────────────────
    def press_key(self, key, **_):
        self.keys.append(key)
        if key == "backpack" and self.key_works and self.page == "world":
            self.page = "bag"
        return True

    def click(self, x, y, **_):
        self.clicks.append((x, y))
        x, y = x * self.size[0] / 1280, y * self.size[1] / 720
        if self.page == "world":
            self.page = "bag" if y < 110 else self.page
        elif abs(x - (self.size[0] - 58)) < 25:
            for tab in BAG_TABS:
                if abs(y - self.size[1] / 2 - tab.y + 360) < 25:
                    self.tab, self.y, self.selected = tab.title, 0.0, None
        else:
            row = round((y + self.y - FIRST_ROW) / bag_grid.ROW_PITCH)
            columns = [abs(x - bag_grid.column_x(column, y, self.size[::-1])) for column in range(4)]
            index = row * 4 + columns.index(min(columns))
            assert min(columns) < 8 and index < len(self.tabs[self.tab])  # nothing else is ever clicked
            self.selected = index
            (self.opened if self.page == "bag" else self.for_sale).append(name(self.tabs[self.tab][index][0]))
        return True

    def _scroll(self, by: float) -> None:
        if self.deaf:
            self.deaf -= 1
            return
        self.y = min(self._end(), max(0.0, self.y + by))
        self.on_move()

    def swipe(self, x1, y1, x2, y2, **_):
        assert x1 == x2 and self.page in ("bag", "sell")
        self.moves += 1
        if self.drag_works:
            self._scroll((y1 - y2) * self.size[1] / 720 - 9)  # the start of a drag moves nothing
        return True

    def scroll(self, x, y, *, dy, steps, **_):
        self.wheels += 1
        self._scroll(-dy / 120 * steps * self.tick)
        return True

    def move(self, x, y):
        return True

    def sleep(self, seconds):
        pass

    def log(self, text, **_):
        self.logs.append(text)

    def diagnostic(self, category, reason, image=None, details=None):
        self.kept.append((category, image, details))


@pytest.fixture
def kept(tmp_path, monkeypatch):
    """The files around a run: ``kept(tab, seeds)`` keeps album pictures, ``kept.report()`` reads the report."""
    monkeypatch.setattr(bag_scan, "report_path", lambda: tmp_path / "bag-scan.json")
    monkeypatch.setattr(bag_scan, "pictures_path", lambda tab: tmp_path / "pictures" / f"{tab}.npz")
    monkeypatch.setattr(bag_scan, "opened_path", lambda tab: tmp_path / "opened" / f"{tab}.npz")
    monkeypatch.setattr(scan_report, "write_message", lambda *_: None)
    monkeypatch.setattr(scan_report, "certain_account_key", lambda: "CN:500000001")

    def keep(tab: str, seeds) -> None:
        save_pictures(tmp_path / "pictures" / f"{tab}.npz", {
            name(seed): album_picture(album_view(seed)) for seed in seeds}.items(), len(seeds))

    keep.opened = lambda tab: load_pictures(tmp_path / "opened" / f"{tab}.npz")
    keep.report = lambda: json.loads((tmp_path / "bag-scan.json").read_text(encoding="utf-8"))
    return keep


def macros(game: Bag, items=ITEMS) -> BagMacros:
    return BagMacros(BagVision(RuntimeOps(game)), items)


def scan(game: Bag, tabs=("furniture",), items=ITEMS) -> bool:
    return bag_scan_task(macros(game, items), {"session": SESSION, "tabs": list(tabs)})


# ── whole runs ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("view", VIEWS)
def test_names_and_counts_every_cell_on_every_screen(kept, view):
    furniture = [(seed, (1, 1, 2, 10 + seed, 7)[seed % 5]) for seed in range(70)]
    clothing = [(seed, 1) for seed in (100, 101, 101, 102, 103)]
    game = Bag({"家具": furniture, "服装": clothing}, view=view)
    assert scan(game, ["clothing", "furniture"]) is True
    report = kept.report()
    assert report["session"] == SESSION and report["status"] == "succeeded"
    results = report["results"]
    assert {tab: (result["cells"], result["unknown"]) for tab, result in results.items()} == {
        "furniture": (70, 0), "clothing": (5, 0)}
    assert results["clothing"]["items"] == [{"name": name(seed), "count": 1} for seed, _ in clothing]
    items = results["furniture"]["items"]
    assert [item["name"] for item in items] == [name(seed) for seed, _ in furniture]
    # The artwork behind a number can leave it open, never wrong. This one is much wilder than the game's.
    assert all(item["count"] in (count, None) for item, (_, count) in zip(items, furniture))
    assert sum(item["count"] is None for item in items) <= 5


@pytest.mark.parametrize("last_row", [586, 594, 600, 608])
def test_the_last_row_is_read_where_it_comes_to_rest(kept, last_row):
    game = Bag({"家具": [(seed, 1) for seed in range(66)]})
    game.last_row = last_row
    assert scan(game) is True
    result = kept.report()["results"]["furniture"]
    assert (result["cells"], [item["name"] for item in result["items"]][-2:]) == (66, [name(64), name(65)])


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("cells", [0, 1, 4, 28, 29, 32, 33, 36, 64])
def test_the_ends_of_a_list_show_however_long_it_is(view, cells):
    game = Bag({"家具": [(seed, 1) for seed in range(cells)]}, page="bag", view=view)
    game.tab, vision = "家具", BagVision(RuntimeOps(game))
    for top in (True, False):
        game.y = 0.0 if top else game._end()
        seen = vision.settle()
        assert vision.at_end(seen, vision.rows(seen), top=top, stopped=True)


def test_no_end_shows_in_the_middle_of_a_list():
    game = Bag({"家具": [(seed, 1) for seed in range(64)]}, page="bag")
    game.tab, vision = "家具", BagVision(RuntimeOps(game))
    for game.y in range(6, 63, 7):  # further down the last row comes to stand as at the end, by chance
        seen = vision.settle()
        assert not any(vision.at_end(seen, vision.rows(seen), top=top, stopped=True) for top in (True, False))
    recorded = read_image(SELL_PAGE)
    assert not bag_grid.ends_below(bag_grid.bag_rows(recorded), recorded)


def test_an_end_that_does_not_show_is_one_when_the_list_stops_there_again(kept):
    """Where a list comes to rest was measured on few screens."""
    game = Bag({"家具": [(seed, 1) for seed in range(64)]})
    game.last_row = 594
    assert scan(game) is True
    result = kept.report()["results"]["furniture"]
    assert (result["cells"], result["unknown"]) == (64, 0)


@pytest.mark.parametrize("unanswered, read", [(3, True), (5, False)])
@pytest.mark.parametrize("where", ["at the top", "going down", "going up"])
def test_moves_the_game_does_not_answer_are_no_end_of_the_list(kept, where, unanswered, read):
    """Review of #1606: after three of them the tab counted as read, and what was not seen as used up."""
    game = Bag({"家具": [(seed, 1) for seed in range(100)]}, page="bag")
    game.tab = "家具"

    def hang():
        if game.y > 300 or where == "at the top" and game.moves + game.wheels == 2:
            game.deaf, game.on_move = unanswered, lambda: None

    if where == "going up":
        game.y, game.deaf = 500.0, unanswered
    else:
        game.on_move = hang
    assert scan(game) is True
    result, lines = kept.report()["results"]["furniture"], "".join(kept.report()["lines"])
    names = {item["name"] for item in result["items"]}
    assert (names == {name(seed) for seed in range(100)}) is read
    # What may be there unseen counts as one cell that was not recognised, and one line says so.
    assert (result["cells"] - len(result["items"]), result["unknown"]) == ((0, 0) if read else (1, 1))
    assert lines.count("没能确认这一栏都看全了，先算 1 格没认准") == (0 if read else 1)


@pytest.mark.parametrize("unanswered", [2, 3, 4])
def test_a_row_that_happens_to_stand_as_at_the_end_is_no_end(kept, unanswered):
    """About every 14th place in a list looks like its end. Two moves the game did not answer there ended the scan."""
    game = Bag({"家具": [(seed, 1) for seed in range(100)]}, page="bag")
    game.tab = "家具"

    def hang():
        if game.y > 200:
            game.y = FIRST_ROW + 11 * bag_grid.ROW_PITCH - LAST_ROW
            game.deaf, game.on_move = unanswered, lambda: None

    game.on_move = hang
    assert scan(game) is True
    result = kept.report()["results"]["furniture"]
    assert ({item["name"] for item in result["items"]}, result["unknown"]) == ({name(seed) for seed in range(100)}, 0)


@pytest.mark.parametrize("tick", [40, 50, 65, 75])
def test_how_far_the_wheel_went_is_not_known_well_enough_to_count_stacks_that_look_the_same(kept, tick):
    """Drags do nothing here. In 44 stacks of one item every turn of the wheel fits in two places."""
    cells = [(seed, 5) for seed in OTHERS[:6]] + [(3, 99)] * 44 + [(seed, 8) for seed in OTHERS[6:]]
    game = Bag({"种植及材料": cells})
    game.drag_works = False
    game.tick = tick
    assert scan(game, ["planting"], goods(GOODS)) is True
    result = kept.report()["results"]["planting"]
    counted = sum(item["count"] for item in result["items"] if item["name"] == name(3) and item["count"] is not None)
    assert result["unknown"] and counted < 44 * 99 and None in [item["count"] for item in result["items"]]
    others = {name(seed): count for seed, count in cells if seed != 3}
    assert {item["name"]: item["count"] for item in result["items"] if item["name"] in others} == others


def test_a_list_that_went_two_rows_through_stacks_that_look_the_same_did_move(kept):
    """Every row stands where another one stood, and most of the cells look as before. The scan took that for a list
    that did not move, and the seven stacks below for not there. How many there are stays open."""
    cells = [(seed, 5) for seed in (OTHERS * 3)[:25]] + [(3, 99)] * 30
    game = Bag({"种植及材料": cells})

    def two_rows_from_the_end():
        if game.y > 200:
            game.y, game.on_move = game._end() - 2 * bag_grid.ROW_PITCH, lambda: None

    game.on_move = two_rows_from_the_end
    assert scan(game, ["planting"], goods(GOODS)) is True
    result = kept.report()["results"]["planting"]
    assert result["unknown"] == 1 and {item["name"] for item in result["items"] if item["count"] is None} == {name(3)}


@pytest.mark.parametrize("before, stuck_at, moves", [(8, 4, 1), (8, 6, 3), (24, 3, 2), (24, 3, 3)])
def test_moves_that_a_stuck_game_makes_afterwards_do_not_lose_rows(kept, before, stuck_at, moves):
    """Nothing happens for a while, then all of it at once: the list goes further than the last move did, even past
    every row seen so far, to rows that look like the last of them."""
    others = [(seed, 5) for seed in OTHERS[:before]], [(seed, 7) for seed in OTHERS[before - 4:]]
    game = Bag({"种植及材料": others[0] + [(3, 99)] * 41 + others[1]})
    plain, sent, owed = game._scroll, [], []

    def scroll(by):
        sent.append(by)
        owed.append(by)
        if not stuck_at <= len(sent) < stuck_at + moves:
            while owed:
                plain(owed.pop(0))

    game._scroll = scroll
    assert scan(game, ["planting"], goods(GOODS)) is True
    result = kept.report()["results"]["planting"]
    counts = [item["count"] for item in result["items"]]
    assert result["unknown"] or None in counts or counts.count(99) == 41


def test_whether_a_page_stands_where_the_one_before_did():
    def page(y, items, cover=None):
        game = Bag({"家具": items}, page="bag")
        game.tab, game.y, game.cover = "家具", y, cover
        return bag_grid.bag_rows(game.capture())

    seeds, two = [(seed, 1) for seed in range(60)], 2 * bag_grid.ROW_PITCH
    over = 1010, 330  # a cell, under the cursor
    assert bag_grid.same_place(page(100, seeds), page(100, seeds)) is True
    assert bag_grid.same_place(page(100, seeds), page(100, seeds, over)) is True
    assert bag_grid.same_place(page(100, seeds), page(100 + two, seeds)) is False
    assert bag_grid.same_place(page(100, seeds), page(130, seeds)) is False
    # Two cells that are something else, over a page of one item: gone by two rows, or under the cursor?
    run = [(3, 99)] * 24 + [(5, 1), (6, 1)] + [(3, 99)] * 60
    top = 6 * bag_grid.ROW_PITCH
    assert bag_grid.same_place(page(top, run), page(top + two, run)) is None
    assert bag_grid.same_place(page(top, run), page(top, run)) is True


@pytest.mark.parametrize("cells", [0, 1, 4, 11, 32])
def test_a_tab_that_fits_on_the_page_is_read_whole_with_few_moves(kept, cells):
    """An empty one, one with a single row and short ones: they never stand as a longer list does at its end."""
    game = Bag({"家具": [(seed, 1) for seed in range(cells)]})
    assert scan(game) is True
    result, lines = kept.report()["results"]["furniture"], "".join(kept.report()["lines"])
    assert (result["cells"], result["unknown"], len(result["items"])) == (cells, 0, cells)
    assert "看全" not in lines and game.moves + game.wheels == 4


def test_a_grid_that_cannot_be_seen_is_no_empty_tab(kept, monkeypatch):
    game = Bag({"家具": [(seed, 1) for seed in range(8)]})
    drawn = game.capture
    monkeypatch.setattr(game, "capture", lambda: (drawn() * 0.8).astype(np.uint8))  # other colours, as with HDR
    assert scan(game) is True
    assert kept.report()["results"]["furniture"] == {"cells": 1, "unknown": 1, "items": []}


@pytest.mark.parametrize("last_row, above, moves", [
    (608, 100, 3),  # stopped where a list comes to rest: two more moves that change nothing are enough
    (608, 266, 7),  # there, but after a whole drag: it could be by chance, so it is moved away and back
    (600, 100, 7),  # stopped at a place that was never measured
])
def test_a_list_that_stops_where_lists_come_to_rest_saves_moves(kept, last_row, above, moves):
    game = Bag({"家具": [(seed, 1) for seed in range(66)]})
    game.last_row, game.page, game.tab = last_row, "bag", "家具"
    game.y = game._end() - above
    vision, listed = BagVision(RuntimeOps(game)), BagList()
    start = vision.settle()
    listed.add(vision.rows(start))
    furniture = next(tab for tab in BAG_TABS if tab.title == "家具")
    assert BagMacros(vision, ITEMS)._walk(furniture, start, lambda text: None, listed)[1] is True
    assert game.moves + game.wheels == moves


def test_an_item_new_to_the_game_is_only_counted_and_its_picture_kept(kept):
    # Its name on the card is not that of 物品1 or 物品2, however little is missing.
    game = Bag({"家具": [(seed, 1) for seed in range(15)]})
    assert scan(game, items={"furniture": living(range(12))}) is True
    result = kept.report()["results"]["furniture"]
    assert (result["cells"], result["unknown"], len(result["items"])) == (15, 3, 12)
    assert "3 格没认准" in "".join(kept.report()["lines"])
    (category, sheet, details), = game.kept
    assert (category, details["tab"], details["cells"], len(details["guesses"])) == ("bag_scan", "furniture", 15, 3)
    assert [guess.split(":")[0] for guess in details["guesses"]] == ["13", "14", "15"]
    assert sheet.shape == (720, 1280, 3)
    for index, seed in enumerate((12, 13, 14)):
        shown = sheet[:128:2, index * 128:(index + 1) * 128:2][FAR < 25].astype(int)
        assert min(range(15), key=lambda other: np.abs(shown - draw_cell(other)[FAR < 25]).mean()) == seed


def test_nothing_is_kept_when_every_cell_has_a_name(kept):
    game = Bag({"家具": [(seed, 1) for seed in range(15)]})
    assert scan(game) is True and game.kept == []


# ── whose backpack it is ────────────────────────────────────────────────
@pytest.mark.parametrize("uids, current, account", [
    ([], "CN:500000001", "CN:500000001"),  # no UID to be read: the client's current account
    ([], "default", "default"),
    (["500000001"], "CN:500000001", "CN:500000001"),
    (["500000002"], "CN:500000001", "CN:500000002"),  # another account is logged in than the client has open
    (["500000002"], None, "CN:500000002"),
    (["500000007", "500000001"], "CN:500000001", "CN:500000001"),  # one digit read wrong, once
    (["500000007", "500000002"], "CN:500000001", "CN:500000002"),
    (["", "500000002"], "CN:500000001", "CN:500000002"),  # not read at the first look
    (["500000002", "", "500000002"], "CN:500000001", "CN:500000002"),
])
def test_the_report_says_whose_backpack_it_is(kept, monkeypatch, uids, current, account):
    monkeypatch.setattr(scan_report, "certain_account_key", lambda: current)
    game = Bag({"家具": [(seed, 1) for seed in range(5)]})
    game.uids = list(uids)
    assert scan(game) is True
    assert kept.report()["account"] == account
    # Without a UID the account is an assumption, and the log says so.
    assert any("没有读到游戏右下角的 UID" in line for line in kept.report()["lines"]) is (not uids)


def test_nothing_is_scanned_for_an_account_that_would_be_a_guess(kept, monkeypatch):
    monkeypatch.setattr(scan_report, "certain_account_key", lambda: None)
    game = Bag({"家具": [(0, 1)]})
    assert scan(game) is False
    report = kept.report()
    assert (report["status"], report["account"], report["results"], game.keys) == ("failed", None, {}, [])
    assert "哪个账号" in report["lines"][-1]


@pytest.mark.parametrize("uids", [["500000002", ""], ["", "500000002", ""], ["500000002", "500000003", ""]])
@pytest.mark.parametrize("current", ["CN:500000001", "default"])
def test_a_uid_of_another_account_that_reads_only_once_is_not_ignored(kept, monkeypatch, uids, current):
    # Somebody else than the client's account is logged in: what is in their backpack is not its.
    monkeypatch.setattr(scan_report, "certain_account_key", lambda: current)
    game = Bag({"家具": [(0, 1)]})
    game.uids = list(uids)
    assert scan(game) is False
    report = kept.report()
    assert (report["status"], report["account"], report["results"], game.keys) == ("failed", None, {}, [])
    assert "哪个账号" in report["lines"][-1]


def test_an_account_is_certain_when_active_or_the_only_one(tmp_path):
    from arrowpetit.agent.cuisine_record import certain_account_key, default_account_key
    assert certain_account_key(tmp_path) == "default"
    folder = tmp_path / "config" / "backpack" / "CN"
    folder.mkdir(parents=True)
    (folder / "500000001.json").write_text("{}", encoding="utf-8")
    assert certain_account_key(tmp_path) == "CN:500000001"
    (folder / "500000002.json").write_text("{}", encoding="utf-8")
    assert (certain_account_key(tmp_path), default_account_key(tmp_path)) == (None, "CN:500000001")
    (tmp_path / "config" / "account_state.json").write_text('{"current_uid": "500000002"}', encoding="utf-8")
    assert certain_account_key(tmp_path) == "CN:500000002"


def test_an_empty_tab(kept):
    assert scan(Bag({"家具": []})) is True
    assert kept.report()["results"]["furniture"] == {"cells": 0, "unknown": 0, "items": []}


def test_what_the_album_scan_kept_is_used_as_well(kept):
    """An item new to the program is not named, but the album's picture keeps others from being taken for it."""
    items = {"furniture": living([seed for seed in range(20) if seed != 7])}
    kept("furniture-living", range(20))
    game = Bag({"家具": [(seed, 1) for seed in range(20)]})
    assert scan(game, items=items) is True
    result = kept.report()["results"]["furniture"]
    assert [item["name"] for item in result["items"]] == [name(seed) for seed in range(20) if seed != 7]
    assert result["unknown"] == 1


# ── names read on the cards ─────────────────────────────────────────────
def lacking(seeds, without) -> dict[str, LivingItems]:
    """The items of ``seeds`` without the icon pack, and none of the icons of ``without`` here."""
    items = living(seeds)
    return {"furniture": replace(items, complete=False, pictures=tuple(
        None if seed in without else picture for seed, picture in zip(seeds, items.pictures)))}


@pytest.mark.parametrize("view", VIEWS)
def test_cells_no_picture_settles_are_opened_once_and_known_from_then_on(kept, view):
    seeds, without = range(70), (0, 3, 21, 40, 41, 69)
    items = lacking(seeds, without)
    game = Bag({"家具": [(seed, 1) for seed in seeds]}, view=view)
    assert scan(game, items=items) is True
    result = kept.report()["results"]["furniture"]
    assert [item["name"] for item in result["items"]] == [name(seed) for seed in seeds] and result["unknown"] == 0
    assert game.opened == [name(seed) for seed in (69, 40, 41, 21, 0, 3)]  # from the end of the list back to its top
    assert {name for name, _ in kept.opened("furniture")} == {name(seed) for seed in without} and game.kept == []

    again = Bag({"家具": [(seed, 1) for seed in seeds]}, view=view)
    assert scan(again, items=items) is True
    assert again.opened == [] and kept.report()["results"]["furniture"] == result


def test_clothing_is_one_a_cell_whatever_the_picture_looks_like(kept, monkeypatch):
    read = []
    monkeypatch.setattr(BagVision, "count", lambda *_, **__: read.append(1))
    assert scan(Bag({"服装": [(seed, 7) for seed in range(100, 110)]}), ["clothing"]) is True
    assert [item["count"] for item in kept.report()["results"]["clothing"]["items"]] == [1] * 10
    assert not read


def test_a_scan_counts_even_when_its_pictures_cannot_be_kept(kept, monkeypatch):
    def full(*_):
        raise OSError("disk full")

    monkeypatch.setattr(bag_scan, "save_pictures", full)
    game = Bag({"家具": [(seed, 1) for seed in range(100, 112)]})  # not among the furniture that has icons
    monkeypatch.setitem(ITEMS, "furniture", bare(range(100, 112)))
    assert scan(game, ["furniture"]) is True
    assert game.opened
    assert kept.report()["results"]["furniture"]["unknown"] == 0


def test_a_number_on_a_kept_cell_is_not_part_of_the_item(kept):
    items = lacking(range(12), (4, 8))
    assert scan(Bag({"家具": [(seed, 35) for seed in range(12)]}), items=items) is True
    game = Bag({"家具": [(seed, 1 if seed == 4 else 7) for seed in range(12)]})
    assert scan(game, items=items) is True and game.opened == []
    counts = [item["count"] for item in kept.report()["results"]["furniture"]["items"]]
    assert all(count in (1 if seed == 4 else 7, None) for seed, count in enumerate(counts))


def test_a_card_without_a_known_name_leaves_the_cell_unknown(kept):
    game = Bag({"家具": [(seed, 1) for seed in range(12)]})
    game.card_says = lambda seed: ("新出的家具", "摆件·其他") if seed == 4 else (name(seed), "摆件·其他")
    assert scan(game, items=lacking(range(12), (4, 8))) is True
    result = kept.report()["results"]["furniture"]
    assert result["unknown"] == 1 and name(4) not in [item["name"] for item in result["items"]]
    assert [name for name, _ in kept.opened("furniture")] == [name(8)] and "新出的家具" in "".join(game.logs)


def test_opening_ends_when_no_card_shows_a_name(kept):
    game = Bag({"家具": [(seed, 1) for seed in range(40)]})
    game.card_says = lambda seed: ()
    assert scan(game, items=lacking(range(40), range(10, 30))) is True
    assert len(set(game.opened)) == 4 and kept.report()["results"]["furniture"]["unknown"] == 20
    assert kept.opened("furniture") == [] and "读不到名字" in "".join(kept.report()["lines"])


def test_stacks_of_one_item_with_a_name_read_wrong_do_not_end_the_opening(kept):
    """A fish has a cell for each star level, and its name is read wrong on every one of them."""
    game = Bag({"生物": [(seed, 1) for seed in range(12)] + [(20, 99), (20, 99), (20, 41), (20, 7), (20, 3)]})
    game.card_says = lambda seed: (f"{name(seed)}鱼" if seed == 20 else name(seed), "鱼类")
    assert scan(game, ["creatures"], goods([*range(12), 20], without=(2, 5, 20))) is True
    result = kept.report()["results"]["creatures"]
    assert result["unknown"] == 5 and {item["name"] for item in result["items"]} == {name(seed) for seed in range(12)}


def test_nothing_is_clicked_where_the_cell_is_not_there_any_more():
    game = Bag({"家具": [(seed, 1) for seed in range(12)]}, page="bag")
    game.tab = "家具"
    vision = BagVision(RuntimeOps(game))
    row = vision.rows(vision.settle())[1]
    assert vision.read_card(row.centres[2], draw_cell(9)) == () and game.clicks == []
    assert vision.read_card(row.centres[2], row.cells[2]) == (name(6), "摆件·其他") and game.opened == [name(6)]
    # Selected already: its card is open.
    assert vision.read_card(row.centres[2], row.cells[2])[0] == name(6) and len(game.clicks) == 1


@pytest.mark.parametrize("view", [(1920, 1080), (1920, 1200), (3440, 1440)])
def test_a_card_is_read_in_the_proportions_of_the_game(view):
    """L1 undoes the width of an ultrawide screen itself, so the reader must not stretch it, too."""
    game = Bag({"家具": [(1, 1)]}, view=view)
    ops, seen = RuntimeOps(game), []
    ops.read = lambda image, roi, **options: seen.append(options["width_scale"]) or []  # type: ignore[method-assign]
    BagVision(ops).card(ops.observe())
    assert seen == [pytest.approx(game.frame_viewport.vertical_scale)]


def test_the_card_of_the_item_before_is_not_taken_for_this_one():
    game = Bag({"家具": [(seed, 1) for seed in range(12)]}, page="bag")
    game.tab, game.selected = "家具", 0
    vision = BagVision(RuntimeOps(game))
    row = vision.rows(vision.settle())[1]
    looks = []

    def late(seed):
        looks.append(seed)
        return (name(0 if len(looks) < 4 else seed), "摆件·其他")  # the ring moves before the card changes

    game.card_says = late
    assert vision.read_card(row.centres[1], row.cells[1])[0] == name(5)


def test_a_stop_while_cards_are_read_keeps_nothing(kept):
    game = Bag({"家具": [(seed, 1) for seed in range(12)]})

    def says(seed):
        game.stopped = len(game.opened) > 1
        return name(seed), "摆件·其他"

    game.card_says = says
    with pytest.raises(TaskStopped):
        scan(game, items=lacking(range(12), (4, 8)))
    assert kept.opened("furniture") == [] and kept.report()["status"] == "stopped"


# ── getting there ───────────────────────────────────────────────────────
def test_the_button_is_clicked_when_the_key_does_nothing(kept):
    game = Bag({"家具": [(seed, 1) for seed in range(4)]})
    game.key_works = False
    assert scan(game) is True
    assert game.keys == ["backpack"] and len(kept.report()["results"]["furniture"]["items"]) == 4


def test_an_open_backpack_is_used_as_it_is(kept):
    game = Bag({"家具": [(seed, 1) for seed in range(4)]}, page="bag")
    assert scan(game) is True and game.keys == []


def test_nothing_is_pressed_on_another_page(kept):
    game = Bag({"家具": [(0, 1)]}, page="shop")
    assert scan(game) is False
    assert game.keys == [] and game.clicks == [] and "主界面" in kept.report()["lines"][-1]


SELL_PAGE = ROOT / "tests/fixtures/glenn_sell/glenn_sell_0_main.png"
SELL_PAGE_WORDS = {"格连商店": (57, 14, 84, 22), "生物": (937, 1, 36, 19), "14986": (1125, 7, 64, 20),
                   "买东西": (121, 660, 62, 22), "选择出售物品": (693, 662, 118, 23)}


def test_the_recorded_sell_page_of_the_shop_is_not_taken_for_the_backpack(monkeypatch):
    """Review of #1606: it has the panel, the tabs and the grid of the backpack, and a click on a cell there puts the
    stack on the list of what to sell."""
    def read(*, roi, **_):
        x, y, w, h = roi
        return [OCRHit(word, box, 1.0) for word, box in SELL_PAGE_WORDS.items()
                if x <= box[0] and y <= box[1] and box[0] + box[2] <= x + w and box[1] + box[3] <= y + h]

    game, frame = Bag({}, page="sell"), read_image(SELL_PAGE)
    monkeypatch.setattr(game, "capture", lambda: frame)
    monkeypatch.setattr(game, "ocr", read)
    assert len(bag_grid.bag_rows(frame)) == 7
    with pytest.raises(DetectionFailed, match="格连商店.*请关掉"):
        BagVision(RuntimeOps(game)).open()
    assert game.keys == game.clicks == []


@pytest.mark.parametrize("when", ["from the start", "while the list is turned", "while cards are opened"])
def test_nothing_is_touched_on_the_sell_page_of_the_shop(kept, when):
    game = Bag({"家具": [(seed, 1) for seed in range(60)]}, page="sell" if when == "from the start" else "world")
    touched = []

    def open_shop():
        game.page = "sell"
        touched.append((game.moves, game.wheels, len(game.clicks)))

    if when == "from the start":
        open_shop()
    elif when == "while the list is turned":
        game.on_move = lambda: open_shop() if game.y > 300 and not touched else None
    else:
        game.card_says = lambda seed: open_shop() or (name(seed), "摆件·其他")
    assert scan(game, items=lacking(range(60), (3, 21, 40))) is (when == "while cards are opened")
    assert (game.moves, game.wheels, len(game.clicks)) == touched[0] and game.for_sale == []
    assert "格连商店" in "".join(kept.report()["lines"])


def test_the_wheel_takes_over_when_drags_do_nothing(kept):
    game = Bag({"家具": [(seed, 1) for seed in range(60)]})
    game.drag_works = False
    assert scan(game) is True
    assert len(kept.report()["results"]["furniture"]["items"]) == 60 and game.wheels > 5


def test_a_changed_page_ends_the_scan(kept):
    game = Bag({"家具": [(seed, 1) for seed in range(60)], "服装": [(seed, 1) for seed in range(60)]})

    def leave():
        if game.y > 300:
            game.tab, game.y = "服装", 0.0

    game.on_move = leave
    assert scan(game) is False
    assert kept.report()["results"] == {} and "已经不在" in kept.report()["lines"][-1]


def test_a_stop_is_reported_and_passed_on(kept):
    game = Bag({"家具": [(seed, 1) for seed in range(60)]})
    game.on_move = lambda: setattr(game, "stopped", game.y > 300)
    with pytest.raises(TaskStopped):
        scan(game)
    assert kept.report()["status"] == "stopped"


@pytest.mark.parametrize("params", [{}, {"session": "x", "tabs": ["furniture"]}, {"session": SESSION, "tabs": ["food"]},
                                    {"session": SESSION, "tabs": "furniture"}])
def test_parameters_that_make_no_sense_start_nothing(kept, params):
    game = Bag({})
    assert bag_scan_task(macros(game), params) is False
    assert game.keys == [] and "未开始" in game.logs[-1]


def test_the_tabs_run_in_the_backpacks_order():
    tabs = ["others", "furniture", "clothing", "creatures", "planting", "consumables", "fruit"]
    assert [tab.title for tab in BagPlan.parse({"session": SESSION, "tabs": tabs}).tabs] == [
        "消耗品", "种植及材料", "生物", "服装", "家具", "其他"]


# ── the other tabs ──────────────────────────────────────────────────────
def goods(seeds, without=(), shared=()) -> dict[str, LivingItems]:
    """What the tabs besides 家具 and 服装 hold: icons only of some of ``seeds``."""
    items = living(seeds)
    listed = replace(items, complete=False, ordered=False, ids=tuple(1000 + seed for seed in seeds),
                     shared=frozenset(name(seed) for seed in shared),
                     pictures=tuple(None if seed in without else picture for seed, picture in zip(seeds, items.pictures)))
    return {tab: listed for tab in cooking_resources.GOODS_TABS}


GOODS = tuple(seed for seed in range(30) if quality_of(seed) != item_pictures.SHIMMER)


def test_goods_without_an_icon_are_opened_once_however_many_stacks_there_are(kept):
    items = goods(GOODS, without=(2, 11, 20))
    stacks = [(2, 7), (2, 35), (20, 1), (0, 5), (11, 42), (11, 42), (11, 30), (3, 1), (20, 4)]
    game = Bag({"种植及材料": stacks})
    assert scan(game, ["planting"], items) is True
    result = kept.report()["results"]["planting"]
    assert result["items"] == [{"name": name(seed), "count": count, "id": 1000 + seed} for seed, count in stacks]
    assert (result["cells"], result["unknown"]) == (9, 0)
    assert sorted(game.opened) == sorted(name(seed) for seed in (2, 11, 20))
    assert sorted(name for name, _ in kept.opened("planting")) == sorted((name(2), name(11), name(20)))

    again = Bag({"种植及材料": stacks})
    assert scan(again, ["planting"], items) is True
    assert again.opened == [] and kept.report()["results"]["planting"] == result


def test_creatures_are_reported_with_their_stars(kept):
    cells = [(0, 2, 0, 3), (0, 14, 0, 2), (1, 14, 0, 1), (7, 1, 0, 1), (8, 3, 0, 2)]
    game = Bag({"生物": cells})
    assert scan(game, ["creatures"], goods(GOODS, without=(7,))) is True
    found = [(item["name"], item["count"], item["stars"]) for item in kept.report()["results"]["creatures"]["items"]]
    assert found == [(name(seed), count, stars) for seed, count, _, stars in cells] and game.opened == [name(7)]


def test_items_that_share_a_picture_are_opened_every_time_and_never_kept(kept):
    """Seedlings: 花苗 of every flower look the same, so only the card tells which one it is."""
    items = goods(GOODS, without=(2, 7), shared=(2, 7))
    game = Bag({"种植及材料": [(2, 3), (2, 10)]})
    game.card_says = lambda _: (name(7 if game.selected == 0 else 2), "幼苗")
    assert scan(game, ["planting"], items) is True
    assert [item["name"] for item in kept.report()["results"]["planting"]["items"]] == [name(7), name(2)]
    assert len(game.opened) == 2 and kept.opened("planting") == []


def test_a_run_of_items_that_share_a_picture_keeps_every_one_and_its_number(kept):
    """Review of #1606: 28 kinds of seedlings, which only their numbers and their cards tell apart."""
    kinds, others = range(1000, 1028), [seed for seed in OTHERS if seed != 2][:14]
    cells = [(seed, 5) for seed in others[:6]] + [(kind, 2 + kind * 7 % 58) for kind in kinds] + [(seed, 8) for seed in others[6:]]
    listed = living(others)
    items = {"planting": LivingItems((*listed.names, *map(name, kinds)), np.array([*listed.quality, *[0] * 28], np.uint8),
                                     (*listed.pictures, *[None] * 28), complete=False, ordered=False,
                                     shared=frozenset(map(name, kinds)), ids=tuple(range(1, 43)))}
    game = Bag({"种植及材料": cells})
    game._cells |= {pair: draw_cell(2, pair[1]) for pair in cells if pair[0] in kinds}
    assert scan(game, ["planting"], items) is True
    result = kept.report()["results"]["planting"]
    assert [(item["name"], item["count"]) for item in result["items"]] == [(name(seed), count) for seed, count in cells]
    assert (result["cells"], result["unknown"]) == (42, 0)


def test_the_number_of_an_item_is_open_when_its_rows_may_have_been_joined_wrong(kept):
    """One tab ends with a run of one item that is longer than a page: how many rows of it there are cannot be seen."""
    game = Bag({"种植及材料": [(seed, 5) for seed in OTHERS[:8]] + [(3, 99)] * 64})
    assert scan(game, ["planting"], goods(GOODS)) is True
    result = kept.report()["results"]["planting"]
    assert {item["name"] for item in result["items"] if item["count"] is None} == {name(3)}
    assert result["unknown"] == 1 and [item["count"] for item in result["items"][:8]] == [5] * 8


def test_an_item_that_shares_its_picture_is_opened_even_when_only_its_icon_is_here(kept):
    """Review of #1606: with single icons downloaded, nothing here may look like the one that is."""
    game = Bag({"种植及材料": [(2, 3), (0, 1)]})
    game.card_says = lambda _: (name(7), "幼苗")
    assert scan(game, ["planting"], goods(GOODS, without=(7,), shared=(2, 7))) is True
    assert [item["name"] for item in kept.report()["results"]["planting"]["items"]] == [name(7), name(0)]


def test_a_picture_kept_of_an_item_that_shares_it_names_nothing(kept):
    """The list of such items can grow after the picture was kept."""
    save_pictures(bag_scan.opened_path("planting"), [(name(7), cell_picture(draw_cell(2)))], 1)
    game = Bag({"种植及材料": [(2, 3)]})
    assert scan(game, ["planting"], goods(GOODS, without=(2, 7), shared=(2, 7))) is True
    assert game.opened == [name(2)]


def test_an_item_in_no_list_is_opened_every_time_and_never_kept(kept):
    """A seedling that is new to the game looks like all others, which would be taken for it."""
    for before in ([], [("新花花苗", cell_picture(draw_cell(2)))]):  # one an earlier version kept
        save_pictures(bag_scan.opened_path("planting"), before, 1)
        game = Bag({"种植及材料": [(2, 3), (2, 10)]})
        game.card_says = lambda _: ("新花花苗" if game.selected == 0 else name(7), "幼苗")
        assert scan(game, ["planting"], goods(GOODS, without=(2, 7), shared=(7,))) is True
        assert [item["name"] for item in kept.report()["results"]["planting"]["items"]] == ["新花花苗", name(7)]
        assert len(kept.opened("planting")) == len(before)


def test_one_name_can_have_several_pictures(kept):
    """南天竹丛 is green or red, and the card says the same of both."""
    red = next(seed for seed in GOODS if seed > 2 and quality_of(seed) == quality_of(2))
    items = goods(GOODS, without=(2, red))
    for opened in (2, 0):
        game = Bag({"种植及材料": [(2, 3), (red, 10), (0, 1)]})
        game.card_says = lambda _: (name(2), "树木")
        assert scan(game, ["planting"], items) is True
        found = [(item["name"], item["count"]) for item in kept.report()["results"]["planting"]["items"]]
        assert found == [(name(2), 3), (name(2), 10), (name(0), 1)] and len(game.opened) == opened


def test_only_the_newest_pictures_of_a_name_are_kept():
    pictures = [(name, cell_picture(draw_cell(seed))) for seed, name in enumerate("甲乙甲甲乙")]
    assert [(name, picture is pictures[at][1]) for at, (name, picture) in zip((1, 2, 3, 4), item_pictures.newest(pictures, 2))] == [
        ("乙", True), ("甲", True), ("甲", True), ("乙", True)]


@pytest.mark.parametrize("texts, found", [
    (("有名温泉券",), "有名温泉券"),   # no table has it
    (("", "树木"), None),              # only the kind was read
    ((name(3)[:-1] + "丁",), None),    # a character away from a listed name: misread
    (("Lv.3",), None),
])
def test_a_name_no_table_has_is_reported_as_the_card_says_it(kept, texts, found):
    items = goods(GOODS, without=(2,))
    game = Bag({"其他": [(2, 6), (0, 1)]})
    game.card_says = lambda _: texts
    assert scan(game, ["others"], items) is True
    result = kept.report()["results"]["others"]
    assert [item for item in result["items"] if item["name"] != name(0)] == ([{"name": found, "count": 6}] if found else [])
    assert result["unknown"] == (0 if found else 1)
    if found:  # it may look like others the tables do not have, so it is opened again
        again = Bag({"其他": [(2, 6), (0, 1)]})
        again.card_says = game.card_says
        assert scan(again, ["others"], items) is True and again.opened == game.opened
        assert kept.report()["results"]["others"] == result


def test_an_item_with_the_name_of_another_one_does_not_get_its_id(kept):
    """Two things can have one name. Only one of them is listed when the quality of the other is not known."""
    items = goods(GOODS)
    other = next(seed for seed in GOODS if quality_of(seed) != quality_of(3))
    game = Bag({"种植及材料": [(other, 3), (3, 4)]})
    game.card_says = lambda _: (name(3), "树木")
    assert scan(game, ["planting"], {**items, "planting": replace(items["planting"], pictures=tuple(
        None if seed == other else picture for seed, picture in zip(GOODS, items["planting"].pictures)))}) is True
    assert kept.report()["results"]["planting"]["items"] == [
        {"name": name(3), "count": 3}, {"name": name(3), "count": 4, "id": 1003}]


def test_the_card_decides_when_a_kept_picture_and_the_icons_disagree(kept):
    items = goods(GOODS)
    save_pictures(bag_scan.opened_path("others"), [(name(3), cell_picture(draw_cell(8)))], 1)
    game = Bag({"其他": [(8, 1), (0, 1)]})
    assert scan(game, ["others"], items) is True
    assert [item["name"] for item in kept.report()["results"]["others"]["items"]] == [name(8), name(0)]
    assert game.opened == [name(8)]


def seed_bags(*fruits) -> list[np.ndarray]:
    """Icons that differ only in the colour of a small spot."""
    bags = [icon(1) for _ in fruits]
    for bag, fruit in zip(bags, fruits):
        cv2.circle(bag, (80, 80), 17, (*fruit, 255), -1)
    return bags


def test_goods_that_differ_in_a_small_spot_are_told_apart_there():
    red, green, orange, blue = (60, 60, 220), (60, 200, 60), (60, 140, 235), (220, 90, 60)

    def named(shown, *known, **changed):
        """What a cell with the spot ``shown`` is named, when the bags with the spots ``known`` have an icon."""
        bags = LivingItems(tuple(map(str, known)), np.full(len(known), quality_of(1), np.uint8), tuple(
            cv2.imencode(".png", bag)[1].tobytes() for bag in seed_bags(*known)), ordered=False)
        cell = icon_picture(seed_bags(shown)[0]).on(DISC_COLOURS[quality_of(1) - 1])
        matcher = ItemMatcher(replace(bags, **changed), {}, stacks=True)
        match, = matcher.name([matcher.look(np.roll(cell, (1, -1), axis=(0, 1)).clip(0, 255).astype(np.uint8))])
        return match.name if match.sure else None

    assert [named(shown, red, green, orange) for shown in (red, green, orange)] == [str(red), str(green), str(orange)]
    # One that is new to the game is none of them, whether it looks like several or like one.
    assert named(blue, red, green, orange) is None and named(blue, red) is None and named(red, red) == str(red)
    # Two with one picture, a tab most icons are missing for, an item whose look is another one's too.
    assert named(red, red, red, green) is None and named(red, red, orange, complete=False) is None
    assert named(red, red, green, shared=frozenset({str(red)})) is None


def test_a_look_is_only_the_same_when_no_spot_differs():
    cell = draw_cell(7)
    seen = SeenCells([(name(7), cell_picture(cell))])
    assert seen.name(draw_cell(7, 42, 0, 3)) == name(7)  # the number and the stars are not the item's
    assert seen.name(np.roll(cell, 1, axis=1)) == name(7)
    between = np.array([[1, 0, 1.3], [0, 1, -0.7]], np.float32)
    assert seen.name(cv2.warpAffine(cell, between, (64, 64), borderMode=cv2.BORDER_REPLICATE)) == name(7)
    other = cell.copy()
    cv2.circle(other, (34, 30), 5, tuple(int(255 - value) for value in cell[30, 34]), -1)  # such as another flower on a bag
    assert seen.name(other) is None
    seen.add(name(12), cell)  # two items that look the same
    assert seen.name(cell) is None


@pytest.mark.parametrize("stars", range(4))
@pytest.mark.parametrize("dx, dy", [(0, 0), (1, -1), (-1, 1)])
def test_stars_may_stand_a_pixel_beside_their_place(stars, dx, dy):
    assert BagVision.stars(np.roll(draw_cell(7, 5, 0, stars), (dy, dx), axis=(0, 1))) == stars


@pytest.mark.parametrize("stars", range(4))
@pytest.mark.parametrize("dx, dy", [(0.5, 0.0), (0.0, 0.5), (0.5, 0.5), (-0.5, 0.25)])
def test_stars_are_read_between_two_pixels(stars, dx, dy):
    move = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    cell = cv2.warpAffine(draw_cell(7, 5, 0, stars), move, (64, 64), borderMode=cv2.BORDER_REPLICATE)
    assert BagVision.stars(cell) == stars


def test_the_ring_of_a_selected_cell_is_not_taken_for_stars():
    cell = draw_cell(7, 5, 0, 1)
    away = np.hypot(*np.mgrid[-32:32, -32:32])
    cell[(away >= 29) & (away < 34)] = backpack.RING_COLOUR
    assert BagVision.stars(cell) == 0  # not certain
    other = draw_cell(7, 5, 0, 1)
    assert BagVision.stars(cell, [cell, other]) == 1  # another picture of the cell tells
    assert BagVision.stars(cell, [cell, other, draw_cell(7, 5, 0, 3)]) == 0  # they differ
    assert BagVision.stars(other, [cell, draw_cell(7, 5, 0, 3)]) == 1  # not asked when the cell is clear


def test_the_list_of_goods_is_up_to_date():
    spec = importlib.util.spec_from_file_location("build_bag_items", ROOT / "scripts/build_bag_items.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert cooking_resources.BAG_LIST.read_text(encoding="utf-8") == script.item_list()


def test_a_name_with_characters_ocr_takes_for_others_is_found():
    known = BagNames(bag_goods(icons=Path("none"))["others"], {}, [], stacks=True)
    assert known.on_card(draw_cell(2), ("锯角雪茧", "昆虫")) == "锯角雪萤"
    assert known.on_card(draw_cell(0), ("酢浆灰蝶", "昆虫")) == "酢漿灰蝶"
    assert known.on_card(draw_cell(2), ("酢浆灰蝶", "昆虫")) is None  # not of that quality
    # Two things of one name are found on the disc of either.
    known = BagNames(bag_goods(icons=Path("none"))["planting"], {}, [], stacks=True)
    assert [known.on_card(draw_cell(seed), ("竹子", "树木")) for seed in (0, 1, 2)] == [
        "竹子" if quality_of(seed) in (1, 2) else None for seed in (0, 1, 2)]
    assert known.on_card(draw_cell(0), ("枯菱番茄株", "蔬菜株")) == "枯萎番茄株"
    # No table has the quality of a ticket.
    assert known.on_card(draw_cell(2), ("街市互助牌", "娱乐用具")) == "街市互助牌"


def test_a_listed_name_is_found_as_the_reader_writes_it():
    """Review of #1606: the reader writes 鱂 as 鳉, so the card of 黑珍珠鱂, an ingredient, never named it."""
    items = bag_goods(icons=Path("none"))["creatures"]
    changed = {name: quality for name, quality in zip(items.names, items.quality.tolist()) if normalize_zh_ocr(name) != name}
    assert changed["黑珍珠鱂"] == 3
    for name, quality in changed.items():
        assert item_names.name_on_card(items, quality, (normalize_zh_ocr(name),)) == name


def test_goods_come_with_the_pictures_of_the_program(tmp_path):
    (tmp_path / "独角仙.png").write_bytes(cv2.imencode(".png", icon(1))[1].tobytes())
    tabs = bag_goods(icons=tmp_path, pack=tmp_path / "none.npz")
    items = tabs["planting"]
    assert len(items.names) == len(items.ids) == len(set(items.ids)) and not items.ordered
    assert len(set(zip(items.names, items.quality.tolist()))) == len(items.names)  # what tells them apart
    pictured = {tab: {name for name, picture in zip(goods.names, goods.pictures) if picture is not None}
                for tab, goods in tabs.items()}
    # Each tab has the pictures of what it can show: a crop is in two of them.
    assert "独角仙" in pictured["creatures"] and "番茄" in pictured["consumables"] & pictured["planting"]
    assert "鲜笃鱼汤" in pictured["consumables"] and "石英" not in pictured["planting"]
    assert not {"番茄", "鲜笃鱼汤"} & pictured["creatures"] and "独角仙" not in pictured["planting"] | pictured["others"]
    assert not any(goods.complete for goods in tabs.values())
    # One picture for many: the seedlings of flowers, withered plants. The sizes of a crop have their own.
    assert {"白百合花苗", "枯萎菠萝株"} <= items.shared
    assert not {"石英", "白百合花苞", "独角仙", "菠萝种子", "奇异菠萝株", "丰硕菠萝株", "菠萝株"} & items.shared


def test_goods_take_their_icons_from_the_pack_too(tmp_path):
    (tmp_path / "珊瑚枝.png").write_bytes(cv2.imencode(".png", icon(1))[1].tobytes())
    blob = cv2.imencode(".webp", icon(2))[1].tobytes()
    path = pack(tmp_path / "pack.npz", section=np.array([0, 2, 2, 2], np.uint8), ends=np.arange(1, 5) * len(blob),
                names=np.array(["石英", "碎石", "竹子", "番茄"]), pictures=np.frombuffer(blob * 4, np.uint8))
    items = bag_goods(icons=tmp_path, pack=path)["planting"]
    pictures = dict(zip(zip(items.ids, items.names), items.pictures))
    # Not what has the name of a good but is furniture, nor what the program has a picture of. Of the
    # two things called 竹子 the icon shows the first.
    assert {key for key, picture in pictures.items() if isinstance(picture, bytes) and picture == blob} == {
        (items.number("碎石", 1), "碎石"), (30109, "竹子")}
    assert pictures[items.number("珊瑚枝", 1), "珊瑚枝"] == tmp_path / "珊瑚枝.png"


def test_the_goods_with_an_icon_in_the_pack_are_those_the_program_has_no_picture_of():
    load = lambda file: json.loads((ROOT / "client/src/data" / file).read_text(encoding="utf-8"))
    goods_icons, all_icons = load("bagWikiIcons.json"), load("aggregatorWikiIcons.json")
    listed = {name for _, name, _, _ in cooking_resources._bag_list(cooking_resources.BAG_LIST)}
    drawn = set(cooking_resources.dish_icons()) | set(cooking_resources.ingredient_pictures().by_name)
    assert set(goods_icons) <= listed - drawn
    assert all(all_icons.get(name, path) == path for name, path in goods_icons.items())


def test_a_tab_is_complete_when_all_it_can_show_has_an_icon(tmp_path):
    items = bag_goods(icons=tmp_path)["creatures"]
    drawn = cv2.imencode(".png", icon(1))[1].tobytes()
    for number, name in zip(items.ids, items.names):
        if cooking_resources.TAB_OF_GROUP.get(number // 1000) == "creatures" and name not in items.shared:
            (tmp_path / f"{name}.png").write_bytes(drawn)
    tabs = bag_goods(icons=tmp_path)
    assert tabs["creatures"].complete and not tabs["planting"].complete


def test_the_goods_go_by_the_names_of_the_game():
    items = bag_goods(icons=Path("none"))["planting"]
    assert {"碎石", "水稻", "星纹草地"} <= set(items.names) and not {"石制", "稻米", "竹制"} & set(items.names)
    assert items.number("竹子", 2) == 30109 and items.number("竹子", 1) == 50270  # a wood, and a plant
    assert items.number("竹子", 3) is None and items.number("甲", 1) is None


# ── numbers ─────────────────────────────────────────────────────────────
class Reader:
    """L1 as far as reading a number needs it: each call gives the next of ``texts``."""

    def __init__(self, *texts: tuple[str, float]):
        self.texts = list(texts)

    def read(self, frame, roi, **_):
        text, score = self.texts.pop(0)
        return [OCRHit(text, (0, 0, 10, 10), score)] if text else []


def count(cell: np.ndarray, *texts: tuple[str, float], views=()) -> int | None:
    return BagVision(Reader(*texts)).count(cell, views)  # type: ignore[arg-type]


def larger(cell: np.ndarray) -> np.ndarray:
    """The cell as the game draws it when it is selected, its number away from its usual place."""
    return cv2.warpAffine(cell, np.float32([[1.12, 0, -3], [0, 1.12, -7]]), (64, 64), borderMode=cv2.BORDER_REPLICATE)


@pytest.mark.parametrize("number", (3, 36, 48))
def test_the_number_of_a_selected_item_is_read_and_never_taken_for_none(number):
    # Realtest 2026-12-22: three benches, the item selected, were counted as one.
    cell, said = larger(draw_cell(3, number)), str(number)
    assert count(cell, (said, 1.0), (said, 1.0)) == number
    assert count(cell, ("-" + said, 0.9), ("", 0.0)) == number  # the edge of the item, next to it
    assert count(cell, ("8", 1.0), ("8", 1.0)) is None  # not what the cell shows
    assert count(cell, ("1" + said, 1.0), ("1" + said, 1.0)) is None
    assert count(cell, ("1", 1.0), ("1", 1.0)) is None  # a single item has no number at all
    assert count(cell, ("", 0.0), ("", 0.0)) is None


def test_artwork_alone_is_one_item():
    assert count(draw_cell(3)) == 1  # nothing there is like a digit, so OCR is not asked


@pytest.mark.parametrize(("shape", "strokes", "edge"), [
    (7, (64, 110, 150), (135, 166, 220)), (3, (56, 74, 80), (40, 126, 70))])
def test_artwork_with_the_shape_of_a_digit_is_no_number(shape, strokes, edge):
    # Realtest 2026-12-22: the skirts of a pink tent, like a 7, and the edge of a green screen left their counts open.
    assert [seen.digit for seen in bag_numbers.digits(draw_cell(3, shape))] == [str(shape)]
    assert count(draw_cell(3, shape, colours=(strokes, edge)), ("D", 0.4), ("", 0.0)) == 1


@pytest.mark.parametrize("blur", (1.5, 2.5))
def test_a_number_that_hardly_shows_is_left_to_ocr(blur):
    # As on a pale bowl, where the light outline does not stand out.
    cell = cv2.GaussianBlur(draw_cell(3, 6), (0, 0), blur)
    assert 0 < max(seen.score for seen in bag_numbers.digits(cell)) < bag_numbers.CLEAR
    assert count(cell, ("6", 1.0), ("6", 1.0)) == 6
    assert count(cell, ("6", 0.93), ("", 0.0)) is None


def test_artwork_beside_a_number_does_not_join_it():
    # The feet of a bench are like a "1", but higher than the 3 next to them.
    cell = draw_cell(3, 3)
    ghost = np.roll(draw_cell(3, 13), -4, axis=0)
    cell[30:50, 41:49] = ghost[30:50, 41:49]
    assert count(cell) == 3


def test_other_pictures_of_a_cell_settle_a_number_one_does_not_show():
    poor, plain = larger(draw_cell(3, 36)), draw_cell(3, 36)
    unread = [("", 0.0), ("", 0.0)]
    assert count(poor, *unread, views=[poor, plain]) == 36  # read once, though it is one of them
    assert count(poor, *unread, views=[plain, draw_cell(3, 8)]) is None  # they differ
    covered = draw_cell(3)  # as when the cursor is over the number
    assert count(poor, *unread, views=[covered, poor]) is None
    assert count(poor, *unread, views=[covered, covered]) == 1


# ── the grid ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("scrolled", range(0, 69, 4))
def test_rows_are_placed_right_where_the_list_fades_out(scrolled):
    game = Bag({"家具": [(seed, 1) for seed in range(66)]})
    game.page, game.tab, game.y = "bag", "家具", scrolled
    rows = BagVision(RuntimeOps(game)).rows(BagVision(RuntimeOps(game)).settle())
    assert len(rows) >= 7
    for row in rows:
        nearest = round((row.y + scrolled - FIRST_ROW) / bag_grid.ROW_PITCH)
        assert abs(FIRST_ROW + nearest * bag_grid.ROW_PITCH - scrolled - row.y) <= 2


def test_a_covered_disc_does_not_lose_its_cell():
    game = Bag({"家具": [(seed, 1) for seed in range(32)]}, page="bag")
    game.tab = "家具"
    assert [len(row.cells) for row in bag_grid.bag_rows(game.capture())] == [4] * 8
    game.cover = (1070, 125)  # over the edge of a disc of the second row
    assert len(bag_grid._discs(game.capture())[0]) < 32
    assert [len(row.cells) for row in bag_grid.bag_rows(game.capture())] == [4] * 8


def test_pages_that_share_no_row_are_refused():
    game = Bag({"家具": [(seed, 1) for seed in range(100)]}, page="bag")
    game.tab = "家具"
    cells = BagList()
    cells.add(bag_grid.bag_rows(game.capture()))
    game.y = 1200.0
    with pytest.raises(DetectionFailed, match="接不上"):
        cells.add(bag_grid.bag_rows(game.capture()), bag_grid.Move(1200.0))


OTHERS = tuple(seed for seed in GOODS if seed != 3)


def joined(cells: list[tuple[int, int]], slack: float = 9.0) -> tuple[BagList, list[int], list[int]]:
    """The list of a tab, joined from its pages, and the rows every page was placed at and belongs to."""
    game = Bag({"种植及材料": cells}, page="bag")
    game.tab, pages, moved, placed, real = "种植及材料", BagList(), 0.0, [], []
    while True:
        page = bag_grid.bag_rows(game.capture())
        pages.add(page, bag_grid.Move(moved, bag_grid.ROW_PITCH / 2))
        placed.append(pages._top)
        real.append(round((page[0].y + game.y - FIRST_ROW) / bag_grid.ROW_PITCH))
        if game.y == game._end():
            return pages, placed, real
        moved, game.y = 275.0, min(game._end(), game.y + 275.0 - slack)


@pytest.mark.parametrize("before", range(4))
@pytest.mark.parametrize("stacks, after", [(20, 12), (24, 12), (32, 12), (44, 30)])
@pytest.mark.parametrize("numbers", ["99 but for the last one", "all different"])
def test_a_long_run_of_one_item_is_joined_where_it_belongs(stacks, after, before, numbers):
    """Review of #1606: of the places that fitted one was taken, so that rows were lost or counted twice."""
    run = [99] * (stacks - 1) + [41] if numbers.startswith("99") else [2 + index * 7 % 59 for index in range(stacks)]
    cells = [(seed, 5) for seed in OTHERS[:before]] + [(3, number) for number in run] + [(seed, 8) for seed in (OTHERS * 2)[before:after]]
    pages, placed, real = joined(cells, slack=5.0 + 4 * before)
    # The last move is short. When it ends among stacks that are all the same, how far it went cannot be seen.
    seen_before = cells[4 * real[-1]:4 * (real[-2] + 8)] if len(real) > 1 else []
    assert bool(pages.loose) == (len(seen_before) > 4 and set(seen_before) == {(3, 99)})
    if not pages.loose:
        assert placed == real and len(pages) == len(cells)


def test_a_run_of_one_item_to_the_end_of_the_list_leaves_its_rows_open():
    pages, _, _ = joined([(seed, 5) for seed in OTHERS[:8]] + [(3, 99)] * 64)
    assert pages.loose and all(pages.views((row, 0)) for row in pages.loose)


def test_rows_stay_open_until_the_list_goes_further_down():
    """At its end the list is moved away and back to see that it stops there. That page is none further down, and does
    not show that the move before it was a whole one."""
    game = Bag({"种植及材料": [(3, 99)] * 40}, page="bag")
    game.tab, pages, end = "种植及材料", BagList(), game._end()
    pages.add(bag_grid.bag_rows(game.capture()))
    for game.y, move in ((end, bag_grid.Move(275.0, bag_grid.ROW_PITCH / 2)), (end - 44, bag_grid.Move(230.0, 103.0)),
                         (end, bag_grid.Move(275.0, bag_grid.ROW_PITCH / 2))):
        pages.add(bag_grid.bag_rows(game.capture()), move)
        assert pages.loose


def test_the_recorded_pages_of_one_list_are_joined():
    """Two pictures of 格连商店's page, whose grid is the same. Three of the cells were selected in between."""
    first, second = (bag_grid.bag_rows(read_image(SELL_PAGE.with_name(name)))
                     for name in ("glenn_sell_0_main.png", "glenn_sell_3_qty14_1star.png"))
    pages = BagList()
    pages.add(first)
    pages.add(second, bag_grid.Move(3 * bag_grid.ROW_PITCH, bag_grid.ROW_PITCH / 2))
    assert (pages._top, len(pages)) == (3, 40) and not pages.loose
    assert [[bag_numbers.plain_number(cell) for cell in row.cells.values()] for row in (first[3:] + second[4:])] == [
        [1, 1, 1, 4], [3, 18, 2, 1], [2, 13, 1, 2], [25, 3, 3, 3], [1, 14, 3, 2], [6, 3, 2, 4], [1, 4, 24, 4]]


# ── telling items apart ─────────────────────────────────────────────────
def album_view(seed: int, moment: int = 0) -> np.ndarray:
    """The item as the album shows it: on the wide disc, above its name."""
    crop = np.full((160, 180, 3), item_pictures.PAPER, np.float32)
    quality = quality_of(seed)
    start = end = shimmering(180, moment)
    if quality != item_pictures.SHIMMER:
        start, end = (np.array(colour, np.float32) for colour in item_pictures.ALBUM_DISCS[quality])
    y, x = np.mgrid[:160, :180]
    disc = ((x - 90) / 69) ** 2 + ((y - 72) / 49) ** 2 < 1
    down = np.clip((y - 74) / 44, 0, 1)[:, :, None]
    crop[disc] = np.broadcast_to(start + (end - start) * down, crop.shape)[disc]
    small = cv2.resize(icon(seed), (118, 118), interpolation=cv2.INTER_AREA)[12:].astype(np.float32)
    cover = small[:, :, 3:] / 255
    area = crop[:106, 31:149]
    area[:] = area * (1 - cover) + small[:, :, :3] * cover
    return crop.astype(np.uint8)


NOTHING = living([])


def tell(matcher: ItemMatcher, cell: np.ndarray):
    """One cell on its own."""
    return matcher.name([matcher.look(cell)])[0]


def bare(seeds) -> LivingItems:
    """The names and qualities of items whose icons are missing."""
    items = living(seeds)
    return replace(items, complete=False, pictures=(None,) * len(items.names))


def test_the_album_shows_quality_and_item():
    pictures = {name(seed): album_picture(album_view(seed)) for seed in range(30)}
    assert [picture.quality for picture in pictures.values()] == [quality_of(seed) for seed in range(30)]
    matcher = ItemMatcher(bare(range(30)), pictures, stacks=True)
    matches = [tell(matcher, draw_cell(seed)) for seed in range(30)]
    assert all(match.name == name(seed) for seed, match in enumerate(matches) if match.sure)
    assert sum(match.sure for match in matches) >= 27


@pytest.mark.parametrize("synced", range(len(SHIMMERS)))
def test_the_shimmering_disc_may_have_changed_its_colour_since_the_sync(synced):
    seeds = [seed for seed in range(60) if quality_of(seed) == item_pictures.SHIMMER]
    pictures = {name(seed): album_picture(album_view(seed, synced)) for seed in seeds}
    assert {picture.quality for picture in pictures.values()} == {item_pictures.SHIMMER}
    matcher = ItemMatcher(bare(seeds), pictures, stacks=True)
    for moment in range(len(SHIMMERS)):
        cells = {seed: draw_cell(seed, moment=moment) for seed in seeds}
        assert {item_pictures.cell_disc(cell)[0] for cell in cells.values()} == {item_pictures.SHIMMER}
        matches = {seed: tell(matcher, cell) for seed, cell in cells.items()}
        assert all(match.name == name(seed) for seed, match in matches.items() if match.sure)
        assert sum(match.sure for match in matches.values()) >= len(seeds) - 1


def test_icons_name_every_item_without_a_sync():
    matcher = ItemMatcher(living(range(60)), {}, stacks=True)
    assert [tell(matcher, draw_cell(seed)).name for seed in range(60)] == [name(seed) for seed in range(60)]


@pytest.mark.parametrize("dx, dy", [(0, 4), (-3, 1), (4, -4)])
def test_an_item_may_stand_beside_its_pictures_place(dx, dy):
    matcher = ItemMatcher(living(range(60)), {}, stacks=True)
    for seed in (3, 8, 26):
        flat = np.empty((64, 64, 3), np.float32)
        flat[:] = DISC_COLOURS[quality_of(seed) - 1]
        whole = icon_picture(icon(seed))
        moved = item_pictures.ItemPicture(*(np.roll(layer, (dy, dx), axis=(0, 1)) for layer in (whole.paint, whole.cover, whole.clear)))
        match = tell(matcher, moved.on(flat).astype(np.uint8))
        assert match.sure and match.name == name(seed) and match.score > 0.97


def twins(*others: int) -> LivingItems:
    """物品5 and 物品10, whose icons are the same, with other items around them."""
    items = living(sorted({5, 10, *others}))
    pictures = list(items.pictures)
    pictures[items.names.index(name(10))] = pictures[items.names.index(name(5))]
    return replace(items, pictures=tuple(pictures))


def test_two_items_that_look_alike_are_not_told_apart_on_their_own():
    match = tell(ItemMatcher(twins(), {}, stacks=True), draw_cell(5))
    assert match.score > 0.95 and not match.sure


def test_the_place_in_the_list_tells_items_that_look_alike():
    assert quality_of(5) == quality_of(10)
    matcher = ItemMatcher(twins(*range(20)), {}, stacks=True)

    def named(seeds):
        """The list as the game would show it; 物品10 looks like 物品5."""
        looks = [matcher.look(draw_cell(5 if seed == 10 else seed)) for seed in seeds]
        return [match.name if match.sure else None for match in matcher.name(looks)]

    both = list(range(20))
    assert named(both) == [name(seed) for seed in both]
    after = [seed for seed in both if seed != 5]
    assert named(after) == [name(seed) for seed in after]
    # Nothing between the two: it could be either.
    alone = [seed for seed in both if seed not in (5, 6, 7, 8, 9)]
    assert named(alone) == [None if seed == 10 else name(seed) for seed in alone]
    # Sorted another way, no place says anything.
    mixed = both[::-1]
    assert named(mixed) == [None if seed in (5, 10) else name(seed) for seed in mixed]


def test_clothing_repeats_and_furniture_does_not():
    seeds = sorted([*range(30), 5])
    for stacks in (True, False):
        matcher = ItemMatcher(living(range(32)), {}, stacks=stacks)
        named = [match.name for match in matcher.name([matcher.look(draw_cell(seed)) for seed in seeds]) if match.sure]
        assert named == [name(seed) for seed in seeds if not stacks or seed != 5]


def test_a_poor_cell_between_two_of_the_same_piece_is_not_certain():
    """Review of #1602: leaving the cell out was thought to cost one of the two around it."""
    items = living(range(32))
    places = [*range(12), 12, 12, 12, *range(13, 24)]
    looks = [Look({place: 0.50 if index == 13 else 0.95}) for index, place in enumerate(places)]
    named = ItemMatcher(items, {}, stacks=False).name(looks)
    assert [match.sure for match in named] == [index != 13 for index in range(len(places))]
    assert [match.name for match in named] == [items.names[place] for place in places]


def test_an_item_out_of_its_place_is_not_certain():
    seeds = [*range(25), 3, *range(25, 45)]
    matcher = ItemMatcher(living(range(45)), {}, stacks=False)
    matches = matcher.name([matcher.look(draw_cell(seed)) for seed in seeds])
    assert [match.sure for match in matches] == [index != 25 for index in range(len(seeds))]


def test_names_read_a_little_wrong_in_the_album_find_their_item():
    items = LivingItems(("膨膨杏鲍菇服", "嘭嘭杏鲍菇服", "深澜背带裙", "烈火萝萝", "甲乙丙丁", "甲乙丙戊"),
                        np.array([1, 2, 2, 2, 3, 3], np.uint8), (b"",) * 6)

    def found(read: str, quality: int | None, album=()):
        return item_names.album_name(items, read, quality, album)

    assert found("嘭嘭杏鲍菇服", 2) == "嘭嘭杏鲍菇服"
    assert found("膨嘭杏鲍菇服", 2) == "嘭嘭杏鲍菇服"  # the quality leaves only one
    assert found("膨嘭杏鲍菇服", None) is None
    assert found("深澜背帯裙", 2) == "深澜背带裙" and found("深澜背裙", 2) == "深澜背带裙"
    assert found("深澜背帯裙", 2, album=["深澜背带裙"]) is None  # that one was read by its own name
    assert found("3烈火萝萝", 2) == found("烈火萝萝x", 2) == "烈火萝萝"
    assert found("甲乙丙己", 3) is None and found("新的家具", 3) is None


@pytest.mark.parametrize("one, other, expected", [
    ("甲乙", "甲乙", False), ("甲乙", "甲丙", True), ("甲乙", "甲", True), ("乙", "甲乙", True), ("甲乙丙", "甲丙", True),
    ("甲乙", "乙甲", False), ("甲乙丙", "甲", False), ("甲乙丙丁", "甲丙乙丁", False)])
def test_one_edit(one, other, expected):
    assert item_names.one_edit(one, other) is expected and item_names.one_edit(other, one) is expected


def test_an_item_is_not_taken_for_a_look_alike_whose_picture_is_missing():
    """物品10 has 物品5's icon. Only 物品5 was synced or opened before; the cell may be either."""
    seen = {name(5): album_picture(album_view(5))}
    opened = [(name(5), item_pictures.cell_picture(draw_cell(5)))]
    pair = twins(*range(20))
    pair = replace(pair, alike={5: ((10, 1.0),), 10: ((5, 1.0),)})
    one_icon = replace(pair, complete=False, pictures=tuple(None if place == 10 else picture for place, picture in enumerate(pair.pictures)))
    for items in (pair, one_icon):
        for matcher in (ItemMatcher(items, seen, stacks=True), ItemMatcher(items, {}, opened, stacks=True)):
            assert not tell(matcher, draw_cell(5)).sure
        both = ItemMatcher(items, {}, [*opened, (name(10), item_pictures.cell_picture(draw_cell(11)))], stacks=True)
        assert tell(both, draw_cell(5)).name == name(5)
    alone = replace(one_icon, alike={})
    assert tell(ItemMatcher(alone, {}, opened, stacks=True), draw_cell(5)).sure  # what the list of look-alikes is for


def test_an_item_without_any_picture_is_never_certain():
    items = replace(living(range(12)), alike={3: ((8, 1.0),)}, complete=False)
    items = replace(items, pictures=tuple(None if place == 8 else picture for place, picture in enumerate(items.pictures)))
    matcher = ItemMatcher(items, {}, stacks=True)
    looks = [matcher.look(draw_cell(3 if seed == 8 else seed)) for seed in range(12)]
    # The place in the list says 物品8, but nothing here shows what that looks like.
    assert [match.sure for match in matcher.name(looks)] == [seed != 8 for seed in range(12)]


def test_the_name_on_a_card_has_to_fit_the_quality_of_the_cell():
    items = LivingItems(("甲乙围栏", "甲乙丙戊", "嘭嘭杏鲍菇服", "1号花箱"), np.array([1, 1, 2, 1], np.uint8), (None,) * 4)
    known = BagNames(items, {}, [], stacks=True)
    white, blue = (draw_cell(next(seed for seed in range(9) if quality_of(seed) == quality)) for quality in (1, 2))
    assert known.on_card(blue, ("嘭嘭杏鲍菇服", "上衣·外套")) == "嘭嘭杏鲍菇服"
    assert known.on_card(blue, ("膨嘭杏鲍菇服", "上衣·外套")) == "嘭嘭杏鲍菇服"
    assert known.on_card(white, ("嘭嘭杏鲍菇服",)) is None
    assert known.on_card(white, ("甲乙国栏",)) == known.on_card(white, ("I甲乙国栏",)) == "甲乙围栏"
    assert known.on_card(white, ("1号花箱",)) == "1号花箱" and known.on_card(white, ("2号花箱",)) is None
    # One character off can be an item that is new to the game.
    assert known.on_card(white, ("甲乙丙己",)) is None and known.on_card(white, ()) is None


def test_no_pictures_no_match():
    assert tell(ItemMatcher(NOTHING, {}, stacks=True), draw_cell(1)) is None
    assert ItemMatcher(NOTHING, {}, stacks=True).name([]) == []


def test_a_quality_no_picture_has_is_no_match():
    assert quality_of(6) != quality_of(5)
    assert tell(ItemMatcher(living([5]), {}, stacks=True), draw_cell(6)) is None


def test_without_all_icons_a_poor_likeness_is_not_enough():
    whole = living(range(40))
    bare = LivingItems(whole.names, whole.quality, whole.pictures, complete=False)
    faint = Look({20: 0.68})
    for items, expected in ((whole, True), (bare, False)):
        matcher = ItemMatcher(items, {}, stacks=True)
        looks = [faint if seed == 20 else matcher.look(draw_cell(seed)) for seed in range(40)]
        assert [match.sure for match in matcher.name(looks)] == [expected or seed != 20 for seed in range(40)]


# ── the items, and where their icons come from ──────────────────────────
def test_the_programs_items_are_those_of_the_handbook_in_the_backpacks_order(tmp_path):
    found = cooking_resources.living_items(pack=tmp_path / "none.npz", icons=tmp_path / "none")
    for section, items in found.items():
        handbook = json.loads((ROOT / f"client/src/data/handbook/{section}.json").read_text(encoding="utf-8"))["items"]
        last = {"wall", "flooring"}
        handbook.sort(key=lambda item: (item["kind"] in last, -item["quality"], item["id"]))
        assert items.names == tuple(item["name"] for item in handbook)
        assert items.quality.tolist() == [item["quality"] for item in handbook]
        with pytest.raises(ValueError):
            items.quality[0] = 0
        assert not items.complete and set(items.icons()) == {None}


def pack(path, **changed):
    """An icon pack with one piece of furniture and one of clothing, and one without a picture."""
    blobs = [cv2.imencode(".webp", icon(seed))[1].tobytes() for seed in (1, 2)] + [b""]
    content = {"section": np.array([0, 1, 1], np.uint8), "names": np.array(["花野栖居舞台", "肤色 #1", "肤色 #2"]),
               "ends": np.cumsum([len(blob) for blob in blobs]), "pictures": np.frombuffer(b"".join(blobs), np.uint8)}
    np.savez(path, **content | changed)
    return path


def test_icons_come_from_the_pack_and_what_it_lacks_from_the_client(tmp_path):
    icons = tmp_path / "icons"
    icons.mkdir()
    for title, seed in (("花野栖居舞台", 3), ("肤色 #2", 4)):
        cv2.imencode(".png", icon(seed))[1].tofile(icons / f"{title}.png")
    (icons / "肤色 #3.png").write_bytes(b"not a picture")

    def pictures(path):
        found = cooking_resources.living_items(pack=path, icons=icons)
        return {title: picture for items in found.values()
                for title, picture in zip(items.names, items.icons()) if picture is not None}

    named = pictures(pack(tmp_path / "pack.npz"))
    assert set(named) == {"花野栖居舞台", "肤色 #1", "肤色 #2"}
    assert np.abs(named["花野栖居舞台"].astype(int) - icon(1)).mean() < 10  # the pack's, not the client's
    np.testing.assert_array_equal(named["肤色 #2"], icon(4))

    assert set(pictures(tmp_path / "none.npz")) == {"花野栖居舞台", "肤色 #2"}


def test_icons_are_looked_for_where_the_client_keeps_its_data(tmp_path, monkeypatch):
    monkeypatch.setenv("ARROWPETIT_DATA_DIR", str(tmp_path))
    installed = tmp_path / "cache/resource-packs/living-icons.npz"
    single = tmp_path / "cache/aggregator/icons/肤色 #2.png"
    for path in (installed, single):
        path.parent.mkdir(parents=True)
    pack(installed)
    cv2.imencode(".png", icon(4))[1].tofile(single)
    found = {title for items in cooking_resources.living_items().values()
             for title, picture in zip(items.names, items.icons()) if picture is not None}
    assert found == {"花野栖居舞台", "肤色 #1", "肤色 #2"}


def test_all_icons_one_by_one_are_as_good_as_the_pack(tmp_path):
    listed, icons = tmp_path / "items.json", tmp_path / "icons"
    listed.write_text(json.dumps({"furniture": [["花箱", 3], ["围栏", 1]], "clothing": [["三角眉", 2]]}), encoding="utf-8")
    alike = tmp_path / "alike.json"
    alike.write_text(json.dumps({"furniture": [], "clothing": []}), encoding="utf-8")
    icons.mkdir()

    def complete():
        found = cooking_resources.living_items(listed, tmp_path / "none.npz", icons, alike)
        return [found[section].complete for section in ("furniture", "clothing")]

    assert complete() == [False, False]
    for seed, title in enumerate(("花箱", "三角簇眉")):  # the second as the BWIKI calls it
        cv2.imencode(".png", icon(seed))[1].tofile(icons / f"{title}.png")
    assert complete() == [False, True]
    cv2.imencode(".png", icon(5))[1].tofile(icons / "围栏.png")
    assert complete() == [True, True]


@pytest.mark.parametrize("changed", [
    {"ends": np.array([5, 3, 9])}, {"ends": np.array([5])}, {"section": np.array([0, 1, 7])}, None])
def test_a_pack_that_cannot_be_used_counts_as_missing(tmp_path, changed):
    path = tmp_path / "pack.npz"
    if changed is None:
        path.write_bytes(b"half a download")
    else:
        pack(path, **changed)
    assert not any(cooking_resources.living_items(pack=path, icons=tmp_path)["clothing"].pictures)


def test_a_pack_installed_later_is_found(tmp_path):
    path = tmp_path / "pack.npz"
    assert not any(cooking_resources.living_items(pack=path, icons=tmp_path)["clothing"].pictures)
    pack(path)
    assert any(cooking_resources.living_items(pack=path, icons=tmp_path)["clothing"].pictures)


def test_many_cards_to_open_without_the_pack_are_announced(kept):
    for without, expected in ((range(25), True), (range(3), False)):
        assert scan(Bag({"家具": [(seed, 1) for seed in range(28)]}), items=lacking(range(28), without))
        assert any("先下载图标资源包会快很多" in line for line in kept.report()["lines"]) is expected
        assert kept.report()["results"]["furniture"]["unknown"] == 0


def test_the_list_of_look_alikes_fits_the_items(tmp_path):
    found = cooking_resources.living_items(pack=tmp_path / "none.npz", icons=tmp_path / "none")
    furniture, clothing = found["furniture"], found["clothing"]
    for items in (furniture, clothing):
        assert items.alike
        for place, others in items.alike.items():
            for other, alike in others:
                assert items.quality[place] == items.quality[other] and 0.7 <= alike <= 1
                assert (place, alike) in items.alike[other]
    sofa = furniture.names.index("果果乐沙发")
    assert (furniture.names.index("成熟气质沙发"), 1.0) in furniture.alike[sofa]


def test_pictures_survive_the_disk(tmp_path):
    path = tmp_path / "new" / "tab.npz"
    before = {name(seed): album_picture(album_view(seed)) for seed in range(3)}
    save_pictures(path, before.items(), 4)
    after = dict(load_pictures(path))
    assert list(after) == list(before) and item_pictures.pictures_for(path) == 4
    for one, other in zip(before.values(), after.values()):
        assert one.quality == other.quality and np.array_equal(one.clear, other.clear)
        assert np.abs(one.paint - other.paint).max() <= 1 and np.abs(one.cover - other.cover).max() < 0.01
    assert [found.name for found in path.parent.iterdir()] == ["tab.npz"]


def test_files_that_cannot_be_used_count_as_missing(tmp_path, monkeypatch):
    path = tmp_path / "tab.npz"
    assert load_pictures(path) == [] and item_pictures.pictures_for(path) is None
    path.write_bytes(b"PK\x03\x04 broken")
    assert load_pictures(path) == [] and item_pictures.pictures_for(path) is None
    save_pictures(path, [("甲", icon_picture(icon(1)))], 1)
    monkeypatch.setattr(item_pictures, "FORMAT", 99)
    assert load_pictures(path) == [] and item_pictures.pictures_for(path) is None


# ── numbers ─────────────────────────────────────────────────────────────
@pytest.mark.parametrize("count", [1, 2, 4, 9, 10, 35, 67, 80, 99])
def test_numbers(count):
    vision = BagVision(RuntimeOps(Bag({"家具": [(seed, count) for seed in (1, 4, 8)]})))
    for seed in (1, 4, 8):
        assert vision.count(draw_cell(seed, count)) == count


def test_dark_artwork_is_not_a_number():
    dark = icon(1)
    cv2.rectangle(dark, (110, 100), (150, 150), (30, 35, 40, 255), -1)
    assert count(icon_picture(dark).on(DISC_COLOURS[0]).astype(np.uint8), ("7", 0.6), ("7", 0.6)) == 1
