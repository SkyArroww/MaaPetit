"""L2 for the stove's recipe list (菜谱目录): tabs, recipe cards, the selected dish and scrolling.

Card geometry, the scroll thumb and the level padlocks are in ``cooking_cards``, which works on
the 1280x720 capture with its residual squeeze. This module adds what a full recipe scan needs on top: each card's proficiency from
its bottom row, the tab header's ``unlocked/total`` count and the cooking level.

Every input here is aimed from an observation and names it (``basis``). When L1 refuses one as
stale, the action looks again and decides from the new picture (``StaleBudget``).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata
from typing import Any, cast

import cv2
import numpy as np

from arrowpetit.agent.game_view import hud_x
from arrowpetit.agent.img_types import Frame
from arrowpetit.agent.next.l1 import BasicOps, Command, Observation
from arrowpetit.agent.next.l1.ops import text_key
from arrowpetit.agent.task_control import TaskStopped

from .cooking_cards import (
    card_selected,
    catalog_cards,
    catalog_moved,
    catalog_overlap,
    catalog_thumb,
    dimmed_catalog_cards,
    dish_title_roi,
    locked_rows,
    recipe_key,
    same_top_recipes,
)
from .cooking_inventory import CATALOG_ROI, CookingInventoryVision, DetectionFailed, StaleBudget
from .cooking_resources import DISH_ATLAS, dish_icons

# (label, record category, x to click while the previous tab is open, header label x while open)
CATALOG_TABS = (
    ("简单", "simple", 80, 108),
    ("招牌", "signature", 282, 163),
    ("宴客", "banquet", 336, 218),
    ("秘制", "secret", 390, 273),
)
TAB_Y = 50
# The open tab draws its label beside its icon, so the icons right of it sit where CATALOG_TABS
# has them and the ones left of it close up from the left edge (宴客 open: 简单 80, 招牌 132; 2026-12-20).
TAB_ICON_LEFT, TAB_ICON_STEP = 80, 52
CARD_ROW_PITCH = 154  # from one row of recipe cards to the next
WHEEL_TICKS = 3  # one page by the ordinary wheel; how far a tick goes differs between systems
CARD_BELOW_CENTER = 78  # a card reaches this far below its centre
LIST_BOTTOM_MARGIN = 62  # the list ends this far above the bottom edge
THUMB_TRACK_TOP = 86  # the thumb's track starts this far below the top edge
LABEL_ROI = (0, 33, 62, 24)  # x comes from the tab
COUNT_ROI = (0, 55, 62, 18)
LEVEL_ROI = (994, 29, 36, 26)  # the number in the Lv badge, top right
TITLE_ROI = (450, 173, 230, 51)  # the selected dish's name on the centre panel
TIER_ROI = (510, 252, 130, 28)  # its proficiency there, the word under 熟练度等级
TIER_WORDS = {"入门": 1, "掌握": 2, "熟练": 3, "完美": 4}
THUMB_TOP, THUMB_BOTTOM = 94, 651
PENDING = "pending"  # 待掌握: known recipe that was never cooked
CARD_SLACK = 8  # px a card's centre may differ between two pictures of a list that did not move
DISH_CROP = 46  # half the square around a card's centre that holds its picture
DISH_SIZES = (54, 60, 65, 71)  # the picture's size on a 1280x720 card, a little either way
# A card counts as read from its picture when it matches this well and clearly beats the
# runner-up; on the recorded catalog the correct dish led by 0.16 or more, faded 待掌握 art included.
DISH_MIN_SCORE = 0.5
DISH_MIN_MARGIN = 0.13


@dataclass(frozen=True)
class CatalogCard:
    center: tuple[int, int]
    tier: int | str | None  # 1 入门, 2 掌握, 3 熟练, 4 完美, "pending" 待掌握, None unclear
    dimmed: bool  # mastered but short of ingredients


@dataclass(frozen=True)
class CatalogPage:
    cards: tuple[CatalogCard, ...]
    padlocks: int  # level-locked cards in view
    thumb: tuple[int, int] | None


def _hat_blobs(mask: np.ndarray[Any, np.dtype[np.bool_]]) -> int:
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return sum(1 for i in range(1, count)
               if stats[i, 4] >= 30 and 8 <= stats[i, 2] <= 20 and 6 <= stats[i, 3] <= 20 and stats[i, 0] > 0)


def card_tier(frame: Frame, center: tuple[int, int], scales: tuple[float, float] = (1.0, 1.0)) -> int | str | None:
    """Proficiency from the card's bottom row: the 待掌握 ribbon, the 完美 badge, or 1-3 chef hats."""
    sx, sy = scales
    cx, cy = center
    row = frame[cy + round(50 * sy):cy + round(72 * sy), cx - round(50 * sx):cx + round(50 * sx)]
    if row.shape[:2] != (22, 100):
        if not row.size:
            return None
        row = cv2.resize(row, (100, 22), interpolation=cv2.INTER_AREA)
    b, g, r = (row[..., i].astype(np.int16) for i in range(3))
    teal = int(np.count_nonzero((b > 125) & (b < 205) & (g > 130) & (g < 195) & (r > 45) & (r < 110)))
    if teal > 500:
        return PENDING
    gold = int(np.count_nonzero((r > 190) & (g > 130) & (g < 205) & (b < 120)))
    if gold > 300:
        return 4
    hats = _hat_blobs((g > 225) & (r > 225) & (b > 190))
    if not hats:  # a dimmed card greys its hats too
        gray = cv2.cvtColor(row, cv2.COLOR_BGR2GRAY).astype(np.int16)
        hats = _hat_blobs(gray > np.median(gray) + 18)
    return hats if 1 <= hats <= 3 else None


def parse_count(text: str) -> tuple[int, int] | None:
    """``"16/43"`` → (16, 43). NFKC turns a full-width slash into ``/``."""
    parts = re.sub(r"\s", "", unicodedata.normalize("NFKC", text)).split("/")
    if len(parts) == 2 and all(part.isdecimal() for part in parts):
        unlocked, total = int(parts[0]), int(parts[1])
        if 0 <= unlocked <= total <= 200:
            return unlocked, total
    return None


@dataclass(frozen=True)
class DishGuess:
    """The dish a card's picture matches best, how well, and by how much over the runner-up."""

    name: str | None
    score: float
    margin: float

    @property
    def confident(self) -> bool:
        return self.name is not None and self.score >= DISH_MIN_SCORE and self.margin >= DISH_MIN_MARGIN


class DishAtlas:
    """The wiki's dish pictures (``resource/data/cuisine_dish_icons.npz``), matched against a
    card's art. A card shows the same picture whatever the language, so this works for every
    client; the proficiency row under it is left out, and the 待掌握 cards' faded art still matches.

    The pictures are shared read-only by the process (``cooking_resources.dish_icons``); the
    templates scaled to one window are kept per instance, one instance per callback."""

    def __init__(self, icons: Mapping[str, Frame]):
        self._icons = icons
        self._scaled: dict[tuple[str, float, float, tuple[int, ...]], list[tuple[Frame, Frame]]] = {}

    @classmethod
    def load(cls, path: Path = DISH_ATLAS) -> "DishAtlas | None":
        """Over the shared pictures at ``path``, or None when they cannot be read."""
        try:
            return cls(dish_icons(path))
        except (OSError, ValueError, KeyError):
            return None

    def __contains__(self, name: str) -> bool:
        return name in self._icons

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._icons)

    def _templates(self, name: str, scales: tuple[float, float],
                   sizes: tuple[int, ...] = DISH_SIZES) -> list[tuple[Frame, Frame]]:
        sx, sy = scales
        key = (name, round(sx, 3), round(sy, 3), sizes)
        cached = self._scaled.get(key)
        if cached is None:
            icon = self._icons[name]
            cached = []
            for size in sizes:
                w, h = max(8, round(size * sx)), max(8, round(size * sy))
                small = cv2.resize(icon, (w, h), interpolation=cv2.INTER_AREA)
                cached.append((np.ascontiguousarray(small[..., :3]), ((small[..., 3] > 128) * 255).astype(np.uint8)))
            self._scaled[key] = cached
        return cached

    def guess(self, frame: Frame, center: tuple[int, int], names: Collection[str],
              scales: tuple[float, float] = (1.0, 1.0), *, sizes: tuple[int, ...] = DISH_SIZES,
              reach: int = DISH_CROP) -> DishGuess:
        """``sizes`` and ``reach``: the picture's sizes to try and half the square searched, at
        1280x720 (a recipe card's by default)."""
        sx, sy = scales
        cx, cy = center
        rx, ry = round(reach * sx), round(reach * sy)
        crop = frame[max(0, cy - ry):cy + ry, max(0, cx - rx):cx + rx]
        scores: list[tuple[float, str]] = []
        for name in names:
            if name not in self._icons:
                continue
            best = -1.0
            for template, mask in self._templates(name, scales, sizes):
                if template.shape[0] > crop.shape[0] or template.shape[1] > crop.shape[1]:
                    continue
                result = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED, mask=mask)
                result[~np.isfinite(result)] = -1.0
                best = max(best, float(result.max()))
            scores.append((best, name))
        if not scores:
            return DishGuess(None, 0.0, 0.0)
        scores.sort(reverse=True)
        runner_up = scores[1][0] if len(scores) > 1 else 0.0
        return DishGuess(scores[0][1], scores[0][0], scores[0][0] - runner_up)


class CookingCatalogVision:
    """L2 for the recipe list. Holds only an L1 ``BasicOps``."""

    def __init__(self, ops: BasicOps, dishes: DishAtlas | None = None):
        self._ops = ops
        self._dishes = dishes
        self._page: tuple[int, CatalogPage] | None = None  # the last page read, by observation
        self._open_tab: int | None = None  # the tab ``open_tab`` last saw open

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

    # ── detections ──────────────────────────────────────────────────────
    def _read(self, observation: Observation, roi: tuple[int, int, int, int], *, zoom: float = 2.0) -> list[str]:
        return [hit.text for hit in self._ops.read(observation.frame, roi, zoom=zoom)]

    def is_catalog(self, observation: Observation) -> bool:
        sx, sy = observation.scales
        x, y, w, h = CATALOG_ROI
        roi = (hud_x(x, sx), round(y * sy), round(w * sx), round(h * sy))
        return any("烹饪能力" in text_key(text) for text in self._read(observation, roi, zoom=1.0))

    def cooking_level(self, observation: Observation) -> int | None:
        sx, sy = observation.scales
        x, y, w, h = LEVEL_ROI
        roi = (hud_x(x, sx), round(y * sy), round(w * sx), round(h * sy))
        for text in self._read(observation, roi, zoom=3.0):
            digits = text_key(text)
            if digits.isdecimal() and 1 <= int(digits) <= 99:
                return int(digits)
        return None

    def tab_header(self, observation: Observation, index: int) -> tuple[bool, tuple[int, int] | None]:
        """Whether tab ``index`` is open, and its ``unlocked/total`` when shown (秘制 shows none)."""
        label, _, _, label_x = CATALOG_TABS[index]
        sx, sy = observation.scales

        def roi(base: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
            _, y, w, h = base
            return round(label_x * sx), round(y * sy), round(w * sx), round(h * sy)

        is_open = any(label in text_key(text) for text in self._read(observation, roi(LABEL_ROI)))
        counts = next(filter(None, map(parse_count, self._read(observation, roi(COUNT_ROI)))), None)
        return is_open, counts

    def thumb(self, observation: Observation) -> tuple[int, int] | None:
        """The list's scroll thumb (top, bottom) in reference y, or None when none shows."""
        return cast(tuple[int, int] | None, catalog_thumb(observation.frame, observation.scales))

    def page(self, observation: Observation) -> CatalogPage:
        if self._page is not None and self._page[0] == observation.seq:
            return self._page[1]
        frame, scales = observation.frame, observation.scales
        bright = catalog_cards(frame, scales, include_dimmed=False)
        cards = [CatalogCard((cx, cy), card_tier(frame, (cx, cy), scales), False) for cx, cy, _ in bright]
        cards += [CatalogCard((cx, cy), card_tier(frame, (cx, cy), scales), True)
                  for cx, cy in dimmed_catalog_cards(frame, scales, bright)]
        cards.sort(key=lambda card: (card.center[1] // 15, card.center[0]))
        page = CatalogPage(tuple(cards), len(locked_rows(frame, scales)), catalog_thumb(frame, scales))
        self._page = (observation.seq, page)
        return page

    def locate(self, observation: Observation, card: CatalogCard) -> tuple[int, int] | None:
        """Where ``card``, read on this or an earlier picture of the list, is on ``observation``:
        the nearest card within ``CARD_SLACK`` of its centre, or None (the list moved)."""
        x, y = card.center
        near = [other.center for other in self.page(observation).cards
                if abs(other.center[0] - x) <= CARD_SLACK and abs(other.center[1] - y) <= CARD_SLACK]
        return min(near, key=lambda c: abs(c[0] - x) + abs(c[1] - y)) if near else None

    def identify(self, observation: Observation, card: CatalogCard, names: Collection[str]) -> DishGuess:
        """Which of ``names`` the card shows, from its picture alone (no click)."""
        if self._dishes is None:
            return DishGuess(None, 0.0, 0.0)
        return self._dishes.guess(observation.frame, card.center, names, observation.scales)

    def selected_name(self, observation: Observation, names: Collection[str]) -> str | None:
        """The dish named on the centre panel, if it is one of ``names``."""
        sx, sy = observation.scales
        roi = dish_title_roi(TITLE_ROI, sx, sy)
        for zoom in (1.0, 2.0):
            for text in self._read(observation, roi, zoom=zoom):
                name = recipe_key(text)
                if name in names:
                    return name
        return None

    def selected_tier(self, observation: Observation) -> int | str | None:
        """The proficiency of the dish on the centre panel, 1 入门 to 4 完美: the word there, else
        the badge of the selected card (``card_tier``) when the list shows it. None when neither reads."""
        sx, sy = observation.scales
        roi = dish_title_roi(TIER_ROI, sx, sy)
        for zoom in (1.0, 2.0):
            for text in self._read(observation, roi, zoom=zoom):
                tier = TIER_WORDS.get(text_key(text))
                if tier is not None:
                    return tier
        return next((card.tier for card in self.page(observation).cards
                     if card_selected(observation.frame, *card.center, observation.scales)), None)

    def overlap(self, observation: Observation, page: CatalogPage, previous: dict[tuple[int, int], tuple[str, bool]],
                anchor: tuple[int, int, str] | None, prior_thumb: tuple[int, int] | None,
                names: Collection[str]) -> tuple[dict[tuple[int, int], tuple[str, bool]], str]:
        """Cards already read on the page before, from the kept selection or the thumb's travel
        (``cooking_cards.catalog_overlap``); never from icon similarity."""
        cards = [(card.center[0], card.center[1], card.tier == PENDING) for card in page.cards]
        scales = observation.scales

        def selected(frame: Frame) -> str | None:
            return self.selected_name(Observation(frame, scales), names)

        known, source = catalog_overlap(observation.frame, cards, previous, anchor, selected, scales, prior_thumb)
        return dict(cast(dict[tuple[int, int], tuple[str, bool]], known)), str(source)

    # ── commands and closed-loop actions ───────────────────────────────
    def tab_x(self, index: int, attempt: int) -> int:
        """Where to click tab ``index``: right of the open tab at its CATALOG_TABS place, left of it
        closed up from the left edge. The open tab is the one last seen; tries alternate, so a
        wrong guess (the game reopened on another tab) costs one click."""
        right = CATALOG_TABS[index][2]
        left = TAB_ICON_LEFT + index * TAB_ICON_STEP
        order = (left, right) if self._open_tab is not None and index < self._open_tab else (right, left)
        return order[attempt % 2]

    def open_tab(self, index: int) -> Observation:
        """Click a tab icon until its label shows in the header."""
        label = CATALOG_TABS[index][0]
        observation = self._ops.observe()
        looks = StaleBudget(self._ops, f"切换到「{label}」分类")
        clicks = 0
        while clicks < 3:
            if self._ops.stopped:
                raise TaskStopped("任务已停止")
            if self.tab_header(observation, index)[0]:
                self._open_tab = index
                return observation
            sx, sy = observation.scales
            click_x = self.tab_x(index, clicks)
            command = self._ops.click(round(click_x * sx), round(TAB_Y * sy), post_delay=0.6, basis=observation)
            if command.stale:
                observation = looks.look_again()
                continue
            clicks += 1
            observation = self._ops.observe()
        if self.tab_header(observation, index)[0]:
            self._open_tab = index
            return observation
        raise DetectionFailed(f"没能切换到「{label}」分类。")

    def settle(self, observation: Observation, *, stable_intervals: int = 1) -> Observation:
        """Wait for the cards and scroll thumb to stop moving across fresh captures."""
        before = self.page(observation)
        stable = 0
        for _ in range(5):
            if self._ops.stopped:
                raise TaskStopped("任务已停止")
            self._ops.wait(0.1)
            fresh = self._ops.observe()
            after = self.page(fresh)
            if [c.center for c in after.cards] == [c.center for c in before.cards] and after.thumb == before.thumb:
                stable += 1
                if stable >= stable_intervals:
                    return fresh
            else:
                stable = 0
            observation, before = fresh, after
        return observation

    def select(self, observation: Observation, card: CatalogCard) -> Observation | None:
        """Click a card and confirm its selection border; the picture showing it, or None.

        ``observation`` is the latest picture the caller has; ``card`` may come from an earlier
        one of the same list (a click makes every picture before it stale). The card is found on
        ``observation`` first (``locate``) and clicked there, so no screenshot is added for it.
        None when it is on neither that picture nor one fresh look, the click was not sent, or
        no selection border showed.
        """
        basis = observation
        looks = StaleBudget(self._ops, "点选菜谱卡片")
        clicks = 0
        missing = False
        while clicks < 2:
            if self._ops.stopped:
                raise TaskStopped("任务已停止")
            target = self.locate(basis, card)
            if target is None and not missing:
                missing = True  # perhaps caught mid-change: one fresh look before giving up
                basis = self._ops.observe()
                target = self.locate(basis, card)
            if target is None:
                self._ops.log("要点的菜谱卡片不在原来的位置，没有点击。")
                return None
            command = self._ops.click(*target, post_delay=0.32, basis=basis)
            if command.stale:
                basis = looks.look_again()
                continue
            if command.not_sent:
                return None
            clicks += 1
            for check in range(2):
                if check:
                    self._ops.wait(0.18)
                basis = self._ops.observe()
                if card_selected(basis.frame, *target, basis.scales):
                    return basis
        return None

    def end_visible(self, page: CatalogPage, scales: tuple[float, float]) -> bool:
        """Positive evidence that a list with no thumb ends on this page: below its last row of
        cards there is room for a whole row, and it is empty (the Secret tab with few recipes)."""
        if page.thumb is not None or not page.cards or page.padlocks:
            return False
        lowest = max(card.center[1] for card in page.cards)
        return lowest + round((CARD_ROW_PITCH + CARD_BELOW_CENTER) * scales[1]) <= 720 - round(LIST_BOTTOM_MARGIN * scales[1])

    def _scroll_gesture(self, method: str, basis: Observation, upward: bool) -> Command:
        """One way to move the list a page, aimed from ``basis``."""
        if method == "拖动列表":
            start, end = (180, 562) if upward else (535, 260)
            return self._ops.drag(basis.panel_point(163, start), basis.panel_point(163, end),
                                  duration_ms=310, end_hold_ms=120, basis=basis)
        point = basis.panel_point(230, 375)
        if method == "前台滚轮":
            return self._ops.native_wheel(*point, delta=480 if upward else -480, basis=basis)
        return self._ops.wheel(*point, dy=120 if upward else -120, ticks=WHEEL_TICKS, basis=basis)

    @staticmethod
    def _skips_a_row(before: tuple[int, int] | None, after: Observation) -> bool:
        """Whether the list went down further than a screen less one row, by its thumb: a row may
        then have passed unseen. Unknown (no thumb) counts as no."""
        now = catalog_thumb(after.frame, after.scales)
        if before is None or now is None:
            return False
        sy = after.scales[1]
        view = 720 - round(THUMB_TRACK_TOP * sy) - round(LIST_BOTTOM_MARGIN * sy)
        travel = (now[0] - before[0]) * view / (before[1] - before[0] + 1)
        return bool(travel > view - CARD_ROW_PITCH * sy)

    def _same_top(self, before: Observation, after: Observation) -> bool:
        """Only compare the first recipes if neither thumb leaves a full row above the list."""
        if before.scales != after.scales:
            return False
        sy = before.scales[1]
        view = 720 - round(THUMB_TRACK_TOP * sy) - round(LIST_BOTTOM_MARGIN * sy)
        first, last = self.thumb(before), self.thumb(after)
        for thumb in (first, last):
            if thumb is not None:
                travel = (thumb[0] - THUMB_TRACK_TOP) * view / (thumb[1] - thumb[0] + 1)
                if travel >= CARD_ROW_PITCH * sy:
                    return False
        # During a pull the upper end stays pinned. The visible length can change
        # in either direction as the translucent lower end crosses the background.
        stretched = (first is not None and last is not None
                     and abs(last[0] - first[0]) <= 3 and first[1] != last[1])
        return same_top_recipes(before.frame, after.frame, before.scales, stretched=stretched)

    def scroll(self, observation: Observation, *, upward: bool = False) -> Observation | None:
        """Move the list one page and return the new observation.

        None means the end (the top when ``upward``) of the list in ``observation``: its thumb
        is at that end of the track, or it has no thumb and a drag that went out did not move
        it (a short list). A partly hidden thumb near the top can also be confirmed by
        the same first row after a sent upward gesture. Otherwise a stuck list raises
        ``DetectionFailed`` rather than silently skipping recipes.

        The ordinary wheel comes last: how far it moves the list is not known on every system,
        so a page that went too far to keep a row in common raises instead of skipping dishes.
        """
        thumb = catalog_thumb(observation.frame, observation.scales)
        if thumb and (thumb[0] <= THUMB_TOP if upward else thumb[1] >= THUMB_BOTTOM):
            return None
        methods = ["拖动列表", "前台滚轮", "滚轮"]
        looks = StaleBudget(self._ops, "翻动菜谱列表")
        basis = observation  # the latest picture: each gesture is aimed from it
        tried = []
        while methods:
            method = methods[0]
            if self._ops.stopped:
                raise TaskStopped("任务已停止")  # a stop is not the end of the list
            command = self._scroll_gesture(method, basis, upward)
            if command.stale:
                basis = looks.look_again()
                continue
            methods.pop(0)
            if command.not_sent:
                tried.append(f"{method}没有发出")
                continue
            # Sent or uncertain: the screen says whether the list moved. If it did not, the next
            # way is safe to try, since it is checked the same way.
            current = self._ops.observe()
            if upward:
                # A pull at the top stretches the list and compresses its thumb. Two
                # captures can show the same stretch before the spring-back starts.
                current = self.settle(current, stable_intervals=2)
                if command.sent and self._same_top(observation, current):
                    return None
            moved = catalog_moved(observation.frame, current.frame, not upward, current.scales)
            if not moved and command.uncertain:
                # A drag refused midway can still be moving the list: look once more first.
                self._ops.wait(0.2)
                current = self._ops.observe()
                moved = catalog_moved(observation.frame, current.frame, not upward, current.scales)
            if moved:
                if method == "滚轮" and not upward and self._skips_a_row(thumb, current):
                    raise DetectionFailed("菜谱列表翻动跨度超过一屏减一行，可能漏过一行。")
                return current
            if thumb is None and command.sent:
                return None  # a short list without a thumb: nothing more to see
            tried.append(f"{method}没有滚动" + ("" if command.sent else "（输入没有确认发出）"))
            basis = current
        if thumb is None:
            return None
        direction = "向上" if upward else "向下"
        raise DetectionFailed(f"菜谱列表{direction}翻不动（滑块 {thumb[0]}–{thumb[1]}，{'、'.join(tried)}），"
                              "没有读完。请保持游戏在前台。")
