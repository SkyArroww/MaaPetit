"""L3 macros for the recipe list: reach it, open each tab, and read every unlocked card's name and tier."""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path

from arrowpetit.agent.task_control import TaskStopped
from arrowpetit.agent.next.l2 import (
    CATALOG_TABS,
    PENDING,
    CatalogCard,
    CookingCatalogVision,
    CookingInventoryVision,
    DetectionFailed,
    Observation,
)

from .cooking import STALE_FAILURE, MacroFailed

MAX_PAGES = 40
SELECTED_LOOKS = 5  # pictures looked at for the selected dish's title, ``SELECTED_WAIT`` s apart
SELECTED_WAIT = 0.4
# (label, record category) of each tab, in the order the scan opens them.
RECIPE_TABS = tuple((label, category) for label, category, _, _ in CATALOG_TABS)


@dataclass
class TabReading:
    """One recipe tab: the header count and every unlocked card read by name."""

    index: int
    label: str
    category: str
    counts: tuple[int, int] | None  # (mastered, total) from the header; 秘制 shows none
    tiers: dict[str, int | str | None] = field(default_factory=dict)  # name → tier (1-4, PENDING, None)
    missed: int = 0  # unlocked cards whose name could not be read
    padlocks: bool = False  # level-locked cards were seen
    found: bool = False  # a search stopped on the card it looked for
    ended: bool = False  # the walk reached the end of the list

    @property
    def mastered(self) -> int:
        return sum(1 for tier in self.tiers.values() if tier != PENDING)

    @property
    def complete(self) -> bool:
        """Every card that is not level-locked was read: the walk went from the top to a seen
        end, no name was missed and the header's mastered count matches. Only then may the
        rest of the tab be recorded as locked. The count alone is not enough: it leaves out
        the 待掌握 cards, which a walk that stopped early may not have reached.

        The Secret tab has no count, but it lists only the secret recipes already learned (no
        locked cards): read to a seen end with no name missed, it is complete too."""
        if self.missed or not self.ended:
            return False
        if self.counts is None:
            return self.category == "secret" and not self.padlocks
        return self.mastered == self.counts[0]


class RecipeCatalogMacros:
    """L3 for the recipe list. Holds only L2 visions."""

    def __init__(self, catalog: CookingCatalogVision, stove: CookingInventoryVision):
        self._catalog = catalog
        self._stove = stove
        # Card pictures name the cards without clicks. The first card named that way in a run
        # is also clicked once; if its title disagrees, every card is clicked from then on.
        self.trust_pictures = True
        self._picture_checked = False
        self._last_read: tuple[tuple[int, int], str] | None = None  # the card clicked last and its title

    # ── passthroughs for the layer above ────────────────────────────────
    @property
    def stopped(self) -> bool:
        return self._catalog.stopped

    def log(self, text: str) -> None:
        self._catalog.log(text)

    def overlay(self):
        return self._stove.overlay()

    def account_key(self) -> str | None:
        return self._stove.account_key(self._stove.observe())

    # ── questions ───────────────────────────────────────────────────────
    def selected_dish(self, names: Collection[str]) -> tuple[str, int | str | None] | None:
        """The dish selected on the cooking screen, one of ``names``, and its proficiency (1 入门 to
        4 完美, ``PENDING``, or None when it does not read). None when no such dish is selected."""
        for look in range(SELECTED_LOOKS):
            if self.stopped:
                raise TaskStopped("任务已停止")
            if look:
                self._catalog.wait(SELECTED_WAIT)
            observation = self._catalog.observe()
            name = self._catalog.selected_name(observation, names)
            if name is not None:
                return name, self._catalog.selected_tier(observation)
        return None

    # ── macros ──────────────────────────────────────────────────────────
    def enter_catalog(self) -> int | None:
        """From free cooking or the recipe list, end on the recipe list. Returns the cooking level."""
        stale = False
        for _ in range(3):
            observation = self._catalog.observe()
            if self._catalog.is_catalog(observation):
                return self._catalog.cooking_level(observation)
            stale = False
            mode = self._stove.mode(observation)
            if mode == "explore":
                # A dish's 探索菜肴 page: its back arrow leads to the recipe list.
                if self._stove.leave_explore(observation).stale:
                    stale = True
                    continue
                self._catalog.wait(1.0)
                continue
            if mode == "free":
                if self._stove.toggle_mode(observation).stale:
                    stale = True
                    continue  # nothing was sent: the picture went out of date, so look again
                self._catalog.wait(1.0)
                continue
            break
        if stale:
            raise MacroFailed(STALE_FAILURE)
        raise MacroFailed("没有找到菜谱列表。请在灶台打开菜谱列表或自由烹饪后再运行。")

    def read_tab(self, index: int, names: Collection[str], progress: Callable[[TabReading], None]) -> TabReading:
        """Open tab ``index``, go to its top and name each unlocked card once.

        A card is named from its picture when the dish atlas is sure; otherwise it is clicked
        and named from the title. Cards clicked on the page before are recognised by the kept
        selection or the scroll thumb's travel. Level-locked cards are not clicked.
        """
        def visit(reading: TabReading, card: CatalogCard, name: str) -> bool:
            if name not in reading.tiers:
                reading.tiers[name] = card.tier
                progress(reading)
            return False

        return self._walk(index, names, visit)

    def select_dish(self, name: str, category: str, names: Collection[str], *, pending: bool = False) -> bool:
        """Open the dish's tab and select cards from the top until ``name`` is the selected dish.
        The list re-sorts when a dish changes state, so every search starts from an end.

        With ``pending`` (a dish the game has not learned, shown 待掌握) its 待掌握 cards are
        looked through first from the bottom up: the game sorts them there, with only learned
        dishes short of ingredients below them. The walk from the top follows if that misses."""
        index = next((i for i, (_, tab) in enumerate(RECIPE_TABS) if tab == category), None)
        if index is None:
            return False
        if pending and self._from_bottom(index, name, names):
            return True
        found = self._walk(index, names, lambda reading, card, read: read == name, stop_early=True, select=True)
        return found.found

    def _from_bottom(self, index: int, target: str, names: Collection[str]) -> bool:
        """Select ``target`` among the 待掌握 cards of tab ``index``, from the bottom of the list
        up. Stops on a page that shows a learned dish with its ingredients (everything above it
        is learned too) or at the top; False when the target was not among them."""
        label = CATALOG_TABS[index][0]
        catalog = self._catalog
        try:
            observation = catalog.open_tab(index)
            for _ in range(MAX_PAGES):
                lower = catalog.scroll(observation)
                if lower is None:
                    break
                observation = lower
            else:
                return False
            read: list[str] = []
            for _ in range(MAX_PAGES):
                if self.stopped:
                    raise TaskStopped("任务已停止")
                observation = catalog.settle(observation)
                page = catalog.page(observation)
                waiting = sorted((card for card in page.cards if card.tier == PENDING),
                                 key=lambda card: (-card.center[1], card.center[0]))
                pictures = self._pictures(observation, waiting, names, {})
                latest = observation
                for card in waiting:
                    name, clicked = pictures.get(card.center), False
                    if name is not None and not self._picture_checked:
                        (name, latest), clicked = self._check_picture(latest, card, name, names), True
                    if name is None and not clicked:
                        (name, latest), clicked = self._name_of(latest, card, names), True
                    read.append(name or "？")
                    if name != target:
                        continue
                    if not clicked:
                        title, latest = self._name_of(latest, card, names)
                        if title != target:
                            self._distrust_pictures(f"选中的卡片不是「{target}」")
                            continue
                    return True
                if any(card.tier not in (PENDING, None) and not card.dimmed for card in page.cards):
                    break
                upper = catalog.scroll(catalog.observe(), upward=True)
                if upper is None:
                    break
                observation = upper
            else:
                catalog.log(f"「{label}」从底部往上找待掌握的菜，翻页超过上限。")
                return False
            if read:
                # Which cards were read tells a misread from a dish sorted elsewhere.
                catalog.log(f"「{label}」底部的待掌握卡片读到：{'、'.join(read)}，没有「{target}」，改从顶部找。")
            return False
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error

    def _walk(self, index: int, names: Collection[str],
              visit: Callable[[TabReading, CatalogCard, str], bool], *, stop_early: bool = False,
              select: bool = False) -> TabReading:
        """Name every unlocked card of tab ``index`` from the top, once each, and hand the name to
        ``visit``; stop when ``visit`` returns True, with that card selected when ``select``."""
        label, category, _, _ = CATALOG_TABS[index]
        catalog = self._catalog
        try:
            observation = catalog.open_tab(index)
            reading = TabReading(index, label, category, catalog.tab_header(observation, index)[1])
            # To the top: scroll() returns None only there (or for a list with no thumb) and
            # raises when the list does not move, so the walk never starts halfway down.
            for _ in range(MAX_PAGES):
                upper = catalog.scroll(observation, upward=True)
                if upper is None:
                    break
                observation = upper
            else:
                raise MacroFailed(f"「{label}」没能回到列表顶部。")
            previous: dict[tuple[int, int], tuple[str, bool]] = {}
            anchor: tuple[int, int, str] | None = None
            prior_thumb: tuple[int, int] | None = None
            seen: set[str] = set()
            stalls = 0
            for page_index in range(MAX_PAGES):
                if self.stopped:
                    raise TaskStopped("任务已停止")
                observation = catalog.settle(observation)
                page = catalog.page(observation)
                reading.padlocks = reading.padlocks or page.padlocks > 0
                known, _ = catalog.overlap(observation, page, previous, anchor, prior_thumb, names)
                thumb_still = page.thumb is None or (prior_thumb is not None and page.thumb is not None and abs(
                    page.thumb[0] - prior_thumb[0]) <= 2 and abs(page.thumb[1] - prior_thumb[1]) <= 2)
                prior_thumb, previous, anchor = page.thumb, known, None
                fresh = 0
                pictures = self._pictures(observation, page.cards, names, previous)
                # Card centres come from ``observation``; each click makes it stale, so every click
                # is aimed from the latest picture, which the previous selection already took.
                latest = observation
                for card in page.cards:
                    if card.center in previous:
                        continue
                    name, clicked = pictures.get(card.center) if self.trust_pictures else None, False
                    if name is not None and not self._picture_checked:
                        (name, latest), clicked = self._check_picture(latest, card, name, names), True
                    if name is None and not clicked:
                        (name, latest), clicked = self._name_of(latest, card, names), True
                    if name is None:
                        reading.missed += 1
                        catalog.log(f"「{label}」有一张卡片没读出菜名。")
                        continue
                    previous[card.center] = (name, card.tier == PENDING)
                    if name not in seen:
                        seen.add(name)
                        fresh += 1
                    if clicked:
                        anchor = (card.center[0], card.center[1], name)
                    if visit(reading, card, name):
                        if select and not clicked:
                            read, latest = self._name_of(latest, card, names)
                            if read != name:
                                self._distrust_pictures(f"选中的卡片不是「{name}」")
                                continue
                        reading.found = True
                        return reading
                # The end needs positive evidence: the thumb at the bottom, or (a short list with
                # no thumb, the Secret tab) an empty row's room below the last cards.
                if catalog.end_visible(page, observation.scales):
                    reading.ended = True
                    return reading
                # Such a list also springs back after a drag, which reads as movement: stop after
                # two scrolls that brought no new dish, without claiming the end was seen.
                stalls = stalls + 1 if page_index > 0 and fresh == 0 and thumb_still else 0
                if stalls >= 2:
                    catalog.log(f"「{label}」翻页没有新的菜，停止翻页（没看到列表底部）。")
                    return reading
                current = catalog.observe()
                following = catalog.scroll(current)
                if following is None:
                    # With a thumb, None means it is at the bottom. Without one, the list did not
                    # move: nothing more shows, but its end was not seen.
                    reading.ended = catalog.thumb(current) is not None
                    return reading
                observation = following
            if stop_early:
                return reading
            raise MacroFailed(f"「{label}」翻页超过上限，没有读完。")
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error

    def _pictures(self, observation, cards, names: Collection[str],
                  previous: dict[tuple[int, int], tuple[str, bool]]) -> dict[tuple[int, int], str]:
        """Card centre → dish, for the cards the atlas names with confidence. A dish claimed by
        two cards on one page names neither: both get clicked."""
        if not self.trust_pictures:
            return {}
        guesses = {card.center: self._catalog.identify(observation, card, names)
                   for card in cards if card.center not in previous}
        sure = {center: guess.name for center, guess in guesses.items() if guess.confident and guess.name}
        claimed = [name for name in sure.values()]
        return {center: name for center, name in sure.items() if claimed.count(name) == 1}

    def _check_picture(self, observation: Observation, card: CatalogCard, guessed: str,
                       names: Collection[str]) -> tuple[str | None, Observation]:
        """Click the first card named by its picture and compare with its title."""
        read, latest = self._name_of(observation, card, names)
        if read is None:
            return None, latest
        self._picture_checked = True
        if read != guessed:
            self._distrust_pictures(f"「{guessed}」读出来是「{read}」")
        return read, latest

    def _distrust_pictures(self, detail: str) -> None:
        self.trust_pictures = False
        self._catalog.log(f"卡片图片和菜名对不上（{detail}），这次改为逐张点选读菜名。")

    def _name_of(self, observation: Observation, card: CatalogCard,
                 names: Collection[str]) -> tuple[str | None, Observation]:
        """Select ``card`` from the latest picture ``observation`` and read its title. Also returns
        the latest picture after that, for the next click on the page."""
        selected = self._catalog.select(observation, card)
        if selected is None:
            return None, observation
        name = self._catalog.selected_name(selected, names)
        last = self._last_read
        if name is None or (last is not None and last[1] == name and last[0] != card.center):
            # No title yet, or still the previous card's: the panel can lag the selection border.
            self._catalog.wait(0.25)
            selected = self._catalog.observe()
            name = self._catalog.selected_name(selected, names)
        if name is not None:
            self._last_read = (card.center, name)
        return name, selected
