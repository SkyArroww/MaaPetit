"""L3 macros for the cooking screen's ingredient slots: put a chosen ingredient into a slot
through its list, and check what a slot shows.

Split out of ``cooking_stove`` (behaviour unchanged). These macros read the slot list and the
slots with the existing L2 detectors (``IngredientPicker`` and the stove's slot finder) and
return the units put in and, when that failed, why. They never click 开始烹饪: what they may use
of the cooking screen is ``StoveView``, which has no start; ``StoveMacros`` decides on cooking.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from arrowpetit.agent.cooking_text import CookingText
from arrowpetit.agent.cooking_vision import CookStartButton, SlotSafetyReport
from arrowpetit.agent.next.l2 import Batch, DetectionFailed, Observation
from arrowpetit.agent.next.l2.cooking_inventory import (
    COLUMN_PITCH, ROW_PITCH, VIEW_BOTTOM, VIEW_TOP, CookingInventoryVision,
)
from arrowpetit.agent.next.l2.cooking_picker import IngredientPicker, ListCell, SlotIcon
from arrowpetit.agent.next.l2.cooking_stove import MAX_BATCH
from arrowpetit.agent.task_control import TaskStopped

from .cooking import MacroFailed
from .cooking_budget import NO_RESERVE, Reserve, Stack, Stock, carry_over, consumed, read_stock, slot_share

MAX_PICKER_PAGES = 30
# Page turns a walk from a remembered page (``_walk_picker``'s ``start``) may take before it starts
# over from the top.
HINT_PAGES = 3
PLUS_RUNS = 3  # runs of "+" for one stack, each read once after it
PLUS_STALE_LOOKS = 2  # runs refused unsent (stale) before giving up on the stack
STALE_LOOKS = 2  # badge clicks refused unsent (stale) before the take-out fails
STOPPED = "任务已停止"


class StoveView(Protocol):
    """What the slot macros may use of the cooking screen (``CookingStoveVision``): looking,
    waiting and the log. It has no 开始烹饪."""

    @property
    def stopped(self) -> bool: ...

    def observe(self) -> Observation: ...

    def wait(self, seconds: float) -> None: ...

    def slots(self, observation: Observation, tier: str) -> SlotSafetyReport: ...

    def button(self, observation: Observation) -> CookStartButton | None: ...

    def batch(self, observation: Observation, button: CookStartButton) -> Batch: ...

    def log(self, text: str) -> None: ...


@dataclass(frozen=True)
class SlotChoice:
    """Put ``name`` into slot ``index`` (top to bottom); ``candidates`` are what the slot accepts.
    ``tabs`` gives the list tab (``INVENTORY_TABS`` index) each candidate sits under. ``reserve``
    says what to leave of the ingredient after cooking, per star level, and which star levels
    the slot may use (``cooking_budget.Reserve``). ``others`` are more ingredients the plan lets the
    slot use: the macros here only ever put ``name`` in, and the task turns to the next one between
    cooks (``l4.cooking_rotation``). ``caps`` is for the task too: ``reserve`` already holds ``name``
    to its own.

    Slots of a dish that hold one ingredient to different star levels are told apart by ``part``:
    each part has units, a share and an end of its own. Parts are to have no star level in common (the
    task sees to it), so that no part takes a unit another one counts on."""

    index: int
    name: str
    candidates: tuple[str, ...]
    require_stars: bool = field(default=False, kw_only=True)
    tabs: tuple[tuple[str, int], ...] = ()
    reserve: Reserve = NO_RESERVE
    others: tuple[str, ...] = ()
    caps: tuple[tuple[str, int], ...] = ()  # the most stars the slot may use of an ingredient, when the plan set one

    @property
    def part(self) -> tuple[str, Reserve]:
        """The ingredient and what the slot may use of it: slots with the same share one stock."""
        return self.name, self.reserve

    @property
    def names(self) -> tuple[str, ...]:
        """Every ingredient the plan lets the slot use, in the order chosen."""
        return (self.name, *self.others)

    def tab(self, name: str) -> int:
        """The list tab holding ``name``; 0 (全部) when not known."""
        return next((tab for known, tab in self.tabs if known == name), 0)


@dataclass(frozen=True)
class _StackReading:
    """One ring on a picker page, in reference panel coordinates."""

    cell: ListCell
    x: float
    y: float
    thumb: tuple[int, int] | None

    def same_position(self, other: _StackReading) -> bool:
        if abs(self.x - other.x) >= COLUMN_PITCH / 2:
            return False
        # The list overlaps between turns. Allow less than half a row of
        # thumb rounding error without matching the next row.
        if self.thumb is None or other.thumb is None:
            return False
        shift = CookingInventoryVision.content_shift(self.thumb, other.thumb)
        return abs(self.y - shift - other.y) < ROW_PITCH / 2

    def clarity(self) -> tuple[bool, bool, float]:
        return bool(self.cell.stars), self.cell.count is not None, min(self.y - VIEW_TOP, VIEW_BOTTOM - self.y)


def _merge_page(readings: list[_StackReading], observation: Observation, thumb: tuple[int, int] | None,
                cells: Sequence[ListCell]) -> None:
    """Match by position, never by quantity. Keep the reading away from the list edge."""
    sx, sy = observation.scales
    for cell in cells:
        x, y = cell.center
        new = _StackReading(cell, x / sx, 360 + (y - 360) / sy, thumb)
        for index, old in enumerate(readings):
            if old.same_position(new):
                if new.clarity() > old.clarity():
                    readings[index] = new
                break
        else:
            readings.append(new)


@dataclass(frozen=True)
class _Badge:
    stars: int
    rank: int
    placed: int
    owned: int | None


@dataclass(frozen=True)
class Survey:
    """Stock by stack. A badge confirms the current placement, never a future refill."""

    tab: int
    stacks: tuple[Stack, ...]
    badge: _Badge | None = None
    complete: bool = True  # do not overwrite a level with a partial sum

    def after(self, stars: int | None, rank: int | None, units: int, stack_size: int | None = None) -> Survey:
        """Keep the amounts still known after cooking. Never spend an uncertain level twice. The counts say
        how much there is at least (one may leave out what the slots held): a level that runs out may be
        there still, and the reading is no longer ``complete``."""
        left = list(self.stacks)
        # Use the observed stack before falling back to the pool. Equal counts are interchangeable.
        if (stars is not None and rank is not None and stack_size is not None and stack_size >= units
                and (stars, rank, stack_size) in left):
            left[left.index((stars, rank, stack_size))] = stars, rank, stack_size - units
        else:
            for i in sorted(range(len(left)), key=lambda i: -(left[i][2] or 0)):  # as the game does: the fullest first
                level, quality, count = left[i]
                if (stars is None or stars == level) and (rank is None or rank == quality):
                    taken = min(units, count or 0)
                    if count is not None:
                        left[i] = level, quality, count - taken
                    if stars is not None and rank is not None:
                        units -= taken
        stacks = tuple(stack for stack, was in zip(left, self.stacks) if stack == was or stack[2] != 0)
        ran_out = {stack[0] for stack in left} - {stack[0] for stack in stacks}
        return replace(self, stacks=stacks, badge=None, complete=self.complete and not ran_out)

    @property
    def lowest(self) -> int | None:
        """The lowest star level there is, which the game takes first. A stack whose count did not read is
        there like any other, and so is one that shows 0: a slot holds all of it."""
        return min((stars for stars, _, _ in self.stacks), default=None)

    def available(self, reserve: Reserve, max_rank: int, max_stars: int) -> dict[int, int]:
        stock = read_stock(self.stacks, max_rank=max_rank, max_stars=max_stars, reserve=reserve)
        if stock.problem:
            return {}
        if reserve.total:
            return {0: stock.usable}
        if reserve.by_star:
            return {pool.stars: pool.usable for pool in stock.pools if pool.stars is not None}
        levels: dict[int, int] = {}
        for stars, _, count in stock.allowed:
            levels[stars] = levels.get(stars, 0) + (count or 0)
        return levels


def take_off(readings: dict[str, Survey], name: str, stars: int | None, rank: int | None, units: int,
             stack_size: int | None = None) -> None:
    """Take what was cooked off the reading of ``name`` (``Survey.after``). One that no longer says which
    levels there are goes: the list is read again when the ingredient is needed."""
    if name in readings:
        readings[name] = readings[name].after(stars, rank, units, stack_size)
        if not readings[name].complete:
            del readings[name]


@dataclass(eq=False)
class _Refill:
    """Slots drawing from the same physical stack share one refill limit."""

    left: int


@dataclass
class SlotPlan:
    """A chosen slot during one ``cook``: what the list showed and what fed it last.

    After each round the game fills the slot again by itself, with the same ingredient but not from
    the same stack: from the lowest star level there is, whichever was chosen, and there from the
    fullest stack, going on to the next when it holds less than a round. So a slot that is ``alone``
    needs no filling while the lowest level lasts, and one with a higher level needs it every round."""

    choice: SlotChoice
    stock: int | None = None  # units it may use: within the quality and star range, less the reserve
    stack: tuple[int, int] | None = None  # common (stars, rank) of the stacks that filled it last: its level
    first: int = 0  # units it might use when the cook began (``StoveMacros.cook`` with ``rotate``)
    apart: tuple[int, ...] = ()  # other slots that hold the ingredient to other star levels
    # Units it may still take after the rounds cooked from it (less where a reserve holds back): what its
    # level holds when it is ``alone``, else what the stack that filled it holds; 0 when the game's own
    # refill would not be the same.
    left: int = 0
    shared: bool = False  # the ingredient is chosen for another slot too
    alone: bool = False  # no other slot of the dish can draw on the ingredient
    survey: Survey | None = None
    counted: bool = False  # remaining quantities already include every completed round
    out: bool = False  # the list showed no unit of the ingredient this slot may use (another ingredient could)
    source: _Refill | None = None
    drawn_from: int | None = None
    pending: tuple[int, ...] = ()  # other slots still to be filled on a change of ingredients
    told: bool = False  # the log says already why it is filled every round

    def consume(self, units: int) -> None:
        """Charge this slot and its physical stack only after a completed round."""
        self.left -= units
        self.drawn_from = self.source.left if self.source is not None else None
        if self.source is not None:
            self.source.left = max(0, self.source.left - units)


@dataclass(frozen=True)
class SlotSeen:
    """A chosen slot on one picture: where it is and what its icon reads as."""

    index: int
    want: str
    center: tuple[int, int] | None  # None: the picture shows no slot at that place
    icon: SlotIcon | None

    @property
    def verdict(self) -> bool | None:
        """True: surely the chosen ingredient. False: surely another one, or no slot there. None:
        this picture cannot tell (the icon matches nothing well enough, or two too closely)."""
        if self.center is None or self.icon is None:
            return False
        if self.icon.sure:
            return self.icon.name == self.want
        return None

    def describe(self) -> str:
        """For the log: what the slot was taken for."""
        slot = f"第 {self.index + 1} 格指定「{self.want}」"
        if self.center is None or self.icon is None:
            return f"{slot}，画面上没有找到这一格"
        if self.icon.sure:
            return f"{slot}，认出的是「{self.icon.name}」"
        guesses = "、".join(f"「{name}」{score:.2f}" for name, score in self.icon.ranking[:2])
        return f"{slot}，认不准（最像{guesses}）"

    def record(self) -> dict[str, object]:
        """For the failure record: the slot, what was wanted and what each candidate scored."""
        found: dict[str, object] = {"slot": self.index + 1, "want": self.want, "center": self.center}
        if self.icon is not None:
            found.update(self.icon.record())
        return found


@dataclass
class _Ledger:
    """What one chosen ingredient may still give within one ``cook``, by pool, kept across its
    rounds (``SlotMacros._carry``), and how each slot chosen for it was filled last: (its plan,
    units placed by pool, ``plan.left`` right after). The cook loop takes the round's portions
    off ``plan.left`` of every plan, so the difference tells what each slot gave since."""

    usable: dict[int | None, int] = field(default_factory=dict)
    fills: list[tuple[SlotPlan, dict[int | None, int], int]] = field(default_factory=list)

    def reserve_slots(self, budget: dict[BudgetKey, int], part: Part, pool: int | None, free: int) -> None:
        """Keep the full stock for the dish limit. Only this round's fills share the remainder."""
        budget[part] = sum(self.usable.values())
        for level in self.usable:
            budget[part, level] = free if level == pool else 0

    def settle(self) -> None:
        """Charge completed rounds once, before a fresh scan or a partial refill."""
        for index, (member, placed, mark) in enumerate(self.fills):
            spent = mark - member.left
            for pool, units in consumed(placed, spent).items():
                if pool in self.usable:
                    self.usable[pool] -= units
            self.fills[index] = (member, placed, member.left)


# A round's ``budget``: the units read first for a part (``SlotChoice.part``), and what each star level
# of it may still give (None: every level together).
Part = tuple[str, Reserve]
BudgetKey = Part | tuple[Part, int | None]
RARITY_RANK = {"normal": 0, "blue": 1, "purple": 2, "gold": 3}  # a slot's background, as a list rank


@dataclass(frozen=True)
class SlotShown:
    """What slot ``index`` (top to bottom) shows on the cooking screen: its ingredient as matched
    (``icon``; a name only when ``sure``) and the rank of its background (None when unknown)."""

    index: int
    icon: SlotIcon
    rank: int | None

    @property
    def name(self) -> str | None:
        return self.icon.name if self.icon.sure else None

    def record(self) -> dict[str, object]:
        """For the failure record: the slot, its background and what each candidate scored."""
        return {"slot": self.index + 1, "rank": self.rank, **self.icon.record()}


class SlotMacros:
    """L3 for the ingredient slots of the cooking screen. Holds only L2 visions: what it may use
    of the stove (``StoveView``) and the slot picker."""

    def __init__(self, stove: StoveView, picker: IngredientPicker):
        self._stove = stove
        self._picker = picker
        self._ledgers: dict[tuple[str, Reserve], _Ledger] = {}  # by ``SlotChoice.part``, for the cook under way
        # Where things were seen in the list, as the thumb top of their page, by tab: each stack by
        # (name, tab, stars, rank); an ingredient's first stack, and a stack in a slot, by (name, tab).
        self._stack_pages: dict[tuple[str, int, int, int], int] = {}
        self._first_pages: dict[tuple[str, int], int] = {}
        self._badge_pages: dict[tuple[str, int], int] = {}
        self._bare = False  # the dish has no batch control, so no counts under its slots (``_without_bar``)

    def _check_stop(self) -> None:
        if self._stove.stopped:
            raise TaskStopped(STOPPED)

    def _walk_picker(self, visit: Callable[[Observation], bool], tab: int, start: int | None = None, *, before: int = 0,
                     first: Callable[[Observation], bool] | None = None,
                     restart: Callable[[], None] | None = None, current_first: bool = False,
                     complete: Callable[[], bool] | None = None) -> bool:
        """From the top of the picker list, page down and call ``visit`` on each page until it
        returns True (True) or the list ends (False; where, depends on the ``tab``: ``_page_down``).
        The first page turn waits for the list to hold still (it slides in, and redraws after a tab
        change).

        With ``start`` (a page's thumb top, seen before) the walk begins there instead, ``before``
        pages higher (``IngredientPicker.seek``). The list may have changed since: when its first
        page fails ``first``, or ``HINT_PAGES`` page turns from there do not find it, the walk
        starts over from the top. Not so when the list ends there and ``complete`` says the pages
        from ``start`` down already showed everything the visit came for."""
        picker = self._picker
        observation = picker.settled(self._stove.observe())
        if current_first:
            self._check_stop()
            if visit(observation):
                return True
        if start is not None and picker.thumb(observation) is not None:
            observation = picker.seek(observation, start, before=before)
            if first is None or first(observation):
                for turn in range(HINT_PAGES + 1):
                    self._check_stop()
                    if visit(observation):
                        return True
                    if turn == HINT_PAGES:
                        break
                    following = self._page_down(tab)
                    if following is None:
                        if complete is not None and complete():
                            return True
                        break
                    observation = following
            self._stove.log("食材列表在记下的位置附近没找到，从顶上重新找。")
            if restart is not None:
                restart()  # what the walk from there tallied is counted again from the top
        for _ in range(MAX_PICKER_PAGES):
            upper = picker.scroll(observation, upward=True)
            if upper is None or upper is observation:
                break
            observation = upper
        for _ in range(MAX_PICKER_PAGES):
            self._check_stop()
            if visit(observation):
                return True
            following = self._page_down(tab)
            if following is None:
                return False
            observation = following
        return False

    def _page_down(self, tab: int) -> Observation | None:
        """The next page of the picker list, or None at its end. A picture without the scroll thumb
        does not show where the list is: it is the end only when a second one has none either.

        A category's tab lists the stacks the slot takes first and the others, greyed out, after
        them: a page of greyed ones alone, on two pictures, ends it. How 全部 (0) sorts them is not
        known."""
        picker = self._picker
        observation = self._stove.observe()
        if picker.thumb(observation) is None:
            observation = self._stove.observe()
        if tab and picker.only_greyed(observation) and picker.only_greyed(self._stove.observe()):
            return None
        return picker.scroll(observation)

    def _top(self, observation: Observation) -> int | None:
        thumb = self._picker.thumb(observation)
        return thumb[0] if thumb is not None else None

    def _open_slot(self, observation: Observation, index: int) -> None:
        def slot_center(seen: Observation) -> tuple[int, int] | None:
            found = self._slot_centers(seen)
            return found[index] if index < len(found) else None

        self._picker.click_found(observation, slot_center, delay=0.4)
        for _ in range(4):
            if self._picker.is_open(self._stove.observe()):
                return
            self._stove.wait(0.25)
        raise MacroFailed("点开食材槽后没有出现食材列表")

    def _close_slot(self) -> None:
        # 开始烹饪 is visible behind the picker too. Only retry after the list title
        # has stayed visible, never on an uncertain screen or a delayed transition.
        picker, stove = self._picker, self._stove
        seen = stove.observe()
        for attempt in range(2):
            self._check_stop()
            if picker.is_open(seen):
                try:
                    picker.back(seen, retry=bool(attempt))
                except DetectionFailed as error:
                    raise MacroFailed(f"关闭食材列表失败：{error}") from error
            visible = returned = 0
            # Allow a second confirming frame if the picker disappeared on the last poll.
            polls = 4
            for poll in range(polls + 1):
                if poll == polls and not returned:
                    break
                stove.wait(0.08 if returned else 0.3)
                self._check_stop()
                seen = stove.observe()
                if picker.is_open(seen):
                    visible += 1
                    returned = 0
                else:
                    visible = 0
                    returned = returned + 1 if stove.button(seen) is not None else 0
                    if returned >= 2:
                        return
            if attempt or visible < 2:
                break
            stove.log("食材列表仍在，重新确认后尝试按 Esc 返回烹饪界面。")
            seen = stove.observe()
        # A new recipe cannot safely be selected from an unconfirmed screen.
        raise MacroFailed("没能从食材列表回到烹饪界面，请确认游戏在前台且右上角返回键未被遮挡")

    def prepare(self, plan: SlotPlan, want: int, max_rank: int = 3,
                need: tuple[int, int] | None = None, max_stars: int = 3, *,
                uses: int = 1, budget: dict[BudgetKey, int] | None = None,
                stage: Callable[[str], None] | None = None, t: CookingText = CookingText()) -> tuple[int, str | None]:
        """Make the slot of ``plan`` hold ``want`` units of its chosen ingredient, from the cooking
        screen back to it. Returns (units in the slot, None) or (0, why not, user-facing).

        When the slot already shows the ingredient and there is enough left of what it was filled
        from (``SlotPlan.left``), the game's own refill is right: nothing to do. With more units in
        the slot than that, the game topped it up with something else. Then, as players do
        it, in the slot's list: read every stack of the ingredient with its count, take as usable
        the stacks within ``max_rank`` and the star range (the choice's reserve may have its own,
        else ``max_stars``) less what the reserve leaves of each star level (``cooking_budget``),
        refuse when ``need`` (units, portions) is more than that (the game would quietly mix in
        another ingredient and still show this one), take the game's choice out with its badge
        ``−``, then click the stacks with the fewest stars first and ``+`` up to ``want``, never
        past the usable units of a star level.

        ``uses`` is how many slots of the dish the ingredient is chosen for (``SlotChoice.part``): a
        slot then takes at most its share of the usable units. ``budget`` holds, for this round, the
        usable units read for each part and what each of its star levels may still give: the first of
        its slots reads them, and the others go by that count less what the slots before took,
        since a list that shows what is left drops once the first slot is filled, and one that
        does not would let each slot take the same units of a level."""
        try:
            if budget is None:
                plan.survey = None
            return self._prepare(plan, want, max_rank, need, max_stars, uses=uses, budget=budget, stage=stage, t=t)
        except DetectionFailed as error:  # the picture kept going out of date: nothing old was clicked
            return 0, str(error)

    def _prepare(self, plan: SlotPlan, want: int, max_rank: int = 3,
                 need: tuple[int, int] | None = None, max_stars: int = 3, *,
                 uses: int = 1, budget: dict[BudgetKey, int] | None = None,
                 stage: Callable[[str], None] | None = None, t: CookingText = CookingText()) -> tuple[int, str | None]:
        """The steps of ``prepare``."""
        stove, picker = self._stove, self._picker
        choice = plan.choice
        observation = stove.observe()
        centers = self._slot_centers(observation)
        if choice.index >= len(centers):
            return 0, f"没有找到第 {choice.index + 1} 个食材槽"
        center = centers[choice.index]
        others = [c for i, c in enumerate(centers) if i != choice.index]
        held = picker.slot_icon(observation, center, choice.candidates)
        self._bare = False
        seen, placed = self._read_placed(center)
        if not placed and self._without_bar(seen):
            self._bare = True
            placed = self._units(seen, center)
        if placed is None:
            return 0, f"读不到第 {choice.index + 1} 个槽位的数量"
        if (plan.stack is not None and want <= placed <= plan.left
                and held.sure and held.name == choice.name):
            return want, None
        if placed > 0 and (not held.sure or held.name is None):
            return 0, f"认不出第 {choice.index + 1} 个槽位里现在的食材"
        hold = self._holding(observation, centers, plan, uses)
        plan.stack = None  # until it is filled again: a failure on the way leaves it unknown
        self._open_slot(observation, choice.index)
        started, pages = picker.now(), picker.pages
        try:
            problem, units = self._swap(plan, center, others, held.name if placed > 0 else None, want, max_rank,
                                        need, max_stars, uses=uses, budget=budget, holding=placed, hold=hold, stage=stage, t=t)
        except DetectionFailed as error:
            # A step in the list could not confirm its result: the list still gets its record and is closed.
            problem, units = str(error), 0
        stove.log(f"选料「{choice.name}」：翻页 {picker.pages - pages} 次，用时 {picker.now() - started:.1f} 秒。")
        if problem is not None:
            picker.diagnostic(f"指定食材：{problem}", stove.observe(),
                              {"slot": choice.index, "want": choice.name, "count": want, "held": held.name,
                               "stock": plan.stock})
        self._close_slot()
        return (0, problem) if problem is not None else (units, None)

    def seen(self, plan: SlotPlan, observation: Observation) -> SlotSeen:
        """What the plan's slot shows on ``observation`` (``SlotSeen``)."""
        centers = self._slot_centers(observation)
        index = plan.choice.index
        if index >= len(centers):
            return SlotSeen(index, plan.choice.name, None, None)
        icon = self._picker.slot_icon(observation, centers[index], plan.choice.candidates)
        return SlotSeen(index, plan.choice.name, centers[index], icon)

    def matches(self, plan: SlotPlan, observation: Observation | None = None) -> bool:
        """The cooking screen (``observation``, else a fresh picture) surely shows the chosen
        ingredient in the plan's slot."""
        return self.seen(plan, observation if observation is not None else self._stove.observe()).verdict is True

    def shown(self, observation: Observation, names: Sequence[Sequence[str]] | None = None) -> list[SlotShown]:
        """Each slot's ingredient on ``observation``, read off the cooking screen (nothing is
        clicked): matched against ``names[i]``, the names slot ``i`` accepts, or against every
        ingredient picture when they are not known. The game shows one ingredient in a slot even
        when it made up a short stock with another, so this is what the slot shows, not all it holds."""
        every: tuple[str, ...] | None = None
        found = []
        slots = sorted(self._stove.slots(observation, "gold").slots, key=lambda slot: slot.center[1])
        for index, slot in enumerate(slots):
            accepts = names[index] if names is not None and index < len(names) else ()
            if not accepts:
                every = every if every is not None else self._picker.names()
                accepts = every
            icon = self._picker.slot_icon(observation, slot.center, accepts)
            found.append(SlotShown(index, icon, RARITY_RANK.get(slot.rarity)))
        return found

    def _slot_centers(self, observation: Observation) -> list[tuple[int, int]]:
        """The dish's slots from the top, the empty ones among them: an index counts them all."""
        found = [slot.center for slot in self._stove.slots(observation, "gold").slots]
        return sorted([*found, *self._picker.empty_slots(observation, found)], key=lambda c: c[1])

    def _check_badge(self, choice: SlotChoice, tab: int) -> _Badge | None:
        """Check only the current/recent page of a full slot, without walking the list."""
        picker = self._picker
        self._open_slot(self._stove.observe(), choice.index)
        try:
            if not picker.show_tab(tab):
                return None
            seen = picker.settled(self._stove.observe())
            top = self._badge_pages.get((choice.name, tab), self._first_pages.get((choice.name, tab)))
            badges: dict[str, _Badge] = {}
            for attempt in range(2):
                self._check_stop()
                self._survey_cells(seen, choice, {choice.name}, badges=badges, single_badge_only=True)
                if badges or attempt or top is None or self._top(seen) in (None, top):
                    break
                seen = picker.seek(seen, top)
            return badges.get(choice.name)
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error
        finally:
            if not self._stove.stopped:
                self._close_slot()

    def confirmed_slots(self, plans: Sequence[SlotPlan], stock: Survey, want: int,
                        max_rank: int, max_stars: int, budget: dict[BudgetKey, int]) -> set[int]:
        """One 10 badge on a verified stack accounts for both 5/5 slots of the dish."""
        first = plans[0]
        choice = first.choice
        if stock.badge is None and first.stack is None:
            return set()
        read = read_stock(stock.stacks, max_rank=max_rank, max_stars=max_stars, reserve=choice.reserve)
        if read.problem or all(stars != stock.lowest for stars, _, _ in read.allowed):
            return set()  # the game fills the slots with the lowest level, and that is not to be used
        seen = self._stove.observe()
        slots = sorted(self._stove.slots(seen, "gold").slots, key=lambda slot: slot.center[1])
        if len(slots) != len(plans) or any(p.choice.index >= len(slots) for p in plans):
            return set()
        full = []
        for plan in plans:
            center = slots[plan.choice.index].center
            icon = self._picker.slot_icon(seen, center, plan.choice.candidates)
            if not icon.sure:
                return set()
            if icon.name == choice.name:
                count = self._picker.slot_counts(seen, center)
                if count is None or count[0] != MAX_BATCH:
                    return set()
                full.append(plan)
        if not full:
            return set()
        badge = stock.badge or self._check_badge(full[0].choice, stock.tab)
        if badge is None or badge.placed != MAX_BATCH * len(full):
            return set()
        stars, rank, placed = badge.stars, badge.rank, badge.placed
        if any(RARITY_RANK.get(slots[p.choice.index].rarity) != rank for p in full):
            return set()
        counts = [n or 0 for s, r, n in read.allowed if (s, r) == (stars, rank)]
        if stars != stock.lowest or not counts:
            return set()  # a higher level would be right for this round only
        pool = choice.reserve.pool(stars)
        room = read.room()
        # Identical star and quality levels can span several stacks. Only reuse a known source.
        owned = counts[0] if len(counts) == 1 else badge.owned
        if owned is None or owned not in counts:
            return set()
        available = min(room.get(pool, 0), owned)
        if available < want * len(plans) or owned < placed + want * (len(plans) - len(full)):
            return set()
        ledger = self._ledgers[choice.part] = _Ledger(usable=room)
        source = _Refill(owned)
        for plan in full:
            plan.stock, plan.survey = read.usable, stock
            plan.stack, plan.left = (stars, rank), available
            if plan.alone:
                plan.left = min(room.get(pool, 0), sum(counts))
            self._record(plan, [((stars, rank, owned), want, available)], None if plan.alone else source)
        if len(full) < len(plans):
            ledger.reserve_slots(budget, choice.part, pool, available - want * len(full))
        self._stove.log(f"已确认「{choice.name}」{stars}★ 共 {placed} 个，沿用 {len(full)} 个槽位。")
        return {p.choice.index for p in full}

    def refilled_slots(self, plans: Sequence[SlotPlan], want: int, budget: dict[BudgetKey, int]) -> set[int]:
        """Charge the shared stock as a group, but keep each matching slot independently."""
        first = plans[0]
        name = first.choice.name
        part = first.choice.part
        ledger = self._ledgers.get(part)
        if (ledger is None or len(ledger.fills) != len(plans) or first.stack is None
                or any(plan.stack != first.stack or plan.left < want or plan.survey is None
                       or not any(plan is member for member, _, _ in ledger.fills) for plan in plans)):
            return set()
        pool = first.choice.reserve.pool(first.stack[0])
        ledger.settle()
        sources = Counter(p.source for p in plans)
        for source, slots_using in sources.items():
            if source is None or source.left < want * slots_using:
                return set()
        available = ledger.usable.get(pool, 0)
        if available < want * len(plans):
            return set()
        self._check_stop()
        seen = self._stove.observe()
        slots = sorted(self._stove.slots(seen, "gold").slots, key=lambda slot: slot.center[1])
        # An automatic slot may have spent the same stock without a ledger entry.
        if len(slots) != len(plans):
            return set()
        kept = set()
        held = 0
        for plan in plans:
            index = plan.choice.index
            if index >= len(slots):
                return set()
            if RARITY_RANK.get(slots[index].rarity) != first.stack[1]:
                continue
            center = slots[index].center
            icon = self._picker.slot_icon(seen, center, plan.choice.candidates)
            count = self._picker.slot_counts(seen, center)
            if icon.sure and icon.name == name and count is not None and count[0] >= want:
                kept.add(index)
                held += count[0]
        if kept and len(kept) < len(plans):
            needed = held + want * (len(plans) - len(kept))
            if len(sources) == 1 and first.source is not None and first.source.left < needed:
                return set()  # a slot holding more than its share must give the excess back
            # The game can substitute a different ingredient in just one slot. Reserve
            # the others' shares before making that slot use the same survey.
            ledger.reserve_slots(budget, part, pool, available - want * len(kept))
        return kept

    def fill_order(self, plans: Sequence[SlotPlan], stock: Survey | None, max_rank: int,
                   max_stars: int) -> Sequence[SlotPlan]:
        """Release a shared ingredient before dividing it among the slots that still need it."""
        targets = {plan.choice.name for plan in plans}
        if len(targets) == 1:
            if stock is None:
                return plans
            usable = stock.available(plans[0].choice.reserve, max_rank, max_stars)
            if len(stock.stacks) == 1 and not any(0 < units < MAX_BATCH * len(plans) for units in usable.values()):
                return plans
        seen = self._stove.observe()
        centers = self._slot_centers(seen)

        def holding(plan: SlotPlan) -> int:
            index = plan.choice.index
            if index >= len(centers):
                return 0
            center = centers[index]
            icon = self._picker.slot_icon(seen, center, plan.choice.candidates)
            if not icon.sure or icon.name not in targets:
                return 0
            if len(targets) > 1:
                # A slot changing fish can conceal several stacks from the slot keeping it.
                return int(icon.name != plan.choice.name)
            return self._units(seen, center) or 0

        return sorted(plans, key=holding, reverse=True)

    def _read_placed(self, center: tuple[int, int]) -> tuple[Observation, int | None]:
        """Units in the slot (``_units``), looked at twice before giving up."""
        stove = self._stove
        for _ in range(2):
            observation = stove.observe()
            units = self._units(observation, center)
            if units is not None:
                return observation, units
            stove.wait(0.2)
        return observation, None

    def _units(self, observation: Observation, center: tuple[int, int]) -> int | None:
        """Units in the slot on ``observation``: its ``placed/portions`` text, 0 for an empty slot
        (dark, no text). The game writes no text under the slots of a dish below 掌握, which cooks
        one portion at a time (realtest 2026-12-21: 番茄炸鱼披萨 at 入门): a filled slot holds 1
        there. On any other dish its count did not read (None)."""
        counts = self._picker.slot_counts(observation, center)
        if counts is not None:
            return counts[0]
        if self._picker.slot_empty(observation, center):
            return 0
        return 1 if self._bare else None

    def _without_bar(self, observation: Observation) -> bool:
        """The cooking screen shows 开始烹饪 and surely no batch control."""
        button = self._stove.button(observation)
        return button is not None and self._stove.batch(observation, button).state == "none"

    def _swap(self, plan: SlotPlan, center: tuple[int, int], others: Sequence[tuple[int, int]], held: str | None,
              want: int, max_rank: int, need: tuple[int, int] | None,
              max_stars: int = 3, *, uses: int = 1, budget: dict[BudgetKey, int] | None = None,
              holding: int = 0, hold: int = 0, stage: Callable[[str], None] | None = None, t: CookingText = CookingText()) -> tuple[str | None, int]:
        """In the slot's list: survey, refuse a short stock, take the game's choice out, fill.
        Each step works under the ingredient's own tab (shorter than 全部), and falls back to
        全部 when the tab does not show it. ``holding`` is the units the slot holds (of ``held``).

        From the second round on the slots hold the chosen ingredient again (the game refills
        them from the same stacks), and the list may count those units or not: some stacks show
        every unit, some only what no slot holds. Which one cannot be told from one picture, so
        the read is never raised by the units in the slots; instead the first read of the cook,
        less what the rounds took, is kept (``_carry``) and the larger of the two is used: both
        are at most what is there, so nothing is used twice and nothing is taken off twice."""
        choice, picker = plan.choice, self._picker
        shown: list[int | None] = [None]

        def clear_slot(held: str) -> str | None:
            """Empty the slot, which shows ``held``. The game tops a short pick up with another
            ingredient: once ``held`` is out the slot shows that one, and it goes the same way."""
            problem: str | None = None
            for _ in range(MAX_BATCH):
                if not show(choice.tab(held)):
                    return "食材列表没能切换分类"
                report(f"正在取出第 {choice.index + 1} 格的「{held}」",
                       t("正在取出第 {slot} 格的「{name}」", slot=choice.index + 1, name=t(held)))
                problem, following = self._take_out(center, others, held, choice.candidates, shown[0] or 0, plan.pending)
                if problem is not None and following is None and shown[0] != 0 and show(0):
                    problem, following = self._take_out(center, others, held, choice.candidates, 0, plan.pending)
                if following is None:
                    break
                held = following
            if problem is None and held == choice.name and choice.require_stars:
                picker.uncover_badge(self._stove.observe())
            return problem

        def show(tab: int) -> bool:
            if shown[0] == tab:
                return True
            if picker.show_tab(tab):
                shown[0] = tab
                return True
            return tab != 0 and show(0)

        def report(text: str, display: str) -> None:
            self._stove.log(text + "。")
            if stage is not None:
                stage(display)

        tab = plan.survey.tab if plan.survey is not None else choice.tab(choice.name)
        if not show(tab):
            return "食材列表没能切换分类", 0
        if plan.survey is None:
            report("检查所用食材的库存", t("检查所用食材的库存"))
            tab = shown[0] or 0
            scanned = self._survey(choice, tab, held)
            if not scanned and tab != 0 and show(0):
                tab = 0
                scanned = self._survey(choice, tab, held)
            plan.survey = Survey(tab, tuple(scanned))
        if not plan.survey.stacks:
            plan.stock, plan.out = 0, True
            return f"食材列表里没有找到「{choice.name}」", 0
        if choice.require_stars and any(not stars for stars, _, _ in plan.survey.stacks):
            # Another slot can keep the badge in place after this one is emptied.
            # Take a new snapshot: returning units can also change a readable stack.
            plan.survey = None
            if held is not None:
                problem = clear_slot(held)
                if problem is not None:
                    return problem, 0
                held = None
                if not show(tab):
                    return "食材列表没能切换分类", 0
                tab = shown[0] or 0
                self._forget_stack_pages(choice.name, tab)
                scanned = self._survey(choice, tab)
                if scanned and all(stars for stars, _, _ in scanned):
                    plan.survey = Survey(tab, tuple(scanned))
            if plan.survey is None:
                return f"未能确认「{choice.name}」被遮挡的星级", 0
        reserve = choice.reserve
        stock = read_stock(plan.survey.stacks, max_rank=max_rank, max_stars=max_stars, reserve=reserve)
        scope = "品质范围" if max_stars >= 3 and reserve.stars is None else "品质和星级范围"
        if stock.problem == "out_of_range":
            plan.stock, plan.out = 0, True
            return f"「{choice.name}」只有超出{scope}的", 0
        if stock.problem == "unreadable":
            return f"读不清「{choice.name}」的库存数量", 0
        plan.stock = stock.usable
        if stock.problem == "reserve_unreadable":
            return _reserve_unread(choice.name, reserve, stock), 0
        if budget is not None and choice.part not in budget:
            stock = self._carry(plan, stock, hold)  # the round's first read of this part
            plan.stock = stock.usable
        reserved = stock.reserved
        room = stock.room()
        if budget is not None:
            # The round's first read of this part counts for all its slots, and a star level
            # gives no more than the slots before left of it (see ``prepare``). A later slot does
            # not go by its own read: one that leaves out what the slots hold would take off its
            # own units again.
            plan.stock = budget.setdefault(choice.part, plan.stock)
            for level, usable in list(room.items()):
                room[level] = budget.setdefault((choice.part, level), usable)
        if need is not None and plan.stock < need[0]:
            portions = f"{need[1]} 份" + (f"（需 {need[0]} 个）" if need[0] != need[1] else "")
            if reserved:
                return (f"「{choice.name}」{_reserve_text(reserve, stock)}，只能用 {plan.stock} 个，"
                        f"不够还要做的 {portions}；指定食材时不做超出可用数量的份数"), 0
            return (f"「{choice.name}」在{scope}内只有 {plan.stock} 个，不够还要做的 {portions}；"
                    "指定食材时不做超出库存的份数"), 0
        if reserved and plan.stock <= 0:
            plan.out = True
            return f"「{choice.name}」{_reserve_text(reserve, stock)}，没有可以用的了", 0
        share = slot_share(plan.stock, uses)
        if share <= 0:
            plan.out = True
            usable = f"只能用 {plan.stock} 个" if reserved else f"在{scope}内只有 {plan.stock} 个"
            slots = f"，{uses} 格都用它" if uses > 1 else ""
            return f"「{choice.name}」{usable}{slots}，不够做 1 份", 0
        if held is not None:
            problem = clear_slot(held)
            if problem is not None:
                return problem, 0
        if not show(tab):
            return "食材列表没能切换分类", 0
        # Returned units may increase capacity on lists showing free stock. They do not
        # change the observed counts used to distinguish stacks behind badges.
        back = holding if held == choice.name else 0
        report(f"正在为第 {choice.index + 1} 格选择「{choice.name}」",
               t("正在为第 {slot} 格{action}「{name}」", slot=choice.index + 1, action=t("选择"), name=t(choice.name)))
        stacks = stock.allowed
        if plan.alone:  # as the game does: one stack for the whole round where there is one
            stacks = tuple(sorted(stacks, key=lambda stack: (stack[0], stack[1], -(stack[2] or 0))))
        units, used, separate = self._fill(center, choice, min(want, share), stacks, room, tab, back=back)
        if budget is not None:
            for level, left in room.items():
                budget[choice.part, level] = left
        if not units:
            # The picker was searched and the slot is still empty. Let rotation
            # try another choice without writing an inferred zero to inventory.
            plan.stock, plan.out = 0, True
            return f"没能把「{choice.name}」放进槽位", 0
        levels = {(stack[0], stack[1]) for stack, _, _ in used}
        plan.stack = level = levels.pop() if len(levels) == 1 else None
        source, plan.left = None, 0
        if level is not None and (lowest := plan.survey.lowest) is not None and lowest < level[0]:
            if not plan.told:
                plan.told = True
                self._stove.log(f"背包里还有{f' {lowest}★ 的' if lowest else '没看清星级的'}「{choice.name}」，游戏续料会先拿它们，"
                                f"所以每轮都要重新放一次 {level[0]}★ 的。")
        elif level is not None:
            most = stock.room().get(reserve.pool(level[0]), 0)
            if plan.alone:
                plan.left = min(sum(count or 0 for *of, count in stacks if tuple(of) == level), most)
            elif len(used) == 1:  # several piles do not tell which of them it will be
                stack, _, could = used[0]
                if separate is not None:
                    source = _Refill(separate)
                    plan.left = min(separate, most)
                else:
                    plan.left = min(could, stack[2] or 0)
        if budget is not None:
            self._record(plan, used, source)
        return None, units

    def _badged(self, observation: Observation, cells: Sequence[ListCell]) -> list[ListCell]:
        """Use only badges and icons from the same frame. Seeking can shift the entire grid."""
        badges = self._picker.badges(observation)
        return [cell for cell in cells if any(
            abs(x - cell.center[0]) <= 10 and abs(y - cell.center[1]) <= 10 for _, (x, y) in badges)]

    def _survey_cells(self, observation: Observation, choice: SlotChoice, names: set[str], *,
                      badges: dict[str, _Badge] | None = None,
                      single_badge_only: bool = False) -> list[ListCell]:
        """Inspect selected stacks in a full slot, or probe one badged target in an empty slot."""
        picker = self._picker
        cells = [cell for cell in picker.cells(observation, names, choice.candidates, counts=True)
                 if cell.name in names]
        if not choice.require_stars or not cells or (badges is None and all(cell.stars for cell in cells)):
            return cells
        badged = self._badged(observation, cells)
        if not badged:
            return cells
        centers = self._slot_centers(observation)
        if choice.index >= len(centers):
            return cells
        center = centers[choice.index]
        slot_counts = picker.slot_counts(observation, center)
        before = slot_counts[0] if slot_counts is not None else None
        name = choice.name
        if before == MAX_BATCH:
            held = picker.slot_icon(observation, center, choice.candidates)
            if not held.sure or held.name not in names or held.name is None:
                return cells
            name = held.name
        elif badges is not None:
            # Collecting alternatives must never select one in a non-full slot.
            return cells
        badged = [cell for cell in badged if cell.name == name]
        if not badged:
            return cells
        if len(badged) > 1 and before != MAX_BATCH:
            # Never guess which slot a minus button would affect.
            icons = (picker.slot_icon(observation, point, choice.candidates) for point in centers)
            if sum(icon.sure and icon.name == name for icon in icons) > 1:
                raise DetectionFailed(f"多个槽位使用不同堆的「{name}」，无法确认该退回哪一堆")
            return cells
        if before not in (MAX_BATCH, 0) and not (before is None and picker.slot_empty(observation, center)):
            return cells
        single = len(badged) == 1
        if (badges is not None and name in badges) or (single_badge_only and not single):
            return cells
        for index, cell in enumerate(badged):
            if cell.stars and badges is None:
                continue
            if index:
                # A full slot can inspect its selected stacks without adding a unit.
                # The previous click may have moved the list. Verify the next ring afresh.
                observation = picker.settled(self._stove.observe())
                if self._units(observation, center) != MAX_BATCH:
                    raise DetectionFailed("查看食材详情后，槽位数量与预期不符")
                current = picker.cells(observation, {name}, choice.candidates, counts=True)
                if cell not in self._badged(observation, current):
                    continue
            self._check_stop()
            command = picker.click(observation, cell.center, delay=0.35)
            if command.stale or command.not_sent:
                continue
            fresh, placed = self._read_placed(center)
            if placed != (MAX_BATCH if before == MAX_BATCH else 1):
                raise DetectionFailed("查看食材详情后，槽位数量与预期不符")
            try:
                stars = picker.detail_stars(fresh, name, choice.candidates)
            finally:
                if before != MAX_BATCH:
                    self._undo_unit(fresh, center, cell.center, 0)
            if stars is None:
                continue
            cells[cells.index(cell)] = replace(cell, stars=stars)
            if badges is not None and single:
                # Several separate badges must never certify a single automatic refill.
                minus = next((button for button, (x, y) in picker.badges(observation)
                              if abs(x - cell.center[0]) <= 10 and abs(y - cell.center[1]) <= 10), None)
                if minus and (taken := picker.badge_count(observation, minus)):
                    badges[name] = _Badge(stars, cell.rank, taken, cell.count)
        return cells

    def survey_selected(self, choices: Sequence[SlotChoice], wanted: set[str],
                        plain: Collection[str] = ()) -> dict[str, Survey]:
        """Read the selected ingredients together, once per compatible picker and tab. ``plain`` are
        those without star levels: a stack of any other that shows no stars has them covered."""
        readings: dict[str, Survey] = {}
        for choice in choices:
            for name in choice.names:
                if name not in wanted or name in readings:
                    continue
                tab = choice.tab(name)
                names = {item for item in wanted.intersection(choice.candidates) - readings.keys()
                         if choice.tab(item) == tab}
                self._check_stop()
                self._open_slot(self._stove.observe(), choice.index)
                try:
                    if not self._picker.show_tab(tab):
                        tab = 0
                        if not self._picker.show_tab(tab):
                            raise DetectionFailed("食材列表没能切换分类")
                    rings: list[_StackReading] = []
                    badges: dict[str, _Badge] = {}

                    def visit(seen: Observation) -> bool:
                        self._remember_badges(seen, choice, tab)
                        cells = self._survey_cells(seen, choice, names, badges=badges)
                        _merge_page(rings, seen, self._picker.thumb(seen), cells)
                        return False  # stacks of one ingredient can be several pages apart

                    self._walk_picker(visit, tab)
                except DetectionFailed as error:
                    raise MacroFailed(str(error)) from error
                finally:
                    if not self._stove.stopped:
                        self._close_slot()
                found: dict[str, list[Stack]] = {item: [] for item in names}
                covered: dict[str, list[tuple[int, int | None]]] = {}
                for ring in rings:
                    cell = ring.cell
                    if cell.name is None:
                        continue
                    if not cell.stars and cell.name not in plain:
                        covered.setdefault(cell.name, []).append((cell.rank, cell.count))
                        continue
                    found[cell.name].append((cell.stars, cell.rank, cell.count))
                    if ring.thumb is not None:
                        self._stack_pages.setdefault((cell.name, tab, cell.stars, cell.rank), ring.thumb[0])
                        self._first_pages.setdefault((cell.name, tab), ring.thumb[0])
                if covered:
                    self._resolve_covered(choices, tab, found, covered, badges)
                    # Known pages from a partial survey could end the next walk before a hidden stack.
                    for item in covered:
                        self._forget_stack_pages(item, tab)
                readings.update({item: Survey(tab, tuple(stacks), badges.get(item), item not in covered)
                                 for item, stacks in found.items()})
        return readings

    def _resolve_covered(self, choices: Sequence[SlotChoice], tab: int, found: dict[str, list[Stack]],
                         covered: dict[str, list[tuple[int, int | None]]],
                         badges: dict[str, _Badge]) -> None:
        """Only a full slot can show its own stack's stars without adding another unit."""
        seen = self._stove.observe()
        centers = self._slot_centers(seen)
        for choice in choices:
            if choice.index >= len(centers):
                continue
            center = centers[choice.index]
            icon = self._picker.slot_icon(seen, center, choice.candidates)
            name = icon.name
            # A confirmed badge has already been counted at its own position.
            if not icon.sure or not name or name in badges or name not in covered or len(covered[name]) != 1:
                continue
            counts = self._picker.slot_counts(seen, center)
            if not counts or counts[0] != MAX_BATCH:
                continue
            badge = self._check_badge(replace(choice, name=name, require_stars=True), tab)
            rank, count = covered[name][0]
            if badge is None or badge.rank != rank or count is None:
                continue
            found[name].append((badge.stars, rank, count))
            badges[name] = replace(badge, owned=count)
            if (name, tab) in self._badge_pages:
                self._stack_pages[name, tab, badge.stars, rank] = self._badge_pages[name, tab]
            del covered[name]

    def _forget_stack_pages(self, name: str, tab: int) -> None:
        """Discard inventory hints for one ingredient. Keep badge locations for taking it out."""
        self._first_pages.pop((name, tab), None)
        for key in list(self._stack_pages):
            if key[:2] == (name, tab):
                del self._stack_pages[key]

    def _remember_badges(self, observation: Observation, choice: SlotChoice, tab: int) -> None:
        top = self._top(observation)
        if top is not None:
            for _, stack in self._picker.badges(observation):
                icon = self._picker.badged_icon(observation, stack, choice.candidates)
                if icon.sure and icon.name:
                    self._badge_pages[(icon.name, tab)] = top

    def _holding(self, observation: Observation, centers: Sequence[tuple[int, int]], plan: SlotPlan,
                 uses: int) -> int:
        """Units of ``plan``'s ingredient the slots hold on the cooking screen: all a read of its
        list can leave out. 0 when a slot not chosen for it shows it too: the game takes from it
        there, which the bookkeeping does not see, so no read may be raised (review of #955). Slots
        that hold it to other star levels (``SlotPlan.apart``) take from stacks this read does not
        count."""
        name, index = plan.choice.name, plan.choice.index
        showing = []
        for at, center in enumerate(centers):
            if at in plan.apart:
                continue
            icon = self._picker.slot_icon(observation, center, plan.choice.candidates)
            if icon.sure and icon.name == name:
                showing.append((at, center))
        if sum(1 for at, _ in showing if at != index) > uses - 1:
            return 0  # more slots than the others chosen for it show it
        held = 0
        for _, center in showing:
            held += self._units(observation, center) or 0
        return held

    def _carry(self, plan: SlotPlan, stock: Stock, hold: int = 0) -> Stock:
        """The round's first read of ``plan``'s ingredient, raised to what its bookkeeping knows
        is still usable (``cooking_budget.carry_over``), by no more than the ``hold`` units the
        slots hold of it (``_holding``). The bookkeeping starts with the cook's first read and
        takes off, for every slot chosen for the ingredient, what it gave since it was filled
        (``cooking_budget.consumed``). A plan it has not seen means a new cook."""
        part = plan.choice.part
        ledger = self._ledgers.get(part)
        if ledger is None or not any(member is plan for member, _, _ in ledger.fills):
            ledger = self._ledgers[part] = _Ledger()
        ledger.settle()
        if not plan.counted:
            stock = carry_over(stock, ledger.usable, hold)
        for member, _, _ in ledger.fills:
            member.source = None  # the new scan supersedes the previous stack counts
        ledger.usable = stock.room()  # a pool the list no longer shows is not counted on
        return stock

    def _record(self, plan: SlotPlan, used: Sequence[tuple[Stack, int, int]], source: _Refill | None) -> None:
        """Note how ``plan``'s slot was filled, for ``_carry`` in the rounds to come."""
        ledger = self._ledgers.get(plan.choice.part)
        if ledger is None:
            return
        placed: dict[int | None, int] = {}
        for stack, gave, _ in used:
            pool = plan.choice.reserve.pool(stack[0])
            placed[pool] = placed.get(pool, 0) + gave
        fills = [fill for fill in ledger.fills if fill[0] is not plan]
        plan.source = source
        if len(used) == 1 and plan.stack is not None and source is None and not plan.alone:
            # No evidence of a separate stack: share the limit, or recheck if ambiguous.
            sources = {member.source for member, _, _ in fills
                       if member.stack == plan.stack and member.source is not None}
            if not sources:
                plan.source = _Refill(plan.left)
            elif len(sources) == 1:
                plan.source = next(iter(sources))
        ledger.fills = [*fills, (plan, placed, plan.left)]

    def _survey(self, choice: SlotChoice, tab: int, held: str | None = None) -> list[Stack]:
        """Every stack of the chosen ingredient as (stars, rank, count), top to bottom. Its stacks
        can be separated. Walk to the end on the first survey, then use the pages of
        each stack, and of a stack of ``held`` in a slot when one shows on the way, for the steps
        after (``_take_out``, ``_fill``). Starts two pages above where the stacks began last time,
        unless that page already shows one of them."""
        picker = self._picker
        # An empty page alone never proves that later star levels are absent.
        known = {(stars, rank) for name, category, stars, rank in self._stack_pages
                 if name == choice.name and category == tab}
        rings: list[_StackReading] = []

        def complete() -> bool:
            return bool(known) and known.issubset(
                (ring.cell.stars, ring.cell.rank) for ring in rings if ring.thumb is not None
            )

        def visit(observation: Observation) -> bool:
            found = self._survey_cells(observation, choice, {choice.name})
            _merge_page(rings, observation, picker.thumb(observation), found)
            if held is not None or choice.require_stars:
                self._remember_badges(observation, choice, tab)
            return not found and complete()

        def clear(observation: Observation) -> bool:
            return picker.at_top(observation) or not any(
                cell.name == choice.name for cell in picker.cells(observation, {choice.name}, choice.candidates))

        def restart() -> None:
            known.clear()
            rings.clear()

        self._walk_picker(visit, tab, self._first_pages.get((choice.name, tab)), before=2, first=clear,
                          restart=restart, complete=complete)
        pages: dict[tuple[int, int], int] = {}
        for ring in rings:
            if ring.thumb is not None:
                pages.setdefault((ring.cell.stars, ring.cell.rank), ring.thumb[0])
        self._forget_stack_pages(choice.name, tab)
        for (stars, rank), top in pages.items():
            self._stack_pages[(choice.name, tab, stars, rank)] = top
        if pages:
            self._first_pages[(choice.name, tab)] = min(pages.values())
        return [(ring.cell.stars, ring.cell.rank, ring.cell.count) for ring in rings]

    def _instead(self, center: tuple[int, int], held: str, accepts: Sequence[str]) -> str | None:
        """The ingredient the slot surely shows in place of ``held``, on two pictures; else None."""
        names = set()
        for _ in range(2):
            icon = self._picker.slot_icon(self._stove.observe(), center, accepts)
            names.add(icon.name if icon.sure else None)
        name = names.pop()
        return None if names or name == held else name

    def _take_out(self, center: tuple[int, int], others: Sequence[tuple[int, int]], held: str,
                  accepts: Sequence[str], tab: int, pending: Sequence[int]) -> tuple[str | None, str | None]:
        """Take every unit of ``held``, which the active slot shows, out of it through the badges of
        its stacks, from the page the survey saw one on when it did. Returns why the slot is not empty
        (None: it is), and the ingredient it shows now when that is another one: the units left are
        that one's, and a badge of ``held`` still there counts those of another slot."""
        picker = self._picker
        protected = list(others)
        joint: list[tuple[int, int]] = []
        start = self._stove.observe()
        following: str | None = None

        def changed(seen: Observation) -> bool:
            nonlocal following
            if not picker.same_icon(start, seen, center):
                following = self._instead(center, held, accepts)
            return following is not None

        def remaining(seen: Observation, placed: int | None) -> int:
            if placed is None:
                raise DetectionFailed("读不到槽位里的数量")
            if placed == 0:
                return 0  # the next slot has its own picker
            for other in joint:
                count = self._units(seen, other)
                if count is None:
                    raise DetectionFailed("读不到槽位里的数量")
                placed += count
            return placed

        def visit(observation: Observation) -> bool:
            for _ in range(STALE_LOOKS + 1):
                observation, active = self._read_placed(center)
                placed = remaining(observation, active)
                if placed == 0:
                    return True
                done = take(observation, placed)
                if done is not None:
                    return done or changed(self._stove.observe())
            raise DetectionFailed("取出槽位里的食材时画面一再过期，没有按旧画面继续点。")

        def visible(seen: Observation, point: tuple[int, int]) -> bool:
            return any(abs(x - point[0]) <= 3 and abs(y - point[1]) <= 3
                       for (x, y), _ in picker.badges(seen))

        def badges(observation: Observation) -> list[tuple[int, int]]:
            """The minus signs of ``held``'s stacks; when none is surely one, those most like it. What a
            click takes out is checked on the slots."""
            found = [(minus, picker.badged_icon(observation, stack, accepts)) for minus, stack in picker.badges(observation)]
            like = [(minus, guess) for minus, guess in found if guess.name == held]
            return [minus for minus, guess in like if guess.sure] or [minus for minus, _ in like]

        def take(observation: Observation, placed: int) -> bool | None:
            """Click the badges of ``held``'s stacks on ``observation``. True: done, False: the page holds
            no more of the slot's units, None: a click went stale, or the list moved under it."""
            mine = badges(observation)
            if pending and len(mine) > 1 and not joint:
                # A stack's minus can affect either slot. Only return them together
                # when both are about to be filled, never a kept or unmanaged slot.
                centers = self._slot_centers(observation)
                for other in others:
                    icon = picker.slot_icon(observation, other, accepts)
                    if not icon.sure or icon.name != held:
                        continue
                    if other not in centers or centers.index(other) not in pending:
                        continue
                    joint.append(other)
                    protected.remove(other)
                placed = remaining(observation, placed)
            for minus in mine:
                if (top := self._top(observation)) is not None:
                    self._badge_pages[held, tab] = top
                # Once a pile is empty its minus becomes a click on the ingredient.
                # The slot total can still be positive because of a different pile.
                limit = min(placed, MAX_BATCH * (1 + len(joint)))
                if len(mine) > 1:
                    limit = min(limit, picker.badge_count(observation, minus) or limit)
                for _ in range(limit):
                    self._check_stop()
                    if not visible(observation, minus):
                        picker.uncover_badge(observation)
                        self._stove.wait(0.1)
                        observation, active = self._read_placed(center)
                        if remaining(observation, active) != placed:
                            return None  # re-evaluate a delayed change on the new frame
                        if not visible(observation, minus):
                            if any(not any(abs(x - a) <= 3 and abs(y - b) <= 3 for a, b in mine)
                                   for x, y in badges(observation)):
                                return None  # it is still there, a little further on: the list was gliding
                            break
                    before = placed
                    others_before = [self._units(observation, other) for other in protected]
                    if picker.click(observation, minus).stale:  # decided on the latest picture
                        return None
                    observation, now = self._read_placed(center)
                    placed = remaining(observation, now)
                    if any(old is not None and new is not None and new < old for old, new in
                           zip(others_before, (self._units(observation, other) for other in protected))):
                        raise DetectionFailed(f"「{held}」也放在别的槽位里，减少的是别的槽位")
                    if placed == 0 or (placed < before and changed(observation)):
                        return True
                    if placed < before:
                        continue
                    break  # this stack holds none of the active slot's units
            return False

        hint = self._badge_pages.get((held, tab), self._first_pages.get((held, tab)))
        self._walk_picker(visit, tab, hint, current_first=True)
        seen, placed = self._read_placed(center)
        return (None, None) if remaining(seen, placed) == 0 else (f"没能把「{held}」从槽位里拿出来", following)

    def _undo_unit(self, seen: Observation, center: tuple[int, int], point: tuple[int, int], before: int) -> None:
        """Remove just the unit placed in the active slot, never a neighbouring stack."""
        self._check_stop()
        # The quantity bar stops at one. The red badge on the same stack can also
        # take out the last unit, including a probe on a stack shared by two slots.
        minus = next((button for button, (x, y) in self._picker.badges(seen)
                      if abs(x - point[0]) <= 10 and abs(y - point[1]) <= 10), None)
        if minus is None and before:
            bar = self._picker.popup(seen)
            if bar and bar.count is not None and bar.count > 1:
                minus = bar.minus
        if minus is None:
            raise DetectionFailed("没找到刚放入的食材的减号")
        others = {slot: self._units(seen, slot) for slot in self._slot_centers(seen)
                  if abs(slot[1] - center[1]) > 10}
        command = self._picker.click(seen, minus)
        if command.stale or command.not_sent:
            raise DetectionFailed("没能撤回刚放入的食材")
        fresh, after = self._read_placed(center)
        if after != before:
            raise DetectionFailed("撤回食材后未能确认槽位数量")
        if any(count is not None and self._units(fresh, slot) != count for slot, count in others.items()):
            raise DetectionFailed("撤回食材后未能确认其他槽位数量")
        # The other slot may still own this stack. Leave its badge visible for the fill.
        self._picker.uncover_badge(fresh)

    def _fill(self, center: tuple[int, int], choice: SlotChoice, count: int, stacks: Sequence[Stack],
              room: dict[int | None, int], tab: int = 0, *, back: int = 0
              ) -> tuple[int, list[tuple[Stack, int, int]], int | None]:
        """Click the stacks in order, each looked for from the page the survey saw it on, and ``+``
        until the slot holds ``count``, taking no more from a stack than its pool (star level) has
        ``room`` for; ``room`` is brought down by what goes in. Returns the units in the slot and,
        for each stack that gave some, the units it gave and the most it could give. The last
        value is the count of a stack seen alongside an already selected one."""
        picker = self._picker
        separate = None
        used: list[tuple[Stack, int, int]] = []
        _, placed = self._read_placed(center)
        for stack in stacks:
            if placed is None or placed >= count:
                break
            level = choice.reserve.pool(stack[0])
            could = min((stack[2] or 0) + back, room.get(level, 0))
            if could <= 0:
                continue
            limit = min(count, placed + could)
            covered = False
            distinct_count = None

            tried: set[tuple[int, int]] = set()

            def find(observation: Observation, stack: Stack = stack) -> tuple[int, int] | None:
                nonlocal covered, distinct_count
                covered = False
                distinct_count = None
                cells = [cell for cell in picker.cells(observation, {choice.name}, choice.candidates, counts=True)
                         if cell.name == choice.name and cell.rank == stack[1]]
                same = [cell for cell in cells if cell.stars == stack[0] and cell.count != 0]
                if not same and choice.require_stars and stack[0]:
                    # A survey may know a level's total but not how the game split it.
                    # Counts only rank candidates. Check each covered stack on its detail card.
                    same = self._badged(observation, [cell for cell in cells
                                                      if not cell.stars and cell.count != 0 and cell.center not in tried])
                    covered = True
                if not same:
                    return None
                # Only a visible badge on a different ring proves an independent refill.
                badged = self._badged(observation, cells) if len(cells) > 1 else []
                target = min(same, key=lambda cell: (cell in badged, cell.count != stack[2], -(cell.count or 0)))
                if badged and target not in badged:
                    distinct_count = target.count
                return target.center

            def visit(observation: Observation, limit: int = limit) -> bool:
                tried.clear()
                target = find(observation)
                while target is not None:
                    self._check_stop()
                    _, held = self._read_placed(center)
                    if held is None or held >= limit:
                        return True
                    before = held
                    # Do not run the whole list detector twice on one image. A stale
                    # click still locates the stack afresh on its replacement.
                    _, point = picker.click_found(observation, lambda seen: target if seen is observation else find(seen),
                                                  delay=0.35)
                    if point is None:
                        return False  # gone from this picture: look on
                    fresh, held = self._read_placed(center)
                    bar = picker.popup(fresh)
                    if choice.require_stars and covered:
                        if held == before:
                            # The other slot may already have taken the entire stack.
                            fresh = picker.settled(self._stove.observe())
                            held = self._units(fresh, center)
                            bar = picker.popup(fresh)
                        if held == before:
                            failure = f"「{choice.name}」这一堆没有放入槽位"
                        elif held == before + 1:
                            try:
                                if not picker.check_ingredient(fresh, choice.name, stack[0], choice.candidates):
                                    raise DetectionFailed(f"未能从详情确认「{choice.name}」的星级")
                            except DetectionFailed as error:
                                self._undo_unit(fresh, center, point, before)
                                failure = f"{error}，已撤回刚放入的 1 个食材"
                            else:
                                failure = ""
                        else:
                            raise DetectionFailed(f"未能确认刚放入 1 个「{choice.name}」")
                        if failure:
                            tried.add(point)
                            observation = picker.settled(self._stove.observe())
                            target = find(observation)
                            if self._units(observation, center) != before:
                                raise DetectionFailed("查看食材详情后，槽位数量与预期不符")
                            if target is None or len(tried) >= MAX_BATCH:
                                if held == before:
                                    return True  # this stack has no free unit
                                raise DetectionFailed(failure)
                            continue
                    # "+" in runs: as many as the slot still needs, read once after each run; a run
                    # that fell short is made up by the next (at most ``PLUS_RUNS``).
                    runs = looks = 0
                    while runs < PLUS_RUNS and looks <= PLUS_STALE_LOOKS:
                        if held is None or held >= limit or bar is None:
                            break
                        if runs:
                            self._stove.log(f"选料连点「+」后槽位里是 {held} 个，要 {limit} 个，补点第 {runs + 1} 轮。")
                        step = held
                        stale = picker.press(fresh, bar.plus, limit - held).stale  # decided on the latest picture
                        fresh, held = self._read_placed(center)
                        if stale:
                            looks += 1
                            bar = picker.popup(fresh)  # nothing went out: aim again on the new picture, or stop
                            continue
                        runs += 1
                        if held == step:
                            break  # this stack has no more
                    return True
                return False

            hint = self._stack_pages.get((choice.name, tab, stack[0], stack[1]))
            if not self._walk_picker(visit, tab, hint, current_first=True):
                self._stove.log(f"选料时列表里没再找到盘点时看到的「{choice.name}」{stack[0]}★ 那一格"
                                f"（{stack[2]} 个），换下一格。")
                picker.diagnostic(f"指定食材：没再找到「{choice.name}」{stack[0]}★", self._stove.observe(),
                                  {"want": choice.name, "stack": list(stack), "stacks": [list(s) for s in stacks]})
            _, after = self._read_placed(center)
            if after is not None and after > placed:
                room[level] = room.get(level, 0) - (after - placed)
                used.append((stack, after - placed, could))
                if distinct_count is not None and after - placed >= distinct_count:
                    # This stack can finish a smaller batch. Don't probe it again
                    # under its new badge while the other slot is still occupied.
                    return after, used, distinct_count
                separate = distinct_count
            placed = after
        if placed is None:
            raise DetectionFailed("读不到槽位里的数量")
        return placed, used, separate


def _reserve_text(reserve: Reserve, stock: Stock) -> str:
    """The reserve against the stock, for a stop reason: per star level, e.g. ``只用 1★：1★ 共
    207 个、留 300 个、可用 0 个``; the old format as every level together."""
    if not reserve.by_star:
        return f"共 {stock.total} 个，要保留 {reserve.total} 个"
    levels = "；".join(pool.describe() for pool in stock.pools)
    if reserve.stars is not None:
        return "只用 " + "、".join(f"{stars}★" for stars in reserve.stars) + f"：{levels}"
    return levels


def _reserve_unread(name: str, reserve: Reserve, stock: Stock) -> str:
    """Why a reserve cannot be checked: a count it needs did not read."""
    if not reserve.by_star:
        return f"读不清「{name}」每一格的库存数量，无法核对要保留的 {reserve.total} 个"
    pool = next(pool for pool in stock.pools if pool.total is None and pool.keep > 0)
    level = f"{pool.stars}★ " if pool.stars else ""
    return f"读不清「{name}」{level}每一格的库存数量，无法核对{'这一级' if level else ''}要保留的 {pool.keep} 个"
