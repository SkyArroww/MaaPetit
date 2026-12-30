"""L3 macros for free cooking (自由烹饪): put one portion of a dish's ingredients into the tray
and cook it once, so that the game learns the dish (探索; 解锁 is what the cooking level does),
or, for a dish it knows already, to make one more (``cook``, a 什锦 dish in 自动做菜).

What the stable 菜谱探索 does in free cooking (``recipe_explore._ExploreSession.explore_one``
with ``free_target``, a58ae498), on the L2 free-cooking vision, with these choices:

* Each slot takes the cheapest stack in stock: the lowest quality, then the fewest stars,
  within the quality range and the star limit (an ingredient's reserve may set its own). A
  set that another dish would claim first (``FreeDish.rivals``, as
  ``recipe_inventory.alternative_recipes`` works it out) is not used.
* An ingredient with a reserve gives only what it holds beyond it, star level by star level.
* The stock comes from the inventory record when the caller has a complete one (``stock``);
  otherwise, or when a unit it planned is not in the list, it is read once from the screen,
  before anything goes into the tray, under the ingredients' own tabs (or 全部 when they span
  many).
* Every unit is checked as it lands: the tray grows by one, at the stack's quality, and shows
  the ingredient (or the clicked stack now carries its badge). Before 开始烹饪, on two frames:
  the tray holds the planned units, each with its ``−``, the strip names the dish's tool, and
  the button is the plain one (the high-quality one only when allowed).
* Done needs positive evidence: 探索成功 with the dish's title, or the 第一次做出了<dish> line.
  Back on a cooking screen without either, the cook is reported as unclear, never as unlocked.
  A dish the game knows shows neither: ``cook`` takes the dish's picture on 获得物品 instead
  (the likely dishes first, every dish when that does not settle it), taps through the
  proficiency page before it as the stove does, and reports a picture of another dish, or one
  it cannot tell, as unclear.
* The high-quality modal is handled as at the stove: confirmed when allowed, at most twice and
  0.5 s apart, while what is left of a confirmed one fades out it is waited for, and it is
  cancelled otherwise. A cook counts as started on a result page, the cutscene's skip badge, an
  emptied tray, or the button gone for a while: the modal's scrim hides it for a frame first.

A macro cooks at most once and never retries a cook whose outcome it did not see.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations
from typing import Literal

from arrowpetit.agent.cooking_vision import CookStartButton
from arrowpetit.agent.next.l2 import DetectionFailed, FreeCookingVision, Observation
from arrowpetit.agent.next.l2.cooking_free import APPLIANCES, Sent
from arrowpetit.agent.next.l2.cooking_ingredients import INVENTORY_TABS
from arrowpetit.agent.next.l2.cooking_inventory import STALE_LOOKS
from arrowpetit.agent.task_control import TaskStopped

from .cooking import MacroFailed
from .cooking_budget import KEEP_ALL, NO_RESERVE, Reserve

SLOT_LIMIT = 4  # the tray takes four units, in free cooking as on a dish's 探索菜肴 page
NOT_IN_LIST = "食材列表里没找到"
HQ_CONFIRM_MAX_ATTEMPTS = 2  # as at the stove (``cooking_stove``)
REWARD_SURE = 0.85  # a dish's own picture on 获得物品 scores about 0.98, another dish's at most about 0.6
REWARD_MARGIN = 0.13
SHOWCASE_TAPS = 8  # taps through the pages between the cutscene and 获得物品, at most, per cook
CLAIMED = "能凑出的食材组合也可能做成别的菜"
MAX_PAGES = 40
PLAN_TRIES = 256
QUALITY_NAMES = ("白色", "蓝色", "紫色", "金色")


@dataclass(frozen=True, order=True)
class Stack:
    """One ingredient at one quality (background rank) and star level; sorts cheapest first."""

    rank: int
    stars: int
    name: str

    def describe(self) -> str:
        stars = f" {self.stars}★" if self.stars else ""
        return f"{self.name}（{QUALITY_NAMES[self.rank]}{stars}）"


@dataclass(frozen=True)
class FreeSlot:
    """One slot of the dish: the ingredients it accepts and the background ranks allowed."""

    label: str
    candidates: tuple[str, ...]
    ranks: tuple[int, ...]


@dataclass(frozen=True)
class Rival:
    """Another dish of the same tool and slot count that would claim some sets first."""

    name: str
    slots: tuple[tuple[frozenset[str], tuple[int, ...]], ...]

    def claims(self, units: Sequence[Stack]) -> bool:
        return len(units) == len(self.slots) and any(
            all(unit.name in group and unit.rank in ranks for unit, (group, ranks) in zip(order, self.slots))
            for order in permutations(units))


@dataclass(frozen=True)
class FreeDish:
    name: str
    appliance: str  # pot, oven or juicer
    slots: tuple[FreeSlot, ...]
    tabs: tuple[tuple[str, int], ...] = ()  # the list tab (``INVENTORY_TABS`` index) of each ingredient
    rivals: tuple[Rival, ...] = ()
    reserves: tuple[tuple[str, Reserve], ...] = ()  # by ingredient: what stays after the cook, and its star range

    def tab(self, name: str) -> int:
        return next((tab for known, tab in self.tabs if known == name), 0)

    def reserve(self, name: str) -> Reserve:
        return next((reserve for known, reserve in self.reserves if known == name), NO_RESERVE)

    def pool(self, stack: Stack) -> tuple[str, int | None]:
        """The units ``stack`` counts with under its ingredient's reserve: its star level, or every
        level of the ingredient together."""
        return stack.name, self.reserve(stack.name).pool(stack.stars)

    def kept(self, pool: tuple[str, int | None]) -> int:
        """Units of ``pool`` to leave."""
        name, stars = pool
        reserve = self.reserve(name)
        return reserve.total if stars is None else reserve.kept(stars)


@dataclass(frozen=True)
class FreeCookResult:
    """``unlocked``: a result page named the dish. ``cooked`` (``cook`` only): 获得物品 showed the
    dish's picture. ``skipped``: nothing was cooked and the tray is empty again; ``short`` when the
    ingredients in range cannot fill it. ``unclear``: one cook went through, but nothing showed
    which dish it made."""

    outcome: Literal["unlocked", "cooked", "skipped", "unclear"]
    reason: str = ""
    used: tuple[Stack, ...] = ()
    made: str = ""  # the dish a result page named instead
    short: bool = False


@dataclass(frozen=True)
class FreeTimings:
    settle: float = 0.35  # after a click into the tray
    poll: float = 0.2
    double_check: float = 0.14
    start_wait: float = 4.5  # for the cook to start after 开始烹饪
    retry_after: float = 1.8  # one more click when the screen did not react
    back_confirm: float = 0.6  # back on the cooking screen this long with no page over it
    reward_grace: float = 2.0  # back on the cooking screen, a last look for 获得物品
    result_timeout: float = 30.0
    page_gap: float = 1.0  # between two taps on the same page
    escape_gap: float = 0.6
    other_frames: int = 8  # frames naming another dish before that is believed (a title can still be typing)
    hq_confirm_retry: float = 0.5  # after confirming the high-quality modal: it may still be fading out
    away_confirm: float = 0.6  # the button gone this long (no modal) before the cook counts as started
    unknown_page: float = 4.0  # away this long on the 探索菜肴 page with no page read: a failed explore
    reward_looks: int = 6  # frames of 获得物品 to read the dish's picture on before every dish is tried
    showcase_after: float = 1.2  # away this long, past the cutscene, before tapping through a page


def plan_units(dish: FreeDish, stock: Mapping[Stack, int]) -> tuple[list[Stack] | None, str]:
    """The cheapest unit for every slot, constrained slots first, with no rival claiming the set.
    An ingredient with a reserve gives only what the stock read holds beyond it, star level by
    star level (every level together for the old format; the stock read is within range, so
    this errs on the side of keeping more). Returns the units in slot order, or None and why not."""
    totals: dict[tuple[str, int | None], int] = {}
    for stack, count in stock.items():
        pool = dish.pool(stack)
        totals[pool] = totals.get(pool, 0) + max(0, count)
    spare = {pool: 0 if dish.kept(pool) == KEEP_ALL else total - dish.kept(pool) for pool, total in totals.items()}
    # A legacy per-ingredient total may also have a per-star all-fish reserve.
    combined = {name: sum(n for (key, _), n in totals.items() if key == name) - reserve.total
                for name, reserve in dish.reserves if reserve.total and reserve.by_star}
    options = [sorted(stack for stack, count in stock.items()
                      if count > 0 and stack.name in slot.candidates and stack.rank in slot.ranks
                      and spare.get(dish.pool(stack), 0) > 0)
               for slot in dish.slots]
    for index, (slot, choices) in enumerate(zip(dish.slots, options)):
        if not choices:
            kept = any(not dish.reserve(name).empty for name in slot.candidates)
            return None, (f"第 {index + 1} 格（{slot.label}）在品质和星级范围内没有可用的食材"
                          + ("（已扣掉保留数量）" if kept else ""))
    order = sorted(range(len(options)), key=lambda index: len(options[index]))

    def search(rivals: Sequence[Rival]) -> list[Stack] | None:
        remaining = dict(stock)
        left = dict(spare)
        overall = dict(combined)
        chosen: list[Stack | None] = [None] * len(options)
        tries = [0]

        def fill(position: int) -> bool:
            if position == len(order):
                tries[0] += 1
                units = [unit for unit in chosen if unit is not None]
                return not any(rival.claims(units) for rival in rivals)
            if tries[0] >= PLAN_TRIES:
                return False
            index = order[position]
            for stack in options[index]:
                pool = dish.pool(stack)
                if overall.get(stack.name, 1) <= 0:
                    continue
                if remaining.get(stack, 0) <= 0 or left.get(pool, 0) <= 0:
                    continue
                chosen[index] = stack
                remaining[stack] -= 1
                left[pool] -= 1
                if stack.name in overall:
                    overall[stack.name] -= 1
                if fill(position + 1):
                    return True
                if stack.name in overall:
                    overall[stack.name] += 1
                remaining[stack] += 1
                left[pool] += 1
            return False

        return [unit for unit in chosen if unit is not None] if fill(0) else None

    units = search(dish.rivals)
    if units is not None:
        return units, ""
    cheapest = search(())
    if cheapest is None:
        return None, "库存不够每格各放一份"
    names = [rival.name for rival in dish.rivals if rival.claims(cheapest)][:3]
    return None, (f"{CLAIMED}（{'、'.join(names)}），没有选料；"
                  "可以在菜谱列表里选中它，点「探索菜肴」手动探索")


class FreeCookMacros:
    """L3 for the free-cooking screen. Holds only the L2 ``FreeCookingVision``."""

    def __init__(self, vision: FreeCookingVision, timings: FreeTimings = FreeTimings()):
        self._vision = vision
        self.t = timings
        self._page = "free"  # "explore" while cooking on a dish's 探索菜肴 page

    # ── passthroughs for the layer above ────────────────────────────────
    @property
    def stopped(self) -> bool:
        return self._vision.stopped

    @property
    def knows_dishes(self) -> bool:
        """The dish pictures ``cook`` tells the dish by are there."""
        return self._vision.knows_dishes

    def log(self, text: str) -> None:
        self._vision.log(text)

    def _check_stop(self) -> None:
        if self._vision.stopped:
            raise TaskStopped("任务已停止")

    # ── macros ──────────────────────────────────────────────────────────
    def enter(self) -> None:
        """From the recipe list or free cooking, end in free cooking."""
        vision = self._vision
        for _ in range(3):
            observation = vision.observe()
            mode = vision.mode(observation)
            if mode == "free":
                return
            if mode == "catalog":
                self._check_stop()
                vision.toggle_mode(observation)
                for _ in range(6):
                    vision.wait(0.4)
                    if vision.mode(vision.observe()) == "free":
                        return
                continue
            vision.wait(0.6)
        raise MacroFailed("没有进入自由烹饪。请在灶台打开菜谱列表或自由烹饪后再运行。")

    def open_explore(self) -> bool:
        """From the recipe list with a dish selected that shows 探索菜肴, click it and end on its
        探索菜肴 page. False when the button is not there or the page did not open."""
        vision = self._vision
        for _ in range(3):
            self._check_stop()
            observation = vision.observe()
            if vision.mode(observation) == "explore":
                return True
            point = vision.explore_point(observation)
            if point is None:
                return False
            if vision.click(observation, point, delay=0.6).stale:
                continue  # nothing went out: look again
            for _ in range(8):
                vision.wait(0.3)
                if vision.mode(vision.observe()) == "explore":
                    return True
        return False

    def explore(self, dish: FreeDish, *, max_stars: int = 3, allow_hq: bool = False,
                stock: Mapping[Stack, int] | None = None) -> FreeCookResult:
        """``unlock`` on the dish's 探索菜肴 page (``open_explore``) instead of free cooking: the
        page takes every slot, four too, and its list sits lower. Its tray, tool strip, 开始烹饪
        and result pages are free cooking's; a page none of those match is taken as a failed
        explore (its words change), closed with a click, and reported."""
        self._page = "explore"
        self._vision.use_page("explore")
        try:
            return self.unlock(dish, max_stars=max_stars, allow_hq=allow_hq, stock=stock)
        finally:
            self._page = "free"
            self._vision.use_page("free")

    def clear_tray(self) -> bool:
        """Take every unit out of the tray from the bottom up (``recipe_explore.clear_ingredients``),
        each removal seen on two frames. True once the tray is seen empty.

        A "−" not sent is sent again. One sent, or uncertain, is sent again only after the tray
        was looked at and has not changed: an extra removal is no harm while emptying it."""
        vision = self._vision
        observation = vision.observe()
        units = vision.tray(observation)
        if units:
            vision.log(f"正在取下托盘里的 {len(units)} 份食材。")
        for _ in range(SLOT_LIMIT + 3):
            if not units:
                return True
            self._check_stop()
            if vision.warning(observation) is not None:
                return False
            point = units[-1].remove
            if point is None:
                return False
            command = vision.click(observation, point, delay=0.3)
            if command.stale:
                # Nothing went out and the picture is out of date: aim from a new one.
                observation = vision.observe()
                units = vision.tray(observation)
                continue
            if command.state is Sent.NOT_SENT:
                continue  # nothing went out: the same "−" again
            for _ in range(5):
                self._check_stop()
                observation = vision.observe()
                remaining = vision.tray(observation)
                if len(remaining) < len(units):
                    vision.wait(0.15)
                    observation = vision.observe()
                    remaining = vision.tray(observation)
                    if len(remaining) < len(units):
                        units = remaining
                        break
                vision.wait(0.15)
            else:
                # Looked at for a while and unchanged: that "−" did nothing. Read the tray again.
                units = remaining
        return not units

    def cook(self, dish: FreeDish, *, max_stars: int = 3, allow_hq: bool = False,
             stock: Mapping[Stack, int] | None = None) -> FreeCookResult:
        """``unlock`` for a dish the game knows: the same choice of units and checks, and done when
        获得物品 shows the dish's picture (``cooked``), or a page names it (``unlocked``: the game
        did not know it after all)."""
        return self._once(dish, max_stars=max_stars, allow_hq=allow_hq, stock=stock, known=True)

    def unlock(self, dish: FreeDish, *, max_stars: int = 3, allow_hq: bool = False,
               stock: Mapping[Stack, int] | None = None) -> FreeCookResult:
        """Cook ``dish`` once to explore it: done only when a result page names it (``_once``)."""
        return self._once(dish, max_stars=max_stars, allow_hq=allow_hq, stock=stock, known=False)

    def _once(self, dish: FreeDish, *, max_stars: int, allow_hq: bool,
              stock: Mapping[Stack, int] | None, known: bool) -> FreeCookResult:
        """Cook ``dish`` once in free cooking with the cheapest ingredients in range.

        ``stock``: the inventory record's units within range, when it is complete. The units are
        planned from it, with no walk through the list first; a planned unit the list does not
        have sends the tray back empty, and the screen is read and planned again once.

        Preconditions: at the stove in free cooking; the dish takes one to four units. Raises
        ``MacroFailed`` when the screen is not free cooking or the tray cannot be emptied or the
        tool switched, and after a cook whose pages never settled. ``allow_hq`` lets the
        high-quality modal be confirmed when a purple or gold unit is in the tray."""
        vision = self._vision
        if not vision.can_pick:
            return FreeCookResult("skipped", "缺少食材图标，无法自动选料")
        if not 1 <= len(dish.slots) <= SLOT_LIMIT:
            return FreeCookResult("skipped", f"托盘最多放 {SLOT_LIMIT} 份食材，这道菜要 {len(dish.slots)} 格")
        observation = vision.observe()
        if vision.mode(observation) != self._page:
            raise MacroFailed("不在「探索菜肴」页面，没有选料。" if self._page == "explore" else "不在自由烹饪界面，没有选料。")
        warning = vision.warning(observation, structural=True)
        if warning is not None:
            vision.dismiss_warning(observation, warning)
        self._check_stop()
        if not self.clear_tray():
            raise MacroFailed("没能确认自由烹饪的托盘已清空，没有选料。")
        units = plan_units(dish, stock)[0] if stock is not None else None
        from_record = units is not None
        if units is None:
            units, why, short = self._plan_from_screen(dish, max_stars)
            if units is None:
                return FreeCookResult("skipped", why, short=short)
        if not vision.select_appliance(dish.appliance):
            self._check_stop()
            raise MacroFailed(f"没能切换到{APPLIANCES.get(dish.appliance, dish.appliance)}，请检查底部的厨具栏。")
        where = "探索菜肴" if self._page == "explore" else "自由烹饪"
        source = "（按库存记录）" if from_record else ""
        vision.log(f"{where}「{dish.name}」选用{source}：" + "、".join(unit.describe() for unit in units))
        ready, problem = self._fill(dish, units, allow_hq)
        if ready is None and from_record and problem.startswith(NOT_IN_LIST):
            # The record is behind the bag: read the list on the screen once and plan again.
            vision.log(f"{problem}，库存记录可能过时了，改为读屏幕上的食材重新选料。")
            if not self.clear_tray():
                raise MacroFailed(f"{problem}；托盘没能清空，已停下。")
            units, why, short = self._plan_from_screen(dish, max_stars)
            if units is None:
                return FreeCookResult("skipped", why, short=short)
            vision.log(f"{where}「{dish.name}」改为选用：" + "、".join(unit.describe() for unit in units))
            ready, problem = self._fill(dish, units, allow_hq)
        if ready is None:
            return self._back_out(problem or "没能确认制作条件", units)
        result = self._cook(dish, units, ready, allow_hq, known)
        if result.outcome == "skipped":
            return self._back_out(result.reason, units)
        return result

    # ── steps ───────────────────────────────────────────────────────────
    def _plan_from_screen(self, dish: FreeDish, max_stars: int) -> tuple[list[Stack] | None, str, bool]:
        """Read the stock off the list (``_survey``) and plan the units from it. The flag: no units
        because the stock in range is short (not a list that did not read, or a set another
        dish would claim)."""
        try:
            stock, unread = self._survey(dish, max_stars)
        except DetectionFailed as error:
            return None, str(error), False
        units, why = plan_units(dish, stock)
        short = units is None and not why.startswith(CLAIMED)
        if units is None and unread:
            why += f"（有 {len(unread)} 格数量没读清，没算进去：{'、'.join(dict.fromkeys(unread))}）"
        return units, why, short

    def _fill(self, dish: FreeDish, units: Sequence[Stack],
              allow_hq: bool) -> tuple[tuple[Observation, CookStartButton] | None, str]:
        """Put ``units`` in the tray, one per slot, and check it before 开始烹饪."""
        try:
            for index, (slot, unit) in enumerate(zip(dish.slots, units)):
                problem = self._place(dish, slot, unit, index)
                if problem:
                    return None, problem
            return self._ready(dish, units, allow_hq)
        except DetectionFailed as error:
            return None, str(error)

    def _back_out(self, problem: str, units: Sequence[Stack]) -> FreeCookResult:
        """Nothing was cooked: empty the tray again and report why."""
        self._vision.diagnostic(f"自由烹饪选料：{problem}", self._vision.observe(),
                                {"units": [unit.describe() for unit in units]})
        if not self.clear_tray():
            raise MacroFailed(f"{problem}；托盘没能清空，已停下。")
        return FreeCookResult("skipped", problem, tuple(units))

    def _walk(self, tab: int, visit: Callable[[Observation], bool]) -> bool:
        """Open list tab ``tab``, go to its top and call ``visit`` on each page until it returns
        True (True) or the list ends (False)."""
        vision = self._vision
        self._check_stop()
        if not vision.show_tab(tab):
            raise DetectionFailed(f"食材列表没能切换到「{INVENTORY_TABS[tab][0]}」")
        observation = vision.observe()
        for _ in range(MAX_PAGES):
            upper = vision.scroll(observation, upward=True)
            if upper is None or upper is observation:
                break
            observation = upper
        for _ in range(MAX_PAGES):
            self._check_stop()
            if visit(observation):
                return True
            following = vision.scroll(vision.observe())
            if following is None:
                return False
            observation = following
        raise DetectionFailed("食材列表翻页超过上限，没有查完。")

    def _survey(self, dish: FreeDish, max_stars: int) -> tuple[dict[Stack, int], list[str]]:
        """Units of every acceptable stack, read once with nothing in the tray: within the quality
        range and the star range (an ingredient's reserve may set its own, else ``max_stars``).
        A stack seen on two overlapping pages counts once; two stacks alike in name, quality,
        stars and count count once too (an undercount is safe). Also returns the names whose
        count was not read."""
        vision = self._vision
        wanted = {name for slot in dish.slots for name in slot.candidates}
        ranks = {rank for slot in dish.slots for rank in slot.ranks}
        names = tuple(sorted(wanted))
        tabs = sorted({dish.tab(name) for name in wanted})
        if 0 in tabs or len(tabs) > 3:
            tabs = [0]
        seen: set[tuple[Stack, int]] = set()
        unread: list[str] = []

        def visit(observation: Observation) -> bool:
            for cell in vision.cells(observation, wanted, names):
                if (cell.name is None or cell.rank not in ranks
                        or not dish.reserve(cell.name).allows(cell.stars, max_stars)):
                    continue
                if cell.count is None:
                    unread.append(cell.name)
                elif cell.count > 0:
                    seen.add((Stack(cell.rank, cell.stars, cell.name), cell.count))
            return False

        for tab in tabs:
            self._walk(tab, visit)
        stock: dict[Stack, int] = {}
        for stack, count in seen:
            stock[stack] = stock.get(stack, 0) + count
        return stock, unread

    def _place(self, dish: FreeDish, slot: FreeSlot, unit: Stack, before: int) -> str:
        """Click one stack of ``unit`` and see the tray grow by it. Returns a problem or ""."""
        vision, t = self._vision, self.t
        clicked: list[tuple[int, int]] = []

        def locate(observation: Observation) -> tuple[int, int] | None:
            cells = [cell for cell in vision.cells(observation, {unit.name}, slot.candidates, counts=False)
                     if cell.name == unit.name and cell.rank == unit.rank and cell.stars == unit.stars]
            if not cells:
                return None
            badged = vision.badged(observation)
            cells.sort(key=lambda cell: any(_near(cell.center, stack) for stack in badged))
            return cells[0].center

        def visit(observation: Observation) -> bool:
            if locate(observation) is None:
                return False
            self._check_stop()
            _, point = vision.click_found(observation, locate, delay=t.settle)  # aimed again when stale
            if point is not None:
                clicked.append(point)
            return True

        tab = dish.tab(unit.name)
        if not self._walk(tab, visit) and not (tab != 0 and self._walk(0, visit)):
            return f"{NOT_IN_LIST}{unit.describe()}"
        for attempt in range(5):
            if attempt:
                vision.wait(t.poll)
            self._check_stop()
            observation = vision.observe()
            tray = vision.tray(observation)
            if len(tray) > before + 1:
                return "托盘里多出了不止一份"
            if len(tray) < before + 1:
                continue
            last = tray[-1]
            if last.rank is None:
                continue  # still fading in
            if last.rank != unit.rank:
                return f"放进托盘的{unit.name}品质不对（{last.rarity}）"
            icon = vision.tray_item(observation, last.center, slot.candidates)
            if icon.sure and icon.name != unit.name:
                return f"托盘第 {before + 1} 格认成了「{icon.name}」，不是{unit.name}"
            if icon.sure or (clicked and any(_near(clicked[0], stack) for stack in vision.badged(observation))):
                return ""
        return f"点了{unit.describe()}后，没能确认托盘里多了这一份"

    def _ready(self, dish: FreeDish, units: Sequence[Stack],
               allow_hq: bool) -> tuple[tuple[Observation, CookStartButton] | None, str]:
        """Check everything on two frames before 开始烹饪. Returns the last frame and its button,
        to click from, or None and why."""
        vision = self._vision
        ready: tuple[Observation, CookStartButton] | None = None
        for frame in range(2):
            if frame:
                vision.wait(self.t.double_check)
            self._check_stop()
            observation = vision.observe()
            if vision.warning(observation) is not None:
                return None, "出现了高品质食材确认框"
            tray = vision.tray(observation)
            if len(tray) != len(units):
                return None, f"托盘应有 {len(units)} 份，识别到 {len(tray)} 份"
            if sorted(unit.rank for unit in tray if unit.rank is not None) != sorted(unit.rank for unit in units):
                return None, "托盘里食材的品质和选的不一致"
            if any(unit.remove is None for unit in tray):
                return None, "托盘里有一份没看到「−」"
            if vision.appliance(observation) != dish.appliance:
                return None, f"底部厨具不是{APPLIANCES.get(dish.appliance, dish.appliance)}"
            button = vision.button(observation)
            if button is None or not button.enabled:
                return None, "「开始烹饪」不可用"
            if button.kind == "start_hq" and not (allow_hq and any(unit.rank >= 2 for unit in units)):
                return None, "「开始烹饪」显示要用高品质食材，超出品质范围"
            if button.kind not in ("start", "start_hq"):
                return None, "「开始烹饪」不可用"
            ready = observation, button
        return ready, ""

    def _cook(self, dish: FreeDish, units: Sequence[Stack], ready: tuple[Observation, CookStartButton],
              allow_hq: bool, known: bool = False) -> FreeCookResult:
        """Click 开始烹饪 once and follow the pages back to a cooking screen. A click refused as
        stale (the picture went out of date after the checks) sent nothing: everything is checked
        again on new frames before clicking, at most ``STALE_LOOKS`` times. ``known``: a dish the
        game knows (``cook``), told by its picture on 获得物品."""
        vision, t = self._vision, self.t
        hq_allowed = allow_hq and any(unit.rank >= 2 for unit in units)
        for look in range(STALE_LOOKS + 1):
            self._check_stop()
            if not vision.start(*ready).stale:
                break
            again, why = self._ready(dish, units, allow_hq) if look < STALE_LOOKS else (None, "")
            if again is None:
                return FreeCookResult("skipped", why or "点「开始烹饪」前画面一再过期，没有按旧画面点击")
            ready = again
        clicked = vision.now()
        deadline = clicked + t.result_timeout
        started = verified = retried = False
        hq_confirms = 0
        next_hq_confirm = float("-inf")
        away_since: float | None = None  # the cooking screen's button not seen since
        back_since: float | None = None
        taps: dict[str, int] = {}
        tapped_away = False  # a page none of the known ones was closed with a click
        escapes = 0
        last_tap = last_escape = float("-inf")
        other, other_frames = "", 0
        likely = (dish.name, *(rival.name for rival in dish.rivals))
        reward_looks = showcase_taps = 0
        pictured = named_page = False  # 获得物品 showed the dish's picture; a page named it
        while True:
            self._check_stop()
            now = vision.now()
            if now >= deadline:
                raise MacroFailed(f"点了「开始烹饪」后等待结算超时（「{dish.name}」），已停下，没有重做。")
            observation = vision.observe()
            warning = vision.warning(observation, structural=True)
            if warning is not None:
                away_since = None
                if started:
                    vision.wait(t.poll)  # the cook went through: no modal comes after it
                    continue
                if hq_confirms and (now < next_hq_confirm or vision.warning(observation) is None):
                    vision.wait(t.poll)  # the confirmed one fading out (only its outline left)
                    continue
                if hq_allowed and hq_confirms < HQ_CONFIRM_MAX_ATTEMPTS:
                    hq_confirms += 1
                    if hq_confirms == 1:
                        vision.log("出现高品质食材确认框，品质范围允许，已确认。")
                    self._check_stop()
                    if vision.start(observation, warning).stale:
                        hq_confirms -= 1  # nothing went out: decide again on the next picture
                        continue
                    clicked = vision.now()
                    next_hq_confirm = clicked + max(0.0, t.hq_confirm_retry)
                    continue
                vision.dismiss_warning(observation, warning)
                return FreeCookResult("skipped", "高品质食材确认框没有放行（超出品质范围，或确认后没有开始烹饪）")
            page = vision.result(observation)
            if page is not None:
                started, back_since = True, None
                if known and page.kind == "reward" and not (pictured or other) and reward_looks < t.reward_looks:
                    # Read the picture before the tap that closes the page: it can still be fading in.
                    reward_looks += 1
                    last = reward_looks >= t.reward_looks  # the likely ones did not settle it
                    # A dish with no rival has no runner-up among the likely ones: try every dish.
                    guess = vision.reward_dish(observation, None if last or len(likely) < 2 else likely)
                    sure = guess.name is not None and guess.score >= REWARD_SURE and guess.margin >= REWARD_MARGIN
                    if sure and guess.name == dish.name:
                        pictured = True
                    elif sure:
                        other = guess.name or ""  # a rival made of the same set, or any dish once all are tried
                    elif not last:
                        vision.wait(t.poll)
                        continue
                named = page.names(dish.name)
                named_page = named_page or named
                if page.kind != "reward" and not named:
                    other_frames += 1
                    if other_frames < t.other_frames:
                        vision.wait(t.poll)  # the title can still be animating
                        continue
                    other = page.dish
                else:
                    other_frames = 0
                verified = verified or named or pictured
                if taps.get(page.kind, 0) < 3 and now - last_tap >= t.page_gap:
                    # Recheck first: another helper may have moved the pages on.
                    fresh = vision.observe()
                    again = vision.result(fresh)
                    if (vision.warning(fresh) is None and again is not None
                            and (again.kind, again.text) == (page.kind, page.text)):
                        self._check_stop()
                        if vision.click(fresh, again.point, delay=0.3).stale:
                            continue  # nothing went out: look again
                        taps[page.kind] = taps.get(page.kind, 0) + 1
                        last_tap = vision.now()
                        continue
                vision.wait(t.poll)
                continue
            current = vision.button(observation)
            if current is None:
                # The cutscene: Esc past it while its skip badge shows. The button alone can also be
                # hidden for a frame by the scrim of a modal about to open: not started yet.
                back_since = None
                away_since = now if away_since is None else away_since
                if (escapes < 3 and now - last_escape >= t.escape_gap and vision.skip_badge(observation)
                        and vision.skip_badge(vision.observe())):  # seen twice: Esc elsewhere could close a page
                    started = True
                    self._check_stop()
                    vision.escape()
                    escapes += 1
                    last_escape = vision.now()
                elif now - away_since >= t.away_confirm:
                    started = True
                    if (known and now - away_since >= t.showcase_after and showcase_taps < SHOWCASE_TAPS
                            and now - last_tap >= t.page_gap and not vision.skip_badge(observation)
                            and vision.mode(observation) is None):
                        # The proficiency page (or a level up) before 获得物品: any tap moves it on.
                        self._check_stop()
                        if not vision.tap_continue(observation).stale:
                            showcase_taps += 1
                            last_tap = vision.now()
                if (self._page == "explore" and started and not tapped_away and not taps
                        and now - away_since >= t.unknown_page):
                    # No result page read and no cutscene: a failed explore, whose words change.
                    self._check_stop()
                    vision.diagnostic(f"探索菜肴：没认出结算页（「{dish.name}」）", observation,
                                      {"units": [unit.describe() for unit in units]})
                    if not vision.tap_away(observation).stale:
                        tapped_away = True
                vision.wait(t.poll)
                continue
            away_since = None
            mode = vision.mode(observation)
            tray = vision.tray(observation) if mode == self._page else []
            if not started:
                if mode == self._page and not tray:
                    started = True  # the units are gone: cooked, its pages closed by someone else
                else:
                    item = vision.rejection(observation)
                    if item:
                        return FreeCookResult(
                            "skipped", f"游戏提示「{item}」无法放入{APPLIANCES.get(dish.appliance, dish.appliance)}")
                    if not retried and now - clicked >= t.retry_after and len(tray) == len(units) and current.enabled:
                        self._check_stop()
                        if vision.start(observation, current).stale:
                            continue  # nothing went out: look again before the one retry
                        retried = True
                        clicked = vision.now()
                        continue
                    if now - clicked >= t.start_wait:
                        return FreeCookResult("skipped", "点了「开始烹饪」后没有开始烹饪")
                    vision.wait(t.poll)
                    continue
            if mode in ("free", "catalog", "explore"):
                back_since = now if back_since is None else back_since
                if now - back_since < t.back_confirm:
                    pass  # a page can still open over it
                elif verified:
                    cooked = known and pictured and not named_page
                    return FreeCookResult("cooked" if cooked else "unlocked", used=tuple(units))
                elif tapped_away:
                    return FreeCookResult("unclear", "结算页没认出来，可能是探索失败（点了一下空白处关掉），"
                                                     "请核对这道菜的菜谱资料", tuple(units))
                elif "reward" in taps or other or now - back_since >= t.reward_grace:
                    reason = (f"结算显示做出了「{other}」" if other
                              else "回到了烹饪界面，但没认出获得物品里是哪道菜" if known
                              else "回到了烹饪界面，但没有看到学会这道菜的提示")
                    return FreeCookResult("unclear", reason, tuple(units), other)
            vision.wait(t.poll)


def _near(first: tuple[int, int], second: tuple[int, int], tolerance: int = 14) -> bool:
    return abs(first[0] - second[0]) <= tolerance and abs(first[1] - second[1]) <= tolerance
