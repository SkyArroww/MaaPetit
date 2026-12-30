"""自动做菜 of a dish made only in free cooking (the 什锦 dishes, category ``free``).

Such a dish is in no recipe list and has no batch bar: free cooking makes one portion a cook,
from units the task puts into the tray itself (``FreeCookMacros.cook``), the cheapest in range
as for 探索, with the plan's chosen ingredients and the reserve.

The account record decides whether to go. A dish the handbook collection does not have is
skipped, as 自动做菜 skips a listed dish not learned yet (exploring it is 自动探索's job). When
the record keeps no collection (万象收藏 never synced) it cannot tell, and the dish is cooked: what
the screen shows after each cook decides.

Each cook is checked on its own: done when 获得物品 shows the dish's picture, or when a page names
it as made for the first time (the game had not learned it; it is written into the collection).
The dish ends when its portions are done, when the stock in range is short (with 0 portions it
cooks until then), when a cook is skipped for another reason (said why), or after a cook that
made another dish or whose dish could not be seen. The last two end the plan, as an unknown
result does at the stove: nothing is cooked again on its own. What a cook used is taken off the
inventory record only when its dish was seen. Without the dish pictures no cook could be checked, so
nothing is cooked and the plan ends (``missing_templates``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from arrowpetit.agent.next.l3 import FreeCookMacros, FreeDish, Reserve, SlotChoice, Stack, Used
from arrowpetit.agent.task_control import TaskStopped

from .cooking_unlock import QUALITY_RANK, Supply, UnlockData, short_slot

NO_PICTURES = "料理图标缺失或读不出来，做完认不出是哪道菜，没有开火"
NOT_EXPLORED = "还没探索（图鉴收集里没有），自动做菜不做；先在「自动探索」里探索"
STOP_REASONS = {
    "free_cook_skipped": "这次没有做",
    "cook_other_dish": "做出了别的菜",
    "cook_unverified": "做完没认出做出的是哪道菜，请到背包核对",
}


@dataclass
class FreeCookRun:
    """``portions`` cooked; ``stop_reason`` empty when nothing was tried (``note`` says why)."""

    portions: int = 0
    stop_reason: str = ""
    note: str = ""


class FreeCooker:
    """Cooks a free-cooking dish for its portions over the free-cooking macros.

    ``collected`` says whether the record's handbook collection has a dish (None: it keeps none);
    ``supply`` whether the inventory record has a unit for a slot; ``stock`` the record's units
    for a dish, to plan from without reading the list first (None: read the screen); ``consume``
    takes used units off the inventory record and returns the names taken off; ``record`` writes
    a dish explored by its first cook into the collection."""

    def __init__(self, free: FreeCookMacros, data: UnlockData, log: Callable[[str], None], *,
                 collected: Callable[[str], bool | None] | None = None,
                 supply: Supply | None = None,
                 stock: Callable[[FreeDish, int], Mapping[Stack, int] | None] | None = None,
                 consume: Callable[[Sequence[Used], Callable[[str], None]], list[str]] | None = None,
                 record: Callable[[str, bool], None] | None = None):
        self._free = free
        self._data = data
        self._log = log
        self._collected = collected
        self._supply = supply
        self._stock = stock
        self._consume = consume
        self._record = record

    def _record_stock(self, dish: FreeDish, max_stars: int) -> Mapping[Stack, int] | None:
        try:
            return self._stock(dish, max_stars) if self._stock is not None else None
        except TaskStopped:
            raise
        except (OSError, RuntimeError, ValueError):  # the screen can still be read
            return None

    def _spend(self, used: Sequence[Stack], total: dict[str, int]) -> None:
        if not used or self._consume is None:
            return
        taken = set(self._consume([Used(stack.name, stack.rank, stack.stars, 1) for stack in used], self._log))
        for stack in used:
            if stack.name in taken:
                total[stack.name] = total.get(stack.name, 0) + 1

    def _explored(self, name: str) -> None:
        if self._record is None:
            return
        try:
            self._record(name, True)
        except TaskStopped:
            raise
        except (OSError, RuntimeError, ValueError) as error:  # a lost record must not end the plan
            self._log(f"「{name}」第一次做出来了，但写入料理记录失败（{type(error).__name__}）。")

    def run(self, name: str, portions: int, *, tab: Callable[[str], int], max_quality: str, max_stars: int,
            choices: Sequence[SlotChoice] = (), keep: Mapping[str, Reserve] | None = None,
            progress: Callable[[int], None] | None = None) -> FreeCookRun:
        """Cook ``name`` ``portions`` times in free cooking (0: until the stock in range is short)."""
        known = self._collected(name) if self._collected is not None else None
        if known is False:
            return FreeCookRun(note=NOT_EXPLORED)
        max_rank = QUALITY_RANK.get(max_quality, 1)
        dish, why = self._data.dish(name, tab, max_rank, choices, keep)
        if dish is not None:
            why = short_slot(dish, self._supply, max_stars)
        if dish is None or why:
            return FreeCookRun(note=why)
        if not self._free.knows_dishes:  # the cook could not be checked: do not spend the ingredients
            return FreeCookRun(stop_reason="missing_templates", note=NO_PICTURES)
        target = f"做 {portions} 份" if portions else "做到食材用完"
        self._log(f"「{name}」只能在自由烹饪里做，每次做一份，{target}。"
                  + ("料理记录没有图鉴收集，不知道探索过没有，以结算画面为准。" if known is None else ""))
        self._free.enter()
        run = FreeCookRun()
        total: dict[str, int] = {}
        try:
            while not portions or run.portions < portions:
                result = self._free.cook(dish, max_stars=max_stars, allow_hq=max_rank >= 2,
                                         stock=self._record_stock(dish, max_stars))
                if result.outcome in ("cooked", "unlocked"):
                    run.portions += 1
                    self._spend(result.used, total)
                    if result.outcome == "unlocked":
                        self._log(f"「{name}」是第一次做出来，记为已探索。")
                        self._explored(name)
                    if progress is not None:
                        progress(run.portions)
                    continue
                if result.outcome == "skipped":
                    if result.short and not run.portions:
                        return FreeCookRun(note=f"食材不足：{result.reason}")
                    run.stop_reason = "ingredients_exhausted" if result.short else "free_cook_skipped"
                    run.note = result.reason
                else:
                    run.stop_reason = "cook_other_dish" if result.made else "cook_unverified"
                    run.note = result.reason + "（这一份没有从库存记录里扣）"
                self._log(f"「{name}」停在第 {run.portions + 1} 份：{run.note}")
                return run
            run.stop_reason = "portions_reached"
            return run
        finally:
            if total:
                self._log("库存记录已扣掉这道菜用掉的：" + "、".join(f"{n} {units} 个" for n, units in total.items()) + "。")
