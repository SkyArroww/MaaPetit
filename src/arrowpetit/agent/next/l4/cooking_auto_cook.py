"""自动做菜: cook the selected dish, or a plan of dishes, at the stove.

Without a plan this does what the first 自动做菜 (#837, since deleted) did, on the new
layers: the same quality cap, batch maximising, round limit (#912), high-quality modal handling,
stop reasons and, as there since #910, a round counted when the menu is back. A missed skip badge
gets one Esc (#687, see ``l3.cooking_stove``). The selected dish may be limited by portions
instead of rounds; a plan entry always counts portions, 1 to 999.

Targets are portions (份): each round is set to at most 5 on the batch bar and the last
round to what is left, so 12 portions cook as 5 + 5 + 2.

Without a target and with 今日熟练度已满时停止 on, a dish is cooked to fill the day's proficiency:
5 portions, then 1 a round until the game says it is full (``fills_day``). A portion that turns
out 奇怪的料理 or a 奇迹盛宴 does not count toward the day, so 5 may not be enough.

With a plan (from the workbench's 自动做菜 tab or the task's own 菜谱清单 option), each
dish is found in the recipe list by its card picture, selected, checked (探索菜肴, 食材不足
and optionally 今日熟练度已满 are skipped, as in #352), and cooked for its portions. Both
launchers can choose the ingredient of a slot, bound the stars used for it, and keep a
reserve of an ingredient (``单独保留``) that the chosen slots leave alone. They keep their own
settings; nothing here reads the other's.

A slot may have several ingredients chosen (a list of material ids): it uses one of them at a time
and turns to the next when that runs out (``cooking_rotation``), so the portions are cooked from
what they hold together. An item of the list may be an ingredient group (``cooking_groups``).

A reserve is set per ingredient and star level, ``{material id: {"stars": [1], "keep": {"1": 4,
"3": 6}}}``: the slots chosen for it use only the star levels in ``stars`` (the task's 默认可用星级
when left out), and leave at least ``keep`` units of each level (a level left out keeps none).
A material without star levels keeps its units under ``"0"`` and has no ``stars``. A level may
give what it holds beyond its reserve; the ingredient, the sum over the levels it may use
(``l3.cooking_budget``). The old format, ``{material id: n}`` for every level together, is still
read and kept as it was.

The task options edit the plan and the reserve the way the workbench tab does and save them
as JSON text of the same list and mapping the tab sends, so both go through the same parsing.
Plain text is still read (``菜名*份数（食材，食材）``: a name in the brackets goes to the first
slot from the top not chosen yet that accepts it, ``2:食材`` puts it in the second slot, and
``自动`` leaves the next slot to the game), though the options no longer write it. What cannot
be read is left out and logged one by one. A list that is given but has no dish to cook cooks
nothing: only an empty list (none, blank, ``[]``) means the selected dish. A reserve that cannot
be read, in whole or (as text) in part, ends the task before anything is cooked, and so does a
value that is there but wrong: a negative or non-integer portion count, or a reserve for a known
ingredient that is not a whole number of 0 or more, names a star level the ingredient does not
have or has an empty star range. A count left out takes the default; an explicit 0 keeps its
meaning (cook until the ingredients run out, or only unlock).

How the task ends is decided in one place for the selected dish and a plan alike (``outcome``):
done, a dish skipped by the rules, failed, or unknown (a click whose effect cannot be known).
Failed and unknown end it as not completed; what was cooked is still reported and recorded, and
nothing is cooked again on its own after an unknown.

A plan entry can ask to explore (探索, unlock in the code) the dish first: one cook in free cooking makes a dish the
game has not learned yet known to it (``cooking_unlock``), then the entry's portions are cooked
as usual. Only the workbench's 自动探索 tab explores, and it says so (``explore: true``); in any
other run an entry marked to explore is an old 「只解锁」 one, which this version no longer runs:
with 0 portions it is left out (and said), with portions it is cooked as any other entry.

A dish made only in free cooking (a 什锦 dish) is cooked there, one portion a cook
(``cooking_free_cook``), with the same quality and star range, chosen ingredients and reserve.

A dish below 掌握 has no batch control on the cooking screen and cooks 1 at a time. The account
record's proficiency of each dish, or its unlock just now, tells the stove what to expect
(``bar_expected``); the screen decides (see ``l3.cooking_stove``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
import json
from pathlib import Path
import re
from typing import Any, NamedTuple, Protocol

from arrowpetit.agent.cooking_text import CookingText
from arrowpetit.agent.cuisine_catalog import CuisineCatalog, load_catalog
from arrowpetit.agent.ingredient_groups import IngredientGroup, IngredientGroupError
from arrowpetit.agent.next.l3.cooking_budget import DAILY_PORTIONS, KEEP_ALL, higher_keep
from arrowpetit.agent.next.l3.cooking_slots import Survey, take_off
from arrowpetit.agent.next.l3.cooking_stove import BATCH_UNSAFE_TEXT
from arrowpetit.agent.next.l3 import (
    INVENTORY_TABS,
    NO_RESERVE,
    NO_STARS,
    QUALITY_DESC,
    QUALITY_STOPS,
    STAR_LEVELS,
    CookRun,
    FreeCookMacros,
    FreeDish,
    FreeSlot,
    MacroFailed,
    RecipeCatalogMacros,
    Reserve,
    SlotChoice,
    SlotPlan,
    Stack,
    StoveMacros,
    Used,
    recipe_key,
)
from arrowpetit.agent.task_control import TaskStopped
from arrowpetit.paths import app_root

from .cooking_free_cook import STOP_REASONS as FREE_STOP_TEXT
from .cooking_free_cook import FreeCooker
from .cooking_groups import Groups, is_group, needs_stored, slot_items
from .cooking_rotation import Rotation, listed
from .cooking_unlock import FREE_ONLY, LISTED, QUALITY_RANK, UnlockData, Unlocker

STOPPED = "任务已停止"
DEFAULT_SCREENSHOT_DIR = Path("screenshots/cooking/miracle_feast")
MAX_PLAN = 30
MAX_PORTIONS = 999
QUALITY_BLOCK_LIMIT = 3  # dishes in a row stopped by the quality cap end the plan
# What each ending means for the task (``outcome``). Done: the run did what was asked or stopped
# where it is meant to (out of ingredients or of those not kept, the day's proficiency, a full backpack). Skipped: the
# rules kept a dish from being cooked (the quality range, a chosen ingredient's stock). Failed:
# the task could not do its job. Unknown: whether the last click cooked cannot be known.
DONE = ("portions_reached", "max_rounds_reached", "ingredients_exhausted", "reserve_held", "daily_proficiency_full",
        "backpack_full")
SKIPPED = ("hq_warning_modal", "blue_slot", "purple_slot", "gold_slot", "no_slots", "unknown_slot",
           "ingredient_choice_failed", "free_cook_skipped")
FAILED = ("missing_templates", "cooking_ui_not_found", "cooking_ui_closed", "quantity_not_set", "quantity_unknown",
          "batch_bar_missing", "batch_unsafe", "cook_start_no_response", "hq_confirm_no_response", "round_timeout",
          "start_stale", "cook_other_dish", "ingredient_picker_failed")
UNKNOWN = ("cook_start_unknown", "cook_unverified")
# Per-dish endings after which the plan moves on to the next dish.
DISH_DONE = ("portions_reached", "max_rounds_reached", "ingredients_exhausted", "reserve_held", "daily_proficiency_full",
             "batch_unsafe", "ingredient_choice_failed", "free_cook_skipped")
STOP_TEXT = {
    "portions_reached": "已做够份数",
    "max_rounds_reached": "已完成设定轮数",
    "ingredients_exhausted": "食材用完",
    "reserve_held": "再做可能用到设了保留数量的食材",
    "daily_proficiency_full": "今日熟练度已满",
    "backpack_full": "背包已满",
    "manual_stop": "已手动停止",
    "cooking_ui_closed": "烹饪界面已关闭",
    "cooking_ui_not_found": "没有找到烹饪界面",
    "cook_start_no_response": "点击开始烹饪后没有进入烹饪",
    "round_timeout": "等待结算超时",
    "missing_templates": "缺少识别模板",
    "quantity_not_set": "数量没能调到要做的份数",
    "quantity_unknown": "数量条上的份数读不出来",
    "batch_bar_missing": "料理记录说这道菜已到「掌握」，画面上却没有数量条",
    "batch_unsafe": BATCH_UNSAFE_TEXT,
    "cook_start_unknown": "点击开始烹饪后结果不明，请到背包核对食材",
    "start_stale": "开火前画面一直在变，没有点击",
    "ingredient_choice_failed": "指定食材没有完成",
    "ingredient_picker_failed": "食材列表操作失败",
    "blue_slot": "槽位里有蓝色食材，超出品质范围",
    "purple_slot": "槽位里有紫色食材，超出品质范围",
    "gold_slot": "槽位里有金色食材，超出品质范围",
    "no_slots": "没有识别到食材槽位",
    "unknown_slot": "食材槽位的品质没能确认",
    "hq_warning_modal": "出现高品质食材确认框，已取消",
    "hq_confirm_no_response": "确认高品质食材后没有开始烹饪",
    **FREE_STOP_TEXT,
}


def outcome(reason: str) -> str:
    """``done``, ``skipped``, ``failed`` or ``unknown`` for a stop reason (see ``DONE``); a reason
    not listed counts as failed."""
    if reason in DONE:
        return "done"
    if reason in UNKNOWN:
        return "unknown"
    if reason in SKIPPED:
        return "skipped"
    return "failed"


def completed(reasons: Sequence[str]) -> bool:
    """The task's result from how its runs ended, for the selected dish and a plan alike: True
    unless one of them failed or ended unknown."""
    return all(outcome(reason) in ("done", "skipped") for reason in reasons)


@dataclass(frozen=True)
class PlanEntry:
    recipe: str
    portions: int  # 0 = until the ingredients run out
    choices: tuple[SlotChoice, ...] = ()  # ingredients chosen for some slots
    unknown: tuple[int, ...] = ()  # slots whose chosen ingredient this build cannot name; left to the game
    unlock: bool = False  # 探索 first: cook it once in free cooking if the game has not learned it (``cooking_unlock``)
    blocked: tuple[int, ...] = ()  # slots whose chosen ingredients the limits rule out, all of them: never cooked


class SlotChoices(NamedTuple):
    """What the plan chose for a dish's slots. A slot in none of these is the game's to fill."""

    chosen: tuple[SlotChoice, ...] = ()
    unknown: tuple[int, ...] = ()  # nothing chosen that this build can name: the game fills them
    blocked: tuple[int, ...] = ()  # all chosen is ruled out by a group's star limit and the reserve together


@dataclass(frozen=True)
class Recipes:
    category: Mapping[str, str]  # id → record category
    slots: Mapping[str, Sequence[Sequence[str]]] = field(default_factory=dict)  # id → names each slot accepts
    materials: Mapping[str, str] = field(default_factory=dict)  # material id → name
    tags: Mapping[str, Sequence[str]] = field(default_factory=dict)  # material name → cooking tags
    starred: frozenset[str] = frozenset()  # names of the materials with star levels (1★ to 3★)
    quality: Mapping[str, int] = field(default_factory=dict)  # material name → quality rank (the lowest of a shared name)

    @classmethod
    def load(cls, catalog: CuisineCatalog | None = None) -> "Recipes":
        """From the game catalog (the bundled one by default). A material with star levels has a
        price for each of them."""
        catalog = catalog or load_catalog()
        materials = catalog.materials.values()
        quality: dict[str, int] = {}
        for material in materials:
            quality[material.name] = min(material.quality, quality.get(material.name, material.quality))
        return cls({name: recipe.category for name, recipe in catalog.recipes.items()},
                   {name: [slot.names or () for slot in recipe.slots] for name, recipe in catalog.recipes.items()
                    if any(slot.names is not None for slot in recipe.slots)},
                   {str(material.id): material.name for material in materials},
                   {material.name: material.cooking_tags for material in materials},
                   frozenset(material.name for material in materials if len(material.sell_prices) == len(STAR_LEVELS)),
                   quality)

    def is_fish(self, name: str) -> bool:
        return not {"any_fish", "freshwater_fish", "sea_fish"}.isdisjoint(self.tags.get(name, ()))

    def tab(self, name: str) -> int:
        """The slot list's tab (``INVENTORY_TABS`` index) an ingredient sits under; 0 (全部)
        when its tags name none."""
        tags = set(self.tags.get(name, ()))
        return next((index for index, (_, group) in enumerate(INVENTORY_TABS) if index and tags & group), 0)

    @cached_property
    def _ingredients(self) -> dict[str, str]:
        names = set(self.materials.values()) | {name for slots in self.slots.values() for slot in slots
                                                for name in slot}
        return {recipe_key(name): name for name in sorted(names)}

    def ingredient(self, text: str) -> str | None:
        """The ingredient a typed name means (Traditional glyphs and full-width forms too)."""
        name = text.strip()
        if not name:
            return None
        return name if name in self._ingredients.values() else self._ingredients.get(recipe_key(name))

    def _choice(self, index: int, name: str, accepts: tuple[str, ...], keep: Mapping[str, Reserve],
                others: tuple[str, ...] = (), caps: tuple[tuple[str, int], ...] = ()) -> SlotChoice:
        tabs = tuple((candidate, self.tab(candidate)) for candidate in accepts)
        reserve = keep.get(name, NO_RESERVE)
        cap = dict(caps).get(name)
        return SlotChoice(index, name, accepts, tabs, reserve if cap is None else reserve.capped(cap), others, caps,
                          require_stars=name in self.starred)

    def _picked(self, items: Sequence[Any], accepts: Sequence[str], groups: Groups,
                say: Callable[[str], None]) -> dict[str, int | None]:
        """The ingredients one slot's ``items`` (material ids and groups) come to, in order, with
        the most stars to use of each (None: the task's range). An ingredient named twice goes by
        the looser of the two. ``say`` takes what was left out."""
        picked: dict[str, int | None] = {}

        def add(name: str, stars: int | None) -> None:
            if name in picked and (stars is None or picked[name] is None):
                picked[name] = None
            else:
                picked[name] = stars if stars is None else max(stars, picked.get(name) or 0)

        unknown = 0
        gone: list[str] = []
        for item in dict.fromkeys(str(item) for item in items):
            if not is_group(item):
                name = self.materials.get(item)
                if name is None or name not in accepts:
                    unknown += 1
                else:
                    add(name, None)
                continue
            members = groups.members(item)
            if members is None:
                gone.append("选的食材组已经删除")
                continue
            fitting = {name: stars for name, stars in members.items() if name in accepts}
            if not fitting:
                gone.append("选的食材组里没有能放进这一格的食材")
            for name, stars in fitting.items():
                add(name, stars if name in self.starred else None)
        for why in gone:
            say(f"{why}，不用它" if picked else f"{why}，这一格按没选食材处理")
        if unknown and picked:
            say(f"选的食材有 {unknown} 种暂时认不出，只在其余 {len(picked)} 种里选")
        return picked

    def choices(self, recipe: str, materials: Any, keep: Mapping[str, Reserve] | None = None,
                notes: list[str] | None = None,
                groups: Groups | None = None) -> SlotChoices:
        """The workbench's per-slot material ids and ingredient groups (one, or a list of those the
        slot may use), as slot choices the stove can act on. ``keep`` is the reserve by ingredient
        name; what is left out is said in ``notes``."""
        reserves = keep if keep is not None else dict[str, Reserve]()
        if not isinstance(materials, list):
            return SlotChoices()
        slots = self.slots.get(recipe, [])
        chosen: list[SlotChoice] = []
        unknown: list[int] = []
        blocked: list[int] = []
        for index, material in enumerate(materials[:len(slots)]):
            items = slot_items(material)
            if not items:
                continue

            def say(text: str, index: int = index) -> None:
                if notes is not None:
                    notes.append(f"「{recipe}」第 {index + 1} 格{text}")

            accepts = tuple(dict.fromkeys(slots[index]))
            picked = self._picked(items, accepts, groups or Groups(self.materials, self.tags), say)
            if not picked:
                if not all(is_group(item) for item in items):  # what became of a group is said already
                    unknown.append(index)
                continue
            for name in [name for name, stars in picked.items() if stars is not None]:
                reserve, stars = reserves.get(name, NO_RESERVE), picked[name] or 0
                if reserve.total > 0:
                    say(f"不用「{name}」：它的保留数量是旧格式，不能再限星级，在保留数量里改一下就行")
                    del picked[name]
                elif not reserve.capped(stars).stars:
                    say(f"不用「{name}」：食材组限 {stars}★ 及以下，和保留数量里设的星级范围没有重合")
                    del picked[name]
            names = tuple(picked)
            if not names:
                blocked.append(index)
                continue
            caps = tuple((name, stars) for name, stars in picked.items() if stars is not None)
            chosen.append(self._choice(index, names[0], accepts, reserves, names[1:], caps))
        return SlotChoices(tuple(chosen), tuple(unknown), tuple(blocked))

    def text_choices(self, recipe: str, text: str,
                     keep: Mapping[str, Reserve] | None = None) -> tuple[tuple[SlotChoice, ...], list[str]]:
        """The ingredients written in brackets after a dish, as slot choices, and a note for each
        item left out. Items with a slot number (``2:鲑鱼``) are placed first; then each name goes
        to the first slot from the top not chosen yet that accepts it, and ``自动`` keeps the next
        such slot for the game."""
        items = [item.strip() for item in re.split(r"[,，、;；/／|]+", text) if item.strip()]
        slots = [tuple(dict.fromkeys(slot)) for slot in self.slots.get(recipe, [])]
        notes: list[str] = []
        if not slots:
            if items:
                notes.append(f"「{recipe}」没有槽位资料，括号里的食材已忽略")
            return (), notes
        parsed = [(item, _SLOT_ITEM.fullmatch(item)) for item in items]
        taken: dict[int, str | None] = {}  # slot → ingredient, None for the game's choice
        for item, pinned in sorted(parsed, key=lambda pair: pair[1] is None):
            word = (pinned["name"] if pinned else item).strip()
            auto = _is_auto(word)
            name = None if auto else self.ingredient(word)
            if not auto and name is None:
                notes.append(f"「{recipe}」括号里的「{item}」不是食材名，已忽略")
                continue
            if pinned:
                index = int(pinned["slot"]) - 1
                if not 0 <= index < len(slots):
                    notes.append(f"「{recipe}」只有 {len(slots)} 个槽位，括号里的「{item}」已忽略")
                    continue
                if index in taken:
                    notes.append(f"「{recipe}」第 {index + 1} 格指定了不止一次，括号里的「{item}」已忽略")
                    continue
                if name is not None and name not in slots[index]:
                    notes.append(f"「{recipe}」第 {index + 1} 格放不了「{name}」，已忽略")
                    continue
            else:
                free = [i for i, accepts in enumerate(slots) if i not in taken and (name is None or name in accepts)]
                if not free:
                    if name is None:
                        why = "的槽位都已经指定了"
                    elif any(name in accepts for accepts in slots):
                        why = f"能放「{name}」的槽位都已经指定了"
                    else:
                        why = f"没有能放「{name}」的槽位"
                    notes.append(f"「{recipe}」{why}，括号里的「{item}」已忽略")
                    continue
                index = free[0]
            taken[index] = name
        chosen = tuple(self._choice(index, name, slots[index], keep or {})
                       for index, name in sorted(taken.items()) if name is not None)
        return chosen, notes

    def names(self, category: str) -> set[str]:
        return {name for name, tab in self.category.items() if tab == category}

    def resolve(self, text: str) -> str | None:
        name = text.strip()
        if name in self.category:
            return name
        key = recipe_key(name)
        return key if key in self.category else None


def _count(value: Any) -> int | None:
    """A whole number of 0 or more (an int, or text of digits), else None. Bools are not counts."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if value.is_integer() and value >= 0 else None
    if isinstance(value, str) and value.strip().isdecimal():
        return int(value.strip())
    return None


def _portions(value: Any, default: int) -> int | None:
    """Portions to cook: ``default`` when left out, else 0 to ``MAX_PORTIONS`` (0 = until the
    ingredients run out, or only unlock). None for a value that is there but not a count."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    portions = _count(value)
    return None if portions is None else min(MAX_PORTIONS, portions)


def _stars(value: Any) -> int:
    """Highest star level of chosen ingredients to use, 1 to 3; anything else means no limit."""
    try:
        stars = int(value)
    except (TypeError, ValueError):
        return 3
    return stars if 1 <= stars <= 3 else 3


def _stars_desc(stars: int) -> str:
    if stars >= 3:
        return ""
    return "；指定的食材只用 1★" if stars == 1 else f"；指定的食材只用 {stars}★ 及以下"


_ITEM = re.compile(r"(?P<name>.+?)\s*(?:[*×xX]\s*)?(?P<count>\d{1,3})\s*(?:份)?")
_OPEN, _CLOSE = "（([【{", "）)]】}"
_SLOT_ITEM = re.compile(r"(?:第\s*)?(?P<slot>\d{1,2})\s*(?:格|号|號)?\s*[:：=＝]\s*(?P<name>.*)")
_AUTO_WORDS = {"自动", "自動", "auto", "游戏", "遊戲"}
_KEEP_ITEM = re.compile(r"(?P<name>.+?)\s*(?:[*×xX:：=＝]\s*)?(?P<count>\d+)\s*(?:个|個)?")


def _is_auto(word: str) -> bool:
    """``自动`` (or a dash, or nothing after a slot number): leave the slot to the game."""
    return not word or word.casefold() in _AUTO_WORDS or set(word) <= set("-－_")


def _plan_items(text: str) -> list[tuple[str, str | None, bool]]:
    """The plan text's items as (dish and portions, what its brackets hold or None, brackets
    closed). Separators inside brackets belong to the ingredients; a line break ends an item."""
    items: list[tuple[str, str | None, bool]] = []
    for line in text.splitlines():
        head: list[str] = []
        inner: list[str] | None = None
        depth = 0
        for char in line:
            if depth:
                if char in _CLOSE:
                    depth -= 1
                    if not depth:
                        continue
                elif char in _OPEN:
                    depth += 1
                assert inner is not None
                inner.append(char)
            elif char in _OPEN:
                depth = 1
                inner = [] if inner is None else [*inner, "，"]  # a second pair of brackets adds to the first
            elif char in ",，、;；":
                if "".join(head).strip() or inner is not None:
                    items.append(("".join(head).strip(), None if inner is None else "".join(inner), True))
                head.clear()
                inner = None
            else:
                head.append(char)
        if "".join(head).strip() or inner is not None:
            items.append(("".join(head).strip(), None if inner is None else "".join(inner), depth == 0))
    return items


_UNREADABLE = object()


def _empty_plan(raw: Any) -> bool:
    """No list at all (``None``, blank text, ``[]``): the selected dish is cooked instead. A list
    whose entries cannot be cooked is not empty."""
    return raw is None or (isinstance(raw, str) and not raw.strip()) or (isinstance(raw, list) and not raw)


def _option_json(raw: Any) -> Any:
    """The task option's value: JSON text of the list or mapping the workbench sends, parsed so
    both launchers take the same path. Text that does not start like JSON (``[`` or ``{``) is the
    plain text format and comes back as it is; JSON that does not parse is ``_UNREADABLE``."""
    if isinstance(raw, str) and raw.lstrip()[:1] in ("[", "{"):
        try:
            return json.loads(raw)
        except ValueError:
            return _UNREADABLE
    return raw


def _skip_dish(item: Any) -> bool:
    """An explicit zero in the editor. Legacy numeric 0 still means until exhausted."""
    return isinstance(item, Mapping) and isinstance(item.get("recipe"), str) and bool(item.get("portions") == "skip")


def parse_plan(raw: Any, recipes: Recipes, default_portions: int, *, keep: Mapping[str, Reserve] | None = None,
               notes: list[str] | None = None, errors: list[str] | None = None,
               groups: Groups | None = None) -> tuple[list[PlanEntry], list[str]]:
    """A plan from the workbench or the task option (``[{"recipe", "portions", "materials",
    "target"}]``, the option as JSON text), or plain text (``菜名*12（食材，2:食材），菜名``).
    Returns the entries and the names that are not recipes; whatever else was left out (an
    ingredient, a repeated dish, a value that cannot be read) is added to ``notes``, user-facing.
    A signed count of -1 cooks until exhausted (legacy 0). An explicit "skip" leaves the row
    out. A dish whose portion count is otherwise invalid is left out and
    named in ``errors`` (in ``notes`` when not given): the task must not run with it.
    ``keep`` is the reserve by ingredient name, put on the chosen slots; ``groups`` are the
    ingredient groups its slots may name."""
    notes = notes if notes is not None else []
    errors = errors if errors is not None else notes
    raw = _option_json(raw)
    if raw is _UNREADABLE or isinstance(raw, Mapping):
        notes.append("菜谱清单的内容读不出来，已忽略")
        raw = None
    items: list[tuple[str, int, Any, str]] = []  # recipe text, portions, materials, as written
    unlock: dict[str, bool] = {}  # recipe text → 探索 first (entries with target "unlock")
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping) and isinstance(item.get("recipe"), str):
                recipe = str(item["recipe"])
                count = item.get("portions")
                if _skip_dish(item):
                    continue
                portions = 0 if count == -1 and item.get("target") != "unlock" else _portions(count, default_portions)
                if portions is None:
                    errors.append(f"菜谱清单里「{recipe}」的份数「{count}」不是 0 或正整数，也不是表示用完为止的 -1")
                    continue
                items.append((recipe, portions, item.get("materials"), recipe))
                unlock.setdefault(recipe, item.get("target") == "unlock")
    elif isinstance(raw, str):
        for head, inner, closed in _plan_items(raw):
            written = head + (f"（{inner}" + ("）" if closed else "") if inner is not None else "")
            match = _ITEM.fullmatch(head)
            if match and recipes.resolve(match["name"]) is not None:
                items.append((match["name"], min(MAX_PORTIONS, int(match["count"])), inner, written))
            else:
                items.append((head, default_portions, inner, written))
            if not closed:
                notes.append(f"菜谱清单里「{written}」少了右括号，括号后面到行尾都当成了食材")
    if len(items) > MAX_PLAN:
        notes.append(f"菜谱清单最多 {MAX_PLAN} 道菜，后面的 {len(items) - MAX_PLAN} 项已忽略")
    entries: list[PlanEntry] = []
    unknown: list[str] = []
    for text, portions, materials, written in items[:MAX_PLAN]:
        name = recipes.resolve(text)
        if name is None:
            unknown.append(written)
        elif any(entry.recipe == name for entry in entries):
            notes.append(f"菜谱清单里「{name}」出现了不止一次，只按第一次写的做，「{written}」已忽略")
        elif isinstance(materials, str):
            choices, problems = recipes.text_choices(name, materials, keep)
            notes.extend(problems)
            entries.append(PlanEntry(name, portions, choices, unlock=unlock.get(text, False)))
        else:
            picked = recipes.choices(name, materials, keep, notes, groups)
            entries.append(PlanEntry(name, portions, picked.chosen, picked.unknown, unlock.get(text, False),
                                     picked.blocked))
    return entries, unknown


def only_explore_when_asked(plan: Sequence[PlanEntry], explore: bool) -> tuple[list[PlanEntry], list[str]]:
    """The entries to run, and the dishes left out. Entries marked to explore run as such only in
    a run started to explore (the workbench's 自动探索 tab); elsewhere they are old 「只解锁」 ones:
    left out with 0 portions, cooked without exploring with portions."""
    if explore:
        return list(plan), []
    kept = [replace(entry, unlock=False) for entry in plan if not (entry.unlock and entry.portions <= 0)]
    return kept, [entry.recipe for entry in plan if entry.unlock and entry.portions <= 0]


def _keep_count(value: Any) -> int | None:
    """Units to keep: 0 to ``MAX_PORTIONS``; None for a value that is not a whole number of 0 or more."""
    count = _count(value)
    return None if count is None else min(MAX_PORTIONS, count)


def _level(stars: int) -> str:
    return f"{stars}★ " if stars else ""


def _is_level(value: Any, levels: Sequence[int]) -> bool:
    """``value`` is one of the star levels ``levels`` (an int, not a bool)."""
    return isinstance(value, int) and not isinstance(value, bool) and value in levels


def _reserve(where: str, value: Any, starred: bool, errors: list[str]) -> Reserve | None:
    """One ingredient's reserve: per star level (``{"stars": [1], "keep": {"1": 4}}``), or the old
    format (a count of every level together). None, with what is wrong in ``errors``, for a value
    that is there but wrong: an invalid count (-1 keeps a whole level), a star level the
    ingredient does not have (1 to 3 with stars, ``"0"`` without), or an empty star range."""
    if not isinstance(value, Mapping):
        count = _keep_count(value)
        if count is None:
            errors.append(f"{where}的数量「{value}」不是 0 或正整数")
        return None if count is None else Reserve(total=count)
    unknown = [str(key) for key in value if key not in ("stars", "keep")]
    if unknown:
        # A misspelt key would leave the ingredient unkept: refuse it (review of #955).
        errors.append(f"{where}里有认不出的设置「{'、'.join(unknown[:3])}」，只能是 stars 和 keep")
        return None
    stars = value.get("stars")
    if stars is not None:
        if not starred:
            errors.append(f"{where}没有星级，不能设星级范围")
            return None
        if (not isinstance(stars, (list, tuple)) or not stars
                or any(not _is_level(level, STAR_LEVELS) for level in stars)):
            errors.append(f"{where}的星级范围「{stars}」不对，要从 1★、2★、3★ 里选至少一个")
            return None
        stars = tuple(sorted(set(stars)))
    kept = value.get("keep")
    if kept is None:
        kept = {}
    if not isinstance(kept, Mapping):
        errors.append(f"{where}的「keep」不是按星级填的个数")
        return None
    levels = STAR_LEVELS if starred else (NO_STARS,)
    keep = [0, 0, 0, 0]
    for key, raw in kept.items():
        level = int(key) if isinstance(key, str) and key.strip().isdecimal() else key
        if not _is_level(level, levels):
            errors.append(f"{where}的星级「{key}」不对，" + ("只能是 1、2、3" if starred else "没有星级的食材只用「0」"))
            return None
        count = KEEP_ALL if raw in (KEEP_ALL, "-1") else _keep_count(raw)
        if count is None:
            errors.append(f"{where}{_level(level)}的数量「{raw}」不是 -1、0 或正整数")
            return None
        keep[level] = higher_keep(keep[level], count)
    return Reserve((keep[0], keep[1], keep[2], keep[3]), stars)


def parse_reserve(raw: Any, recipes: Recipes, *,
                  errors: list[str] | None = None) -> tuple[dict[str, Reserve], list[str]]:
    """What to leave of each ingredient, by name: from the workbench or the task option (a
    mapping by material id, the option as JSON text; see ``_reserve`` for each value), or plain
    text in the old format (``鲑鱼*5，香菇*3``). A reserve with nothing to honour (counts of 0, no
    star range) is left out. Returns them and a note for each item left out, user-facing. A
    known ingredient whose value is there but wrong is named in ``errors`` (in the notes when
    not given): the task must not run with it, the reserve may be what is meant."""
    keep: dict[str, Reserve] = {}
    notes: list[str] = []
    errors = errors if errors is not None else notes
    raw = _option_json(raw)
    if raw is _UNREADABLE or isinstance(raw, list):
        notes.append("「单独保留」的内容读不出来，已忽略")
        raw = None
    if isinstance(raw, Mapping):
        unknown = 0
        group = None
        for key, value in raw.items():
            if key == "all_fish":
                if not isinstance(value, Mapping) or "stars" in value:
                    errors.append("所有鱼类只能按星级设置保留数量")
                else:
                    group = _reserve("单独保留里「所有鱼类」", value, True, errors)
                continue
            name = recipes.materials.get(str(key)) or recipes.ingredient(str(key))
            if name is None:
                unknown += 1
                continue
            reserve = _reserve(f"单独保留里「{name}」", value, name in recipes.starred, errors)
            if reserve is not None and not reserve.empty:
                keep[name] = keep.get(name, NO_RESERVE).with_minimum(reserve)
        if group is not None and not group.empty:
            for name in recipes.tags:
                if recipes.is_fish(name):
                    keep[name] = keep.get(name, NO_RESERVE).with_minimum(group)
        if unknown:
            notes.append(f"单独保留里有 {unknown} 种食材认不出，已忽略")
    elif isinstance(raw, str):
        for part in re.split(r"[,，、;；\n]+", raw):
            part = part.strip()
            if not part:
                continue
            match = _KEEP_ITEM.fullmatch(part)
            name = recipes.ingredient(match["name"]) if match else None
            if name is None and recipes.ingredient(part) is not None:
                notes.append(f"单独保留里的「{part}」没写保留几个，已忽略")
            elif name is None or match is None:
                notes.append(f"单独保留里的「{part}」认不出是哪种食材，已忽略")
            elif count := _keep_count(match["count"]):
                keep[name] = keep.get(name, NO_RESERVE).with_minimum(Reserve(total=count))
    return keep, notes


@dataclass(frozen=True)
class Settings:
    max_portions: int
    max_quality: str
    auto_max: bool
    stop_when_daily_full: bool
    screenshots: Path | None
    mask_uid: bool
    max_stars: int = 3  # 1 to 3: highest stars of chosen ingredients; 3 means no limit
    max_rounds: int = 0  # rounds of the selected dish, however many portions each makes; 0 means no limit
    text: CookingText = field(default_factory=CookingText, compare=False, repr=False)


def cook_dish(stove: StoveMacros, settings: Settings, portions: int, progress: Callable[[CookRun], None],
              *, wait_for_menu: bool = True, choices: Sequence[SlotChoice] = (),
              stage: Callable[[str], None] | None = None,
              bar_expected: bool | None = None, account: Account | None = None,
              slot_names: Sequence[Sequence[str]] | None = None, rotate: bool = False, rounds: int = 0,
              selected: dict[str, Survey] | None = None, held: Sequence[SlotPlan] = (),
              singles_after: int | None = None) -> CookRun:
    """One dish at the stove. With ``account`` what each round used is taken off its inventory
    record as the round ends (``Account.consume``), and said once the dish is done. ``rotate``,
    ``held`` and ``singles_after``: see ``StoveMacros.cook``."""
    # A plan's portion count is an upper bound. Apply the stove's per-stack limit
    # to a single choice too, even when there is no replacement to rotate to.
    rotate = rotate or bool(choices)
    cook = partial(stove.cook, max_rounds=rounds, max_portions=portions, max_quality=settings.max_quality,
                   max_stars=settings.max_stars, auto_max=settings.auto_max,
                   stop_when_daily_full=settings.stop_when_daily_full, screenshots=settings.screenshots,
                   mask_uid=settings.mask_uid, wait_for_menu=wait_for_menu, choices=choices,
                   bar_expected=bar_expected, rotate=rotate, stage=stage, text=settings.text,
                   selected=selected, slot_names=slot_names, held=held, singles_after=singles_after)
    if account is None:
        return cook(progress=progress)
    noted = [0]
    total: dict[str, int] = {}

    def tracked(run: CookRun) -> None:
        if not noted[0] and run.rounds == 1 and run.surveys:
            account.update_stock(run.surveys, stove.log)
        fresh = run.used[noted[0]:]
        noted[0] = len(run.used)
        taken = account.consume(fresh, stove.log)
        for use in fresh:
            if use.name in taken:
                total[use.name] = total.get(use.name, 0) + use.units
        progress(run)

    try:
        dish = cook(progress=tracked, track_use=True)
        if not dish.rounds and dish.surveys:
            account.update_stock(dish.surveys, stove.log)
        return dish
    finally:
        if total:
            stove.log("库存记录已扣掉这道菜用掉的：" + "、".join(f"{name} {units} 个" for name, units in total.items())
                      + "。")


MASTERED = 2  # proficiency 掌握 (0 待掌握, 1 入门): from here the cooking screen has the batch bar
PERFECT = 4  # proficiency 完美: nothing left to raise


def bar_expected(proficiency: int | None, *, unlocked_now: bool = False) -> bool | None:
    """What the record says of a dish's batch controls: False for a dish unlocked just now or
    recorded below 掌握, True for one recorded at 掌握 or above, None when nothing is known."""
    if unlocked_now:
        return False
    if proficiency is None:
        return None
    return proficiency >= MASTERED


def fills_day(settings: Settings, limited: bool, proficiency: int | None = None) -> bool:
    """Whether a dish is cooked only until 今日熟练度 is full: it stops there and has no other limit
    (``limited``). Not one the record puts at 完美, which gains nothing more and is cooked for the
    dish itself, nor with the batch left as the game shows it."""
    return settings.stop_when_daily_full and settings.auto_max and not limited and proficiency != PERFECT


def run_single(stove: StoveMacros, show: Callable[..., None], settings: Settings,
               account: Account | None = None) -> CookRun:
    """The dish already selected at the stove. The option 制作上限 sets how much: ``max_portions``
    cooks that many in rounds of up to 5, the last set to what is left, 1 a round while the dish has
    no batch control; ``max_rounds`` presses 开始烹饪 that often, whatever each round makes; with
    neither it cooks until the ingredients run out. Without a portion count the batch is maxed or
    kept as the game shows it, or set to fill the day's proficiency (``fills_day``)."""
    rounds = 0 if settings.max_portions else settings.max_rounds
    fill = fills_day(settings, bool(settings.max_portions or rounds))
    if settings.max_portions:
        limit = f"做 {settings.max_portions} 份"
        batch = "每轮按剩下的份数调量，最多 5 份，没有数量条时每轮 1 份"
    else:
        limit = f"最多 {rounds} 轮" if rounds else "不限份数"
        batch = "每轮自动拉满数量" if settings.auto_max else "保持当前数量"
        if fill:
            batch = f"先做 {DAILY_PORTIONS} 份，之后每轮 1 份，做到今日熟练度已满"
    stove.log(f"自动做菜已启动（{limit}；{batch}；{QUALITY_DESC.get(settings.max_quality, '')}）。")
    t = settings.text
    title = t("自动做菜") + " · " + t("当前选中的菜")
    show(title)
    return cook_dish(stove, settings, settings.max_portions,
                     lambda run: show(f"{title}\n{_done(run, settings.max_portions, rounds, t)}"),
                     account=account, rounds=rounds, singles_after=DAILY_PORTIONS if fill else None)


def _done(run: CookRun, target: int, rounds: int = 0, t: CookingText = CookingText()) -> str:
    if target:
        return t("已做 {n}/{target} 份（{rounds} 轮）", n=run.portions, target=target, rounds=run.rounds)
    return t("已完成 {n}/{target} 轮" if rounds else "已完成 {n} 轮", n=run.rounds, target=rounds)


@dataclass
class PlanResult:
    rounds: int = 0
    stop_reason: str = ""
    lines: list[str] | None = None
    unlocked: int = 0
    overlay_lines: list[str] = field(default_factory=list)
    endings: list[str] = field(default_factory=list)  # how each run of the plan ended, for ``completed``


def run_plan(catalog: RecipeCatalogMacros, stove: StoveMacros, show: Callable[..., None], settings: Settings,
             plan: Sequence[PlanEntry], recipes: Recipes, result: PlanResult | None = None, *,
             unlocker: Unlocker | None = None, keep: Mapping[str, Reserve] | None = None,
             proficiency: Callable[[str], int | None] | None = None, account: Account | None = None,
             free_cooker: FreeCooker | None = None) -> PlanResult:
    """Look up, select and cook each dish of the plan in turn. ``result`` collects the lines as
    dishes finish, so a stop (``TaskStopped``, re-raised) still leaves what was done. An entry to
    unlock first gets its free-cooking step (``Unlocker``); its portions are what to cook after
    that, 0 for none. ``keep`` is the reserve by ingredient name; unlocking leaves it too.
    ``proficiency`` gives a dish's proficiency in the account record (None when not known): with
    an unlock just now, it tells the stove whether to expect the batch bar (``bar_expected``).
    ``account`` gives the inventory record: what each dish uses is taken off it, and the slots
    left to the game are kept from a reserve through it (``guard_slots``). ``free_cooker`` cooks
    the dishes made only in free cooking (without it they are left out)."""
    t = settings.text
    result = result if result is not None else PlanResult()
    if result.lines is None:
        result.lines = []
    lines = result.lines

    def report(recipe: str, reason: str, display: str | None = None) -> None:
        lines.append(f"{recipe}：{reason}")
        if t.words:
            result.overlay_lines.append(f"{t(recipe)} · {display or t(reason)}")

    blocked = 0
    selected: dict[str, Survey] = {}  # one execution only, never seeded from a previous run
    catalog.enter_catalog()
    for index, entry in enumerate(plan):
        if stove.stopped:
            raise TaskStopped(STOPPED)
        mode = t("自动探索" if entry.unlock else "自动做菜")
        title = f"{mode} · {t(entry.recipe)}（{index + 1}/{len(plan)}）"
        if entry.blocked:
            # Left to the game such a slot could take the very ingredient that is ruled out.
            where = "、".join(f"第 {slot + 1} 格" for slot in entry.blocked)
            slots = t("、").join(t("第 {n} 格", n=slot + 1) for slot in entry.blocked)
            warning = t("{slots}没有能用的食材，跳过", slots=slots)
            report(entry.recipe, f"{where}选的食材都被星级上限和保留数量排除了，没有能用的，跳过", warning)
            show(f"{title}\n{warning}")
            continue
        category = recipes.category[entry.recipe]
        unlocked_now = False
        if entry.unlock and unlocker is not None:
            show(f"{title}\n{t('先探索：检查能不能做，再在菜谱列表里查找')}")
            unlocked = unlocker.run(entry.recipe, category, recipes.names(category),
                                    tab=recipes.tab, max_quality=settings.max_quality,
                                    max_stars=settings.max_stars, choices=entry.choices, keep=keep or {},
                                    then_cook=entry.portions > 0)
            label = {"already": "已学会", "unlocked": "探索成功"}.get(unlocked.status)
            report(entry.recipe, unlocked.text, t(label) if label else t(unlocked.text))
            if unlocked.status == "skipped":
                show(f"{title}\n{t.detail(unlocked.text, '已跳过，详见日志')}")
            unlocked_now = unlocked.status == "unlocked"
            result.unlocked += unlocked_now
            for unit in unlocked.used:
                take_off(selected, unit.name, unit.stars, unit.rank, 1)
            if unlocked.used and account is not None:
                used = [Used(unit.name, unit.rank, unit.stars, 1) for unit in unlocked.used]
                taken = set(account.consume(used, stove.log))
                total: dict[str, int] = {}
                for use in used:
                    if use.name in taken:
                        total[use.name] = total.get(use.name, 0) + use.units
                if total:  # what failed was said by consume; only what was taken off is reported as such
                    stove.log("库存记录已扣掉探索用掉的："
                              + "、".join(f"{name} {units} 个" for name, units in total.items()) + "。")
            if unlocked.status == "stop":
                result.stop_reason = unlocked.stop_reason
                result.endings.append(unlocked.stop_reason)
                break
            catalog.enter_catalog()  # unlocking may end in free cooking; every dish starts from the list
            if unlocked.status == "skipped" or entry.portions <= 0:
                continue
        if category == FREE_ONLY and free_cooker is not None:
            show(f"{title}\n{t('在自由烹饪里做')}")
            if entry.unknown:
                stove.log(f"「{entry.recipe}」第 {'、'.join(str(i + 1) for i in entry.unknown)} 格选的食材暂时认不出，"
                          "改为自动选最便宜的。")
            free = free_cooker.run(
                entry.recipe, entry.portions, tab=recipes.tab, max_quality=settings.max_quality,
                max_stars=settings.max_stars, choices=entry.choices, keep=keep or {},
                progress=lambda done, title=title, target=entry.portions: show(
                    title + "\n" + t("已做 {n}/{target} 份" if target else "已做 {n} 份", n=done, target=target)))
            if free.portions:
                # Free cooking returns portions, not the individual stacks it spent.
                selected.clear()
            catalog.enter_catalog()  # every dish starts from the list
            if not free.stop_reason:
                report(entry.recipe, f"{free.note}，跳过", f"{t(free.note)} · {t('跳过')}")
                continue
            result.rounds += free.portions
            result.endings.append(free.stop_reason)
            why = STOP_TEXT.get(free.stop_reason, free.stop_reason)
            display = t("{n} 份（自由烹饪）", n=free.portions) + " · " + t(why)
            report(entry.recipe, f"{free.portions} 份（自由烹饪），{why}" + (f"：{free.note}" if free.note else ""),
                   display + (" · " + t(free.note) if free.note else ""))
            if free.stop_reason in DISH_DONE:
                blocked = 0
                continue
            result.stop_reason = free.stop_reason
            break
        if category not in LISTED:
            report(entry.recipe, "不在菜谱列表里，自动做菜做不了")
            continue
        show(f"{title}\n{t('在菜谱列表里查找')}")
        if not catalog.select_dish(entry.recipe, category, recipes.names(category)):
            report(entry.recipe, "菜谱列表里没有找到（可能还没到解锁等级或不在四个分类里）")
            continue
        show(f"{title}\n{t('正在检查菜谱和食材槽')}")
        status = stove.dish_status()
        if status is None:
            result.stop_reason = "cooking_ui_closed"
            result.endings.append("cooking_ui_closed")
            report(entry.recipe, "烹饪界面已关闭")
            break
        skip = {"unlearned": "还没学会（需要先探索）", "no_ingredients": "食材不足"}.get(status)
        if status == "no_ingredients" and entry.choices:
            skip = None  # a chosen slot may just be empty: the slot lists decide (and refuse a short stock)
        if status == "daily_full" and settings.stop_when_daily_full:
            skip = "今日熟练度已满"
        if skip is not None:
            report(entry.recipe, f"{skip}，跳过", f"{t(skip)} · {t('跳过')}")
            continue
        if entry.unknown:
            stove.log(f"「{entry.recipe}」第 {'、'.join(str(i + 1) for i in entry.unknown)} 格选的食材暂时认不出，"
                      "交给游戏自动放。")
        if entry.choices:
            stove.log(f"「{entry.recipe}」指定食材：" + "、".join(
                f"第 {choice.index + 1} 格从{listed(choice.names)}里选，一种用完换下一种" if choice.others else
                f"第 {choice.index + 1} 格用{choice.name}"
                + (f"（{choice.reserve.describe()}）" if not choice.reserve.empty else "")
                for choice in entry.choices))
        tier = None if unlocked_now or proficiency is None else proficiency(entry.recipe)
        run, portions, refused = _cook_entry(
            stove, settings, entry, recipes, keep or {}, account,
            lambda run, target, title=title: show(f"{title}\n{_done(run, target, t=t)}"),
            bar_expected(tier, unlocked_now=unlocked_now), stage=lambda text, title=title: show(f"{title}\n{text}"),
            selected=selected, fill=fills_day(settings, entry.portions > 0, tier))
        if refused is not None:
            report(entry.recipe, refused)
            result.endings.append("ingredient_choice_failed")
            stove.log(f"「{entry.recipe}」{refused}。")
            continue
        result.rounds += run.rounds
        result.endings.append(run.stop_reason)
        made = f"{run.portions} 份（{run.rounds} 轮）" if portions else f"{run.rounds} 轮"
        why = run.notes[-1] if run.notes else STOP_TEXT.get(run.stop_reason, run.stop_reason)
        amount = t("{n} 份（{rounds} 轮）", n=run.portions, rounds=run.rounds) if portions else t("共 {n} 轮", n=run.rounds)
        report(entry.recipe, f"{made}，{why}", f"{amount} · {t(why)}")
        if run.stop_reason in DISH_DONE:
            blocked = 0
            continue
        if run.stop_reason in QUALITY_STOPS:
            blocked += 1
            if blocked < QUALITY_BLOCK_LIMIT:
                continue
            stove.log(f"连续 {blocked} 道菜因食材品质被拦截，任务停止；可调高「食材品质范围」后再运行。")
        result.stop_reason = run.stop_reason
        break
    return result


def _cook_entry(stove: StoveMacros, settings: Settings, entry: PlanEntry, recipes: Recipes,
                keep: Mapping[str, Reserve], account: Account | None, progress: Callable[[CookRun, int], None],
                bar: bool | None, *, stage: Callable[[str], None] | None = None,
                selected: dict[str, Survey] | None = None,
                fill: bool = False) -> tuple[CookRun, int, str | None]:
    """Cook one listed dish of the plan, selected at the stove: the run, the portions it was held to
    (0: until the ingredients run out), and why it was not cooked (None when it was). ``fill``
    cooks it to fill the day's proficiency (``fills_day``); the portions are then those cooked.

    With several ingredients chosen for a slot the stove cooks with one of them until it runs
    out, then again with the next (``Rotation``), up to the portions in all. So it does when slots
    hold one ingredient to different star levels, which it uses one after the other. A slot
    ``guard_slots`` takes over from the game has only the ingredient it shows: the dish ends when that
    runs out."""
    slot_names = recipes.slots.get(entry.recipe)
    selected = selected if selected is not None else {}
    # Stock survives a recipe change. Evidence about the previous dish's slots does not.
    for name, reading in selected.items():
        if reading.badge is not None:
            selected[name] = replace(reading, badge=None)
    wanted = {name for choice in entry.choices for name in choice.names if name in recipes.starred}
    missing = wanted - selected.keys()
    if missing:
        if stove.slots is None:
            return CookRun(), entry.portions, "缺少食材图标，无法指定食材"
        if stage is not None:
            stage(settings.text("检查所用食材的库存"))
        stove.log("检查所用食材的库存。")
        try:
            readings = stove.slots.survey_selected(entry.choices, missing)
        except MacroFailed as error:
            stove.log(f"检查所用食材的库存失败：{error}")
            return CookRun(stop_reason="ingredient_picker_failed", notes=[str(error)]), entry.portions, None
        # A hidden stack needs the slot's own survey after clearing the badge.
        selected.update((name, reading) for name, reading in readings.items() if reading.complete)
        if account is not None:
            account.update_stock(readings, stove.log)
    if not any(choice.others for choice in entry.choices):
        choices, portions, refused = guard_slots(stove, entry, recipes, keep, account)
        if refused is not None:
            return CookRun(), portions, refused
        if len({choice.part for choice in choices}) == len({choice.name for choice in choices}):
            run = cook_dish(stove, settings, portions, lambda run: progress(run, portions), wait_for_menu=False,
                            choices=choices, bar_expected=bar, account=account, slot_names=slot_names, stage=stage,
                            selected=selected, singles_after=DAILY_PORTIONS if fill else None)
            if portions != entry.portions and run.stop_reason == "portions_reached":
                run.stop_reason = "reserve_held"
            return run, run.portions if fill else portions, None
    max_rank = QUALITY_RANK.get(settings.max_quality, 1)
    accepts = [tuple(dict.fromkeys(slot)) for slot in slot_names or ()]
    caps = {choice.index: choice.caps for choice in entry.choices}

    def units(choice: SlotChoice) -> tuple[Mapping[int, int], bool]:
        if choice.name in selected:
            return selected[choice.name].available(choice.reserve, max_rank, settings.max_stars), False
        if account is None:
            return dict[int, int](), False
        counts, sure = account.units(choice.name, choice.reserve, max_rank, settings.max_stars)
        # Treat the previous record as an estimate until every hidden stack has been checked.
        return counts, sure and choice.name not in missing

    rotation = Rotation(
        entry.choices, max_rank=max_rank,
        choose=lambda index, name: recipes._choice(index, name, accepts[index], keep, caps=caps.get(index, ())),
        quality=lambda name: recipes.quality.get(name, 0),
        units=units,
        preferred={name for name in wanted if name in selected and selected[name].badge},
        max_stars=settings.max_stars)
    if rotation.out_of_range:
        stove.log(f"「{entry.recipe}」选的{listed(rotation.out_of_range)}超出「食材品质范围」，不用。")
    if rotation.current(entry.portions) is None:
        return CookRun(), entry.portions, "有一格选的食材都超出「食材品质范围」"
    target = entry.portions
    total = CookRun()
    cap: int | None = None  # portions still allowed so as not to touch a reserve (``guard_slots``)
    while True:
        left = target - total.portions if target else 0
        turn = rotation.current(left)
        if turn is None:
            total.stop_reason = "ingredients_exhausted" if total.rounds else "ingredient_choice_failed"
            why = "选的食材都用完了" if total.rounds else "选的食材在列表里都没有能用的"
            if rotation.held_out is not None:
                index, name = rotation.held_out
                why = f"第 {index + 1} 格接管后只用「{name}」，它没有可以用的了"
            elif rotation.gave_up:
                why += "（库存记录里没有的只试了几种；先扫描库存再做，能按记录直接选）"
            total.notes.append(why)
            stove.log(f"「{entry.recipe}」{why}（已完成 {total.rounds} 轮）。")
            break
        if left and turn.available is not None and turn.available < left:
            limit = f"按库存记录最多制作 {total.portions + turn.available} 份"
            if not turn.available and not total.rounds:
                return total, entry.portions, limit
            stove.log(f"「{entry.recipe}」{limit}。")
            if not turn.available:
                total.stop_reason = "ingredients_exhausted"
                break
            left = turn.available
            target = total.portions + left
        choices, portions, refused = guard_slots(stove, replace(entry, choices=turn.choices, portions=left), recipes,
                                                 keep, account)
        if refused is None and rotation.hold(choices):
            # Recompute availability with the slots taken over from the game.
            continue
        if refused is None and cap is not None:
            portions = min(portions, cap) if portions else cap
            refused = STOP_TEXT["reserve_held"] if portions <= 0 else None
        if refused is not None:
            if not total.rounds:
                return total, entry.portions, refused
            total.stop_reason = "reserve_held"
            stove.log(f"「{entry.recipe}」{refused}，不再继续做（已完成 {total.rounds} 轮）。")
            break
        stove.log(f"「{entry.recipe}」现在用：" + "、".join(
            f"第 {choice.index + 1} 格{choice.name}"
            + (f"（{choice.reserve.describe()}）" if not choice.reserve.empty else "") for choice in turn.choices) + "。")
        before = replace(total)
        part = bool(turn.most) and (not portions or turn.most < portions)  # then others, to leave enough for each slot
        run = cook_dish(stove, settings, turn.most if part else portions,
                        lambda run, before=before: progress(replace(run, rounds=before.rounds + run.rounds,
                                                                    portions=before.portions + run.portions),
                                                            target),
                        wait_for_menu=False, choices=choices, bar_expected=bar, account=account,
                        slot_names=slot_names, rotate=True, stage=stage, selected=selected,
                        singles_after=DAILY_PORTIONS - total.portions if fill else None)
        total.rounds += run.rounds
        total.portions += run.portions
        total.notes.extend(run.notes)
        rotation.cooked(run.portions)
        if portions and portions != left:
            cap = portions - run.portions
        if run.spent:
            rotation.turn(run.spent, run.rounds > 0)
        elif run.stop_reason != "portions_reached" or not part:
            held = run.stop_reason == "portions_reached" and portions != left
            total.stop_reason = "reserve_held" if held else run.stop_reason
            break
    if total.stop_reason == "portions_reached" and target != entry.portions:
        total.stop_reason = "ingredients_exhausted"
    return total, target or total.portions, None


def guard_slots(stove: StoveMacros, entry: PlanEntry, recipes: Recipes, keep: Mapping[str, Reserve],
                account: Account | None) -> tuple[tuple[SlotChoice, ...], int, str | None]:
    """Keep a reserve in the slots the plan leaves to the game. Returns the choices to cook with,
    the portions, and why the dish is not cooked (None to cook it).

    Only a slot that accepts an ingredient with a reserve is looked at, on the cooking screen
    (nothing is clicked). It shows one ingredient even when the game made up a short stock with
    another, so:

    - showing an ingredient with a reserve, the slot is taken over: it becomes a chosen slot
      for that ingredient, refilled through its list within the reserve;
    - showing another one, the dish is held to what that ingredient's inventory record allows
      (one a dish for each slot showing it and each slot chosen for it), so the game never has
      to make it up with one kept
      back; without a count in the record the slot is taken over to read the list instead;
    - showing nothing that reads, the dish is not cooked.
    """
    names = recipes.slots.get(entry.recipe, [])
    chosen = {choice.index for choice in entry.choices}
    open_slots = [index for index in range(len(names)) if index not in chosen
                  and any(not keep.get(name, NO_RESERVE).empty for name in names[index])]
    if not open_slots:
        return entry.choices, entry.portions, None
    shown = {seen.index: seen for seen in stove.shown_slots(names)}
    extra: list[SlotChoice] = []
    loose: dict[str, list[int]] = {}
    ranks: dict[str, int | None] = {}
    for index in open_slots:
        seen = shown.get(index)
        name = seen.name if seen is not None else None
        if seen is None or name is None:
            return entry.choices, entry.portions, (f"第 {index + 1} 格认不准游戏放的食材，这一格可能用到设了保留数量的食材，"
                                                   "没有做；可以在清单里给这一格指定食材")
        if not keep.get(name, NO_RESERVE).empty:
            stove.log(f"「{entry.recipe}」第 {index + 1} 格游戏放的是「{name}」，它设了保留数量，接管这一格按保留放料。")
            extra.append(recipes._choice(index, name, tuple(dict.fromkeys(names[index])), keep))
            continue
        loose.setdefault(name, []).append(index)
        ranks[name] = seen.rank
    cap: int | None = None
    for name, slots in loose.items():
        stock = account.stock(name, ranks[name]) if account is not None else None
        where = "、".join(f"第 {index + 1} 格" for index in slots)
        if stock is None:
            stove.log(f"「{entry.recipe}」{where}游戏放的是「{name}」，库存记录里没有它的数量，接管这一格读库存，"
                      "免得游戏拿设了保留数量的食材补。")
            extra.extend(recipes._choice(index, name, tuple(dict.fromkeys(names[index])), keep) for index in slots)
            continue
        # A chosen slot of the same ingredient takes one a dish from the same stock.
        uses = len(slots) + sum(1 for choice in entry.choices if choice.name == name)
        allowed = stock // uses
        each = f"（每份用 {uses} 个，算上清单里指定了它的格子）" if uses > len(slots) else ""
        if allowed <= 0:
            return entry.choices, entry.portions, (f"{where}游戏放的「{name}」按库存记录只剩 {stock} 个{each}，再做可能让游戏"
                                                   "拿设了保留数量的食材补，没有做")
        stove.log(f"「{entry.recipe}」{where}游戏放的「{name}」按库存记录还有 {stock} 个{each}，这道菜最多做 {allowed} 份，"
                  "免得游戏拿设了保留数量的食材补。")
        cap = allowed if cap is None else min(cap, allowed)
    portions = entry.portions
    if cap is not None:
        portions = cap if portions <= 0 else min(portions, cap)
    choices = tuple(sorted((*entry.choices, *extra), key=lambda choice: choice.index))
    return choices, portions, None


def log_reserve(log: Callable[[str], None], keep: Mapping[str, Reserve], plan: Sequence[PlanEntry]) -> None:
    """Say which reserves apply, star level by star level: only slots with a chosen ingredient
    keep them. A reserve in the old format (every level together) is named, so it can be set
    again per level."""
    if not keep:
        return
    grouped: dict[Reserve, list[str]] = {}
    for name, reserve in keep.items():
        grouped.setdefault(reserve, []).append(name)
    log("单独保留（指定了这种食材的槽位，以及游戏自动放了它的槽位）：" + "；".join(
        "、".join(names[:5]) + (f"等 {len(names)} 种" if len(names) > 5 else "") + f"：{reserve.describe()}"
        for reserve, names in grouped.items()) + "。")
    old = [name for name, reserve in keep.items() if reserve.total]
    if old:
        log("、".join(f"「{name}」" for name in old[:10]) + "的保留数量是旧格式（所有星级合计），照旧遵守；"
            "在编辑器里改一下就换成按星级填。")
    chosen = {name for entry in plan for choice in entry.choices for name in choice.names}
    loose = [name for name in keep if name not in chosen]
    if loose:
        log("、".join(f"「{name}」" for name in loose[:10]) + "没有在清单里指定给槽位：游戏自动放它时接管那一格按保留放料；"
                  "能放它的格子里放了别的食材时，按库存记录限制份数，免得游戏拿它补。")


def settings_from(params: Mapping[str, Any], errors: list[str] | None = None) -> Settings:
    """The task's settings. A count of portions or rounds that is there but not a whole number of 0
    or more, or too many portions, is named in ``errors`` (and taken as 0 when the caller does not ask)."""
    from arrowpetit.agent.cooking_vision import DEFAULT_COOK_MAX_QUALITY, normalize_cook_max_quality

    screenshots = None
    if params.get("auto_miracle_feast_screenshot") is True:
        raw = params.get("miracle_feast_screenshot_dir")
        configured = raw.strip() if isinstance(raw, str) else ""
        try:
            from arrowpetit.agent.runtime_paths import data_directory

            directory = Path(configured).expanduser() if configured else DEFAULT_SCREENSHOT_DIR
            screenshots = directory if directory.is_absolute() else data_directory(app_root()) / directory
        except TaskStopped:
            raise
        except (ValueError, RuntimeError):
            screenshots = None
    max_portions = _portions(params.get("max_portions"), 0)
    if errors is not None and (_count(params.get("max_portions")) or 0) > MAX_PORTIONS:
        # Not taken as the most there may be: a scheduled run has no form that checks it first.
        errors.append(f"份数「{params.get('max_portions')}」超过了 {MAX_PORTIONS}")
    if max_portions is None:
        if errors is not None:
            errors.append(f"份数「{params.get('max_portions')}」不是 0 或正整数")
        max_portions = 0
    max_rounds = _portions(params.get("max_rounds"), 0)
    if max_rounds is None:
        if errors is not None:
            errors.append(f"轮数「{params.get('max_rounds')}」不是 0 或正整数")
        max_rounds = 0
    return Settings(
        max_portions=max_portions,
        max_quality=normalize_cook_max_quality(params.get("max_quality", DEFAULT_COOK_MAX_QUALITY)),
        auto_max=params.get("auto_max_batch") is not False,
        max_stars=_stars(params.get("max_stars")),
        max_rounds=max_rounds,
        stop_when_daily_full=params.get("stop_when_daily_full") is True,
        screenshots=screenshots,
        mask_uid=params.get("miracle_feast_screenshot_mask_uid") is not False,
    )


class _AccountSource(Protocol):
    def account_key(self) -> str | None: ...


class Account:
    """The account whose cooking record the task reads and writes: the UID on the screen, read
    when first needed from ``source`` (the recipe list or the stove; ``default_account_key`` when
    it does not read), its record of recipes, read once, and its inventory, read fresh each time
    (each round takes what it used off it)."""

    def __init__(self, source: _AccountSource):
        self._source = source
        self._key: str | None = None
        self._recipes: Mapping[str, Any] | None = None
        self._index: Any = None
        self._failed = False

    def key(self) -> str:
        """The account read off the screen; until one is read, the client's default, asked again
        each time (a first picture without the UID must not pin every later round to it)."""
        if self._key is None:
            from arrowpetit.agent.cuisine_record import default_account_key

            read = self._source.account_key()
            if read is None:
                return default_account_key()
            self._key = read
        return self._key

    def _recipe(self, name: str) -> Mapping[str, Any] | None:
        """The dish's entry in the record when it is recorded as learned (state ``unlocked``)."""
        from arrowpetit.agent.cuisine_record import CuisineRecordError, read_record

        if self._recipes is None:
            try:
                recipes = read_record(self.key()).get("recipes")
            except TaskStopped:
                raise
            except (CuisineRecordError, OSError, RuntimeError, ValueError):  # the screen still decides
                recipes = None
            self._recipes = recipes if isinstance(recipes, Mapping) else {}
        entry = self._recipes.get(name)
        return entry if isinstance(entry, Mapping) and entry.get("state") == "unlocked" else None

    def collected(self, name: str) -> bool | None:
        """The record's handbook collection has the dish. None when that is not known: the record
        keeps no collection (万象收藏 never synced) or cannot be read."""
        from arrowpetit.agent.cuisine_record import CuisineRecordError, read_record

        try:
            collected = read_record(self.key()).get("collected_recipes")
        except TaskStopped:
            raise
        except (CuisineRecordError, OSError, RuntimeError, ValueError):
            return None
        items = collected.get("items") if isinstance(collected, Mapping) else None
        return name in items if isinstance(items, list) else None

    def learned(self, name: str) -> bool:
        """The record has the dish as learned (a scan saw it cookable, or a cook taught it).
        待掌握 (proficiency 0) is unlocked in the list but never cooked, so it still needs exploring."""
        entry = self._recipe(name)
        if entry is None:
            return False
        tier = entry.get("proficiency")
        return not (isinstance(tier, int) and not isinstance(tier, bool) and tier == 0)

    def proficiency(self, name: str) -> int | None:
        """The dish's proficiency in the record (0 待掌握 to 4 完美); None when it is not recorded
        as unlocked with a tier, or the record cannot be read."""
        from arrowpetit.agent.cuisine_record import PROFICIENCY_LEVELS

        entry = self._recipe(name)
        if entry is None:
            return None
        tier = entry.get("proficiency")
        return tier if isinstance(tier, int) and not isinstance(tier, bool) and tier in PROFICIENCY_LEVELS else None

    def _material(self, name: str, rank: int | None) -> str | None:
        from arrowpetit.agent.cuisine_record import MaterialIndex

        if self._index is None:
            self._index = MaterialIndex.load()
        material = self._index.material_id(name, rank if rank is not None else -1)
        return None if material is None else str(material)

    def stock(self, name: str, rank: int | None = None) -> int | None:
        """``name``'s count in the inventory record, every star level together (a partial scan's
        carried count when it has no new one); None when the record has none or cannot be read."""
        from arrowpetit.agent.cuisine_record import CuisineRecordError, read_record

        material = self._material(name, rank)
        if material is None:
            return None
        try:
            inventory = read_record(self.key()).get("inventory")
        except TaskStopped:
            raise
        except (CuisineRecordError, OSError, RuntimeError, ValueError):
            return None
        if not isinstance(inventory, Mapping):
            return None
        for table in (inventory.get("items"), inventory.get("carried")):
            counts = table.get(material) if isinstance(table, Mapping) else None
            if isinstance(counts, list) and counts and all(
                    isinstance(count, int) and not isinstance(count, bool) for count in counts):
                return sum(counts)
        return None

    def supply(self, slot: FreeSlot, keep: Mapping[str, Reserve], max_stars: int) -> bool | None:
        """Whether the inventory record has a unit ``slot`` may take: one of its candidates at
        one of its ranks, a star level in range, beyond what ``keep`` leaves. False only when a
        whole-list scan shows none and no stack it could not read might be one; None when the
        record cannot tell."""
        every = True
        for name in slot.candidates:
            units, sure = self._units(name, slot.ranks, keep.get(name) or Reserve(), max_stars)
            if any(units.values()):
                return True
            every = every and sure
        return False if every else None

    def units(self, name: str, reserve: Reserve, max_rank: int, max_stars: int) -> tuple[dict[int, int], bool]:
        """The units of ``name`` the inventory record knows a chosen slot may take, at a quality up to
        ``max_rank`` and beyond what ``reserve`` leaves, by star level (all under 0 without levels, or
        with a reserve of every level together), and whether there are surely no more: not when
        nothing was scanned whole, or a stack the scan could not read may be one of them."""
        return self._units(name, tuple(range(max_rank + 1)), reserve, max_stars)

    def _units(self, name: str, ranks: Sequence[int], reserve: Reserve,
               max_stars: int) -> tuple[dict[int, int], bool]:
        from arrowpetit.agent.cuisine_record import MAX_STARS, CuisineRecordError, MaterialIndex, read_record

        try:
            inventory = read_record(self.key()).get("inventory")
        except TaskStopped:
            raise
        except (CuisineRecordError, OSError, RuntimeError, ValueError):
            return {}, False
        if not isinstance(inventory, Mapping) or inventory.get("coverage") == "partial":
            return {}, False
        items = inventory.get("items")
        if not isinstance(items, Mapping) or not items:
            return {}, False
        unread = [entry for entry in inventory.get("unresolved") or [] if isinstance(entry, Mapping)]
        if self._index is None:
            self._index = MaterialIndex.load()
        sure = bool(self._index.materials(name))
        found: dict[int, int] = {}
        for material, rank in self._index.materials(name):
            if rank not in ranks:
                continue
            if any(str(entry.get("material")) == str(material) if entry.get("material") is not None
                   else entry.get("rank") in (None, rank) for entry in unread):
                sure = False
            counts = items.get(str(material))
            if not isinstance(counts, list) or not all(
                    isinstance(count, int) and not isinstance(count, bool) for count in counts):
                continue
            if len(counts) == MAX_STARS:
                levels = [(stars, counts[stars - 1]) for stars in range(1, MAX_STARS + 1)
                          if reserve.allows(stars, max_stars)]
            else:
                levels = [(0, sum(counts))] if reserve.allows(0, max_stars) else []
            usable = {stars: max(0, count - reserve.kept(stars)) for stars, count in levels}
            if reserve.total:
                usable = {0: max(0, min(sum(usable.values()), sum(counts) - reserve.total))}
            for stars, count in usable.items():
                found[stars] = found.get(stars, 0) + count
        return found, sure

    def record_stock(self, dish: FreeDish, max_stars: int) -> dict[Stack, int] | None:
        """The inventory record's units ``dish`` may take: each candidate at its slots' ranks, at
        a star level in range (an ingredient's reserve may set its own). None when the record cannot
        plan on its own: no whole-list scan. Left out, so that the plan never takes them from the
        record: a candidate it has no material for (the scan could not have named it either), and
        a candidate with units to keep (a unit placed is never counted again, ``counts=False``, so a
        record ahead of the bag would eat into what the reserve keeps). When what is left cannot
        fill the dish, the macro reads the list instead. Stacks the scan left unread are not
        counted: the plan takes what the record knows is there, the cheapest of that (a stack left
        unread can only make the record count less than the bag holds). A free cooking dish takes
        hundreds of candidates, so one of them unknown must not send every cook through the list."""
        from arrowpetit.agent.cuisine_record import MAX_STARS, CuisineRecordError, MaterialIndex, read_record

        try:
            inventory = read_record(self.key()).get("inventory")
        except TaskStopped:
            raise
        except (CuisineRecordError, OSError, RuntimeError, ValueError):
            return None
        if not isinstance(inventory, Mapping) or inventory.get("coverage") == "partial":
            return None
        items = inventory.get("items")
        if not isinstance(items, Mapping) or not items:
            return None
        if self._index is None:
            self._index = MaterialIndex.load()
        stock: dict[Stack, int] = {}
        for name in dict.fromkeys(name for slot in dish.slots for name in slot.candidates):
            ranks = {rank for slot in dish.slots if name in slot.candidates for rank in slot.ranks}
            materials = self._index.materials(name)
            reserve = dish.reserve(name)
            if not materials or reserve.total > 0 or any(reserve.keep):
                continue  # unknown, or units to keep: only the screen can say what may be taken
            for material, rank in materials:
                counts = items.get(str(material))
                if rank not in ranks or counts is None:
                    continue
                if not isinstance(counts, list) or not 1 <= len(counts) <= MAX_STARS:
                    return None
                values = [count for count in counts if isinstance(count, int) and not isinstance(count, bool)]
                if len(values) != len(counts):
                    return None
                levels = [(0, values[0])] if len(values) == 1 else list(enumerate(values, start=1))
                for stars, count in levels:
                    if count > 0 and reserve.allows(stars, max_stars):
                        stock[Stack(rank, stars, name)] = count
        return stock

    def update_stock(self, surveys: Mapping[str, Survey], log: Callable[[str], None]) -> None:
        """Record the raw counts we actually read, before reserves and consumption."""
        from arrowpetit.agent.cuisine_record import CuisineRecordError, merge_inventory_levels

        if not surveys:
            return
        totals: dict[tuple[str, int], int] = {}
        incomplete: set[tuple[str, int]] = set()
        for name, survey in surveys.items():
            if not survey.complete:
                continue
            for stars, rank, count in survey.stacks:
                material = self._material(name, rank)
                if material is None or (not stars and name in self._starred):
                    continue  # an in-use badge can hide the star marks
                key = material, stars
                if count is None:
                    incomplete.add(key)
                else:
                    totals[key] = totals.get(key, 0) + count
        # Never replace a previous reading with a partial sum, in either scan order.
        levels: dict[str, dict[int, int]] = {}
        for (material, stars), count in totals.items():
            if (material, stars) not in incomplete:
                levels.setdefault(material, {})[stars] = count
        if not levels:
            return
        try:
            merge_inventory_levels(self.key(), levels)
        except TaskStopped:
            raise
        except (CuisineRecordError, OSError, RuntimeError, ValueError) as error:
            log(f"选料盘点未能写入库存记录：{error}")
            return
        log(f"已按选料盘点更新 {len(levels)} 种食材的库存。")

    @cached_property
    def _starred(self) -> frozenset[str]:
        return Recipes.load().starred

    def consume(self, used: Sequence[Used], log: Callable[[str], None]) -> list[str]:
        """Take ``used`` off the inventory record (``cuisine_record.consume_inventory``). An
        ingredient without a count there, or a record that cannot be written, is said once.
        Returns the names of the ingredients taken off (none when the record was not written)."""
        from arrowpetit.agent.cuisine_record import CuisineRecordError, consume_inventory

        by_material: dict[str, dict[int, int]] = {}
        names: dict[str, str] = {}
        for use in used:
            material = self._material(use.name, use.rank)
            if material is None:
                continue
            names[material] = use.name
            levels = by_material.setdefault(material, {})
            level = use.stars or 0
            levels[level] = levels.get(level, 0) + use.units
        if not by_material:
            return []
        try:
            missing = consume_inventory(self.key(), by_material)
        except TaskStopped:
            raise
        except (CuisineRecordError, OSError, RuntimeError, ValueError) as error:
            if not self._failed:
                self._failed = True
                log(f"用掉的食材没能记进库存记录：{error}")
            return []
        if missing:
            log("库存记录里没有" + "、".join(f"「{names[material]}」" for material in missing) + "的数量，没有扣。")
        return [names[material] for material in by_material if material not in missing]


def _recorder(known: Account, data: UnlockData, stove: StoveMacros) -> Callable[[str, bool], None]:
    """Writes a dish the game knows into the account record: a free-cooking dish into the
    handbook collection, any other as learned."""
    from arrowpetit.agent.cuisine_record import mark_collected, mark_unlocked

    def record(name: str, explored: bool) -> None:
        recipe = data.recipes.get(name)
        if recipe is not None and recipe.category == FREE_ONLY:
            if not mark_collected(known.key(), [name]):
                stove.log(f"料理记录还没有图鉴收集（没同步过万象收藏），「{name}」没有记进去。")
            return
        mark_unlocked(known.key(), [name], explored=explored)

    return record


def _free_cooker(free: FreeCookMacros, stove: StoveMacros, account: Account) -> FreeCooker:
    """自动做菜 of the dishes made only in free cooking, over the account record."""
    data = UnlockData.load()
    return FreeCooker(free, data, stove.log, collected=account.collected, supply=account.supply,
                      stock=account.record_stock, consume=account.consume, record=_recorder(account, data, stove))


def _unlocker(catalog: RecipeCatalogMacros, free: FreeCookMacros, stove: StoveMacros,
              account: Account | None = None) -> Unlocker:
    """The 探索 step, writing each dish it finds learned into the account record read off the screen."""
    known = account or Account(catalog)

    data = UnlockData.load()
    record = _recorder(known, data, stove)

    return Unlocker(catalog, free, stove, data, record, learned=known.learned, supply=known.supply,
                    collected=known.collected, stock=known.record_stock)


class KitchenParts(Protocol):
    """What the task works with (``wiring.cooking.Kitchen``): the cooking screen, and the recipe
    list and free cooking, which are built only when a plan asks for them."""

    @property
    def stove(self) -> StoveMacros: ...

    @property
    def catalog(self) -> RecipeCatalogMacros: ...

    @property
    def free(self) -> FreeCookMacros | None: ...


def auto_cook_task(kitchen: KitchenParts, params: Mapping[str, Any],
                   read_groups: Callable[[], Mapping[str, IngredientGroup]] = dict) -> bool:
    """The task ``arrowpetit.next.auto_cook`` (registered in ``next.wiring``). The selected dish
    uses only ``kitchen.stove``; a plan also takes the recipe list and, for entries to unlock
    first and dishes made only in free cooking, free cooking. ``read_groups`` gives the user's
    ingredient groups; it is only asked when the plan names one. True when the task completed:
    every run ended done or skipped by the rules (``completed``)."""
    stove = kitchen.stove
    errors: list[str] = []  # values that are there but wrong: nothing is done with them
    settings = settings_from(params, errors)
    recipes = Recipes.load()
    raw_reserve = _option_json(params.get("reserve"))
    if raw_reserve is _UNREADABLE or not (raw_reserve is None or isinstance(raw_reserve, (str, Mapping))):
        # The reserve keeps ingredients from being used up: never cook without it.
        stove.log("「单独保留」的内容读不出来，没有做菜。请在任务选项里清空「单独保留」后重新添加。")
        return False
    keep, notes = parse_reserve(raw_reserve, recipes, errors=errors)
    if isinstance(raw_reserve, str) and notes:
        # Plain text the reserve could not read may be an ingredient meant to be kept.
        for note in notes[:20]:
            stove.log(note)
        stove.log("「单独保留」里有读不出的内容，为免用掉要保留的食材，没有做菜。")
        return False
    raw_plan = _option_json(params.get("plan"))
    if raw_plan is _UNREADABLE or isinstance(raw_plan, Mapping):
        # A list was asked for but cannot be read: do not fall back to the selected dish.
        stove.log("菜谱清单的内容读不出来，没有做菜。请在任务选项里清空菜谱清单后重新添加。")
        return False
    if isinstance(raw_plan, list) and raw_plan:
        # A disabled row must not depend on a group that may since have been deleted.
        active = [item for item in raw_plan if not _skip_dish(item)]
        if not active and not errors:
            stove.log("清单中的菜品均为 0 份，已全部跳过。")
            return True
        raw_plan = active
    try:
        stored = read_groups() if needs_stored(raw_plan) else {}
    except IngredientGroupError as error:
        # Without them a slot would be left to the game: never cook with other ingredients.
        stove.log(f"清单里用到了食材组，但{error}没有做菜。")
        return False
    plan, unknown = parse_plan(raw_plan, recipes, settings.max_portions, keep=keep, notes=notes, errors=errors,
                               groups=Groups(recipes.materials, recipes.tags, stored))
    if errors:
        # Checked before anything is done in the game: a wrong count or star level could cook
        # more than meant.
        for error in errors[:20]:
            stove.log(error)
        stove.log("任务选项里有不合法的数量或星级，没有做菜。请在任务选项里改正后重新运行。")
        return False
    plan, legacy = only_explore_when_asked(plan, params.get("explore") is True)
    if legacy:
        stove.log("菜谱清单里有旧版「只解锁」的条目，新版只在工作台「自动探索」页签里探索，已去掉："
                  + "、".join(legacy[:10]))
    if unknown:
        stove.log("菜谱清单里这些名字不是菜谱，已忽略：" + "、".join(unknown[:10]))
    for note in notes[:20]:
        stove.log(note)
    if not plan and not _empty_plan(raw_plan):
        # A list was given and none of it can be cooked: never cook the selected dish instead.
        stove.log("菜谱清单里没有能做的菜，没有做菜。" + ("请在任务选项里重新选菜。" if legacy else "请检查清单里的菜名。"))
        return False
    log_reserve(stove.log, keep, plan)
    from arrowpetit.agent.telemetry import record_task_metrics

    last: list[str] = []  # the latest progress line, for the log when the task is stopped

    def shown(show: Callable[..., None]) -> Callable[..., None]:
        def update(text: str, *args: Any, **kwargs: Any) -> None:
            last[:] = [text.replace("\n", "，")]
            show(text, *args, **kwargs)
        return update

    t = CookingText.load()
    settings = replace(settings, text=t)
    with stove.overlay() as overlay:
        show = shown(overlay)
        if not plan:
            try:
                run = run_single(stove, show, settings, Account(stove))
            except TaskStopped:
                stove.log("自动做菜已停止" + (f"（{last[0]}）" if last else "") + "。")
                raise
            done = completed([run.stop_reason])
            summary = (f"自动做菜{'结束' if done else '未完成'}：{_done(run, settings.max_portions)}，"
                       f"{STOP_TEXT.get(run.stop_reason, run.stop_reason)}。")
            stove.log(summary)
            if t.words:
                summary = " · ".join([t("自动做菜"), t("结束" if done else "未完成"),
                                      _done(run, settings.max_portions, t=t),
                                      t.detail(STOP_TEXT.get(run.stop_reason, run.stop_reason))])
            show(summary)
            record_task_metrics(rounds=run.rounds, stop_reason=run.stop_reason, hq_cancels=run.hq_cancels,
                                hq_confirms=run.hq_confirms, esc_presses=run.esc_presses,
                                quantity_clicks=run.quantity_clicks, escape_fallbacks=run.escape_fallbacks,
                                portions=run.portions, max_portions=settings.max_portions,
                                max_rounds=settings.max_rounds,
                                max_quality=settings.max_quality,
                                auto_max_batch=settings.auto_max)
            return done
        if not stove.ready:
            stove.log("缺少自动做菜识别模板（resource/image/cooking/cook_*.png），任务无法启动。")
            return False
        stove.log(f"自动做菜按清单做 {len(plan)} 道菜"
                  f"（{QUALITY_DESC.get(settings.max_quality, '')}{_stars_desc(settings.max_stars)}）。")
        catalog = kitchen.catalog
        account = Account(catalog)
        exploring = any(entry.unlock for entry in plan)
        free_only = any(recipes.category.get(entry.recipe) == FREE_ONLY for entry in plan)
        free = kitchen.free if exploring or free_only else None
        unlocker = _unlocker(catalog, free, stove, account) if free is not None and exploring else None
        free_cooker = _free_cooker(free, stove, account) if free is not None and free_only else None
        result = PlanResult(lines=[])
        try:
            run_plan(catalog, stove, show, settings, plan, recipes, result, unlocker=unlocker, keep=keep,
                     proficiency=account.proficiency, account=account, free_cooker=free_cooker)
        except MacroFailed as error:
            stove.log(f"自动做菜未完成：{error}")
            mode = t("自动探索" if exploring else "自动做菜")
            title = f"{mode} · {t('未完成')}" if t.words else f"{mode}未完成"
            show(f"{title}\n{t.detail(str(error))}")
            return False
        except TaskStopped:
            done = "\n".join(result.lines or [])
            stove.log("自动做菜已停止" + (f"（{last[0]}）" if last else "") + "。" + (f"\n{done}" if done else ""))
            raise
        lines = result.lines or []
        finished = completed(result.endings)
        if not result.rounds and not exploring:
            # A refusal can be skipped to try another recipe. Reaching the reserve is a normal end.
            if "ingredient_choice_failed" in result.endings:
                finished = False
                result.stop_reason = result.stop_reason or "ingredient_choice_failed"
            elif "ingredients_exhausted" in result.endings:
                result.stop_reason = result.stop_reason or "ingredients_exhausted"
        summary = (f"自动做菜{'结束' if finished else '未完成'}：共 {result.rounds} 轮"
                   + (f"，探索成功 {result.unlocked} 道" if unlocker else "") + "。")
        stove.log(summary + "\n" + "\n".join(lines))
        if t.words:
            parts = [t("自动探索" if exploring else "自动做菜"), t("结束" if finished else "未完成"),
                     t("共 {n} 轮", n=result.rounds)]
            if unlocker:
                parts.append(t("探索成功 {n} 道", n=result.unlocked))
            show("\n".join([" · ".join(parts), *result.overlay_lines[-6:]]))
        else:
            show(summary + "\n" + "\n".join(lines[-6:]))
        record_task_metrics(rounds=result.rounds, stop_reason=result.stop_reason or "plan_done",
                            plan_dishes=len(plan), max_quality=settings.max_quality,
                            unlocked=result.unlocked if unlocker else None)
    return finished
