"""性价比做饭: cook the selected dish from the ingredients whose sale price rounds up the most (#1001).

A dish at 完美 sells for the sum of its ingredients' resale prices × 1.2, rounded for each dish. Which
ingredients go together therefore decides up to 0.4 more or less a dish; ``cooking_value_plan`` has
the arithmetic. The task reads what the bag holds of everything the dish's slots take (each tab of the slot
list once), then cooks one combination after the other, the best rounding first and never one
ingredient in two slots, until none is left that adds as much as 凑整要求 asks for or the portions
are made.

What may be used: the qualities of 食材品质范围 and the star levels of 可用星级, less what 每种食材保留几个
keeps of each ingredient at each star level. Fruit, vegetables, fish and flowers each are open up to
a tier (水果放开到 and the like, ``allowed``): the harder ones to come by stay in the bag. Every slot
is a chosen one, so 自动做菜's own steps do the cooking (``cook_dish``): a slot is filled through its
list, and nothing is cooked while one shows another ingredient than the chosen one, a quality out of
range or a batch that does not read.

The stock is one reading, less what the rounds since used. It can only be short of what is there
(a stack in a slot can hide its stars, a count may not read), so the lists are read once more
before the task says that nothing is left. A stack that is not counted is not forgotten: the game may
refill a slot from it (``Pantry.read``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from arrowpetit.agent.cooking_text import CookingText
from arrowpetit.agent.cuisine_catalog import Material, Tier, load_catalog, load_tiers
from arrowpetit.agent.next.l3 import STAR_LEVELS, CookRun, MacroFailed, Reserve, SlotChoice, SlotPlan, StoveMacros
from arrowpetit.agent.next.l3.cooking_slots import Survey
from arrowpetit.agent.task_control import TaskStopped

from .cooking_auto_cook import (
    STOP_TEXT,
    STOPPED,
    Account,
    KitchenParts,
    Recipes,
    Settings,
    cook_dish,
    outcome,
    settings_from,
)
from .cooking_unlock import LISTED, QUALITY_RANK
from .cooking_value_plan import Combo, Unit, best, only_choice, schedule, signed

TASK = "性价比做饭"
PERFECT = 4  # proficiency 完美: × 1.2. The levels below it sell for × 1, × 1.1 and × 1.15
LEAST = {"best": 4, "good": 2, "even": 0}  # 凑整要求: the least the rounding is to add, in tenths
LOOSER = {"good": "+0.2 及以上", "even": "不少卖就做"}  # its choices below 只做 +0.4, as the option names them
# What each kind of ingredient is open to when the task does not say (a tier of ``load_tiers``).
OPEN_TO = {"fruit": "tree", "vegetable": "crop", "fish": "home", "flower": "shop"}
KIND_NAMES = {"fruit": "水果", "vegetable": "蔬菜", "fish": "鱼和海鲜", "flower": "花"}
NO_PAIR = "no_pair"
NO_PAIR_TEXT = "没有划算的搭配了"
MISSES = 3  # combinations in a row the slots could not be filled with: the reading must be wrong
PLAN_LINES = 20  # combinations of the plan the log names
NAMES = 6  # ingredients of a slot the log names
QUALITY_NAMES = ("白色", "蓝色", "紫色", "金色")


@dataclass
class Takings:
    """What was cooked, and what it brings in."""

    rounds: int = 0
    portions: int = 0
    worth: int = 0  # what the ingredients sell for, those from the shop what they cost
    sale: int = 0  # what the dishes sell for
    extra: int = 0  # what the rounding adds to that, in tenths
    bought: bool = False  # some of them came from the shop

    def add(self, combo: Combo, portions: int, rounds: int = 0) -> None:
        self.rounds += rounds
        self.portions += portions
        self.worth += combo.cost * portions
        self.sale += combo.sale * portions
        self.extra += combo.rounding * portions
        self.bought = self.bought or any(unit.bought for unit in combo.units)

    @property
    def gained(self) -> str:
        """What the rounding brought in. The 20% on top of the ingredients comes with 完美, whatever goes
        in, so it is not counted as a gain."""
        return signed(self.extra).removeprefix("+")

    def describe(self) -> str:
        value = "食材成本（肉、蛋、奶按买价，其余按回收价）" if self.bought else "食材回收价"
        return (f"{self.portions} 份，{value}共 {self.worth} 碎钱，成品共卖 {self.sale} 碎钱，"
                f"凑整多赚 {self.gained}")


def allowed(names: Sequence[str], tiers: Mapping[str, Tier], limits: Mapping[str, int]) -> tuple[list[str], bool]:
    """Which of a slot's ``names`` may go in: those as easy to come by as the ``limits`` say (the
    level each kind is open to). A slot that takes none of them gets the easiest of what it does
    take, for the dish cannot be made without, and the second value is True. 肉, 蛋 and 奶 are of no
    kind: they cost five times what they sell for and only go where nothing else does."""
    ranked = [name for name in names if name in tiers]
    within = [name for name in ranked if tiers[name].level <= limits[tiers[name].kind]]
    if within or not ranked:
        return within or list(names), False
    easiest = min(tiers[name].level for name in ranked)
    return [name for name in ranked if tiers[name].level == easiest], True


class Pantry:
    """What the bag holds for one dish: the units each slot may take (``slots``), how many of each
    may still be used (``stock``), and the reading of the lists behind it (``readings``), which
    ``cook_dish`` finds the stacks by. ``keep`` is how many to leave of each unit, ``limits`` the
    level each kind of ingredient is open to, and ``beyond`` what goes in the slots that take nothing
    within them."""

    def __init__(self, recipes: Recipes, materials: Mapping[str, Material], dish: str, *,
                 keep: int, max_rank: int, max_stars: int, limits: Mapping[str, int]):
        self._keep, self._max_rank, self._max_stars, self._quality = keep, max_rank, max_stars, recipes.quality
        self.names = [tuple(dict.fromkeys(names)) for names in recipes.slots.get(dish, ())]
        self.twice = only_choice(self.names)
        self.beyond: dict[int, list[str]] = {}
        tiers = {name: tier for steps in load_tiers().values() for tier in steps for name in tier.names}
        slots: list[tuple[Unit, ...]] = []
        for index, names in enumerate(self.names):
            usable = [name for name in names if name in materials and recipes.quality[name] <= max_rank]
            usable, forced = allowed(usable, tiers, limits)
            if forced:
                self.beyond[index] = usable
            units = []
            for name in usable:
                prices, tier = materials[name].sell_prices, tiers.get(name)
                for stars, price in zip(STAR_LEVELS, prices) if name in recipes.starred else [(0, prices[0])]:
                    if stars <= max_stars:
                        units.append(Unit(price, name, stars, tier.level if tier else 1, materials[name].buy_price or 0))
            slots.append(tuple(units))
        self.slots = tuple(slots)
        # The lists are read with every ingredient a slot may take, those with stars apart from the others.
        self._lists = []
        for index, units in enumerate(self.slots):
            tabs = tuple((name, recipes.tab(name)) for name in self.names[index])
            for starred in (True, False):
                names = tuple(dict.fromkeys(unit.name for unit in units if bool(unit.stars) == starred))
                if names:
                    self._lists.append(SlotChoice(index, names[0], self.names[index], tabs, others=names[1:],
                                                  require_stars=starred))
        self.readings: dict[str, Survey] = {}
        self.stock: dict[Unit, int] = {}

    def _held(self, unit: Unit) -> Reserve:
        """Holds a slot to ``unit``: its star level alone, less what is to be left of it and the stacks
        whose count does not read."""
        none, one, two, three = (self._keep if stars == unit.stars else 0 for stars in (0, *STAR_LEVELS))
        return Reserve((none, one, two, three), (unit.stars,) if unit.stars else None, unread=True)

    def read(self, stove: StoveMacros, account: Account) -> None:
        """Read the tabs of the slot list that hold the ingredients, once each. A stack whose count
        does not read is not used, and one in another colour than the ingredient's quality counts as
        such: it should hold something else, which the slot may not even take. Both stay in the
        readings, for either may be the lowest star level, which the game refills a slot from
        (``Survey.lowest``). When a badge covers the stars of a stack and they could not be told, the
        ingredient gets no reading: what is seen of it is planned with, and its slot reads the list
        itself, once the badge is gone."""
        if stove.slots is None:
            raise MacroFailed("缺少食材图标，无法指定食材")
        stove.log("检查所用食材的库存。")
        units = {unit for units in self.slots for unit in units}
        readings = stove.slots.survey_selected(self._lists, {unit.name for unit in units},
                                               {unit.name for unit in units if not unit.stars})
        quality, unread = self._quality, 0
        for name, reading in readings.items():
            for _, rank, count in reading.stacks:
                if rank != quality[name]:
                    stove.log(f"有一格认成了「{name}」，底色却是{QUALITY_NAMES[rank]}，和它的品质（{QUALITY_NAMES[quality[name]]}）"
                              "对不上，不用这一格。")
                elif count is None:
                    unread += 1
        readings = {name: replace(reading, stacks=tuple(
            (stars, rank, count if rank == quality[name] else None) for stars, rank, count in reading.stacks))
            for name, reading in readings.items()}
        account.update_stock(readings, stove.log)
        if unread:
            stove.log(f"有 {unread} 格食材的数量没读出来，先不用它们。")
        self.stock = {unit: sum(readings[unit.name].available(
            self._held(unit), self._max_rank, self._max_stars).values()) for unit in units if unit.name in readings}
        self.readings.clear()
        self.readings.update((name, reading) for name, reading in readings.items() if reading.complete)

    def choices(self, combo: Combo) -> list[SlotChoice]:
        """``combo`` as the ingredients chosen for the slots."""
        tabs = {choice.index: choice.tabs for choice in self._lists}
        return [SlotChoice(index, unit.name, self.names[index], tabs[index], self._held(unit),
                           require_stars=bool(unit.stars)) for index, unit in enumerate(combo.units)]

    def used(self, combo: Combo, portions: int, spent: Sequence[int] = ()) -> None:
        """Take ``portions`` of ``combo`` off the stock, and all of what the list had no more of (the
        slots ``spent``). ``cook_dish`` counts the readings down too, but only by what it could read
        off the slots, and that must not let the next round into what is to be left. The
        slots were filled anew, so which stacks they showed when the lists were read is forgotten."""
        for unit in combo.units:
            self.stock[unit] = max(0, self.stock[unit] - portions)
        for index in spent:
            self.stock[combo.units[index]] = 0
        self.readings.update({name: replace(reading, badge=None) for name, reading in self.readings.items()
                              if reading.badge is not None})


@dataclass
class Board:
    """The overlay: the dish, what goes in, what was made, and the step under way."""

    show: Callable[..., None]
    text: CookingText
    title: str
    target: int = 0
    preview: bool = False
    combo: Combo | None = None

    def update(self, takings: Takings, step: str = "") -> None:
        t, lines = self.text, [self.title]
        if self.combo is not None:
            units = " + ".join(t(unit.name) + (f" {unit.stars}★" if unit.stars else "") for unit in self.combo.units)
            lines.append(f"{units} → {self.combo.sale}（{signed(self.combo.rounding)}）")
        if takings.portions:
            made = t("能做 {n} 份" if self.preview else "已做 {n}/{target} 份" if self.target else "已做 {n} 份",
                     n=takings.portions, target=self.target)
            lines.append(f"{made} · " + t("凑整多赚 {extra}", extra=takings.gained))
        self.show("\n".join([*lines, step] if step else lines))


def cook_combinations(stove: StoveMacros, pantry: Pantry, account: Account, settings: Settings, least: int,
                      takings: Takings, board: Board) -> tuple[str, str]:
    """Cook the best combination there is (``cooking_value_plan.best``) for the portions it says, then
    the next one. One that could not be put in the slots is left out. When none is left, or
    ``MISSES`` in a row failed, the lists are read again and all may be tried once more, unless
    nothing was cooked since. Returns why it ended and, for some reasons, the detail."""
    current: tuple[Unit, ...] = ()
    held: Sequence[SlotPlan] = ()  # the slots as the combination before left them
    skip: set[tuple[Unit, ...]] = set()
    misses, detail = 0, ""
    read_at = 0  # portions made when the lists were read last
    while True:
        if stove.stopped:
            raise TaskStopped(STOPPED)
        left = settings.max_portions - takings.portions
        if settings.max_portions and left <= 0:
            return "portions_reached", ""
        combo = None if misses >= MISSES else best(pantry.slots, pantry.stock, least=least, twice=pantry.twice,
                                                   current=current, skip=skip)
        if combo is None:
            if takings.portions == read_at:
                return ("ingredient_choice_failed", detail) if misses else (NO_PAIR, "")
            misses, read_at = 0, takings.portions
            skip.clear()
            board.combo = None
            board.update(takings, settings.text("检查所用食材的库存"))
            stove.log("读到的库存里没有能做的搭配了，再看一遍有没有漏掉的。")
            pantry.read(stove, account)
            held = ()
            continue
        portions = min(combo.portions, left) if settings.max_portions else combo.portions
        if set(combo.units) != set(current):
            stove.log(f"现在做 {combo.describe()}，{portions} 份。")
        board.combo = combo
        board.update(takings)
        noted = CookRun()

        def progress(run: CookRun, combo: Combo = combo, noted: CookRun = noted) -> None:
            takings.add(combo, run.portions - noted.portions, run.rounds - noted.rounds)
            noted.portions, noted.rounds = run.portions, run.rounds
            board.update(takings)

        run = cook_dish(stove, settings, portions, progress, wait_for_menu=False, choices=pantry.choices(combo),
                        stage=lambda step: board.update(takings, step), bar_expected=True, account=account,
                        slot_names=pantry.names, selected=pantry.readings, held=held)
        held = run.plans
        pantry.used(combo, run.portions, run.spent)
        current = combo.units if run.portions else ()
        misses = 0 if run.portions else misses + 1
        detail = run.notes[-1] if run.notes else ""
        if run.stop_reason == "portions_reached" or run.spent:
            continue
        if run.stop_reason not in ("ingredient_choice_failed", "ingredients_exhausted"):
            return run.stop_reason, detail
        skip.add(combo.key)
        stove.log("这种搭配没放好，先不做它了。")


def _short_slot(recipes: Recipes, names: Sequence[str], index: int, max_rank: int) -> str:
    """Why slot ``index`` has nothing to choose from."""
    lowest = min((recipes.quality[name] for name in names if name in recipes.quality), default=0)
    if lowest > max_rank:
        return f"第 {index + 1} 格至少要用{QUALITY_NAMES[lowest]}食材，超出了「食材品质范围」"
    return f"第 {index + 1} 格能放的食材没有价格资料"


def _some(names: Sequence[str]) -> str:
    """``names`` for the log, the first few of many."""
    return "、".join(names[:NAMES]) + (f" 等 {len(names)} 种" if len(names) > NAMES else "")


def _stock_text(pantry: Pantry) -> str:
    """What there is for each slot, the most first: why nothing goes together."""
    lines = []
    for index, units in enumerate(pantry.slots, 1):
        there = sorted((unit for unit in units if pantry.stock.get(unit, 0)), key=lambda unit: -pantry.stock[unit])
        lines.append(f"第 {index} 格：" + (_some([f"{unit} × {pantry.stock[unit]}" for unit in there]) or "没有"))
    return "放开的食材里能用的：\n" + "\n".join(lines)


def _count(value: Any) -> int | None:
    """A whole number of 0 or more, as a number or its digits; None for anything else."""
    text = str(value).strip()
    return int(text) if text.isascii() and text.isdecimal() else None


def _plan_text(plan: Sequence[Combo], limit: int) -> str:
    """The whole plan for the log: what it comes to, then its combinations in the order they are cooked."""
    total = Takings()
    for combo in plan:
        total.add(combo, combo.portions)
    lines = [f"{index}. {combo.describe()}× {combo.portions} 份" for index, combo in enumerate(plan[:PLAN_LINES], 1)]
    if len(plan) > PLAN_LINES:
        lines.append(f"……还有 {len(plan) - PLAN_LINES} 种搭配")
    return "\n".join([f"搭配方案{'' if limit else '（做到没有划算的搭配为止）'}：{len(plan)} 种搭配，共 {total.describe()}。", *lines])


def _say_looser(stove: StoveMacros, pantry: Pantry, least: int) -> None:
    """Nothing is left at ``least``: say how many portions the looser choices of 凑整要求 would still
    make, each that adds some to the one before."""
    looser = [wish for wish in LOOSER if LEAST[wish] < least]
    more, made = [], 0
    for wish in looser:
        plan = schedule(pantry.slots, pantry.stock, least=LEAST[wish], twice=pantry.twice)
        count = sum(combo.portions for combo in plan)
        if count > made:
            more.append(f"放宽到「{LOOSER[wish]}」还能做 {count} 份")
            made = count
    if looser:
        stove.log("「凑整要求」" + ("，".join(more) or "放宽了也没有能做的搭配") + "。")


def value_cook_task(kitchen: KitchenParts, params: Mapping[str, Any]) -> bool:
    """The task ``arrowpetit.next.value_cook`` (registered in ``next.wiring``): the dish selected at the
    stove, which has to be at 完美. With ``preview`` it only reads the lists and says what it would
    cook. True when it did what was asked, also when the bag holds no such combination."""
    stove = kitchen.stove
    errors: list[str] = []  # values that are there but wrong: nothing is done with them
    settings = settings_from(params, errors)
    catalog = load_catalog()
    recipes = Recipes.load(catalog)
    wish = params.get("least", "best")
    if wish not in LEAST:
        errors.append(f"凑整要求「{wish}」认不出")
    keep = _count(params.get("keep", 0))
    if keep is None:
        errors.append(f"保留个数「{params.get('keep')}」不是 0 或正整数")
    limits: dict[str, int] = {}
    for kind, tiers in load_tiers().items():
        to = params.get(kind, OPEN_TO[kind])
        limits.update((kind, tier.level) for tier in tiers if tier.id == to)
        if kind not in limits:
            errors.append(f"「{KIND_NAMES[kind]}放开到」的「{to}」认不出")
    if errors or keep is None:
        for error in errors:
            stove.log(error)
        stove.log("任务选项里有不合法的内容，没有做菜。请在任务选项里改正后重新运行。")
        return False
    if not stove.ready:
        stove.log("缺少自动做菜识别模板（resource/image/cooking/cook_*.png），任务无法启动。")
        return False
    from arrowpetit.agent.telemetry import record_task_metrics

    t = CookingText.load()
    settings = replace(settings, text=t)
    preview = params.get("preview") is True
    least, max_rank = LEAST[wish], QUALITY_RANK[settings.max_quality]
    takings = Takings()
    with stove.overlay() as show:
        def end(text: str, *, done: bool) -> bool:
            """Say how the task ended, in the log and on the overlay."""
            stove.log(f"{TASK}{'结束' if done else '未完成'}：{text}。")
            board.title = " · ".join([t(TASK), t("结束" if done else "未完成")])
            board.combo = None
            board.update(takings, t.detail(text))
            return done

        board = Board(show, t, t(TASK), settings.max_portions, preview)
        board.update(takings, t("正在看选中的菜"))
        listed = {name for name, category in recipes.category.items() if category in LISTED}
        selected = kitchen.catalog.selected_dish(listed)
        if selected is None:
            return end("没有读到选中的菜，请在灶台打开菜谱列表、选中一道「完美」的菜再运行", done=False)
        dish, tier = selected
        account = Account(stove)
        if tier is None:
            tier = account.proficiency(dish)
        if tier != PERFECT:
            return end(f"「{dish}」" + ("的熟练度没读出来" if tier is None else "无法获取最佳收益，请先将熟练度提升至完美"),
                       done=False)
        materials = {material.name: material for material in catalog.materials.values() if material.sell_prices}
        pantry = Pantry(recipes, materials, dish, keep=keep, max_rank=max_rank, max_stars=settings.max_stars,
                        limits=limits)
        if not pantry.slots:
            return end(f"没有「{dish}」的槽位资料", done=False)
        for index, units in enumerate(pantry.slots):
            if not units:
                return end(_short_slot(recipes, pantry.names[index], index, max_rank), done=False)
        board.title = f"{t(TASK)} · {t(dish)}"
        board.update(takings, t("检查所用食材的库存"))
        stove.log(f"{TASK}已启动：「{dish}」，"
                  + (f"最多做 {settings.max_portions} 份" if settings.max_portions else "做到没有划算的搭配为止")
                  + f"，每份凑整至少 {signed(least)}" + (f"，每种食材的每个星级各留 {keep} 个" if keep else "") + "。")
        for index, names in pantry.beyond.items():
            stove.log(f"第 {index + 1} 格不收放开的食材，用它收的最容易得到的一档：{_some(names)}。")
        for unit in dict.fromkeys(unit for units in pantry.slots for unit in units if unit.bought):
            stove.log(f"「{unit.name}」按买价 {unit.bought} 碎钱一个算成本，算下来不赚的搭配不做。")
        try:
            pantry.read(stove, account)
            plan = schedule(pantry.slots, pantry.stock, least=least, twice=pantry.twice, limit=settings.max_portions)
            stove.log(_plan_text(plan, settings.max_portions) if plan else _stock_text(pantry))
            if preview:
                for combo in plan:
                    takings.add(combo, combo.portions)
                if not plan:
                    _say_looser(stove, pantry, least)
                return end("只看方案，没有做菜" if plan else NO_PAIR_TEXT, done=True)
            reason, detail = cook_combinations(stove, pantry, account, settings, least, takings, board)
        except MacroFailed as error:
            reason, detail = "ingredient_picker_failed", str(error)
        except TaskStopped:
            stove.log(f"{TASK}已停止" + (f"：「{dish}」做了 {takings.describe()}" if takings.portions else "") + "。")
            raise
        why = NO_PAIR_TEXT if reason == NO_PAIR else STOP_TEXT.get(reason, reason)
        if takings.portions:
            stove.log(f"「{dish}」做了 {takings.describe()}。")
        if reason == NO_PAIR:
            _say_looser(stove, pantry, least)
        finished = end(why + (f"（{detail}）" if detail else ""), done=reason == NO_PAIR or outcome(reason) == "done")
        record_task_metrics(rounds=takings.rounds, stop_reason=reason, portions=takings.portions,
                            max_portions=settings.max_portions, max_quality=settings.max_quality)
    return finished
