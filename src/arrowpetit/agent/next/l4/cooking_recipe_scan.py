"""扫描料理菜谱（重构版）: read every recipe card on the stove's recipe list into the account record.

Plan: recipe list → for each tab (简单, 招牌, 宴客, 秘制) → go to the top → click each card that is
not level-locked once to read its name → note its proficiency from the card → write the record.
Cards are only selected; nothing is cooked or explored.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from arrowpetit.agent.cooking_text import CookingText
from arrowpetit.agent.cuisine_catalog import CuisineCatalog, load_catalog
from arrowpetit.agent.cuisine_record import CuisineRecordError, apply_recipe_scan, default_account_key
from arrowpetit.agent.next.l3 import PENDING, RECIPE_TABS, MacroFailed, RecipeCatalogMacros, TabReading

PENDING_PROFICIENCY = 0  # 待掌握 in the record
TIER_NAMES = {0: "待掌握", 1: "入门", 2: "掌握", 3: "熟练", 4: "完美"}


def load_categories(catalog: CuisineCatalog | None = None) -> dict[str, list[str]]:
    """Record category → recipe ids (the ids are the Chinese names), from the game catalog."""
    categories: dict[str, list[str]] = {}
    for name, recipe in (catalog or load_catalog()).recipes.items():
        categories.setdefault(recipe.category, []).append(name)
    return categories


def _progress(label: str, index: int, reading: TabReading | None = None,
              t: CookingText = CookingText()) -> str:
    text = f"{t('扫描料理菜谱')} · {t(label)}（{index + 1}/{len(RECIPE_TABS)}）"
    if reading is not None:
        text += "\n" + t("已读 {n} 道菜", n=len(reading.tiers))
        if reading.counts:
            text += f" · {t('已掌握')} {reading.mastered}/{reading.counts[0]}"
    return text


def scan_recipes(macros: RecipeCatalogMacros, show: Callable[..., None],
                 categories: Mapping[str, Sequence[str]],
                 t: CookingText = CookingText()) -> tuple[str, int | None, list[TabReading]]:
    """Run the plan and return (account key, cooking level, one reading per tab). Raises ``MacroFailed``."""
    show(t("扫描料理菜谱 · 打开菜谱列表"))
    level = macros.enter_catalog()
    key = macros.account_key() or default_account_key()
    readings = []
    for index, (label, category) in enumerate(RECIPE_TABS):
        show(_progress(label, index, t=t))
        names = set(categories.get(category, ()))
        readings.append(macros.read_tab(index, names, lambda reading, label=label, index=index: show(_progress(label, index, reading, t))))
    return key, level, readings


def recipe_changes(readings: Sequence[TabReading], categories: Mapping[str, Sequence[str]],
                   ) -> tuple[dict[str, int | None], list[str], list[str]]:
    """(unlocked id → proficiency, locked ids, notes). A tab marks its unread recipes locked only
    when it was read to a seen end and its header count confirms every card that is not
    level-locked was read (``TabReading.complete``)."""
    unlocked: dict[str, int | None] = {}
    locked: list[str] = []
    notes: list[str] = []
    for reading in readings:
        for name, tier in reading.tiers.items():
            unlocked[name] = PENDING_PROFICIENCY if tier == PENDING else tier if isinstance(tier, int) else None
        if reading.complete:
            locked += [name for name in categories.get(reading.category, ()) if name not in reading.tiers]
        elif not reading.ended:
            notes.append(f"「{reading.label}」没有翻到列表底部，未读到的菜不改记录")
        elif reading.counts is None:
            notes.append(f"「{reading.label}」没有显示收集数，未读到的菜不改记录")
        else:
            notes.append(f"「{reading.label}」已掌握 {reading.mastered}/{reading.counts[0]}，"
                         f"有 {reading.missed} 张没读出菜名，未读到的菜不改记录")
    return unlocked, locked, notes


def _summary(readings: Sequence[TabReading], unlocked: Mapping[str, int | None], locked: Sequence[str],
             t: CookingText = CookingText()) -> str:
    tiers: dict[str, int] = {}
    for tier in unlocked.values():
        label = TIER_NAMES.get(tier, "熟练度未读清") if tier is not None else "熟练度未读清"
        tiers[label] = tiers.get(label, 0) + 1
    parts = "、".join(f"{t(label)} {count}" for label, count in tiers.items())
    if t.words:
        return t("recipesSaved", unlocked=len(unlocked), locked=len(locked)) + ("\n" + parts if parts else "")
    return f"已解锁 {len(unlocked)} 道（{parts}），未解锁 {len(locked)} 道"


def recipe_scan_task(macros: RecipeCatalogMacros) -> bool:
    """The task ``arrowpetit.next.cooking_recipe_scan`` (registered in ``next.wiring``)."""
    t = CookingText.load()
    categories = load_categories()
    with macros.overlay() as show:
        try:
            key, level, readings = scan_recipes(macros, show, categories, t)
        except MacroFailed as error:
            macros.log(f"菜谱扫描未完成，没有写入记录：{error}")
            show(f"{t('菜谱扫描未完成')}\n{t.detail(str(error))}")
            return False
        unlocked, locked, notes = recipe_changes(readings, categories)
        try:
            apply_recipe_scan(key, unlocked, locked, level)
        except (CuisineRecordError, OSError) as error:
            macros.log(f"菜谱写入失败：{error}")
            return False
        account = "当前账号" if key.startswith("CN:") else "默认记录（未识别到账号）"
        level_text = f"烹饪能力 {level} 级，" if level else ""
        summary = f"菜谱扫描完成：{level_text}{_summary(readings, unlocked, locked)}，已写入{account}的料理记录。"
        macros.log(summary + ("" if not notes else "注意：" + "；".join(notes) + "。"))
        if t.words:
            header = [t(account)]
            if level:
                header.append(t("烹饪能力 {level} 级", level=level))
            summary = " · ".join(header) + "\n" + _summary(readings, unlocked, locked, t)
        show(summary)
    return True
