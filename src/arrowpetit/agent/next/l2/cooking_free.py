"""L2 for free cooking (自由烹饪): the tray, the appliance strip and the pages after a cook.

Ported from the stable edition at a58ae498, where the old 菜谱探索 runs these today:

- ``recipe_explore.open_appliance`` and ``prepare_appliance``: the tool strip at the bottom,
  its yellow check badge and the closed loop that switches tools and closes the strip.
- ``recipe_explore.remove_button`` and ``tray_remove_point``: the orange ``−`` on a tray unit.
- ``recipe_result.result_page`` and ``rejected_ingredient``: 探索成功 with the dish title, the
  ``第一次做出了…`` dialog, 获得物品, and the line the game shows when the appliance refuses an
  ingredient.

A dish the game knows already shows no page naming it: 获得物品 shows its picture alone, which
``reward_dish`` matches against the wiki's dish pictures (``DishAtlas``), as the recipe list
does its cards.

Free cooking has no slot list: each click on a stack in the left list puts one unit into the
tray on the right, which fills from the top and gives every unit its own ``−``. The left list is
the inventory list, so stacks are read with ``IngredientPicker.cells`` (which also names a stack
under its ``N −`` badge) and tray icons with ``IngredientPicker.slot_icon``.

``Sent`` is re-exported so that L3 can tell what became of a command (``Command.state``)
without importing L1.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from arrowpetit.agent.cooking_vision import SAFE_CONTINUE_CLICK, CookStartButton, HighQualityWarningHit
from arrowpetit.agent.game_view import panel_x
from arrowpetit.agent.img_types import Frame
from arrowpetit.agent.next.l1 import BasicOps, Command, Observation, Sent
from arrowpetit.agent.task_control import TaskStopped

from .cooking_cards import recipe_key
from .cooking_catalog import DishAtlas, DishGuess
from .cooking_ingredients import minus_centers
from .cooking_inventory import EXPLORE_LIST, FREE_LIST, CookingInventoryVision, DetectionFailed
from .cooking_picker import IngredientPicker, ListCell, SlotIcon, aim
from .cooking_stove import VK_ESCAPE, CookingStoveVision

APPLIANCES = {"pot": "煮锅", "oven": "烤箱", "juicer": "榨汁机"}
# The tool strip (panel x; y from the bottom edge): a check badge marks the selected tool.
TOOL_CENTERS = {"pot": 767, "oven": 856, "juicer": 945}
TOOL_BADGE_DX, TOOL_BADGE_Y, TOOL_BADGE_HALF = 35, 201, 18
TOOL_ITEM_Y = 170
TOOL_TOGGLE = (827, 54)
APPLIANCE_ROI = (776, 70, 100, 43)  # the selected tool's name under the strip (panel x, y from the bottom)
SUCCESS_ROI = (28, 26, 190, 65)  # 探索成功, top left
SUCCESS_TITLE_ROI = (129, 156, 309, 47)
SUCCESS_CONTINUE = (970, 420)
FIRST_COOK_ROI = (352, 539, 575, 50)  # 第一次做出了<菜>！ (the game also puts 了 after the name)
FIRST_COOK_CONTINUE = (640, 610)
FIRST_COOK_WORD = "第一次做出"
REJECTION_ROI = (510, 164, 263, 35)  # <食材>无法放入<厨具>中哦
REJECTION_WORD = "无法放入"
RARITY_RANK = {"normal": 0, "blue": 1, "purple": 2, "gold": 3}
TRAY_HALF = 48  # half the square around a tray unit, restored to reference size
TAP_AWAY = (900, 650)  # an empty spot right of the list (panel px), for a page any click closes
# 获得物品 after one cook shows one item, its picture in the middle of the window (1280x720 px,
# from the centre): about 84 px across, within a round frame.
REWARD_DISH_CENTER = (638, 343)
REWARD_DISH_CROP = 64
REWARD_DISH_SIZES = (76, 84, 92)


@dataclass(frozen=True)
class TraySlot:
    """One unit in the tray, top to bottom."""

    center: tuple[int, int]
    rarity: str  # normal, blue, purple, gold or unknown
    remove: tuple[int, int] | None  # its "−", None when not seen

    @property
    def rank(self) -> int | None:
        return RARITY_RANK.get(self.rarity)


@dataclass(frozen=True)
class ResultPage:
    """A page after 开始烹饪: what it is, where to tap to go on, and the text naming the dish."""

    kind: Literal["success", "first_cook", "reward"]
    point: tuple[int, int]
    text: str = ""  # recipe_key of the title (success) or of the whole line (first_cook)

    def names(self, dish: str) -> bool:
        """The page says ``dish`` was made for the first time."""
        key = recipe_key(dish)
        if not key:
            return False
        if self.kind == "success":
            return self.text == key
        if self.kind == "first_cook":
            return self.text in (f"{FIRST_COOK_WORD}了{key}", f"{FIRST_COOK_WORD}{key}了")
        return False

    @property
    def dish(self) -> str:
        """The dish the page names, as read (for the log)."""
        if self.kind != "first_cook":
            return self.text
        rest = self.text[len(FIRST_COOK_WORD):]
        return rest[1:] if rest.startswith("了") else rest[:-1] if rest.endswith("了") else rest


def _tool_badge(hsv: Frame, sx: float, sy: float) -> bool:
    """``recipe_explore._has_tool_badge``: one yellow check centred in the patch. Warm scenes can
    join the check to the counter, so the saturated core is tested before the wider range."""
    dy, dx = hsv.shape[0] / 2, hsv.shape[1] / 2
    for low, high in (((16, 95, 190), (38, 255, 255)), ((10, 70, 165), (42, 255, 255))):
        mask = cv2.inRange(hsv, np.asarray(low, np.uint8), np.asarray(high, np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            left, top, w, h = cv2.boundingRect(contour)
            if (21 <= w / sx <= 34 and 21 <= h / sy <= 34 and cv2.contourArea(contour) > 300 * sx * sy
                    and abs(left + w / 2 - dx) <= 4 and abs(top + h / 2 - dy) <= 4):
                return True
    return False


def tool_menu(frame: Frame, scales: tuple[float, float] = (1.0, 1.0)) -> str | None:
    """The tool the open strip marks (``open_appliance``): its key, "" when more than one is
    marked, None when none is (the strip is closed)."""
    sx, sy = scales
    hits = []
    for tool, center in TOOL_CENTERS.items():
        x, y = panel_x(center + TOOL_BADGE_DX, sx), 720 - round(TOOL_BADGE_Y * sy)
        dx, dy = round(TOOL_BADGE_HALF * sx), round(TOOL_BADGE_HALF * sy)
        patch = frame[max(0, y - dy):y + dy, max(0, x - dx):x + dx]
        if patch.size and _tool_badge(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), sx, sy):
            hits.append(tool)
    return hits[0] if len(hits) == 1 else ("" if hits else None)


def _tray_patch(frame: Frame, center: tuple[int, int], scales: tuple[float, float]) -> tuple[Frame | None, tuple[int, int]]:
    """``recipe_vision.tray_patch``: undo the HUD squeeze around a tray unit."""
    if scales == (1.0, 1.0):
        return frame, center
    x, y = center
    dx, dy = (round(TRAY_HALF * s) for s in scales)
    crop = frame[y - dy:y + dy, x - dx:x + dx]
    if crop.shape[:2] != (2 * dy, 2 * dx):
        return None, center
    return cv2.resize(crop, (2 * TRAY_HALF, 2 * TRAY_HALF), interpolation=cv2.INTER_CUBIC), (TRAY_HALF, TRAY_HALF)


def remove_point(frame: Frame, center: tuple[int, int], scales: tuple[float, float] = (1.0, 1.0)) -> tuple[int, int] | None:
    """The ``−`` at a tray unit's upper right (``tray_remove_point``): the orange badge and its
    cream dash, exactly one, where the badge belongs."""
    view, origin = _tray_patch(frame, center, scales)
    if view is None:
        return None
    x, y = origin
    x0, y0 = max(0, x + 6), max(0, y - 42)
    patch = view[y0:y - 8, x0:x + 43]
    matches = [(x0 + int(cx), y0 + int(cy)) for cx, cy in minus_centers(patch, tray=True)
               if abs(x0 + cx - x - 24) <= 5 and abs(y0 + cy - y + 24) <= 5]
    if len(matches) != 1:
        return None
    px, py = matches[0]
    return center[0] + round((px - x) * scales[0]), center[1] + round((py - y) * scales[1])


class FreeCookingVision:
    """L2 for the free-cooking screen. Holds only an L1 ``BasicOps`` and the L2 visions it shares
    with the other cooking screens."""

    def __init__(self, ops: BasicOps, inventory: CookingInventoryVision, stove: CookingStoveVision,
                 picker: IngredientPicker | None, dishes: DishAtlas | None = None):
        self._ops = ops
        self._inventory = inventory
        self._stove = stove
        self._picker = picker
        self._dishes = dishes

    # ── passthroughs for the layer above ────────────────────────────────
    @property
    def stopped(self) -> bool:
        return self._ops.stopped

    @property
    def can_pick(self) -> bool:
        """The ingredient pictures are there, so stacks and tray units can be named."""
        return self._picker is not None

    def observe(self) -> Observation:
        return self._stove.observe()

    def wait(self, seconds: float) -> None:
        self._ops.wait(seconds)

    def now(self) -> float:
        return self._ops.now()

    def log(self, text: str) -> None:
        self._ops.log(text)

    def diagnostic(self, reason: str, observation: Observation, details: dict[str, object]) -> None:
        self._ops.diagnostic("cooking_free", reason, observation, dict(details))

    # ── detections ──────────────────────────────────────────────────────
    def mode(self, observation: Observation) -> str | None:
        """``"free"`` in free cooking, ``"catalog"`` on the recipe list, ``"explore"`` on a dish's
        探索菜肴 page, else None."""
        return self._inventory.mode(observation)

    def use_page(self, page: str) -> None:
        """Read the stack list where ``page`` draws it: ``"explore"`` on the 探索菜肴 page (the
        list sits lower there), free cooking otherwise. The tray, the tool strip and 开始烹饪
        are the same on both."""
        self._inventory.layout = EXPLORE_LIST if page == "explore" else FREE_LIST

    def explore_point(self, observation: Observation) -> tuple[int, int] | None:
        """Where 探索菜肴 is on the recipe list, for the selected dish; None when not shown."""
        return self._stove.explore_point(observation)

    def appliance(self, observation: Observation) -> str | None:
        """The tool named under the strip: pot, oven or juicer; None unless exactly one reads."""
        sx, sy = observation.scales
        x, y, w, h = APPLIANCE_ROI
        roi = (panel_x(x, sx), 720 - round(y * sy), round(w * sx), round(h * sy))
        texts = [recipe_key(hit.text) for hit in self._ops.read(observation.frame, roi)]
        matches = [tool for tool, label in APPLIANCES.items() if label in texts]
        return matches[0] if len(matches) == 1 else None

    def tool_menu(self, observation: Observation) -> str | None:
        return tool_menu(observation.frame, observation.scales)

    def tray(self, observation: Observation) -> list[TraySlot]:
        report = self._stove.slots(observation, "gold")
        return [TraySlot(slot.center, slot.rarity, remove_point(observation.frame, slot.center, observation.scales))
                for slot in sorted(report.slots, key=lambda slot: slot.center[1])]

    def tray_item(self, observation: Observation, center: tuple[int, int], candidates: tuple[str, ...]) -> SlotIcon:
        """Which of ``candidates`` the tray unit at ``center`` shows."""
        if self._picker is None:
            return SlotIcon(None, 0.0, 0.0)
        return self._picker.slot_icon(observation, center, candidates)

    def cells(self, observation: Observation, names: set[str], candidates: tuple[str, ...], *,
              counts: bool = True) -> list[ListCell]:
        """Stacks in view, named when they are one of ``names`` (a badged one by its whole icon)."""
        if self._picker is None:
            return []
        return self._picker.cells(observation, names, candidates, counts=counts)

    def badged(self, observation: Observation) -> list[tuple[int, int]]:
        """Centres of the stacks that carry an ``N −`` badge (units of them are in the tray)."""
        if self._picker is None:
            return []
        return [stack for _, stack in self._picker.badges(observation)]

    def button(self, observation: Observation) -> CookStartButton | None:
        return self._stove.button(observation)

    def warning(self, observation: Observation, *, structural: bool = False) -> HighQualityWarningHit | None:
        return self._stove.warning(observation, structural=structural)

    def skip_badge(self, observation: Observation) -> bool:
        """The cutscene's skip badge, away from the cooking screen."""
        if self._stove.button(observation) is not None:
            return False
        return self._stove.vision.detect_skip(observation.frame) is not None

    def rejection(self, observation: Observation) -> str | None:
        """The ingredient named in ``<食材>无法放入<厨具>``, or None."""
        text = recipe_key("".join(hit.text for hit in self._ops.read(observation.frame, REJECTION_ROI, anchor="auto")))
        item, separator, tail = text.partition(REJECTION_WORD)
        if separator and item and any(tail.startswith(label) for label in APPLIANCES.values()):
            return item
        return None

    def result(self, observation: Observation) -> ResultPage | None:
        """A page shown after 开始烹饪 was clicked (``recipe_result.result_page``)."""
        frame = observation.frame
        button = self._stove.button(observation)  # also binds the scales for the detectors below
        reward = self._stove.vision.detect_reward(frame)
        if reward is not None:
            return ResultPage("reward", reward.click_point)
        if button is not None or self._stove.vision.detect_explore_button(frame) is not None:
            return None

        def read(roi: tuple[int, int, int, int]) -> str:
            return "".join(recipe_key(hit.text) for hit in self._ops.read(frame, roi, anchor="auto"))

        if "探索成功" in read(SUCCESS_ROI):
            return ResultPage("success", SUCCESS_CONTINUE, read(SUCCESS_TITLE_ROI))
        message = read(FIRST_COOK_ROI)
        if message.startswith(FIRST_COOK_WORD):
            return ResultPage("first_cook", FIRST_COOK_CONTINUE, message)
        return None

    @property
    def knows_dishes(self) -> bool:
        """The dish pictures are there for ``reward_dish``."""
        return self._dishes is not None

    def reward_dish(self, observation: Observation, names: Collection[str] | None = None) -> DishGuess:
        """The dish among ``names`` (every dish picture when None, close to a second) whose picture
        获得物品 shows (one item); no name when the pictures are missing. The score and the margin
        over the runner-up say whether to believe it."""
        if self._dishes is None:
            return DishGuess(None, 0.0, 0.0)
        sx, sy = observation.scales
        x, y = REWARD_DISH_CENTER
        center = (round(640 + (x - 640) * sx), round(360 + (y - 360) * sy))
        return self._dishes.guess(observation.frame, center, self._dishes.names if names is None else names,
                                  (sx, sy), sizes=REWARD_DISH_SIZES, reach=REWARD_DISH_CROP)

    # ── commands and closed-loop actions ───────────────────────────────
    def toggle_mode(self, observation: Observation) -> Command:
        return self._inventory.toggle_mode(observation)

    def leave_explore(self, observation: Observation) -> Command:
        return self._inventory.leave_explore(observation)

    def tap_away(self, observation: Observation) -> Command:
        """Click an empty spot right of the list: closes a page that any click closes."""
        return self._ops.click(*observation.panel_point(*TAP_AWAY), post_delay=0.4, basis=observation)

    def tap_continue(self, observation: Observation) -> Command:
        """Tap where the stove taps through the pages after a cook (proficiency, a level up):
        only for a page over the cooking screen, which any tap moves on."""
        return self._ops.click_panel(*SAFE_CONTINUE_CLICK, post_delay=0.3, basis=observation)

    def show_tab(self, tab: int) -> bool:
        return self._picker.show_tab(tab) if self._picker is not None else False

    def scroll(self, observation: Observation, *, upward: bool = False) -> Observation | None:
        return self._inventory.scroll(observation, upward=upward)

    def click(self, observation: Observation, point: tuple[int, int], *, delay: float = 0.35) -> Command:
        """Click ``point``, decided on ``observation``. Stale: nothing was sent; look again."""
        return self._ops.click(*point, post_delay=delay, basis=observation)

    def click_found(self, observation: Observation, locate: Callable[[Observation], tuple[int, int] | None], *,
                    delay: float = 0.35) -> tuple[Command, tuple[int, int] | None]:
        """Click where ``locate`` finds the target, aiming again on a new picture when stale."""
        return aim(self._ops, observation, locate, delay=delay, action="点选食材")

    def escape(self) -> Command:
        return self._ops.press(VK_ESCAPE, post_delay=0.2)

    def start(self, observation: Observation, button: CookStartButton | HighQualityWarningHit) -> Command:
        return self._stove.start(observation, button)

    def dismiss_warning(self, observation: Observation, warning: HighQualityWarningHit) -> None:
        self._stove.dismiss_warning(observation, warning)

    def select_appliance(self, tool: str, *, poll: float = 0.18) -> bool:
        """Switch to ``tool`` and close the strip (``prepare_appliance``). True once the strip is
        closed and the label under it names ``tool``; False after 14 looks."""
        if tool not in TOOL_CENTERS:
            return False
        opened = closed = False
        selections = 0
        last_select = -4
        state = "等待识别"
        for look in range(14):
            if self._ops.stopped:
                raise TaskStopped("任务已停止")
            if look:
                self._ops.wait(poll)
            observation = self.observe()
            before = (opened, closed, selections, last_select)
            sx, sy = observation.scales
            toggle = panel_x(TOOL_TOGGLE[0], sx), 720 - round(TOOL_TOGGLE[1] * sy)
            target = panel_x(TOOL_CENTERS[tool], sx), 720 - round(TOOL_ITEM_Y * sy)
            current = self.tool_menu(observation)
            if current is None:
                shown = self.appliance(observation)
                if shown == tool:
                    if opened or selections or closed:
                        self._ops.log(f"已确认厨具栏收起，当前厨具：{APPLIANCES[tool]}。")
                    return True
                state = "没读到唯一的厨具名称" if shown is None else f"底部仍显示{APPLIANCES[shown]}"
                if shown is None or opened or selections or closed:
                    continue
                opened = True
                self._ops.log(f"打开厨具栏，当前{APPLIANCES[shown]}，目标{APPLIANCES[tool]}。")
                point = toggle
            elif current == tool and not closed:
                closed = True
                point = toggle
            elif current and current != tool and not closed:
                state = f"厨具栏仍选中{APPLIANCES[current]}"
                if selections >= 3 or look - last_select < 4:
                    continue
                selections += 1
                last_select = look
                self._ops.log(f"从{APPLIANCES[current]}切换到{APPLIANCES[tool]}，第 {selections}/3 次选择。")
                point = target
            else:
                state = "厨具栏高亮不唯一" if not current else "厨具栏没有收起"
                continue
            # Raises TaskStopped once stopped. Not sent (stale too): the next look decides again on a
            # new picture and may send the same click. Uncertain counts as sent: the next look shows
            # what happened, and a second click on the toggle could open and close the strip.
            if self._ops.click(*point, basis=observation).state is Sent.NOT_SENT:
                opened, closed, selections, last_select = before
        self._ops.log(f"切换到{APPLIANCES[tool]}失败：{state}，实际选择 {selections} 次。")
        return False


__all__ = [
    "APPLIANCES", "DetectionFailed", "FreeCookingVision", "ResultPage", "Sent", "TraySlot", "remove_point",
    "tool_menu",
]
