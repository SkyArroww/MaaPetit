"""Assembly and L1 semantics of the refactored edition (draft v1.2).

- Assembly only constructs: one L1 adapter per callback, shared by every component, and
  no screenshot, input or record write while assembling.
- L1 commands are not sent / sent / uncertain; anything but "not sent" makes earlier
  observations stale for every component over the same adapter, and so does a focus change.
- An input aimed from a stale observation is refused unsent; aimed again from a fresh one, it goes.
- A stop raises ``TaskStopped`` before anything is sent.
- Read-only pictures are loaded once per process and shared; what changes is built per callback.
"""

import contextlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from arrowpetit.agent.next.l1 import Command, Observation, Sent
from arrowpetit.agent.next.l1 import runtime_adapter
from arrowpetit.agent.next.l1.runtime_adapter import RuntimeOps
from arrowpetit.agent.next.l2 import CatalogCard, CatalogPage, CookingCatalogVision, CookingInventoryVision, DetectionFailed
from arrowpetit.agent.next.l2 import cooking_resources
from arrowpetit.agent.next.l3.checkpoint import Requirement, checkpoint
from arrowpetit.agent.next.l3.cooking_stove import PREPARE_REQUIRES
from arrowpetit.agent.next.wiring import (
    album_scan, bag_scan, cooking_auto_cook, cooking_inventory_scan, cooking_recipe_scan, cooking_value_cook,
)
from arrowpetit.agent.task_control import TaskStopped

FRAME = np.zeros((720, 1280, 3), np.uint8)


class FakeRuntime:
    def __init__(self, *, click=True, stopped=False):
        self.result = click
        self.stopped = stopped
        self.sent = []
        self.delays = []
        self.on_click = None  # called with the number of clicks so far, after each click

    def capture(self):
        return FRAME

    def click(self, x, y, *, post_delay=0.45):
        self.sent.append(("click", x, y))
        self.delays.append(post_delay)
        if self.on_click is not None:
            self.on_click(len(self.sent))
        result = self.result.pop(0) if isinstance(self.result, list) else self.result
        if isinstance(result, BaseException):
            raise result
        return result

    def scroll(self, x, y, **_):
        self.sent.append(("wheel", x, y))
        return True

    def press_key(self, key, **_):
        self.sent.append(("press", key))
        return True

    def swipe(self, *points, **_):
        self.sent.append(("swipe", *points))
        return True

    def move(self, x, y):
        self.sent.append(("move", x, y))
        return True

    def sleep(self, seconds):
        pass

    def log(self, text):
        pass


class RecordingOps:
    """A fake L1 that fails the test on any use: assembly must only construct."""

    def __init__(self):
        self.used = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.used.append(name)
            raise AssertionError(f"assembly used L1: {name}")
        return record


def _adapters(root, seen=None, depth=0):
    """Every L1 adapter reachable from ``root`` through instance attributes."""
    seen = set() if seen is None else seen
    found = []
    if id(root) in seen or depth > 6:
        return found
    seen.add(id(root))
    if isinstance(root, RecordingOps):
        return [root]
    for value in vars(root).values() if hasattr(root, "__dict__") else ():
        if isinstance(value, RecordingOps):
            found.append(value)
        elif hasattr(value, "__dict__") and type(value).__module__.startswith("arrowpetit.agent.next"):
            found.extend(_adapters(value, seen, depth + 1))
    return found


class AssemblyTest(unittest.TestCase):
    ENTRIES = {
        "inventory scan": cooking_inventory_scan.assemble,
        "recipe scan": cooking_recipe_scan.assemble,
        "auto cook": cooking_auto_cook.assemble,
        "value cook": cooking_value_cook.assemble,
        "album scan": album_scan.assemble,
        "backpack scan": bag_scan.assemble,
    }

    def test_each_callback_builds_one_adapter_and_uses_nothing_while_assembling(self):
        for name, assemble in self.ENTRIES.items():
            with self.subTest(name), patch.object(runtime_adapter, "runtime_ops") as factory, \
                    patch("arrowpetit.agent.cuisine_record.replace_inventory", side_effect=AssertionError), \
                    patch("arrowpetit.agent.cuisine_record.apply_recipe_scan", side_effect=AssertionError):
                ops = RecordingOps()
                factory.return_value = ops
                built = assemble(object())
                self.assertEqual(factory.call_count, 1)
                self.assertEqual(ops.used, [])
                adapters = _adapters(built)
                self.assertTrue(adapters)
                self.assertTrue(all(adapter is ops for adapter in adapters))

    def test_callbacks_do_not_share_adapters(self):
        with patch.object(runtime_adapter, "runtime_ops", side_effect=lambda context: RecordingOps()):
            first, second = cooking_recipe_scan.assemble(object()), cooking_recipe_scan.assemble(object())
        self.assertIsNot(_adapters(first)[0], _adapters(second)[0])


class KitchenListLayoutTest(unittest.TestCase):
    def test_the_slot_lists_are_read_to_their_own_end(self):
        from arrowpetit.agent.next.l2.cooking_inventory import EXPLORE_LIST, FREE_LIST, SLOT_LIST
        from arrowpetit.agent.next.wiring import cooking

        kitchen = cooking.kitchen(RecordingOps())  # type: ignore[arg-type]
        slots, free = kitchen.stove.slots, kitchen.free
        assert slots is not None
        self.assertIs(slots._picker._list, SLOT_LIST)
        self.assertIs(free._vision._picker._list, FREE_LIST)
        free._vision.use_page("explore")  # the page of free cooking's list, not of the slot lists
        self.assertEqual((free._vision._picker._list, slots._picker._list), (EXPLORE_LIST, SLOT_LIST))


class KitchenOnDemandTest(unittest.TestCase):
    """Auto cook builds what it uses: the selected dish only the cooking screen; the recipe list,
    the slot picker and free cooking when a plan first asks, once, over one stove vision. The slot
    lists have a picker and a list vision of their own: they end lower than free cooking's list."""

    def test_the_selected_dish_builds_neither_the_recipe_list_nor_the_slot_picker(self):
        from contextlib import contextmanager

        from arrowpetit.agent.next.l2 import CookingStoveVision
        from arrowpetit.agent.next.l3 import CookRun
        from arrowpetit.agent.next.l4.cooking_auto_cook import auto_cook_task
        from arrowpetit.agent.next.wiring import cooking

        @contextmanager
        def overlay():
            yield lambda *args, **kwargs: None

        ops = SimpleNamespace(stopped=False, overlay=overlay, log=lambda text: None)
        heavy = ("DishAtlas", "ingredient_pictures", "IngredientPicker", "CookingCatalogVision",
                 "CookingInventoryVision", "FreeCookingVision")
        with contextlib.ExitStack() as stack:
            built = {name: stack.enter_context(patch.object(cooking, name)) for name in heavy}
            stoves = stack.enter_context(patch.object(cooking, "CookingStoveVision", wraps=CookingStoveVision))
            stack.enter_context(patch("arrowpetit.agent.next.l4.cooking_auto_cook.run_single",
                                      return_value=CookRun(rounds=2, stop_reason="ingredients_exhausted")))
            stack.enter_context(patch("arrowpetit.agent.telemetry.record_task_metrics"))
            kitchen = cooking.kitchen(ops)  # type: ignore[arg-type]
            self.assertTrue(auto_cook_task(kitchen, {}))
            self.assertEqual({name: mock.call_count + mock.load.call_count for name, mock in built.items()},
                             dict.fromkeys(heavy, 0))
            # A plan builds them when first asked, once, and every part shares the one stove vision.
            for _ in range(2):
                self.assertIsNotNone(kitchen.catalog)
                self.assertIsNotNone(kitchen.free)
                self.assertIsNotNone(kitchen.stove.slots)
            self.assertEqual((built["DishAtlas"].load.call_count, built["CookingInventoryVision"].call_count,
                              built["IngredientPicker"].call_count, built["FreeCookingVision"].call_count), (1, 2, 2, 1))
            # The ingredient pictures come from the shared loader: each list vision and each picker asks it.
            self.assertEqual(built["ingredient_pictures"].call_count, 4)
            self.assertEqual(stoves.call_count, 1)
            self.assertIs(built["FreeCookingVision"].call_args.args[2], kitchen.stove._stove)


class CommandTest(unittest.TestCase):
    def test_three_states(self):
        sent = RuntimeOps(FakeRuntime(click=True)).click(1, 2)
        self.assertEqual(sent.state, Sent.SENT)
        self.assertTrue(sent.sent)
        uncertain = RuntimeOps(FakeRuntime(click=False)).click(1, 2)
        self.assertEqual(uncertain.state, Sent.UNCERTAIN)
        # It may have reached the game: callers look before retrying.
        self.assertEqual((uncertain.sent, uncertain.uncertain, uncertain.not_sent), (False, True, False))
        not_sent = RuntimeOps(SimpleNamespace(stopped=False)).drag((0, 0), (1, 1), duration_ms=100)
        self.assertEqual(not_sent.state, Sent.NOT_SENT)
        self.assertTrue(not_sent.not_sent)

    def test_a_drag_reports_its_release(self):
        runtime = SimpleNamespace(stopped=False, swipe=lambda *a, **k: True)
        self.assertIs(RuntimeOps(runtime).drag((0, 0), (1, 1), duration_ms=100).released, True)
        runtime.swipe = lambda *a, **k: False
        self.assertIsNone(RuntimeOps(runtime).drag((0, 0), (1, 1), duration_ms=100).released)

    def test_a_stop_raises_before_anything_is_sent(self):
        runtime = FakeRuntime(stopped=True)
        with self.assertRaises(TaskStopped):
            RuntimeOps(runtime).click(1, 2)
        self.assertEqual(runtime.sent, [])

    def test_a_command_that_raises_still_makes_observations_stale(self):
        ops = RuntimeOps(FakeRuntime(click=RuntimeError("lost")))
        observation = ops.observe()
        with self.assertRaises(RuntimeError):
            ops.click(1, 2)
        self.assertFalse(ops.is_current(observation))

    def test_command_values(self):
        self.assertTrue(Command(Sent.NOT_SENT).not_sent)
        self.assertTrue(Command(Sent.UNCERTAIN).uncertain)
        self.assertTrue(Command(Sent.SENT).sent)

    def test_a_command_has_no_truth_value(self):
        # "Uncertain" is neither yes nor no; a truth test would hide which one the caller meant.
        for state in Sent:
            with self.subTest(state), self.assertRaises(TypeError):
                bool(Command(state))


class RepeatClickTest(unittest.TestCase):
    """``click_repeat``: one basis check, then a fixed-pace run at one point, sent only when whole."""

    def test_the_basis_is_checked_once_and_every_click_goes_at_the_given_pace(self):
        runtime = FakeRuntime()
        ops = RuntimeOps(runtime)
        seen = ops.observe()
        command = ops.click_repeat(5, 6, times=4, interval=0.12, basis=seen)
        self.assertEqual((command.state, command.focus_lost, command.stale), (Sent.SENT, False, False))
        self.assertEqual(runtime.sent, [("click", 5, 6)] * 4)
        self.assertEqual(runtime.delays, [0.12] * 4)
        self.assertFalse(ops.is_current(seen))  # it reached the game: look again before trusting a picture

    def test_a_stale_basis_sends_nothing(self):
        runtime = FakeRuntime()
        ops = RuntimeOps(runtime)
        old = ops.observe()
        ops.invalidate()
        command = ops.click_repeat(5, 6, times=3, basis=old)
        self.assertEqual((command.state, command.stale), (Sent.NOT_SENT, True))
        self.assertEqual(runtime.sent, [])

    def test_no_clicks_asked_sends_nothing(self):
        runtime = FakeRuntime()
        ops = RuntimeOps(runtime)
        seen = ops.observe()
        self.assertTrue(ops.click_repeat(5, 6, times=0, basis=seen).not_sent)
        self.assertEqual(runtime.sent, [])
        self.assertTrue(ops.is_current(seen))

    def test_a_refused_click_ends_the_run_uncertain(self):
        runtime = FakeRuntime(click=[True, False, True, True])
        command = RuntimeOps(runtime).click_repeat(5, 6, times=4)
        self.assertEqual((command.state, command.focus_lost), (Sent.UNCERTAIN, False))
        self.assertEqual(len(runtime.sent), 2)  # nothing after the refused one

    def test_a_focus_change_ends_the_run_uncertain_with_focus_lost(self):
        session = SimpleNamespace(generation=1)
        runtime = FakeRuntime()

        def lose_focus(clicks):
            if clicks == 2:
                session.generation += 1

        runtime.on_click = lose_focus
        with patch.object(runtime_adapter, "active_session", return_value=session):
            ops = RuntimeOps(runtime)
            seen = ops.observe()
            command = ops.click_repeat(5, 6, times=5, basis=seen)
        self.assertEqual((command.state, command.focus_lost), (Sent.UNCERTAIN, True))
        self.assertEqual(len(runtime.sent), 2)

    def test_a_stop_before_the_first_click_raises_and_one_midway_raises_too(self):
        runtime = FakeRuntime(stopped=True)
        with self.assertRaises(TaskStopped):
            RuntimeOps(runtime).click_repeat(5, 6, times=3)
        self.assertEqual(runtime.sent, [])
        runtime = FakeRuntime()

        def stop(clicks):
            runtime.stopped = clicks == 2

        runtime.on_click = stop
        ops = RuntimeOps(runtime)
        seen = ops.observe()
        with self.assertRaises(TaskStopped):
            ops.click_repeat(5, 6, times=5)
        self.assertEqual(len(runtime.sent), 2)
        self.assertFalse(ops.is_current(seen))

    def test_a_click_that_raises_still_makes_observations_stale(self):
        ops = RuntimeOps(FakeRuntime(click=[True, RuntimeError("lost")]))
        seen = ops.observe()
        with self.assertRaises(RuntimeError):
            ops.click_repeat(5, 6, times=3)
        self.assertFalse(ops.is_current(seen))


class FallbackTest(unittest.TestCase):
    """L2 fallbacks over the real adapter, where a refused input comes back uncertain."""

    def setUp(self):
        # The foreground retry exists on Windows only (tests/test_next_platforms.py covers the rest).
        windows = patch.object(runtime_adapter, "WINDOWS", True)
        windows.start()
        self.addCleanup(windows.stop)

    def test_an_uncertain_drag_of_a_short_list_falls_back_to_the_foreground_wheel(self):
        wheel = []

        def native(rt, x, y, wheel_delta=0, **kwargs):
            wheel.append(kwargs.get("wheel", wheel_delta))
            return True

        runtime = FakeRuntime()
        runtime.swipe = lambda *args, **kwargs: False  # refused midway: uncertain
        catalog = CookingCatalogVision(RuntimeOps(runtime))
        moves = iter([False, False, True])  # the drag: two looks; then the wheel
        with patch("arrowpetit.agent.next.l1.runtime_adapter.native_input", side_effect=native), \
                patch("arrowpetit.agent.next.l2.cooking_catalog.catalog_thumb", return_value=None), \
                patch("arrowpetit.agent.next.l2.cooking_catalog.catalog_moved", side_effect=lambda *a: next(moves)):
            self.assertIsNotNone(catalog.scroll(catalog.observe()))
        self.assertEqual(wheel, [-480])

    def test_a_list_that_neither_way_moves_is_not_the_end(self):
        runtime = FakeRuntime()
        runtime.swipe = lambda *args, **kwargs: False
        catalog = CookingCatalogVision(RuntimeOps(runtime))
        with patch("arrowpetit.agent.next.l1.runtime_adapter.native_input", return_value=False), \
                patch("arrowpetit.agent.next.l2.cooking_catalog.catalog_thumb", return_value=(300, 360)), \
                patch("arrowpetit.agent.next.l2.cooking_catalog.catalog_moved", return_value=False):
            with self.assertRaises(DetectionFailed):
                catalog.scroll(catalog.observe())

    def test_an_uncertain_foreground_click_is_followed_by_a_click_only_if_nothing_changed(self):
        for header, clicks in ((["水果类"] * 4 + ["全部"], 2), (["水果类"] * 3 + ["全部"] * 2, 1)):
            with self.subTest(header=header):
                runtime = FakeRuntime()
                inventory = CookingInventoryVision(RuntimeOps(runtime), SimpleNamespace())  # type: ignore[arg-type]
                labels = iter(header)
                with patch("arrowpetit.agent.next.l1.runtime_adapter.native_input", return_value=False), \
                        patch.object(CookingInventoryVision, "category", side_effect=lambda *a: next(labels)), \
                        patch("arrowpetit.agent.next.l2.cooking_inventory.strip_position", return_value=(300, False)):
                    inventory.select_category(0, "全部")
                self.assertEqual([name for name, *_ in runtime.sent], ["click"] * clicks)


class ValidityTest(unittest.TestCase):
    def test_an_input_through_one_component_makes_the_others_observations_stale(self):
        ops = RuntimeOps(FakeRuntime())
        catalog = CookingCatalogVision(ops)
        inventory = CookingInventoryVision(ops, SimpleNamespace())  # type: ignore[arg-type]
        seen = catalog.observe()
        self.assertTrue(ops.is_current(seen))
        self.assertTrue(inventory.toggle_mode(seen).sent)  # 自由烹饪 toggle, through the inventory's L2
        self.assertFalse(ops.is_current(seen))
        self.assertTrue(ops.is_current(catalog.observe()))

    def test_not_sent_leaves_observations_current(self):
        ops = RuntimeOps(SimpleNamespace(stopped=False, capture=lambda: FRAME))
        seen = ops.observe()
        ops.drag((0, 0), (1, 1), duration_ms=100)
        ops.move(1, 1)
        self.assertTrue(ops.is_current(seen))

    def test_a_focus_change_makes_observations_stale(self):
        session = SimpleNamespace(generation=1)
        with patch.object(runtime_adapter, "active_session", return_value=session):
            ops = RuntimeOps(FakeRuntime())
            seen = ops.observe()
            session.generation = 2
            self.assertFalse(ops.is_current(seen))

    def test_unseen_work_and_foreign_observations_are_stale(self):
        ops = RuntimeOps(FakeRuntime())
        seen = ops.observe()
        ops.invalidate()
        self.assertFalse(ops.is_current(seen))
        self.assertFalse(ops.is_current(Observation(FRAME)))


class StaleBasisTest(unittest.TestCase):
    """Over the real adapter: an input aimed from a picture that no longer holds never reaches the game."""

    CARD = CatalogCard((200, 300), 1, False)

    def setUp(self):
        self.runtime = FakeRuntime()
        self.ops = RuntimeOps(self.runtime)
        self.catalog = CookingCatalogVision(self.ops)
        self.inventory = CookingInventoryVision(self.ops, SimpleNamespace())  # type: ignore[arg-type]

    def test_a_click_from_a_picture_another_component_sent_input_after_is_refused(self):
        seen = self.inventory.observe()  # A looks at the cooking screen
        with patch("arrowpetit.agent.next.l2.cooking_catalog.catalog_thumb", return_value=(300, 360)), \
                patch("arrowpetit.agent.next.l2.cooking_catalog.catalog_moved", return_value=True):
            self.assertIsNotNone(self.catalog.scroll(self.catalog.observe()))  # B scrolls the recipe list
        received = list(self.runtime.sent)
        command = self.inventory.toggle_mode(seen)  # A clicks from its old picture
        self.assertEqual((command.state, command.stale), (Sent.NOT_SENT, True))
        self.assertEqual(self.runtime.sent, received)  # the game got nothing
        self.assertTrue(self.inventory.toggle_mode(self.inventory.observe()).sent)  # looked again: it goes
        self.assertEqual(len(self.runtime.sent), len(received) + 1)

    def test_a_click_from_before_a_focus_loss_and_return_is_refused(self):
        session = SimpleNamespace(generation=1)
        with patch.object(runtime_adapter, "active_session", return_value=session):
            seen = self.inventory.observe()
            session.generation += 1  # focus lost
            session.generation += 1  # and back
            self.assertTrue(self.inventory.toggle_mode(seen).stale)
            self.assertEqual(self.runtime.sent, [])
            self.assertTrue(self.inventory.toggle_mode(self.inventory.observe()).sent)
        self.assertEqual(len(self.runtime.sent), 1)

    def test_a_closed_loop_action_looks_again_and_aims_from_the_new_picture(self):
        old = self.catalog.observe()
        self.assertTrue(self.inventory.toggle_mode(self.inventory.observe()).sent)  # makes ``old`` stale
        page = CatalogPage((CatalogCard((201, 300), 1, False),), 0, None)
        with patch.object(self.catalog, "page", return_value=page), \
                patch("arrowpetit.agent.next.l2.cooking_catalog.card_selected", return_value=True):
            self.assertIsNotNone(self.catalog.select(old, self.CARD))
        self.assertEqual([name for name, *_ in self.runtime.sent], ["click", "click"])
        self.assertEqual(self.runtime.sent[-1], ("click", 201, 300))  # aimed from the fresh picture

    def test_every_aimed_command_checks_its_basis(self):
        old = self.ops.observe()
        self.ops.invalidate()
        commands = {
            "click": lambda: self.ops.click(1, 2, basis=old),
            "click_repeat": lambda: self.ops.click_repeat(1, 2, times=3, basis=old),
            "click_panel": lambda: self.ops.click_panel(1, 2, basis=old),
            "native_click": lambda: self.ops.native_click(1, 2, basis=old),
            "wheel": lambda: self.ops.wheel(1, 2, dy=1, ticks=1, basis=old),
            "native_wheel": lambda: self.ops.native_wheel(1, 2, delta=1, basis=old),
            "drag": lambda: self.ops.drag((1, 2), (3, 4), duration_ms=10, basis=old),
            "move": lambda: self.ops.move(1, 2, basis=old),
        }
        with patch("arrowpetit.agent.next.l1.runtime_adapter.native_input") as native, \
                patch("arrowpetit.agent.game_view.click_panel") as panel:
            for name, send in commands.items():
                with self.subTest(name):
                    self.assertTrue(send().stale)
        self.assertEqual((self.runtime.sent, native.call_count, panel.call_count), ([], 0, 0))
        self.assertFalse(self.ops.click(1, 2).stale)  # no basis: sent as before
        self.assertTrue(self.ops.press(27).sent)  # aims at nothing

    def test_a_stop_still_raises_before_the_basis_is_looked_at(self):
        old = self.ops.observe()
        self.runtime.stopped = True
        with self.assertRaises(TaskStopped):
            self.ops.click(1, 2, basis=old)


class SharedResourceTest(unittest.TestCase):
    """Two callbacks share the read-only pictures and nothing that changes during a run."""

    def setUp(self):
        cooking_resources._ingredient_pictures.cache_clear()
        cooking_resources._dish_icons.cache_clear()

    def build(self):
        macros = cooking_inventory_scan.assemble(object())
        macros.expect_ingredients({0: frozenset({"小麦", "玉米"})})
        return macros, cooking_recipe_scan.assemble(object())

    def test_atlases_are_read_once_per_process(self):
        opened = []
        load = np.load

        def counting(file, *args, **kwargs):
            opened.append(Path(file).name)
            return load(file, *args, **kwargs)

        with patch.object(runtime_adapter, "runtime_ops", side_effect=lambda context: RecordingOps()), \
                patch("numpy.load", side_effect=counting):
            (inventory, catalog), first = self.build(), list(opened)
            (inventory2, catalog2), second = self.build(), opened[len(first):]
        # The first callback loads each atlas.
        self.assertEqual(sorted(first), ["cuisine_dish_icons.npz", "cuisine_ingredient_icons.npz"])
        self.assertEqual(second, [])
        shared = inventory._vision._pictures
        self.assertIs(inventory2._vision._pictures, shared)
        self.assertIs(catalog._stove._pictures, shared)
        self.assertIs(catalog2._catalog._dishes._icons, catalog._catalog._dishes._icons)
        # What changes during a run is the callback's own.
        self.assertIsNot(inventory2._vision, inventory._vision)
        self.assertIsNot(inventory2._vision._digits, inventory._vision._digits)
        self.assertIsNot(inventory2._vision._matcher, inventory._vision._matcher)
        self.assertIsNot(catalog2._catalog._dishes, catalog._catalog._dishes)

    def test_shared_pictures_cannot_be_changed(self):
        pictures = cooking_resources.ingredient_pictures()
        dishes = cooking_resources.dish_icons()
        arrays = [pictures.icons, next(iter(pictures.by_name.values())), pictures.atlas.templates[0],
                  next(iter(pictures.atlas.backgrounds.values())), next(iter(dishes.values()))]
        for array in arrays:
            with self.subTest(shape=array.shape), self.assertRaises(ValueError):
                array[0] = 0
        with self.assertRaises(TypeError):
            dishes["新菜"] = pictures.icons[0]  # type: ignore[index]


class CheckpointTest(unittest.TestCase):
    REQUIRES = (Requirement("a", "甲", "no_a"), Requirement("b", "乙", "no_b"), Requirement("c", "丙", "no_c"))

    def test_evidence_is_asked_in_order_and_only_until_one_fails(self):
        asked = []

        def fact(name, value):
            return lambda: asked.append(name) or value

        verdict = checkpoint(self.REQUIRES, {"a": fact("a", True), "b": fact("b", False), "c": fact("c", True)})
        self.assertEqual((verdict.go, verdict.failed.reason if verdict.failed else None), (False, "no_b"))
        self.assertEqual(asked, ["a", "b"])  # the third check could not change the decision
        self.assertTrue(checkpoint(self.REQUIRES, {k: (lambda: True) for k in "abc"}).go)

    def test_not_enough_evidence_is_neither_go_nor_a_failure_reason_to_act_on(self):
        verdict = checkpoint(self.REQUIRES, {"a": lambda: None, "b": lambda: True, "c": lambda: True})
        self.assertFalse(verdict.go)
        self.assertTrue(verdict.unsure)

    def test_the_stove_declares_what_a_round_needs(self):
        self.assertEqual([r.reason for r in PREPARE_REQUIRES],
                         ["hq_warning_modal", "cooking_ui_closed", "ingredients_exhausted", "daily_proficiency_full"])


if __name__ == "__main__":
    unittest.main()
