"""The refactored cooking layers over the real ``Runtime`` on Linux and macOS controllers: every
click, drag and wheel tick reaches the platform's own input, and what exists only on Windows is
reported as not sent. The controllers are fakes; no physical event is posted."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arrowpetit.agent.daily.runtime import Runtime
from arrowpetit.agent.game_keys import GameKeys
from arrowpetit.agent.mac import pointer, window
from arrowpetit.agent.mac.controller import MacController
from arrowpetit.agent.mac.input import MacForegroundInput
from arrowpetit.agent.navigation.controller import LinuxForegroundInput
from arrowpetit.agent.next.l1 import runtime_adapter
from arrowpetit.agent.next.l1.ops import Sent
from arrowpetit.agent.next.l1.runtime_adapter import RuntimeOps
from arrowpetit.agent.next.l2.cooking_catalog import CookingCatalogVision
from arrowpetit.agent.next.l2.cooking_inventory import CookingInventoryVision, DetectionFailed
from arrowpetit.agent.task_control import TaskStopped

FRAME = np.zeros((720, 1280, 3), np.uint8)
CATALOG = "arrowpetit.agent.next.l2.cooking_catalog"
INVENTORY = "arrowpetit.agent.next.l2.cooking_inventory"


class Job:
    succeeded = True

    def wait(self):
        return self


class LinuxController:
    """What MaaFramework's Linux controller offers; ``refused`` names inputs that fail."""

    connected = True

    def __init__(self):
        self.info = {"type": "linux"}
        self.events = []
        self.refused = set()

    def _post(self, name, *args):
        self.events.append((name, *args))
        job = Job()
        job.succeeded = name not in self.refused
        return job

    def post_click(self, x, y):
        return self._post("click", x, y)

    def post_click_key(self, key):
        return self._post("key", key)

    def post_touch_down(self, x, y, contact=0):
        return self._post("down", x, y)

    def post_touch_move(self, x, y, contact=0):
        return self._post("move", x, y)

    def post_touch_up(self, contact=0):
        return self._post("up")

    def post_swipe(self, x1, y1, x2, y2, duration, contact=0):
        return self._post("swipe", x1, y1, x2, y2)

    def post_scroll(self, dx, dy):
        return self._post("wheel", dy)


def runtime_over(controller, adapter) -> Runtime:
    """A ``Runtime`` without its game: the frame is blank, the input path is the real one."""
    runtime = Runtime.__new__(Runtime)
    runtime.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    runtime.controller = controller
    runtime.allow_background = False
    runtime.game_keys = GameKeys()
    runtime._input = adapter
    runtime.capture = lambda **_: FRAME  # type: ignore[method-assign]
    runtime.log = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return runtime


class PlatformCases:
    """The checks both systems share. ``events`` lists what reached the platform's input."""

    CLICK, DRAG = "click", "swipe"  # the event a click and a drag without an end hold start with
    runtime: Runtime
    events: list

    def setUp(self):
        off_windows = patch.object(runtime_adapter, "WINDOWS", False)
        off_windows.start()
        self.addCleanup(off_windows.stop)  # type: ignore[attr-defined]
        self.connect()
        self.ops = RuntimeOps(self.runtime)

    def connect(self):
        raise NotImplementedError

    def names(self):
        return [event[0] for event in self.events]

    def test_the_windows_only_retry_is_not_sent_and_nothing_is_disturbed(self):
        seen = self.ops.observe()
        for command in (self.ops.native_click(1, 2, basis=seen), self.ops.native_wheel(1, 2, delta=-480, basis=seen)):
            self.assertEqual((command.state, command.stale), (Sent.NOT_SENT, False))
        self.assertEqual(self.events, [])
        self.assertTrue(self.ops.is_current(seen))  # nothing went out: the picture still holds
        self.ops.invalidate()
        self.assertTrue(self.ops.native_click(1, 2, basis=seen).stale)
        self.runtime.context.tasker.stopping = True
        with self.assertRaises(TaskStopped):
            self.ops.native_wheel(1, 2, delta=-480)

    def test_the_recipe_list_turns_a_page_by_dragging(self):
        catalog = CookingCatalogVision(self.ops)
        with patch(f"{CATALOG}.catalog_thumb", return_value=(300, 360)), \
                patch(f"{CATALOG}.catalog_moved", return_value=True):
            self.assertIsNotNone(catalog.scroll(catalog.observe()))
        names = self.names()
        self.assertEqual((names.count("down"), names.count("up"), names.count("wheel")), (1, 1, 0))
        self.assertLess(names.index("down"), names.index("up"))

    def scroll_by_wheel(self, travel):
        """The drag does not move the list, the wheel moves its thumb by ``travel``."""
        catalog = CookingCatalogVision(self.ops)

        def thumb(*_):
            return (300 + travel, 400 + travel) if "wheel" in self.names() else (300, 400)

        with patch(f"{CATALOG}.catalog_thumb", side_effect=thumb), \
                patch(f"{CATALOG}.catalog_moved", side_effect=lambda *_: "wheel" in self.names()):
            return catalog.scroll(catalog.observe())

    def test_the_recipe_list_falls_back_to_the_ordinary_wheel(self):
        self.assertIsNotNone(self.scroll_by_wheel(40))
        self.assertEqual([event for event in self.events if event[0] == "wheel"], [("wheel", -120)] * 3)

    def test_a_wheel_that_goes_too_far_stops_instead_of_skipping_dishes(self):
        with self.assertRaisesRegex(DetectionFailed, "可能漏过一行"):
            self.scroll_by_wheel(95)

    def test_a_missed_category_click_is_repeated(self):
        inventory = CookingInventoryVision(self.ops, SimpleNamespace())  # type: ignore[arg-type]
        labels = iter(["水果类"] * 3 + ["全部"])
        with patch.object(CookingInventoryVision, "category", side_effect=lambda *_: next(labels)), \
                patch(f"{INVENTORY}.strip_position", return_value=(300, False)):
            inventory.select_category(0, "全部")
        self.assertEqual(self.names().count(self.CLICK), 2)

    def test_the_ingredient_list_pages_by_its_thumb_and_then_by_the_wheel(self):
        inventory = CookingInventoryVision(self.ops, SimpleNamespace())  # type: ignore[arg-type]

        def thumb(*_):
            return (330, 430) if "wheel" in self.names() else (300, 400)

        with patch.object(CookingInventoryVision, "thumb", side_effect=thumb):
            self.assertIsNotNone(inventory.scroll(inventory.observe()))
        self.assertIn("wheel", self.names())
        self.assertIn(self.DRAG, self.names()[:self.names().index("wheel")])  # tried first


class LinuxTest(PlatformCases, unittest.TestCase):
    def connect(self):
        controller = LinuxController()
        self.events = controller.events
        self.controller = controller
        self.runtime = runtime_over(controller, LinuxForegroundInput(controller, lambda: False, bindings=GameKeys()))  # type: ignore[arg-type]

    def test_a_controller_without_a_wheel_ends_in_an_error_not_in_a_short_list(self):
        self.controller.refused = {"wheel"}
        catalog = CookingCatalogVision(self.ops)
        with patch(f"{CATALOG}.catalog_thumb", return_value=(300, 360)), \
                patch(f"{CATALOG}.catalog_moved", return_value=False):
            with self.assertRaisesRegex(DetectionFailed, "翻不动"):
                catalog.scroll(catalog.observe())


class MacTest(PlatformCases, unittest.TestCase):
    """The window sits at (100, 200) and shows the 1280x720 picture at half its size (Retina)."""

    CLICK = DRAG = "down"
    BOUNDS = (100, 200, 640, 360)

    def connect(self):
        self.events = []
        identity = {"kCGWindowNumber": 42, "kCGWindowOwnerPID": 123, "kCGWindowName": "星布谷地", "kCGWindowIsOnscreen": True}
        for target, name, value in (
            (window, "window_info", lambda *_: identity),
            (window, "foreground", lambda *_: True),
            (window, "on_screen", lambda *_: True),
            (window, "bounds", lambda *_: self.BOUNDS),
            (pointer, "move", lambda x, y, **_: self.record("move", x, y)),
            (pointer, "button", lambda button, down, point=None: self.record("down" if down else "up")),
            (pointer, "scroll", lambda dx, dy: self.record("wheel", dy)),
            (pointer, "key", lambda code, down: self.record("key", code, down)),
        ):
            patcher = patch.object(target, name, side_effect=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        controller = MacController(SimpleNamespace(info={"type": "macos", "window_id": 42}))
        controller.frame_size = (1280, 720)
        self.runtime = runtime_over(controller, MacForegroundInput(controller, lambda: False))

    def record(self, *event):
        self.events.append(event)
        return True

    def test_points_land_inside_the_window(self):
        self.assertTrue(self.ops.click(640, 360, basis=self.ops.observe()).sent)
        self.assertEqual(self.events[0], ("move", 420.0, 380.0))
        catalog = CookingCatalogVision(self.ops)
        with patch(f"{CATALOG}.catalog_thumb", return_value=(300, 360)), \
                patch(f"{CATALOG}.catalog_moved", return_value=True):
            catalog.scroll(catalog.observe())
        left, top, width, height = self.BOUNDS
        for name, *point in self.events:
            if name == "move":
                self.assertTrue(left <= point[0] < left + width and top <= point[1] < top + height, point)


if __name__ == "__main__":
    unittest.main()
