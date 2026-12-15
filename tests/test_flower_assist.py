"""Offline tests for resident flower walk-hold pickup (`walk_hold`) and one-key auto-watering (`AssistAutoWater`)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from maapetit.agent.daily import exploration as exp_mod
from maapetit.agent.daily import flower_assist as fa_mod
from maapetit.agent.daily.flower_assist import AutoWaterController, LEFT_MOUSE_BUTTON, WalkHoldPickupController
from maapetit.agent.food_vision import FoodStatus
from maapetit.agent.game_keys import Binding, GameKeys
from maapetit.agent.navigation.models import NavigationError

ROOT = Path(__file__).resolve().parents[1]


class _FakeAdapter:
    def __init__(self, *, fg_state: list[bool], fail_mouse_down: bool = False) -> None:
        self.capture_requires_foreground = False
        self.held: set[int] = set()
        self.buttons: set[int] = set()
        self.events: list[tuple[str, int]] = []
        self._fg_state = fg_state
        self.fail_mouse_down = fail_mouse_down

    def window_alive(self) -> bool:
        return True

    def minimized(self) -> bool:
        return False

    def foreground(self) -> bool:
        return self._fg_state[0]

    def release_key(self, code: int, *, strict: bool = False) -> None:
        del strict
        if code in self.held:
            self.held.discard(code)
            self.events.append(("key_up", code))

    def mouse_down(self, button: int = 0) -> None:
        if self.fail_mouse_down:
            raise NavigationError("cursor out of bounds")
        self.buttons.add(button)
        self.events.append(("mouse_down", button))

    def release_mouse(self, button: int) -> None:
        if button in self.buttons:
            self.buttons.discard(button)
            self.events.append(("mouse_up", button))

    def release(self) -> None:
        for code in list(self.held):
            self.release_key(code)
        for btn in list(self.buttons):
            self.release_mouse(btn)


def _make_controller(events: list[tuple[str, int]]) -> Mock:
    ctrl = Mock()

    def _key_down(code: int):
        events.append(("key_down", code))
        return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True))

    def _key_up(code: int):
        events.append(("key_up_ctrl", code))
        return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True))

    def _click_key(code: int):
        events.append(("click_key", code))
        return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True))

    ctrl.post_key_down.side_effect = _key_down
    ctrl.post_key_up.side_effect = _key_up
    ctrl.post_click_key.side_effect = _click_key
    return ctrl


class TestFlowerAssistSchema(unittest.TestCase):
    def test_exploration_json_and_pipeline_wiring(self) -> None:
        cfg = json.loads((ROOT / "tasks/Exploration.json").read_text(encoding="utf-8"))
        pickup_cases = {c["name"]: c["pipeline_override"] for c in cfg["option"]["AssistPickupMode"]["cases"]}
        self.assertIn("walk_hold", pickup_cases)
        self.assertEqual(
            pickup_cases["walk_hold"],
            {"MaaPetit_Assist_PickupFilter": {"custom_action_param": {"mode": "walk_hold"}}},
        )

        water_opt = cfg["option"]["AssistAutoWater"]
        self.assertEqual(water_opt["default_case"], "No")
        self.assertEqual(
            {c["name"]: c["pipeline_override"] for c in water_opt["cases"]},
            {
                "Yes": {"MaaPetit_Assist_AutoWater": {"custom_action_param": {"value": True}}},
                "No": {"MaaPetit_Assist_AutoWater": {"custom_action_param": {"value": False}}},
            },
        )

        pipeline = json.loads((ROOT / "resource/pipeline/exploration.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline["MaaPetit_Assist_AutoWater"]["custom_action_param"], {"value": False})

        for locale in ("zh_cn", "en_us"):
            i18n = json.loads((ROOT / f"resource/i18n/{locale}.json").read_text(encoding="utf-8"))
            self.assertIn("option.AssistPickupMode.case.walk_hold", i18n)
            self.assertIn("option.AssistAutoWater.label", i18n)
            self.assertIn("option.AssistAutoWater.description", i18n)


class TestWalkHoldAndAutoWaterUnits(unittest.TestCase):
    def test_walk_hold_respects_user_brake_and_releases_cleanly(self) -> None:
        fg = [True]
        adapter = _FakeAdapter(fg_state=fg)
        ctrl = _make_controller(adapter.events)
        w_code, s_code = ord("W"), ord("S")
        wh = WalkHoldPickupController(forward=Binding("key", w_code), backward=Binding("key", s_code))

        with patch.object(fa_mod, "is_any_key_down", return_value=False):
            self.assertTrue(wh.ensure_forward(adapter, ctrl, allowed=True, now=1.0))
            self.assertTrue(wh.is_holding)
            self.assertIn(w_code, adapter.held)

        # Pressing S brakes and releases W immediately
        with patch.object(fa_mod, "is_any_key_down", side_effect=lambda vks: s_code in vks):
            self.assertFalse(wh.ensure_forward(adapter, ctrl, allowed=True, now=1.2))
            self.assertFalse(wh.is_holding)
            self.assertNotIn(w_code, adapter.held)

        self.assertEqual(adapter.events, [("key_down", w_code), ("key_up", w_code)])

    def test_auto_water_rolls_back_w_if_mouse_down_fails(self) -> None:
        adapter = _FakeAdapter(fg_state=[True], fail_mouse_down=True)
        ctrl = _make_controller(adapter.events)
        w_code = ord("W")
        aw = AutoWaterController(forward=Binding("key", w_code))

        with patch.object(fa_mod, "is_any_key_down", return_value=False):
            self.assertFalse(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=5.0))
        self.assertEqual(adapter.held, set())
        self.assertEqual(adapter.buttons, set())
        self.assertEqual(adapter.events, [("key_down", w_code), ("key_up", w_code)])

    def test_auto_water_manual_eat_key_pauses_and_resumes(self) -> None:
        adapter = _FakeAdapter(fg_state=[True])
        ctrl = _make_controller(adapter.events)
        w_code, z_code = ord("W"), ord("Z")
        aw = AutoWaterController(forward=Binding("key", w_code), food=Binding("key", z_code))

        with patch.object(fa_mod, "is_any_key_down", return_value=False):
            self.assertTrue(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=10.0))
        self.assertIn(w_code, adapter.held)
        self.assertIn(LEFT_MOUSE_BUTTON, adapter.buttons)

        # User presses Z manually -> releases LMB then W
        with patch.object(fa_mod, "is_any_key_down", side_effect=lambda vks: z_code in vks):
            self.assertFalse(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=10.5))
        self.assertEqual(adapter.held, set())
        self.assertEqual(adapter.buttons, set())

        # Still inside guard window -> stays released
        with patch.object(fa_mod, "is_any_key_down", return_value=False):
            self.assertFalse(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=12.0))
            # Past guard window -> re-engages W + LMB and counts resume
            self.assertTrue(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=13.0))

        self.assertEqual(aw.resumes, 1)
        self.assertEqual(
            adapter.events,
            [
                ("key_down", w_code),
                ("mouse_down", LEFT_MOUSE_BUTTON),
                ("mouse_up", LEFT_MOUSE_BUTTON),
                ("key_up", w_code),
                ("key_down", w_code),
                ("mouse_down", LEFT_MOUSE_BUTTON),
            ],
        )


class TestFlowerAssistLoopIntegration(unittest.TestCase):
    def _build_exploration(
        self,
        *,
        enabled_nodes: set[str],
        pickup_mode: str = "tap",
        fg_state: list[bool],
    ):
        with patch.object(exp_mod.Runtime, "__init__", return_value=None):
            exp = exp_mod.Exploration(None)
        adapter = _FakeAdapter(fg_state=fg_state)
        exp.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        exp.controller = _make_controller(adapter.events)
        exp.game_keys = GameKeys()
        exp.frame_viewport = None
        exp._detector = SimpleNamespace(ready=True, detect=lambda *a, **kw: None)
        exp._pickup = SimpleNamespace(
            ready=True,
            exact_labels=("拾取",),
            blacklist=(),
            extra_whitelist=(),
            configure_filter=lambda **kw: None,
            detect=Mock(return_value=None),
        )
        exp._pickup_mode = lambda: pickup_mode
        exp._pickup_filter_config = lambda: (("拾取",), (), ())
        exp._feature_enabled = lambda name, _default: name in enabled_nodes
        exp._foreground_input = lambda: adapter
        exp._choice_mode = lambda: "first"
        exp._choice_blacklist_config = lambda: (True, (), ())
        exp._is_tab_hud_visible = Mock(return_value=True)
        exp._load_tool_tab_template = Mock()
        exp.log = Mock()
        exp._capture_assist = Mock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
        return exp, adapter

    def test_walk_hold_sweeps_pauses_w_picks_dense_flowers_and_resumes_w(self) -> None:
        fg = [True]
        exp, adapter = self._build_exploration(
            enabled_nodes={"MaaPetit_Assist_Pickup"},
            pickup_mode="walk_hold",
            fg_state=fg,
        )
        hit = SimpleNamespace(label="拾取", kind="template")
        # Poll 1: empty -> hold W; Poll 2: flower -> release W + hold F;
        # Poll 3: second dense flower -> keep W released + hold F; Poll 4+: clear -> resume W.
        scripted = [None, hit, hit]
        poll_idx = [0]

        def _detect(*_a, **_kw):
            idx = poll_idx[0]
            poll_idx[0] += 1
            return scripted[idx] if idx < len(scripted) else None

        exp._pickup.detect.side_effect = _detect

        now = [10.0]
        clock = Mock()
        clock.monotonic.side_effect = lambda: now[0]

        def pause(sec: float) -> bool:
            now[0] += sec
            if now[0] >= 12.2:
                exp.context.tasker.stopping = True
                return False
            return True

        exp._assist_pause = pause
        w_code = exp.game_keys.get("forward").code
        f_code = exp.game_keys.get("interact").code

        with (
            patch.object(exp_mod, "active_session", return_value=None),
            patch.object(exp_mod, "wall_time", clock),
            patch.object(fa_mod, "is_any_key_down", return_value=False),
        ):
            self.assertTrue(exp.run_assist())

        self.assertEqual(adapter.held, set())
        self.assertEqual(
            adapter.events,
            [
                ("key_down", w_code),
                ("key_up", w_code),
                ("key_down", f_code),
                ("key_up", f_code),
                ("key_down", f_code),
                ("key_up", f_code),
                ("key_down", w_code),
                ("key_up", w_code),
            ],
        )

    def test_auto_water_yields_to_auto_eat_even_when_tool_hides_tab_and_resumes(self) -> None:
        fg = [True]
        exp, adapter = self._build_exploration(
            enabled_nodes={"MaaPetit_Assist_AutoWater", "MaaPetit_Assist_AutoEat"},
            fg_state=fg,
        )
        now = [20.0]
        clock = Mock()
        clock.monotonic.side_effect = lambda: now[0]

        def pause(sec: float) -> bool:
            now[0] += sec
            if now[0] >= 25.0:
                exp.context.tasker.stopping = True
                return False
            return True

        exp._assist_pause = pause
        w_code = exp.game_keys.get("forward").code
        z_code = exp.game_keys.get("food").code

        # Tab icon is hidden while watering (LMB held), and returns once LMB is released!
        exp._is_tab_hud_visible.side_effect = lambda _frame: LEFT_MOUSE_BUTTON not in adapter.buttons

        eat_tapped = [False]

        def _fake_tap_food(code: int) -> bool:
            eat_tapped[0] = True
            adapter.events.append(("eat_z", code))
            return True

        exp._tap_food = _fake_tap_food

        class _FakeFoodVision:
            ready = True

            def __init__(self, **_kw) -> None:
                pass

            def is_hud_visible(self, _frame) -> bool:
                return True

            def eat_rejected(self, _frame) -> bool:
                return False

            def inspect_resident(self, _frame, *, hud_clear: bool, now: float) -> FoodStatus:
                del hud_clear
                # Trigger hunger_zero at t >= 20.6 until Z has been tapped
                if now >= 20.6 and not eat_tapped[0]:
                    return FoodStatus(hud_visible=True, hunger_zero=True, food_configured=True)
                return FoodStatus(hud_visible=True, hunger_zero=False, food_configured=True)

        with (
            patch.object(exp_mod, "active_session", return_value=None),
            patch.object(exp_mod, "wall_time", clock),
            patch.object(fa_mod, "is_any_key_down", return_value=False),
            patch("maapetit.agent.food_vision.FoodVision", _FakeFoodVision),
            patch("maapetit.agent.food_vision.is_food_bag", return_value=False),
            patch("maapetit.agent.food_vision.dismiss_overeat_confirm", return_value=False),
            patch("maapetit.agent.fishing_vision.is_map_overlay_frame", return_value=False),
            patch("maapetit.agent.fishing_vision.detect_incoming_call_popup", return_value=None),
            patch("maapetit.agent.fishing_vision.detect_friend_summary_popup", return_value=None),
        ):
            self.assertTrue(exp.run_assist())

        self.assertEqual(adapter.held, set())
        self.assertEqual(adapter.buttons, set())
        # Verify exact lifecycle:
        # 1) start W + LMB
        # 2) hunger_zero hits -> release LMB + W BEFORE pressing Z
        # 3) eat_z fires
        # 4) after AUTO_EAT_GUARD finishes -> re-press W + LMB
        # 5) clean release on stop
        self.assertEqual(
            adapter.events,
            [
                ("key_down", w_code),
                ("mouse_down", LEFT_MOUSE_BUTTON),
                ("mouse_up", LEFT_MOUSE_BUTTON),
                ("key_up", w_code),
                ("eat_z", z_code),
                ("key_down", w_code),
                ("mouse_down", LEFT_MOUSE_BUTTON),
                ("mouse_up", LEFT_MOUSE_BUTTON),
                ("key_up", w_code),
            ],
        )


if __name__ == "__main__":
    unittest.main()
