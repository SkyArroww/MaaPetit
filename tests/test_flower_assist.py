"""Offline tests for resident flower sweep (`walk_hold`), step/continuous watering, and standard tree chopping."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from arrowpetit.agent.daily import exploration as exp_mod
from arrowpetit.agent.daily import flower_assist as fa_mod
from arrowpetit.agent.daily.flower_assist import (
    AutoChopConfig,
    AutoChopController,
    AutoWaterConfig,
    AutoWaterController,
    LEFT_MOUSE_BUTTON,
    WalkHoldConfig,
    WalkHoldPickupController,
)
from arrowpetit.agent.stamina.vision import FoodStatus
from arrowpetit.agent.game_keys import Binding, GameKeys
from arrowpetit.agent.navigation.models import NavigationError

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
            {"ArrowPetit_Assist_PickupFilter": {"custom_action_param": {"mode": "walk_hold"}}},
        )

        for key in ("AssistWalkHoldTiming", "AssistAutoWaterTiming", "AssistAutoChopTiming"):
            self.assertIn(key, cfg["global_option"])
            self.assertIn(key, cfg["option"])

        for switch_key, node_name in (
            ("AssistAutoWater", "ArrowPetit_Assist_AutoWater"),
            ("AssistAutoChop", "ArrowPetit_Assist_AutoChop"),
        ):
            opt = cfg["option"][switch_key]
            self.assertEqual(opt["default_case"], "No")
            self.assertEqual(
                {c["name"]: c["pipeline_override"] for c in opt["cases"]},
                {
                    "Yes": {node_name: {"custom_action_param": {"value": True}}},
                    "No": {node_name: {"custom_action_param": {"value": False}}},
                },
            )

        pipeline = json.loads((ROOT / "resource/pipeline/exploration.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline["ArrowPetit_Assist_AutoWater"]["custom_action_param"], {"value": False})
        self.assertEqual(pipeline["ArrowPetit_Assist_AutoChop"]["custom_action_param"], {"value": False})
        self.assertIn("walk_s", pipeline["ArrowPetit_Assist_AutoWaterConfig"]["custom_action_param"])
        self.assertIn("chop_hold_s", pipeline["ArrowPetit_Assist_AutoChopConfig"]["custom_action_param"])

        for locale in ("zh_cn", "en_us", "vi_vn"):
            i18n = json.loads((ROOT / f"resource/i18n/{locale}.json").read_text(encoding="utf-8"))
            for key in (
                "option.AssistPickupMode.case.walk_hold",
                "option.AssistWalkHoldTiming.label",
                "option.AssistAutoWater.label",
                "option.AssistAutoWaterTiming.label",
                "option.AssistAutoChop.label",
                "option.AssistAutoChopTiming.label",
            ):
                self.assertIn(key, i18n)


class TestWalkHoldAndAutoWaterUnits(unittest.TestCase):
    def test_walk_hold_advance_into_center_once_per_spot(self) -> None:
        adapter = _FakeAdapter(fg_state=[True])
        ctrl = _make_controller(adapter.events)
        w_code = ord("W")
        now = [1.0]

        def pause(sec: float) -> bool:
            now[0] += sec
            return True

        wh = WalkHoldPickupController(
            forward=Binding("key", w_code),
            config=WalkHoldConfig(walk_advance_s=0.25, pickup_hold_s=0.90),
        )
        with patch.object(fa_mod, "is_any_key_down", return_value=False):
            self.assertTrue(wh.ensure_forward(adapter, ctrl, allowed=True, now=now[0]))
            t0 = now[0]
            wh.prepare_for_pickup(adapter, pause_fn=pause, is_stopped=lambda: False, now_fn=lambda: now[0])
            # Advanced 0.25s + 0.05s settle = 0.30s
            self.assertAlmostEqual(now[0] - t0, 0.30, delta=0.04)
            self.assertFalse(wh.is_holding)
            # Second consecutive pickup at same spot must NOT advance again
            t1 = now[0]
            wh.prepare_for_pickup(adapter, pause_fn=pause, is_stopped=lambda: False, now_fn=lambda: now[0])
            self.assertEqual(now[0], t1)
            # After spot clears, next hit will advance again
            wh.on_spot_clear()
            self.assertTrue(wh.ensure_forward(adapter, ctrl, allowed=True, now=now[0]))
            t2 = now[0]
            wh.prepare_for_pickup(adapter, pause_fn=pause, is_stopped=lambda: False, now_fn=lambda: now[0])
            self.assertAlmostEqual(now[0] - t2, 0.30, delta=0.04)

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

    def test_auto_water_step_mode_cycles_and_rewaters_after_eat_interrupt(self) -> None:
        adapter = _FakeAdapter(fg_state=[True])
        ctrl = _make_controller(adapter.events)
        w_code = ord("W")
        aw = AutoWaterController(
            forward=Binding("key", w_code),
            config=AutoWaterConfig(walk_s=0.30, water_s=0.40),
        )

        with patch.object(fa_mod, "is_any_key_down", return_value=False):
            # Start watering at t=0.0
            self.assertTrue(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=0.0))
            self.assertIn(LEFT_MOUSE_BUTTON, adapter.buttons)
            self.assertNotIn(w_code, adapter.held)
            # Halfway through watering (0.20s), eating interrupts -> releases LMB and rewinds water timer
            self.assertTrue(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=0.20))
            self.assertFalse(aw.sync(adapter, ctrl, allowed=True, eat_blocked=True, now=0.25))
            self.assertEqual(adapter.buttons, set())
            # Eat finishes at t=3.0 -> re-starts full 0.40s watering at same spot!
            self.assertTrue(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=3.0))
            self.assertEqual(aw.resumes, 1)
            self.assertIn(LEFT_MOUSE_BUTTON, adapter.buttons)
            # Still watering at 3.25 (0.25s < 0.40s)
            self.assertTrue(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=3.25))
            self.assertIn(LEFT_MOUSE_BUTTON, adapter.buttons)
            # Finishes watering at 3.45 -> releases LMB
            self.assertTrue(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=3.45))
            self.assertNotIn(LEFT_MOUSE_BUTTON, adapter.buttons)
            # Settle 0.08s -> enters walk phase and presses W
            self.assertTrue(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=3.55))
            self.assertTrue(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=3.60))
            self.assertIn(w_code, adapter.held)
            self.assertNotIn(LEFT_MOUSE_BUTTON, adapter.buttons)
            # Finishes walking 0.30s -> releases W
            self.assertTrue(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=3.95))
            self.assertNotIn(w_code, adapter.held)

    def test_auto_water_manual_eat_key_pauses_and_resumes(self) -> None:
        adapter = _FakeAdapter(fg_state=[True])
        ctrl = _make_controller(adapter.events)
        w_code, z_code = ord("W"), ord("Z")
        aw = AutoWaterController(forward=Binding("key", w_code), food=Binding("key", z_code))

        with patch.object(fa_mod, "is_any_key_down", return_value=False):
            self.assertTrue(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=10.0))
        with patch.object(fa_mod, "is_any_key_down", side_effect=lambda vks: z_code in vks):
            self.assertFalse(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=10.5))
        with patch.object(fa_mod, "is_any_key_down", return_value=False):
            self.assertFalse(aw.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=12.0))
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

    def test_auto_chop_full_cycle_and_eat_compensation(self) -> None:
        adapter = _FakeAdapter(fg_state=[True])
        ctrl = _make_controller(adapter.events)
        w_code, d_code, f_code = ord("W"), ord("D"), ord("F")
        now = [0.0]

        def pause(sec: float) -> bool:
            now[0] += sec
            return True

        ac = AutoChopController(
            forward=Binding("key", w_code),
            right=Binding("key", d_code),
            interact=Binding("key", f_code),
            config=AutoChopConfig(chop_hold_s=1.0, pickup_hold_s=0.4, step_d_s=0.5, face_w_s=0.06),
        )

        with patch.object(fa_mod, "is_any_key_down", return_value=False):
            # Step 1: start chop at t=0.0, hold for 0.6s
            ac.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=now[0], pause_fn=pause, now_fn=lambda: now[0])
            for _ in range(6):
                now[0] += 0.1
                ac.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=now[0], pause_fn=pause, now_fn=lambda: now[0])
            self.assertEqual(ac.phase, "chop")
            self.assertIn(LEFT_MOUSE_BUTTON, adapter.buttons)

            # Eat interrupts mid-chop! Elapsed (0.6s) is compensated by -0.45s -> 0.15s kept (0.85s remaining!)
            now[0] += 0.05
            ac.sync(adapter, ctrl, allowed=True, eat_blocked=True, now=now[0], pause_fn=pause, now_fn=lambda: now[0])
            self.assertEqual(adapter.buttons, set())
            self.assertEqual(ac.phase, "chop")

            # Eat ends at +2.5s; must NOT complete after only 0.4s (would have been wrong without compensation!)
            now[0] += 2.5
            ac.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=now[0], pause_fn=pause, now_fn=lambda: now[0])
            self.assertEqual(ac.chop_resumes, 1)
            for _ in range(4):
                now[0] += 0.1
                ac.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=now[0], pause_fn=pause, now_fn=lambda: now[0])
            self.assertEqual(ac.phase, "chop")  # still compensating!

            # Run through remaining chop + pickup + step_d + face_w -> back to chop
            for _ in range(70):
                now[0] += 0.05
                ac.sync(adapter, ctrl, allowed=True, eat_blocked=False, now=now[0], pause_fn=pause, now_fn=lambda: now[0])
                if ac.trees_chopped == 1 and ac.phase == "chop" and LEFT_MOUSE_BUTTON in adapter.buttons:
                    break
            ac.release(adapter)

        self.assertEqual(ac.trees_chopped, 1)
        self.assertEqual(
            adapter.events,
            [
                ("mouse_down", LEFT_MOUSE_BUTTON),   # initial chop
                ("mouse_up", LEFT_MOUSE_BUTTON),     # interrupted by eat
                ("mouse_down", LEFT_MOUSE_BUTTON),   # resumed + compensated chop
                ("mouse_up", LEFT_MOUSE_BUTTON),     # chop finished
                ("key_down", f_code),                # pickup drops
                ("key_up", f_code),
                ("key_down", d_code),                # step right to next tree
                ("key_up", d_code),
                ("key_down", w_code),                # tap W to face tree
                ("key_up", w_code),
                ("mouse_down", LEFT_MOUSE_BUTTON),   # next tree chop begins
                ("mouse_up", LEFT_MOUSE_BUTTON),     # final release
            ],
        )


class TestFlowerAssistLoopIntegration(unittest.TestCase):
    def _build_exploration(
        self,
        *,
        enabled_nodes: set[str],
        pickup_mode: str = "tap",
        fg_state: list[bool],
        node_params: dict[str, dict[str, object]] | None = None,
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
        return exp, adapter, node_params or {}

    def test_walk_hold_sweeps_pauses_w_picks_dense_flowers_and_resumes_w(self) -> None:
        fg = [True]
        exp, adapter, nparams = self._build_exploration(
            enabled_nodes={"ArrowPetit_Assist_Pickup"},
            pickup_mode="walk_hold",
            fg_state=fg,
        )
        hit = SimpleNamespace(label="拾取", kind="template")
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
            patch.object(exp_mod, "node_action_params", side_effect=lambda _ctx, name: nparams.get(name, {})),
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
        exp, adapter, nparams = self._build_exploration(
            enabled_nodes={"ArrowPetit_Assist_AutoWater", "ArrowPetit_Assist_AutoEat"},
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
        exp._is_tab_hud_visible.side_effect = lambda _frame: LEFT_MOUSE_BUTTON not in adapter.buttons

        eat_tapped = [False]

        def _fake_press_key(name: str, post_delay: float = 0.0) -> bool:
            del post_delay
            if name == "food":
                eat_tapped[0] = True
                adapter.events.append(("eat_z", z_code))
                return True
            return False

        exp.press_key = _fake_press_key

        class _FakeFoodVision:
            ready = True

            def __init__(self, **_kw) -> None:
                pass

            def is_hud_visible(self, _frame) -> bool:
                return True

            def eat_rejected(self, _frame) -> bool:
                return False

            def inspect(self, _frame) -> FoodStatus:
                if now[0] >= 20.6 and not eat_tapped[0]:
                    return FoodStatus(hud_visible=True, hunger_zero=True, food_configured=True)
                return FoodStatus(hud_visible=True, hunger_zero=False, food_configured=True)

            def inspect_resident(self, _frame, *, hud_clear: bool, now: float) -> FoodStatus:
                del hud_clear
                if now >= 20.6 and not eat_tapped[0]:
                    return FoodStatus(hud_visible=True, hunger_zero=True, food_configured=True)
                return FoodStatus(hud_visible=True, hunger_zero=False, food_configured=True)

        with (
            patch.object(exp_mod, "active_session", return_value=None),
            patch.object(exp_mod, "wall_time", clock),
            patch.object(exp_mod, "node_action_params", side_effect=lambda _ctx, name: nparams.get(name, {})),
            patch.object(fa_mod, "is_any_key_down", return_value=False),
            patch("arrowpetit.agent.stamina.FoodVision", _FakeFoodVision),
            patch("arrowpetit.agent.stamina.engine.is_food_bag", return_value=False),
            patch("arrowpetit.agent.stamina.engine.resolve_resident_prompt", return_value=False),
            patch("arrowpetit.agent.fishing_vision.is_map_overlay_frame", return_value=False),
            patch("arrowpetit.agent.fishing_vision.detect_incoming_call_popup", return_value=None),
            patch("arrowpetit.agent.fishing_vision.detect_friend_summary_popup", return_value=None),
        ):
            self.assertTrue(exp.run_assist())

        self.assertEqual(adapter.held, set())
        self.assertEqual(adapter.buttons, set())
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

    def test_auto_chop_yields_to_auto_eat_compensates_chop_and_completes_row_step(self) -> None:
        fg = [True]
        exp, adapter, nparams = self._build_exploration(
            enabled_nodes={"ArrowPetit_Assist_AutoChop", "ArrowPetit_Assist_AutoEat"},
            fg_state=fg,
            node_params={
                "ArrowPetit_Assist_AutoChopConfig": {
                    "chop_hold_s": "1.0",
                    "pickup_hold_s": "0.3",
                    "step_d_s": "0.4",
                    "face_w_s": "0.05",
                }
            },
        )
        now = [30.0]
        clock = Mock()
        clock.monotonic.side_effect = lambda: now[0]

        def pause(sec: float) -> bool:
            now[0] += sec
            if now[0] >= 36.2:
                exp.context.tasker.stopping = True
                return False
            return True

        exp._assist_pause = pause
        w_code = exp.game_keys.get("forward").code
        d_code = exp.game_keys.get("right").code
        f_code = exp.game_keys.get("interact").code
        z_code = exp.game_keys.get("food").code
        exp._is_tab_hud_visible.side_effect = lambda _frame: LEFT_MOUSE_BUTTON not in adapter.buttons

        eat_tapped = [False]

        def _fake_press_key(name: str, post_delay: float = 0.0) -> bool:
            del post_delay
            if name == "food":
                eat_tapped[0] = True
                adapter.events.append(("eat_z", z_code))
                return True
            return False

        exp.press_key = _fake_press_key

        class _FakeFoodVision:
            ready = True

            def __init__(self, **_kw) -> None:
                pass

            def is_hud_visible(self, _frame) -> bool:
                return True

            def eat_rejected(self, _frame) -> bool:
                return False

            def inspect(self, _frame) -> FoodStatus:
                if now[0] >= 30.45 and not eat_tapped[0]:
                    return FoodStatus(hud_visible=True, hunger_zero=True, food_configured=True)
                return FoodStatus(hud_visible=True, hunger_zero=False, food_configured=True)

            def inspect_resident(self, _frame, *, hud_clear: bool, now: float) -> FoodStatus:
                del hud_clear
                # Trigger hunger mid-chop at t >= 30.45
                if now >= 30.45 and not eat_tapped[0]:
                    return FoodStatus(hud_visible=True, hunger_zero=True, food_configured=True)
                return FoodStatus(hud_visible=True, hunger_zero=False, food_configured=True)

        with (
            patch.object(exp_mod, "active_session", return_value=None),
            patch.object(exp_mod, "wall_time", clock),
            patch.object(exp_mod, "node_action_params", side_effect=lambda _ctx, name: nparams.get(name, {})),
            patch.object(fa_mod, "is_any_key_down", return_value=False),
            patch("arrowpetit.agent.stamina.FoodVision", _FakeFoodVision),
            patch("arrowpetit.agent.stamina.engine.is_food_bag", return_value=False),
            patch("arrowpetit.agent.stamina.engine.resolve_resident_prompt", return_value=False),
            patch("arrowpetit.agent.fishing_vision.is_map_overlay_frame", return_value=False),
            patch("arrowpetit.agent.fishing_vision.detect_incoming_call_popup", return_value=None),
            patch("arrowpetit.agent.fishing_vision.detect_friend_summary_popup", return_value=None),
        ):
            self.assertTrue(exp.run_assist())

        self.assertEqual(adapter.held, set())
        self.assertEqual(adapter.buttons, set())
        # Verify full sequence:
        # chop starts -> interrupted by eat -> Z tapped -> resumes chop -> pickup F -> step D -> tap W -> next chop!
        self.assertEqual(
            adapter.events[:11],
            [
                ("mouse_down", LEFT_MOUSE_BUTTON),
                ("mouse_up", LEFT_MOUSE_BUTTON),
                ("eat_z", z_code),
                ("mouse_down", LEFT_MOUSE_BUTTON),
                ("mouse_up", LEFT_MOUSE_BUTTON),
                ("key_down", f_code),
                ("key_up", f_code),
                ("key_down", d_code),
                ("key_up", d_code),
                ("key_down", w_code),
                ("key_up", w_code),
            ],
        )


if __name__ == "__main__":
    unittest.main()
