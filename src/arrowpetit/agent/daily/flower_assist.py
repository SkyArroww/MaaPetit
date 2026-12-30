"""Isolated controllers for resident flower walk-hold pickup, auto-watering, and standardized tree chopping.

Kept in a standalone module so `daily/exploration.py` only needs minimal hook lines,
making upstream rebases/merges clean and low-conflict.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import Any

from arrowpetit.agent.game_keys import Binding
from arrowpetit.agent.mouse_guard import is_any_key_down
from arrowpetit.agent.navigation.models import NavigationError

VK_ESCAPE = 0x1B
LEFT_MOUSE_BUTTON = 0


def parse_clamped_float(
    params: Mapping[str, Any] | None,
    key: str,
    default: float,
    *,
    lo: float,
    hi: float,
) -> float:
    """Parse a float option from pipeline params with finite clamping and safe fallback."""
    if not isinstance(params, Mapping) or key not in params:
        return default
    raw = params.get(key)
    if raw is None:
        return default
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return min(hi, max(lo, value))


def _is_key_pressed(vk: int | None) -> bool:
    """Return True only when a physical OS key probe confirms the key is pressed."""
    if vk is None:
        return False
    return is_any_key_down((int(vk),)) is True


def _is_binding_held(adapter: Any, binding: Binding) -> bool:
    if binding.kind == "mouse":
        return binding.code in adapter.buttons
    return int(binding.code) in adapter.held


def _press_binding(adapter: Any, controller: Any, binding: Binding) -> bool:
    """Hold a logical binding (`key` or `mouse`) and register it on `adapter` for guaranteed cleanup."""
    if binding.kind == "mouse":
        if binding.code in adapter.buttons:
            return True
        try:
            adapter.mouse_down(binding.code)
        except NavigationError:
            return False
        return True
    code = int(binding.code)
    if code in adapter.held:
        return True
    adapter.held.add(code)
    try:
        pressed = bool(controller.post_key_down(code).wait().succeeded)
    except (OSError, RuntimeError, ValueError):
        pressed = False
    if not pressed:
        adapter.release_key(code, strict=True)
        return False
    return True


def _release_binding(adapter: Any, binding: Binding) -> None:
    """Release a logical binding registered on `adapter` without throwing on focus loss."""
    if binding.kind == "mouse":
        if binding.code in adapter.buttons:
            adapter.release_mouse(binding.code)
        return
    code = int(binding.code)
    if code in adapter.held:
        adapter.release_key(code, strict=True)


def _press_left_mouse(adapter: Any) -> bool:
    if LEFT_MOUSE_BUTTON in adapter.buttons:
        return True
    try:
        adapter.mouse_down(LEFT_MOUSE_BUTTON)
    except NavigationError:
        return False
    return True


def _release_left_mouse(adapter: Any) -> None:
    if LEFT_MOUSE_BUTTON in adapter.buttons:
        adapter.release_mouse(LEFT_MOUSE_BUTTON)


@dataclass(frozen=True)
class WalkHoldConfig:
    walk_advance_s: float = 0.0
    pickup_hold_s: float = 0.65

    @classmethod
    def from_params(cls, params: Mapping[str, Any] | None) -> WalkHoldConfig:
        return cls(
            walk_advance_s=parse_clamped_float(params, "walk_advance_s", 0.0, lo=0.0, hi=1.5),
            pickup_hold_s=parse_clamped_float(params, "walk_hold_s", 0.65, lo=0.20, hi=3.0),
        )


@dataclass(frozen=True)
class AutoWaterConfig:
    walk_s: float = 0.0
    water_s: float = 0.50

    @classmethod
    def from_params(cls, params: Mapping[str, Any] | None) -> AutoWaterConfig:
        return cls(
            walk_s=parse_clamped_float(params, "walk_s", 0.0, lo=0.0, hi=5.0),
            water_s=parse_clamped_float(params, "water_s", 0.50, lo=0.10, hi=5.0),
        )

    @property
    def step_mode(self) -> bool:
        return self.walk_s > 0.0


@dataclass(frozen=True)
class AutoChopConfig:
    chop_hold_s: float = 2.50
    pickup_hold_s: float = 1.20
    step_d_s: float = 0.75
    face_w_s: float = 0.06

    @classmethod
    def from_params(cls, params: Mapping[str, Any] | None) -> AutoChopConfig:
        return cls(
            chop_hold_s=parse_clamped_float(params, "chop_hold_s", 2.50, lo=0.30, hi=15.0),
            pickup_hold_s=parse_clamped_float(params, "pickup_hold_s", 1.20, lo=0.0, hi=5.0),
            step_d_s=parse_clamped_float(params, "step_d_s", 0.75, lo=0.10, hi=5.0),
            face_w_s=parse_clamped_float(params, "face_w_s", 0.06, lo=0.0, hi=1.0),
        )


class WalkHoldPickupController:
    """Hold `forward` (`W`) while sweeping a flower line; optionally step into 3x3 center before holding `F`."""

    BRAKE_SETTLE_SECONDS = 0.05
    ESC_PAUSE_SECONDS = 0.80

    def __init__(
        self,
        *,
        forward: Binding,
        backward: Binding | None = None,
        config: WalkHoldConfig | None = None,
    ) -> None:
        self.forward = forward
        self.backward = backward
        self.config = config or WalkHoldConfig()
        self._holding_forward = False
        self._pause_until = 0.0
        self._picked_at_current_spot = False

    @property
    def is_holding(self) -> bool:
        return self._holding_forward

    @property
    def pickup_hold_seconds(self) -> float:
        return self.config.pickup_hold_s

    def _user_braking(self, now: float) -> bool:
        if _is_key_pressed(VK_ESCAPE):
            self._pause_until = max(self._pause_until, now + self.ESC_PAUSE_SECONDS)
            return True
        if self.backward is not None and self.backward.kind == "key" and _is_key_pressed(self.backward.code):
            return True
        return now < self._pause_until

    def release(self, adapter: Any) -> bool:
        """Release held `W` if currently owned by this controller. Returns True if it was held."""
        was_holding = self._holding_forward
        if was_holding:
            self._holding_forward = False
            _release_binding(adapter, self.forward)
        return was_holding

    def pause_for(self, adapter: Any, seconds: float, *, now: float) -> bool:
        self._pause_until = max(self._pause_until, now + max(0.0, float(seconds)))
        return self.release(adapter)

    def prepare_for_pickup(
        self,
        adapter: Any,
        *,
        pause_fn: Callable[[float], Any],
        is_stopped: Callable[[], bool],
        now_fn: Callable[[], float],
    ) -> bool:
        """Optionally walk `walk_advance_s` into the 3x3 center, then brake and settle before holding `F`."""
        was_walking = self._holding_forward
        if was_walking and not self._picked_at_current_spot and self.config.walk_advance_s > 0.0:
            deadline = now_fn() + self.config.walk_advance_s
            while not is_stopped() and adapter.foreground():
                cur = now_fn()
                if self._user_braking(cur):
                    break
                remaining = deadline - cur
                if remaining <= 0.0:
                    break
                if pause_fn(min(0.03, remaining)) is False:
                    break
        released = self.release(adapter)
        self._picked_at_current_spot = True
        if released and not is_stopped() and adapter.foreground():
            pause_fn(self.BRAKE_SETTLE_SECONDS)
        return released

    def on_spot_clear(self) -> None:
        self._picked_at_current_spot = False

    def ensure_forward(
        self,
        adapter: Any,
        controller: Any,
        *,
        allowed: bool,
        now: float,
    ) -> bool:
        """Maintain `W` down when `allowed` and not user-braking; otherwise release immediately."""
        if not allowed or self._user_braking(now):
            self.release(adapter)
            return False
        if self._holding_forward:
            if _is_binding_held(adapter, self.forward):
                return True
            self._holding_forward = False
        if _press_binding(adapter, controller, self.forward):
            self._holding_forward = True
            return True
        return False


class AutoWaterController:
    """Hold `W` + `LMB` (continuous mode) or alternate water `water_s` / walk `walk_s` (step mode)."""

    EAT_YIELD_SETTLE_SECONDS = 0.16
    EAT_YIELD_GRACE_SECONDS = 0.65
    MANUAL_EAT_GUARD_SECONDS = 2.40
    ESC_PAUSE_SECONDS = 0.80
    RETRY_BACKOFF_SECONDS = 0.45
    WATER_SETTLE_SECONDS = 0.08
    WALK_SETTLE_SECONDS = 0.06

    def __init__(
        self,
        *,
        forward: Binding,
        backward: Binding | None = None,
        food: Binding | None = None,
        config: AutoWaterConfig | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.forward = forward
        self.backward = backward
        self.food = food
        self.config = config or AutoWaterConfig()
        self._log_fn = log_fn
        self._holding_forward = False
        self._holding_left = False
        self._pause_until = 0.0
        self._interrupted_by_eat = False
        self.resumes = 0
        # Step-watering state machine (`walk_s > 0`): "water" -> "water_settle" -> "walk" -> "walk_settle"
        self._phase: str = "water"
        self._phase_elapsed: float = 0.0
        self._last_tick: float | None = None

    @property
    def is_holding(self) -> bool:
        return self._holding_forward or self._holding_left

    @property
    def step_mode(self) -> bool:
        return self.config.step_mode

    def _log(self, msg: str) -> None:
        if self._log_fn is not None:
            self._log_fn(msg)

    def release(self, adapter: Any) -> bool:
        """Release LMB first, then `W`. Returns True if either input was held."""
        was_holding = self.is_holding
        if self._holding_left:
            self._holding_left = False
            _release_left_mouse(adapter)
        if self._holding_forward:
            self._holding_forward = False
            _release_binding(adapter, self.forward)
        self._last_tick = None
        return was_holding

    def yield_for_eat(
        self,
        adapter: Any,
        *,
        now: float,
        pause_fn: Callable[[float], Any] | None = None,
        grace_seconds: float | None = None,
    ) -> bool:
        """Release `LMB` + `W` before auto-eat presses `Z`, marking resume after eat finishes."""
        was_holding = self.release(adapter)
        self._interrupted_by_eat = True
        if self.config.step_mode and self._phase == "water":
            # Re-water the interrupted spot completely after eating so no plant is skipped.
            self._phase_elapsed = 0.0
        grace = self.EAT_YIELD_GRACE_SECONDS if grace_seconds is None else max(0.0, float(grace_seconds))
        self._pause_until = max(self._pause_until, now + grace)
        if was_holding and pause_fn is not None:
            pause_fn(self.EAT_YIELD_SETTLE_SECONDS)
        return was_holding

    def next_wake_delay(self, now: float) -> float | None:
        """Hint loop sleep duration in step-watering mode so phase transitions stay crisp."""
        if not self.config.step_mode or self._last_tick is None:
            return None
        target = self._phase_duration(self._phase)
        remaining = target - (self._phase_elapsed + max(0.0, now - self._last_tick))
        return max(0.015, min(0.05, remaining))

    def _phase_duration(self, phase: str) -> float:
        if phase == "water":
            return self.config.water_s
        if phase == "water_settle":
            return self.WATER_SETTLE_SECONDS
        if phase == "walk":
            return self.config.walk_s
        return self.WALK_SETTLE_SECONDS

    def _check_user_interrupt(self, now: float) -> bool:
        if _is_key_pressed(VK_ESCAPE):
            self._pause_until = max(self._pause_until, now + self.ESC_PAUSE_SECONDS)
            return True
        if self.food is not None and self.food.kind == "key" and _is_key_pressed(self.food.code):
            self._interrupted_by_eat = True
            if self.config.step_mode and self._phase == "water":
                self._phase_elapsed = 0.0
            self._pause_until = max(self._pause_until, now + self.MANUAL_EAT_GUARD_SECONDS)
            return True
        if self.backward is not None and self.backward.kind == "key" and _is_key_pressed(self.backward.code):
            return True
        return now < self._pause_until

    def _sync_continuous(self, adapter: Any, controller: Any, *, now: float) -> bool:
        forward_still_held = _is_binding_held(adapter, self.forward)
        left_still_held = LEFT_MOUSE_BUTTON in adapter.buttons
        if self._holding_forward and self._holding_left and forward_still_held and left_still_held:
            return True

        if not forward_still_held:
            if not _press_binding(adapter, controller, self.forward):
                self._pause_until = max(self._pause_until, now + self.RETRY_BACKOFF_SECONDS)
                return False
            self._holding_forward = True
        else:
            self._holding_forward = True

        if not left_still_held:
            if not _press_left_mouse(adapter):
                self._holding_forward = False
                _release_binding(adapter, self.forward)
                self._pause_until = max(self._pause_until, now + self.RETRY_BACKOFF_SECONDS)
                return False
            self._holding_left = True
        else:
            self._holding_left = True

        if self._interrupted_by_eat:
            self._interrupted_by_eat = False
            self.resumes += 1
            self._log(f"一键浇水：吃食中断后已重新按住左键与前进键（第 {self.resumes} 次恢复）。")
        return True

    def _sync_step(self, adapter: Any, controller: Any, *, now: float) -> bool:
        dt = 0.0 if self._last_tick is None else min(0.5, max(0.0, now - self._last_tick))
        self._last_tick = now

        if self._interrupted_by_eat:
            self._interrupted_by_eat = False
            self.resumes += 1
            self._log(f"步进浇水：吃食中断后已恢复（第 {self.resumes} 次恢复，重新浇当前位置）。")

        if self._phase == "water":
            if self._holding_forward:
                self._holding_forward = False
                _release_binding(adapter, self.forward)
            if self._holding_left and LEFT_MOUSE_BUTTON in adapter.buttons:
                self._phase_elapsed += dt
                if self._phase_elapsed >= self.config.water_s:
                    self._holding_left = False
                    _release_left_mouse(adapter)
                    self._phase = "water_settle"
                    self._phase_elapsed = 0.0
                    return True
                return True
            if not _press_left_mouse(adapter):
                self._pause_until = max(self._pause_until, now + self.RETRY_BACKOFF_SECONDS)
                self._last_tick = None
                return False
            self._holding_left = True
            return True

        if self._phase == "water_settle":
            self._phase_elapsed += dt
            if self._phase_elapsed >= self.WATER_SETTLE_SECONDS:
                self._phase = "walk"
                self._phase_elapsed = 0.0
            return True

        if self._phase == "walk":
            if self._holding_left:
                self._holding_left = False
                _release_left_mouse(adapter)
            if self._holding_forward and _is_binding_held(adapter, self.forward):
                self._phase_elapsed += dt
                if self._phase_elapsed >= self.config.walk_s:
                    self._holding_forward = False
                    _release_binding(adapter, self.forward)
                    self._phase = "walk_settle"
                    self._phase_elapsed = 0.0
                    return True
                return True
            if not _press_binding(adapter, controller, self.forward):
                self._pause_until = max(self._pause_until, now + self.RETRY_BACKOFF_SECONDS)
                self._last_tick = None
                return False
            self._holding_forward = True
            return True

        # "walk_settle"
        self._phase_elapsed += dt
        if self._phase_elapsed >= self.WALK_SETTLE_SECONDS:
            self._phase = "water"
            self._phase_elapsed = 0.0
        return True

    def sync(
        self,
        adapter: Any,
        controller: Any,
        *,
        allowed: bool,
        eat_blocked: bool,
        now: float,
    ) -> bool:
        """Maintain watering state; release on eat/dialogue/focus loss and auto-resume cleanly."""
        if eat_blocked:
            if self.is_holding:
                self.release(adapter)
            else:
                self._last_tick = None
            self._interrupted_by_eat = True
            if self.config.step_mode and self._phase == "water":
                self._phase_elapsed = 0.0
            return False

        if not allowed or self._check_user_interrupt(now):
            self.release(adapter)
            return False

        if self.config.step_mode:
            return self._sync_step(adapter, controller, now=now)
        return self._sync_continuous(adapter, controller, now=now)


class AutoChopController:
    """Standardized `1 0 0 1 0 0` tree-farm cycle: chop -> pickup (F) -> step right (D) -> face tree (W).

    If auto-eat or manual eat interrupts mid-chop, releases LMB, rewinds elapsed chop time by
    `CHOP_COMPENSATION_SECONDS` (for the interrupted swing), and finishes chopping before moving on.
    """

    EAT_YIELD_SETTLE_SECONDS = 0.16
    EAT_YIELD_GRACE_SECONDS = 0.65
    MANUAL_EAT_GUARD_SECONDS = 2.40
    ESC_PAUSE_SECONDS = 0.80
    RETRY_BACKOFF_SECONDS = 0.45
    CHOP_COMPENSATION_SECONDS = 0.45
    CHOP_SETTLE_SECONDS = 0.25
    PICKUP_SETTLE_SECONDS = 0.08
    STEP_SETTLE_SECONDS = 0.08
    FACE_SETTLE_SECONDS = 0.10

    def __init__(
        self,
        *,
        forward: Binding,
        right: Binding,
        interact: Binding,
        backward: Binding | None = None,
        food: Binding | None = None,
        config: AutoChopConfig | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.forward = forward
        self.right = right
        self.interact = interact
        self.backward = backward
        self.food = food
        self.config = config or AutoChopConfig()
        self._log_fn = log_fn
        self._holding_left = False
        self._holding_interact = False
        self._holding_right = False
        self._holding_forward = False
        self._pause_until = 0.0
        self._interrupted_by_eat = False
        self._compensated_this_eat = False
        self._phase: str = "chop"
        self._phase_elapsed: float = 0.0
        self._last_tick: float | None = None
        self.trees_chopped = 0
        self.chop_resumes = 0

    @property
    def is_holding(self) -> bool:
        return (
            self._holding_left
            or self._holding_interact
            or self._holding_right
            or self._holding_forward
        )

    @property
    def phase(self) -> str:
        return self._phase

    def _log(self, msg: str) -> None:
        if self._log_fn is not None:
            self._log_fn(msg)

    def release(self, adapter: Any) -> bool:
        was_holding = self.is_holding
        if self._holding_left:
            self._holding_left = False
            _release_left_mouse(adapter)
        if self._holding_interact:
            self._holding_interact = False
            _release_binding(adapter, self.interact)
        if self._holding_right:
            self._holding_right = False
            _release_binding(adapter, self.right)
        if self._holding_forward:
            self._holding_forward = False
            _release_binding(adapter, self.forward)
        self._last_tick = None
        return was_holding

    def _mark_eat_interrupt(self) -> None:
        self._interrupted_by_eat = True
        if self._phase == "chop" and not self._compensated_this_eat:
            self._compensated_this_eat = True
            self._phase_elapsed = max(0.0, self._phase_elapsed - self.CHOP_COMPENSATION_SECONDS)

    def yield_for_eat(
        self,
        adapter: Any,
        *,
        now: float,
        pause_fn: Callable[[float], Any] | None = None,
        grace_seconds: float | None = None,
    ) -> bool:
        """Release all inputs before auto-eat presses `Z`, preserving & compensating chop progress."""
        was_holding = self.release(adapter)
        self._mark_eat_interrupt()
        grace = self.EAT_YIELD_GRACE_SECONDS if grace_seconds is None else max(0.0, float(grace_seconds))
        self._pause_until = max(self._pause_until, now + grace)
        if was_holding and pause_fn is not None:
            pause_fn(self.EAT_YIELD_SETTLE_SECONDS)
        return was_holding

    def next_wake_delay(self, now: float) -> float | None:
        if self._last_tick is None:
            return None
        target = self._phase_duration(self._phase)
        remaining = target - (self._phase_elapsed + max(0.0, now - self._last_tick))
        return max(0.015, min(0.05, remaining))

    def _phase_duration(self, phase: str) -> float:
        if phase == "chop":
            return self.config.chop_hold_s
        if phase == "chop_settle":
            return self.CHOP_SETTLE_SECONDS
        if phase == "pickup":
            return self.config.pickup_hold_s
        if phase == "pickup_settle":
            return self.PICKUP_SETTLE_SECONDS
        if phase == "step_d":
            return self.config.step_d_s
        if phase == "step_settle":
            return self.STEP_SETTLE_SECONDS
        if phase == "face_w":
            return self.config.face_w_s
        return self.FACE_SETTLE_SECONDS

    def _check_user_interrupt(self, now: float) -> bool:
        if _is_key_pressed(VK_ESCAPE):
            self._pause_until = max(self._pause_until, now + self.ESC_PAUSE_SECONDS)
            return True
        if self.food is not None and self.food.kind == "key" and _is_key_pressed(self.food.code):
            self._mark_eat_interrupt()
            self._pause_until = max(self._pause_until, now + self.MANUAL_EAT_GUARD_SECONDS)
            return True
        if self.backward is not None and self.backward.kind == "key" and _is_key_pressed(self.backward.code):
            return True
        return now < self._pause_until

    def sync(
        self,
        adapter: Any,
        controller: Any,
        *,
        allowed: bool,
        eat_blocked: bool,
        now: float,
        pause_fn: Callable[[float], Any] | None = None,
        is_stopped: Callable[[], bool] | None = None,
        now_fn: Callable[[], float] | None = None,
    ) -> bool:
        if eat_blocked:
            if self.is_holding:
                self.release(adapter)
            else:
                self._last_tick = None
            self._mark_eat_interrupt()
            return False

        if not allowed or self._check_user_interrupt(now):
            self.release(adapter)
            return False

        dt = 0.0 if self._last_tick is None else min(0.5, max(0.0, now - self._last_tick))
        self._last_tick = now

        if self._interrupted_by_eat:
            self._interrupted_by_eat = False
            self._compensated_this_eat = False
            if self._phase == "chop":
                self.chop_resumes += 1
                rem = max(0.0, self.config.chop_hold_s - self._phase_elapsed)
                self._log(f"标准砍树：吃食中断后继续补砍（剩余 {rem:.2f}s，第 {self.chop_resumes} 次恢复）。")

        if self._phase == "chop":
            if self._holding_left and LEFT_MOUSE_BUTTON in adapter.buttons:
                self._phase_elapsed += dt
                if self._phase_elapsed >= self.config.chop_hold_s:
                    self._holding_left = False
                    _release_left_mouse(adapter)
                    self.trees_chopped += 1
                    self._phase = "chop_settle" if self.config.pickup_hold_s > 0.0 else "step_d"
                    self._phase_elapsed = 0.0
                    return True
                return True
            if not _press_left_mouse(adapter):
                self._pause_until = max(self._pause_until, now + self.RETRY_BACKOFF_SECONDS)
                self._last_tick = None
                return False
            self._holding_left = True
            return True

        if self._phase == "chop_settle":
            self._phase_elapsed += dt
            if self._phase_elapsed >= self.CHOP_SETTLE_SECONDS:
                self._phase = "pickup" if self.config.pickup_hold_s > 0.0 else "step_d"
                self._phase_elapsed = 0.0
            return True

        if self._phase == "pickup":
            if self.config.pickup_hold_s <= 0.0:
                self._phase = "step_d"
                self._phase_elapsed = 0.0
                return True
            if self._holding_interact and _is_binding_held(adapter, self.interact):
                self._phase_elapsed += dt
                if self._phase_elapsed >= self.config.pickup_hold_s:
                    self._holding_interact = False
                    _release_binding(adapter, self.interact)
                    self._phase = "pickup_settle"
                    self._phase_elapsed = 0.0
                    return True
                return True
            if not _press_binding(adapter, controller, self.interact):
                self._pause_until = max(self._pause_until, now + self.RETRY_BACKOFF_SECONDS)
                self._last_tick = None
                return False
            self._holding_interact = True
            return True

        if self._phase == "pickup_settle":
            self._phase_elapsed += dt
            if self._phase_elapsed >= self.PICKUP_SETTLE_SECONDS:
                self._phase = "step_d"
                self._phase_elapsed = 0.0
            return True

        if self._phase == "step_d":
            if self._holding_right and _is_binding_held(adapter, self.right):
                self._phase_elapsed += dt
                if self._phase_elapsed >= self.config.step_d_s:
                    self._holding_right = False
                    _release_binding(adapter, self.right)
                    self._phase = "step_settle"
                    self._phase_elapsed = 0.0
                    return True
                return True
            if not _press_binding(adapter, controller, self.right):
                self._pause_until = max(self._pause_until, now + self.RETRY_BACKOFF_SECONDS)
                self._last_tick = None
                return False
            self._holding_right = True
            return True

        if self._phase == "step_settle":
            self._phase_elapsed += dt
            if self._phase_elapsed >= self.STEP_SETTLE_SECONDS:
                self._phase = "face_w" if self.config.face_w_s > 0.0 else "chop"
                self._phase_elapsed = 0.0
            return True

        if self._phase == "face_w":
            if self.config.face_w_s <= 0.0:
                self._phase = "chop"
                self._phase_elapsed = 0.0
                return True
            # For short turning taps (<= 0.25s), perform a precise bounded hold right here
            # so `face_w_s` (e.g. 0.06s) doesn't overshoot by a full 50ms scheduler tick.
            if self.config.face_w_s <= 0.25 and pause_fn is not None and now_fn is not None:
                if not _press_binding(adapter, controller, self.forward):
                    self._pause_until = max(self._pause_until, now + self.RETRY_BACKOFF_SECONDS)
                    self._last_tick = None
                    return False
                self._holding_forward = True
                try:
                    deadline = now_fn() + self.config.face_w_s
                    while (is_stopped is None or not is_stopped()) and adapter.foreground():
                        remaining = deadline - now_fn()
                        if remaining <= 0.0:
                            break
                        if pause_fn(min(0.015, remaining)) is False:
                            break
                finally:
                    self._holding_forward = False
                    _release_binding(adapter, self.forward)
                self._phase = "face_settle"
                self._phase_elapsed = 0.0
                self._last_tick = now_fn()
                return True
            if self._holding_forward and _is_binding_held(adapter, self.forward):
                self._phase_elapsed += dt
                if self._phase_elapsed >= self.config.face_w_s:
                    self._holding_forward = False
                    _release_binding(adapter, self.forward)
                    self._phase = "face_settle"
                    self._phase_elapsed = 0.0
                    return True
                return True
            if not _press_binding(adapter, controller, self.forward):
                self._pause_until = max(self._pause_until, now + self.RETRY_BACKOFF_SECONDS)
                self._last_tick = None
                return False
            self._holding_forward = True
            return True

        # "face_settle"
        self._phase_elapsed += dt
        if self._phase_elapsed >= self.FACE_SETTLE_SECONDS:
            self._phase = "chop"
            self._phase_elapsed = 0.0
        return True
