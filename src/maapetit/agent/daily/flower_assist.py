"""Isolated controllers for resident flower walk-hold pickup and one-key auto-watering.

Kept in a standalone module so `daily/exploration.py` only needs minimal hook lines,
making upstream rebases/merges clean and low-conflict.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from maapetit.agent.game_keys import Binding
from maapetit.agent.mouse_guard import is_any_key_down
from maapetit.agent.navigation.models import NavigationError

VK_ESCAPE = 0x1B
LEFT_MOUSE_BUTTON = 0


def _is_key_pressed(vk: int | None) -> bool:
    """Return True only when a physical OS key probe confirms the key is pressed."""
    if vk is None:
        return False
    return is_any_key_down((int(vk),)) is True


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


class WalkHoldPickupController:
    """Hold `forward` (`W`) while sweeping a flower line; pause `W` to hold `F` on pickup prompts."""

    BRAKE_SETTLE_SECONDS = 0.05
    ESC_PAUSE_SECONDS = 0.80

    def __init__(
        self,
        *,
        forward: Binding,
        backward: Binding | None = None,
    ) -> None:
        self.forward = forward
        self.backward = backward
        self._holding_forward = False
        self._pause_until = 0.0

    @property
    def is_holding(self) -> bool:
        return self._holding_forward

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
            # Guard against external release (e.g. adapter.release() on transient focus glitch).
            still_held = (
                self.forward.code in adapter.buttons
                if self.forward.kind == "mouse"
                else self.forward.code in adapter.held
            )
            if still_held:
                return True
            self._holding_forward = False
        if _press_binding(adapter, controller, self.forward):
            self._holding_forward = True
            return True
        return False


class AutoWaterController:
    """Hold `forward` (`W`) + Left Mouse Button to walk-water flowers, yielding cleanly to eating."""

    EAT_YIELD_SETTLE_SECONDS = 0.16
    EAT_YIELD_GRACE_SECONDS = 0.65
    MANUAL_EAT_GUARD_SECONDS = 2.40
    ESC_PAUSE_SECONDS = 0.80
    RETRY_BACKOFF_SECONDS = 0.45

    def __init__(
        self,
        *,
        forward: Binding,
        backward: Binding | None = None,
        food: Binding | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.forward = forward
        self.backward = backward
        self.food = food
        self._log_fn = log_fn
        self._holding_forward = False
        self._holding_left = False
        self._pause_until = 0.0
        self._interrupted_by_eat = False
        self.resumes = 0

    @property
    def is_holding(self) -> bool:
        return self._holding_forward or self._holding_left

    def _log(self, msg: str) -> None:
        if self._log_fn is not None:
            self._log_fn(msg)

    def release(self, adapter: Any) -> bool:
        """Release LMB first, then `W`. Returns True if either input was held."""
        was_holding = self.is_holding
        if self._holding_left:
            self._holding_left = False
            if LEFT_MOUSE_BUTTON in adapter.buttons:
                adapter.release_mouse(LEFT_MOUSE_BUTTON)
        if self._holding_forward:
            self._holding_forward = False
            _release_binding(adapter, self.forward)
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
        grace = self.EAT_YIELD_GRACE_SECONDS if grace_seconds is None else max(0.0, float(grace_seconds))
        self._pause_until = max(self._pause_until, now + grace)
        if was_holding and pause_fn is not None:
            pause_fn(self.EAT_YIELD_SETTLE_SECONDS)
        return was_holding

    def _check_user_interrupt(self, now: float) -> bool:
        if _is_key_pressed(VK_ESCAPE):
            self._pause_until = max(self._pause_until, now + self.ESC_PAUSE_SECONDS)
            return True
        if self.food is not None and self.food.kind == "key" and _is_key_pressed(self.food.code):
            self._interrupted_by_eat = True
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
    ) -> bool:
        """Maintain `W` + `LMB` down when allowed; release on eat/dialogue/focus loss and auto-resume."""
        if eat_blocked:
            if self.is_holding:
                self.release(adapter)
            self._interrupted_by_eat = True
            return False

        if not allowed or self._check_user_interrupt(now):
            self.release(adapter)
            return False

        # Re-verify adapter still holds both inputs; if either dropped, re-engage cleanly.
        forward_still_held = (
            self.forward.code in adapter.buttons
            if self.forward.kind == "mouse"
            else self.forward.code in adapter.held
        )
        left_still_held = LEFT_MOUSE_BUTTON in adapter.buttons
        if self._holding_forward and self._holding_left and forward_still_held and left_still_held:
            return True

        # Engage W then LMB; if LMB fails (e.g. cursor out of game bounds), roll back W cleanly.
        if not forward_still_held:
            if not _press_binding(adapter, controller, self.forward):
                self._pause_until = max(self._pause_until, now + self.RETRY_BACKOFF_SECONDS)
                return False
            self._holding_forward = True
        else:
            self._holding_forward = True

        if not left_still_held:
            try:
                adapter.mouse_down(LEFT_MOUSE_BUTTON)
            except NavigationError:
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
