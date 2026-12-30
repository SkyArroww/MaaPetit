"""L1 basic operations: what L2 may use, and the values it hands back.

An ``Observation`` binds one capture to the viewport scales it was taken with,
so every detection made from it agrees on coordinates, and to the validity it was
taken under. Commands never look at the screen; each reports whether it was not
sent, sent or uncertain (``Command``). Higher layers decide on ``Command.state`` (or its
``sent``, ``uncertain`` and ``not_sent`` properties), never on the command's truth value;
they re-observe after anything but "not sent", and ask L1 (``BasicOps.is_current``)
whether an observation still holds instead of comparing numbers themselves.

Inputs aimed at a place (``AIMED``: ``click``, ``click_repeat``, ``click_panel``, ``native_click``,
``wheel``, ``native_wheel``, ``drag``, ``move``) take ``basis``, the observation their coordinates and
the decision to send them came from. When it is no longer current (an input through any component
of the callback, a focus change, unseen work), L1 sends nothing and returns a "not sent" command
that is also ``stale``: the picture is out of date, so look again and aim anew from the new
picture; never resend the same coordinates. A plain "not sent" keeps its meaning. ``press``
aims at nothing and takes no basis. ``click_repeat`` clicks one place several times at a fixed short
interval on one basis, checked once before the first click: a run of ``+`` presses decided on one
picture, read once afterwards. L2 passes ``basis`` on every aimed input
(``tests/test_next_layers.py``).

The adapter over the stable edition's ``Runtime`` lives in ``runtime_adapter`` and
is constructed only by ``arrowpetit.agent.next.wiring``; it is not re-exported here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from itertools import count
from pathlib import Path
import re
import unicodedata
from typing import Any, Protocol

import cv2
import numpy as np

from arrowpetit.agent.img_types import Frame
from arrowpetit.agent.zh_text import normalize_zh_ocr

_SEQUENCE = count(1)


@dataclass(frozen=True)
class TextHit:
    text: str
    score: float
    # Where the text is, in the coordinates of the picture it was read from; None when unknown.
    box: tuple[int, int, int, int] | None = field(default=None, compare=False)


class Sent(Enum):
    """What became of one command."""

    NOT_SENT = "not_sent"    # nothing reached the game: safe to try again without looking
    SENT = "sent"            # the input went out; the screen may have changed
    UNCERTAIN = "uncertain"  # it may have gone out (refused midway, raised): look before acting again


@dataclass(frozen=True)
class Command:
    """The result of a command. Decide on ``state`` or the properties below; a command has no
    truth value (``if not ops.click(...)`` raises ``TypeError``), because "uncertain" is
    neither yes nor no. What to do after "uncertain" depends on the input: a scroll can be
    tried another way, since the screen shows whether the list moved; a click is repeated
    only once a fresh observation shows the first one did nothing.

    Held inputs (drags) also say whether the release was confirmed (``released``, None when
    unknown) and whether focus was lost while they ran.

    ``stale`` (read-only, always with ``Sent.NOT_SENT``): refused unsent because the ``basis``
    observation it was aimed from is no longer current. Look again and aim from the new picture;
    sending the same coordinates again would be refused the same way."""

    state: Sent
    released: bool | None = None
    focus_lost: bool = False
    stale: bool = False

    def __bool__(self) -> bool:
        raise TypeError("Command has no truth value: use .sent, .uncertain or .not_sent")

    @property
    def sent(self) -> bool:
        """The input certainly went out."""
        return self.state is Sent.SENT

    @property
    def uncertain(self) -> bool:
        """It may have gone out: look before sending it again."""
        return self.state is Sent.UNCERTAIN

    @property
    def not_sent(self) -> bool:
        """Nothing reached the game: safe to try again or another way without looking, unless
        ``stale`` (then the picture it was aimed from is out of date: look first)."""
        return self.state is Sent.NOT_SENT


NOT_SENT = Command(Sent.NOT_SENT)
STALE = Command(Sent.NOT_SENT, stale=True)
# The commands aimed at a place: each takes ``basis`` (the observation it was aimed from).
AIMED = frozenset({"click", "click_repeat", "click_panel", "native_click", "wheel", "native_wheel", "drag", "move"})
# The pause after each click of a ``click_repeat`` run unless the caller gives one: the pace
# auto-cooking has always clicked the batch ``+`` at.
REPEAT_INTERVAL = 0.12


@dataclass(eq=False)
class Observation:
    """One 1280x720 capture plus the residual squeeze of edge HUD elements.

    ``validity`` is the L1 token it was taken under (host focus generation, invalidation
    version of the callback's adapter); only L1 interprets it (``BasicOps.is_current``)."""

    frame: Frame
    scales: tuple[float, float] = (1.0, 1.0)
    seq: int = field(default_factory=lambda: next(_SEQUENCE))
    _panel: Frame | None = field(default=None, repr=False)
    validity: Any = field(default=None, repr=False)

    def panel(self) -> Frame:
        """The left-hand panel restored to reference geometry (420x720).

        Follows ``recipe_explore.inventory_view`` (e13f8338): sample at the same
        positions as ``panel_point`` so that small icons stay centred.
        """
        if self._panel is None:
            sx, sy = self.scales
            if sx == sy == 1:
                self._panel = self.frame
            else:
                panel_to_frame = np.array([[sx, 0, 0], [0, sy, 360 * (1 - sy)]], dtype=np.float32)
                self._panel = cv2.warpAffine(
                    self.frame, panel_to_frame, (420, 720),
                    flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
                )
        return self._panel

    def panel_point(self, x: float, y: float) -> tuple[int, int]:
        """Map a reference panel coordinate to a frame coordinate (``inventory_point``)."""
        sx, sy = self.scales
        return round(x * sx), round(360 + (y - 360) * sy)

    def hud_point(self, x: float, y_from_bottom: float) -> tuple[int, int]:
        """Map a bottom-left HUD anchor, as ``recipe_explore.toggle_cooking_mode`` does."""
        sx, sy = self.scales
        return round(x * sx), 720 - round(y_from_bottom * sy)


def text_key(text: str) -> str:
    """Strip punctuation and spacing so short labels compare reliably."""
    return normalize_zh_ocr(re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", text)).casefold())


class BasicOps(Protocol):
    """What L2 may use. Tests replace it with a fake.

    Commands (click to move) return a ``Command``; once stopped they raise ``TaskStopped``
    instead of returning. Any command that may have reached the game, and anything L1
    cannot see (``invalidate``), makes earlier observations stale. An aimed command given a
    ``basis`` that is no longer current sends nothing and returns ``STALE``."""

    @property
    def stopped(self) -> bool: ...

    def observe(self) -> Observation: ...

    def is_current(self, observation: Observation) -> bool: ...

    def invalidate(self) -> None: ...

    def click(self, x: int, y: int, *, post_delay: float = 0.45, basis: Observation | None = None) -> Command: ...

    def click_repeat(self, x: int, y: int, *, times: int, interval: float = REPEAT_INTERVAL,
                     basis: Observation | None = None) -> Command:
        """Click one place ``times`` times, each click followed by ``interval``. ``basis`` is checked
        once, before the first click (stale: nothing is sent). Sent only when every click went out
        with no focus change; a click that fails or a focus change stops the run, and it is
        uncertain (with ``focus_lost`` for a focus change): some clicks may have landed, so look
        before deciding again. Not sent when ``times`` is 0 or less."""
        ...

    def click_panel(self, x: int, y: int, *, post_delay: float = 0.45,
                    basis: Observation | None = None) -> Command: ...

    def press(self, key: int | str, *, post_delay: float = 0.08) -> Command:
        """A key by its code, or by its name in the player's key settings (``game_keys``)."""
        ...

    def native_click(self, x: int, y: int, *, basis: Observation | None = None) -> Command: ...

    def wheel(self, x: int, y: int, *, dy: int, ticks: int, basis: Observation | None = None) -> Command: ...

    def native_wheel(self, x: int, y: int, *, delta: int, basis: Observation | None = None) -> Command: ...

    def drag(self, start: tuple[int, int], end: tuple[int, int], *, duration_ms: int,
             end_hold_ms: int = 0, post_delay: float = 0.22, basis: Observation | None = None) -> Command: ...

    @property
    def can_move(self) -> bool: ...

    def move(self, x: int, y: int, *, basis: Observation | None = None) -> Command: ...

    def wait(self, seconds: float) -> None: ...

    def now(self) -> float: ...

    def read(self, image: Frame, roi: tuple[int, int, int, int], *, zoom: float = 1.0,
             width_scale: float = 1.0, min_score: float = 0.75, anchor: str = "world") -> list[TextHit]: ...

    def save_screenshot(self, observation: Observation, path: Path, *, mask_uid: bool = True) -> None: ...

    def diagnostic(self, category: str, reason: str, observation: Observation, details: dict[str, Any]) -> None: ...

    def account_key(self, observation: Observation) -> str | None: ...

    def log(self, text: str) -> None: ...

    def overlay(self) -> Any: ...
