"""Dialogue and pickup detection, keyword filters and frame caches."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
import re
import time as wall_time
from typing import Literal

import cv2
import numpy as np

from arrowpetit.agent import video_annotations
from arrowpetit.agent.img_types import F32Array, Frame, I16Array, MaskBool
from arrowpetit.agent.daily.runtime import OCRHit, RESOURCE, Runtime
from arrowpetit.agent.game_view import panel_roi, panel_x, scale_bottom_anchored_roi
from arrowpetit.agent.vision import anisotropic_scale
from arrowpetit.agent.zh_text import normalize_zh_ocr


# Normalized 1280x720 ROIs calibrated from launch-day 《星布谷地》 screenshots.
# Dialogue bubble interior: warm cream rounded box.
BUBBLE_INTERIOR_ROI = (360, 535, 560, 145)
# Subtle quotation mark watermark on the top-right shoulder of the dialogue bubble.
QUOTE_ROI = (890, 512, 52, 42)
# Right-side column where dialogue choice capsules appear (supports 1-6+ stacked options).
CHOICE_ROI = (820, 60, 420, 430)
# Bouncing teardrop indicator (cream hollow peak at y=690..705, golden dip at y=696..711).
ARROW_ROI = (615, 682, 50, 36)
# Closing-line 3 golden dots indicator (centered at x=618..664, y=669..685).
DOTS_ROI = (605, 662, 70, 33)

MIN_BUBBLE_CREAM_RATIO = 0.62
MIN_BUBBLE_TEXT_RATIO = 0.003

QUOTE_SQ_THRESHOLD = 0.95
QUOTE_CC_THRESHOLD = 0.88
ARROW_SQ_THRESHOLD = 0.91
ARROW_CC_THRESHOLD = 0.72
DOTS_SQ_THRESHOLD = 0.91
DOTS_CC_THRESHOLD = 0.75

# Calibrated 1280x720 ROIs for `[F]` interact prompt column (actual game labels from TagButtonInfoData).
INTERACT_F_ROI = (830, 340, 50, 180)
# Broader ROI & fade-tolerant SQ floor used only while suppressing dialogue detection when
# overworld `[F]` prompts (possibly stacked or mid fade-in) overlap `CHOICE_ROI`.
DIALOGUE_INTERACT_F_ROI = (820, 220, 70, 300)
PICKUP_PILL_X = 865
PICKUP_PILL_W = 220
INTERACT_F_CC_THRESHOLD = 0.84
INTERACT_F_SQ_THRESHOLD = 0.86
DIALOGUE_INTERACT_F_SQ_THRESHOLD = 0.80
PICKUP_TEXT_CC_THRESHOLD = 0.86
PICKUP_TEXT_SQ_THRESHOLD = 0.88
PICKUP_LABEL_PICK = "拾取"
PICKUP_LABEL_HARVEST = "采摘"
PICKUP_LABEL_SNOWBALL = "拾取雪球"
PICKUP_LABEL_OPEN = "打开"

DEFAULT_PICKUP_EXACT_LABELS: tuple[str, ...] = (PICKUP_LABEL_PICK,)
_KEYWORD_SPLIT_RE = re.compile(r"[,，、;；\s]+")
_PICKUP_SEP_RE = re.compile(r"[\s·•:：]+")
_CHOICE_NORM_RE = re.compile(r"[\s·•:：，,。.!！?？~～…]+")


def _normalize_pickup_text(text: str) -> str:
    return _PICKUP_SEP_RE.sub("", normalize_zh_ocr(text or ""))


def _normalize_choice_text(text: str) -> str:
    return _CHOICE_NORM_RE.sub("", normalize_zh_ocr(text or ""))


def parse_pickup_keywords(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse comma/space/顿号-separated pickup filter keywords into a deduplicated tuple."""
    if raw is None:
        return ()
    tokens = _KEYWORD_SPLIT_RE.split(raw) if isinstance(raw, str) else list(raw)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if not isinstance(token, str):
            continue
        cleaned = _normalize_pickup_text(token)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def parse_dialogue_choice_keywords(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse comma/space/顿号-separated dialogue-choice blacklist keywords into a deduplicated tuple."""
    if raw is None:
        return ()
    tokens = _KEYWORD_SPLIT_RE.split(raw) if isinstance(raw, str) else list(raw)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if not isinstance(token, str):
            continue
        cleaned = _normalize_choice_text(token)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def match_dialogue_choice_blacklist(
    texts: Iterable[str],
    blacklist: Iterable[str],
) -> str | None:
    """Return the first blacklisted keyword hit by any visible choice text line, else None."""
    norm_rules = [(nkw, kw) for kw in blacklist if (nkw := _normalize_choice_text(kw))]
    if not norm_rules:
        return None
    for text in texts:
        norm = _normalize_choice_text(text)
        if not norm:
            continue
        for nkw, raw in norm_rules:
            if nkw in norm:
                return raw
    return None


def choice_menu_roi(
    choice_boxes: Iterable[tuple[int, int, int, int]],
    fallback: tuple[int, int, int, int] = CHOICE_ROI,
    *,
    pad: int = 6,
) -> tuple[int, int, int, int]:
    """Build a tight 1280x720 OCR ROI spanning all detected choice capsules."""
    boxes = [b for b in choice_boxes if b[2] > 0 and b[3] > 0]
    if not boxes:
        return fallback
    x0 = max(0, min(b[0] for b in boxes) - pad)
    y0 = max(0, min(b[1] for b in boxes) - pad)
    x1 = min(1280, max(b[0] + b[2] for b in boxes) + pad)
    y1 = min(720, max(b[1] + b[3] for b in boxes) + pad)
    if x1 <= x0 or y1 <= y0:
        return fallback
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


@dataclass
class _AssistFrameCache:
    tab_visible_resolved: bool = False
    tab_visible_value: bool | None = None
    yellow_candidates: list[tuple[int, int, int, int]] | None = None
    eat_checked: bool = False
    eat_blocks_stamina_tools: bool = False

    def get_tab_visible(self, resolve: Callable[[], bool | None]) -> bool | None:
        if not self.tab_visible_resolved:
            self.tab_visible_value = resolve()
            self.tab_visible_resolved = True
        return self.tab_visible_value

    def get_yellow_candidates(
        self,
        resolve: Callable[[], list[tuple[int, int, int, int]]],
    ) -> list[tuple[int, int, int, int]]:
        if self.yellow_candidates is None:
            self.yellow_candidates = resolve()
        return self.yellow_candidates

    def begin_eat_check(self, initial_blocked: bool) -> None:
        self.eat_checked = False
        self.eat_blocks_stamina_tools = initial_blocked

    def mark_eat_checked(self) -> None:
        self.eat_checked = True

    def set_eat_blocked(self, blocked: bool) -> None:
        self.eat_blocks_stamina_tools = blocked


@dataclass
class _ChoiceMenuCache:
    sig: I16Array | None = None
    matched: str | None = None
    empty_streak: int = 0
    logged_kw: str | None = None
    settle_boxes: tuple[tuple[int, int, int, int], ...] | None = None

    def reset(self) -> None:
        self.sig = None
        self.matched = None
        self.empty_streak = 0
        self.logged_kw = None
        self.settle_boxes = None


@dataclass(frozen=True)
class PickupHit:
    kind: str  # "template" | "ocr"
    label: str


class PickupDetector:
    """Fast (<0.5ms) detector for 《星布谷地》 `[F]` interact prompts with sub-toggle & keyword filtering."""

    def __init__(
        self,
        image_root: Path = RESOURCE / "image" / "exploration",
        *,
        exact_labels: Iterable[str] = DEFAULT_PICKUP_EXACT_LABELS,
        blacklist: Iterable[str] = (),
        extra_whitelist: Iterable[str] = (),
        horizontal_scale_fn: Callable[[], float] | None = None,
    ):
        self._image_root = image_root
        self._f_tpl = self._load_bgr("interact_f.png")
        self._pickup_tpl = self._load_bgr("pickup_text.png")
        self._horizontal_scale_fn = horizontal_scale_fn
        self._scaled_templates: dict[tuple[float, float], tuple[Frame | None, Frame | None]] = {}
        self._exact_labels: tuple[str, ...] = ()
        self._blacklist: tuple[str, ...] = ()
        self._extra_whitelist: tuple[str, ...] = ()
        self._last_rejected_sig: I16Array | None = None
        self._last_rejected_at: float = 0.0
        self.configure_filter(
            exact_labels=exact_labels,
            blacklist=blacklist,
            extra_whitelist=extra_whitelist,
        )

    def _horizontal_scale(self) -> float:
        if self._horizontal_scale_fn is None:
            return 1.0
        try:
            return min(1.0, max(0.4, float(self._horizontal_scale_fn())))
        except Exception:
            return 1.0

    def _templates(self, vertical_scale: float = 1.0) -> tuple[Frame | None, Frame | None]:
        scale = self._horizontal_scale()
        key = (scale, vertical_scale)
        cached = self._scaled_templates.get(key)
        if cached is not None:
            return cached
        pair = (
            anisotropic_scale(self._f_tpl, scale_x=scale, scale_y=vertical_scale) if self._f_tpl is not None else None,
            anisotropic_scale(self._pickup_tpl, scale_x=scale, scale_y=vertical_scale) if self._pickup_tpl is not None else None,
        )
        self._scaled_templates[key] = pair
        return pair

    def configure_filter(
        self,
        *,
        exact_labels: Iterable[str] = DEFAULT_PICKUP_EXACT_LABELS,
        blacklist: Iterable[str] = (),
        extra_whitelist: Iterable[str] = (),
    ) -> None:
        self._exact_labels = parse_pickup_keywords(exact_labels)
        self._blacklist = parse_pickup_keywords(blacklist)
        self._extra_whitelist = parse_pickup_keywords(extra_whitelist)
        self.reset_cache()

    @property
    def exact_labels(self) -> tuple[str, ...]:
        return self._exact_labels

    @property
    def blacklist(self) -> tuple[str, ...]:
        return self._blacklist

    @property
    def extra_whitelist(self) -> tuple[str, ...]:
        return self._extra_whitelist

    def is_blacklisted(self, label: str) -> bool:
        norm = _normalize_pickup_text(label)
        return bool(norm) and any(bad in norm for bad in self._blacklist)

    def is_whitelisted(self, label: str) -> bool:
        norm = _normalize_pickup_text(label)
        if not norm or self.is_blacklisted(norm):
            return False
        if norm in self._exact_labels:
            return True
        return any(kw in norm for kw in self._extra_whitelist)

    def _load_bgr(self, filename: str) -> Frame | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None

    @property
    def ready(self) -> bool:
        return self._f_tpl is not None or self._pickup_tpl is not None

    @staticmethod
    def _match_bgr(crop: Frame, tpl: Frame) -> tuple[float, float, int, int]:
        if crop.shape[0] < tpl.shape[0] or crop.shape[1] < tpl.shape[1]:
            return (0.0, 0.0, 0, 0)
        cc_map = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
        _, cc_val, _, cc_loc = cv2.minMaxLoc(cc_map)
        lx, ly = int(cc_loc[0]), int(cc_loc[1])
        patch = crop[ly : ly + tpl.shape[0], lx : lx + tpl.shape[1]]
        sq_val = float(cv2.matchTemplate(patch, tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
        return (1.0 - sq_val, float(cc_val), lx, ly)

    @staticmethod
    def _has_trailing_pill_text(
        crop: Frame, lx: int, ly: int, th: int, *, horizontal_scale: float = 1.0,
    ) -> bool:
        """Return True if the charcoal interact pill continues with text after `拾取`.

        In `pickup_text.png` (80x34), `拾取` spans x=17..55 and x=56..79 is dark charcoal
        fill (~BGR [43, 46, 54]). Checking in-pill columns beyond x=58 distinguishes bare
        `[F] 拾取` (even on bright snow backgrounds) from extended prompts like `[F] 拾取雪球`.
        The column offsets are scaled by `horizontal_scale` because ultrawide narrows the
        pill (and therefore the template) horizontally.
        """
        scale = min(1.0, max(0.4, float(horizontal_scale)))
        x1 = lx + max(1, round(58 * scale))
        x2 = min(crop.shape[1], lx + max(2, round(124 * scale)))
        if x2 - x1 < 8:
            return False
        top = crop[max(0, ly + 1) : min(crop.shape[0], ly + 5), x1:x2]
        bot = crop[max(0, ly + th - 5) : min(crop.shape[0], ly + th - 1), x1:x2]
        mid = crop[max(0, ly + 5) : min(crop.shape[0], ly + th - 5), x1:x2]
        if top.size == 0 or bot.size == 0 or mid.size == 0:
            return False

        def _charcoal_cols(band: Frame) -> MaskBool:
            b = band[:, :, 0].astype(np.int16)
            g = band[:, :, 1].astype(np.int16)
            r = band[:, :, 2].astype(np.int16)
            mask = (np.abs(b - 43) <= 22) & (np.abs(g - 46) <= 22) & (np.abs(r - 54) <= 22)
            return mask.mean(axis=0) >= 0.5

        in_pill_cols = _charcoal_cols(top) & _charcoal_cols(bot)
        if not np.any(in_pill_cols):
            return False
        pill_mid = mid[:, in_pill_cols]
        cream_ink = (
            (pill_mid[:, :, 0] >= 160)
            & (pill_mid[:, :, 1] >= 180)
            & (pill_mid[:, :, 2] >= 185)
        )
        return int(cream_ink.sum()) >= 12

    def _pill_sig(self, frame: Frame, fy: int) -> I16Array:
        y1 = max(0, fy - 20)
        y2 = min(720, fy + 20)
        h_scale = self._horizontal_scale()
        x1 = panel_x(875, h_scale)
        x2 = max(x1 + 1, panel_x(1055, h_scale))
        crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (36, 10), interpolation=cv2.INTER_AREA).astype(np.int16)

    def reset_cache(self) -> None:
        self._last_rejected_sig = None
        self._last_rejected_at = 0.0

    @staticmethod
    def _pill_row_hits(row_hits: list[OCRHit]) -> list[OCRHit]:
        """Keep the leftmost contiguous OCR cluster belonging to the `[F]` interact pill."""
        if len(row_hits) <= 1:
            return row_hits
        pill_hits = [row_hits[0]]
        prev_box = row_hits[0].box
        for hit in row_hits[1:]:
            box = hit.box
            gap = box[0] - (prev_box[0] + prev_box[2])
            if gap > 24:
                break
            pill_hits.append(hit)
            prev_box = box
        return pill_hits

    @staticmethod
    def _selected_pill_y(frame: Frame, h_scale: float, v_scale: float) -> int | None:
        """Require a light key glyph next to the opaque row, never a lower pickup option."""
        left, right = panel_x(860, h_scale), panel_x(1100, h_scale)
        mask = cv2.inRange(frame[300:560, left:right], np.array([37, 41, 48]), np.array([48, 51, 59]))
        rows = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if x > 30 * h_scale or w < 100 * h_scale or not 32 * v_scale <= h <= 64 * v_scale:
                continue
            cy = 300 + y + h // 2
            if not 340 <= cy <= 520 or cv2.contourArea(contour) < 0.75 * w * h:
                continue
            badge = frame[cy - 10:cy + 10, panel_x(830, h_scale):left + x]
            glyph = np.all(badge >= [155, 170, 180], axis=2)
            backing = cv2.inRange(badge, np.array([36, 50, 60]), np.array([80, 95, 105]))
            if np.count_nonzero(glyph) >= 5 and np.count_nonzero(backing) >= 60 * h_scale * v_scale:
                rows.append(cy)
        return rows[0] if len(rows) == 1 else None

    def detect(self, frame: Frame, runtime: Runtime | None = None) -> PickupHit | None:
        result = self.probe(frame, runtime)
        return result if isinstance(result, PickupHit) else None

    def probe(
        self, frame: Frame, runtime: Runtime | None = None, *, allow_key_fallback: bool = False,
    ) -> PickupHit | Literal["other"] | None:
        """Return 'other' for a readable rejected label, None while the prompt is unresolved."""
        if frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        if not self._exact_labels and not self._extra_whitelist:
            return None

        fy = 445
        f_matched = False
        h_scale = self._horizontal_scale()
        vertical = getattr(runtime, "capture_vertical_scale", 1.0)
        v_scale = float(vertical) if isinstance(vertical, (int, float)) else 1.0
        f_tpl, pickup_tpl = self._templates(v_scale)
        if f_tpl is not None:
            fx, fy0, fw, fh = INTERACT_F_ROI
            fx0 = panel_x(fx, h_scale)
            fx1 = max(fx0 + 1, panel_x(fx + fw, h_scale))
            sq_f, cc_f, _, ly = self._match_bgr(frame[fy0 : fy0 + fh, fx0:fx1], f_tpl)
            if cc_f >= INTERACT_F_CC_THRESHOLD and sq_f >= INTERACT_F_SQ_THRESHOLD:
                fy = fy0 + ly + f_tpl.shape[0] // 2
                f_matched = True

        if not f_matched:
            self.reset_cache()
            if allow_key_fallback:
                selected = self._selected_pill_y(frame, h_scale, v_scale)
                if selected is None:
                    return None
                fy = selected
                pickup_tpl = None  # Require full-label OCR without a confirmed F.
            elif f_tpl is not None:
                return None

        # Fast template path (<0.4ms) for bare `[F] 拾取` only; extended labels like `[F] 拾取雪球`
        # carry trailing cream ink inside the pill and must fall through to exact OCR evaluation.
        if pickup_tpl is not None and self.is_whitelisted(PICKUP_LABEL_PICK):
            ry = max(0, fy - 26)
            rh = min(52, 720 - ry)
            px0 = panel_x(PICKUP_PILL_X, h_scale)
            px1 = max(px0 + 1, panel_x(PICKUP_PILL_X + PICKUP_PILL_W, h_scale))
            crop = frame[ry : ry + rh, px0:px1]
            sq_p, cc_p, lx_p, ly_p = self._match_bgr(crop, pickup_tpl)
            if (
                cc_p >= PICKUP_TEXT_CC_THRESHOLD
                and sq_p >= PICKUP_TEXT_SQ_THRESHOLD
                and not self._has_trailing_pill_text(
                    crop, lx_p, ly_p, pickup_tpl.shape[0], horizontal_scale=h_scale
                )
            ):
                self.reset_cache()
                return PickupHit("template", PICKUP_LABEL_PICK)

        if (f_matched or allow_key_fallback) and runtime is not None:
            now = wall_time.monotonic()
            sig = self._pill_sig(frame, fy)
            if (
                not allow_key_fallback
                and self._last_rejected_sig is not None
                and (now - self._last_rejected_at) < 1.5
                and float(np.abs(sig - self._last_rejected_sig).mean()) < 4.5
            ):
                return None
            ocr_y = max(0, fy - 24)
            ocr_h = min(48, 720 - ocr_y)
            roi = (875, ocr_y, 195, ocr_h)
            if allow_key_fallback:
                hits = runtime.ocr(roi=panel_roi(roi, h_scale), frame=frame, anchor="world")
            else:
                hits = runtime.ocr(roi=roi, frame=frame)
            row_hits = [
                h
                for h in hits
                if h.text.strip() and abs((h.box[1] + h.box[3] / 2.0) - fy) <= 18.0
            ]
            row_hits.sort(key=lambda h: h.box[0])
            pill_hits = self._pill_row_hits(row_hits)
            combined_label = _normalize_pickup_text("".join(h.text for h in pill_hits))
            if combined_label and self.is_whitelisted(combined_label) and not any(
                self.is_blacklisted(h.text) for h in pill_hits
            ):
                self.reset_cache()
                return PickupHit("ocr", combined_label)
            self._last_rejected_sig = sig
            self._last_rejected_at = now
            if combined_label:
                return "other"
        return None


@dataclass(frozen=True)
class DialogueHit:
    kind: str  # "choice" | "teardrop" | "typing" | "waiting"
    template: str
    sq_score: float
    cc_score: float
    box: tuple[int, int, int, int] | None = None
    choice_count: int = 0
    choice_boxes: tuple[tuple[int, int, int, int], ...] = ()


class DialogueDetector:
    """Fast (~1ms) background-invariant detector for 《星布谷地》 dialogue states."""

    def __init__(
        self,
        image_root: Path = RESOURCE / "image" / "dialogue",
        *,
        vertical_scale_fn: Callable[[], float] | None = None,
        horizontal_scale_fn: Callable[[], float] | None = None,
    ):
        self._image_root = image_root
        self._vertical_scale_fn = vertical_scale_fn
        self._horizontal_scale_fn = horizontal_scale_fn
        self._quote_template: tuple[str, Frame, Frame] | None = None
        self._arrow_templates: list[tuple[str, Frame, Frame]] = []
        self._dots_templates: list[tuple[str, Frame, Frame]] = []
        self._interact_f_template: Frame | None = None
        self._scaled_interact_f: dict[tuple[float, float], Frame] = {}
        self._scaled_templates: dict[
            tuple[float, float],
            tuple[
                tuple[str, Frame, Frame] | None,
                list[tuple[str, Frame, Frame]],
                list[tuple[str, Frame, Frame]],
            ],
        ] = {}
        self._load_templates()

    def _load_one(self, filename: str) -> tuple[str, Frame, Frame] | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3:
            return None
        if raw.shape[2] == 4:
            bgr = np.ascontiguousarray(raw[:, :, :3])
            alpha = np.ascontiguousarray(raw[:, :, 3])
        else:
            bgr = np.ascontiguousarray(raw[:, :, :3])
            alpha = np.full(bgr.shape[:2], 255, dtype=np.uint8)
        return (filename, bgr, alpha)

    def _load_templates(self) -> None:
        self._quote_template = self._load_one("bubble_quote.png")
        for name in ("continue_cream.png", "continue_gold.png"):
            item = self._load_one(name)
            if item is not None:
                self._arrow_templates.append(item)
        item = self._load_one("continue_dots.png")
        if item is not None:
            self._dots_templates.append(item)
        f_path = self._image_root.parent / "exploration" / "interact_f.png"
        if f_path.is_file():
            raw = cv2.imdecode(np.fromfile(str(f_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if raw is not None and raw.ndim == 3:
                self._interact_f_template = np.ascontiguousarray(raw)

    def _resolve_vertical_scale(self, vertical_scale: float | None) -> float:
        if vertical_scale is None:
            scale_fn = self._vertical_scale_fn
            vertical_scale = scale_fn() if scale_fn is not None else 1.0
        v = max(0.5, min(1.5, float(vertical_scale)))
        return 1.0 if abs(v - 1.0) < 1e-4 else round(v, 4)

    def _resolve_horizontal_scale(self, horizontal_scale: float | None = None) -> float:
        if horizontal_scale is None:
            scale_fn = self._horizontal_scale_fn
            try:
                value = float(scale_fn()) if scale_fn is not None else 1.0
            except Exception:
                return 1.0
        else:
            try:
                value = float(horizontal_scale)
            except Exception:
                return 1.0
        return value if 0.2 <= value <= 1.0 else 1.0

    @staticmethod
    def _scale_template_vertical(
        item: tuple[str, Frame, Frame],
        vertical_scale: float,
        horizontal_scale: float = 1.0,
    ) -> tuple[str, Frame, Frame]:
        name, bgr, alpha = item
        if abs(vertical_scale - 1.0) < 1e-6 and abs(horizontal_scale - 1.0) < 1e-6:
            return item
        th, tw = bgr.shape[:2]
        sh = max(2, int(round(th * vertical_scale)))
        sw = max(2, int(round(tw * horizontal_scale)))
        if sh == th and sw == tw:
            return item
        interp = cv2.INTER_AREA if (sh < th or sw < tw) else cv2.INTER_LINEAR
        # Premultiply BGR by alpha before resizing so unmasked transparent border
        # pixels cannot bleed into edge weights of subtle watermarks like `bubble_quote.png`.
        af = (alpha.astype(np.float32) / 255.0)[:, :, None]
        premul = cv2.resize(bgr.astype(np.float32) * af, (sw, sh), interpolation=interp)
        ra_f = cv2.resize(af[:, :, 0], (sw, sh), interpolation=interp)
        safe_a = np.where(ra_f > 1e-4, ra_f, 1.0)[:, :, None]
        sbgr = np.clip(np.round(premul / safe_a), 0, 255).astype(np.uint8)
        salpha = np.where(ra_f >= 0.75, 255, 0).astype(np.uint8)
        if not np.any(salpha):
            salpha = np.where(ra_f >= 0.5, 255, 0).astype(np.uint8)
        return (name, np.ascontiguousarray(sbgr), np.ascontiguousarray(salpha))

    def _templates_for_scale(
        self,
        vertical_scale: float,
        *,
        horizontal_scale: float | None = None,
    ) -> tuple[
        tuple[str, Frame, Frame] | None,
        list[tuple[str, Frame, Frame]],
        list[tuple[str, Frame, Frame]],
    ]:
        h_scale = self._resolve_horizontal_scale(horizontal_scale)
        if abs(vertical_scale - 1.0) < 1e-6 and abs(h_scale - 1.0) < 1e-6:
            return (self._quote_template, self._arrow_templates, self._dots_templates)
        key = (vertical_scale, round(h_scale, 4))
        cache = self._scaled_templates
        cached = cache.get(key)
        if cached is not None:
            return cached
        quote = (
            self._scale_template_vertical(self._quote_template, vertical_scale, h_scale)
            if self._quote_template is not None
            else None
        )
        arrows = [
            self._scale_template_vertical(item, vertical_scale, h_scale)
            for item in self._arrow_templates
        ]
        dots = [
            self._scale_template_vertical(item, vertical_scale, h_scale)
            for item in self._dots_templates
        ]
        scaled = (quote, arrows, dots)
        if len(cache) >= 8:
            cache.clear()
        cache[key] = scaled
        return scaled

    @property
    def ready(self) -> bool:
        return bool(self._quote_template or self._arrow_templates or self._dots_templates)

    @staticmethod
    def _match_masked(crop: Frame, bgr: Frame, alpha: Frame) -> tuple[float, float]:
        if crop.shape[0] < bgr.shape[0] or crop.shape[1] < bgr.shape[1]:
            return (0.0, 0.0)
        sq_res = cv2.matchTemplate(crop, bgr, cv2.TM_SQDIFF_NORMED, mask=alpha)
        sq_score = 1.0 - float(cv2.minMaxLoc(sq_res)[0])
        cc_res = cv2.matchTemplate(crop, bgr, cv2.TM_CCOEFF_NORMED, mask=alpha)
        cc_res = np.nan_to_num(cc_res, nan=0.0, posinf=0.0, neginf=0.0)
        cc_score = float(cv2.minMaxLoc(cc_res)[1])
        return (sq_score, cc_score)

    def _match_bubble_quote(
        self,
        frame: Frame,
        *,
        vertical_scale: float = 1.0,
        horizontal_scale: float | None = None,
    ) -> tuple[float, float] | None:
        h_scale = self._resolve_horizontal_scale(horizontal_scale)
        quote_tpl, _, _ = self._templates_for_scale(vertical_scale, horizontal_scale=h_scale)
        if quote_tpl is None:
            return None
        qx, qy, qw, qh = panel_roi(
            scale_bottom_anchored_roi(QUOTE_ROI, vertical_scale, pad_y=4),
            h_scale,
        )
        crop = frame[qy : qy + qh, qx : qx + qw]
        _, bgr, alpha = quote_tpl
        sq, cc = self._match_masked(crop, bgr, alpha)
        if sq >= QUOTE_SQ_THRESHOLD and cc >= QUOTE_CC_THRESHOLD:
            return (sq, cc)
        return None

    @staticmethod
    def _has_cream_bubble_body(
        frame: Frame,
        *,
        vertical_scale: float = 1.0,
        horizontal_scale: float = 1.0,
    ) -> bool:
        x, y, w, h = panel_roi(
            scale_bottom_anchored_roi(BUBBLE_INTERIOR_ROI, vertical_scale),
            horizontal_scale,
        )
        box = frame[y : y + h, x : x + w]
        b = box[:, :, 0].astype(np.int16)
        g = box[:, :, 1].astype(np.int16)
        r = box[:, :, 2].astype(np.int16)
        # Warm cream background (median BGR ~ [212, 234, 236]).
        cream = (
            (b >= 190) & (b <= 238)
            & (g >= 215) & (g <= 252)
            & (r >= 220) & (r <= 254)
            & (r >= b + 10)
        )
        if float(cream.mean()) < MIN_BUBBLE_CREAM_RATIO:
            return False
        # Accept any colored narration/dialogue text (dark brown, warm light brown,
        # green, cyan, gold) by measuring non-cream ink pixels inside the bubble.
        ink = np.maximum(np.maximum(np.abs(b - 212), np.abs(g - 234)), np.abs(r - 236)) > 35
        return float(ink.mean()) >= MIN_BUBBLE_TEXT_RATIO

    @staticmethod
    def _extract_pill_boxes(
        mask: Frame,
        *,
        min_h: int,
        max_h: int,
        min_w: int = 85,
        min_row_px: int = 32,
    ) -> list[tuple[int, int, int, int]]:
        """Extract capsule bounding boxes from a flat UI-color mask, splitting thin 3D-scenery bridges."""
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes: list[tuple[int, int, int, int]] = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if w < min_w:
                continue
            if min_h <= h <= max_h and area / float(w * h) >= 0.50:
                boxes.append((int(x), int(y), int(w), int(h)))
                continue
            if h > max_h or area / float(w * h) < 0.50:
                # Shaded 3D scenery (e.g. dark wall shadows behind shop options) can produce a
                # narrow vertical iso-contour ribbon bridging stacked pills or merging a pill into
                # the background. Prune narrow bridge rows inside this component and re-segment.
                comp = labels[y : y + h, x : x + w] == i
                thin_rows = comp.sum(axis=1) < min_row_px
                if not np.any(thin_rows):
                    continue
                pruned = comp.astype(np.uint8)
                pruned[thin_rows, :] = 0
                sub_count, _, sub_stats, _ = cv2.connectedComponentsWithStats(pruned)
                for j in range(1, sub_count):
                    sx, sy, sw, sh, sarea = sub_stats[j]
                    if sw >= min_w and min_h <= sh <= max_h and sarea / float(sw * sh) >= 0.50:
                        boxes.append((int(x + sx), int(y + sy), int(sw), int(sh)))
        return boxes

    @classmethod
    def _find_choice_pills(
        cls,
        frame: Frame,
        *,
        vertical_scale: float = 1.0,
        horizontal_scale: float = 1.0,
    ) -> list[tuple[int, int, int, int]]:
        """Detect right-side dialogue choice capsules (golden quest pills & charcoal normal pills).

        Golden quest pills (solid BGR ~ [106, 211, 244] with dark text) are prioritized
        ahead of charcoal normal pills (solid BGR ~ [42, 46, 53] with white text).
        """
        cx, cy, cw, ch = CHOICE_ROI
        h_scale = min(1.0, max(0.4, float(horizontal_scale)))
        if h_scale < 0.999:
            left = min(cx, panel_x(cx, h_scale))
            right = max(cx + cw, panel_x(cx + cw, h_scale))
            cx, cw = left, right - left
        roi = frame[cy : cy + ch, cx : cx + cw]
        b = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        r = roi[:, :, 2].astype(np.int16)
        min_h = max(20, int(round(30 * vertical_scale)))
        max_h = max(min_h + 10, int(round(96 * vertical_scale)))
        min_w = max(50, int(round(85 * h_scale)))
        min_row_px = max(20, int(round(32 * h_scale)))
        found: list[tuple[int, int, int, int, int]] = []

        # 1. Golden quest / task completion pills (e.g. "家具做好了！", "关于友邻服饰。").
        # Tight tolerance (±4 around flat UI fill [106, 211, 244]) keeps the capsule cleanly
        # separated from shaded yellow 3D scenery (like cottage doors) behind it.
        gold = ((np.abs(b - 106) <= 4) & (np.abs(g - 211) <= 4) & (np.abs(r - 244) <= 4)).astype(np.uint8)
        for x, y, w, h in cls._extract_pill_boxes(gold, min_h=min_h, max_h=max_h, min_w=min_w, min_row_px=min_row_px):
            patch = roi[y : y + h, x : x + w]
            dark = (patch[:, :, 0] < 120) & (patch[:, :, 1] < 120) & (patch[:, :, 2] < 130)
            if float(dark.mean()) >= 0.015:
                found.append((0, int(x + cx), int(y + cy), int(w), int(h)))

        # 2. Standard charcoal choice pills (1-line and 2-line).
        # Tight tolerance (±5 around flat UI fill [42, 46, 53]) plus thin-bridge pruning keeps
        # stacked choice pills cleanly separated from dark shaded 3D interiors (e.g. Glenn's Goods).
        charcoal = ((np.abs(b - 42) <= 5) & (np.abs(g - 46) <= 5) & (np.abs(r - 53) <= 5)).astype(np.uint8)
        for x, y, w, h in cls._extract_pill_boxes(charcoal, min_h=min_h, max_h=max_h, min_w=min_w, min_row_px=min_row_px):
            patch = roi[y : y + h, x : x + w]
            white = (patch[:, :, 0] > 190) & (patch[:, :, 1] > 190) & (patch[:, :, 2] > 190)
            if float(white.mean()) >= 0.015:
                found.append((1, int(x + cx), int(y + cy), int(w), int(h)))

        found.sort(key=lambda item: (item[0], item[2]))
        return [(x, y, w, h) for _, x, y, w, h in found]

    def _has_waiting_dots(
        self,
        frame: Frame,
        *,
        vertical_scale: float = 1.0,
        horizontal_scale: float | None = None,
    ) -> bool:
        """Detect the 3-dot waiting wave (`○ ○ ○`) that cannot be sped up with F.

        Uses both animation-invariant blob geometry (3 aligned dots inside the
        blank bottom-center strip of the bubble) and the `continue_dots.png` template.
        """
        h_scale = self._resolve_horizontal_scale(horizontal_scale)
        bx, by, bw, bh = panel_roi(
            scale_bottom_anchored_roi((610, 666, 62, 22), vertical_scale, pad_y=3),
            h_scale,
        )
        crop = frame[by : by + bh, bx : bx + bw]
        b = crop[:, :, 0].astype(np.int16)
        g = crop[:, :, 1].astype(np.int16)
        r = crop[:, :, 2].astype(np.int16)
        diff = np.maximum(np.maximum(np.abs(b - 212), np.abs(g - 234)), np.abs(r - 236))
        min_dh = max(5, int(round(8 * vertical_scale)))
        max_dh = max(min_dh + 4, int(round(18 * vertical_scale)))
        min_dw = max(4, int(round(8 * h_scale)))
        max_dw = max(min_dw + 2, int(round(18 * h_scale)))
        min_area = max(16, int(round(50 * vertical_scale * h_scale)))
        count, _, stats, _ = cv2.connectedComponentsWithStats((diff > 25).astype(np.uint8))
        dots = [
            (stats[i][0], stats[i][1], stats[i][2], stats[i][3])
            for i in range(1, count)
            if min_dw <= stats[i][2] <= max_dw and min_dh <= stats[i][3] <= max_dh and stats[i][4] >= min_area
        ]
        if len(dots) >= 3:
            ys = [d[1] for d in dots]
            if max(ys) - min(ys) <= 4:
                return True

        dx, dy, dw, dh = panel_roi(
            scale_bottom_anchored_roi(DOTS_ROI, vertical_scale, pad_y=4),
            h_scale,
        )
        dots_crop = frame[dy : dy + dh, dx : dx + dw]
        _, _, dots_templates = self._templates_for_scale(vertical_scale, horizontal_scale=h_scale)
        for _, bgr, alpha in dots_templates:
            sq, cc = self._match_masked(dots_crop, bgr, alpha)
            if sq >= DOTS_SQ_THRESHOLD and cc >= DOTS_CC_THRESHOLD:
                return True
        return False

    def _interact_f_for_scale(
        self,
        vertical_scale: float,
        horizontal_scale: float = 1.0,
    ) -> Frame | None:
        tpl = self._interact_f_template
        if tpl is None:
            return None
        if abs(vertical_scale - 1.0) < 1e-6 and abs(horizontal_scale - 1.0) < 1e-6:
            return tpl
        key = (vertical_scale, round(horizontal_scale, 4))
        cache = self._scaled_interact_f
        cached = cache.get(key)
        if cached is not None:
            return cached
        th, tw = tpl.shape[:2]
        sh = max(2, int(round(th * vertical_scale)))
        sw = max(2, int(round(tw * horizontal_scale)))
        if sh == th and sw == tw:
            return tpl
        interp = cv2.INTER_AREA if (sh < th or sw < tw) else cv2.INTER_LINEAR
        scaled = np.ascontiguousarray(cv2.resize(tpl, (sw, sh), interpolation=interp))
        if len(cache) >= 8:
            cache.clear()
        cache[key] = scaled
        return scaled

    def _has_interact_f_prompt(
        self,
        frame: Frame,
        *,
        vertical_scale: float = 1.0,
        horizontal_scale: float = 1.0,
    ) -> bool:
        """Return True when the overworld `[F]` interact prompt is already visible on screen.

        During the closing transition of a neighbor dialogue, the farewell bubble can linger
        for a few frames after overworld `[F] <NeighborName>` reappears inside `CHOICE_ROI`.
        Because world interact prompts never coexist with an active dialogue, suppressing
        detection prevents clicking `[F] <NeighborName>` as a fake choice pill or pressing `F`
        on the fading bubble and immediately re-entering the conversation.
        """
        raw_tpl = self._interact_f_template
        if raw_tpl is None:
            return False
        scaled_tpl = self._interact_f_for_scale(vertical_scale, horizontal_scale)
        candidates = [scaled_tpl] if scaled_tpl is not None else []
        if raw_tpl is not scaled_tpl:
            candidates.append(raw_tpl)
        fx, fy, fw, fh = panel_roi(DIALOGUE_INTERACT_F_ROI, horizontal_scale)
        crop = frame[fy : fy + fh, fx : fx + fw]
        for tpl in candidates:
            sq, cc, _, _ = PickupDetector._match_bgr(crop, tpl)
            if cc >= INTERACT_F_CC_THRESHOLD and sq >= DIALOGUE_INTERACT_F_SQ_THRESHOLD:
                return True
        return False

    def has_bubble_body(
        self,
        frame: Frame | None,
        *,
        vertical_scale: float | None = None,
        horizontal_scale: float | None = None,
    ) -> bool:
        """Return True when the warm-cream dialogue bubble interior with text ink is visible."""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        v_scale = self._resolve_vertical_scale(vertical_scale)
        h_scale = self._resolve_horizontal_scale(horizontal_scale)
        return self._has_cream_bubble_body(frame, vertical_scale=v_scale, horizontal_scale=h_scale)

    def has_overworld_interact_f(
        self,
        frame: Frame | None,
        *,
        vertical_scale: float | None = None,
        horizontal_scale: float | None = None,
    ) -> bool:
        """Return True when an overworld `[F]` interact prompt is visible on screen."""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        v_scale = self._resolve_vertical_scale(vertical_scale)
        h_scale = self._resolve_horizontal_scale(horizontal_scale)
        return self._has_interact_f_prompt(frame, vertical_scale=v_scale, horizontal_scale=h_scale)

    def find_choice_pills(
        self,
        frame: Frame | None,
        *,
        vertical_scale: float | None = None,
        horizontal_scale: float | None = None,
    ) -> list[tuple[int, int, int, int]]:
        """Public wrapper for right-side capsule detection with active display scaling applied."""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return []
        v_scale = self._resolve_vertical_scale(vertical_scale)
        h_scale = self._resolve_horizontal_scale(horizontal_scale)
        return self._find_choice_pills(frame, vertical_scale=v_scale, horizontal_scale=h_scale)

    def detect(
        self,
        frame: Frame,
        *,
        include_waiting: bool = False,
        vertical_scale: float | None = None,
        horizontal_scale: float | None = None,
    ) -> DialogueHit | None:
        if frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        v_scale = self._resolve_vertical_scale(vertical_scale)
        h_scale = self._resolve_horizontal_scale(horizontal_scale)
        if not self._has_cream_bubble_body(frame, vertical_scale=v_scale, horizontal_scale=h_scale):
            return None
        quote_scores = self._match_bubble_quote(frame, vertical_scale=v_scale, horizontal_scale=h_scale)
        if self._quote_template is not None and quote_scores is None:
            return None
        if self._has_interact_f_prompt(frame, vertical_scale=v_scale, horizontal_scale=h_scale):
            return None
        # Return choice pills first so Exploration can click or pause per user setting.
        pills = self._find_choice_pills(frame, vertical_scale=v_scale, horizontal_scale=h_scale)
        if pills:
            video_annotations.publish_frame_boxes(frame, pills, label=video_annotations.Label.DIALOGUE)
            return DialogueHit(
                "choice",
                f"choice_{len(pills)}",
                1.0,
                1.0,
                box=pills[0],
                choice_count=len(pills),
                choice_boxes=tuple(pills),
            )
        # Pause cleanly on the 3-dot waiting indicator (`○ ○ ○`).
        if self._has_waiting_dots(frame, vertical_scale=v_scale, horizontal_scale=h_scale):
            if include_waiting:
                return DialogueHit("waiting", "continue_dots.png", 1.0, 1.0)
            return None

        ax, ay, aw, ah = panel_roi(
            scale_bottom_anchored_roi(ARROW_ROI, v_scale, pad_y=4),
            h_scale,
        )
        arrow_crop = frame[ay : ay + ah, ax : ax + aw]
        _, arrow_templates, _ = self._templates_for_scale(v_scale, horizontal_scale=h_scale)
        best_arrow: DialogueHit | None = None
        for name, bgr, alpha in arrow_templates:
            sq, cc = self._match_masked(arrow_crop, bgr, alpha)
            if sq >= ARROW_SQ_THRESHOLD and cc >= ARROW_CC_THRESHOLD:
                hit = DialogueHit("teardrop", name, sq, cc)
                if best_arrow is None or (hit.cc_score, hit.sq_score) > (best_arrow.cc_score, best_arrow.sq_score):
                    best_arrow = hit
        if best_arrow is not None:
            return best_arrow

        # Confirmed dialogue bubble with text, no choice pills, and no 3-dot wait:
        # press advance key to speed up text reveal.
        if quote_scores is not None:
            return DialogueHit("typing", "bubble_quote.png", quote_scores[0], quote_scores[1])
        return None


@dataclass(frozen=True)
class _BubbleTextSig:
    """Fade- and bounce-scale-tolerant ink signature of a dialogue bubble's text."""

    grid: I16Array
    bbox_grid: F32Array | None = None
    bbox_w: int = 0
    bbox_h: int = 0
