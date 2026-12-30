"""Recipe cards of the stove's recipe list: card frames, padlocks, the scroll thumb, overlap and
how the names on them are compared.

This package's own copy of what it used to borrow from the stable edition (854ebd5e):
the catalog detectors of ``action.recipe_explore`` (#401/#812/#822), and ``dish_title_roi`` and
``recipe_key`` of ``action.recipe_hint``, so those modules can be deleted without touching this package.
They work on the 1280x720 capture with its residual squeeze (``scales``); nothing sends an input.
"""

from __future__ import annotations

import re
import unicodedata

import cv2
import numpy as np

from arrowpetit.agent.game_view import hud_x, panel_x
from arrowpetit.agent.zh_text import normalize_zh_recipe_name

from .cooking_ingredients import color_mask

CATALOG_COLUMNS = (97, 229, 360)
BRIGHT_CARD_BOUNDS = ((201, 232, 233), (245, 255, 255))
DIMMED_CARD_BOUNDS = ((124, 134, 137), (170, 180, 183))


def _locked_padlocks(frame, scales=(1., 1.)) -> list[tuple[int, int]]:
    """Find padlock centres on the three columns of level-gated cards."""
    sx, sy = scales
    top = round(85 * sy)
    mask = color_mask(frame[top:720 - round(62 * sy), :round(430 * sx)], (58, 98, 128), (76, 112, 146))
    padlocks: list[tuple[int, int]] = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (14 <= round(w / sx) <= 23 and 17 <= round(h / sy) <= 26):
            continue
        cx = x + w // 2
        if min(abs(cx - round(col * sx)) for col in (99, 231, 362)) <= 4:
            padlocks.append((cx, y + top + h // 2))
    return padlocks


def _dimmed_frame_edges_ok(mask, x, y, w, h, scales=(1., 1.)):
    """Require rectangular rim coverage so irregular grey background blobs cannot false-match."""
    sx, sy = scales
    box = mask[y:y + h, x:x + w]
    bx, by = max(1, round(6 * sx)), max(1, round(6 * sy))
    edges = (
        box[round(20 * sy):h - round(20 * sy), :bx],
        box[round(25 * sy):h - round(20 * sy), w - bx:],
        box[h - by:, round(15 * sx):w - round(15 * sx)],
        box[:by, round(15 * sx):w - round(35 * sx)],
    )
    return all(edge.size and cv2.countNonZero(edge) / edge.size >= 0.70 for edge in edges)


def dimmed_catalog_cards(frame, scales=(1., 1.), bright=()) -> list[tuple[int, int]]:
    """Locate complete dimmed mastered cards, excluding bright cards and level-locked padlocks."""
    sx, sy = scales
    top = round(85 * sy)
    bottom = 720 - round(62 * sy)
    dimmed = color_mask(frame[top:bottom, :round(430 * sx)], *DIMMED_CARD_BOUNDS)
    padlocks: list[tuple[int, int]] | None = None
    cards: list[tuple[int, int]] = []
    for contour in cv2.findContours(dimmed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (114 <= round(w / sx) <= 127 and 136 <= round(h / sy) <= 148):
            continue
        cx, cy = x + w // 2, y + top + round(64 * sy)
        if min(abs(cx / sx - col) for col in CATALOG_COLUMNS) > 6:
            continue
        if any(abs(cx - bx) <= 8 and abs(cy - by) <= 8 for bx, by, *_ in bright):
            continue
        if not _dimmed_frame_edges_ok(dimmed, x, y, w, h, scales):
            continue
        # Mastered recipes without enough ingredients show the dimmed chef-hat row.
        hats = dimmed[y + round(108 * sy):y + round(134 * sy), cx - round(45 * sx):cx + round(45 * sx)]
        if cv2.countNonZero(hats) < 55 * sx * sy:
            continue
        if padlocks is None:
            padlocks = _locked_padlocks(frame, scales)
        if any(x <= px <= x + w and y + top <= py <= y + top + h for px, py in padlocks):
            continue
        cards.append((cx, cy))
    return sorted(cards, key=lambda c: (c[1] // 15, c[0]))


def catalog_cards(frame, scales=(1., 1.), *, include_dimmed=True):
    """Match full cards in normalized screen coordinates; keep click points in that space."""
    sx, sy = scales
    top = round(85 * sy)
    bottom = 720 - round(62 * sy)
    mask = color_mask(frame[top:bottom, :round(430 * sx)], *BRIGHT_CARD_BOUNDS)
    cards = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (114 <= round(w/sx) <= 127 and 136 <= round(h/sy) <= 148):
            continue
        cx, cy = x + w // 2, y + top + round(64*sy)
        ribbon = frame[cy+round(45*sy):cy+round(69*sy), cx-round(52*sx):cx+round(42*sx)]
        pending = cv2.countNonZero(color_mask(ribbon, (125,130,45), (204,194,109))) > 750*sx*sy
        cards.append((cx, cy, pending))
    if include_dimmed:
        cards.extend((cx, cy, False) for cx, cy in dimmed_catalog_cards(frame, scales, cards))
    return sorted(cards, key=lambda c: (c[1] // 15, c[0]))


def card_selected(frame, x, y, scales=(1., 1.)):
    sx, sy = scales
    edges = frame[y-round(52*sy):y+round(36*sy), x-round(66*sx):x+round(67*sx)]
    mask = color_mask(edges, (15,85,145), (95,165,226))
    width = round(8*sx)
    return all(cv2.countNonZero(side) >= 100*sx*sy for side in (mask[:, :width], mask[:, -width:]))


def card_image(frame, x, y):
    return frame[y-27:y+27, x-27:x+27].copy()


def same_card(first, second):
    score = cv2.matchTemplate(first, second[5:-5, 5:-5], cv2.TM_SQDIFF)
    return float(score.min()) < 44 * 44 * 3 * 5**2


def catalog_thumb(frame, scales=(1., 1.)):
    """Find the translucent scroll thumb by contrast against both sides of its track."""
    sx, sy = scales
    strip = frame[round(86*sy):720-round(62*sy), round(428*sx):round(444*sx), :3]
    if strip.shape[:2] != (572, 16):
        strip = cv2.resize(strip, (16, 572))
    strip = strip.astype(np.float32).mean(axis=2)
    left = strip[:, 4:7].mean(axis=1) - strip[:, :2].mean(axis=1)
    right = strip[:, 10:12].mean(axis=1) - strip[:, 14:].mean(axis=1)
    bright = (left > 3) & (right > 3) & (left + right > 36)
    # A background edge can hide one side of the translucent thumb. Bridge only
    # short, enclosed gaps where the combined contrast still shows the thumb.
    enclosed = cv2.morphologyEx(bright.astype(np.uint8)[:, None], cv2.MORPH_CLOSE,
                                np.ones((21, 1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=(0,))
    bright |= (enclosed[:, 0] != 0) & (left + right > 36)
    mask = cv2.morphologyEx(bright.astype(np.uint8)[:, None], cv2.MORPH_CLOSE,
                            np.ones((12, 1), np.uint8))
    rows = np.flatnonzero(mask)
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    longest = max(runs, key=len)
    if len(longest) < 35:
        return None
    return int(longest[0]) + 86, int(longest[-1]) + 86


def locked_rows(frame, scales=(1., 1.)):
    """Find padlocks centred on the three columns of level-gated cards."""
    return sorted(py for _, py in _locked_padlocks(frame, scales))


def same_top_recipes(before, after, scales=(1., 1.), *, stretched=False) -> bool:
    """Compare the first row by its icons, allowing for a pull against the upper end stop."""
    sx, sy = scales
    expected = round(156 * sy)  # card top at 92, centre 64 below it

    def first_row(frame, extra=0):
        return [(x, y) for x, y, _ in catalog_cards(frame, scales) if -4 <= y - expected <= 4 + extra]

    first = first_row(before)
    last = first_row(after, round(32 * sy) if stretched else 0)
    if not first or not last:
        return False

    # The row moves as a unit. A border can be obscured, so sample the same columns
    # at each row's own height. Smooth subpixel shifts introduced by the animation.
    def icon(frame, x, y):
        crop = frame[y - 44:y + 44, x - 44:x + 44]
        small = cv2.resize(crop, (54, 54), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (0, 0), 3)

    y, v = first[0][1], last[0][1]
    centres = (round(col * sx) for col in CATALOG_COLUMNS)
    columns = [x for x in centres if any(abs(cx - x) <= 6 for cx, _ in first + last)]
    return bool(columns) and all(same_card(icon(before, x, y), icon(after, x, v)) for x in columns)


def catalog_moved(before, after, down, scales=(1., 1.)):
    first, last = catalog_thumb(before, scales), catalog_thumb(after, scales)
    if first and last and abs((first[1] - first[0]) - (last[1] - last[0])) <= 12:
        return (last[0] - first[0]) * (1 if down else -1) > 3
    # Ignore animated backgrounds, selection borders and incidental OCR changes.
    cards = catalog_cards(before, scales)
    if not cards:
        locks = locked_rows(before, scales)
        other = locked_rows(after, scales)
        return bool(locks) and (len(locks) != len(other) or any(
            abs(a - b) > 4 for a, b in zip(locks, other)))
    same = sum(same_card(card_image(before, x, y), card_image(after, x, y))
               for x, y, _ in cards)
    return same * 2 < len(cards)


def catalog_overlap(frame, cards, previous, anchor, selected, scales, prior_thumb=None):
    """Track verified cells using selection or measured scrolling, never icon similarity."""
    if not previous or anchor is None:
        return {}, "首屏或无连续记录"
    ax, ay, name = anchor
    marked = [(x, y) for x, y, _ in cards if card_selected(frame, x, y, scales)]
    offset = None
    if len(marked) == 1:
        x, y = marked[0]
        if abs(x-ax) <= 5 and y < ay:
            current = selected(frame)
            if current and current != name:
                return {}, "选中菜名已变化"
            if current == name:
                offset = ay-y
    method = "选中卡片"
    if offset is None:
        thumb = catalog_thumb(frame, scales)
        if not prior_thumb or not thumb:
            return {}, "无可靠选中卡片或滚动条"
        height = prior_thumb[1] - prior_thumb[0] + 1
        delta = thumb[0] - prior_thumb[0]
        if delta < 4 or abs(thumb[1]-prior_thumb[1]-delta) > 6:
            return {}, "滚动条长度或方向异常"
        # The normalized track is 572 px. Convert its travel to content
        # displacement, then snap to a unique row on the actual card grid.
        travel = delta * (720-round(86*scales[1])-round(62*scales[1])) / height
        offsets = [py-cy for cx, cy, _ in cards for px, py in previous
                   if abs(cx-px) <= 5 and py > cy and abs(py-cy-travel) < 45*scales[1]]
        if not offsets or max(offsets)-min(offsets) > 8:
            return {}, "未定位重叠行"
        offset = round(sum(offsets)/len(offsets))
        method = "滚动条与行列"
    return overlapping_cells(cards, previous, offset), f"{method}位移 {offset}"


def overlapping_cells(cards, previous, offset):
    known = {}
    for cx, cy, ribbon in cards:
        for (px, py), (dish, waiting) in previous.items():
            if abs(cx-px) <= 5 and abs(cy+offset-py) <= 6:
                if ribbon != waiting:
                    return {}
                known[cx, cy] = dish, waiting
    return known


def dish_title_roi(roi, sx, sy, *, picker=False):
    """The picker header sits on the left HUD; the selected dish is on the centre panel."""
    x, y, w, h = roi
    left = hud_x(x, sx) if picker else panel_x(x, sx)
    top = round(y * sy)
    bottom = y + h if picker else round(360 + (y+h-360)*sy)
    return left, top, round(w*sx), bottom-top


def recipe_key(text: str) -> str:
    """A dish or ingredient name as it is compared: no punctuation, one width and case, and the
    Chinese variants of OCR and the Traditional client folded together."""
    cleaned = re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", text)).casefold()
    return normalize_zh_recipe_name(cleaned)
