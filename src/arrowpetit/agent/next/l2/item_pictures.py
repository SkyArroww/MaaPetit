"""L2 pictures of 家具 and 服饰: cut out of the collection album and kept on this computer.

The backpack shows no names, so its items are told by their pictures (``item_matching``). Icons of
them are an optional download (``cooking_resources.living_items``). The album scan, which reads
every name anyway, also keeps the picture above each collected item's name (``save_pictures``): the
game's own, cut out here. They stay in ``cache/album-pictures`` and are never sent anywhere.

A picture is kept without its background, on the 64x64 grid of a backpack cell, so it can be laid
on the disc colour of the cell it is compared with (``ItemPicture.on``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import cv2
import numpy as np
from numpy.typing import NDArray

from arrowpetit.agent.img_types import Frame

Mask = NDArray[np.bool_]

CELL = 64  # one backpack cell, its disc's centre in the middle
FORMAT = 1  # of the kept files; files of another format are not used

# The disc behind an item, by quality 1 to 5 (white, blue, purple, gold, shimmering), BGR. The
# last one runs through pale colours all the time: its value here only stands for them, the real
# colour is always taken from the picture (``shimmer``).
DISC_COLOURS = np.array(((196, 202, 203), (186, 184, 137), (162, 128, 155), (66, 167, 205), (225, 190, 194)), np.float32)
QUALITIES = range(1, len(DISC_COLOURS) + 1)
SHIMMER = 5
DISC_DELTA = 12  # the four still colours were never further off than 3; the fifth is 20 or more away

# An item in the album: ``ALBUM_ABOVE`` px above the middle of its name and 20 below, 180 wide.
ALBUM_ABOVE, ALBUM_BELOW, ALBUM_HALF = 140, 20, 90
ALBUM_SCALE, ALBUM_CENTRE_Y = 0.45, 47.0  # onto the cell
ALBUM_BADGE = (slice(8, 38), slice(126, 160))  # the 新 badge
ALBUM_RIM = (slice(84, 122), slice(15, 166))  # the lower part of the disc, tinted by quality
ALBUM_NAME = 126  # the name starts here
PAPER = (228, 244, 244)
CREAM = (212, 232, 234)
# The disc runs from the first colour to the second towards its lower rim, by quality.
ALBUM_DISCS = {
    1: (CREAM, (203, 213, 214)),
    2: (CREAM, (190, 196, 166)),
    3: (CREAM, (180, 163, 183)),
    4: (CREAM, (116, 190, 215)),
}
ITEM_DELTA = 14   # further from every background colour than this is the item
MIN_SPECK = 10    # smaller spots are not
MIN_SHIMMER = 60  # pixels that show the shimmering disc
ICON_SIZE = 53    # an icon, on the cell

_y, _x = np.mgrid[-CELL // 2:CELL // 2, -CELL // 2:CELL // 2]
_far = _x ** 2 + _y ** 2
# The part of a cell compared: its disc without the number (lower right) and the marks (upper left).
COMPARED = ((_far < 28 ** 2) & ~((_x > 4) & (_y > 12) & (_far > 17 ** 2)) & ~((_x < -10) & (_y < -10) & (_far > 19 ** 2)))
RIM = (_far < 28 ** 2) & (_far > 25.5 ** 2) & ~((_x > 4) & (_y > 6))


@dataclass(frozen=True, eq=False)
class ItemPicture:
    """One item on a cell, without its background."""

    paint: Frame  # (64, 64, 3) float32, already weighted by ``cover``
    cover: Frame  # (64, 64) float32, 0 background to 1 item
    clear: Mask  # (64, 64), False where the picture cannot tell item from background
    quality: int | None = None  # None when the picture does not show it

    def on(self, colour: Frame) -> Frame:
        """The item on a disc of ``colour``."""
        return self.paint + colour * (1 - self.cover)[:, :, None]


# ── comparing ───────────────────────────────────────────────────────────
def softened(picture: Frame, by: float) -> Frame:
    """``picture`` without what a move by parts of a pixel changes."""
    return cv2.GaussianBlur(picture.astype(np.float32), (0, 0), by)


def moved(cell: Frame, right: float, down: float) -> Frame:
    """``cell``, moved by parts of a pixel."""
    return cv2.warpAffine(cell, np.array(((1, 0, right), (0, 1, down)), np.float32), (CELL, CELL),
                          borderMode=cv2.BORDER_REPLICATE)


# ── cutting ─────────────────────────────────────────────────────────────
def album_crop(image: Frame, x: int, y: int) -> Frame:
    """The item above the name centred at (x, y) of a joined album list, its missing edge filled."""
    top, left = y - ALBUM_ABOVE, x - ALBUM_HALF
    crop = image[max(0, top):y + ALBUM_BELOW, max(0, left):x + ALBUM_HALF]
    above, before = max(0, -top), max(0, -left)
    return cv2.copyMakeBorder(crop, above, ALBUM_ABOVE + ALBUM_BELOW - above - crop.shape[0],
                              before, 2 * ALBUM_HALF - before - crop.shape[1], cv2.BORDER_CONSTANT, value=PAPER)


def _off_line(pixels: Frame, start: Sequence[float] | Frame, end: Sequence[float] | Frame) -> tuple[Frame, Frame]:
    """How far each pixel is from the colours between ``start`` and ``end`` (one colour, or one for
    every pixel), and how near ``end`` it is."""
    a = np.asarray(start, np.float32)
    way = np.asarray(end, np.float32) - a
    along = np.clip(((pixels - a) * way).sum(axis=-1) / np.maximum((way * way).sum(axis=-1), 1e-6), 0, 1)
    return np.abs(pixels - (a + along[..., None] * way)).max(axis=2), along


def shimmer(pixels: Frame, where: Mask) -> tuple[Frame, Mask] | None:
    """The shimmering disc under an item: its colour all over ``pixels``, and which pixels of
    ``where`` show it. None when too few do.

    At any moment its colour runs evenly from one side to the other, so a plane through the pale
    pixels is the disc, and what does not lie on it belongs to the item."""
    height, width = pixels.shape[:2]
    down, right = np.mgrid[:height, :width].astype(np.float32)
    place = np.stack([np.ones_like(down), right / width - 0.5, down / height - 0.5], axis=-1)
    pale = where & (pixels.min(axis=2) > 165) & (pixels.max(axis=2) > 218)
    shown = pale
    plane = np.zeros((3, 3), np.float32)
    for reach in (24, 14, 9, 7, 7):
        if np.count_nonzero(shown) < MIN_SHIMMER:
            return None
        plane = np.linalg.lstsq(place[shown], pixels[shown], rcond=None)[0]
        shown = pale & (np.abs(pixels - place @ plane).max(axis=2) < reach)
    if np.count_nonzero(shown) < MIN_SHIMMER:
        return None
    return np.clip(place @ plane, 0, 255).astype(np.float32), shown


def cell_disc(cell: Frame) -> tuple[int, Frame]:
    """The quality the disc of a backpack cell shows, and its colour (one, or one for every pixel)."""
    pixels = cell.astype(np.float32)
    rim = np.median(pixels[RIM], axis=0)
    off = np.abs(DISC_COLOURS[:SHIMMER - 1] - rim).max(axis=1)
    if off.min() <= DISC_DELTA:
        quality = int(off.argmin()) + 1
        return quality, DISC_COLOURS[quality - 1]
    found = shimmer(pixels, RIM)
    return SHIMMER, DISC_COLOURS[SHIMMER - 1] if found is None else found[0]


def album_disc(crop: Frame) -> tuple[int, Frame, Frame]:
    """The quality the album's disc shows, and the two colours it runs between."""
    rim = crop[ALBUM_RIM].astype(np.float32)
    votes: dict[int, int] = {}
    still = _off_line(rim, PAPER, CREAM)[0] < 7
    for quality, (start, end) in ALBUM_DISCS.items():
        off, along = _off_line(rim, start, end)
        still |= off < 7
        votes[quality] = int(np.count_nonzero((off < 7) & (along > 0.3)))  # they all start from the same cream
    best = max(votes, key=lambda quality: votes[quality])
    where = np.zeros(crop.shape[:2], bool)
    where[ALBUM_RIM] = ~still
    found = shimmer(crop.astype(np.float32), where)
    if found is not None and np.count_nonzero(found[1]) > votes[best]:
        return SHIMMER, found[0], found[0]
    start, end = (np.asarray(colour, np.float32) for colour in ALBUM_DISCS[best])
    return best, start, end


def album_picture(crop: Frame) -> ItemPicture:
    """Cut the item out of an ``album_crop``."""
    pixels = crop.astype(np.float32)
    quality, start, end = album_disc(crop)
    off = _off_line(pixels, PAPER, start)[0]
    if quality != SHIMMER:
        off = np.minimum(off, _off_line(pixels, start, end)[0])
    item = (off > ITEM_DELTA).astype(np.uint8)
    item[ALBUM_NAME:] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(item)
    for index in range(1, count):
        if stats[index, 4] < MIN_SPECK:
            item[labels == index] = 0
    # A hole in the item is background seen through it, or a part as pale as the disc.
    filled = np.zeros_like(item)
    outlines = cv2.findContours(item, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    cv2.drawContours(filled, outlines, -1, (1.0,), -1)
    unsure = (filled > 0) & (item == 0)
    unsure[ALBUM_BADGE] = True
    shown = ((item > 0) | unsure).astype(np.float32)

    half = CELL // 2
    onto = np.array([[ALBUM_SCALE, 0, half - ALBUM_HALF * ALBUM_SCALE],
                     [0, ALBUM_SCALE, half - ALBUM_CENTRE_Y * ALBUM_SCALE]], np.float32)

    def warp(layer: Frame) -> Frame:
        smooth = cv2.GaussianBlur(layer, (0, 0), 0.75)
        return cv2.warpAffine(smooth, onto, (CELL, CELL), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    clear = np.asarray(warp(unsure.astype(np.float32)) < 0.25, bool)
    return ItemPicture(warp(pixels * shown[:, :, None]), warp(shown), clear, quality)


def icon_picture(icon: Frame) -> ItemPicture | None:
    """An icon with transparency, laid on a cell."""
    if icon.ndim != 3 or icon.shape[2] != 4 or icon.dtype != np.uint8:
        return None
    small = cv2.resize(icon, (ICON_SIZE, ICON_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    start = (CELL - ICON_SIZE) // 2
    inside = slice(start, start + ICON_SIZE)
    paint, cover = np.zeros((CELL, CELL, 3), np.float32), np.zeros((CELL, CELL), np.float32)
    cover[inside, inside] = small[:, :, 3] / 255
    paint[inside, inside] = small[:, :, :3] * cover[inside, inside][:, :, None]
    return ItemPicture(paint, cover, np.ones((CELL, CELL), bool))


def cell_picture(cell: Frame) -> ItemPicture:
    """The item of a backpack cell. Its number and marks belong to that one moment: not ``clear``."""
    pixels = cell.astype(np.float32)
    quality, colour = cell_disc(cell)
    item = (np.abs(pixels - colour).max(axis=2) > ITEM_DELTA).astype(np.float32)
    return ItemPicture(pixels * item[:, :, None], item, COMPARED.copy(), quality)


# ── keeping ─────────────────────────────────────────────────────────────
UNUSABLE = (OSError, ValueError, KeyError, IndexError, EOFError, BadZipFile)


def save_pictures(path: Path, pictures: Iterable[tuple[str, ItemPicture]], collected: int) -> None:
    """Replace the file of one album tab, which says it has ``collected`` items, or of the opened
    cells of one backpack tab. A name can come more than once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs = list(pictures)
    values = [picture for _, picture in pairs]
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            np.savez_compressed(
                file, format=np.array(FORMAT), collected=np.array(collected),
                names=np.array([name for name, _ in pairs], dtype=np.str_),
                quality=np.array([value.quality or 0 for value in values], np.uint8),
                paint=np.array([np.clip(value.paint, 0, 255) for value in values]).astype(np.uint8),
                cover=np.array([np.clip(value.cover * 255, 0, 255) for value in values]).astype(np.uint8),
                clear=np.array([value.clear for value in values], bool),
            )
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def pictures_for(path: Path) -> int | None:
    """How many items the album tab had when its pictures were kept; None without a usable file."""
    try:
        with np.load(path, allow_pickle=False) as data:
            return int(data["collected"]) if int(data["format"]) == FORMAT else None
    except UNUSABLE:
        return None


def load_pictures(path: Path) -> list[tuple[str, ItemPicture]]:
    """What ``save_pictures`` kept; empty when there is no such file or it cannot be used."""
    try:
        with np.load(path, allow_pickle=False) as data:
            if int(data["format"]) != FORMAT:
                return []
            names, quality = data["names"], data["quality"]
            paint, cover, clear = data["paint"], data["cover"], data["clear"]
            return [(str(name), ItemPicture(paint[i].astype(np.float32), cover[i].astype(np.float32) / 255, clear[i],
                                            int(quality[i]) or None)) for i, name in enumerate(names)]
    except UNUSABLE:
        return []


def newest(pictures: Iterable[tuple[str, ItemPicture]], per_name: int) -> list[tuple[str, ItemPicture]]:
    """The last ``per_name`` pictures of every name, in their order."""
    left: dict[str, int] = {}
    kept = []
    for name, picture in reversed(list(pictures)):
        left[name] = left.get(name, per_name) - 1
        if left[name] >= 0:
            kept.append((name, picture))
    return kept[::-1]
