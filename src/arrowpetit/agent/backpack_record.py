"""One account's backpack, shared by every scan that counts items and by the client.

The file layout mirrors ``arrowpetit-account/src/backpack.rs``: ``config/backpack/CN/<uid>.json``
(``config/backpack/default.json`` before an account is known) holds one section per kind of
item. An item belongs to one section only, whichever scan saw it, so it has one count.
Writers hold the cooking record's lock (``cuisine_record``). This module is a side service: it
never touches the game and can be used by old and new code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from arrowpetit.agent.file_io import write_json

SCHEMA_VERSION = 1
# Cooking ingredients, with a count per star level. Read and written through ``cuisine_record``.
INGREDIENTS = "ingredients"


class BackpackError(RuntimeError):
    """The backpack could not be read safely."""


def backpack_dir(base: Path) -> Path:
    return base / "config" / "backpack"


def backpack_path(base: Path, key: str) -> Path:
    if key.startswith("CN:"):
        return backpack_dir(base) / "CN" / f"{key[3:]}.json"
    return backpack_dir(base) / "default.json"


def read_backpack(base: Path, key: str) -> dict[str, Any]:
    """The account's backpack. A section that is missing was never recorded."""
    path = backpack_path(base, key)
    if not path.exists():
        return {"schema_version": SCHEMA_VERSION, "sections": {}, "updated_at": None}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise BackpackError("背包记录无法读取。") from error
    if (not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION
            or not isinstance(value.get("sections"), dict)):
        raise BackpackError("背包记录格式无效。")
    return value


def write_section(base: Path, key: str, name: str, section: object, stamp: str) -> None:
    """Replace one section and keep the others as they are. The caller holds the store lock."""
    backpack = read_backpack(base, key)
    backpack["sections"][name] = section
    backpack["updated_at"] = stamp
    path = backpack_path(base, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, backpack)
