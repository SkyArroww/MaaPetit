"""The user's ingredient groups for 自动做菜, shared with the desktop client and the LAN web page.

The file and its schema mirror ``arrowpetit-account/src/ingredient_groups.rs``:
``config/cuisine/ingredient_groups.json``, one list for every account. The clients edit it; the
agent only reads it. This module is a side service: it never touches the game.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from arrowpetit.agent.cuisine_record import cuisine_dir

SCHEMA_VERSION = 1


class IngredientGroupError(RuntimeError):
    """The groups could not be read safely."""


@dataclass(frozen=True)
class IngredientGroup:
    """``items``: material id → the most stars to use of it, None for the plan's own star range."""

    name: str
    items: Mapping[str, int | None]


def groups_path(root: Path | None = None) -> Path:
    return cuisine_dir(root) / "ingredient_groups.json"


def _items(raw: Any) -> dict[str, int | None]:
    items: dict[str, int | None] = {}
    for item in raw if isinstance(raw, list) else [None]:
        material = item.get("id") if isinstance(item, dict) else None
        stars = item.get("max_stars") if isinstance(item, dict) else None
        if not isinstance(material, str) or not (
                stars is None or (isinstance(stars, int) and not isinstance(stars, bool) and 1 <= stars <= 3)):
            raise IngredientGroupError("食材组文件格式无效。")
        items[material] = stars
    return items


def read_ingredient_groups(root: Path | None = None) -> dict[str, IngredientGroup]:
    """Every stored group by id; empty when none was ever saved. A file that does not read is an
    error as a whole: a group left out would look deleted, and its slots would be cooked with
    something else."""
    path = groups_path(root)
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise IngredientGroupError("食材组文件无法读取。") from error
    groups = value.get("groups") if isinstance(value, dict) and value.get("schema_version") == SCHEMA_VERSION else None
    if not isinstance(groups, list):
        raise IngredientGroupError("食材组文件格式无效。")
    found: dict[str, IngredientGroup] = {}
    for group in groups:
        if not (isinstance(group, dict) and isinstance(group.get("id"), str) and isinstance(group.get("name"), str)):
            raise IngredientGroupError("食材组文件格式无效。")
        found[group["id"]] = IngredientGroup(group["name"], _items(group.get("items")))
    return found
