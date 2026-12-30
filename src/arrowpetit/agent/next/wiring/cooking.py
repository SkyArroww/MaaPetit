"""Shared assembly of the cooking components over one L1 adapter.

The task modules (``cooking_inventory_scan``, ``cooking_recipe_scan``, ``cooking_auto_cook``,
``cooking_value_cook``) call these per callback. Every component built for one callback shares
the adapter passed in, so an input sent through any of them makes the others' observations stale.
The read-only pictures come from ``l2.cooking_resources``, loaded once per process and shared by
every callback; what changes during a run is built anew for each.
"""

from __future__ import annotations

from pathlib import Path

from arrowpetit.agent.next.l1 import BasicOps
from arrowpetit.agent.next.l2 import CookingInventoryVision, CookingStoveVision
from arrowpetit.agent.next.l2.cooking_catalog import CookingCatalogVision, DishAtlas
from arrowpetit.agent.next.l2.cooking_free import FreeCookingVision
from arrowpetit.agent.next.l2.cooking_inventory import SLOT_LIST
from arrowpetit.agent.next.l2.cooking_picker import IngredientPicker
from arrowpetit.agent.next.l2.cooking_resources import INGREDIENT_ATLAS, ingredient_pictures
from arrowpetit.agent.next.l3 import CookingMacros, FreeCookMacros, RecipeCatalogMacros, SlotMacros, StoveMacros

ATLAS = INGREDIENT_ATLAS


def inventory_vision(ops: BasicOps, atlas_path: Path = ATLAS) -> CookingInventoryVision:
    return CookingInventoryVision(ops, ingredient_pictures(atlas_path))


def inventory_macros(ops: BasicOps, atlas_path: Path = ATLAS) -> CookingMacros:
    """The free-cooking ingredient list (inventory scan)."""
    return CookingMacros(inventory_vision(ops, atlas_path))


def catalog_macros(ops: BasicOps, atlas_path: Path = ATLAS) -> RecipeCatalogMacros:
    """The recipe list, with the free-cooking list beside it (recipe scan, auto cook)."""
    return RecipeCatalogMacros(CookingCatalogVision(ops, DishAtlas.load()), inventory_vision(ops, atlas_path))


class Kitchen:
    """What auto cook works with, over one adapter. The cooking screen is built at once; the
    recipe list, the slot picker (with the ingredient pictures) and free cooking are built the
    first time they are needed, so cooking the selected dish loads none of them. One stove
    vision serves the cooking screen, the slot macros and free cooking; one dish atlas the recipe
    list and free cooking (which tells a dish by its picture on 获得物品). The slot lists are read
    with a list vision of their own: they reach lower than free cooking's list (``SLOT_LIST``)."""

    def __init__(self, ops: BasicOps, atlas_path: Path = ATLAS):
        self._ops = ops
        self._atlas_path = atlas_path
        self._vision = CookingStoveVision(ops)
        self._inventory: CookingInventoryVision | None = None
        self._catalog: RecipeCatalogMacros | None = None
        self._free: FreeCookMacros | None = None
        self._dishes: list[DishAtlas | None] = []  # empty until loaded; None when it cannot be read
        self.stove = StoveMacros(self._vision, slots=self._slot_macros)

    def _inventory_vision(self) -> CookingInventoryVision:
        if self._inventory is None:
            self._inventory = inventory_vision(self._ops, self._atlas_path)
        return self._inventory

    def _dish_atlas(self) -> DishAtlas | None:
        if not self._dishes:
            self._dishes.append(DishAtlas.load())
        return self._dishes[0]

    def _slot_macros(self) -> SlotMacros | None:
        # A picker needs the ingredient pictures; without them chosen ingredients are refused.
        if not self._atlas_path.exists():
            return None
        lists = inventory_vision(self._ops, self._atlas_path)
        lists.layout = SLOT_LIST
        return SlotMacros(self._vision, IngredientPicker(self._ops, lists, ingredient_pictures(self._atlas_path)))

    @property
    def catalog(self) -> RecipeCatalogMacros:
        if self._catalog is None:
            self._catalog = RecipeCatalogMacros(CookingCatalogVision(self._ops, self._dish_atlas()),
                                                self._inventory_vision())
        return self._catalog

    @property
    def free(self) -> FreeCookMacros:
        if self._free is None:
            lists = self._inventory_vision()
            picker = (IngredientPicker(self._ops, lists, ingredient_pictures(self._atlas_path))
                      if self._atlas_path.exists() else None)
            self._free = FreeCookMacros(FreeCookingVision(self._ops, lists, self._vision, picker, self._dish_atlas()))
        return self._free


def kitchen(ops: BasicOps, atlas_path: Path = ATLAS) -> Kitchen:
    return Kitchen(ops, atlas_path)
