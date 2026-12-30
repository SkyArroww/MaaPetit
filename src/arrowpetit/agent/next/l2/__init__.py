"""L2 combinations: detections within one observation and closed-loop actions.

``Observation`` is re-exported as the opaque handle L3 passes back to L2 detections.
"""

from arrowpetit.agent.next.l1 import Observation

from .album import (
    ALBUM_SECTIONS,
    GROUPED_PACES,
    PLAIN_PACES,
    AlbumSection,
    AlbumStrip,
    AlbumTab,
    AlbumTitle,
    AlbumVision,
    album_items,
)
from .backpack import BAG_TABS, BagTab, BagVision
from .bag_grid import BagList, BagRow, same_place
from .bag_names import BagNames, Place
from .cooking_catalog import CATALOG_TABS, PENDING, CatalogCard, CatalogPage, CookingCatalogVision
from .cooking_inventory import (
    Cell,
    CookingInventoryVision,
    DetectionFailed,
    PageCells,
    RankMatcher,
    StaleBudget,
    TrayNotEmpty,
)
from .cooking_free import FreeCookingVision, ResultPage, TraySlot
from .cooking_picker import IngredientPicker
from .cooking_resources import (
    IngredientPictures,
    LivingItems,
    bag_goods,
    dish_icons,
    ingredient_pictures,
    living_items,
)
from .cooking_stove import Batch, CookingStoveVision, Quantity
from .item_matching import ItemMatcher, Look, Match
from .item_pictures import (
    ItemPicture,
    album_picture,
    cell_picture,
    load_pictures,
    newest,
    pictures_for,
    save_pictures,
)
from .seen_cells import SeenCells

__all__ = [
    "ALBUM_SECTIONS", "BAG_TABS", "CATALOG_TABS", "GROUPED_PACES", "PENDING", "PLAIN_PACES", "AlbumSection",
    "AlbumStrip", "AlbumTab", "AlbumTitle", "AlbumVision", "BagList", "BagNames", "BagRow", "BagTab", "BagVision",
    "Batch", "CatalogCard", "CatalogPage", "Cell", "CookingCatalogVision", "CookingInventoryVision",
    "CookingStoveVision", "DetectionFailed", "FreeCookingVision", "IngredientPicker", "IngredientPictures",
    "ItemMatcher", "ItemPicture", "LivingItems", "Look", "Match", "Observation", "PageCells", "Place", "Quantity",
    "RankMatcher", "ResultPage", "SeenCells", "StaleBudget", "TrayNotEmpty", "TraySlot", "album_items",
    "album_picture", "bag_goods", "cell_picture", "dish_icons", "ingredient_pictures", "living_items",
    "load_pictures", "newest", "pictures_for", "same_place", "save_pictures",
]
