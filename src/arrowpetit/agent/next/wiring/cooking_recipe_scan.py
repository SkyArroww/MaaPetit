"""Registers ``arrowpetit.next.cooking_recipe_scan``."""

from __future__ import annotations

from maa.custom_action import CustomAction

from arrowpetit.agent.next.l1 import runtime_adapter
from arrowpetit.agent.next.l4.cooking_recipe_scan import recipe_scan_task
from arrowpetit.agent.registration import agent_action

from . import cooking


def assemble(context):
    return cooking.catalog_macros(runtime_adapter.runtime_ops(context))


@agent_action("arrowpetit.next.cooking_recipe_scan")
class CookingRecipeScanAction(CustomAction):
    def run(self, context, argv):
        return recipe_scan_task(assemble(context))
