"""Registers ``arrowpetit.next.bag_scan``."""

from __future__ import annotations

from maa.custom_action import CustomAction

from arrowpetit.agent.client_config import parse_custom_param
from arrowpetit.agent.next.l1 import runtime_adapter
from arrowpetit.agent.next.l2.backpack import BagVision
from arrowpetit.agent.next.l2.cooking_resources import bag_goods, living_items
from arrowpetit.agent.next.l3.backpack import BagMacros
from arrowpetit.agent.next.l4.bag_scan import bag_scan_task
from arrowpetit.agent.registration import agent_action


def assemble(context) -> BagMacros:
    return BagMacros(BagVision(runtime_adapter.runtime_ops(context)), {**bag_goods(), **living_items()})


@agent_action("arrowpetit.next.bag_scan")
class BagScanAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param, "背包扫描参数")
        return bag_scan_task(assemble(context), params)
