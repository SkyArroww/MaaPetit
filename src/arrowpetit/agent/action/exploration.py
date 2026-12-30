from __future__ import annotations

from maa.custom_action import CustomAction

from arrowpetit.agent.daily.exploration import Exploration
from arrowpetit.agent.registration import agent_action


@agent_action("arrowpetit.exploration")
class ExplorationAction(CustomAction):
    def run(self, context, argv):
        del argv
        return Exploration(context).run_assist()
