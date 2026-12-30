"""Task adapter for the shared Star Code visit workflow."""
from maa.custom_action import CustomAction

from arrowpetit.agent.client_config import parse_custom_param
from arrowpetit.agent.daily.runtime import Runtime
from arrowpetit.agent.registration import agent_action
from arrowpetit.agent.star_visit import visit_by_star_code


@agent_action("arrowpetit.star_visit")
class StarVisit(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param)
        return visit_by_star_code(Runtime(context, allow_background=False), params.get("star_code", ""))
