from __future__ import annotations

from maa.custom_action import CustomAction

from arrowpetit.agent.client_config import parse_custom_param
from arrowpetit.agent.message_log import write_message
from arrowpetit.agent.registration import agent_action


@agent_action("LogMessageAction")
class LogMessageAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param)
        msg = str(params.get("message") or "ArrowPetit ready")
        write_message(msg, msg)
        return CustomAction.RunResult(success=True)


@agent_action("arrowpetit.feature_settings")
class FeatureSettingsAction(CustomAction):
    """Settings carrier node (e.g., ArrowPetit_FocusLost) read by task_control."""

    def run(self, context, argv):
        del context, argv
        return CustomAction.RunResult(success=True)
