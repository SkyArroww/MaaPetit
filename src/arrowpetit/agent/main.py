import io
import os
from pathlib import Path
import sys

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if isinstance(sys.stderr, io.TextIOWrapper):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from arrowpetit.agent.runtime_paths import data_directory
from arrowpetit.paths import app_root

project_dir = app_root()
data_dir = data_directory(project_dir)

if not os.environ.get("MAAFW_BINARY_PATH"):
    for maafw_dir in (project_dir / "maafw", Path.cwd() / "maafw"):
        if maafw_dir.is_dir():
            os.environ["MAAFW_BINARY_PATH"] = str(maafw_dir)
            break

from maa.agent.agent_server import AgentServer
from maa.tasker import Tasker

from arrowpetit.agent.log_rotation import configure_agent_log_rotation

import arrowpetit.agent.action.auto_recovery
import arrowpetit.agent.action.bazaar_bridge_fishing
import arrowpetit.agent.action.beachcombing
import arrowpetit.agent.action.claim_tasks
import arrowpetit.agent.action.close_game
import arrowpetit.agent.action.coastal_fishing
import arrowpetit.agent.action.coastal_route_test
import arrowpetit.agent.action.custom_movement
import arrowpetit.agent.action.daily_config
import arrowpetit.agent.action.daily_tasks
import arrowpetit.agent.action.exploration
import arrowpetit.agent.action.flower_placement
import arrowpetit.agent.action.game_key
import arrowpetit.agent.action.glenn_food
import arrowpetit.agent.action.glenn_sell
import arrowpetit.agent.action.inland_lake_fishing
import arrowpetit.agent.action.pond_route
import arrowpetit.agent.action.island_map
import arrowpetit.agent.action.map_player_locate
import arrowpetit.agent.action.minimap_goto
import arrowpetit.agent.action.motion_calibrate_action
import arrowpetit.agent.action.music_play
import arrowpetit.agent.action.npc_chat
import arrowpetit.agent.action.open_meteors
import arrowpetit.agent.action.recipe_explore
import arrowpetit.agent.action.recipe_hint
import arrowpetit.agent.action.shop_bulk_buy
import arrowpetit.agent.action.shop_item_scan
import arrowpetit.agent.action.star_visit
import arrowpetit.agent.action.start_game
import arrowpetit.agent.action.tree_chopping
import arrowpetit.agent.action.tree_chopping_pickup
import arrowpetit.agent.next.wiring.album_scan  # refactored edition (arrowpetit.agent.next)
import arrowpetit.agent.next.wiring.bag_scan  # refactored edition (arrowpetit.agent.next)
import arrowpetit.agent.next.wiring.cooking_inventory_scan  # refactored edition (arrowpetit.agent.next)
import arrowpetit.agent.next.wiring.cooking_recipe_scan  # refactored edition (arrowpetit.agent.next)
import arrowpetit.agent.next.wiring.cooking_auto_cook  # refactored edition (arrowpetit.agent.next)
import arrowpetit.agent.next.wiring.cooking_value_cook  # refactored edition (arrowpetit.agent.next)
import arrowpetit.agent.recognition.ui_template


def main():
    agent_log_dir = data_dir / "debug" / "agent"
    agent_log_dir.mkdir(parents=True, exist_ok=True)
    Tasker.set_log_dir(str(agent_log_dir))
    configure_agent_log_rotation(agent_log_dir, Tasker.set_log_dir)
    if len(sys.argv) < 2:
        print("Usage: python main.py <socket_id>")
        print("socket_id is provided by AgentIdentifier.")
        sys.exit(1)
    socket_id = sys.argv[-1]
    if not AgentServer.start_up(socket_id):
        raise RuntimeError("AgentServer failed to start")
    if os.environ.get("ARROWPETIT_NOTIFY_READY") == "1":
        print("ARROWPETIT_AGENT_READY", flush=True)
    AgentServer.join()
    AgentServer.shut_down()


if __name__ == "__main__":
    main()
