from game.dungeon import Dungeon
from game.player import Player
from game.npc import NPC
from game.combat import combat, adjust_difficulty
from game.items import Item, use_item
from assets.ascii_art import display_dungeon
from helper import get_game_state

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Initialize game state — run `streamlit run app.py` to start the UI."""
    logger.info("Starting main function")
    game_state = get_game_state(
        inventory={
            "cloth pants": 1,
            "cloth shirt": 1,
            "goggles": 1,
            "leather bound journal": 1,
            "gold": 5,
        }
    )
    dungeon = Dungeon(10, 10)
    player = Player("Hero")
    game_state["dungeon"] = dungeon
    game_state["player"] = player
    return game_state


if __name__ == "__main__":
    print("Run 'streamlit run app.py' to start the game.")
