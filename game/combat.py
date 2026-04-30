from typing import Dict, Any
import random
from game.dice import roll_d20


def start_combat(
    game_state: Dict[str, Any],
    enemy_name: str = "Shadow Beast",
    enemy_hp: int = 30,
    enemy_attack: int = 8,
) -> Dict[str, Any]:
    """Initialize combat state in game_state."""
    combat_state = {
        "active": True,
        "enemy_name": enemy_name,
        "enemy_hp": enemy_hp,
        "enemy_max_hp": enemy_hp,
        "enemy_attack": enemy_attack,
        "player_defending": False,
    }
    game_state["combat"] = combat_state
    game_state["last_combat_roll"] = None
    return combat_state


def resolve_combat_turn(game_state: Dict[str, Any], action: str) -> Dict[str, Any]:
    """Resolve one deterministic combat turn and return structured result."""
    player = game_state.get("player")
    combat_state = game_state.get("combat", {})
    if not player or not combat_state.get("active"):
        return {
            "player_damage": 0,
            "enemy_damage": 0,
            "enemy_hp": combat_state.get("enemy_hp", 0),
            "player_hp": player.health if player else 0,
            "combat_ended": True,
            "result": "invalid",
            "text": "No active combat.",
            "roll_value": None,
            "roll_action": "",
            "roll_outcome": "",
        }

    enemy_hp = int(combat_state.get("enemy_hp", 0))
    enemy_attack = int(combat_state.get("enemy_attack", 8))
    player_damage = 0
    enemy_damage = 0
    text_parts = []
    action = (action or "").strip().lower()
    roll_value = None
    roll_action = action
    roll_outcome = ""
    defend_factor = 1.0

    if action == "attack":
        roll_value = roll_d20()
        text_parts.append(f"Attack roll: {roll_value}.")
        if 1 <= roll_value <= 5:
            roll_outcome = "miss"
            text_parts.append(f"You miss the {combat_state['enemy_name']}.")
        elif 6 <= roll_value <= 15:
            roll_outcome = "normal_hit"
            player_damage = random.randint(6, 10)
            enemy_hp = max(0, enemy_hp - player_damage)
            text_parts.append(
                f"You land a solid hit on the {combat_state['enemy_name']} for {player_damage} damage."
            )
        elif 16 <= roll_value <= 19:
            roll_outcome = "strong_hit"
            player_damage = random.randint(10, 14)
            enemy_hp = max(0, enemy_hp - player_damage)
            text_parts.append(
                f"You strike hard and deal {player_damage} damage to the {combat_state['enemy_name']}."
            )
        else:
            roll_outcome = "critical_hit"
            player_damage = random.randint(14, 18)
            enemy_hp = max(0, enemy_hp - player_damage)
            text_parts.append(
                f"Critical hit! You devastate the {combat_state['enemy_name']} for {player_damage} damage."
            )
        combat_state["player_defending"] = False
    elif action == "defend":
        roll_value = roll_d20()
        text_parts.append(f"Defend roll: {roll_value}.")
        if 1 <= roll_value <= 5:
            roll_outcome = "weak_defense"
            defend_factor = 0.9
            text_parts.append("Your guard is shaky. You brace for impact.")
        elif 6 <= roll_value <= 15:
            roll_outcome = "normal_defense"
            defend_factor = 0.6
            text_parts.append("You hold a steady guard and reduce incoming damage.")
        else:
            roll_outcome = "strong_defense"
            defend_factor = 0.3
            text_parts.append("Perfect defense stance! You absorb most of the blow.")
        combat_state["player_defending"] = True
    elif action == "flee":
        roll_value = roll_d20()
        text_parts.append(f"Flee roll: {roll_value}.")
        if 1 <= roll_value <= 9:
            roll_outcome = "flee_fail"
            text_parts.append("You try to flee, but the enemy cuts off your escape.")
            combat_state["player_defending"] = False
        elif 10 <= roll_value <= 17:
            roll_outcome = "flee_success"
            combat_state["active"] = False
            text_parts.append("You successfully flee from combat.")
            return {
                "player_damage": 0,
                "enemy_damage": 0,
                "enemy_hp": enemy_hp,
                "player_hp": player.health,
                "combat_ended": True,
                "result": "fled",
                "text": " ".join(text_parts),
                "roll_value": roll_value,
                "roll_action": roll_action,
                "roll_outcome": roll_outcome,
            }
        else:
            roll_outcome = "flee_clean_escape"
            combat_state["active"] = False
            text_parts.append("Clean escape! You disappear into the shadows unscathed.")
            return {
                "player_damage": 0,
                "enemy_damage": 0,
                "enemy_hp": enemy_hp,
                "player_hp": player.health,
                "combat_ended": True,
                "result": "fled",
                "text": " ".join(text_parts),
                "roll_value": roll_value,
                "roll_action": roll_action,
                "roll_outcome": roll_outcome,
            }
    else:
        text_parts.append("Invalid combat action. Use attack, defend, or flee.")
        return {
            "player_damage": 0,
            "enemy_damage": 0,
            "enemy_hp": enemy_hp,
            "player_hp": player.health,
            "combat_ended": False,
            "result": "invalid",
            "text": " ".join(text_parts),
            "roll_value": None,
            "roll_action": roll_action,
            "roll_outcome": "",
        }

    if enemy_hp <= 0:
        combat_state["enemy_hp"] = 0
        combat_state["active"] = False
        text_parts.append(f"The {combat_state['enemy_name']} collapses. You win the battle.")
        return {
            "player_damage": player_damage,
            "enemy_damage": 0,
            "enemy_hp": 0,
            "player_hp": player.health,
            "combat_ended": True,
            "result": "victory",
            "text": " ".join(text_parts),
            "roll_value": roll_value,
            "roll_action": roll_action,
            "roll_outcome": roll_outcome,
        }

    enemy_roll = roll_d20()
    text_parts.append(f"Enemy roll: {enemy_roll}.")
    enemy_hit = enemy_roll >= 6
    if enemy_hit:
        incoming = random.randint(max(3, enemy_attack - 3), enemy_attack + 2)
        if combat_state.get("player_defending"):
            incoming = max(1, int(round(incoming * defend_factor)))
            text_parts.append("Your defense reduces the incoming blow.")
        enemy_damage = incoming
        player.health = max(0, player.health - enemy_damage)
        text_parts.append(
            f"The {combat_state['enemy_name']} strikes back for {enemy_damage} damage."
        )
    else:
        text_parts.append(f"The {combat_state['enemy_name']} misses you.")

    combat_state["enemy_hp"] = enemy_hp
    combat_state["player_defending"] = False

    if player.health <= 0:
        combat_state["active"] = False
        text_parts.append("You are overwhelmed and fall in battle.")
        return {
            "player_damage": player_damage,
            "enemy_damage": enemy_damage,
            "enemy_hp": enemy_hp,
            "player_hp": player.health,
            "combat_ended": True,
            "result": "defeat",
            "text": " ".join(text_parts),
            "roll_value": roll_value,
            "roll_action": roll_action,
            "roll_outcome": roll_outcome,
        }

    return {
        "player_damage": player_damage,
        "enemy_damage": enemy_damage,
        "enemy_hp": enemy_hp,
        "player_hp": player.health,
        "combat_ended": False,
        "result": "ongoing",
        "text": " ".join(text_parts),
        "roll_value": roll_value,
        "roll_action": roll_action,
        "roll_outcome": roll_outcome,
    }
