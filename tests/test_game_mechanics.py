from game.combat import resolve_combat_turn, start_combat
from game.dice import roll_check
from game.dungeon import Dungeon
from game.items import Item, use_item
from game.player import Player


def test_player_levels_up_and_restores_health():
    player = Player("Hero")

    leveled = player.gain_exp(100)

    assert leveled is True
    assert player.level == 2
    assert player.exp == 0
    assert player.max_health == 110
    assert player.health == 110


def test_dungeon_spawn_is_walkable():
    dungeon = Dungeon(10, 10)

    spawn = dungeon.find_spawn_position()

    assert dungeon.is_walkable(spawn[0], spawn[1])


def test_dungeon_fog_marks_player_and_visited_tiles():
    dungeon = Dungeon(10, 10)
    spawn = dungeon.find_spawn_position()

    rendered = dungeon.display_fog(visited_tiles={(spawn[0], spawn[1])}, player_pos=spawn)

    assert "@" in rendered


def test_healing_item_increases_player_health():
    player = Player("Hero")
    player.health = 40
    potion = Item("Potion", "heal")

    use_item(player, potion)

    assert player.health == 60


def test_roll_check_includes_bonus(monkeypatch):
    monkeypatch.setattr("game.dice.roll_d20", lambda: 12)

    result = roll_check(bonus=3)

    assert result["raw"] == 12
    assert result["bonus"] == 3
    assert result["total"] == 15
    assert result["critical"] is False
    assert result["fumble"] is False


def test_start_combat_initializes_enemy_state():
    game_state = {}

    combat = start_combat(game_state, enemy_name="Skeleton", enemy_hp=20, enemy_attack=6)

    assert combat["active"] is True
    assert combat["enemy_name"] == "Skeleton"
    assert combat["enemy_hp"] == 20
    assert game_state["combat"] == combat


def test_attack_victory_ends_combat(monkeypatch):
    player = Player("Hero")
    game_state = {"player": player}
    start_combat(game_state, enemy_name="Skeleton", enemy_hp=10, enemy_attack=6)
    monkeypatch.setattr("game.combat.roll_d20", lambda: 20)
    monkeypatch.setattr("game.combat.random.randint", lambda _low, _high: 15)

    result = resolve_combat_turn(game_state, "attack")

    assert result["result"] == "victory"
    assert result["combat_ended"] is True
    assert game_state["combat"]["active"] is False
    assert game_state["combat"]["enemy_hp"] == 0
