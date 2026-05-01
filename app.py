import uuid
from base64 import b64encode
from pathlib import Path
import streamlit as st
from game.dungeon import Dungeon
from game.player import Player
from helper import (
    generate_world,
    get_game_state,
    build_knowledge_base,
    run_action,
    update_game_status,
    ensure_dungeon_runtime_state,
)

st.set_page_config(
    page_title="AI Dungeon Adventure",
    page_icon="⚔️",
    layout="wide",
)


def apply_background_image(image_path: Path) -> None:
    if not image_path.exists():
        return

    encoded = b64encode(image_path.read_bytes()).decode("utf-8")
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpeg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        .stApp::before {{
            content: "";
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: rgba(0, 0, 0, 0.5);
            pointer-events: none;
            z-index: 0;
        }}
        .stApp > * {{
            position: relative;
            z-index: 1;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_background_image(Path(__file__).resolve().parent / "dungeon.jpg")

# ---------------------------------------------------------------------------
# World Setup Screen
# ---------------------------------------------------------------------------
if "world_generated" not in st.session_state:
    st.title("⚔️ AI Dungeon Adventure")
    st.caption("LLM-powered dungeon storytelling, exploration, and combat.")

    with st.container(border=True):
        st.subheader("Begin a New Adventure")
        st.write(
            "Choose a theme and generate a complete session with world lore, "
            "a hero setup, an opening scene, and a starting quest."
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Dynamic world**")
            st.caption("Procedural setup with AI-generated context.")
        with c2:
            st.markdown("**Dungeon gameplay**")
            st.caption("Explore, fight, and track your progress live.")
        with c3:
            st.markdown("**Session memory**")
            st.caption("Context is preserved with retrieval-augmented recall.")

        theme = st.text_input(
            "World theme (optional)",
            placeholder="e.g. cursed catacombs, arcane vault, steampunk ruins, frozen crypt...",
        )

        col_btn, col_hint = st.columns([1, 2])
        with col_btn:
            generate_clicked = st.button(
                "Generate World & Start", type="primary", use_container_width=True
            )
        with col_hint:
            st.info(
                "Tip: leave the theme blank for a classic dungeon-fantasy start."
            )

    if generate_clicked:
        with st.spinner("Generating your world... this may take a moment."):
            world_data = generate_world(theme)
            session_id = str(uuid.uuid4()).replace("-", "")[:16]
            game_state = get_game_state(
                world_data=world_data,
                inventory={
                    "cloth pants": 1,
                    "cloth shirt": 1,
                    "leather bound journal": 1,
                    "gold": 5,
                },
            )
            game_state["dungeon"] = Dungeon(10, 10)
            game_state["player"] = Player("Hero")
            build_knowledge_base(session_id, world_data)
            intro = run_action("start game", [], game_state, session_id=session_id)

        st.session_state.world_generated = True
        st.session_state.session_id = session_id
        st.session_state.game_state = game_state
        st.session_state.history = [{"role": "assistant", "content": intro}]
        st.session_state.inventory_logs = []
        st.rerun()

    st.stop()

# ---------------------------------------------------------------------------
# Main Game UI
# ---------------------------------------------------------------------------
st.title("⚔️ AI Dungeon Adventure")

session_id: str = st.session_state.session_id
game_state: dict = st.session_state.game_state
ensure_dungeon_runtime_state(game_state)
is_dead = bool(game_state.get("is_dead"))
combat_state = game_state.get("combat", {})
combat_active = bool(combat_state.get("active"))
queued_input = st.session_state.pop("queued_input", None)

col_chat, col_status = st.columns([3, 1])

with col_chat:
    # Quick-command buttons
    st.caption("Quick commands:")
    btn_cols = st.columns(2)
    example_commands = ["look around", "continue the story"]
    selected_example = None
    for i, cmd in enumerate(example_commands):
        if btn_cols[i].button(cmd, key=f"example_{i}"):
            selected_example = cmd

    st.divider()

    # Chat history
    chat_container = st.container(height=520)
    with chat_container:
        if not st.session_state.history:
            world_name = game_state.get("name", "your world")
            st.info(f"Your world **{world_name}** is ready. Type **'start game'** to begin your adventure.")
        for msg in st.session_state.history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    combat_action = None
    if combat_active:
        st.caption("Combat actions:")
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Attack", type="primary", use_container_width=True):
                combat_action = "attack"
        with c2:
            if st.button("Defend", use_container_width=True):
                combat_action = "defend"
        with c3:
            if st.button("Flee", use_container_width=True):
                combat_action = "flee"

    # Chat input
    user_input = (
        combat_action
        or st.chat_input("What do you want to do?", disabled=is_dead)
        or selected_example
        or queued_input
    )

    if is_dead:
        st.error("You have died. Start a new world to continue.")

    if user_input:
        spinner_text = "Rolling d20..." if combat_action else "The story unfolds..."
        with st.spinner(spinner_text):
            output = run_action(
                user_input,
                st.session_state.history,
                st.session_state.game_state,
                session_id=session_id,
            )

        latest_logs = st.session_state.game_state.get("last_inventory_changes", [])
        if latest_logs:
            existing = st.session_state.get("inventory_logs", [])
            st.session_state.inventory_logs = (existing + latest_logs)[-10:]

        st.session_state.history.append({"role": "user", "content": user_input})
        st.session_state.history.append({"role": "assistant", "content": output})
        st.rerun()

with col_status:
    status_text, quest_text = update_game_status(st.session_state.game_state)
    dungeon = st.session_state.game_state.get("dungeon")
    player_pos = st.session_state.game_state.get("player_pos")
    raw_visited = st.session_state.game_state.get("visited_tiles", [])
    visited_tiles = {
        (tile[0], tile[1])
        for tile in raw_visited
        if isinstance(tile, list) and len(tile) == 2
    }

    if dungeon:
        with st.container(border=True):
            st.subheader("Dungeon Map")
            map_text = dungeon.display_fog(visited_tiles=visited_tiles, player_pos=player_pos)
            st.code(map_text, language="text")
            st.caption("Legend: @ You, . Explored path, █ Explored wall, # Unknown")

            movement_disabled = is_dead or combat_active
            top_col = st.columns([1, 1, 1])
            mid_col = st.columns([1, 1, 1])
            with top_col[1]:
                if st.button("N", use_container_width=True, disabled=movement_disabled):
                    st.session_state.queued_input = "move north"
                    st.rerun()
            with mid_col[0]:
                if st.button("W", use_container_width=True, disabled=movement_disabled):
                    st.session_state.queued_input = "move west"
                    st.rerun()
            with mid_col[1]:
                if st.button("S", use_container_width=True, disabled=movement_disabled):
                    st.session_state.queued_input = "move south"
                    st.rerun()
            with mid_col[2]:
                if st.button("E", use_container_width=True, disabled=movement_disabled):
                    st.session_state.queued_input = "move east"
                    st.rerun()

    with st.container(border=True):
        st.subheader("Character Status")
        try:
            player = st.session_state.game_state.get("player")
            current_health = player.health if player else 100
            max_health = player.max_health if player else 100
            exp_text = status_text.split("\n")[1].split(": ", 1)[1]

            # Option B: health bar with 5-HP blocks
            blocks_total = max(1, max_health // 5)
            filled = (
                int(round((current_health / max_health) * blocks_total))
                if max_health > 0
                else 0
            )
            filled = max(0, min(blocks_total, filled))
            health_bar = "█" * filled + "░" * (blocks_total - filled)

            st.metric("Health", f"{current_health}/{max_health}")
            st.caption(health_bar)
            st.metric("Experience", exp_text)
        except Exception:
            st.text(status_text)

    with st.container(border=True):
        st.subheader("Current Quest")
        st.text(quest_text)

    if combat_active:
        with st.container(border=True):
            st.subheader("Combat")
            enemy_name = combat_state.get("enemy_name", "Enemy")
            enemy_hp = combat_state.get("enemy_hp", 0)
            enemy_max_hp = combat_state.get("enemy_max_hp", max(1, enemy_hp))
            st.metric("Enemy", enemy_name)
            st.metric("Enemy HP", f"{enemy_hp}/{enemy_max_hp}")
            enemy_blocks_total = max(1, enemy_max_hp // 5)
            enemy_filled = (
                int(round((enemy_hp / enemy_max_hp) * enemy_blocks_total))
                if enemy_max_hp > 0
                else 0
            )
            enemy_filled = max(0, min(enemy_blocks_total, enemy_filled))
            enemy_bar = "█" * enemy_filled + "░" * (enemy_blocks_total - enemy_filled)
            st.caption(enemy_bar)

            last_roll = st.session_state.game_state.get("last_combat_roll")
            if isinstance(last_roll, dict) and last_roll.get("value") is not None:
                with st.container(border=True):
                    st.markdown("**Last Dice Roll**")
                    st.metric("d20", str(last_roll.get("value")))
                    st.caption(
                        f"Action: {str(last_roll.get('action', '')).title()} | "
                        f"Outcome: {str(last_roll.get('outcome', '')).replace('_', ' ').title()}"
                    )

    with st.container(border=True):
        st.subheader("Inventory")
        inventory = st.session_state.game_state.get("inventory", {})
        if inventory:
            st.dataframe(
                {"Item": list(inventory.keys()), "Quantity": list(inventory.values())},
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No items.")

    st.divider()

    col_clear, col_new, col_restart = st.columns(3)
    with col_clear:
        if st.button("Clear Chat", type="secondary", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    with col_new:
        if st.button("New World", type="secondary", use_container_width=True):
            for key in [
                "world_generated",
                "session_id",
                "game_state",
                "history",
                "inventory_logs",
            ]:
                st.session_state.pop(key, None)
            st.rerun()
    with col_restart:
        if is_dead and st.button("Restart", type="primary", use_container_width=True):
            for key in [
                "world_generated",
                "session_id",
                "game_state",
                "history",
                "inventory_logs",
            ]:
                st.session_state.pop(key, None)
            st.rerun()
