# AI Dungeon Master System - Project Report

## How to Run

### Environment Requirements

- Python 3.10-3.12 is recommended for best compatibility with the Torch and Transformers dependencies.
- A Hugging Face account/token is required for model inference and embeddings.
- Secrets must be stored in `.env` or Streamlit secrets and should not be committed.
- ChromaDB stores local session memory in `chroma_db/`, which is ignored by Git.

1. Install the project dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create a `.env` file in the project root with:
   ```bash
   HUGGINGFACE_API_KEY=your_huggingface_api_key
   HUGGINGFACE_INFERENCE_KEY=your_huggingface_inference_key
   ```
3. Start the Streamlit application:
   ```bash
   streamlit run app.py
   ```

The main playable interface is `app.py`. The `main.py` file provides a lightweight state-initialization entry point, but the full UI should be launched through Streamlit.

### Verification

The project includes deterministic unit tests for the non-LLM game mechanics:

```bash
pytest
```

The following syntax check was used during development:

```bash
python -m py_compile main.py app.py helper.py game/*.py assets/ascii_art.py
```

Manual app verification should cover world generation, movement, combat, inventory/status updates, quest progression, and RAG memory updates after valid Hugging Face keys are configured.

## 1) Scenario Coverage (Base System Functionality)

This project implements an AI-powered dungeon adventure system that runs as a Streamlit application and handles end-to-end gameplay scenarios.

### Implemented Scenarios

1. **Start Session / World Bootstrap**
   - Player provides an optional theme.
   - System generates world context, character context, opening scene seed, and a starting quest.
   - Session state is initialized and first assistant message is auto-generated.
   - Example input: `cursed catacombs`.
   - Main implementation: `app.py` world setup screen, `helper.py` `generate_world()`, `get_game_state()`, `build_knowledge_base()`, and `run_action("start game", ...)`.

2. **Dungeon Exploration**
   - Player can move using chat commands (`north`, `move east`, etc.) and directional map controls.
   - Invalid movement (blocked/out-of-bounds) is handled deterministically in code.
   - Valid movement generates narrative outcomes and state updates.
   - Example input: `move north`.
   - Main implementation: `helper.py` `parse_movement_command()`, `ensure_dungeon_runtime_state()`, `resolve_dungeon_movement()`, and `game/dungeon.py`.

3. **Maintain Game State**
   - State tracks world, character, dungeon position, exploration progress, quest state, inventory, health, combat, XP/level, and death state.
   - UI status cards and chat are synchronized with state after every action.
   - Example state updates: health changes, inventory changes, completed quests, combat flags, visited tiles.
   - Main implementation: `helper.py` `get_game_state()`, `update_game_inventory()`, `update_player_health()`, and `update_game_status()`.

4. **Combat Resolution**
   - Combat starts from structured model intent (`start_combat`) during narrative/movement outcomes.
   - Turn-based actions: `Attack`, `Defend`, `Flee`.
   - d20 range-based bracket logic controls outcomes.
   - Combat roll metadata is displayed in UI (`Last Dice Roll` card).
   - Example input: `attack`.
   - Main implementation: `game/combat.py` `start_combat()` and `resolve_combat_turn()`, plus `game/dice.py` `roll_d20()`.

5. **Quest Tracking and Progression**
   - Current quest is generated with LLM JSON output.
   - Completion is evaluated by a strict JSON referee prompt.
   - Completed quest grants EXP and triggers next quest generation.
   - Example behavior: the system evaluates whether a player action and the story response satisfy the current quest objective.
   - Main implementation: `helper.py` `generate_next_quest_llm()`, `evaluate_quest_completion_llm()`, and `check_quest_completion()`.

6. **Inventory and Health State Updates**
   - Inventory updates are JSON-structured (`add/remove/set`) and validated.
   - Health updates are structured with fallback text parsing.
   - Death condition is enforced at HP <= 0.
   - Example structured update: `{"name": "rusted key", "op": "add", "qty": 1}`.
   - Main implementation: `helper.py` `GAME_DELTA_PROMPT`, `extract_structured_response()`, `validate_item_update()`, and `validate_health_update()`.

7. **Memory Recall Through Retrieval**
   - Session data is embedded and stored in ChromaDB.
   - Context retrieval is used to inform later turns.
   - Movement/combat summaries are persisted for continuity.
   - Example behavior: previous lore and recent story chunks are retrieved and inserted into later action prompts.
   - Main implementation: `helper.py` `embed_text()`, `build_knowledge_base()`, `retrieve_context()`, and `update_knowledge_base()`.

### Runtime Stability

The system is modular Python code and runs as a Streamlit app with deterministic guards around state updates, combat logic, and fallback handling where model output may be malformed.

---

## 2) Prompt Engineering and Model Parameters

Prompting is designed as scenario-specific contracts rather than one generic prompt.

### Prompt Strategy

- **Narrative system prompt**
  - Enforces short, second-person dungeon narration and avoids ambiguous chat artifacts.
  - Keeps writing style stable for gameplay readability.
  - Key instruction excerpt: "Write EXACTLY 3 sentences maximum", "Use only second person", and "Keep all narration grounded in dungeon exploration".

- **Structured delta prompt (`GAME_DELTA_PROMPT`)**
  - Forces JSON output for:
    - `story_text`
    - `item_updates`
    - `health_updates`
    - combat intent fields (`start_combat`, enemy fields)
  - This is used to safely convert LLM output into deterministic state transitions.
  - Required JSON fields: `story_text`, `item_updates`, `health_updates`, `start_combat`, `enemy_name`, `enemy_hp`, and `enemy_attack`.

- **Quest generation prompt**
  - JSON-only quest contract with constraints on reward and required fields.
  - Dungeon-oriented restrictions to prevent off-theme quest drift.
  - Key parameter choice: `temperature=0.8`, `max_tokens=320`.

- **Quest completion evaluation prompt**
  - Binary completion decision (`completed: true/false`) with brief reasoning.
  - Uses low creativity for consistency.
  - Key parameter choice: `temperature=0.1`, `max_tokens=140`.

- **World generation prompt**
  - JSON-only world schema with bounded keys.
  - Includes explicit dungeon-oriented constraints.
  - Key parameter choice: `temperature=0.9`, `max_tokens=800`.

### Model Parameter Choices and Rationale

- **World generation**
  - Higher creativity (`temperature=0.9`) for diverse world setup.
  - Larger output budget (`max_tokens=800`) for richer structured payload.

- **Quest generation**
  - Moderate creativity (`temperature=0.8`) to vary quests while keeping structure.
  - Medium token budget (`max_tokens=320`).

- **Quest evaluation**
  - Low creativity (`temperature=0.1`) for deterministic judgment.
  - Small output budget (`max_tokens=140`).

- **Narrative/action turns**
  - `max_tokens=520` for enough narrative plus structured updates.
  - Movement-specific LLM outcomes use a smaller budget (`max_tokens=380`) to reduce latency and maintain compact responses.

---

## 3) Tools Usage

The project demonstrates practical use of Python AI/data tools:

1. **LLM Inference**
   - Hugging Face `InferenceClient` for chat completions across world generation, narrative turns, quest generation, and quest evaluation.

2. **RAG Stack**
   - **ChromaDB** persistent vector store.
   - Embedding calls via HF inference feature extraction.
   - Retrieval function used per turn for memory-aware narrative context.

3. **Dice Roller Service**
   - Dedicated `game/dice.py` module (`roll_d20`, `roll_check`) reused in combat mechanics.
   - Supports transparent roll-driven outcomes and UI feedback.

4. **Streamlit UI Runtime**
   - Interactive map controls, combat controls, dice feedback card, status panels, and chat-based action loop.

5. **Prompt Safety Tooling**
   - Meta Llama Prompt Guard is supported for scoring player input for jailbreak and injection risk before normal narrative generation when `ENABLE_PROMPT_GUARD=true` and the configured Hugging Face account has access to the gated model.
   - Safe gameplay commands are allow-listed so basic game actions remain responsive.
   - If Prompt Guard access is unavailable, the app continues with a logged fallback instead of failing startup.

---

## 4) Planning and Reasoning Design

The system applies multi-step reasoning through orchestration rather than free-form model output:

1. **Action Routing**
   - Classifies input into branches (dead state, start flow, active combat, movement, normal narrative).

2. **State-First Determinism**
   - Movement validity and combat transitions are code-controlled.
   - LLM is used for narrative + structured intents, not core rule legality.

3. **Structured Parse and Validation**
   - JSON extraction and validation for inventory/health/combat intent.
   - Fallback behavior for malformed outputs.

4. **Progression Logic**
   - Post-response pipeline applies updates, checks death, evaluates quest completion, advances quest chain, and logs memory.

### Turn-Level Reasoning Flow

1. Receive player input from chat or UI controls.
2. Check terminal states such as death or active combat.
3. Route the command to combat, movement, start-game, dice preview, or normal narrative handling.
4. Retrieve relevant lore/story context from ChromaDB when available.
5. Ask the LLM for structured JSON output using role-based prompts and scenario-specific context.
6. Parse and validate JSON before mutating game state.
7. Apply inventory, health, combat, quest, and memory updates in deterministic Python code.
8. Return a concise player-facing response and refresh the Streamlit status panels.

This architecture improves coherence across long sessions and reduces hallucinated state mutations.

---

## 5) RAG Implementation

The project includes full retrieval-augmented context management:

```text
Generated world/session lore -> embed_text() -> ChromaDB collection
Player action -> retrieve_context() -> relevant lore inserted into prompt
Story/combat/movement result -> update_knowledge_base() -> future recall
```

- **Knowledge base creation**
  - Session-scoped world and early context are embedded and stored.

- **Turn-time retrieval**
  - Relevant chunks are fetched and injected into action prompts.

- **Incremental updates**
  - Narrative outputs and compact movement/combat summaries are added back to memory each turn.

- **Use case impact**
  - Enables continuity of lore, quest context, and prior outcomes across extended play.

This directly supports recall behavior and long-form consistency.

---

## 6) Additional Tools / Innovation

Several innovation-focused features were added beyond baseline text adventure flow:

1. **Interactive Dungeon Map + Directional Controls**
   - Right-panel map visualization with movement controls.
   - Player location and exploration progress reflected in UI.

2. **Fog-of-War Exploration**
   - Unknown tiles are hidden until reached.
   - Visited tiles are persisted in session state so the map reflects player progress.

3. **Animated Combat Dice Feedback**
   - Combat actions trigger visible rolling feedback (`Rolling d20...`).
   - A `Last Dice Roll` card displays roll value, action, and interpreted outcome bracket.
   - This increases transparency and player trust in combat outcomes.

4. **Structured State Mutation**
   - The LLM proposes inventory, health, and combat changes through JSON.
   - Python validation decides which proposed updates are safe to apply.

---

## 7) Code Quality and Modular Design

The implementation is organized into focused modules:

- `app.py`: Streamlit UI and interaction wiring.
- `helper.py`: orchestration layer (routing, prompting, parsing, updates, RAG integration).
- `game/dungeon.py`: dungeon map generation/representation and helper utilities.
- `game/combat.py`: combat state machine and action resolution.
- `game/dice.py`: reusable dice service.
- `game/player.py`, `game/items.py`, `game/npc.py`: domain objects/scaffolding.
- `tests/test_game_mechanics.py`: deterministic unit tests for player leveling, dungeon spawning/fog rendering, item healing, dice checks, and combat resolution.

### Maintainability Practices

- Structured output contracts for safe state updates.
- Separation of deterministic logic (movement/combat legality) from narrative generation.
- Centralized run loop (`run_action`) with explicit branch ordering.
- Environment-based secret management (`.env` usage).
- Dependency list in `requirements.txt`.
- Streamlit UI code is separated from combat, dungeon, dice, player, item, and NPC modules.
- Runtime fallbacks are included for malformed LLM JSON, missing generated fields, and invalid state transitions.
- AI-dependent imports are kept out of core game modules until an AI method is called, which keeps deterministic mechanics testable.
- `.gitignore` excludes secrets, Python caches, test caches, and local ChromaDB runtime data.

### Version Control and Repository Hygiene

- The report is committed as Markdown in `Project.md`, as requested by the rubric.
- Large PDF/DOC report files are not included in the repository.
- Dependencies are tracked in `requirements.txt`, while secrets are loaded from environment variables instead of being hard-coded.

---

## 8) Scenario-to-Rubric Mapping Summary

- **LO1 (AI concepts and reasoning):**
  - Prompt contracts, action routing, structured model outputs, quest evaluation, combat intent orchestration.

- **LO2 (AI libraries and tools):**
  - Hugging Face inference APIs, ChromaDB RAG, Streamlit interactive runtime, dedicated dice tool module.

- **LO3 (modular, working system design):**
  - End-to-end playable system with modular code, deterministic game-state handling, and integrated UI.

---
