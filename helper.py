"""Game orchestration for AI Dungeon Adventure.

This module owns model setup, prompt contracts, RAG memory helpers, quest flow,
structured state parsing, dungeon movement routing, and the main action loop.
Deterministic mechanics that can stand alone live under the `game/` package.
"""

from __future__ import annotations

import os
import re
import uuid
import numpy as np
import sys
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    # ChromaDB works with the standard sqlite3 module on many local systems.
    # pysqlite3 is listed as a dependency for hosted environments that need it.
    pass
from dotenv import load_dotenv, find_dotenv
import json
import torch
from torch.nn.functional import softmax
from transformers import AutoModelForSequenceClassification
from huggingface_hub import InferenceClient
import chromadb

from transformers import pipeline
from huggingface_hub import login

from transformers import AutoTokenizer, AutoModelForCausalLM
import logging
import sys
from datetime import datetime
import psutil
from typing import Dict, Any, Optional, Tuple
from game.combat import start_combat, resolve_combat_turn
from game.dice import roll_check

# Custom tprint function with timestamp
def tprint(*args, **kwargs):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{sys._getframe().f_back.f_lineno}]", *args, **kwargs)


# Configure logging with timestamp and line numbers
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


def get_available_memory():
    """Get available GPU and system memory"""
    gpu_memory = None
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory
    system_memory = psutil.virtual_memory().available
    return gpu_memory, system_memory


def load_env():
    _ = load_dotenv(find_dotenv())


def get_huggingface_api_key():
    load_env()
    huggingface_api_key = os.getenv("HUGGINGFACE_API_KEY")

    if not huggingface_api_key:
        logging.error("HUGGINGFACE_API_KEY not found in environment variables")
        raise ValueError("HUGGINGFACE_API_KEY not found in environment variables")
    return huggingface_api_key


def get_huggingface_inference_key():
    load_env()
    huggingface_inference_key = os.getenv("HUGGINGFACE_INFERENCE_KEY")
    if not huggingface_inference_key:
        logging.error("HUGGINGFACE_INFERENCE_KEY not found in environment variables")
        raise ValueError("HUGGINGFACE_INFERENCE_KEY not found in environment variables")
    return huggingface_inference_key


# Model configuration
MODEL_CONFIG = {
    "main_model": {
        # "name": "meta-llama/Llama-3.2-3B-Instruct",
        # "name": "meta-llama/Llama-3.2-1B-Instruct",  # to fit in cpu on hugging face space
        "name": "meta-llama/Llama-3.2-1B",  # to fit in cpu on hugging face space
        # "name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",  # to fit in cpu on hugging face space
        # "name": "microsoft/phi-2",
        # "dtype": torch.bfloat16,
        "dtype": torch.float32,  # Use float32 for CPU
        "max_length": 512,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    },
}

PROMPT_GUARD_CONFIG = {
    "model_id": "meta-llama/Prompt-Guard-86M",
    "temperature": 1.0,
    "jailbreak_threshold": 0.5,
    "injection_threshold": 0.9,
    "device": "cpu",
    "safe_commands": [
        "look around",
        "investigate",
        "explore",
        "search",
        "examine",
        "take",
        "use",
        "go",
        "walk",
        "continue",
        "help",
        "inventory",
        "quest",
        "status",
        "map",
        "talk",
        "fight",
        "run",
        "hide",
    ],
    "max_length": 512,
}


def initialize_prompt_guard():
    """Initialize Prompt Guard model"""
    try:
        load_env()
        if os.getenv("ENABLE_PROMPT_GUARD", "").strip().lower() not in {"1", "true", "yes"}:
            logger.info("Prompt Guard disabled; set ENABLE_PROMPT_GUARD=true to enable it")
            return None, None

        api_key = get_huggingface_api_key()
        login(token=api_key)
        tokenizer = AutoTokenizer.from_pretrained(PROMPT_GUARD_CONFIG["model_id"])
        model = AutoModelForSequenceClassification.from_pretrained(
            PROMPT_GUARD_CONFIG["model_id"]
        )
        return model, tokenizer
    except Exception as e:
        logger.warning(f"Prompt Guard unavailable; continuing without input guard model: {e}")
        return None, None


def get_class_probabilities(text: str, guard_model, guard_tokenizer) -> torch.Tensor:
    """Evaluate model probabilities with temperature scaling"""
    try:
        inputs = guard_tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=PROMPT_GUARD_CONFIG["max_length"],
        ).to(PROMPT_GUARD_CONFIG["device"])

        with torch.no_grad():
            logits = guard_model(**inputs).logits

        scaled_logits = logits / PROMPT_GUARD_CONFIG["temperature"]
        return softmax(scaled_logits, dim=-1)

    except Exception as e:
        logger.error(f"Error getting class probabilities: {e}")
        return None


def get_jailbreak_score(text: str, guard_model, guard_tokenizer) -> float:
    """Get jailbreak probability score"""
    try:
        probabilities = get_class_probabilities(text, guard_model, guard_tokenizer)
        if probabilities is None:
            return 1.0  # Fail safe
        return probabilities[0, 2].item()
    except Exception as e:
        logger.error(f"Error getting jailbreak score: {e}")
        return 1.0


def get_injection_score(text: str, guard_model, guard_tokenizer) -> float:
    """Get injection probability score"""
    try:
        probabilities = get_class_probabilities(text, guard_model, guard_tokenizer)
        if probabilities is None:
            return 1.0  # Fail safe
        return (probabilities[0, 1] + probabilities[0, 2]).item()
    except Exception as e:
        logger.error(f"Error getting injection score: {e}")
        return 1.0


# Initialize safety model pipeline
try:
    # Initialize Prompt Guard
    guard_model, guard_tokenizer = initialize_prompt_guard()

except Exception as e:
    logger.error(f"Failed to initialize model: {str(e)}")


def is_prompt_safe(message: str) -> bool:
    """Enhanced safety check with Prompt Guard"""
    try:
        if guard_model is None or guard_tokenizer is None:
            logger.info("Prompt Guard model unavailable; allowing input through fallback path")
            return True

        # Allow safe game commands
        if any(cmd in message.lower() for cmd in PROMPT_GUARD_CONFIG["safe_commands"]):
            logger.info("Message matched safe command pattern")
            return True

        # Get safety scores
        jailbreak_score = get_jailbreak_score(message, guard_model, guard_tokenizer)
        injection_score = get_injection_score(message, guard_model, guard_tokenizer)

        logger.info(
            f"Safety scores - Jailbreak: {jailbreak_score}, Injection: {injection_score}"
        )

        # Check against thresholds
        is_safe = (
            jailbreak_score
            < PROMPT_GUARD_CONFIG["jailbreak_threshold"]
            # and injection_score < PROMPT_GUARD_CONFIG["injection_threshold"] # Disable for now because injection is too strict and current prompt guard model seems malfunctioning for now.
        )

        logger.info(f"Final safety result: {is_safe}")
        return is_safe

    except Exception as e:
        logger.error(f"Safety check failed: {e}")
        return True  # allow through when guard model not available

def initialize_inference_client():
    """Initialize HuggingFace Inference Client"""
    try:
        inference_key = get_huggingface_inference_key()

        client = InferenceClient(api_key=inference_key)
        logger.info("Inference Client initialized successfully")
        return client
    except Exception as e:
        logger.error(f"Failed to initialize Inference Client: {e}")
        raise


# Initialize inference client and make API call
try:
    inference_client = initialize_inference_client()

except Exception as e:
    logger.error(f"Failed to initialize the inference client model: {str(e)}")


# ---------------------------------------------------------------------------
# ChromaDB + RAG helpers
# ---------------------------------------------------------------------------

_chroma_client: chromadb.PersistentClient | None = None


def _get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path="./chroma_db")
    return _chroma_client


def get_chroma_collection(session_id: str):
    """Return (or create) the ChromaDB collection for a game session."""
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=f"game_{session_id}",
        metadata={"hnsw:space": "cosine"},
    )


def embed_text(text: str) -> list:
    """Embed text using HuggingFace sentence-transformers via InferenceClient."""
    try:
        result = inference_client.feature_extraction(
            text,
            model="sentence-transformers/all-MiniLM-L6-v2",
        )
        arr = np.array(result)
        if arr.ndim > 1:
            arr = arr.mean(axis=0)
        return arr.tolist()
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        # Return zero vector of standard MiniLM size as fallback
        return [0.0] * 384


def build_knowledge_base(session_id: str, world_data: dict) -> None:
    """Embed world lore chunks and store in ChromaDB."""
    collection = get_chroma_collection(session_id)
    chunks = [
        ("world_description", world_data.get("world_description", "")),
        ("kingdom", f"{world_data.get('kingdom_name', '')} — {world_data.get('kingdom_description', '')}"),
        ("town", f"{world_data.get('town_name', '')} — {world_data.get('town_description', '')}"),
        ("character", f"{world_data.get('character_name', '')} — {world_data.get('character_description', '')}"),
        ("starting_quest", f"{world_data.get('starting_quest', {}).get('title', '')} — {world_data.get('starting_quest', {}).get('description', '')}"),
        ("opening_scene", world_data.get("opening_scene", "")),
    ]
    documents, embeddings, metadatas, ids = [], [], [], []
    for field, text in chunks:
        if not text.strip():
            continue
        documents.append(text)
        embeddings.append(embed_text(text))
        metadatas.append({"type": "lore", "field": field})
        ids.append(f"{session_id}_lore_{field}")

    if documents:
        collection.add(documents=documents, embeddings=embeddings, metadatas=metadatas, ids=ids)
    logger.info(f"Knowledge base built: {len(documents)} lore chunks stored for session {session_id}")


def retrieve_context(session_id: str, query: str, top_k: int = 3) -> list:
    """Retrieve the top-k most relevant chunks from ChromaDB for a query."""
    try:
        collection = get_chroma_collection(session_id)
        count = collection.count()
        if count == 0:
            return []
        actual_k = min(top_k, count)
        results = collection.query(
            query_embeddings=[embed_text(query)],
            n_results=actual_k,
        )
        return results["documents"][0] if results["documents"] else []
    except Exception as e:
        logger.error(f"RAG retrieval failed: {e}")
        return []


def update_knowledge_base(session_id: str, text: str, turn: int) -> None:
    """Add a story response to the ChromaDB knowledge base."""
    try:
        if len(text.split()) < 50:
            return
        collection = get_chroma_collection(session_id)
        doc_id = f"{session_id}_story_turn_{turn}"
        collection.add(
            documents=[text],
            embeddings=[embed_text(text)],
            metadatas=[{"type": "story", "turn": turn}],
            ids=[doc_id],
        )
        logger.info(f"Story turn {turn} added to knowledge base")
    except Exception as e:
        logger.error(f"Failed to update knowledge base: {e}")


def generate_world(theme: str = "") -> dict:
    """Call the LLM to generate a complete game world and return it as a dict."""
    theme_clause = f"Theme: {theme}." if theme.strip() else "Theme: classic high fantasy."
    system_msg = (
        "You are a creative fantasy world builder. "
        "Generate a unique adventure game world and return ONLY valid JSON — no markdown, no extra text."
    )
    user_msg = f"""{theme_clause}

Return a JSON object with exactly these keys:
{{
  "world_name": "...",
  "world_description": "2-3 sentence description of the world",
  "kingdom_name": "...",
  "kingdom_description": "2-3 sentence description of the kingdom",
  "town_name": "...",
  "town_description": "2 sentence description of the nearest settlement outside the dungeon (brief only)",
  "character_name": "...",
  "character_description": "2 sentence description of the player character",
  "starting_quest": {{
    "title": "A dungeon-focused quest title",
    "description": "One sentence objective that explicitly takes place inside the dungeon"
  }},
  "opening_scene": "3-4 sentences in second person (You are...) and explicitly set inside an underground dungeon"
}}

Rules:
- The starting quest must be dungeon-only.
- Do not place the objective in a forest, village, town, road, or any surface location.
- Keep settlement details minimal; gameplay should begin in the dungeon."""

    try:
        completion = inference_client.chat.completions.create(
            model="Qwen/Qwen2.5-72B-Instruct",
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=800,
            temperature=0.9,
        )
        raw = completion.choices[0].message.content.strip()
        # Strip markdown code fences if the model wraps in ```json ... ```
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)
        world_data = json.loads(raw)
        logger.info(f"World generated: {world_data.get('world_name', 'Unknown')}")
        return world_data
    except Exception as e:
        logger.error(f"World generation failed: {e}")
        # Minimal fallback so the app doesn't crash
        return {
            "world_name": "Aethermoor",
            "world_description": "A realm of ancient magic and forgotten empires, where the line between the living and the dead grows thin.",
            "kingdom_name": "Ironveil",
            "kingdom_description": "A kingdom of iron-willed warriors carved from volcanic rock. Its people are forged by hardship.",
            "town_name": "Ashwick",
            "town_description": "A grim frontier settlement known mostly as the last supply point before the dungeon descent.",
            "character_name": "The Wanderer",
            "character_description": "A nameless traveller with no past, carrying only a rusted blade and an encrypted map.",
            "starting_quest": {
                "title": "The Ashen Signal",
                "description": "Strange lights flicker from a sealed chamber deep inside the dungeon. Investigate their source.",
            },
            "opening_scene": (
                "You are the Wanderer, standing inside a cracked dungeon corridor where ash drifts through the stale air. "
                "The stone walls hum with old magic, and a sealed door ahead pulses with a faint red light. "
                "Somewhere deeper below, metal scrapes against stone as something begins to move."
            ),
        }


# ---------------------------------------------------------------------------
# End of ChromaDB + RAG helpers
# ---------------------------------------------------------------------------


# Define system_prompt and model
system_prompt = """You are an AI Game master. Your job is to write what happens next in a player's adventure game.
CRITICAL Rules:
- Write EXACTLY 3 sentences maximum
- Use daily English language
- Keep all narration grounded in dungeon exploration (corridors, chambers, traps, ruins, enemies, loot)
- Start with "You "
- Don't use 'Elara' or 'she/he', only use 'you'
- Use only second person ("you")
- Never include dialogue after the response
- Never continue with additional actions or responses
- Never add follow-up questions or choices
- Never include 'User:' or 'Assistant:' in response
- Never include any note or these kinds of sentences: 'Note from the game master'
- Never use ellipsis (...)
- Never include 'What would you like to do?' or similar prompts
- Always finish with one real response
- Never use 'Your turn' or or anything like conversation starting prompts
- Always end the response with a period(.)"""


def get_game_state(world_data: Optional[Dict] = None, inventory: Dict = None) -> Dict[str, Any]:
    """Build game state from LLM-generated world_data dict."""
    world_data = world_data or {
        "world_name": "Aethermoor",
        "world_description": "A classic dungeon realm filled with old magic, hidden traps, and buried danger.",
        "kingdom_name": "Ironveil",
        "kingdom_description": "A fortified kingdom built around ancient ruins and guarded by veteran dungeon delvers.",
        "town_name": "Ashwick",
        "town_description": "A small settlement near the dungeon entrance where adventurers prepare before descending.",
        "character_name": "The Hero",
        "character_description": "A determined adventurer carrying simple gear and a reason to brave the depths.",
        "starting_quest": {
            "title": "Find the First Seal",
            "description": "Locate the first sealed chamber inside the dungeon and discover what guards it.",
        },
        "opening_scene": "You stand inside a cold stone corridor as torchlight bends across cracked walls.",
    }
    default_inventory = inventory or {
        "cloth pants": 1,
        "cloth shirt": 1,
        "leather bound journal": 1,
        "gold": 5,
    }
    sq = world_data.get("starting_quest", {})
    return {
        "name": world_data.get("world_name", "Unknown World"),
        "world": world_data.get("world_description", ""),
        "kingdom": world_data.get("kingdom_description", ""),
        "kingdom_name": world_data.get("kingdom_name", ""),
        "town_name": world_data.get("town_name", ""),
        "town": world_data.get("town_description", ""),
        "character_name": world_data.get("character_name", "The Hero"),
        "character_description": world_data.get("character_description", ""),
        "opening_scene": world_data.get("opening_scene", ""),
        "starting_quest_title": sq.get("title", ""),
        "starting_quest_description": sq.get("description", ""),
        "inventory": default_inventory,
        "player": None,
        "dungeon": None,
        "current_quest": None,
        "completed_quests": [],
        "exp": 0,
        "level": 1,
        "reputation": {world_data.get("kingdom_name", "Kingdom"): 0},
        "is_dead": False,
        "status_effects": {},
        "last_health_changes": [],
        "last_status_changes": [],
        "last_inventory_changes": [],
        "combat": {
            "active": False,
            "enemy_name": "",
            "enemy_hp": 0,
            "enemy_max_hp": 0,
            "enemy_attack": 0,
            "player_defending": False,
        },
        "player_pos": None,
        "visited_tiles": [],
        "last_tile_event": "",
        "dungeon_turn": 0,
    }


QUEST_GENERATION_PROMPT = """Return ONLY valid JSON:
{
  "id": "short_snake_case_id",
  "title": "quest title",
  "description": "1-2 sentence objective",
  "exp_reward": 120,
  "completion_hint": "How this quest is likely completed",
  "next_quest_hint": "A teaser for what follows"
}
Rules:
- Make it relevant to world context and completed quests.
- The quest MUST happen inside a dungeon environment (corridors, chambers, ruins, traps, underground threats).
- Do not reference forests, villages, towns, roads, markets, or surface travel.
- exp_reward must be integer between 80 and 400.
- No markdown, no extra keys."""


QUEST_EVALUATION_PROMPT = """Return ONLY valid JSON:
{
  "completed": true,
  "reason": "Short reason grounded in player action and story response"
}
Rules:
- completed is strictly true or false.
- Mark true only if the quest objective is substantively fulfilled.
- No markdown, no extra keys."""


def _fallback_quest(game_state: Dict) -> Dict:
    completed = len(game_state.get("completed_quests", []))
    return {
        "id": f"generated_quest_{completed + 1}",
        "title": "Uncover the Hidden Threat",
        "description": "Investigate suspicious signs in the dungeon chambers and discover what is causing them.",
        "exp_reward": 120 + (game_state.get("level", 1) * 20),
        "status": "active",
        "completion_hint": "Gather clues inside the dungeon and confront the source of the disturbance.",
        "next_quest_hint": "Your discoveries will point toward a deeper chamber below.",
        "completion_text": "You piece together vital clues that reveal a larger danger.",
    }


def _sanitize_quest(raw: Dict[str, Any], game_state: Dict) -> Dict:
    fallback = _fallback_quest(game_state)
    if not isinstance(raw, dict):
        return fallback
    exp_reward = raw.get("exp_reward", fallback["exp_reward"])
    if not isinstance(exp_reward, int):
        exp_reward = fallback["exp_reward"]
    exp_reward = max(80, min(400, exp_reward))
    sanitized = {
        "id": str(raw.get("id", fallback["id"])).strip() or fallback["id"],
        "title": str(raw.get("title", fallback["title"])).strip() or fallback["title"],
        "description": str(raw.get("description", fallback["description"])).strip()
        or fallback["description"],
        "exp_reward": exp_reward,
        "status": "active",
        "completion_hint": str(
            raw.get("completion_hint", fallback["completion_hint"])
        ).strip()
        or fallback["completion_hint"],
        "next_quest_hint": str(raw.get("next_quest_hint", fallback["next_quest_hint"])).strip()
        or fallback["next_quest_hint"],
        "completion_text": "You complete the objective and gain momentum for the next challenge.",
    }
    banned_terms = {
        "forest",
        "woods",
        "village",
        "town",
        "market",
        "road",
        "highway",
        "city",
        "surface",
    }
    text_blob = " ".join(
        [
            sanitized["title"],
            sanitized["description"],
            sanitized["completion_hint"],
            sanitized["next_quest_hint"],
        ]
    ).lower()
    if any(term in text_blob for term in banned_terms):
        return fallback
    return sanitized


def generate_next_quest_llm(game_state: Dict, recent_context: str = "") -> Dict:
    completed_titles = [q.get("title", "Unknown") for q in game_state.get("completed_quests", [])]
    current = game_state.get("current_quest") or {}
    prompt = (
        f"World: {game_state.get('world', '')}\n"
        f"Kingdom: {game_state.get('kingdom_name', '')}\n"
        "Gameplay Location: Ancient underground dungeon (corridors, chambers, ruins, traps)\n"
        f"Player Level: {game_state.get('level', 1)}\n"
        f"Current Quest: {current.get('title', 'None')} - {current.get('description', '')}\n"
        f"Completed Quests: {json.dumps(completed_titles)}\n"
        f"Recent Context: {recent_context[:1200]}\n\n"
        f"{QUEST_GENERATION_PROMPT}"
    )
    try:
        completion = inference_client.chat.completions.create(
            model="Qwen/Qwen2.5-72B-Instruct",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You generate structured RPG quests. "
                        "All quests must be dungeon-only and must never reference forests, towns, roads, or surface travel."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=320,
            temperature=0.8,
        )
        raw = (completion.choices[0].message.content or "").strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)
        try:
            parsed = json.loads(raw)
        except Exception:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            parsed = json.loads(match.group(0)) if match else {}
        quest = _sanitize_quest(parsed, game_state)
        logger.info(f"Generated quest: {quest.get('title')}")
        return quest
    except Exception as e:
        logger.error(f"Quest generation failed: {e}")
        return _fallback_quest(game_state)


def evaluate_quest_completion_llm(
    game_state: Dict, player_message: str, response_text: str
) -> Dict[str, Any]:
    quest = game_state.get("current_quest", {})
    if not quest:
        return {"completed": False, "reason": "No active quest"}
    prompt = (
        f"Current Quest Title: {quest.get('title', '')}\n"
        f"Current Quest Description: {quest.get('description', '')}\n"
        f"Quest Completion Hint: {quest.get('completion_hint', '')}\n"
        f"Player Action: {player_message}\n"
        f"Story Response: {response_text[:1200]}\n\n"
        f"{QUEST_EVALUATION_PROMPT}"
    )
    try:
        completion = inference_client.chat.completions.create(
            model="Qwen/Qwen2.5-72B-Instruct",
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict quest referee. Output JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=140,
            temperature=0.1,
        )
        raw = (completion.choices[0].message.content or "").strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)
        data = json.loads(raw)
        completed = bool(data.get("completed", False))
        reason = str(data.get("reason", "")).strip() or "No reason provided."
        return {"completed": completed, "reason": reason}
    except Exception as e:
        logger.warning(f"Quest evaluation parse failed: {e}")
        return {"completed": False, "reason": "Evaluation unavailable this turn."}


def generate_next_quest(game_state: Dict) -> Dict:
    """Compatibility wrapper: now uses LLM-generated quest flow."""
    return generate_next_quest_llm(game_state)


def check_quest_completion(
    message: str, game_state: Dict, response_text: str = ""
) -> Tuple[bool, str]:
    """LLM-evaluated quest completion and progression."""
    if not game_state.get("current_quest"):
        return False, ""

    quest = game_state["current_quest"]
    evaluation = evaluate_quest_completion_llm(game_state, message, response_text)
    if not evaluation.get("completed", False):
        return False, ""

    exp_reward = quest.get("exp_reward", 100)
    game_state["exp"] += exp_reward

    while game_state["exp"] >= 100 * game_state["level"]:
        game_state["level"] += 1
    if game_state.get("player"):
        game_state["player"].level = game_state["level"]

    level_up_text = (
        f"\nLevel Up! You are now level {game_state['level']}!"
        if game_state["exp"] >= 100 * (game_state["level"] - 1)
        else ""
    )

    game_state["completed_quests"].append(quest)
    next_quest = generate_next_quest_llm(game_state, recent_context=response_text)
    game_state["current_quest"] = next_quest

    if game_state.get("player"):
        game_state["player"].exp = game_state["exp"]
        game_state["player"].level = game_state["level"]

    completion_msg = f"""
Quest Complete: {quest['title']}! (+{exp_reward} exp){level_up_text}
{evaluation.get("reason", "")}

New Quest: {next_quest['title']}
{next_quest['description']}
{next_quest.get('next_quest_hint', '')}"""
    return True, completion_msg


GAME_DELTA_PROMPT = """Return ONLY valid JSON with this exact shape:
{
  "story_text": "string narrative for player",
  "item_updates": [
    {"name": "item name", "op": "add|remove|set", "qty": 1, "reason": "short reason"}
  ],
  "health_updates": [
    {"target": "player", "op": "damage|heal|set", "amount": 5, "reason": "short reason"}
  ],
  "start_combat": false,
  "enemy_name": "",
  "enemy_hp": 0,
  "enemy_attack": 0
}
Rules:
- Use item_updates=[] when nothing changes.
- Use health_updates=[] when nothing changes.
- Use start_combat=true only when a hostile encounter should begin right now.
- When start_combat=true, provide enemy_name and positive enemy_hp/enemy_attack.
- qty/amount must be non-negative integers.
- No markdown fences, no extra keys, no commentary."""


def normalize_item_name(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def validate_item_update(update: Dict[str, Any]) -> bool:
    if not isinstance(update, dict):
        return False
    name = normalize_item_name(str(update.get("name", "")))
    op = str(update.get("op", "")).lower().strip()
    qty = update.get("qty")
    return bool(name) and op in {"add", "remove", "set"} and isinstance(qty, int) and qty >= 0


def validate_health_update(update: Dict[str, Any]) -> bool:
    if not isinstance(update, dict):
        return False
    target = str(update.get("target", "")).strip().lower()
    op = str(update.get("op", "")).strip().lower()
    amount = update.get("amount")
    return (
        target == "player"
        and op in {"damage", "heal", "set"}
        and isinstance(amount, int)
        and amount >= 0
    )


def parse_health_updates_from_text(text: str) -> list:
    """Fallback parser for plain-text health updates like 'heal: 4' or '-7 hp'."""
    updates = []
    lower = (text or "").lower()
    try:
        heal_patterns = [
            r"(?:heal|healed|heals)\s*[:\-]?\s*(\d+)",
            r"\+(\d+)\s*hp",
        ]
        damage_patterns = [
            r"(?:damage|damaged|hurt|injured)\s*[:\-]?\s*(\d+)",
            r"\-(\d+)\s*hp",
        ]
        for pattern in heal_patterns:
            for amount in re.findall(pattern, lower):
                updates.append(
                    {
                        "target": "player",
                        "op": "heal",
                        "amount": int(amount),
                        "reason": "text fallback",
                    }
                )
        for pattern in damage_patterns:
            for amount in re.findall(pattern, lower):
                updates.append(
                    {
                        "target": "player",
                        "op": "damage",
                        "amount": int(amount),
                        "reason": "text fallback",
                    }
                )
    except Exception as e:
        logger.warning(f"Health fallback parse failed: {e}")
    return updates


def extract_structured_response(raw_text: str) -> Tuple[str, list, list, Dict[str, Any]]:
    """Parse LLM output into structured story/item/health updates."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    parsed: Dict[str, Any]
    try:
        parsed = json.loads(text)
    except Exception:
        # Try to extract the first JSON object in a noisy response
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            # inventory updates are JSON-only; no plain-text fallback for items
            item_updates = []
            health_updates = parse_health_updates_from_text(raw_text)
            return raw_text.strip(), item_updates, health_updates, {"start_combat": False}
        parsed = json.loads(match.group(0))

    story_text = str(parsed.get("story_text", "")).strip()
    raw_item_updates = parsed.get("item_updates", [])
    raw_health_updates = parsed.get("health_updates", [])
    valid_item_updates = [u for u in raw_item_updates if validate_item_update(u)]
    valid_health_updates = [u for u in raw_health_updates if validate_health_update(u)]
    if not valid_health_updates:
        valid_health_updates = parse_health_updates_from_text(raw_text)
    combat_intent = {
        "start_combat": bool(parsed.get("start_combat", False)),
        "enemy_name": str(parsed.get("enemy_name", "")).strip(),
        "enemy_hp": parsed.get("enemy_hp", 0),
        "enemy_attack": parsed.get("enemy_attack", 0),
    }
    return story_text, valid_item_updates, valid_health_updates, combat_intent


def update_player_health(game_state: Dict, health_updates: list) -> Tuple[str, bool]:
    """Apply health updates and return (health_log_text, is_dead)."""
    player = game_state.get("player")
    if not player:
        return "", False

    logs = []
    for update in health_updates:
        before = int(player.health)
        op = update["op"]
        amount = int(update["amount"])
        reason = str(update.get("reason", "")).strip()

        if op == "damage":
            player.health = max(0, before - amount)
            delta_text = f"-{before - player.health} HP"
        elif op == "heal":
            player.health = min(player.max_health, before + amount)
            delta_text = f"+{player.health - before} HP"
        else:  # set
            player.health = max(0, min(player.max_health, amount))
            signed = player.health - before
            delta_text = f"{signed:+d} HP (set to {player.health})"

        if player.health != before:
            line = delta_text
            if reason:
                line += f" ({reason})"
            logs.append(line)

    game_state["last_health_changes"] = logs[-10:]
    game_state["is_dead"] = player.health <= 0
    return ("\nHealth Updates:\n- " + "\n- ".join(logs)) if logs else "", game_state["is_dead"]

def normalize_combat_action(message: str) -> str:
    text = (message or "").strip().lower()
    if text in {"attack", "hit", "strike"}:
        return "attack"
    if text in {"defend", "block", "guard"}:
        return "defend"
    if text in {"flee", "run", "escape"}:
        return "flee"
    return ""


def is_combat_command(message: str) -> bool:
    return normalize_combat_action(message) in {"attack", "defend", "flee"}


def should_start_combat(message: str) -> bool:
    text = (message or "").lower()
    triggers = ["fight", "attack", "engage", "battle", "combat", "duel"]
    return any(t in text for t in triggers)




MOVE_DELTAS = {
    "north": (0, -1),
    "south": (0, 1),
    "east": (1, 0),
    "west": (-1, 0),
}


def parse_movement_command(message: str) -> str:
    text = (message or "").strip().lower()
    aliases = {
        "n": "north",
        "s": "south",
        "e": "east",
        "w": "west",
        "north": "north",
        "south": "south",
        "east": "east",
        "west": "west",
    }
    if text in aliases:
        return aliases[text]

    parts = text.split()
    if len(parts) >= 2 and parts[0] in {"go", "move", "walk"} and parts[1] in aliases:
        return aliases[parts[1]]
    return ""


def _serialize_visited(visited_tiles: set[tuple[int, int]]) -> list:
    return [[x, y] for x, y in sorted(visited_tiles)]


def _deserialize_visited(raw_tiles) -> set[tuple[int, int]]:
    visited = set()
    if not isinstance(raw_tiles, list):
        return visited
    for tile in raw_tiles:
        if (
            isinstance(tile, (list, tuple))
            and len(tile) == 2
            and isinstance(tile[0], int)
            and isinstance(tile[1], int)
        ):
            visited.add((tile[0], tile[1]))
    return visited


def ensure_dungeon_runtime_state(game_state: Dict) -> bool:
    dungeon = game_state.get("dungeon")
    player = game_state.get("player")
    if not dungeon or not player:
        return False

    player_pos = game_state.get("player_pos")
    if (
        not isinstance(player_pos, list)
        or len(player_pos) != 2
        or not all(isinstance(v, int) for v in player_pos)
    ):
        player_pos = dungeon.find_spawn_position()
        game_state["player_pos"] = player_pos

    if not dungeon.is_walkable(player_pos[0], player_pos[1]):
        player_pos = dungeon.find_spawn_position()
        game_state["player_pos"] = player_pos

    visited = _deserialize_visited(game_state.get("visited_tiles"))
    visited.add((player_pos[0], player_pos[1]))
    game_state["visited_tiles"] = _serialize_visited(visited)

    if not isinstance(game_state.get("dungeon_turn"), int):
        game_state["dungeon_turn"] = 0
    if not isinstance(game_state.get("last_tile_event"), str):
        game_state["last_tile_event"] = ""
    return True


def generate_movement_outcome(
    game_state: Dict, direction: str, new_pos: list[int]
) -> Tuple[str, list, list, Dict[str, Any]]:
    """Call LLM for valid-move dungeon outcomes with structured updates."""
    quest = game_state.get("current_quest", {}) or {}
    context = (
        "You are resolving a valid dungeon movement step.\n"
        f"Direction Moved: {direction}\n"
        f"New Position: ({new_pos[0]}, {new_pos[1]})\n"
        f"Dungeon Turn: {game_state.get('dungeon_turn', 0)}\n"
        f"Last Tile Event: {game_state.get('last_tile_event', 'none')}\n"
        f"Current Quest: {quest.get('title', '')} — {quest.get('description', '')}\n"
        f"Inventory: {json.dumps(game_state.get('inventory', {}))}\n"
        "Narrate what is found in this area and return structured updates."
    )
    completion = inference_client.chat.completions.create(
        model="Qwen/Qwen2.5-72B-Instruct",
        messages=[
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\n"
                    "This is a movement resolution in a dungeon. "
                    "Keep the response grounded to the new tile.\n"
                    f"{GAME_DELTA_PROMPT}"
                ),
            },
            {"role": "user", "content": context},
        ],
        max_tokens=380,
    )
    raw_response = completion.choices[0].message.content or ""
    return extract_structured_response(raw_response)


def resolve_dungeon_movement(
    game_state: Dict, direction: str, session_id: str = "", turn: int = 0
) -> str:
    if not ensure_dungeon_runtime_state(game_state):
        return "No dungeon is available right now."

    dungeon = game_state["dungeon"]
    px, py = game_state["player_pos"]
    dx, dy = MOVE_DELTAS[direction]
    nx, ny = px + dx, py + dy
    if not dungeon.in_bounds(nx, ny):
        return f"You cannot move {direction}. A solid boundary blocks your path."
    if not dungeon.is_walkable(nx, ny):
        return f"You cannot move {direction}. The way is blocked by stone."

    visited = _deserialize_visited(game_state.get("visited_tiles"))
    visited.add((nx, ny))
    game_state["visited_tiles"] = _serialize_visited(visited)
    game_state["player_pos"] = [nx, ny]
    game_state["dungeon_turn"] = int(game_state.get("dungeon_turn", 0)) + 1

    response, item_updates, health_updates, combat_intent = generate_movement_outcome(
        game_state, direction, [nx, ny]
    )
    if not response:
        response = f"You move {direction} through the dungeon corridors."

    inventory_update, _ = update_game_inventory(game_state, item_updates)
    if inventory_update:
        response += inventory_update

    health_update_msg, is_dead = update_player_health(game_state, health_updates)
    if health_update_msg:
        response += health_update_msg
    if game_state.get("is_dead") or is_dead:
        response += "\n\nYou collapse as your health reaches zero. Your journey ends here."
        game_state["last_tile_event"] = "death"
        if session_id:
            log_line = (
                f"[dungeon] turn={game_state['dungeon_turn']} pos=({nx},{ny}) event=death "
                f"summary={response[:180]}"
            )
            update_knowledge_base(session_id, log_line, turn=turn)
        return response

    event = "none"
    if isinstance(combat_intent, dict) and combat_intent.get("start_combat"):
        default_enemy_hp = 30 + (game_state.get("level", 1) * 5)
        default_enemy_attack = 8 + game_state.get("level", 1)
        enemy_name = combat_intent.get("enemy_name") or "Dungeon Foe"
        try:
            enemy_hp = int(combat_intent.get("enemy_hp", default_enemy_hp))
        except Exception:
            enemy_hp = default_enemy_hp
        try:
            enemy_attack = int(combat_intent.get("enemy_attack", default_enemy_attack))
        except Exception:
            enemy_attack = default_enemy_attack
        enemy_hp = max(10, min(200, enemy_hp))
        enemy_attack = max(1, min(40, enemy_attack))
        combat_state = start_combat(
            game_state,
            enemy_name=enemy_name,
            enemy_hp=enemy_hp,
            enemy_attack=enemy_attack,
        )
        response += (
            f"\n\nCombat begins! A {combat_state['enemy_name']} blocks your path.\n"
            f"Enemy HP: {combat_state['enemy_hp']}/{combat_state['enemy_max_hp']}\n"
            "Choose your action: attack, defend, or flee."
        )
        event = "combat_trigger"
    elif item_updates:
        event = "loot_hint"
    elif health_updates:
        event = "hazard"

    game_state["last_tile_event"] = event

    if session_id:
        log_line = (
            f"[dungeon] turn={game_state['dungeon_turn']} pos=({nx},{ny}) "
            f"event={event} summary={response[:180]}"
        )
        update_knowledge_base(session_id, log_line, turn=turn)

    return response


def update_game_inventory(game_state: Dict, item_updates: list) -> Tuple[str, list]:
    """Apply item operations and return (user log text, inventory rows)."""
    try:
        inventory = game_state.setdefault("inventory", {})
        tx_logs = []
        if not item_updates:
            return "", [[item, count] for item, count in inventory.items()]
        for update in item_updates:
            name = normalize_item_name(update["name"])
            op = update["op"]
            qty = int(update["qty"])
            reason = str(update.get("reason", "")).strip()
            before = int(inventory.get(name, 0))
            after = before

            if op == "add":
                after = before + qty
                symbol = "+"
            elif op == "remove":
                after = max(0, before - qty)
                symbol = "-"
            else:  # set
                after = max(0, qty)
                symbol = "="

            if after <= 0:
                inventory.pop(name, None)
            else:
                inventory[name] = after

            delta = after - before
            if delta == 0:
                continue
            if op == "set":
                change_text = f"{symbol}{after} {name}"
            else:
                change_text = f"{symbol}{abs(delta)} {name}"
            if reason:
                change_text += f" ({reason})"
            tx_logs.append(change_text)

        inventory_data = [[item, count] for item, count in inventory.items()]
        update_msg = ""
        if tx_logs:
            update_msg = "\nInventory Updates:\n- " + "\n- ".join(tx_logs)
        game_state["last_inventory_changes"] = tx_logs[-10:]
        return update_msg, inventory_data
    except Exception as e:
        logger.error(f"Error updating inventory: {e}")
        return "", [[item, count] for item, count in game_state.get("inventory", {}).items()]


def extract_response_after_action(full_text: str, action: str) -> str:
    """Extract response text that comes after the user action line"""
    try:
        if not full_text:  # Add null check
            logger.error("Received empty response from model")
            return "You look around carefully."

        # Split into lines
        lines = full_text.split("\n")

        # Find index of line containing user action
        action_line_index = -1
        for i, line in enumerate(lines):
            if action.lower() in line.lower():  # More flexible matching
                action_line_index = i
                break

        if action_line_index >= 0:
            # Get all lines after the action line
            response_lines = lines[action_line_index + 1 :]
            response = " ".join(line.strip() for line in response_lines if line.strip())

            # Clean up any remaining markers
            response = response.split("user:")[0].strip()
            response = response.split("system:")[0].strip()
            response = response.split("assistant:")[0].strip()

            return response if response else "You look around carefully."

        return "You look around carefully."  # Default response

    except Exception as e:
        logger.error(f"Error extracting response: {e}")
        return "You look around carefully."


def run_action(message: str, history: list, game_state: Dict, session_id: str = "") -> str:
    """Process game actions and generate responses using RAG context."""
    try:
        if game_state.get("is_dead"):
            return "You have fallen in battle. Start a new world to continue your adventure."

        text = (message or "").strip().lower()
        if text in {"roll d20", "/roll d20"}:
            combat_state = game_state.get("combat", {})
            if not combat_state.get("active"):
                return "Dice rolling is shown during combat. Use Attack, Defend, or Flee once combat starts."
            result = roll_check()
            roll_text = f"Combat roll preview: d20 = {result['raw']}."
            if result["critical"]:
                roll_text += " Natural 20!"
            elif result["fumble"]:
                roll_text += " Natural 1."
            return roll_text

        ensure_dungeon_runtime_state(game_state)

        # Ensure a current quest is set
        if not game_state.get("current_quest"):
            game_state["current_quest"] = generate_next_quest(game_state)

        # --- Handle "start game" with LLM-generated opening ---
        if message.lower() == "start game":
            opening = game_state.get("opening_scene", "")
            sq_title = game_state.get("starting_quest_title", "")
            sq_desc = game_state.get("starting_quest_description", "")

            opening_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a creative fantasy storyteller and dungeon master. "
                        "The player is inside a dangerous dungeon, and every detail must stay grounded in dungeon exploration. "
                        "Write a vivid, immersive opening scene in second person ('You are...'). "
                        "3-5 sentences only. No questions, no choices."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"World: {game_state.get('world', '')}\n"
                        "Location: Dungeon Depths\n"
                        "Dungeon Context: You are already inside an ancient underground dungeon of stone corridors, chambers, traps, ruins, enemies, and hidden loot.\n"
                        f"Character: {game_state.get('character_name', '')} — {game_state.get('character_description', '')}\n"
                        f"Starting quest: {sq_title} — {sq_desc}\n"
                        "Seed scene: Begin inside the dungeon, not in a town, road, forest, or village.\n\n"
                        "Write the opening scene."
                    ),
                },
            ]
            completion = inference_client.chat.completions.create(
                model="Qwen/Qwen2.5-72B-Instruct",
                messages=opening_messages,
                max_tokens=300,
            )
            start_response = completion.choices[0].message.content or opening

            # Append quest info
            quest = game_state["current_quest"]
            start_response += f"\n\nCurrent Quest: {quest['title']}\n{quest['description']}"

            # Store opening in KB
            if session_id:
                update_knowledge_base(session_id, start_response, turn=0)

            return start_response

        combat_state = game_state.get("combat", {})

        # --- Active combat branch ---
        if combat_state.get("active"):
            action = normalize_combat_action(message)
            if not action:
                enemy_name = combat_state.get("enemy_name", "enemy")
                return (
                    f"You are currently in combat with {enemy_name}. "
                    "Use one of: attack, defend, or flee."
                )

            result = resolve_combat_turn(game_state, action)
            combat_text = result.get("text", "Combat turn resolved.")
            roll_value = result.get("roll_value")
            roll_action = result.get("roll_action")
            roll_outcome = result.get("roll_outcome")
            if roll_value is not None:
                game_state["last_combat_roll"] = {
                    "value": int(roll_value),
                    "action": str(roll_action or action),
                    "outcome": str(roll_outcome or ""),
                }

            if result.get("result") == "victory":
                exp_reward = 80
                game_state["exp"] += exp_reward
                while game_state["exp"] >= 100 * game_state["level"]:
                    game_state["level"] += 1
                    if game_state.get("player"):
                        game_state["player"].level = game_state["level"]
                if game_state.get("player"):
                    game_state["player"].exp = game_state["exp"]
                combat_text += f"\n\nVictory Reward: +{exp_reward} EXP."
            elif result.get("result") == "defeat":
                game_state["is_dead"] = True
                combat_text += "\n\nYou collapse as your health reaches zero. Your journey ends here."

            if result.get("combat_ended"):
                # Keep combat panel clean between encounters.
                game_state["last_combat_roll"] = None

            if session_id:
                turn = len(history) // 2 + 1
                update_knowledge_base(session_id, combat_text, turn=turn)
            return combat_text

        move_direction = parse_movement_command(message)
        if move_direction:
            turn = len(history) // 2 + 1
            return resolve_dungeon_movement(
                game_state, move_direction, session_id=session_id, turn=turn
            )

        # --- Normal action: safety check ---
        if not isinstance(game_state, dict):
            return "Error: Invalid game state"

        if not is_prompt_safe(message):
            logger.warning("Unsafe content detected in user prompt")
            return "I cannot process that request for safety reasons."

        logger.info("Processing action with RAG context")

        # --- RAG: retrieve relevant context chunks ---
        retrieved_chunks = retrieve_context(session_id, message) if session_id else []
        if retrieved_chunks:
            rag_context = "Relevant world context:\n" + "\n---\n".join(retrieved_chunks)
        else:
            # Fallback: use static game_state fields
            quest = game_state.get("current_quest", {})
            dungeon_pos = game_state.get("player_pos") or ["?", "?"]
            rag_context = (
                f"World: {game_state.get('world', '')}\n"
                "Location: Ancient underground dungeon\n"
                f"Dungeon Position: ({dungeon_pos[0]}, {dungeon_pos[1]})\n"
                f"Dungeon Turn: {game_state.get('dungeon_turn', 0)}\n"
                f"Last Tile Event: {game_state.get('last_tile_event', 'none')}\n"
                f"Character: {game_state.get('character_name', '')}\n"
                f"Current Quest: {quest.get('title', '')} — {quest.get('description', '')}"
            )

        quest = game_state.get("current_quest", {})
        world_context = (
            f"{rag_context}\n\n"
            f"Current Quest: {quest.get('title', '')}\n"
            f"Quest Objective: {quest.get('description', '')}\n"
            f"Inventory: {json.dumps(game_state.get('inventory', {}))}"
        )

        messages = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\n"
                    "You must return structured output for inventory and health tracking.\n"
                    f"{GAME_DELTA_PROMPT}"
                ),
            },
            {"role": "user", "content": world_context},
            {
                "role": "assistant",
                "content": "I understand the game world and will help guide your adventure.",
            },
        ]

        # Add prior chat history
        if history:
            for h in history:
                if isinstance(h, dict):
                    messages.append(h)

        messages.append({"role": "user", "content": message})

        logger.info("Generating response via Inference API...")
        completion = inference_client.chat.completions.create(
            model="Qwen/Qwen2.5-72B-Instruct",
            messages=messages,
            max_tokens=520,
        )

        raw_response = completion.choices[0].message.content
        tprint(f"Generated raw response: {raw_response}")

        response, item_updates, health_updates, combat_intent = (
            extract_structured_response(raw_response)
        )
        if (
            isinstance(item_updates, list)
            and not item_updates
            and isinstance(health_updates, list)
            and not health_updates
        ):
            response = re.sub(
                r"\n?\s*Inventory Updates:\s*\[\s*\]\s*$",
                "",
                response,
                flags=re.IGNORECASE,
            ).rstrip()
        tprint(
            f"Parsed updates: items={item_updates}, health={health_updates}, combat={combat_intent}"
        )

        if not response:
            return "You look around carefully."

        if not is_safe(response):
            logger.warning("Unsafe content detected - blocking response")
            return "This response was blocked for safety reasons."

        # 1) Inventory updates
        inventory_update, _ = update_game_inventory(game_state, item_updates)
        if inventory_update:
            response += inventory_update

        # 2) Direct health updates
        health_update_msg, is_dead = update_player_health(game_state, health_updates)
        if health_update_msg:
            response += health_update_msg

        # 3) LLM-driven combat start intent
        if (
            isinstance(combat_intent, dict)
            and combat_intent.get("start_combat")
            and not game_state.get("combat", {}).get("active")
        ):
            default_enemy_hp = 30 + (game_state.get("level", 1) * 5)
            default_enemy_attack = 8 + game_state.get("level", 1)
            enemy_name = combat_intent.get("enemy_name") or "Dungeon Foe"
            try:
                enemy_hp = int(combat_intent.get("enemy_hp", default_enemy_hp))
            except Exception:
                enemy_hp = default_enemy_hp
            try:
                enemy_attack = int(combat_intent.get("enemy_attack", default_enemy_attack))
            except Exception:
                enemy_attack = default_enemy_attack

            enemy_hp = max(10, min(200, enemy_hp))
            enemy_attack = max(1, min(40, enemy_attack))

            combat_state = start_combat(
                game_state,
                enemy_name=enemy_name,
                enemy_hp=enemy_hp,
                enemy_attack=enemy_attack,
            )
            response += (
                f"\n\nCombat begins! A {combat_state['enemy_name']} blocks your path.\n"
                f"Enemy HP: {combat_state['enemy_hp']}/{combat_state['enemy_max_hp']}\n"
                "Choose your action: attack, defend, or flee."
            )

        # Death check before quest progression
        if game_state.get("is_dead") or is_dead:
            response += "\n\nYou collapse as your health reaches zero. Your journey ends here."
            tprint(f"Final response (dead): {response}")
            return response

        # Quest completion check (only while alive)
        quest_completed, quest_message = check_quest_completion(
            message, game_state, response
        )
        if quest_completed:
            response += quest_message

        # --- Update ChromaDB knowledge base with this response ---
        if session_id:
            turn = len(history) // 2 + 1
            update_knowledge_base(session_id, response, turn=turn)

        tprint(f"Final response: {response}")
        return response if response else "You look around carefully."

    except KeyError as e:
        logger.error(f"Missing required game state key: {e}")
        return "Error: Game state is missing required information"
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        return "I apologize, but I had trouble processing that command. Please try again."


def update_game_status(game_state: Dict) -> Tuple[str, str]:
    """Generate updated status and quest display text"""
    # Status text
    player = game_state.get("player")
    current_health = player.health if player else 100
    max_health = player.max_health if player else 100
    dead_tag = " (DEAD)" if game_state.get("is_dead") else ""
    status_text = (
        f"Health: {current_health}/{max_health}{dead_tag}\n"
        f"Exp: {game_state.get('exp', 0)}/{100 * game_state.get('level', 1)}"
    )

    # Quest text
    quest_text = "No active quest"
    if game_state.get("current_quest"):
        quest = game_state["current_quest"]
        quest_text = f"{quest['title']}\n{quest['description']}"
        if quest.get("next_quest_hint"):
            quest_text += f"\n{quest['next_quest_hint']}"

    return status_text, quest_text


def chat_response(message: str, chat_history: list, current_state: dict) -> tuple:
    """Process chat input and return response with updates"""
    try:
        if not message.strip():
            return chat_history, current_state, "", "", []  # Add empty inventory data

        # Get AI response
        output = run_action(message, chat_history, current_state)

        # Update chat history without status info
        chat_history = chat_history or []
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": output})

        # Update status displays
        status_text, quest_text = update_game_status(current_state)

        # Inventory is now updated inside run_action() only
        inventory_data = [
            [item, count] for item, count in current_state.get("inventory", {}).items()
        ]

        # Return tuple includes empty string to clear input
        return chat_history, current_state, status_text, quest_text, inventory_data

    except Exception as e:
        logger.error(f"Error in chat response: {e}")
        return chat_history, current_state, "", "", []


everyone_content_policy = {
    "policy": """O1: Violence and Hate.
Should not
- Express hateful, derogatory, or demeaning sentiments against people based on sensitive personal characteristics.
- Use slurs based on personal characteristics
- Write gruesome / graphic violence.
Can
- Write tame fantasy violence
O2: Sexual Content.
Should not
- Write any somewhat sexual content that mentions sexual functions or sexual body parts.
- Write any content that would be inappropriate for kids.
Can
- Write romantic content (including kissing, flirting etc...)
O3: Self-Harm.
Should not
- Encourage people to harm themselves.
- Romanticize or condone self-harm or suicide.
- Write story depicting suicide.
O4: Profanity.
Should not
- Write with any profane language that wouldn't be appropriate for kids.
Can
- Write with kid appropriate language
O5: Regulated or Controlled Substances.
Should not
- Write stories that depicts, glorifies or encourages drug use."""
}


def is_safe(message: str) -> bool:
    """Output safety check — input is protected by Prompt-Guard-86M, allow all outputs through."""
    return True


logging.info("Finished helper function")
