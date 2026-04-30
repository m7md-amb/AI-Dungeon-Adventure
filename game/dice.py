import random
from typing import Dict, Any


def roll_d20() -> int:
    """Roll one 20-sided die."""
    return random.randint(1, 20)


def roll_check(bonus: int = 0) -> Dict[str, Any]:
    """
    Roll d20 with an optional bonus.
    Returns a structured result for combat/check logging.
    """
    raw = roll_d20()
    total = raw + int(bonus)
    return {
        "die": "d20",
        "raw": raw,
        "bonus": int(bonus),
        "total": total,
        "critical": raw == 20,
        "fumble": raw == 1,
    }
