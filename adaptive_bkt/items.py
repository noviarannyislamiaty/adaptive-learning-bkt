"""Item bank and the item-difficulty adjustment of BKT guess/slip."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .bkt import BKTParams
from .skills import SkillGraph


@dataclass(frozen=True)
class Item:
    item_id: str
    skill: str
    difficulty: float  # roughly in [-1.5, 1.5]; 0 = typical


def item_guess_slip(params: BKTParams, difficulty: float, k: float = 0.5):
    """Harder items lower guess and raise slip (multiplicative, clipped)."""
    g = float(np.clip(params.p_guess * np.exp(-k * difficulty), 0.005, 0.45))
    s = float(np.clip(params.p_slip * np.exp(k * difficulty), 0.005, 0.45))
    return g, s


def item_p_correct(params: BKTParams, p_known: float, difficulty: float) -> float:
    g, s = item_guess_slip(params, difficulty)
    return p_known * (1 - s) + (1 - p_known) * g


def build_item_bank(graph: SkillGraph, items_per_skill: int = 12, seed: int = 0) -> List[Item]:
    rng = np.random.default_rng(seed)
    bank = []
    for skill in graph.skills:
        diffs = np.sort(rng.uniform(-1.5, 1.5, size=items_per_skill))
        for j, d in enumerate(diffs):
            bank.append(Item(f"{skill}-{j + 1:02d}", skill, round(float(d), 3)))
    return bank


def index_items(bank: List[Item]) -> Dict[str, List[Item]]:
    out: Dict[str, List[Item]] = {}
    for it in bank:
        out.setdefault(it.skill, []).append(it)
    return out
