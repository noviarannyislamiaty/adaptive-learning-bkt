"""Simulated learners. Ground truth is a BKT-like process with two extras:
per-learner parameter noise, and a prerequisite penalty (a skill is learned
much more slowly while its prerequisites are not yet truly known)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .bkt import BKTParams
from .items import Item, item_guess_slip
from .skills import SkillGraph


def default_true_params(graph: SkillGraph, seed: int = 7) -> Dict[str, BKTParams]:
    """Skill-level generating parameters; deeper skills start less known."""
    rng = np.random.default_rng(seed)
    out = {}
    for s in graph.skills:
        d = graph.depth(s)
        out[s] = BKTParams(
            p_init=float(np.clip(0.35 - 0.08 * d + rng.normal(0, 0.03), 0.03, 0.6)),
            p_learn=float(np.clip(rng.uniform(0.12, 0.30), 0.05, 0.5)),
            p_guess=float(np.clip(rng.uniform(0.10, 0.25), 0.02, 0.3)),
            p_slip=float(np.clip(rng.uniform(0.05, 0.15), 0.02, 0.3)),
        )
    return out


@dataclass
class SimulatedLearner:
    learner_id: str
    params: Dict[str, BKTParams]
    graph: SkillGraph
    rng: np.random.Generator
    prereq_penalty: float = 0.2
    p_forget: float = 0.0
    known: Dict[str, bool] = field(default_factory=dict)

    def __post_init__(self):
        if not self.known:
            self.known = {s: bool(self.rng.random() < self.params[s].p_init)
                          for s in self.graph.skills}

    def all_known(self) -> bool:
        return all(self.known.values())

    def attempt(self, item: Item) -> int:
        s = item.skill
        p = self.params[s]
        g, sl = item_guess_slip(p, item.difficulty)
        correct = int(self.rng.random() < ((1 - sl) if self.known[s] else g))
        if not self.known[s]:
            lr = p.p_learn
            if not all(self.known[q] for q in self.graph.prereqs[s]):
                lr *= self.prereq_penalty
            if self.rng.random() < lr:
                self.known[s] = True
        elif self.p_forget > 0 and self.rng.random() < self.p_forget:
            self.known[s] = False
        return correct


def make_learners(n: int, graph: SkillGraph, true_params: Dict[str, BKTParams],
                  seed: int = 0, noise: float = 0.03, prefix: str = "L",
                  prereq_penalty: float = 0.2, p_forget: float = 0.0) -> List[SimulatedLearner]:
    rng = np.random.default_rng(seed)
    learners = []
    for i in range(n):
        lp = {}
        for s, p in true_params.items():
            lp[s] = BKTParams(
                p_init=float(np.clip(p.p_init + rng.normal(0, noise), 0.01, 0.95)),
                p_learn=float(np.clip(p.p_learn + rng.normal(0, noise), 0.02, 0.6)),
                p_guess=float(np.clip(p.p_guess + rng.normal(0, noise / 2), 0.01, 0.35)),
                p_slip=float(np.clip(p.p_slip + rng.normal(0, noise / 2), 0.01, 0.35)),
            )
        learners.append(SimulatedLearner(f"{prefix}{i + 1:04d}", lp, graph,
                                         np.random.default_rng(rng.integers(1 << 31)),
                                         prereq_penalty=prereq_penalty, p_forget=p_forget))
    return learners
