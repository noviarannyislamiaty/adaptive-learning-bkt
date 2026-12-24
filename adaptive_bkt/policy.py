"""Next-item policies: the adaptive BKT policy and a fixed-sequence baseline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .bkt import BKTModel, BKTParams
from .items import Item, item_guess_slip, item_p_correct
from .skills import SkillGraph


@dataclass
class PolicyConfig:
    mastery_threshold: float = 0.95
    target_success: float = 0.70
    review_interval: int = 25        # steps since a mastered skill was last seen
    review_every: int = 8            # at most one review item per this many steps
    max_attempts_before_rotate: int = 12  # anti wheel-spinning: rotate if stuck
    avoid_recent_items: int = 3

    def __post_init__(self):
        if not 0.5 <= self.mastery_threshold < 1.0:
            raise ValueError("mastery_threshold must be in [0.5, 1)")
        if not 0.0 < self.target_success < 1.0:
            raise ValueError("target_success must be in (0, 1)")
        if self.review_interval < 1 or self.review_every < 1:
            raise ValueError("review settings must be >= 1")


@dataclass
class StudentState:
    student_id: str
    p_known: Dict[str, float]
    attempts: Dict[str, int] = field(default_factory=dict)
    correct: Dict[str, int] = field(default_factory=dict)
    last_seen: Dict[str, int] = field(default_factory=dict)
    streak_attempts: Dict[str, int] = field(default_factory=dict)  # attempts since unlocked
    recent_items: List[str] = field(default_factory=list)
    step: int = 0
    last_review_step: int = -10 ** 6
    history: List[Dict] = field(default_factory=list)

    @classmethod
    def new(cls, student_id: str, params: Dict[str, BKTParams]) -> "StudentState":
        return cls(student_id, {s: p.p_init for s, p in params.items()})

    def mastered(self, threshold: float) -> List[str]:
        return [s for s, v in self.p_known.items() if v >= threshold]

    def record(self, item: Item, correct: bool, params: BKTParams, use_item_difficulty=True):
        s = item.skill
        before = self.p_known[s]
        if use_item_difficulty:
            g, sl = item_guess_slip(params, item.difficulty)
            p_eff = BKTParams(params.p_init, params.p_learn, g, sl)
        else:
            p_eff = params
        after = BKTModel(p_eff).update(before, bool(correct))
        self.p_known[s] = after
        self.attempts[s] = self.attempts.get(s, 0) + 1
        self.correct[s] = self.correct.get(s, 0) + int(bool(correct))
        self.streak_attempts[s] = self.streak_attempts.get(s, 0) + 1
        self.last_seen[s] = self.step
        self.recent_items = (self.recent_items + [item.item_id])[-20:]
        self.history.append({"step": self.step, "item_id": item.item_id, "skill": s,
                             "correct": int(bool(correct)), "p_known_before": round(before, 4),
                             "p_known_after": round(after, 4)})
        self.step += 1
        return after


class AdaptivePolicy:
    """Mastery-based, prerequisite-gated, ~70%-success item selection with spaced review."""

    name = "adaptive_bkt"

    def __init__(self, graph: SkillGraph, items_by_skill: Dict[str, List[Item]],
                 params: Dict[str, BKTParams], config: Optional[PolicyConfig] = None):
        self.graph = graph
        self.items_by_skill = items_by_skill
        self.params = params
        self.config = config or PolicyConfig()

    # --- skill choice -------------------------------------------------------
    def review_candidate(self, st: StudentState) -> Optional[str]:
        c = self.config
        if st.step - st.last_review_step < c.review_every:
            return None
        due = [s for s in st.mastered(c.mastery_threshold)
               if s in st.last_seen and st.step - st.last_seen[s] >= c.review_interval]
        if not due:
            return None
        return max(due, key=lambda s: (st.step - st.last_seen[s], -self.graph.topo_index(s)))

    def choose_skill(self, st: StudentState) -> Dict:
        c = self.config
        review = self.review_candidate(st)
        if review is not None:
            return {"skill": review, "reason": "spaced_review"}
        mastered = st.mastered(c.mastery_threshold)
        frontier = self.graph.unlocked(mastered)
        if not frontier:
            # everything mastered: review the least recently seen skill
            s = min(self.graph.skills, key=lambda k: (st.last_seen.get(k, -1), self.graph.topo_index(k)))
            return {"skill": s, "reason": "all_mastered_review"}
        fresh = [s for s in frontier if st.streak_attempts.get(s, 0) < c.max_attempts_before_rotate]
        if fresh:
            # earliest in curriculum first; ties broken by highest mastery
            s = min(fresh, key=lambda k: (self.graph.topo_index(k), -st.p_known[k]))
            return {"skill": s, "reason": "frontier"}
        # all frontier skills stuck: rotate to the least recently practiced, reset its counter
        s = min(frontier, key=lambda k: st.last_seen.get(k, -1))
        st.streak_attempts[s] = 0
        return {"skill": s, "reason": "rotate_stuck"}

    # --- item choice --------------------------------------------------------
    def choose_item(self, st: StudentState, skill: str) -> Item:
        items = self.items_by_skill[skill]
        recent = set(st.recent_items[-self.config.avoid_recent_items:])
        pool = [it for it in items if it.item_id not in recent] or items
        p = self.params[skill]
        pk = st.p_known[skill]
        return min(pool, key=lambda it: (abs(item_p_correct(p, pk, it.difficulty)
                                             - self.config.target_success), it.item_id))

    def select(self, st: StudentState) -> Dict:
        choice = self.choose_skill(st)
        item = self.choose_item(st, choice["skill"])
        if choice["reason"] in ("spaced_review", "all_mastered_review"):
            st.last_review_step = st.step
        pred = item_p_correct(self.params[item.skill], st.p_known[item.skill], item.difficulty)
        return {"item": item, "skill": item.skill, "reason": choice["reason"],
                "predicted_success": round(float(pred), 4)}


class FixedSequencePolicy:
    """Baseline: curriculum order, a fixed block of items per skill, cycle forever."""

    name = "fixed_sequence"

    def __init__(self, graph: SkillGraph, items_by_skill: Dict[str, List[Item]], block: int = 6):
        if block < 1:
            raise ValueError("block must be >= 1")
        self.graph = graph
        self.items_by_skill = items_by_skill
        self.block = block
        self.sequence = []
        for s in graph.skills:
            its = sorted(items_by_skill[s], key=lambda it: it.difficulty)
            self.sequence.extend(its[i % len(its)] for i in range(block))

    def select(self, st: StudentState) -> Dict:
        item = self.sequence[st.step % len(self.sequence)]
        return {"item": item, "skill": item.skill, "reason": "fixed_order", "predicted_success": None}
