"""Stateful engine used by the CLI and API: one StudentState per student."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from .bkt import BKTParams
from .items import Item, index_items
from .policy import AdaptivePolicy, PolicyConfig, StudentState
from .skills import SkillGraph


class AdaptiveEngine:
    def __init__(self, graph: SkillGraph, bank: List[Item], params: Dict[str, BKTParams],
                 config: Optional[PolicyConfig] = None):
        missing = [s for s in graph.skills if s not in params]
        if missing:
            raise ValueError(f"missing BKT params for skills: {missing}")
        self.graph = graph
        self.bank = {it.item_id: it for it in bank}
        self.items_by_skill = index_items(bank)
        for s in graph.skills:
            if s not in self.items_by_skill:
                raise ValueError(f"no items for skill {s}")
        self.params = params
        self.config = config or PolicyConfig()
        self.policy = AdaptivePolicy(graph, self.items_by_skill, params, self.config)
        self.students: Dict[str, StudentState] = {}

    def state(self, student_id: str) -> StudentState:
        if student_id not in self.students:
            self.students[student_id] = StudentState.new(student_id, self.params)
        return self.students[student_id]

    def next_item(self, student_id: str) -> Dict:
        st = self.state(student_id)
        sel = self.policy.select(st)
        it = sel["item"]
        return {"student_id": student_id, "item_id": it.item_id, "skill": it.skill,
                "skill_name": self.graph.names[it.skill], "difficulty": it.difficulty,
                "reason": sel["reason"], "predicted_success": sel["predicted_success"]}

    def update(self, student_id: str, item_id: str, correct: bool) -> Dict:
        if item_id not in self.bank:
            raise KeyError(f"unknown item_id: {item_id}")
        it = self.bank[item_id]
        st = self.state(student_id)
        before = st.p_known[it.skill]
        after = st.record(it, bool(correct), self.params[it.skill])
        thr = self.config.mastery_threshold
        return {"student_id": student_id, "item_id": item_id, "skill": it.skill,
                "correct": bool(correct), "p_known_before": round(before, 4),
                "p_known_after": round(after, 4), "mastered": after >= thr,
                "newly_mastered": before < thr <= after}

    def report(self, student_id: str) -> Dict:
        st = self.state(student_id)
        thr = self.config.mastery_threshold
        mastered = st.mastered(thr)
        skills = []
        for s in self.graph.skills:
            att = st.attempts.get(s, 0)
            pk = st.p_known[s]
            status = ("mastered" if pk >= thr else
                      "in_progress" if self.graph.is_unlocked(s, mastered) else "locked")
            skills.append({"skill": s, "name": self.graph.names[s], "p_known": round(pk, 4),
                           "status": status, "attempts": att, "correct": st.correct.get(s, 0),
                           "accuracy": round(st.correct.get(s, 0) / att, 4) if att else None,
                           "prerequisites": self.graph.prereqs[s]})
        return {"student_id": student_id, "items_attempted": st.step,
                "mastery_threshold": thr, "n_mastered": len(mastered),
                "n_skills": len(self.graph.skills),
                "recommended_next": self.graph.unlocked(mastered)[:3],
                "skills": skills}

    def save_report(self, student_id: str, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.report(student_id), indent=2))
        return p
