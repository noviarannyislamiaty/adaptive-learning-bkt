"""Prerequisite skill graph (DAG) for a fractions / decimals / percent strand."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence


@dataclass
class SkillGraph:
    names: Dict[str, str]                       # skill_id -> human label
    prereqs: Dict[str, List[str]] = field(default_factory=dict)

    def __post_init__(self):
        for s in self.names:
            self.prereqs.setdefault(s, [])
        for s, ps in self.prereqs.items():
            if s not in self.names:
                raise ValueError(f"unknown skill in prereqs: {s}")
            for p in ps:
                if p not in self.names:
                    raise ValueError(f"unknown prerequisite {p} for {s}")
                if p == s:
                    raise ValueError(f"skill {s} cannot be its own prerequisite")
        self._order = self._topological_order()

    @property
    def skills(self) -> List[str]:
        return list(self._order)

    def _topological_order(self) -> List[str]:
        indeg = {s: len(self.prereqs[s]) for s in self.names}
        children: Dict[str, List[str]] = {s: [] for s in self.names}
        for s, ps in self.prereqs.items():
            for p in ps:
                children[p].append(s)
        # deterministic: keep declaration order among ready nodes
        decl = {s: i for i, s in enumerate(self.names)}
        ready = deque(sorted([s for s, d in indeg.items() if d == 0], key=decl.get))
        order: List[str] = []
        while ready:
            s = ready.popleft()
            order.append(s)
            for c in sorted(children[s], key=decl.get):
                indeg[c] -= 1
                if indeg[c] == 0:
                    ready.append(c)
        if len(order) != len(self.names):
            raise ValueError("skill graph contains a cycle")
        return order

    def topo_index(self, skill: str) -> int:
        return self._order.index(skill)

    def ancestors(self, skill: str) -> set:
        seen, stack = set(), list(self.prereqs[skill])
        while stack:
            p = stack.pop()
            if p not in seen:
                seen.add(p)
                stack.extend(self.prereqs[p])
        return seen

    def depth(self, skill: str) -> int:
        ps = self.prereqs[skill]
        return 0 if not ps else 1 + max(self.depth(p) for p in ps)

    def is_unlocked(self, skill: str, mastered: Iterable[str]) -> bool:
        m = set(mastered)
        return all(p in m for p in self.prereqs[skill])

    def unlocked(self, mastered: Iterable[str]) -> List[str]:
        m = set(mastered)
        return [s for s in self._order if s not in m and self.is_unlocked(s, m)]

    def to_dict(self) -> Dict:
        return {"skills": [{"id": s, "name": self.names[s], "prereqs": list(self.prereqs[s])}
                           for s in self._order]}

    @classmethod
    def from_dict(cls, d: Mapping) -> "SkillGraph":
        names = {x["id"]: x["name"] for x in d["skills"]}
        prereqs = {x["id"]: list(x.get("prereqs", [])) for x in d["skills"]}
        return cls(names=names, prereqs=prereqs)


def default_skill_graph() -> SkillGraph:
    names = {
        "frac_meaning": "Fraction meaning (part of a whole)",
        "frac_equiv": "Equivalent fractions",
        "frac_compare": "Comparing fractions",
        "frac_add_like": "Add/subtract, like denominators",
        "frac_add_unlike": "Add/subtract, unlike denominators",
        "frac_multiply": "Multiplying fractions",
        "dec_place_value": "Decimal place value",
        "frac_to_dec": "Fraction <-> decimal conversion",
        "dec_operations": "Decimal operations",
        "pct_meaning": "Percent meaning",
        "pct_of_quantity": "Percent of a quantity",
        "pct_change": "Percent increase/decrease",
    }
    prereqs = {
        "frac_equiv": ["frac_meaning"],
        "frac_compare": ["frac_equiv"],
        "frac_add_like": ["frac_meaning"],
        "frac_add_unlike": ["frac_equiv", "frac_add_like"],
        "frac_multiply": ["frac_meaning"],
        "frac_to_dec": ["frac_equiv", "dec_place_value"],
        "dec_operations": ["dec_place_value"],
        "pct_meaning": ["frac_to_dec"],
        "pct_of_quantity": ["pct_meaning", "frac_multiply"],
        "pct_change": ["pct_of_quantity", "dec_operations"],
    }
    return SkillGraph(names=names, prereqs=prereqs)
