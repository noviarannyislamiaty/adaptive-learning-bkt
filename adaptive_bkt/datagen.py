"""Seeded synthetic data: skill graph, item bank, true params, response logs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .bkt import BKTParams
from .items import Item, build_item_bank, index_items
from .simulate import SimulatedLearner, default_true_params, make_learners
from .skills import SkillGraph, default_skill_graph

COLUMNS = ["learner_id", "order", "item_id", "skill", "difficulty", "correct"]


def log_learner(learner: SimulatedLearner, items_by_skill: Dict[str, List[Item]],
                rng: np.random.Generator, min_items: int = 4, max_items: int = 10,
                passes: int = 2) -> List[Dict]:
    """Logging policy used to collect training data: curriculum order, random
    block length per skill, random items, repeated for `passes` passes."""
    rows, order = [], 0
    for _ in range(passes):
        for skill in learner.graph.skills:
            n = int(rng.integers(min_items, max_items + 1))
            pool = items_by_skill[skill]
            for _ in range(n):
                it = pool[int(rng.integers(len(pool)))]
                r = learner.attempt(it)
                rows.append({"learner_id": learner.learner_id, "order": order, "item_id": it.item_id,
                             "skill": skill, "difficulty": it.difficulty, "correct": r})
                order += 1
    return rows


def generate_logs(learners: List[SimulatedLearner], items_by_skill, seed: int = 0, **kw) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for L in learners:
        rows.extend(log_learner(L, items_by_skill, rng, **kw))
    return pd.DataFrame(rows, columns=COLUMNS)


def sequences_by_skill(df: pd.DataFrame) -> Dict[str, List[List[int]]]:
    out: Dict[str, List[List[int]]] = {}
    for (lid, skill), g in df.sort_values("order").groupby(["learner_id", "skill"], sort=True):
        out.setdefault(skill, []).append(g["correct"].astype(int).tolist())
    return out


def generate_dataset(out_dir: str | Path, n_train: int = 400, n_test: int = 150, seed: int = 42):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    graph = default_skill_graph()
    bank = build_item_bank(graph, items_per_skill=12, seed=seed)
    ibs = index_items(bank)
    true = default_true_params(graph, seed=seed + 1)
    train_l = make_learners(n_train, graph, true, seed=seed + 2, prefix="TR")
    test_l = make_learners(n_test, graph, true, seed=seed + 3, prefix="TE")
    train = generate_logs(train_l, ibs, seed=seed + 4)
    test = generate_logs(test_l, ibs, seed=seed + 5)
    (out / "skills.json").write_text(json.dumps(graph.to_dict(), indent=2))
    pd.DataFrame([vars(i) for i in bank]).to_csv(out / "items.csv", index=False)
    (out / "true_params.json").write_text(json.dumps({s: p.to_dict() for s, p in true.items()}, indent=2))
    train.to_csv(out / "train_responses.csv", index=False)
    test.to_csv(out / "test_responses.csv", index=False)
    return {"graph": graph, "bank": bank, "true_params": true, "train": train, "test": test}


def load_items(path: str | Path) -> List[Item]:
    df = pd.read_csv(path)
    return [Item(r.item_id, r.skill, float(r.difficulty)) for r in df.itertuples()]


def load_graph(path: str | Path) -> SkillGraph:
    return SkillGraph.from_dict(json.loads(Path(path).read_text()))


def load_params(path: str | Path) -> Dict[str, BKTParams]:
    d = json.loads(Path(path).read_text())
    return {s: BKTParams.from_dict(v) for s, v in d.items()}
