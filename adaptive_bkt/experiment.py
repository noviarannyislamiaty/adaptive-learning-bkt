"""Policy comparison on simulated learners: items needed to reach true mastery."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .bkt import BKTParams
from .policy import AdaptivePolicy, FixedSequencePolicy, PolicyConfig, StudentState
from .simulate import SimulatedLearner


def run_learner(learner: SimulatedLearner, policy, params: Dict[str, BKTParams],
                budget: int = 400, threshold: float = 0.95) -> Dict:
    st = StudentState.new(learner.learner_id, params)
    first_true_all = None
    first_est_all = None
    false_mastery_flags = 0
    reasons: Dict[str, int] = {}
    if learner.all_known():
        first_true_all = 0
    for t in range(budget):
        sel = policy.select(st)
        item = sel["item"]
        reasons[sel["reason"]] = reasons.get(sel["reason"], 0) + 1
        r = learner.attempt(item)
        before = st.p_known[item.skill] >= threshold
        st.record(item, bool(r), params[item.skill])
        if not before and st.p_known[item.skill] >= threshold and not learner.known[item.skill]:
            false_mastery_flags += 1
        if first_true_all is None and learner.all_known():
            first_true_all = t + 1
        if first_est_all is None and len(st.mastered(threshold)) == len(params):
            first_est_all = t + 1
    return {"learner_id": learner.learner_id, "items_to_true_mastery": first_true_all,
            "items_to_estimated_mastery": first_est_all, "false_mastery_flags": false_mastery_flags,
            "reasons": reasons, "state": st, "true_known_end": dict(learner.known)}


def summarize(results: List[Dict], budget: int) -> Dict:
    itm = [r["items_to_true_mastery"] for r in results]
    reached = [x for x in itm if x is not None]
    censored = [x if x is not None else budget for x in itm]
    est = [r["items_to_estimated_mastery"] for r in results if r["items_to_estimated_mastery"] is not None]
    return {
        "n_learners": len(results),
        "pct_reached_true_mastery": 100.0 * len(reached) / max(len(results), 1),
        "median_items_to_true_mastery_censored": float(np.median(censored)),
        "mean_items_to_true_mastery_censored": float(np.mean(censored)),
        "mean_items_among_reached": float(np.mean(reached)) if reached else None,
        "mean_items_to_estimated_mastery": float(np.mean(est)) if est else None,
        "false_mastery_flags_per_learner": float(np.mean([r["false_mastery_flags"] for r in results])),
        "observed_success_rate": float(np.mean([h["correct"] for r in results for h in r["state"].history]))
        if any(r["state"].history for r in results) else None,
    }


def compare_policies(learner_factory, graph, items_by_skill, params, budget: int = 400,
                     config: PolicyConfig | None = None, block: int = 6) -> Dict:
    """learner_factory() must return a fresh, identically seeded list of learners each call."""
    cfg = config or PolicyConfig()
    adaptive = AdaptivePolicy(graph, items_by_skill, params, cfg)
    fixed = FixedSequencePolicy(graph, items_by_skill, block=block)
    out = {}
    raw = {}
    for pol in (adaptive, fixed):
        res = [run_learner(L, pol, params, budget, cfg.mastery_threshold) for L in learner_factory()]
        out[pol.name] = summarize(res, budget)
        raw[pol.name] = res
    return {"summary": out, "raw": raw}
