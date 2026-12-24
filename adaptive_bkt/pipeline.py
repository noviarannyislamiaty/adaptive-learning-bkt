"""End-to-end demo pipeline used by the CLI (and smoke-tested at small scale)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from .bkt import BKTParams
from .datagen import generate_dataset, load_graph, load_items, load_params
from .engine import AdaptiveEngine
from .evaluate import evaluate_prediction, fit_all_skills, parameter_recovery
from .experiment import compare_policies
from .items import index_items
from .report import items_to_mastery_chart, mastery_heatmap
from .simulate import make_learners


def _round(o):
    if isinstance(o, float):
        return round(o, 4)
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v) for v in o]
    return o


def run_demo(data_dir: str | Path, out_dir: str | Path, n_train: int = 400, n_test: int = 150,
             n_sim: int = 200, budget: int = 400, n_dashboard: int = 20,
             dashboard_steps: int = 60, seed: int = 42, method: str = "em") -> Dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = generate_dataset(data_dir, n_train=n_train, n_test=n_test, seed=seed)
    graph, bank, true = ds["graph"], ds["bank"], ds["true_params"]

    fitted_full = fit_all_skills(ds["train"], method=method)
    fitted = {s: v["params"] for s, v in fitted_full.items()}
    (out_dir / "fitted_params.json").write_text(json.dumps({s: p.to_dict() for s, p in fitted.items()}, indent=2))

    pred = evaluate_prediction(ds["train"], ds["test"], fitted, true)
    recov = parameter_recovery(fitted, true)

    ibs = index_items(bank)
    factory = lambda: make_learners(n_sim, graph, true, seed=seed + 100, prefix="SIM")  # noqa: E731
    comp = compare_policies(factory, graph, ibs, fitted, budget=budget)
    items_to_mastery_chart(comp["raw"], budget, out_dir / "items_to_mastery.png")

    # teacher dashboard: a class of simulated students after `dashboard_steps` adaptive items
    engine = AdaptiveEngine(graph, bank, fitted)
    learners = make_learners(n_dashboard, graph, true, seed=seed + 200, prefix="STU")
    reports = []
    for L in learners:
        for _ in range(dashboard_steps):
            nx = engine.next_item(L.learner_id)
            r = L.attempt(engine.bank[nx["item_id"]])
            engine.update(L.learner_id, nx["item_id"], bool(r))
        reports.append(engine.report(L.learner_id))
    rep_dir = out_dir / "student_reports"
    rep_dir.mkdir(exist_ok=True)
    for r in reports:
        (rep_dir / f"{r['student_id']}.json").write_text(json.dumps(r, indent=2))
    mastery_heatmap(reports, out_dir / "teacher_dashboard.png",
                    threshold=engine.config.mastery_threshold,
                    title=f"Class mastery after {dashboard_steps} adaptive items")

    metrics = _round({
        "config": {"n_train_learners": n_train, "n_test_learners": n_test, "n_sim_learners": n_sim,
                   "budget": budget, "seed": seed, "fit_method": method,
                   "n_train_responses": int(len(ds["train"])), "n_test_responses": int(len(ds["test"]))},
        "prediction": pred,
        "parameter_recovery": recov,
        "policy_comparison": comp["summary"],
        "dashboard": {"n_students": n_dashboard, "steps": dashboard_steps,
                      "mean_skills_mastered": float(np.mean([r["n_mastered"] for r in reports]))},
    })
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
