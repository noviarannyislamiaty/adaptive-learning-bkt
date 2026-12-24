import json

import numpy as np
import pandas as pd
import pytest

from adaptive_bkt.bkt import BKTParams
from adaptive_bkt.evaluate import (accuracy, evaluate_prediction, fit_all_skills, parameter_recovery,
                                   predict_bkt, rmse, safe_auc)
from adaptive_bkt.experiment import compare_policies, run_learner, summarize
from adaptive_bkt.items import index_items
from adaptive_bkt.policy import AdaptivePolicy, FixedSequencePolicy
from adaptive_bkt.simulate import make_learners


@pytest.fixture(scope="module")
def fitted(small_ds):
    _, ds = small_ds
    return {s: v["params"] for s, v in fit_all_skills(ds["train"]).items()}


def test_rmse_basic():
    assert rmse([1, 0], [1, 0]) == 0
    assert rmse([1, 0], [0.5, 0.5]) == pytest.approx(0.5)


def test_safe_auc_single_class():
    assert np.isnan(safe_auc([1, 1, 1], [0.2, 0.3, 0.4]))


def test_safe_auc_perfect():
    assert safe_auc([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]) == 1.0


def test_accuracy_threshold():
    assert accuracy([1, 0, 1], [0.6, 0.4, 0.4]) == pytest.approx(2 / 3)


def test_fit_all_skills_covers_graph(small_ds, fitted):
    _, ds = small_ds
    assert set(fitted) == set(ds["graph"].skills)
    assert all(not p.is_degenerate() for p in fitted.values())


def test_fit_all_skills_grid(small_ds):
    _, ds = small_ds
    sub = ds["train"][ds["train"]["skill"] == "frac_meaning"]
    out = fit_all_skills(sub, method="grid", steps=3)
    assert out["frac_meaning"]["info"]["method"] == "grid"


def test_predict_bkt_adds_column(small_ds, fitted):
    _, ds = small_ds
    p = predict_bkt(ds["test"], fitted)
    assert "p_bkt" in p and p["p_bkt"].between(0, 1).all()
    assert len(p) == len(ds["test"])


def test_predict_bkt_first_attempt_uses_prior(small_ds, fitted):
    _, ds = small_ds
    p = predict_bkt(ds["test"], fitted)
    first = p.groupby(["learner_id", "skill"]).head(1)
    for r in first.head(20).itertuples():
        prm = fitted[r.skill]
        assert r.p_bkt == pytest.approx(prm.p_init * (1 - prm.p_slip) + (1 - prm.p_init) * prm.p_guess)


def test_bkt_beats_baselines(small_ds, fitted):
    _, ds = small_ds
    res = evaluate_prediction(ds["train"], ds["test"], fitted, ds["true_params"])
    assert res["bkt_fitted"]["auc"] > res["per_skill_mean"]["auc"] + 0.1
    assert res["bkt_fitted"]["rmse"] < res["majority_global_mean"]["rmse"]
    assert res["majority_global_mean"]["auc"] == pytest.approx(0.5)


def test_fitted_close_to_oracle(small_ds, fitted):
    _, ds = small_ds
    res = evaluate_prediction(ds["train"], ds["test"], fitted, ds["true_params"])
    assert abs(res["bkt_fitted"]["auc"] - res["bkt_true_params_oracle"]["auc"]) < 0.03


def test_evaluate_counts(small_ds, fitted):
    _, ds = small_ds
    res = evaluate_prediction(ds["train"], ds["test"], fitted)
    assert res["_n_test_responses"] == len(ds["test"])
    assert "bkt_true_params_oracle" not in res


def test_parameter_recovery_small(small_ds, fitted):
    _, ds = small_ds
    rec = parameter_recovery(fitted, ds["true_params"])
    assert rec["mae_p_guess"] < 0.08 and rec["mae_p_slip"] < 0.08


def test_parameter_recovery_zero_for_identical(true_params):
    rec = parameter_recovery(true_params, true_params)
    assert all(v == 0 for v in rec.values())


def test_run_learner_result_fields(graph, ibs, true_params):
    L = make_learners(1, graph, true_params, seed=1)[0]
    r = run_learner(L, AdaptivePolicy(graph, ibs, true_params), true_params, budget=50)
    assert {"items_to_true_mastery", "items_to_estimated_mastery", "false_mastery_flags", "reasons"} <= set(r)
    assert r["state"].step == 50


def test_run_learner_already_known(graph, ibs, true_params):
    L = make_learners(1, graph, true_params, seed=1)[0]
    L.known = {s: True for s in graph.skills}
    r = run_learner(L, FixedSequencePolicy(graph, ibs), true_params, budget=5)
    assert r["items_to_true_mastery"] == 0


def test_summarize_censoring():
    from adaptive_bkt.policy import StudentState
    st = StudentState("x", {"a": 0.1})
    res = [{"items_to_true_mastery": 10, "items_to_estimated_mastery": 12, "false_mastery_flags": 0, "state": st},
           {"items_to_true_mastery": None, "items_to_estimated_mastery": None, "false_mastery_flags": 1, "state": st}]
    s = summarize(res, budget=100)
    assert s["pct_reached_true_mastery"] == 50.0
    assert s["mean_items_to_true_mastery_censored"] == 55.0
    assert s["mean_items_among_reached"] == 10
    assert s["observed_success_rate"] is None


@pytest.fixture(scope="module")
def comparison(graph, ibs, true_params):
    factory = lambda: make_learners(40, graph, true_params, seed=11)  # noqa: E731
    return compare_policies(factory, graph, ibs, true_params, budget=300)


def test_compare_has_both(comparison):
    assert set(comparison["summary"]) == {"adaptive_bkt", "fixed_sequence"}


def test_adaptive_fewer_items(comparison):
    s = comparison["summary"]
    assert s["adaptive_bkt"]["mean_items_to_true_mastery_censored"] < \
        s["fixed_sequence"]["mean_items_to_true_mastery_censored"]


def test_adaptive_reaches_mastery_more(comparison):
    s = comparison["summary"]
    assert s["adaptive_bkt"]["pct_reached_true_mastery"] >= s["fixed_sequence"]["pct_reached_true_mastery"]


def test_adaptive_success_near_target(comparison):
    rate = comparison["summary"]["adaptive_bkt"]["observed_success_rate"]
    assert 0.6 < rate < 0.85


def test_adaptive_uses_review(comparison):
    reasons = {}
    for r in comparison["raw"]["adaptive_bkt"]:
        for k, v in r["reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    assert reasons.get("spaced_review", 0) > 0
    assert reasons.get("frontier", 0) > 0


def test_same_learner_cohort_both_policies(comparison):
    a = [r["learner_id"] for r in comparison["raw"]["adaptive_bkt"]]
    b = [r["learner_id"] for r in comparison["raw"]["fixed_sequence"]]
    assert a == b
