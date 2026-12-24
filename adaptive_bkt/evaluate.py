"""Fitting per skill and next-response prediction metrics (AUC / RMSE)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .bkt import BKTModel, BKTParams, fit_skill
from .datagen import sequences_by_skill


def fit_all_skills(train: pd.DataFrame, method: str = "em", **kw) -> Dict[str, Dict]:
    out = {}
    for skill, seqs in sequences_by_skill(train).items():
        params, info = fit_skill(seqs, method=method, **kw)
        out[skill] = {"params": params, "info": {k: v for k, v in info.items() if k != "history"}}
    return out


def predict_bkt(df: pd.DataFrame, params: Dict[str, BKTParams]) -> pd.DataFrame:
    """Sequential one-step-ahead prediction: P(correct) before each response."""
    df = df.sort_values(["learner_id", "order"]).copy()
    preds = np.zeros(len(df))
    state: Dict[tuple, float] = {}
    for i, r in enumerate(df.itertuples(index=False)):
        key = (r.learner_id, r.skill)
        model = BKTModel(params[r.skill])
        pk = state.get(key, params[r.skill].p_init)
        preds[i] = model.p_correct(pk)
        state[key] = model.update(pk, bool(r.correct))
    df["p_bkt"] = preds
    return df


def rmse(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def safe_auc(y, p) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def accuracy(y, p, thr: float = 0.5) -> float:
    return float(np.mean((np.asarray(p) >= thr).astype(int) == np.asarray(y)))


def evaluate_prediction(train: pd.DataFrame, test: pd.DataFrame, fitted: Dict[str, BKTParams],
                        true_params: Dict[str, BKTParams] | None = None) -> Dict[str, Dict]:
    pred = predict_bkt(test, fitted)
    y = pred["correct"].to_numpy()
    global_mean = float(train["correct"].mean())
    skill_mean = train.groupby("skill")["correct"].mean()
    p_major = np.full(len(y), global_mean)
    p_skill = pred["skill"].map(skill_mean).fillna(global_mean).to_numpy()
    res = {
        "bkt_fitted": {"auc": safe_auc(y, pred["p_bkt"]), "rmse": rmse(y, pred["p_bkt"]),
                       "accuracy": accuracy(y, pred["p_bkt"])},
        "majority_global_mean": {"auc": safe_auc(y, p_major), "rmse": rmse(y, p_major),
                                 "accuracy": accuracy(y, p_major)},
        "per_skill_mean": {"auc": safe_auc(y, p_skill), "rmse": rmse(y, p_skill),
                           "accuracy": accuracy(y, p_skill)},
    }
    if true_params is not None:
        po = predict_bkt(test, true_params)["p_bkt"]
        res["bkt_true_params_oracle"] = {"auc": safe_auc(y, po), "rmse": rmse(y, po),
                                         "accuracy": accuracy(y, po)}
    res["_n_test_responses"] = int(len(y))
    return res


def parameter_recovery(fitted: Dict[str, BKTParams], true: Dict[str, BKTParams]) -> Dict[str, float]:
    errs = {k: [] for k in ("p_init", "p_learn", "p_guess", "p_slip")}
    for s in fitted:
        for k in errs:
            errs[k].append(abs(getattr(fitted[s], k) - getattr(true[s], k)))
    return {f"mae_{k}": float(np.mean(v)) for k, v in errs.items()}
