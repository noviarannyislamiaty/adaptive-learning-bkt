import json

import numpy as np
import pandas as pd
import pytest

from adaptive_bkt.bkt import BKTParams
from adaptive_bkt.datagen import (COLUMNS, generate_dataset, generate_logs, load_graph, load_items,
                                  load_params, sequences_by_skill)
from adaptive_bkt.items import Item
from adaptive_bkt.simulate import SimulatedLearner, default_true_params, make_learners


def test_true_params_cover_graph(graph, true_params):
    assert set(true_params) == set(graph.skills)


def test_true_params_valid(true_params):
    for p in true_params.values():
        assert not p.is_degenerate()
        assert 0 < p.p_learn < 1


def test_deeper_skills_start_less_known(graph):
    tp = default_true_params(graph, seed=0)
    assert np.mean([tp[s].p_init for s in graph.skills if graph.depth(s) == 0]) > \
        np.mean([tp[s].p_init for s in graph.skills if graph.depth(s) >= 3])


def test_make_learners_count_and_ids(graph, true_params):
    L = make_learners(5, graph, true_params, seed=1, prefix="X")
    assert [l.learner_id for l in L] == ["X0001", "X0002", "X0003", "X0004", "X0005"]


def test_make_learners_reproducible(graph, true_params):
    a = make_learners(4, graph, true_params, seed=2)
    b = make_learners(4, graph, true_params, seed=2)
    assert [x.known for x in a] == [x.known for x in b]


def test_learner_learns_eventually(graph, true_params, ibs):
    L = make_learners(1, graph, true_params, seed=3)[0]
    for s in graph.skills:
        for _ in range(200):
            L.attempt(ibs[s][0])
    assert L.all_known()


def test_known_learner_mostly_correct(graph, ibs):
    p = {s: BKTParams(0.99, 0.2, 0.1, 0.05) for s in graph.skills}
    L = SimulatedLearner("k", p, graph, np.random.default_rng(0), known={s: True for s in graph.skills})
    item = Item("t", "frac_meaning", 0.0)
    acc = np.mean([L.attempt(item) for _ in range(500)])
    assert acc > 0.9


def test_unknown_learner_guess_rate(graph):
    p = {s: BKTParams(0.0, 0.0, 0.2, 0.1) for s in graph.skills}
    L = SimulatedLearner("u", p, graph, np.random.default_rng(1), known={s: False for s in graph.skills})
    acc = np.mean([L.attempt(Item("t", "frac_meaning", 0.0)) for _ in range(2000)])
    assert 0.16 < acc < 0.24
    assert not L.known["frac_meaning"]


def test_prereq_penalty_slows_learning(graph):
    def attempts_needed(penalty, seed):
        p = {s: BKTParams(0.0, 0.3, 0.2, 0.1) for s in graph.skills}
        L = SimulatedLearner("p", p, graph, np.random.default_rng(seed), prereq_penalty=penalty,
                             known={s: False for s in graph.skills})
        n = 0
        while not L.known["frac_equiv"]:
            L.attempt(Item("t", "frac_equiv", 0.0))
            n += 1
        return n
    slow = np.mean([attempts_needed(0.1, s) for s in range(60)])
    fast = np.mean([attempts_needed(1.0, s) for s in range(60)])
    assert slow > 2 * fast


def test_forgetting(graph):
    p = {s: BKTParams(1.0, 0.0, 0.2, 0.1) for s in graph.skills}
    L = SimulatedLearner("f", p, graph, np.random.default_rng(0), p_forget=1.0,
                         known={s: True for s in graph.skills})
    L.attempt(Item("t", "frac_meaning", 0.0))
    assert not L.known["frac_meaning"]


def test_generate_logs_columns(graph, true_params, ibs):
    df = generate_logs(make_learners(3, graph, true_params, seed=4), ibs, seed=0)
    assert list(df.columns) == COLUMNS
    assert set(df["correct"].unique()) <= {0, 1}


def test_logs_order_increasing(graph, true_params, ibs):
    df = generate_logs(make_learners(2, graph, true_params, seed=5), ibs, seed=0)
    for _, g in df.groupby("learner_id"):
        assert g["order"].is_monotonic_increasing


def test_logs_length_bounds(graph, true_params, ibs):
    df = generate_logs(make_learners(2, graph, true_params, seed=6), ibs, seed=0,
                       min_items=3, max_items=3, passes=1)
    assert len(df) == 2 * 3 * len(graph.skills)


def test_sequences_by_skill(graph, true_params, ibs):
    df = generate_logs(make_learners(4, graph, true_params, seed=7), ibs, seed=0)
    seqs = sequences_by_skill(df)
    assert set(seqs) == set(graph.skills)
    assert all(len(v) == 4 for v in seqs.values())
    assert sum(len(s) for v in seqs.values() for s in v) == len(df)


def test_generate_dataset_files(small_ds):
    d, ds = small_ds
    for f in ["skills.json", "items.csv", "true_params.json", "train_responses.csv", "test_responses.csv"]:
        assert (d / f).exists()


def test_train_test_disjoint(small_ds):
    _, ds = small_ds
    assert not set(ds["train"]["learner_id"]) & set(ds["test"]["learner_id"])


def test_dataset_loaders_roundtrip(small_ds):
    d, ds = small_ds
    assert load_graph(d / "skills.json").skills == ds["graph"].skills
    assert load_items(d / "items.csv") == ds["bank"]
    lp = load_params(d / "true_params.json")
    assert set(lp) == set(ds["true_params"])


def test_dataset_reproducible(tmp_path):
    a = generate_dataset(tmp_path / "a", n_train=10, n_test=5, seed=9)
    b = generate_dataset(tmp_path / "b", n_train=10, n_test=5, seed=9)
    pd.testing.assert_frame_equal(a["train"], b["train"])


def test_shipped_data_present():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "data"
    df = pd.read_csv(root / "train_responses.csv")
    assert len(df) > 10000
    assert json.loads((root / "skills.json").read_text())["skills"]
