import numpy as np
import pytest

from adaptive_bkt.bkt import (PARAM_BOUNDS, BKTModel, BKTParams, _batched_estep, _forward_backward,
                              _pad, batched_log_likelihood, fit_em, fit_grid, fit_skill,
                              log_likelihood)


def simulate_bkt(p, n_seq, length, seed=0):
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n_seq):
        known = rng.random() < p.p_init
        s = []
        for _ in range(length):
            s.append(int(rng.random() < ((1 - p.p_slip) if known else p.p_guess)))
            if not known and rng.random() < p.p_learn:
                known = True
        seqs.append(s)
    return seqs


def test_params_reject_out_of_range():
    with pytest.raises(ValueError):
        BKTParams(p_init=1.2)


def test_params_reject_negative():
    with pytest.raises(ValueError):
        BKTParams(p_slip=-0.1)


def test_params_reject_nan():
    with pytest.raises(ValueError):
        BKTParams(p_guess=float("nan"))


def test_clipped_respects_bounds():
    p = BKTParams(0.99, 0.9, 0.8, 0.7).clipped()
    for k, (lo, hi) in PARAM_BOUNDS.items():
        assert lo <= getattr(p, k) <= hi


def test_degenerate_detection():
    assert BKTParams(p_guess=0.6, p_slip=0.5).is_degenerate()
    assert not BKTParams(p_guess=0.2, p_slip=0.1).is_degenerate()


def test_bounds_prevent_degeneracy():
    hi_g = PARAM_BOUNDS["p_guess"][1]
    hi_s = PARAM_BOUNDS["p_slip"][1]
    assert hi_g + hi_s < 1.0


def test_dict_roundtrip(params):
    assert BKTParams.from_dict(params.to_dict()) == params


def test_p_correct_extremes(params):
    m = BKTModel(params)
    assert m.p_correct(0.0) == pytest.approx(params.p_guess)
    assert m.p_correct(1.0) == pytest.approx(1 - params.p_slip)


def test_correct_answer_raises_mastery(params):
    m = BKTModel(params)
    assert m.posterior(0.3, True) > 0.3


def test_wrong_answer_lowers_posterior(params):
    m = BKTModel(params)
    assert m.posterior(0.6, False) < 0.6


def test_update_includes_learning(params):
    m = BKTModel(params)
    post = m.posterior(0.4, False)
    assert m.update(0.4, False) == pytest.approx(post + (1 - post) * params.p_learn)


def test_update_known_stays_known(params):
    assert BKTModel(params).update(1.0, False) == pytest.approx(1.0)


def test_posterior_hand_computed():
    p = BKTParams(0.5, 0.0, 0.2, 0.1)
    # correct: 0.5*0.9 / (0.45 + 0.5*0.2) = 0.45/0.55
    assert BKTModel(p).posterior(0.5, True) == pytest.approx(0.45 / 0.55)


def test_update_bounded(params):
    m = BKTModel(params)
    pk = params.p_init
    for r in [1, 0, 1, 1, 0, 0, 1] * 5:
        pk = m.update(pk, bool(r))
        assert 0.0 <= pk <= 1.0


def test_trace_shapes(params):
    preds, knowns = BKTModel(params).trace([1, 0, 1, 1])
    assert preds.shape == (4,) and knowns.shape == (4,)


def test_trace_first_prediction_uses_prior(params):
    preds, _ = BKTModel(params).trace([1])
    assert preds[0] == pytest.approx(BKTModel(params).p_correct(params.p_init))


def test_trace_mastery_increases_with_all_correct(params):
    _, knowns = BKTModel(params).trace([1] * 8)
    assert np.all(np.diff(knowns) > 0)


def test_log_likelihood_negative(params):
    assert log_likelihood(params, [[1, 0, 1], [0, 0]]) < 0


def test_log_likelihood_matches_forward_backward(params):
    seq = np.array([0, 1, 1, 0, 1, 1, 1])
    _, _, ll = _forward_backward(seq, params)
    assert ll == pytest.approx(log_likelihood(params, [seq]), rel=1e-9)


def test_batched_ll_matches_loop(params):
    seqs = simulate_bkt(params, 30, 9, seed=2) + [[1], [0, 1, 0]]
    obs, mask = _pad([np.asarray(s) for s in seqs])
    assert batched_log_likelihood(obs, mask, params) == pytest.approx(log_likelihood(params, seqs))


def test_batched_estep_matches_single(params):
    seqs = [np.array([0, 1, 1, 0, 1]), np.array([1, 1]), np.array([0, 0, 0, 1])]
    obs, mask = _pad(seqs)
    gamma, xi, ll = _batched_estep(obs, mask, params)
    tot_xi = np.zeros((2, 2))
    tot_ll = 0
    for i, s in enumerate(seqs):
        g, x, l = _forward_backward(s, params)
        assert np.allclose(gamma[i, :len(s)], g)
        tot_xi += x
        tot_ll += l
    assert np.allclose(xi, tot_xi)
    assert ll == pytest.approx(tot_ll)


def test_pad_mask():
    obs, mask = _pad([np.array([1, 0, 1]), np.array([1])])
    assert obs.shape == (2, 3)
    assert mask.tolist() == [[True, True, True], [True, False, False]]


def test_gamma_rows_sum_to_one(params):
    g, _, _ = _forward_backward(np.array([1, 0, 1, 1]), params)
    assert np.allclose(g.sum(1), 1.0)


def test_fit_em_recovers_params():
    true = BKTParams(0.25, 0.2, 0.15, 0.08)
    seqs = simulate_bkt(true, 600, 12, seed=4)
    fit, info = fit_em(seqs, max_iter=200)
    assert abs(fit.p_guess - true.p_guess) < 0.05
    assert abs(fit.p_slip - true.p_slip) < 0.05
    assert abs(fit.p_init - true.p_init) < 0.08
    assert abs(fit.p_learn - true.p_learn) < 0.08
    assert info["method"] == "em"


def test_fit_em_ll_monotone():
    true = BKTParams(0.3, 0.15, 0.2, 0.1)
    seqs = simulate_bkt(true, 200, 10, seed=5)
    _, info = fit_em(seqs, init=BKTParams(0.5, 0.3, 0.1, 0.05), max_iter=40, tol=0)
    h = np.array(info["history"])
    assert np.all(np.diff(h) > -1e-6)


def test_fit_em_respects_bounds_on_pathological_data():
    # every answer correct -> unconstrained EM would push guess toward 1
    fit, _ = fit_em([[1] * 10 for _ in range(50)])
    for k, (lo, hi) in PARAM_BOUNDS.items():
        assert lo - 1e-12 <= getattr(fit, k) <= hi + 1e-12
    assert not fit.is_degenerate()


def test_fit_em_all_wrong_bounded():
    fit, _ = fit_em([[0] * 8 for _ in range(40)])
    assert fit.p_slip <= PARAM_BOUNDS["p_slip"][1] + 1e-12
    assert not fit.is_degenerate()


def test_fit_em_empty_raises():
    with pytest.raises(ValueError):
        fit_em([[]])


def test_fit_em_single_response_sequences():
    fit, _ = fit_em([[1], [0], [1], [1]])
    assert isinstance(fit, BKTParams)


def test_fit_grid_finds_reasonable_fit():
    true = BKTParams(0.3, 0.2, 0.15, 0.1)
    seqs = simulate_bkt(true, 300, 10, seed=6)
    fit, info = fit_grid(seqs, steps=6)
    assert info["candidates"] == 6 ** 4
    assert abs(fit.p_guess - true.p_guess) < 0.1
    assert abs(fit.p_slip - true.p_slip) < 0.1


def test_fit_grid_ll_is_max_over_grid():
    seqs = simulate_bkt(BKTParams(0.3, 0.2, 0.15, 0.1), 50, 6, seed=7)
    fit, info = fit_grid(seqs, steps=3)
    assert info["log_likelihood"] == pytest.approx(log_likelihood(fit, seqs))
    other = BKTParams(*(PARAM_BOUNDS[k][0] for k in ("p_init", "p_learn", "p_guess", "p_slip")))
    assert info["log_likelihood"] >= log_likelihood(other, seqs) - 1e-9


def test_fit_grid_bad_steps():
    with pytest.raises(ValueError):
        fit_grid([[1, 0]], steps=1)


def test_fit_grid_empty():
    with pytest.raises(ValueError):
        fit_grid([])


def test_fit_skill_dispatch():
    seqs = simulate_bkt(BKTParams(), 40, 6, seed=8)
    assert fit_skill(seqs, method="em")[1]["method"] == "em"
    assert fit_skill(seqs, method="grid", steps=3)[1]["method"] == "grid"
    with pytest.raises(ValueError):
        fit_skill(seqs, method="sgd")


def test_em_beats_or_matches_coarse_grid():
    seqs = simulate_bkt(BKTParams(0.2, 0.2, 0.2, 0.1), 200, 10, seed=9)
    _, em = fit_skill(seqs, method="em")
    _, gr = fit_grid(seqs, steps=4)
    assert em["log_likelihood"] >= gr["log_likelihood"] - 1e-6
