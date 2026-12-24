"""Bayesian Knowledge Tracing (standard 4-parameter model, no forgetting).

Parameters per skill:
    p_init  P(L0)  probability the skill is known before practice
    p_learn P(T)   probability of transitioning unknown -> known after an attempt
    p_guess P(G)   probability of a correct answer while the skill is unknown
    p_slip  P(S)   probability of a wrong answer while the skill is known

Fitting: Baum-Welch EM (forward-backward on the 2-state HMM) or exhaustive
grid search on log-likelihood. Both respect PARAM_BOUNDS, which keep guess and
slip below 0.3 so the model cannot become "degenerate" (e.g. guess > 1 - slip,
where a correct answer would lower the mastery estimate).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "p_init": (0.01, 0.95),
    "p_learn": (0.01, 0.60),
    "p_guess": (0.01, 0.30),
    "p_slip": (0.01, 0.30),
}

_EPS = 1e-12


def _clip(name: str, value: float) -> float:
    lo, hi = PARAM_BOUNDS[name]
    return float(min(max(value, lo), hi))


@dataclass(frozen=True)
class BKTParams:
    p_init: float = 0.2
    p_learn: float = 0.15
    p_guess: float = 0.2
    p_slip: float = 0.1

    def __post_init__(self):
        for name in ("p_init", "p_learn", "p_guess", "p_slip"):
            v = getattr(self, name)
            if not (0.0 <= v <= 1.0) or np.isnan(v):
                raise ValueError(f"{name} must be in [0, 1], got {v}")

    def clipped(self) -> "BKTParams":
        return BKTParams(**{k: _clip(k, v) for k, v in asdict(self).items()})

    def is_degenerate(self) -> bool:
        """True if a correct answer would not raise P(known) (guess + slip >= 1)."""
        return self.p_guess + self.p_slip >= 1.0

    def to_dict(self) -> Dict[str, float]:
        return {k: round(float(v), 6) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "BKTParams":
        return cls(**{k: float(d[k]) for k in ("p_init", "p_learn", "p_guess", "p_slip")})


class BKTModel:
    """Stateless helpers for one skill's BKT parameters."""

    def __init__(self, params: BKTParams):
        self.params = params

    def p_correct(self, p_known: float) -> float:
        p = self.params
        return p_known * (1.0 - p.p_slip) + (1.0 - p_known) * p.p_guess

    def posterior(self, p_known: float, correct: bool) -> float:
        """P(known | observation) before the learning transition."""
        p = self.params
        if correct:
            num = p_known * (1.0 - p.p_slip)
            den = num + (1.0 - p_known) * p.p_guess
        else:
            num = p_known * p.p_slip
            den = num + (1.0 - p_known) * (1.0 - p.p_guess)
        return float(num / max(den, _EPS))

    def update(self, p_known: float, correct: bool) -> float:
        """Posterior after observing a response, followed by the learning step."""
        post = self.posterior(p_known, correct)
        return float(post + (1.0 - post) * self.params.p_learn)

    def trace(self, responses: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (predicted P(correct) before each response, P(known) after each)."""
        p_known = self.params.p_init
        preds, knowns = [], []
        for r in responses:
            preds.append(self.p_correct(p_known))
            p_known = self.update(p_known, bool(r))
            knowns.append(p_known)
        return np.array(preds), np.array(knowns)

    def log_likelihood(self, sequences: Iterable[Sequence[int]]) -> float:
        ll = 0.0
        for seq in sequences:
            preds, _ = self.trace(seq)
            obs = np.asarray(seq, dtype=float)
            preds = np.clip(preds, _EPS, 1 - _EPS)
            ll += float(np.sum(obs * np.log(preds) + (1 - obs) * np.log(1 - preds)))
        return ll


def log_likelihood(params: BKTParams, sequences: Iterable[Sequence[int]]) -> float:
    return BKTModel(params).log_likelihood(sequences)


def _forward_backward(seq: np.ndarray, p: BKTParams):
    """Scaled forward-backward for a 2-state HMM (0=unknown, 1=known)."""
    n = len(seq)
    A = np.array([[1 - p.p_learn, p.p_learn], [0.0, 1.0]])
    # emission prob of observation given state
    B = np.where(seq[:, None] == 1,
                 np.array([p.p_guess, 1 - p.p_slip])[None, :],
                 np.array([1 - p.p_guess, p.p_slip])[None, :])
    alpha = np.zeros((n, 2))
    scale = np.zeros(n)
    alpha[0] = np.array([1 - p.p_init, p.p_init]) * B[0]
    scale[0] = alpha[0].sum() + _EPS
    alpha[0] /= scale[0]
    for t in range(1, n):
        alpha[t] = (alpha[t - 1] @ A) * B[t]
        scale[t] = alpha[t].sum() + _EPS
        alpha[t] /= scale[t]
    beta = np.ones((n, 2))
    for t in range(n - 2, -1, -1):
        beta[t] = (A @ (B[t + 1] * beta[t + 1])) / scale[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True) + _EPS
    if n > 1:
        x = alpha[:-1, :, None] * A[None, :, :] * (B[1:] * beta[1:])[:, None, :]
        x /= x.sum(axis=(1, 2), keepdims=True) + _EPS
        xi_sum = x.sum(axis=0)
    else:
        xi_sum = np.zeros((2, 2))
    return gamma, xi_sum, float(np.sum(np.log(scale)))


def _pad(seqs: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    T = max(len(x) for x in seqs)
    obs = np.zeros((len(seqs), T), dtype=int)
    mask = np.zeros((len(seqs), T), dtype=bool)
    for i, x in enumerate(seqs):
        obs[i, :len(x)] = x
        mask[i, :len(x)] = True
    return obs, mask


def _batched_estep(obs: np.ndarray, mask: np.ndarray, p: BKTParams):
    """Vectorised scaled forward-backward over all padded sequences.

    Padded steps get emission 1 for both states, so they add nothing to the
    likelihood, and their transitions are masked out of the expected counts."""
    N, T = obs.shape
    A = np.array([[1 - p.p_learn, p.p_learn], [0.0, 1.0]])
    e1 = np.array([p.p_guess, 1 - p.p_slip])
    e0 = np.array([1 - p.p_guess, p.p_slip])
    B = np.where(obs[..., None] == 1, e1, e0)
    B = np.where(mask[..., None], B, 1.0)
    alpha = np.zeros((N, T, 2))
    scale = np.ones((N, T))
    a = np.array([1 - p.p_init, p.p_init])[None, :] * B[:, 0]
    scale[:, 0] = a.sum(1) + _EPS
    alpha[:, 0] = a / scale[:, :1]
    for t in range(1, T):
        a = (alpha[:, t - 1] @ A) * B[:, t]
        scale[:, t] = a.sum(1) + _EPS
        alpha[:, t] = a / scale[:, t:t + 1]
    beta = np.ones((N, T, 2))
    for t in range(T - 2, -1, -1):
        beta[:, t] = ((B[:, t + 1] * beta[:, t + 1]) @ A.T) / scale[:, t + 1:t + 2]
    gamma = alpha * beta
    gamma /= gamma.sum(-1, keepdims=True) + _EPS
    if T > 1:
        x = alpha[:, :-1, :, None] * A[None, None] * (B[:, 1:] * beta[:, 1:])[:, :, None, :]
        x /= x.sum(axis=(2, 3), keepdims=True) + _EPS
        x *= mask[:, 1:, None, None]
        xi = x.sum(axis=(0, 1))
    else:
        xi = np.zeros((2, 2))
    ll = float(np.sum(np.log(scale)))
    return gamma, xi, ll


def batched_log_likelihood(obs: np.ndarray, mask: np.ndarray, p: BKTParams) -> float:
    """Forward-only log-likelihood over padded sequences (equals BKTModel.log_likelihood)."""
    N, T = obs.shape
    pk = np.full(N, p.p_init)
    ll = 0.0
    for t in range(T):
        pc = np.clip(pk * (1 - p.p_slip) + (1 - pk) * p.p_guess, _EPS, 1 - _EPS)
        o = obs[:, t]
        mk = mask[:, t]
        ll += float(np.sum(np.where(mk, np.where(o == 1, np.log(pc), np.log(1 - pc)), 0.0)))
        post = np.where(o == 1, pk * (1 - p.p_slip) / pc, pk * p.p_slip / (1 - pc))
        nxt = post + (1 - post) * p.p_learn
        pk = np.where(mk, nxt, pk)
    return ll


def fit_em(sequences: Sequence[Sequence[int]], init: BKTParams | None = None,
           max_iter: int = 100, tol: float = 1e-5) -> Tuple[BKTParams, Dict]:
    """Fit BKT parameters with Baum-Welch EM, clipping to PARAM_BOUNDS each step."""
    seqs = [np.asarray(s, dtype=int) for s in sequences if len(s) > 0]
    if not seqs:
        raise ValueError("fit_em needs at least one non-empty sequence")
    obs, mask = _pad(seqs)
    m = mask.astype(float)
    p = (init or BKTParams()).clipped()
    history: List[float] = []
    for it in range(max_iter):
        gamma, xi, ll = _batched_estep(obs, mask, p)
        history.append(ll)
        g0 = gamma[..., 0] * m
        g1 = gamma[..., 1] * m
        new = BKTParams(
            p_init=_clip("p_init", float(gamma[:, 0, 1].mean())),
            p_learn=_clip("p_learn", xi[0, 1] / max(xi[0, 0] + xi[0, 1], _EPS)),
            p_guess=_clip("p_guess", float((g0 * (obs == 1)).sum() / max(g0.sum(), _EPS))),
            p_slip=_clip("p_slip", float((g1 * (obs == 0)).sum() / max(g1.sum(), _EPS))),
        )
        delta = max(abs(a - b) for a, b in zip(asdict(new).values(), asdict(p).values()))
        p = new
        if delta < tol:
            break
    final_ll = log_likelihood(p, seqs)
    return p, {"iterations": it + 1, "log_likelihood": final_ll, "history": history,
               "method": "em"}


def fit_grid(sequences: Sequence[Sequence[int]], steps: int = 8) -> Tuple[BKTParams, Dict]:
    """Exhaustive grid search over the bounded parameter box (steps^4 candidates)."""
    seqs = [np.asarray(s, dtype=int) for s in sequences if len(s) > 0]
    if not seqs:
        raise ValueError("fit_grid needs at least one non-empty sequence")
    if steps < 2:
        raise ValueError("steps must be >= 2")
    obs, mask = _pad(seqs)
    grids = {k: np.linspace(lo, hi, steps) for k, (lo, hi) in PARAM_BOUNDS.items()}
    best, best_ll = None, -np.inf
    for a in grids["p_init"]:
        for b in grids["p_learn"]:
            for g in grids["p_guess"]:
                for s in grids["p_slip"]:
                    cand = BKTParams(float(a), float(b), float(g), float(s))
                    ll = batched_log_likelihood(obs, mask, cand)
                    if ll > best_ll:
                        best, best_ll = cand, ll
    return best, {"log_likelihood": best_ll, "candidates": steps ** 4, "method": "grid"}


def fit_skill(sequences: Sequence[Sequence[int]], method: str = "em", **kw):
    if method == "em":
        # multi-start EM, keep the best log-likelihood
        starts = [BKTParams(0.2, 0.15, 0.2, 0.1), BKTParams(0.5, 0.3, 0.1, 0.05),
                  BKTParams(0.1, 0.05, 0.25, 0.2)]
        results = [fit_em(sequences, init=s, **kw) for s in starts]
        return max(results, key=lambda r: r[1]["log_likelihood"])
    if method == "grid":
        return fit_grid(sequences, **kw)
    raise ValueError(f"unknown fit method: {method}")
