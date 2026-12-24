"""Adaptive learning engine: Bayesian Knowledge Tracing + prerequisite skill graph."""

from .bkt import BKTParams, BKTModel, fit_em, fit_grid, PARAM_BOUNDS
from .skills import SkillGraph, default_skill_graph
from .policy import AdaptivePolicy, FixedSequencePolicy, PolicyConfig
from .engine import AdaptiveEngine

__all__ = [
    "BKTParams", "BKTModel", "fit_em", "fit_grid", "PARAM_BOUNDS",
    "SkillGraph", "default_skill_graph",
    "AdaptivePolicy", "FixedSequencePolicy", "PolicyConfig",
    "AdaptiveEngine",
]
__version__ = "1.0.0"
