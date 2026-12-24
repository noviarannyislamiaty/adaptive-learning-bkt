"""Teacher dashboard (mastery heatmap PNG) and summary chart."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402

# single-hue sequential blue ramp, light -> dark
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"


def mastery_matrix(reports: Sequence[Dict]) -> tuple:
    skills = [s["skill"] for s in reports[0]["skills"]]
    students = [r["student_id"] for r in reports]
    M = np.array([[s["p_known"] for s in r["skills"]] for r in reports])
    return students, skills, M


def mastery_heatmap(reports: Sequence[Dict], path: str | Path, threshold: float = 0.95,
                    title: str = "Mastery by student and skill") -> Path:
    if not reports:
        raise ValueError("no reports to plot")
    students, skills, M = mastery_matrix(reports)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig_h = max(4.0, 0.32 * len(students) + 2.4)
    fig, ax = plt.subplots(figsize=(12, fig_h), dpi=130)
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(skills)))
    ax.set_xticklabels(skills, rotation=40, ha="right", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(students)))
    ax.set_yticklabels(students, fontsize=8, color=TEXT)
    # outline mastered cells instead of colour-only encoding
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] >= threshold:
                ax.text(j, i, "\u2713", ha="center", va="center", fontsize=8, color="white")
    ax.set_xticks(np.arange(-.5, len(skills), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(students), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Estimated P(known)", color=TEXT, fontsize=9)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.005, f"\u2713 = mastered (P(known) \u2265 {threshold}). Simulated learners; "
             "fictional company (BrightPath Tutoring).", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    return p


def items_to_mastery_chart(raw: Dict[str, List[Dict]], budget: int, path: str | Path) -> Path:
    """Two horizontal box plots (one per policy) of items-to-true-mastery (censored at budget)."""
    names = list(raw)
    data = [[r["items_to_true_mastery"] if r["items_to_true_mastery"] is not None else budget
             for r in raw[n]] for n in names]
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=130)
    bp = ax.boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#9dc8f7")
        patch.set_edgecolor("#1757ac")
    for k in ("whiskers", "caps", "medians"):
        for line in bp[k]:
            line.set_color("#1757ac")
            line.set_linewidth(2 if k == "medians" else 1.2)
    ax.set_yticks(range(1, len(names) + 1))
    ax.set_yticklabels([n.replace("_", " ") for n in names], color=TEXT)
    for i, d in enumerate(data, start=1):
        ax.text(np.median(d), i + 0.33, f"median {np.median(d):.0f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xlabel(f"Practice items until all 12 skills truly known (censored at {budget})", color=TEXT)
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Items to mastery: adaptive BKT vs fixed sequence (simulated learners)",
                 loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    return p
