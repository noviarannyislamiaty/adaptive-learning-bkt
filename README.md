# Adaptive Learning Engine with Bayesian Knowledge Tracing

An adaptive practice engine for an online math app: per-skill Bayesian Knowledge Tracing (BKT),
a prerequisite skill graph for fractions, decimals and percent, a next-item policy, a teacher
dashboard, per-student JSON reports, a CLI and a FastAPI service.

> **Honesty note.** The client is fictional and **every learner is simulated**. All numbers
> below come from running this repository on seeded synthetic data. They show that the
> pipeline works and how the policies compare *under the simulator's assumptions*. They are not
> evidence about real students.

## Client problem (fictional)

**BrightPath Tutoring**, a made-up online tutoring company, runs a math practice app for
grades 5-7. Every student works through the same fixed list of exercises. Strong students
spend time on skills they already know. Weaker students reach percent problems before they
are solid on fractions, get stuck and give up. Teachers have no quick way to see who is stuck
where. BrightPath wanted:

1. a per-student, per-skill mastery estimate updated after every answer,
2. an engine that picks the next exercise (skip what is mastered, respect prerequisites,
   keep success around 70%, bring back old skills for review),
3. evidence that it beats the fixed sequence, measured offline before any rollout,
4. a class heatmap for teachers and a JSON report per student,
5. a small HTTP API the app can call (`/next-item`, `/update`).

## Solution

| Component | File | What it does |
|---|---|---|
| BKT model | `adaptive_bkt/bkt.py` | 4-parameter BKT (`p_init`, `p_learn`, `p_guess`, `p_slip`), posterior update, one-step-ahead prediction, log-likelihood |
| Parameter fitting | `adaptive_bkt/bkt.py` | Baum-Welch **EM** (vectorised forward-backward over padded sequences, 3 random starts) and exhaustive **grid search**. Both are clipped to bounds: guess and slip are at most 0.30, so `guess + slip < 1` always holds and a correct answer can never lower mastery (no degenerate fits) |
| Skill graph | `adaptive_bkt/skills.py` | DAG of 12 skills, from *fraction meaning* to *percent increase/decrease*, with cycle detection, topological order, ancestors and an unlocked frontier |
| Item bank | `adaptive_bkt/items.py` | 12 items per skill with a difficulty value. Harder items lower the guess rate and raise the slip rate |
| Policy | `adaptive_bkt/policy.py` | Adaptive policy: spaced review first (a mastered skill not seen for 25 steps, at most 1 review per 8 items), then the earliest unlocked unmastered skill, then the item whose predicted success is closest to **70%** (not one of the last 3 items). Mastery means P(known) >= 0.95. Stops wheel-spinning: after 12 attempts without mastery it rotates to another unlocked skill. Baseline: a **fixed sequence** in curriculum order, 6 items per skill, cycled |
| Simulator | `adaptive_bkt/simulate.py` | Learners with per-learner parameter noise and a **prerequisite penalty**: a skill is learned 5x slower while its prerequisites are not truly known. Optional forgetting |
| Evaluation | `adaptive_bkt/evaluate.py`, `experiment.py` | AUC/RMSE/accuracy of next-response prediction on held-out learners compared with a majority (global mean) baseline, a per-skill mean baseline and a true-parameter oracle. Items to true mastery for each policy |
| Reports | `adaptive_bkt/report.py`, `engine.py` | Mastery heatmap PNG (student x skill, a check mark on mastered cells), items-to-mastery chart, per-student JSON |
| Interfaces | `adaptive_bkt/cli.py`, `api.py` | CLI and FastAPI (`/next-item`, `/update`, `/report/{id}`, `/skills`, `/health`) |

### Architecture

```
scripts/generate_data.py ──> data/ (skills.json, items.csv, true_params.json,
                                    train_responses.csv, test_responses.csv)
                                  │
                  fit_all_skills (EM | grid, bounded) ──> outputs/fitted_params.json
                                  │
     ┌────────────────────────────┼─────────────────────────────┐
 evaluate_prediction         compare_policies               AdaptiveEngine
 (held-out AUC/RMSE)    (adaptive vs fixed, simulated)   (StudentState per student)
     │                            │                         │          │
 outputs/metrics.json   outputs/items_to_mastery.png    FastAPI     CLI / teacher
                                                    /next-item     dashboard PNG +
                                                    /update        student JSON
```

## How to run

```bash
python3 -m pip install -r requirements.txt     # numpy pandas scipy scikit-learn matplotlib fastapi httpx pytest (+uvicorn to serve)

python3 scripts/run_demo.py                    # data -> fit -> evaluate -> compare -> dashboard (~20 s)
python3 -m adaptive_bkt.cli fit --method grid  # optional: refit with grid search instead of EM
python3 -m adaptive_bkt.cli next-item --student s1 --answers "frac_meaning-05:1,frac_meaning-07:1"
python3 -m adaptive_bkt.cli report    --student s1 --answers "frac_meaning-05:1"
python3 scripts/api_demo.py                    # in-process API session -> outputs/api_demo_session.json

uvicorn "adaptive_bkt.api:create_app" --factory --port 8000
curl -X POST localhost:8000/next-item -H 'content-type: application/json' -d '{"student_id":"s1"}'
curl -X POST localhost:8000/update    -H 'content-type: application/json' \
     -d '{"student_id":"s1","item_id":"frac_meaning-05","correct":true}'

python3 -m pytest -q                           # 154 tests
```

## Measured demo results (seed 42, simulated learners)

Data: 400 training learners (67,014 responses) and 150 held-out learners (25,392 responses),
collected with a randomised logging policy. 12 skills, 144 items.

**Next-response prediction on held-out learners**

| Model | AUC | RMSE | Accuracy |
|---|---|---|---|
| BKT, EM-fitted | **0.819** | **0.406** | **0.765** |
| BKT, grid-fitted (8 steps per parameter) | 0.817 | 0.407 | 0.763 |
| BKT with the simulator's true skill params (oracle) | 0.817 | 0.409 | 0.761 |
| Majority / global mean baseline | 0.500 | 0.488 | 0.609 |
| Per-skill mean baseline | 0.601 | 0.481 | 0.622 |

The fitted model matches the oracle because the true parameters are skill averages and the
simulator adds per-learner noise and the prerequisite penalty, so the oracle is not the best
possible BKT fit either.

Parameter recovery, mean absolute error against the true skill parameters (EM): p_init 0.017,
p_learn 0.064, p_guess 0.022, p_slip 0.014. `p_learn` comes out **lower** than the generating value
because the prerequisite penalty slows learning and plain BKT cannot model that.

**Policy comparison: 200 simulated learners, budget 400 items each**

| Policy | Reached true mastery of all 12 skills | Median items to mastery* | Mean items to mastery* | Observed success rate |
|---|---|---|---|---|
| Adaptive BKT | **100%** | **112** | **115.0** | 0.749 |
| Fixed sequence (6 per skill, cycled) | 90% | 240.5 | 246.1 | 0.793 |

\*Censored at 400 for learners who never got there. The adaptive policy also made fewer false
mastery calls (the engine says "mastered" while the simulated learner does not know the skill):
0.165 per learner against 0.395 for the fixed sequence (the baseline's figure comes from running
the same BKT estimator in the background).

Teacher dashboard: 20 simulated students after 60 adaptive items each mastered 6.8 of 12 skills
on average.

![Teacher dashboard](docs/teacher_dashboard.png)
![Items to mastery](docs/items_to_mastery.png)

## Output files

- `outputs/metrics.json`: every number above
- `outputs/fitted_params.json` (EM) and `outputs/fitted_params_grid.json` (grid search)
- `outputs/teacher_dashboard.png` and `outputs/items_to_mastery.png` (copies in `docs/`)
- `outputs/student_reports/STU0001..0020.json`: per-student reports (status, P(known), attempts, accuracy, recommended next skills)
- `outputs/api_demo_session.json`: 25-step `/next-item` -> `/update` transcript for one simulated learner

## What is tested and what is not

There are 154 pytest tests. They cover the BKT maths against hand-computed values, the batched E-step
against a reference single-sequence forward-backward, monotone EM log-likelihood, parameter
recovery on BKT-generated data, bounds on pathological data (all correct or all wrong), grid
search optimality, DAG validation, every policy rule (prerequisite gating, the 70% target,
avoiding recent items, spaced review and its rate limit, rotation when stuck), the simulator, the
engine, the API (including 404/422 cases), the CLI, a small end-to-end pipeline run and the chart
files.

**Not tested or not claimed:**
- Real students. The policy advantage depends on the simulator, especially the prerequisite
  penalty, which matches the policy's assumptions. Real deployments need an A/B test.
- Item difficulties are fixed synthetic values. They are not estimated from data, and BKT fitting ignores them.
- The API keeps state in memory only (no database, no auth, no concurrency control).
- No LLM is used, so no API keys are needed.
