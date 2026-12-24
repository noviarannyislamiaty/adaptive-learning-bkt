"""Command line interface.

    python -m adaptive_bkt.cli demo              # full pipeline -> data/ and outputs/
    python -m adaptive_bkt.cli generate          # synthetic data only
    python -m adaptive_bkt.cli fit --method grid # fit BKT per skill from data/train_responses.csv
    python -m adaptive_bkt.cli next-item --student S1 --answers "frac_meaning-03:1,frac_meaning-05:0"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .datagen import generate_dataset, load_graph, load_items, load_params
from .engine import AdaptiveEngine
from .evaluate import fit_all_skills
from .pipeline import run_demo

ROOT = Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="adaptive_bkt", description="Adaptive learning engine (BKT)")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n-train", type=int, default=400)
    g.add_argument("--n-test", type=int, default=150)
    g.add_argument("--seed", type=int, default=42)
    f = sub.add_parser("fit")
    f.add_argument("--method", choices=["em", "grid"], default="em")
    d = sub.add_parser("demo")
    d.add_argument("--n-train", type=int, default=400)
    d.add_argument("--n-test", type=int, default=150)
    d.add_argument("--n-sim", type=int, default=200)
    d.add_argument("--budget", type=int, default=400)
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--method", choices=["em", "grid"], default="em")
    n = sub.add_parser("next-item")
    n.add_argument("--student", required=True)
    n.add_argument("--answers", default="", help="comma list item_id:0|1 already answered")
    r = sub.add_parser("report")
    r.add_argument("--student", required=True)
    r.add_argument("--answers", default="")
    return ap


def _engine(args) -> AdaptiveEngine:
    dd, od = Path(args.data_dir), Path(args.out_dir)
    return AdaptiveEngine(load_graph(dd / "skills.json"), load_items(dd / "items.csv"),
                          load_params(od / "fitted_params.json"))


def _replay(engine: AdaptiveEngine, student: str, answers: str):
    for tok in [t for t in answers.split(",") if t.strip()]:
        item, _, val = tok.strip().rpartition(":")
        if val not in ("0", "1") or not item:
            raise SystemExit(f"bad answer token: {tok!r} (expected item_id:0|1)")
        engine.update(student, item, val == "1")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "generate":
        ds = generate_dataset(args.data_dir, args.n_train, args.n_test, args.seed)
        print(json.dumps({"train_rows": len(ds["train"]), "test_rows": len(ds["test"])}))
    elif args.cmd == "fit":
        train = pd.read_csv(Path(args.data_dir) / "train_responses.csv")
        fitted = fit_all_skills(train, method=args.method)
        out = {s: v["params"].to_dict() for s, v in fitted.items()}
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.out_dir) / "fitted_params.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))
    elif args.cmd == "demo":
        m = run_demo(args.data_dir, args.out_dir, n_train=args.n_train, n_test=args.n_test,
                     n_sim=args.n_sim, budget=args.budget, seed=args.seed, method=args.method)
        print(json.dumps({"prediction": m["prediction"], "policy_comparison": m["policy_comparison"]}, indent=2))
    elif args.cmd in ("next-item", "report"):
        eng = _engine(args)
        _replay(eng, args.student, args.answers)
        out = eng.next_item(args.student) if args.cmd == "next-item" else eng.report(args.student)
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
