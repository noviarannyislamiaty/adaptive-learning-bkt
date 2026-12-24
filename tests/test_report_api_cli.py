import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from adaptive_bkt.api import create_app, default_engine
from adaptive_bkt.bkt import BKTParams
from adaptive_bkt.cli import build_parser, main
from adaptive_bkt.engine import AdaptiveEngine
from adaptive_bkt.experiment import run_learner
from adaptive_bkt.pipeline import run_demo
from adaptive_bkt.policy import AdaptivePolicy, FixedSequencePolicy
from adaptive_bkt.report import items_to_mastery_chart, mastery_heatmap, mastery_matrix
from adaptive_bkt.simulate import make_learners

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def eng(graph, bank):
    return AdaptiveEngine(graph, bank, {s: BKTParams(0.2, 0.2, 0.2, 0.1) for s in graph.skills})


@pytest.fixture
def client(eng):
    return TestClient(create_app(eng))


def test_mastery_matrix(eng):
    reps = [eng.report("a"), eng.report("b")]
    students, skills, M = mastery_matrix(reps)
    assert students == ["a", "b"] and M.shape == (2, 12)


def test_heatmap_png(eng, tmp_path):
    for _ in range(10):
        nx = eng.next_item("a")
        eng.update("a", nx["item_id"], True)
    p = mastery_heatmap([eng.report("a"), eng.report("b")], tmp_path / "h.png")
    with Image.open(p) as im:
        assert im.format == "PNG" and im.size[0] > 500


def test_heatmap_empty_raises(tmp_path):
    with pytest.raises(ValueError):
        mastery_heatmap([], tmp_path / "x.png")


def test_items_chart_png(graph, ibs, true_params, tmp_path):
    raw = {}
    for pol in (AdaptivePolicy(graph, ibs, true_params), FixedSequencePolicy(graph, ibs)):
        raw[pol.name] = [run_learner(L, pol, true_params, budget=60)
                         for L in make_learners(3, graph, true_params, seed=2)]
    p = items_to_mastery_chart(raw, 60, tmp_path / "c.png")
    assert p.exists() and p.stat().st_size > 1000


def test_api_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["skills"] == 12


def test_api_skills(client):
    assert len(client.get("/skills").json()["skills"]) == 12


def test_api_next_item(client):
    r = client.post("/next-item", json={"student_id": "s1"})
    assert r.status_code == 200
    assert r.json()["skill"] in ("frac_meaning", "dec_place_value")


def test_api_update_and_report(client):
    nx = client.post("/next-item", json={"student_id": "s2"}).json()
    up = client.post("/update", json={"student_id": "s2", "item_id": nx["item_id"], "correct": True})
    assert up.status_code == 200 and up.json()["p_known_after"] > up.json()["p_known_before"]
    rep = client.get("/report/s2")
    assert rep.status_code == 200 and rep.json()["items_attempted"] == 1


def test_api_update_unknown_item_404(client):
    r = client.post("/update", json={"student_id": "s", "item_id": "bogus", "correct": True})
    assert r.status_code == 404


def test_api_validation_error(client):
    assert client.post("/update", json={"student_id": "s"}).status_code == 422
    assert client.post("/next-item", json={"student_id": ""}).status_code == 422


def test_api_report_unknown_404(client):
    assert client.get("/report/nobody").status_code == 404


def test_api_loop_masters_first_skill(client):
    mastered = False
    for _ in range(20):
        nx = client.post("/next-item", json={"student_id": "loop"}).json()
        up = client.post("/update", json={"student_id": "loop", "item_id": nx["item_id"], "correct": True}).json()
        mastered = mastered or up["newly_mastered"]
    assert mastered


def test_default_engine_from_shipped_files():
    e = default_engine()
    assert len(e.bank) == 144


def test_default_engine_missing_params(tmp_path):
    with pytest.raises(FileNotFoundError):
        default_engine(params_path=tmp_path / "none.json")


def test_cli_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_cli_next_item(capsys):
    assert main(["next-item", "--student", "cli1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["student_id"] == "cli1"


def test_cli_next_item_with_answers(capsys):
    main(["report", "--student", "cli2", "--answers", "frac_meaning-01:1,frac_meaning-02:1"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["items_attempted"] == 2


def test_cli_bad_answer_token():
    with pytest.raises(SystemExit):
        main(["next-item", "--student", "x", "--answers", "frac_meaning-01:yes"])


def test_cli_generate_and_fit(tmp_path, capsys):
    d, o = str(tmp_path / "d"), str(tmp_path / "o")
    main(["--data-dir", d, "--out-dir", o, "generate", "--n-train", "30", "--n-test", "10"])
    assert json.loads(capsys.readouterr().out)["train_rows"] > 0
    main(["--data-dir", d, "--out-dir", o, "fit"])
    capsys.readouterr()
    assert len(json.loads((tmp_path / "o" / "fitted_params.json").read_text())) == 12


def test_run_demo_small(tmp_path):
    m = run_demo(tmp_path / "d", tmp_path / "o", n_train=40, n_test=20, n_sim=10, budget=150,
                 n_dashboard=4, dashboard_steps=15, seed=3)
    assert (tmp_path / "o" / "teacher_dashboard.png").exists()
    assert (tmp_path / "o" / "items_to_mastery.png").exists()
    assert len(list((tmp_path / "o" / "student_reports").glob("*.json"))) == 4
    assert set(m["policy_comparison"]) == {"adaptive_bkt", "fixed_sequence"}
    assert json.loads((tmp_path / "o" / "metrics.json").read_text())["config"]["seed"] == 3


def test_shipped_metrics_consistent():
    m = json.loads((ROOT / "outputs" / "metrics.json").read_text())
    assert m["prediction"]["bkt_fitted"]["auc"] > m["prediction"]["per_skill_mean"]["auc"]
    assert m["policy_comparison"]["adaptive_bkt"]["mean_items_to_true_mastery_censored"] < \
        m["policy_comparison"]["fixed_sequence"]["mean_items_to_true_mastery_censored"]


def test_shipped_pngs_exist():
    for p in ["outputs/teacher_dashboard.png", "outputs/items_to_mastery.png", "docs/teacher_dashboard.png"]:
        assert (ROOT / p).exists(), p
