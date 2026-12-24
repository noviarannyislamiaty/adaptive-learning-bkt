"""Drive the FastAPI app in-process with one simulated learner and save the transcript."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from adaptive_bkt.api import create_app  # noqa: E402
from adaptive_bkt.datagen import load_graph, load_params  # noqa: E402
from adaptive_bkt.simulate import make_learners  # noqa: E402

client = TestClient(create_app())
learner = make_learners(1, load_graph(ROOT / "data/skills.json"),
                        load_params(ROOT / "data/true_params.json"), seed=2026, prefix="API")[0]
log = []
for _ in range(25):
    nx = client.post("/next-item", json={"student_id": learner.learner_id}).json()
    item = client.app.state.engine.bank[nx["item_id"]]
    correct = bool(learner.attempt(item))
    up = client.post("/update", json={"student_id": learner.learner_id, "item_id": nx["item_id"],
                                      "correct": correct}).json()
    log.append({"next_item": nx, "update": up})
report = client.get(f"/report/{learner.learner_id}").json()
out = ROOT / "outputs" / "api_demo_session.json"
out.write_text(json.dumps({"steps": log, "final_report": report}, indent=2))
print(f"saved {out} | mastered {report['n_mastered']}/{report['n_skills']} after 25 items")
