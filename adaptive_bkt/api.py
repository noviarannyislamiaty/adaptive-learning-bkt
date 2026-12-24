"""FastAPI service: /next-item, /update, /report/{student_id}, /skills, /health."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .datagen import load_graph, load_items, load_params
from .engine import AdaptiveEngine

ROOT = Path(__file__).resolve().parent.parent


class NextItemRequest(BaseModel):
    student_id: str = Field(..., min_length=1, max_length=64)


class UpdateRequest(BaseModel):
    student_id: str = Field(..., min_length=1, max_length=64)
    item_id: str = Field(..., min_length=1)
    correct: bool


def default_engine(data_dir: Path = ROOT / "data", params_path: Optional[Path] = None) -> AdaptiveEngine:
    graph = load_graph(data_dir / "skills.json")
    bank = load_items(data_dir / "items.csv")
    pp = params_path or (ROOT / "outputs" / "fitted_params.json")
    if not Path(pp).exists():
        raise FileNotFoundError(f"fitted params not found at {pp}; run `python -m adaptive_bkt.cli fit`")
    return AdaptiveEngine(graph, bank, load_params(pp))


def create_app(engine: Optional[AdaptiveEngine] = None) -> FastAPI:
    app = FastAPI(title="BrightPath adaptive practice engine (demo)", version="1.0.0")
    app.state.engine = engine or default_engine()

    @app.get("/health")
    def health():
        return {"status": "ok", "skills": len(app.state.engine.graph.skills),
                "items": len(app.state.engine.bank)}

    @app.get("/skills")
    def skills():
        return app.state.engine.graph.to_dict()

    @app.post("/next-item")
    def next_item(req: NextItemRequest):
        return app.state.engine.next_item(req.student_id)

    @app.post("/update")
    def update(req: UpdateRequest):
        try:
            return app.state.engine.update(req.student_id, req.item_id, req.correct)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.get("/report/{student_id}")
    def report(student_id: str):
        if student_id not in app.state.engine.students:
            raise HTTPException(status_code=404, detail="unknown student")
        return app.state.engine.report(student_id)

    return app
