"""
Real-time local FastAPI training monitoring dashboard (`http://127.0.0.1:8765`).

Global context:
    Streams live JSONL metrics written by `RunLogger.log_metric` (`results/live/*.jsonl`) and
    completed canonical evaluations (`results/*.json`) to an interactive single-page web UI so
    training loss, KL divergence, validation Pinkie stylometric accuracy, AI-break rate, VRAM,
    and sample Pinkie Pie responses can be inspected in real time during long GPU runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from src.utils.config import load_env_and_paths


app = FastAPI(title="Pinkie Pie Persona Training — Live Dashboard")
_INDEX_HTML = Path(__file__).with_name("index.html")


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the interactive live monitoring dashboard UI."""
    return HTMLResponse(_INDEX_HTML.read_text(encoding="utf-8"))


@app.get("/api/runs")
def list_runs() -> JSONResponse:
    """Return all live training series (`results/live/*.jsonl`) and completed eval summaries."""
    paths = load_env_and_paths()
    live_runs: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(paths.live_dir.glob("*.jsonl")):
        live_runs[p.stem] = _read_jsonl_safe(p)

    eval_summaries: list[dict[str, Any]] = []
    for p in sorted(paths.results_dir.glob("*.json")):
        try:
            eval_summaries.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue

    return JSONResponse({"live_runs": live_runs, "eval_summaries": eval_summaries})


def serve_dashboard(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Launch the local Uvicorn dashboard server."""
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    serve_dashboard()
