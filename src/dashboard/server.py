"""
Real-time local FastAPI training monitoring dashboard & Pinkie Pie Chat UI (`http://127.0.0.1:8765`).

Global context:
    Exposes two tightly integrated local web experiences on one FastAPI server:
      1. `GET /`       — Live training telemetry dashboard streaming `results/live/*.jsonl`
                         and completed evaluation summaries (`results/*.json`).
      2. `GET /chat`   — Interactive Pinkie Pie Chat UI allowing live zero-system-prompt
                         multi-turn chats with any trained LoRA checkpoint (plus side-by-side
                         `B1` system-prompt oracle and `B0` unprompted base controls), with
                         lazy GPU loading (0 MiB VRAM while idle) and one-click VRAM unload.

Grounded in:
    - FastAPI request validation & responses: https://fastapi.tiangolo.com/
    - Uvicorn ASGI server: https://www.uvicorn.org/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from src.dashboard.chat_engine import PinkieChatEngine
from src.utils.config import load_env_and_paths


app = FastAPI(title="Pinkie Pie Persona Training — Dashboard & Chat UI")
_INDEX_HTML = Path(__file__).with_name("index.html")
_CHAT_HTML = Path(__file__).with_name("chat.html")
chat_engine = PinkieChatEngine()


class ChatMessagePayload(BaseModel):
    """Single conversation turn submitted by the browser Chat UI."""

    role: str = Field(..., description="Message role: 'user' or 'assistant' (never 'system').")
    content: str = Field(..., description="Plain-text message content.")


class ChatRequestPayload(BaseModel):
    """Request body for `POST /api/chat`."""

    model_key: str = Field(..., description="Selected checkpoint or baseline key from /api/checkpoints.")
    messages: list[ChatMessagePayload] = Field(..., min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    max_new_tokens: int = Field(default=256, ge=16, le=1024)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=1.5)


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON records defensively while a writer may still be appending."""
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
    """Serve the interactive live training monitoring dashboard UI."""
    return HTMLResponse(_INDEX_HTML.read_text(encoding="utf-8"))


@app.get("/chat", response_class=HTMLResponse)
def chat_page() -> HTMLResponse:
    """Serve the interactive zero-system-prompt Pinkie Pie Chat UI."""
    return HTMLResponse(_CHAT_HTML.read_text(encoding="utf-8"))


@app.get("/api/runs")
def list_runs() -> JSONResponse:
    """Return all live training series (`results/live/*.jsonl`) and completed eval summaries."""
    paths = load_env_and_paths(create_storage_dirs=False)
    live_runs: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(paths.live_dir.glob("*.jsonl")):
        live_runs[p.stem] = _read_jsonl_safe(p)

    eval_summaries: list[dict[str, Any]] = []
    for p in sorted(paths.results_dir.glob("*.json")):
        if p.name == "stylometric_clf_validation.json":
            continue
        try:
            eval_summaries.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue

    return JSONResponse({"live_runs": live_runs, "eval_summaries": eval_summaries})


@app.get("/api/checkpoints")
def list_checkpoints() -> JSONResponse:
    """Return discovered trained adapters, comparison baselines, storage health, and GPU VRAM."""
    return JSONResponse(chat_engine.status())


@app.post("/api/chat")
def post_chat(req: ChatRequestPayload) -> JSONResponse:
    """Generate one multi-turn Pinkie Pie reply with strict zero-system-prompt enforcement."""
    try:
        result = chat_engine.chat(
            model_key=req.model_key,
            messages=[m.model_dump() for m in req.messages],
            temperature=req.temperature,
            max_new_tokens=req.max_new_tokens,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
        )
        return JSONResponse(result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/unload")
def post_unload() -> JSONResponse:
    """Release the chat engine's GPU model so training or evaluation can use full VRAM."""
    return JSONResponse(chat_engine.unload())


def serve_dashboard(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Launch the local Uvicorn dashboard + Chat UI server."""
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    serve_dashboard()
