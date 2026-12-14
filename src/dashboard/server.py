"""
Real-time local FastAPI training monitoring dashboard & Pinkie Pie Chat UI (`http://127.0.0.1:8765`).

Global context:
    Exposes two tightly integrated local web experiences on one FastAPI server:
      1. `GET /`       — Live training telemetry dashboard streaming `results/live/*.jsonl`
                         and completed evaluation summaries (`results/*.json`).
      2. `GET /chat`   — Interactive Multi-Persona Chat UI with persistent multi-session history
                         ("Previous Chats" tab backed by `logs/chat_sessions.json`), live
                         zero-system-prompt multi-turn chats with any trained LoRA checkpoint,
                         an explicit opt-in toggle to combine trained adapters with a persona
                         constitution or custom system prompt (plus `B1` system-prompt oracles
                         and `B0` unprompted controls), lazy GPU loading (0 MiB VRAM while idle),
                         and one-click VRAM unload.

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
from src.dashboard.chat_store import ChatSessionStore
from src.utils.config import load_env_and_paths


app = FastAPI(title="Pinkie Pie Persona Training — Dashboard & Chat UI")
_INDEX_HTML = Path(__file__).with_name("index.html")
_CHAT_HTML = Path(__file__).with_name("chat.html")
chat_engine = PinkieChatEngine()
chat_store = ChatSessionStore()


class ChatMessagePayload(BaseModel):
    """Single conversation turn submitted by the browser Chat UI."""

    role: str = Field(..., description="Message role: 'user' or 'assistant' (never 'system').")
    content: str = Field(..., description="Plain-text message content.")


class ChatRequestPayload(BaseModel):
    """Request body for `POST /api/chat`."""

    model_key: str = Field(..., description="Selected checkpoint or baseline key from /api/checkpoints.")
    messages: list[ChatMessagePayload] = Field(..., min_length=1)
    chat_id: str | None = Field(default=None, description="Optional saved chat session ID to append to.")
    use_system_prompt: bool = Field(
        default=False,
        description=(
            "Opt-in UI switch to combine a trained LoRA adapter with a system prompt "
            "(False by default to preserve zero-system-prompt testing)."
        ),
    )
    custom_system_prompt: str | None = Field(
        default=None,
        max_length=16000,
        description=(
            "Optional custom system prompt when `use_system_prompt=True` on a trained adapter. "
            "Omit or pass null to use the persona's official constitution system prompt."
        ),
    )
    enable_thinking: bool = Field(
        default=True,
        description=(
            "Enable Qwen3.5 internal `<think>...</think>` reasoning before the visible reply "
            "(True by default in the interactive Chat UI; toggleable per turn)."
        ),
    )
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    max_new_tokens: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional cap on newly generated tokens per turn. Defaults to None (unlimited: "
            "generates complete responses until EOS up to the model's native context window)."
        ),
    )
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=1.5)


class CreateChatPayload(BaseModel):
    """Request body for creating a new named chat session."""

    title: str | None = Field(default=None)
    model_key: str = Field(default="")


class RenameChatPayload(BaseModel):
    """Request body for renaming a saved chat session."""

    title: str = Field(..., min_length=1, max_length=120)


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


@app.get("/api/chats")
def list_chats() -> JSONResponse:
    """Return all saved Pinkie Pie chat sessions sorted newest-first."""
    return JSONResponse({"chats": chat_store.list_sessions()})


@app.post("/api/chats")
def create_chat(req: CreateChatPayload) -> JSONResponse:
    """Create a fresh empty saved chat session."""
    session = chat_store.create_session(title=req.title, model_key=req.model_key)
    return JSONResponse(session)


@app.get("/api/chats/{chat_id}")
def get_chat(chat_id: str) -> JSONResponse:
    """Load one saved chat session including full message history and telemetry."""
    try:
        return JSONResponse(chat_store.get_session(chat_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.patch("/api/chats/{chat_id}")
def rename_chat(chat_id: str, req: RenameChatPayload) -> JSONResponse:
    """Rename a saved chat session."""
    try:
        return JSONResponse(chat_store.rename_session(chat_id, req.title))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str) -> JSONResponse:
    """Delete a saved chat session."""
    try:
        return JSONResponse(chat_store.delete_session(chat_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/chat")
def post_chat(req: ChatRequestPayload) -> JSONResponse:
    """Generate one multi-turn Pinkie Pie reply and persist the turn in `chat_store`."""
    try:
        msg_dicts = [m.model_dump() for m in req.messages]
        result = chat_engine.chat(
            model_key=req.model_key,
            messages=msg_dicts,
            temperature=req.temperature,
            max_new_tokens=req.max_new_tokens,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            use_system_prompt=req.use_system_prompt,
            custom_system_prompt=req.custom_system_prompt,
            enable_thinking=req.enable_thinking,
        )
        # Persist the newly completed user+assistant turn into the active chat session.
        last_user = next(
            (m["content"].strip() for m in reversed(msg_dicts) if m["role"] == "user"),
            "",
        )
        summary = chat_store.append_turn(req.chat_id, last_user, result)
        result["chat_id"] = summary["id"]
        result["chat_title"] = summary["title"]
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
