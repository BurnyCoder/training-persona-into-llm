"""
Timestamped real-time logging, untruncated LLM I/O auditing, and live dashboard emission.

Global context:
    Satisfies the strict observability requirement that ALL prompts and outputs from LLMs
    (student, teacher, and Gemma-4 judge) are written to timestamped files in `logs/` AND
    streamed to the terminal without truncation, while simultaneously appending structured
    metrics to `results/live/<run_id>.jsonl` for the real-time FastAPI monitoring dashboard.

Grounded in:
    - Python logging cookbook: https://docs.python.org/3/howto/logging-cookbook.html
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp string suitable for logs and JSONL records."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def file_timestamp() -> str:
    """Return a filesystem-safe UTC timestamp string for log filenames."""
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


class RunLogger:
    """
    Unified logger writing human-readable logs, untruncated LLM I/O records, and live metrics.

    Local explanation:
        Creates three synchronized sinks per run:
        1. `logs/<run_id>_<ts>.log` + stdout (standard Python `logging.Logger`).
        2. `logs/<run_id>_<ts>_llm_io.jsonl` (untruncated prompt/response audit trail).
        3. `results/live/<run_id>.jsonl` (structured training/eval metrics for the live dashboard).
    """

    def __init__(
        self,
        run_id: str,
        logs_dir: Path,
        live_dir: Path,
        echo_llm_io: bool = True,
    ) -> None:
        self.run_id = run_id
        self.logs_dir = Path(logs_dir)
        self.live_dir = Path(live_dir)
        self.echo_llm_io = echo_llm_io

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.live_dir.mkdir(parents=True, exist_ok=True)

        ts = file_timestamp()
        self.log_file = self.logs_dir / f"{run_id}_{ts}.log"
        self.llm_io_file = self.logs_dir / f"{run_id}_{ts}_llm_io.jsonl"
        self.live_metrics_file = self.live_dir / f"{run_id}.jsonl"

        # Configure a dedicated named logger so multiple runs never duplicate handlers.
        self.logger = logging.getLogger(f"pinkie.{run_id}.{ts}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.logger.handlers.clear()

        fmt = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # File handler writes UTF-8 to preserve emojis/expressive punctuation cleanly.
        fh = logging.FileHandler(self.log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        self.logger.addHandler(fh)

        # Stream handler prints live to stdout with immediate flush semantics.
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        self.logger.addHandler(sh)

    def info(self, msg: str) -> None:
        """Log an informational status line to stdout and the timestamped log file."""
        self.logger.info(msg)

    def warning(self, msg: str) -> None:
        """Log a warning line to stdout and the timestamped log file."""
        self.logger.warning(msg)

    def error(self, msg: str) -> None:
        """Log an error line to stdout and the timestamped log file."""
        self.logger.error(msg)

    def log_llm_io(
        self,
        role: str,
        prompt: str,
        output: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Persist an untruncated LLM prompt/output pair to JSONL and stream it to the log.

        Local explanation:
            Never slices or truncates `prompt` or `output` so full forensic inspection of
            student rollouts, teacher targets, and Gemma-4 judge verdicts is always possible.
        """
        record = {
            "timestamp": utc_timestamp(),
            "run_id": self.run_id,
            "role": role,
            "prompt": prompt,
            "output": output,
            "metadata": metadata or {},
        }
        with self.llm_io_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

        if self.echo_llm_io:
            meta_str = json.dumps(metadata or {}, ensure_ascii=False)
            self.logger.info(
                f"LLM_IO [{role}] meta={meta_str}\n"
                f"--- PROMPT START ---\n{prompt}\n--- PROMPT END ---\n"
                f"--- OUTPUT START ---\n{output}\n--- OUTPUT END ---"
            )

    def log_metric(self, step: int, metrics: dict[str, Any]) -> None:
        """
        Append a structured metric event for the real-time training dashboard.

        Local explanation:
            Writes one JSON object per line to `results/live/<run_id>.jsonl` with immediate
            flush so the FastAPI SSE/polling server reflects new loss/KL/accuracy points live.
        """
        payload = {
            "timestamp": utc_timestamp(),
            "run_id": self.run_id,
            "step": step,
            **metrics,
        }
        with self.live_metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            f.flush()
        self.logger.info(f"METRIC step={step} {json.dumps(metrics, ensure_ascii=False)}")
