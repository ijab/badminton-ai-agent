import json
import time

from config import TRACE_FILE


def trace(**fields):
    """Append one record to trace.jsonl, with a timestamp."""
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **fields}
    with open(TRACE_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_error(question: str, step: int, error: str, raw: str | None):
    """Record a step that failed. raw is the model's output, to see what it actually said."""
    trace(question=question, step=step, error=error, raw=raw)