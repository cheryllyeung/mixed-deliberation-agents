"""Append-only JSONL logging. One line per model call."""
import json
import threading
import time
from pathlib import Path


class RunLogger:
    """Append-only; safe to share between threads (one lock per logger, one line per write)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, **record):
        record.setdefault("ts", time.time())
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line)


def read_jsonl(path: str | Path):
    import pandas as pd
    return pd.read_json(path, lines=True)
