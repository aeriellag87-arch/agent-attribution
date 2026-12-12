"""SQLite trial store: persistent checkpoints, resume, duplicate detection.

Every row is one *independent inference trial*. Cached replays are never written as
new trials: a trial_id that already exists is skipped (duplicate detection), and
``replay`` reads stored rows without contacting a model.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from gurrthspracht.benchmark.generator import CANARY

SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
  trial_id TEXT PRIMARY KEY,
  run_name TEXT, stage TEXT, created_at REAL,
  agent_name TEXT, config_hash TEXT, config_json TEXT,
  model TEXT, backend TEXT,
  challenge_id TEXT, condition TEXT, rep INTEGER, prompt_variant INTEGER, seed INTEGER,
  spec_json TEXT, messages_json TEXT,
  raw_text TEXT, observed_text TEXT, thinking_chars INTEGER,
  result_json TEXT, validation_json TEXT, features_json TEXT,
  retrieved_json TEXT, context_order_json TEXT, timings_json TEXT,
  mem_before_json TEXT, mem_after_json TEXT,
  ok INTEGER, error TEXT, canary TEXT
);
CREATE INDEX IF NOT EXISTS ix_run ON trials(run_name);
CREATE TABLE IF NOT EXISTS events (t REAL, run_name TEXT, kind TEXT, detail TEXT);
"""


def _default(o):
    if isinstance(o, float) and np.isnan(o):
        return None
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if hasattr(o, "model_dump"):
        return o.model_dump()
    if hasattr(o, "to_dict"):
        return o.to_dict()
    return str(o)


def dumps(o) -> str:
    def clean(x):
        if isinstance(x, float) and np.isnan(x):
            return None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return x
    return json.dumps(clean(o), default=_default, ensure_ascii=False)


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.executescript(SCHEMA)

    def has(self, trial_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM trials WHERE trial_id=?", (trial_id,)).fetchone() is not None

    def done_ids(self) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT trial_id FROM trials WHERE ok=1")}

    def put(self, row: dict) -> None:
        row = {**row, "canary": CANARY, "created_at": time.time()}
        cols = ",".join(row)
        q = ",".join("?" for _ in row)
        self.conn.execute(f"INSERT OR REPLACE INTO trials ({cols}) VALUES ({q})", list(row.values()))
        self.conn.commit()

    def event(self, run_name: str, kind: str, detail: str = "") -> None:
        self.conn.execute("INSERT INTO events VALUES (?,?,?,?)", (time.time(), run_name, kind, detail))
        self.conn.commit()

    def rows(self, where: str = "1=1", params=()) -> list[dict]:
        cur = self.conn.execute(f"SELECT * FROM trials WHERE {where}", params)
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]
