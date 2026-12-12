"""Local experiment state, restartable generation cache, and per-item scores."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


class ResponseCache:
    """One database per model/checkpoint/evaluation configuration."""
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS responses
                (id TEXT PRIMARY KEY, namespace TEXT NOT NULL, request TEXT NOT NULL, response TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS results
                (suite TEXT NOT NULL, item_id TEXT NOT NULL, record TEXT NOT NULL, PRIMARY KEY(suite, item_id));
        """)
        self.pending = {}

    async def call(self, namespace, messages, generate, *, seed, assistant_prefix=""):
        request = {"messages": messages, "seed": seed, "assistant_prefix": assistant_prefix}
        key = fingerprint([namespace, request])
        cached = self.db.execute("SELECT response FROM responses WHERE id=?", (key,)).fetchone()
        if cached is not None:
            return cached[0]
        if key not in self.pending:
            async def request_once():
                try:
                    text = await generate(messages, seed=seed, assistant_prefix=assistant_prefix)
                    if not isinstance(text, str):
                        raise ValueError("Generation must return text")
                    with self.db:
                        self.db.execute("INSERT INTO responses VALUES (?, ?, ?, ?)",
                                        (key, namespace, canonical(request), text))
                    return text
                finally:
                    self.pending.pop(key, None)
            self.pending[key] = asyncio.create_task(request_once())
        return await asyncio.shield(self.pending[key])

    def save_result(self, suite, key, record):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO results VALUES (?, ?, ?)", (suite, key, canonical(record)))

    async def close(self):
        tasks = list(self.pending.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.db.close()
