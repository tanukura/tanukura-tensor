"""Small SQLite cache of per-file summaries keyed by git blob hash.

The blob hash is computed in Python exactly like `git hash-object`
(sha1 of b"blob <len>\\0" + bytes), so we never spawn git or touch a repo's
index/locks. Same bytes -> same key -> cached summary reused across branches.
The table is pruned to `max_rows` by least-recent use.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS summaries (
  blob TEXT PRIMARY KEY,
  path TEXT NOT NULL,
  summary TEXT NOT NULL,
  model TEXT NOT NULL,
  used REAL NOT NULL
);
"""


def git_blob_hash(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class IndexCache:
    def __init__(self, path: Path, max_rows: int = 20000):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.executescript(SCHEMA)
        self.max_rows = max_rows

    def get(self, blob: str) -> str | None:
        row = self.db.execute("SELECT summary FROM summaries WHERE blob=?", (blob,)).fetchone()
        if row:
            self.db.execute("UPDATE summaries SET used=? WHERE blob=?", (time.time(), blob))
            self.db.commit()
        return row[0] if row else None

    def put(self, blob: str, path: str, summary: str, model: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO summaries VALUES (?,?,?,?,?)", (blob, path, summary, model, time.time()))
        self.db.commit()
        self.prune()

    def prune(self) -> int:
        n = self.db.execute("SELECT COUNT(*) FROM summaries").fetchone()[0]
        extra = n - self.max_rows
        if extra > 0:
            self.db.execute("DELETE FROM summaries WHERE blob IN (SELECT blob FROM summaries ORDER BY used LIMIT ?)", (extra,))
            self.db.commit()
        return max(0, extra)

    def stale(self, files: dict[str, bytes]) -> list[str]:
        """Paths whose current content has no cached summary."""
        have = {r[0] for r in self.db.execute("SELECT blob FROM summaries")}
        return [p for p, data in files.items() if git_blob_hash(data) not in have]

    def peek(self, blob: str) -> str | None:
        """Read without touching `used` (for building the byte-stable repo map)."""
        row = self.db.execute("SELECT summary FROM summaries WHERE blob=?", (blob,)).fetchone()
        return row[0] if row else None

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM summaries").fetchone()[0]

    def close(self) -> None:
        self.db.close()
