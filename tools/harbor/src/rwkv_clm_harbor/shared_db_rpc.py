"""Host-mediated access to the run's shared SQLite database (issue #111).

The bridge used to copy the host database into the task container (`/tmp/swarm-shared.sqlite`)
before every command and `sqlite3.backup` the container's file back over the host's afterwards.
Anything in the container could therefore rewrite `swarm_log`, other agents' `notes` rows, the
schema, triggers or raw b-tree pages, and the host would adopt it unchecked; an oversized file
was read back without a bound.

This module replaces that round trip. No database file ever crosses the container boundary in
either direction: a client asks the environment server for one statement or a `notes` read over
the existing size-bounded JSON socket (`{"op":"db",...}`), and the host runs it here, on its own
connection, under the same rules the Rust `SharedDb` enforces (`crates/swarm-core/src/shared_db.rs`):

- exactly one statement, at most `MAX_STATEMENT_BYTES`, keyword allow-list, and `ATTACH`,
  `DETACH`, `PRAGMA`, `LOAD_EXTENSION` and `VACUUM` refused;
- a deny-by-default SQLite authorizer that refuses dropping/altering the seeded tables or their
  indexes, writing `swarm_log`, creating views or triggers, and anything in the TEMP schema;
- TEMP triggers so an agent writes only its own `notes` rows;
- a progress-handler deadline so a runaway recursive query is interrupted instead of wedging the
  host connection;
- the statement and its `swarm_log` attribution row commit in one transaction (and roll back
  together if audit logging fails);
- results bounded to `MAX_ROWS` rows, `MAX_CELL_BYTES` per cell and `MAX_RESULT_BYTES` total.
"""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Mirrors `shared_db::DEFAULT_MAX_DB_*` in the Rust runtime.
MAX_STATEMENT_BYTES = 4 * 1024
MAX_ROWS = 128
MAX_CELL_BYTES = 512
MAX_RESULT_BYTES = 8 * 1024
MAX_PARAMS = 32
MAX_REQUEST_BYTES = 64 * 1024
TIMEOUT_SEC = 10.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    agent      TEXT NOT NULL,
    task       TEXT NOT NULL DEFAULT '',
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    step       INTEGER NOT NULL DEFAULT 0,
    at_ms      INTEGER NOT NULL,
    PRIMARY KEY (agent, task, key)
);
CREATE INDEX IF NOT EXISTS notes_key ON notes (key);
CREATE TABLE IF NOT EXISTS swarm_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    agent      TEXT NOT NULL,
    task       TEXT NOT NULL,
    step       INTEGER NOT NULL,
    statement  TEXT NOT NULL,
    rows       INTEGER NOT NULL,
    elapsed_us INTEGER NOT NULL,
    at_ms      INTEGER NOT NULL
);
"""

NOT_YOURS = "notes rows belong to their writer"

GUARD = """
CREATE TEMP TRIGGER IF NOT EXISTS swarm_notes_insert BEFORE INSERT ON main.notes
WHEN swarm_agent() IS NOT NULL AND NEW.agent IS NOT swarm_agent()
BEGIN SELECT RAISE(ABORT, 'notes rows belong to their writer'); END;
CREATE TEMP TRIGGER IF NOT EXISTS swarm_notes_update BEFORE UPDATE ON main.notes
WHEN swarm_agent() IS NOT NULL AND (OLD.agent IS NOT swarm_agent() OR NEW.agent IS NOT swarm_agent())
BEGIN SELECT RAISE(ABORT, 'notes rows belong to their writer'); END;
CREATE TEMP TRIGGER IF NOT EXISTS swarm_notes_delete BEFORE DELETE ON main.notes
WHEN swarm_agent() IS NOT NULL AND OLD.agent IS NOT swarm_agent()
BEGIN SELECT RAISE(ABORT, 'notes rows belong to their writer'); END;
"""

_KINDS = {
    "SELECT": "select", "WITH": "with", "EXPLAIN": "explain", "ANALYZE": "analyze",
    "INSERT": "insert", "REPLACE": "replace", "UPDATE": "update", "DELETE": "delete",
    "CREATE": "create", "DROP": "drop", "ALTER": "alter",
}
_FORBIDDEN = ("ATTACH", "DETACH", "LOAD_EXTENSION", "PRAGMA", "VACUUM")
_QUERY_KINDS = {"select", "with", "explain", "analyze"}
_DISALLOWED_FUNCTIONS = {"load_extension", "fts3_tokenizer"}


class DbRejected(ValueError):
    """The statement was refused before (or instead of) touching the database."""


class DbTimeout(TimeoutError):
    """The statement exceeded the host database timeout and was interrupted."""


def classify(statement: str) -> str:
    """The statement's kind, or `DbRejected` (the Rust `classify`, plus no transaction control:
    one RPC is one transaction the host owns, so a client can never hold or extend one)."""
    trimmed = statement.strip()
    if not trimmed:
        raise DbRejected("empty statement")
    head = re.match(r"[A-Za-z_]+", trimmed)
    keyword = head.group(0).upper() if head else ""
    kind = _KINDS.get(keyword)
    if kind is None:
        raise DbRejected(
            f"statement keyword {keyword or trimmed[:16]!r} is not allowed: "
            "SELECT/WITH/INSERT/REPLACE/UPDATE/DELETE/CREATE/DROP/ALTER/EXPLAIN/ANALYZE"
        )
    upper = trimmed.upper()
    for word in _FORBIDDEN:
        if re.search(rf"\b{word}\b", upper):
            raise DbRejected(f"{word} is refused: it reaches outside the shared file")
    body = trimmed.rstrip().rstrip(";")
    if not body or not sqlite3.complete_statement(body + ";") or _more_than_one(body):
        raise DbRejected("exactly one statement per request")
    return kind


def _more_than_one(body: str) -> bool:
    """A `;` outside quotes and comments means a second statement."""
    i, n = 0, len(body)
    while i < n:
        c = body[i]
        if c in ("'", '"', "`", "["):
            close = "]" if c == "[" else c
            j = i + 1
            while j < n:
                if body[j] == close:
                    if close in ("'", '"') and j + 1 < n and body[j + 1] == close:
                        j += 2
                        continue
                    break
                j += 1
            if j >= n:
                return True
            i = j + 1
            continue
        if body.startswith("--", i):
            j = body.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        if body.startswith("/*", i):
            j = body.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c == ";":
            return True
        i += 1
    return False


def _cell(value: Any) -> tuple[Any, bool]:
    if value is None or isinstance(value, (int, float)):
        return value, False
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>", False
    text = str(value)
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= MAX_CELL_BYTES:
        return text, False
    return raw[:MAX_CELL_BYTES].decode("utf-8", errors="ignore"), True


def _authorizer_for(state: dict[str, Any]):
    deny = sqlite3.SQLITE_DENY
    ok = sqlite3.SQLITE_OK
    temp_ops = {
        sqlite3.SQLITE_CREATE_TEMP_TABLE, sqlite3.SQLITE_CREATE_TEMP_INDEX,
        sqlite3.SQLITE_CREATE_TEMP_TRIGGER, sqlite3.SQLITE_CREATE_TEMP_VIEW,
        sqlite3.SQLITE_DROP_TEMP_TABLE, sqlite3.SQLITE_DROP_TEMP_INDEX,
        sqlite3.SQLITE_DROP_TEMP_TRIGGER, sqlite3.SQLITE_DROP_TEMP_VIEW,
    }
    view_or_trigger_ops = {
        sqlite3.SQLITE_CREATE_VIEW, sqlite3.SQLITE_DROP_VIEW,
        sqlite3.SQLITE_CREATE_TRIGGER, sqlite3.SQLITE_DROP_TRIGGER,
        getattr(sqlite3, "SQLITE_CREATE_VTABLE", -1),
        getattr(sqlite3, "SQLITE_DROP_VTABLE", -1),
    }
    seeded = {"notes", "swarm_log"}
    recursive_op = getattr(sqlite3, "SQLITE_RECURSIVE", None)

    def reject(reason: str) -> int:
        state["denied"] = reason
        return deny

    def authorize(
        action: int,
        arg1: str | None,
        arg2: str | None,
        db: str | None,
        _src: str | None,
    ) -> int:
        if state.get("agent") is None:
            return ok  # the host's own statements (schema, triggers, attribution row)
        name = (arg1 or "").lower()
        second = (arg2 or "").lower()
        schema = (db or "main").lower()

        if action == sqlite3.SQLITE_SELECT:
            return ok
        if recursive_op is not None and action == recursive_op:
            return ok
        if action == sqlite3.SQLITE_ANALYZE:
            return ok if schema == "main" else reject("the TEMP schema is the runtime's")
        if action == sqlite3.SQLITE_READ:
            if name in ("sqlite_temp_master", "sqlite_temp_schema"):
                return reject("the TEMP schema is the runtime's")
            return ok
        if action == sqlite3.SQLITE_FUNCTION:
            if second in _DISALLOWED_FUNCTIONS:
                return reject(f"{second} is refused")
            return ok
        if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE):
            if schema != "main":
                return reject("the TEMP schema is the runtime's")
            if name == "swarm_log" or name.startswith("sqlite_"):
                return reject("swarm_log is written by the runtime only")
            return ok
        if action == sqlite3.SQLITE_CREATE_TABLE:
            if schema != "main":
                return reject("the TEMP schema is the runtime's")
            if name in seeded or name.startswith("sqlite_"):
                return reject("the runtime's tables cannot be recreated")
            return ok
        if action in (sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_ALTER_TABLE):
            if schema != "main":
                return reject("the TEMP schema is the runtime's")
            if name in seeded or second in seeded or name.startswith("sqlite_"):
                return reject("the runtime's tables cannot be dropped or altered")
            return ok
        if action in (sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_DROP_INDEX):
            if schema != "main":
                return reject("the TEMP schema is the runtime's")
            if second in seeded or name == "notes_key":
                return reject("the runtime's tables cannot be indexed, dropped or altered")
            return ok
        if action in temp_ops:
            return reject("the TEMP schema is the runtime's")
        if action in view_or_trigger_ops:
            return reject("views, triggers and virtual tables are refused")
        if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA):
            return reject("ATTACH/DETACH/PRAGMA reach outside the shared file")
        if action in (sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT):
            return reject("the host owns the transaction")
        return reject(f"sqlite action {action} is refused by the host authorizer")

    return authorize


@dataclass
class SharedDbProxy:
    """Runs one bounded, authorized, attributed statement or `notes` read on the host database."""

    path: Path
    timeout_sec: float = TIMEOUT_SEC
    max_rows: int = MAX_ROWS
    max_result_bytes: int = MAX_RESULT_BYTES
    max_statement_bytes: int = MAX_STATEMENT_BYTES
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _connect(self, state: dict[str, Any], deadline: float) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=self.timeout_sec, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)
        conn.create_function("swarm_agent", 0, lambda: state.get("agent"))
        conn.executescript(GUARD)
        conn.set_authorizer(_authorizer_for(state))

        def _check_deadline() -> int:
            if time.perf_counter() > deadline:
                state["timed_out"] = True
                return 1
            return 0

        conn.set_progress_handler(_check_deadline, 1000)
        return conn

    def execute(
        self,
        agent: str,
        task: str,
        step: int,
        statement: str,
        params: list[Any] | None = None,
    ) -> dict[str, Any]:
        """One statement for `agent`; returns a JSON-safe bounded result or raises `DbRejected`."""
        if not isinstance(statement, str):
            raise DbRejected("the statement is a string")
        raw_len = len(statement.encode("utf-8"))
        if raw_len > self.max_statement_bytes:
            raise DbRejected(
                f"statement is {raw_len} bytes, limit {self.max_statement_bytes}"
            )
        if not isinstance(agent, str) or not agent.strip():
            raise DbRejected("a statement needs the agent it runs for")
        if not isinstance(task, str):
            raise DbRejected("task must be a string")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise DbRejected("step must be a non-negative integer")
        params = list(params or [])
        if len(params) > MAX_PARAMS or not all(
            p is None or (isinstance(p, (str, int, float)) and not isinstance(p, bool))
            for p in params
        ):
            raise DbRejected(f"params are at most {MAX_PARAMS} scalars (string, number, null)")
        if sum(len(str(p).encode("utf-8")) for p in params if p is not None) > self.max_statement_bytes:
            raise DbRejected(f"params exceed {self.max_statement_bytes} bytes")
        kind = classify(statement)
        sql = statement.strip().rstrip(";").rstrip()
        state: dict[str, Any] = {"agent": None, "denied": None, "timed_out": False}
        with self._lock:
            deadline = time.perf_counter() + self.timeout_sec
            conn = self._connect(state, deadline)
            try:
                started = time.perf_counter()
                conn.execute("BEGIN IMMEDIATE")
                before_changes = conn.total_changes
                state["agent"] = agent
                try:
                    cursor = conn.execute(sql, params)
                    columns = [d[0] for d in cursor.description or []]
                    rows: list[list[Any]] = []
                    truncated = False
                    total = 0
                    returned = 0
                    if cursor.description is not None:
                        for row in cursor:
                            if len(rows) >= self.max_rows:
                                truncated = True
                                break
                            cells = []
                            for value in row:
                                cell, cut = _cell(value)
                                truncated = truncated or cut
                                cells.append(cell)
                            size = sum(len(str(c).encode("utf-8")) for c in cells)
                            if total + size > self.max_result_bytes:
                                truncated = True
                                break
                            total += size
                            rows.append(cells)
                            returned += 1
                    changes = (conn.total_changes - before_changes) if kind not in _QUERY_KINDS else 0
                except sqlite3.Error as exc:
                    state["agent"] = None
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                    if state.get("timed_out"):
                        raise DbTimeout(
                            f"statement exceeded {self.timeout_sec}s and was interrupted"
                        ) from exc
                    denied = state.get("denied")
                    if denied:
                        raise DbRejected(denied) from exc
                    if NOT_YOURS in str(exc):
                        raise DbRejected(NOT_YOURS) from exc
                    raise
                finally:
                    state["agent"] = None
                elapsed_us = int((time.perf_counter() - started) * 1e6)
                try:
                    conn.execute(
                        "INSERT INTO swarm_log (agent, task, step, statement, rows, elapsed_us, at_ms) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            agent,
                            task,
                            int(step),
                            statement,
                            returned if columns else changes,
                            elapsed_us,
                            int(time.time() * 1000),
                        ),
                    )
                    conn.execute("COMMIT")
                except sqlite3.Error:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                    raise
            finally:
                conn.set_progress_handler(None, 0)
                conn.close()
        return {
            "kind": kind,
            "columns": columns,
            "rows": rows,
            "rows_returned": returned,
            "changes": changes,
            "truncated": truncated,
            "elapsed_us": elapsed_us,
        }

    def notes(
        self,
        *,
        agent: str | None = None,
        task: str | None = None,
        key: str | None = None,
    ) -> dict[str, Any]:
        """Bounded read of `notes` rows (mirrors `SharedDb::notes`), mediated on the host."""
        clauses: list[str] = []
        params: list[Any] = []
        for col, val in (("agent", agent), ("task", task), ("key", key)):
            if val is not None:
                if not isinstance(val, str) or len(val.encode("utf-8")) > MAX_CELL_BYTES:
                    raise DbRejected(f"invalid {col} filter")
                clauses.append(f"{col} = ?")
                params.append(val)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT agent, task, key, value, step, at_ms FROM notes{where} ORDER BY at_ms, agent, task, key"
        state: dict[str, Any] = {"agent": None, "denied": None, "timed_out": False}
        with self._lock:
            deadline = time.perf_counter() + self.timeout_sec
            conn = self._connect(state, deadline)
            try:
                cursor = conn.execute(sql, params)
                rows: list[dict[str, Any]] = []
                truncated = False
                total = 0
                for row in cursor:
                    if len(rows) >= self.max_rows:
                        truncated = True
                        break
                    val, cut = _cell(row[3])
                    truncated = truncated or cut
                    entry = {
                        "agent": row[0],
                        "task": row[1],
                        "key": row[2],
                        "value": val,
                        "step": row[4],
                        "at_ms": row[5],
                    }
                    size = sum(len(str(v).encode("utf-8")) for v in entry.values())
                    if total + size > self.max_result_bytes:
                        truncated = True
                        break
                    total += size
                    rows.append(entry)
            finally:
                conn.set_progress_handler(None, 0)
                conn.close()
        return {"notes": rows, "truncated": truncated}
