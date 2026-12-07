"""SQLite persistence: run snapshots, approvals, and the retained event log.

Separate from core so the routes stay transport-level; swap this module if the
persistence story ever outgrows a single-file database. Self-contained: takes a
Path, no harness singletons.

Resource-constrained box, two tricks on the hottest table (runs is re-snapshotted
on every mutation, ~2x/sec with a 4-agent mesh):
- WAL journal + synchronous=NORMAL: commits are WAL appends, not fsynced
  journal rebuilds (PRAGMAs persist in the DB file, set once here).
- the nodes column is zlib-compressed: the snapshot is the fat part (every node's
  full result — search dumps, page text, the assembled paper) and JSON compresses
  5-10x. Legacy rows (plain JSON) still load: plain is tried first."""
import json
import sqlite3
import threading
import time
import zlib
from pathlib import Path
from typing import Any

from .models import Node

EVENT_CAP = 500          # per run default; policy.event_cap overrides (research tool, not Splunk)


def _locked(fn):
    """Serialize access to the shared sqlite connection: FastAPI runs sync
    handlers on a threadpool and interleaved statements on one connection
    returned garbage rows (json.loads(None) 500s under concurrent reads)."""
    def wrap(self, *a, **k):
        with self._lock:
            return fn(self, *a, **k)
    wrap.__name__ = fn.__name__
    return wrap


def _nodes_blob(raw) -> dict:
    """Decode the nodes column: plain JSON (legacy DBs, test fixtures) first,
    zlib-compressed second."""
    if isinstance(raw, str):
        raw = raw.encode()
    try:
        return json.loads(raw)
    except ValueError:  # includes UnicodeDecodeError: it's a zlib stream
        return json.loads(zlib.decompress(raw))


class Store:
    def __init__(self, path: Path, event_cap: int = EVENT_CAP):
        self.event_cap = max(50, int(event_cap))
        self._lock = threading.RLock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, created REAL, intent TEXT,"
            "  nodes TEXT, stats TEXT);"
            "CREATE TABLE IF NOT EXISTS approvals (id TEXT PRIMARY KEY, run_id TEXT, node_id TEXT,"
            "  tool TEXT, args TEXT, status TEXT, result TEXT, created REAL);"
            "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "  run_id TEXT, ts REAL, level TEXT, kind TEXT, sender TEXT, receiver TEXT,"
            "  msg TEXT, payload TEXT);"
            "CREATE TABLE IF NOT EXISTS lessons (run_id TEXT PRIMARY KEY, ts REAL,"
            "  task TEXT, outcome TEXT, detail TEXT);"
            "CREATE TABLE IF NOT EXISTS tool_stats (tool TEXT PRIMARY KEY,"
            "  ok INTEGER DEFAULT 0, bad INTEGER DEFAULT 0, hint TEXT DEFAULT '');"
        )
        for ddl in ("ALTER TABLE approvals ADD COLUMN kind TEXT DEFAULT 'exec'",
                    "ALTER TABLE approvals ADD COLUMN attempts INTEGER DEFAULT 0",
                    "ALTER TABLE runs ADD COLUMN phase TEXT DEFAULT 'executing'",
                    "ALTER TABLE runs ADD COLUMN constraints TEXT DEFAULT '[]'",
                    "ALTER TABLE runs ADD COLUMN prompts TEXT DEFAULT '{}'",
                    "ALTER TABLE runs ADD COLUMN params TEXT DEFAULT '{}'",
                    "ALTER TABLE runs ADD COLUMN markers TEXT DEFAULT '{}'"):
            try:  # migrations for DBs created before these columns existed
                self.db.execute(ddl)
            except sqlite3.OperationalError as e:
                if "duplicate column" not in str(e):
                    raise   # anything else is real: swallowing it bricks save_run
        self.db.commit()

    @_locked
    def save_run(self, run: dict[str, Any]) -> None:
        # column-named UPSERT: other tools share this table (deployed DBs carry
        # columns this code doesn't own) — never position-value INSERT, and only
        # touch the columns the harness owns
        self.db.execute(
            "INSERT INTO runs (id, created, intent, nodes, stats, phase,"
            "  constraints, prompts, params, markers) VALUES (?,?,?,?,?,?,?,?,?,?)"
            "  ON CONFLICT(id) DO UPDATE SET created=excluded.created,"
            "  intent=excluded.intent, nodes=excluded.nodes, stats=excluded.stats,"
            "  phase=excluded.phase, constraints=excluded.constraints,"
            "  prompts=excluded.prompts, params=excluded.params,"
            "  markers=excluded.markers",
            (run["id"], run["created"], run["intent"],
             zlib.compress(json.dumps(
                 {k: v.model_dump() for k, v in run["nodes"].items()}).encode()),
             json.dumps(run["stats"]),
             run.get("phase", "executing"),
             json.dumps(run.get("constraints", [])),
             json.dumps(run.get("prompts", {})),
             json.dumps(run.get("params", {})),
             json.dumps({k: run[k] for k in
                         ("refined", "retried", "defer_retry") if k in run})))
        self.db.commit()

    @_locked
    def load_runs(self) -> dict[str, dict[str, Any]]:
        out = {}
        rows = self.db.execute(
            "SELECT id, created, intent, nodes, stats, phase, constraints,"
            "  prompts, params, markers FROM runs")
        for rid, created, intent, nodes, stats, phase, cons, prompts, params, markers \
                in rows:
            try:
                run = {"id": rid, "created": created, "intent": intent,
                       "phase": phase or "executing",
                       "constraints": json.loads(cons or "[]"),
                       "prompts": json.loads(prompts or "{}"),
                       "params": json.loads(params or "{}"),
                       "nodes": {k: Node(**v) for k, v in _nodes_blob(nodes).items()},
                       "stats": json.loads(stats)}
                run.update(json.loads(markers or "{}"))  # refined/retried/defer_retry
            except Exception as e:  # one corrupt row must not brick core boot
                print(f"[store] skipping corrupt run snapshot {rid}: {type(e).__name__}")
                continue
            out[rid] = run
        return out

    @_locked
    def delete_run(self, rid: str) -> None:
        self.db.execute("DELETE FROM runs WHERE id=?", (rid,))
        self.db.execute("DELETE FROM approvals WHERE run_id=?", (rid,))
        self.db.execute("DELETE FROM events WHERE run_id=?", (rid,))
        self.db.commit()

    @_locked
    def log(self, run_id: str, level: str, kind: str, sender: str, receiver: str,
            msg: str, payload: Any = None) -> dict[str, Any]:
        cur = self.db.execute(
            "INSERT INTO events (run_id, ts, level, kind, sender, receiver, msg, payload)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (run_id, time.time(), level, kind, sender, receiver, msg,
             json.dumps(payload, default=str)))
        self.db.execute(  # retention cap
            "DELETE FROM events WHERE run_id=? AND id NOT IN"
            " (SELECT id FROM events WHERE run_id=? ORDER BY id DESC LIMIT ?)",
            (run_id, run_id, self.event_cap))
        self.db.commit()
        return {"id": cur.lastrowid, "run_id": run_id, "ts": time.time(), "level": level,
                "kind": kind, "sender": sender, "receiver": receiver, "msg": msg,
                "payload": payload}

    @_locked
    def events(self, run_id: str, after_id: int = 0) -> list[dict[str, Any]]:
        return [{"id": r[0], "run_id": r[1], "ts": r[2], "level": r[3], "kind": r[4],
                 "sender": r[5], "receiver": r[6], "msg": r[7],
                 "payload": json.loads(r[8])} for r in self.db.execute(
                    "SELECT * FROM events WHERE run_id=? AND id>? ORDER BY id",
                    (run_id, after_id))]

    @_locked
    def save_approval(self, a: dict[str, Any]) -> None:
        self.db.execute("INSERT OR REPLACE INTO approvals VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (a["id"], a["run_id"], a["node_id"], a.get("tool", ""),
                         json.dumps(a["args"]), a["status"],
                         json.dumps(a.get("result")), a["created"], a.get("kind", "exec"),
                         a.get("attempts", 0)))
        self.db.commit()

    @_locked
    def resolve_run_approvals(self, run_id: str, status: str = "stale") -> int:
        """Resolve every pending approval of a run (terminate path). Cards left
        'pending' forever pile up as 'needs you' in the UI. Returns rows changed."""
        cur = self.db.execute(
            "UPDATE approvals SET status=? WHERE run_id=? AND status='pending'",
            (status, run_id))
        self.db.commit()
        return cur.rowcount

    @_locked
    def approvals(self, status: str | None = None) -> list[dict[str, Any]]:
        q, args = "SELECT * FROM approvals ORDER BY created DESC", ()
        if status:
            q, args = "SELECT * FROM approvals WHERE status=? ORDER BY created DESC", (status,)
        return [self._ap(r) for r in self.db.execute(q, args)]

    @_locked
    def approval(self, aid: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM approvals WHERE id=?", (aid,)).fetchone()
        return self._ap(row) if row else None

    @staticmethod
    def _ap(r) -> dict[str, Any]:
        return {"id": r[0], "run_id": r[1], "node_id": r[2], "tool": r[3],
                "args": json.loads(r[4]), "status": r[5], "result": json.loads(r[6]),
                "created": r[7], "kind": r[8] if len(r) > 8 else "exec",
                "attempts": r[9] if len(r) > 9 else 0}

    @_locked
    def add_lesson(self, run_id: str, task: str, outcome: str, detail: str) -> bool:
        """One distilled lesson per run (self-evolution memory). INSERT OR IGNORE:
        evolve.record runs after every report and must stay idempotent across
        restarts too. Returns True when this call actually stored the row."""
        cur = self.db.execute("INSERT OR IGNORE INTO lessons VALUES (?,?,?,?,?)",
                              (run_id, time.time(), task, outcome, detail))
        self.db.commit()
        return cur.rowcount == 1

    @_locked
    def lessons(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT run_id, ts, task, outcome, detail FROM lessons"
            " ORDER BY ts DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(zip(("run_id", "ts", "task", "outcome", "detail"), r)) for r in rows]

    @_locked
    def bump_tool(self, tool: str, ok: bool, hint: str = "") -> None:
        """One cross-run outcome for a tool (self-evolution memory). Called only
        when a run's lesson row actually lands, so counts never double."""
        self.db.execute(
            "INSERT INTO tool_stats (tool, ok, bad, hint) VALUES (?,?,?,?)"
            " ON CONFLICT(tool) DO UPDATE SET ok = ok + excluded.ok,"
            " bad = bad + excluded.bad,"
            " hint = CASE WHEN excluded.hint = '' THEN tool_stats.hint"
            " ELSE excluded.hint END",
            (tool, 1 if ok else 0, 0 if ok else 1, hint[:200]))
        self.db.commit()

    @_locked
    def tool_stats(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT tool, ok, bad, hint FROM tool_stats"
            " ORDER BY bad DESC, ok DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(zip(("tool", "ok", "bad", "hint"), r)) for r in rows]
