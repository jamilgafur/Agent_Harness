"""Store: WAL + zlib-compressed snapshots, legacy-plain-JSON fallback."""
import json
import sqlite3

from harness.models import Node
from harness.store import Store


def _run(rid="r1") -> dict:
    return {"id": rid, "created": 1.0, "intent": "test intent", "phase": "planning",
            "constraints": ["c1"], "prompts": {}, "params": {},
            "nodes": {"root": Node(id="root", intent="root task"),
                      "root.1": Node(id="root.1", intent="a search", tool="web_search",
                                     result={"results": [{"title": "t", "url": "u",
                                                          "page_text": "x" * 20000}]})},
            "stats": {"llm_calls": 1, "execs": 0, "approvals": 0, "patches": 0}}


def test_roundtrip_compresses_and_restores(tmp_path):
    db = tmp_path / "t.db"
    Store(db).save_run(_run())
    # the nodes column must actually be compressed (zlib magic 0x78), not plain JSON
    raw = sqlite3.connect(db).execute("SELECT nodes FROM runs WHERE id='r1'").fetchone()[0]
    assert isinstance(raw, (bytes, bytearray))
    assert raw[:1] == b"\x78", "nodes column should be a zlib stream"
    loaded = Store(db).load_runs()
    n = loaded["r1"]["nodes"]
    assert n["root.1"].tool == "web_search"
    assert n["root.1"].result["results"][0]["page_text"] == "x" * 20000
    assert loaded["r1"]["stats"]["llm_calls"] == 1
    assert loaded["r1"]["constraints"] == ["c1"]


def test_legacy_plain_json_rows_still_load(tmp_path):
    """DBs written before compression hold plain JSON text — no migration allowed."""
    db = tmp_path / "t.db"
    Store(db).save_run(_run())
    plain = json.dumps({"root": Node(id="root", intent="root task").model_dump()})
    sqlite3.connect(db).execute(
        "UPDATE runs SET nodes=? WHERE id='r1'", (plain,)).connection.commit()
    assert Store(db).load_runs()["r1"]["nodes"]["root"].intent == "root task"


def test_wal_mode_active(tmp_path):
    db = tmp_path / "t.db"
    Store(db).save_run(_run())
    assert sqlite3.connect(db).execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_concurrent_access_is_serialized(tmp_path):
    """One shared sqlite connection, FastAPI threadpool callers: interleaved
    statements used to return garbage rows (json.loads(None) -> 500s whenever
    the UI fetched runs in parallel). Reads+writes from many threads must not
    corrupt each other."""
    import threading
    st = Store(tmp_path / "t.db")
    st.save_run(_run())
    st.save_approval({"id": "a1", "run_id": "r1", "node_id": "root", "tool": "shell",
                      "args": {"cmd": "true"}, "status": "pending", "result": None,
                      "created": 1.0, "kind": "exec", "attempts": 0})
    errs = []

    def reader():
        for _ in range(60):
            try:
                st.approvals("pending"), st.load_runs(), st.events("r1")
            except Exception as e:          # noqa: BLE001 — the point is no raise at all
                errs.append(e)
                return

    def writer(tag):
        for i in range(60):
            st.save_approval({"id": f"w{tag}-{i}", "run_id": "r1", "node_id": "root",
                              "tool": "shell", "args": {"cmd": "true"},
                              "status": "done", "result": None, "created": 2.0,
                              "kind": "exec", "attempts": 0})
    ts = ([threading.Thread(target=reader) for _ in range(8)]
          + [threading.Thread(target=writer, args=(t,)) for t in range(2)])
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs, f"concurrent store access raised: {errs[:3]}"
    assert len(st.approvals()) == 121


def test_run_markers_survive_a_restart(tmp_path):
    """refined/retried/defer_retry ride the snapshot — they used to live only on
    the run dict and died with the core process (core.refine_writer)."""
    db = tmp_path / "t.db"
    run = _run()
    run["refined"] = ["root.1"]
    run["retried"] = ["root.2"]
    run["defer_retry"] = {"root.1": ["root.3"]}
    Store(db).save_run(run)
    loaded = Store(db).load_runs()
    assert loaded["r1"]["refined"] == ["root.1"]
    assert loaded["r1"]["retried"] == ["root.2"]
    assert loaded["r1"]["defer_retry"] == {"root.1": ["root.3"]}


def test_corrupt_nodes_row_skipped_not_boot_bricking(tmp_path):
    """One damaged snapshot used to raise out of load_runs and kill core boot."""
    db = tmp_path / "t.db"
    st = Store(db)
    st.save_run(_run())
    st.save_run(_run("r2"))
    sqlite3.connect(db).execute(
        "UPDATE runs SET nodes=? WHERE id='r2'",
        (b"\xff\xfe not a snapshot",)).connection.commit()
    loaded = Store(db).load_runs()
    assert set(loaded) == {"r1"}          # r2 skipped, everything else boots


def test_survives_columns_it_does_not_own(tmp_path):
    """Deployed DBs share the runs table with other tools (extra columns added
    after boot). Position-value INSERT/SELECT crashed at boot or clobbered the
    foreign columns on every save — named columns fix both."""
    db = tmp_path / "t.db"
    st = Store(db)
    st.db.execute("ALTER TABLE runs ADD COLUMN external INTEGER DEFAULT 0")
    st.db.execute("ALTER TABLE runs ADD COLUMN ctx TEXT DEFAULT ''")
    st.db.commit()
    run = _run()
    st.save_run(run)                      # INSERT path
    st.db.execute("UPDATE runs SET external=1, ctx='foreign' WHERE id='r1'") \
        .connection.commit()
    run["intent"] = "edited"
    st.save_run(run)                      # UPDATE path must not clobber them
    loaded = Store(db).load_runs()
    assert loaded["r1"]["intent"] == "edited"
    row = st.db.execute("SELECT external, ctx FROM runs WHERE id='r1'").fetchone()
    assert row == (1, "foreign")          # foreign columns untouched
