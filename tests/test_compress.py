"""Context compression: severity-safe log reduction, JSON row crushing,
and the never-compress-errors rule (headroom-style, deterministic)."""
import json

from harness.compress import squash, squash_val


def test_small_and_prose_text_pass_through():
    assert squash("short") == "short"
    prose = ("The quick brown fox jumps over the lazy dog. " * 20)
    assert squash(prose) == prose            # prose: caller's char budget decides


def test_error_lines_survive_compression_verbatim():
    log = "\n".join(["INFO ok line " + str(i) for i in range(50)]
                    + ["FATAL: db connection refused", "Exception: boom"])
    out = squash(log)
    assert "FATAL: db connection refused" in out                 # byte for byte
    assert "Exception: boom" in out
    assert len(out) < len(log)                                   # the noise still compresses


def test_traceback_dumps_pass_through_untouched():
    tb = ("Traceback (most recent call last):\n"
          + "\n".join(f'  File "x.py", line {i}, in run' for i in range(40))
          + "\nValueError: boom")
    assert squash(tb) == tb                                      # middle frames are signal


def test_zero_errors_summary_does_not_protect_the_text():
    log = "\n".join([f"2026-01-01 DEBUG worker {i}" for i in range(60)]
                    + ["0 errors, 0 failures — all tests passed"])
    out = squash(log)
    assert len(out) < len(log) and "lines omitted" in out


def test_log_compression_keeps_errors_warns_and_seams():
    lines = [f"2026-01-01 10:0{i%6}:00 INFO worker starting task {i}" for i in range(40)]
    lines.insert(5, "2026-01-01 10:00:00 WARNING disk usage at 82%")
    lines.insert(30, "2026-01-01 10:00:00 ERROR job 7 failed: timeout")
    lines.append("2026-01-01 10:00:00 ERROR job 9 failed: timeout")   # tail error
    out = squash("\n".join(lines))
    assert "ERROR job 7 failed" in out and "ERROR job 9 failed" in out  # errors survive
    assert "WARNING disk usage at 82%" in out
    assert "lines omitted" in out
    assert len(out) < len("\n".join(lines))


def test_repeated_warning_shapes_collapse():
    lines = [f"2026-01-01 10:00:0{i%6} WARNING retry {i} failed" for i in range(30)]
    out = squash("\n".join(lines))
    assert "WARNING retry 0 failed" in out and "WARNING retry 29 failed" in out
    assert len(out.splitlines()) <= 10                           # window anchors + context only
    assert "lines omitted" in out


def test_json_array_crush_keeps_error_rows_and_counts():
    rows = [{"id": i, "status": "ok", "v": i} for i in range(40)]
    rows[20] = {"id": 20, "status": "error", "v": -1}
    out = squash(json.dumps(rows))
    kept = json.loads(out.split("\n... <")[0])
    assert {"id": 20, "status": "error", "v": -1} in kept          # error rows survive
    assert kept == sorted(kept, key=lambda r: r["id"])             # original order
    assert "of 40 array rows omitted" in out                       # count footer
    assert len(kept) < len(rows) and len(out) < len(json.dumps(rows))


def test_exact_duplicate_rows_collapse_to_one():
    rows = [{"same": True} for _ in range(30)]
    out = squash(json.dumps(rows))
    kept = json.loads(out.split("\n... <")[0])
    assert len(kept) == 1                                          # one example + count
    assert "29 of 30" in out


def test_squash_val_walks_structures():
    res = {"stdout": "\n".join(f"INFO line {i}" for i in range(60)),
           "rc": 0, "meta": {"log": "\n".join(f"DEBUG x{i}" for i in range(60))}}
    out = squash_val(res)
    assert out["rc"] == 0
    assert len(out["stdout"]) < len(res["stdout"])
    assert len(out["meta"]["log"]) < len(res["meta"]["log"])
