"""Self-evolution: cross-run lesson memory + capability-gap skill composition.

The distillation/ranking are deterministic (no LLM); compose_skill's LLM call is
stubbed at the make_llm seam. Core wiring (decompose/exec/report/claim) is
exercised in test_core_api.py."""
import pytest

from harness import evolve
from harness.models import Node, NodeState
from harness.store import Store


def mk_run(rid="r1", intent="survey vLLM vs TGI serving costs"):
    return {"id": rid, "intent": intent, "nodes": {
        "root": Node(id="root", intent=intent, state=NodeState.DONE,
                     result={"text": "the answer"}),
        "root.1": Node(id="root.1", intent="gather benchmarks", tool="web_search",
                       state=NodeState.DONE, result={"results": []}),
        "root.2": Node(id="root.2", intent="write the paper", tool="write_file",
                       state=NodeState.ESCALATED, hint="disk full"),
    }}


def test_record_distills_a_finished_run_once(tmp_path):
    s = Store(tmp_path / "t.db")
    run = mk_run()
    assert evolve.record(s, run) is True
    assert evolve.record(s, run) is False            # idempotent per run_id
    rows = s.lessons()
    assert len(rows) == 1
    assert rows[0]["task"] == "survey vLLM vs TGI serving costs"
    assert rows[0]["outcome"] == "answered"          # head holds the answer text
    assert "web_search ok×1" in rows[0]["detail"]
    assert "write_file failed×1" in rows[0]["detail"] and "disk full" in rows[0]["detail"]


def test_record_ignores_a_live_run_and_a_silent_head(tmp_path):
    s = Store(tmp_path / "t.db")
    live = mk_run()
    live["nodes"]["root.3"] = Node(id="root.3", intent="more", state=NodeState.PENDING)
    assert evolve.record(s, live) is False and s.lessons() == []
    silent = mk_run(rid="r2")
    silent["nodes"]["root"].result = {}
    assert evolve.record(s, silent) is True
    assert s.lessons()[0]["outcome"] == "done"       # terminal but answerless


def test_brief_ranks_relevant_lessons_and_never_noises(tmp_path):
    s = Store(tmp_path / "t.db")
    s.add_lesson("a", "compare vLLM vs TGI serving costs", "answered", "web_search ok×4")
    s.add_lesson("b", "debug a flaky CI pipeline", "failed", "shell failed×2")
    b = evolve.brief(s, "benchmark vLLM against TGI for production")
    assert "vLLM vs TGI" in b and "web_search ok×4" in b
    assert "CI pipeline" not in b                    # irrelevant lesson stays out
    assert evolve.brief(s, "zzz qqq unrelated words") == ""
    assert evolve.brief(Store(tmp_path / "empty.db"), "anything at all") == ""


class StubLlm:
    def __init__(self, out):
        self.out, self.calls = out, 0

    def chat_json(self, *a, **k):
        self.calls += 1
        return self.out


def test_compose_skill_turns_a_gap_into_a_validated_spec(monkeypatch):
    stub = StubLlm({"desc": "extract text from a PDF", "required": ["path"],
                    "cmd": "pdftotext {path} -"})
    import harness.llm as llm
    monkeypatch.setattr(llm, "make_llm", lambda cfg: stub)   # compose_skill's lazy seam
    spec = evolve.compose_skill(
        {"tool": "pdf_extract", "intent": "pull text from the report PDF",
         "args": ["path"], "available": ["shell", "web_search"]}, {"model": "m"})
    assert spec.name == "pdf_extract"                # the plan's name wins
    assert spec.required == ["path"] and "pdftotext" in spec.cmd
    assert stub.calls == 1


def test_compose_skill_rejects_unusable_specs(monkeypatch):
    import harness.llm as llm
    stub = StubLlm({"desc": "d", "required": ["path"], "cmd": "cat {other}"})
    monkeypatch.setattr(llm, "make_llm", lambda cfg: stub)
    with pytest.raises(evolve.ComposeError, match="placeholder"):
        evolve.compose_skill({"tool": "t_x", "intent": "i", "args": [],
                              "available": []}, {"model": "m"})
    stub2 = StubLlm(None)
    monkeypatch.setattr(llm, "make_llm", lambda cfg: stub2)
    with pytest.raises(evolve.ComposeError, match="no spec"):
        evolve.compose_skill({"tool": "t_x", "intent": "i", "args": [],
                              "available": []}, {"model": "m"})
    # a tool name the sandbox cannot file is a gap no skill can fill — refused
    # BEFORE the LLM is ever called
    def boom(cfg):
        raise AssertionError("LLM must not be called for a bad name")
    monkeypatch.setattr(llm, "make_llm", boom)
    with pytest.raises(evolve.ComposeError, match="skill name"):
        evolve.compose_skill({"tool": "PDF Extract!", "intent": "i", "args": [],
                              "available": []}, {"model": "m"})


def test_tool_track_record_accumulates_across_runs(tmp_path):
    """The tool track record is what steers future plans away from capabilities
    that keep failing (e.g. a composed skill that never works). It bumps only
    when the lesson row lands — record() twice must not double-count."""
    s = Store(tmp_path / "t.db")
    assert evolve.record(s, mk_run()) is True
    assert evolve.record(s, mk_run()) is False
    stats = {r["tool"]: r for r in s.tool_stats()}
    assert stats["web_search"] == {"tool": "web_search", "ok": 1, "bad": 0, "hint": ""}
    assert stats["write_file"]["ok"] == 0 and stats["write_file"]["bad"] == 1
    assert stats["write_file"]["hint"] == "disk full"
    b = evolve.tool_brief(s)
    assert "web_search: 1 ok / 0 failed" in b
    assert "write_file: 0 ok / 1 failed (last failure: disk full)" in b
    assert evolve.tool_brief(s, only="web_search") == "web_search: 1 ok / 0 failed"
    assert evolve.tool_brief(s, only="never_used") == ""
