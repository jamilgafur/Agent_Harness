"""Agent layer: leases, stale reports, redirect, patch approvals, heartbeats, events."""
import asyncio
import time

import pytest
from fastapi.testclient import TestClient

import harness.core as core
from harness.models import DecisionIn, Node, NodeState


@pytest.fixture()
def client(tmp_path):
    core.POLICY["confirm_actions"] = True
    core.POLICY["auto_approve"] = []
    core.POLICY["max_repairs"] = 2
    core.POLICY["approve_dag_edits"] = False
    core.POLICY["claim_lease_seconds"] = 120
    core.store = core.Store(tmp_path / "t.db")
    core.RUNS.clear()
    core.agents.clear()
    return TestClient(core.app)


def abstract_run(client, intent="big task"):
    r = client.post("/runs", json={"nodes": [{"id": "root", "intent": intent}]})
    assert r.status_code == 200, r.text
    return r.json()["run_id"]


def test_lease_requeues_stale_running_node(client):
    run_id = abstract_run(client)
    claim = client.post("/claim", json={"agent_id": "a1"}).json()
    assert claim["node"]["id"] == "root"
    # no fresh claim: same node not handed out twice
    assert client.post("/claim", json={"agent_id": "a2"}).json()["node"] is None
    # age the claim past the lease, then an arrive triggers the sweep
    core.RUNS[run_id]["nodes"]["root"].claimed_at = time.time() - 999
    claim2 = client.post("/claim", json={"agent_id": "a2"}).json()
    assert claim2["node"]["id"] == "root" and claim2["node"]["state"] == "RUNNING"
    assert claim2["node"]["hint"] == "lease expired (agent died?)"
    events = client.get(f"/runs/{run_id}/events").json()
    assert any(e["kind"] == "lease" for e in events)


def test_lease_skips_nodes_with_pending_approval(client, monkeypatch):
    r = client.post("/runs", json={"nodes": [
        {"id": "w", "intent": "write", "tool": "write_file",
         "args": {"path": "f", "content": "c"}, "success_predicate": "ok"}]})
    run_id = r.json()["run_id"]
    client.post("/claim", json={"agent_id": "a1"})
    pend = client.post(f"/runs/{run_id}/exec", json={
        "node_id": "w", "tool": "write_file", "args": {"path": "f", "content": "c"}}).json()
    assert pend["status"] == "pending"
    core.RUNS[run_id]["nodes"]["w"].claimed_at = time.time() - 999
    # sweep must NOT requeue a node waiting on a human decision
    assert client.post("/claim", json={"agent_id": "a2"}).json()["node"] is None
    assert core.RUNS[run_id]["nodes"]["w"].state == NodeState.RUNNING


def test_report_taken_once_then_stale_rejected(client):
    # one report per claim is accepted; anything after it is 409 "stale"
    run_id = abstract_run(client)
    client.post("/claim", json={"agent_id": "a1"})
    core.RUNS[run_id]["nodes"]["root"].claimed_at = time.time() - 999
    client.post("/claim", json={"agent_id": "a2"})  # requeues, a2 now owns it
    first = client.post(f"/runs/{run_id}/nodes/root/result", json={"state": "FAILED"})
    assert first.status_code == 200
    dupe = client.post(f"/runs/{run_id}/nodes/root/result",
                       json={"state": "FAILED", "hint": "late"})
    assert dupe.status_code == 409 and "stale" in dupe.json()["detail"]


def test_redirect_hands_off_and_claim_recovers(client):
    run_id = abstract_run(client)
    client.post("/claim", json={"agent_id": "a1"})
    r = client.post(f"/runs/{run_id}/nodes/root/redirect",
                    json={"agent_id": "a1", "reason": "needs a different skill"})
    assert r.status_code == 200
    node = client.get(f"/runs/{run_id}").json()["nodes"]["root"]
    assert node["state"] == "PENDING" and "redirected by a1" in node["hint"]
    claim = client.post("/claim", json={"agent_id": "a2"}).json()
    assert claim["node"]["id"] == "root"
    # redirect on a non-RUNNING node is rejected
    nxt = client.post(f"/runs/{run_id}/nodes/root/redirect",
                      json={"agent_id": "a2", "reason": "x"})
    assert nxt.status_code == 200  # a2 owns it (RUNNING) -> fine
    events = client.get(f"/runs/{run_id}/events").json()
    assert sum(1 for e in events if e["kind"] == "redirect") == 2


def test_decompose_state_guard_and_forward_deps(client):
    run_id = abstract_run(client)
    # forward sibling dep -> validation error, not silent drop
    bad = client.post(f"/runs/{run_id}/nodes/root/decompose", json={"children": [
        {"intent": "a", "deps": [0]},
    ]})
    assert bad.status_code == 400 and "earlier sibling" in str(bad.json())
    # claim+complete root via settle trick: report DONE after marking RUNNING
    client.post("/claim", json={"agent_id": "a1"})
    client.post(f"/runs/{run_id}/nodes/root/result", json={"state": "DONE", "result": 1})
    guarded = client.post(f"/runs/{run_id}/nodes/root/decompose",
                          json={"children": [{"intent": "late"}]})
    assert guarded.status_code == 400 and "state DONE" in str(guarded.json())


def test_patch_approval_flow(client):
    core.POLICY["approve_dag_edits"] = True
    run_id = abstract_run(client)
    client.post("/claim", json={"agent_id": "a1"})
    d = client.post(f"/runs/{run_id}/nodes/root/decompose", json={"children": [
        {"intent": "first"}, {"intent": "second", "deps": [0]},
    ]})
    assert d.status_code == 200 and d.json()["status"] == "pending_approval"
    # parent stays RUNNING; patch NOT applied yet
    assert client.get(f"/runs/{run_id}").json()["nodes"]["root"]["state"] == "RUNNING"
    # approve with EDITED children (edit-and-resubmit)
    resp = client.post(f"/approvals/{d.json()['exec_id']}", json={
        "decision": "approve",
        "args": {"children": [{"intent": "edited child"}]},
    })
    assert resp.status_code == 200, resp.text
    assert resp.json()["result"]["applied"] is True
    run = client.get(f"/runs/{run_id}").json()
    assert run["nodes"]["root"]["state"] == "WAITING"
    assert run["nodes"]["root.1"]["intent"] == "edited child"
    core.POLICY["approve_dag_edits"] = False


def test_patch_rejection_repairs_with_hint(client):
    core.POLICY["approve_dag_edits"] = True
    run_id = abstract_run(client)
    client.post("/claim", json={"agent_id": "a1"})
    d = client.post(f"/runs/{run_id}/nodes/root/decompose",
                    json={"children": [{"intent": "x"}]}).json()
    resp = client.post(f"/approvals/{d['exec_id']}", json={"decision": "reject"})
    assert resp.status_code == 200 and resp.json()["status"] == "rejected"
    node = client.get(f"/runs/{run_id}").json()["nodes"]["root"]
    assert node["state"] == "REPAIRING" and "rejected" in node["hint"]
    # REPAIRING is re-claimable: the loop closes
    assert client.post("/claim", json={"agent_id": "a1"}).json()["node"]["id"] == "root"
    core.POLICY["approve_dag_edits"] = False


def test_heartbeat_registry_and_events_persist(client):
    run_id = abstract_run(client)
    hb = client.post("/heartbeat", json={"agent_id": "a9", "run_id": run_id,
                                         "node_id": "root", "phase": "decomposing"})
    assert hb.status_code == 200
    agents = client.get("/agents").json()
    assert agents["a9"]["alive"] and agents["a9"]["phase"] == "decomposing"
    agents["a9"]["last_seen"] = 0  # stale
    # events survive a simulated restart
    client.post("/claim", json={"agent_id": "a9"})
    core.RUNS.clear()
    core.RUNS.update(core.store.load_runs())
    events = client.get(f"/runs/{run_id}/events").json()
    kinds = [e["kind"] for e in events]
    assert "run" in kinds and "task" in kinds


def test_dead_agents_are_pruned_and_health_counts_alive(client):
    """Agent containers restart under new ids: entries unseen for PRUNE_S are
    dropped, and /health reports ALIVE agents (plus a since-start total) — the
    old lifetime counter showed every id ever seen ('157 agents')."""
    core.agents.clear()
    core.agents.seen("fresh")
    core.agents._agents["ancient"] = {"last_seen": 0.0, "run_id": "",
                                      "node_id": "", "phase": ""}
    agents = client.get("/agents").json()
    assert "fresh" in agents and "ancient" not in agents
    h = client.get("/health").json()
    assert h["agents"] == 1 and h["agents_seen"] == 1


def test_alg2_visited_agent_avoidance(client):
    r = client.post("/runs", json={"nodes": [
        {"id": "x", "intent": "task x", "tool": "write_file",
         "args": {"path": "x", "content": "1"}, "success_predicate": "p"},
        {"id": "y", "intent": "task y", "tool": "write_file",
         "args": {"path": "y", "content": "1"}, "success_predicate": "p"}]})
    run_id = r.json()["run_id"]
    first = client.post("/claim", json={"agent_id": "a1"}).json()["node"]["id"]
    client.post(f"/runs/{run_id}/nodes/{first}/redirect",
                json={"agent_id": "a1", "reason": "not my skill"})
    # a1 redirected it: next claim must avoid it (Algorithm 2: Candidates \ Visited)
    c2 = client.post("/claim", json={"agent_id": "a1"}).json()
    assert c2["node"]["id"] != first
    # a1 redirects the other too -> visited everywhere -> bottom (no node)
    client.post(f"/runs/{run_id}/nodes/{c2['node']['id']}/redirect",
                json={"agent_id": "a1", "reason": "nope"})
    assert client.post("/claim", json={"agent_id": "a1"}).json()["node"] is None
    # another agent is unvisited -> claims fine
    assert client.post("/claim", json={"agent_id": "a2"}).json()["node"] is not None
    # user retry clears the visited set -> a1 is eligible again
    client.post(f"/runs/{run_id}/patch",
                json={"ops": [{"op": "retry_node", "node_id": first}], "reason": "fix"})
    assert client.post("/claim", json={"agent_id": "a1"}).json()["node"]["id"] == first


def test_delete_run_and_policy_edit(client):
    run_id = abstract_run(client)
    assert client.delete(f"/runs/{run_id}").status_code == 409  # still active
    client.post("/claim", json={"agent_id": "a1"})
    client.post(f"/runs/{run_id}/nodes/root/result", json={"state": "DONE", "result": 1})
    assert client.delete(f"/runs/{run_id}").status_code == 200
    assert client.get(f"/runs/{run_id}").status_code == 404
    ok = client.post("/policy", json={"max_agents": 4, "approve_dag_edits": False})
    assert ok.status_code == 200 and ok.json()["max_agents"] == 4
    budget = client.post("/policy", json={"max_depth": 3})   # budget edits land, clamped
    assert budget.status_code == 200 and budget.json()["max_depth"] == 3
    bad = client.post("/policy", json={"max_depth": "three"})  # typo'd type rejects
    assert bad.status_code == 400
    assert client.post("/policy", json={"nope": 1}).status_code == 400
    core.POLICY["max_agents"] = 2
    core.POLICY["approve_dag_edits"] = False
    core.POLICY["max_depth"] = core.DEFAULT_MAX_DEPTH


def test_two_decisions_on_one_card_run_the_tool_once(tmp_path, monkeypatch):
    """Double-click (or a second tab) on approve: both decisions used to pass
    the pending check before either executed, so the mutation ran twice."""
    core.store = core.Store(tmp_path / "t.db")
    core.RUNS.clear()
    run = {"id": "r1", "created": time.time(), "intent": "x", "phase": "executing",
           "nodes": {"root": Node(id="root", intent="do", tool="shell",
                                 args={"cmd": "echo hi"}, success_predicate="ok",
                                 state=NodeState.RUNNING, attempts=1)},
           "constraints": [], "prompts": {}, "params": {},
           "stats": {"llm_calls": 0, "execs": 0, "approvals": 0, "patches": 0}}
    core.RUNS["r1"] = run
    core.store.save_run(run)
    core.store.save_approval({"id": "ap1", "run_id": "r1", "node_id": "root",
                              "kind": "exec", "tool": "shell", "args": {"cmd": "echo hi"},
                              "attempts": 1, "status": "pending", "result": None,
                              "created": time.time()})
    executed = []

    async def slow_exec(tool, args):      # the await where the 2nd decision used to slip in
        executed.append(args)
        await asyncio.sleep(0.05)
        return {"rc": 0, "stdout": "ok"}

    monkeypatch.setattr(core, "_exec_tool", slow_exec)

    async def race():
        return await asyncio.gather(
            core.decide("ap1", DecisionIn(decision="approve")),
            core.decide("ap1", DecisionIn(decision="approve")),
            return_exceptions=True)

    res = asyncio.run(race())
    assert len(executed) == 1                                  # tool ran exactly once
    assert sum(1 for r in res if isinstance(r, Exception)) == 1  # the loser got 409


def test_heartbeat_renews_the_claim_lease(client):
    """Work longer than claim_lease_seconds must keep its node: the heartbeat is
    the lease renewal (agent/base.py's loop promises exactly this)."""
    run_id = abstract_run(client)
    client.post("/claim", json={"agent_id": "a1"})
    node = core.RUNS[run_id]["nodes"]["root"]
    node.claimed_at = time.time() - 999
    r = client.post("/heartbeat", json={"agent_id": "a1", "run_id": run_id,
                                        "node_id": "root", "phase": "decomposing"})
    assert r.status_code == 200
    assert node.claimed_at > time.time() - 60          # lease renewed
    assert client.post("/claim", json={"agent_id": "a2"}).json()["node"] is None
    assert node.state == NodeState.RUNNING             # not stolen


def test_report_rejects_a_foreign_agents_result(client):
    """A late result from a deposed agent must not land on the new claim."""
    run_id = abstract_run(client)
    client.post("/claim", json={"agent_id": "a1"})
    foreign = client.post(f"/runs/{run_id}/nodes/root/result",
                          json={"state": "DONE", "result": {"text": "x"},
                                "agent_id": "a2"})
    assert foreign.status_code == 409 and "claimed by a1" in foreign.json()["detail"]
    own = client.post(f"/runs/{run_id}/nodes/root/result",
                      json={"state": "DONE", "result": {"text": "x"}, "agent_id": "a1"})
    assert own.status_code == 200
