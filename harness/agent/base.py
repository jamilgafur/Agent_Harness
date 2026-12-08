"""Base agent: identity, core transport, heartbeat, claim/result plumbing.

Every worker-side concern that touches the core HTTP API (but never the LLM)
lives here; LLM-facing behavior is layered on by the mixins in planning.py,
writing.py and judging.py, and composed into `Agent` in worker.py.

Loop tunables (POLL / APPROVAL_TIMEOUT / HEARTBEAT) live in this module and are
read as module globals at call time, so tests patch them at
``harness.agent.base.<NAME>``.
"""
import faulthandler
import os
import signal
import socket
import time
from typing import Any

import httpx

from ..config import load
from ..llm import LLMAPIError, make_llm

# debug: `docker compose kill -s USR1 agent` dumps a live traceback to the logs
signal.signal(signal.SIGUSR1, lambda *_: faulthandler.dump_traceback())

CFG = load()
POLICY: dict[str, Any] = CFG["policy"]
AGENT_ID = os.environ.get("AGENT_ID") or f"agent-{socket.gethostname()[-4:]}"  # unique per scaled container
POLL = float(os.environ.get("POLL_INTERVAL", "2"))
AGENT_THREADS = int(os.environ.get("AGENT_THREADS", "3"))
"""Concurrent nodes handled by THIS agent process (independent branches run in
parallel without --scale). Wall-time gains need an endpoint that serves
concurrent requests (ollama num_parallel>1 / multiple models); a single-slot
runner just queues them."""
APPROVAL_TIMEOUT = float(os.environ.get("APPROVAL_TIMEOUT", "1800"))  # unanswered card gives up
HEARTBEAT = float(os.environ.get("HEARTBEAT_SECONDS", POLICY.get("heartbeat_seconds", 5)))
CORE = CFG["core_url"]


def _llm_down(exc: BaseException) -> bool:
    """LLM runner unreachable/mid-crash: timeouts, disconnects, server 5xx.
    Distinguishes 'infra paused' from 'this node is bad' — the repair loop must
    not spend a node's attempts waiting out a wedged ollama (300s timeouts) or
    a rate-limited/overloaded hosted endpoint (BYOK)."""
    if isinstance(exc, (httpx.ReadTimeout, httpx.RemoteProtocolError,
                      httpx.ConnectError, httpx.ConnectTimeout)):
        return True
    if isinstance(exc, LLMAPIError):
        return exc.status_code == 429 or exc.status_code >= 500
    return type(exc).__name__ == "ResponseError" and getattr(exc, "status_code", 0) >= 500


class BaseAgent:
    """Transport + liveness for one worker: heartbeat, claim-side reads of the
    run state, approval/exec polling, and the terminal result report.

    Subclass mixins add the LLM-facing duties (planning, writing, judging) and
    worker.py's Agent adds the claim loop and node dispatch.
    """

    def __init__(self) -> None:
        self.llm = make_llm(CFG)   # Ollama or BYOK endpoint (harness.toml / env)
        self.http = httpx.Client(base_url=CORE, timeout=30)
        self.phase = "idle"
        self.position: dict[str, str] = {"run_id": "", "node_id": ""}
        self._held: dict[str, dict[str, str]] = {}   # node_id -> heartbeat payload

    # ---------- heartbeat (III-B Heartbeat) ----------
    def _heartbeat_loop(self) -> None:
        """POST phase + position forever; keeps EVERY held claim lease alive
        during long LLM calls (concurrent handle() threads hold one lease each).
        Failures are silent — liveness is best-effort."""
        while True:
            try:
                held = list(self.__dict__.get("_held", {}).values())
                if not held:
                    held = [{"run_id": self.position.get("run_id", ""),
                             "node_id": self.position.get("node_id", ""),
                             "phase": self.phase}]
                for pos in held:
                    self.http.post("/heartbeat", json={"agent_id": AGENT_ID, **pos})
            except Exception:
                pass
            time.sleep(HEARTBEAT)

    def _set(self, phase: str, run_id: str = "", node_id: str = "") -> None:
        self.phase = phase
        self.position = {"run_id": run_id, "node_id": node_id}
        if run_id and node_id:   # keep this node's lease beating (threads: several at once)
            self.__dict__.setdefault("_held", {})[node_id] = {
                "run_id": run_id, "node_id": node_id, "phase": phase}

    def _release(self, node_id: str) -> None:
        """A node finished (reported): its lease no longer needs beating."""
        self.__dict__.setdefault("_held", {}).pop(node_id, None)
        if not self.__dict__.get("_held"):
            self.phase = "idle"
            self.position = {"run_id": "", "node_id": ""}

    # ---------- run-state reads ----------
    def _upstream(self, run_id: str, node: dict[str, Any]) -> dict[str, Any]:
        """Traverse the DAG upward (deps + parents) and gather ancestor results.
        Runs pull the run state once — every read is an API call the core can audit."""
        try:
            nodes = self.http.get(f"/runs/{run_id}").json()["nodes"]
        except Exception:
            return {}
        out: dict[str, Any] = {}
        todo = list(node.get("deps") or []) + ([node["parent"]] if node.get("parent") else [])
        seen = set(todo)
        while todo:
            nid = todo.pop()
            anc = nodes.get(nid)
            if not anc:
                continue
            if anc.get("state") == "DONE" and anc.get("result") is not None:
                out[nid] = anc["result"]
            ups = list(anc.get("deps") or []) + ([anc["parent"]] if anc.get("parent") else [])
            for up in ups:
                if up and up not in seen:
                    seen.add(up)
                    todo.append(up)
        return out

    # ---------- approval round-trips ----------
    def _wait(self, exec_id: str) -> dict[str, Any]:
        """Poll an approval/exec until decided. Result dicts carry rc>=-1;
        rejected-by-user returns rc=-2; an unanswered card returns rc=-3 after
        APPROVAL_TIMEOUT so the node requeues and this agent moves on (a card
        left overnight must not hold the agent forever)."""
        deadline = time.time() + APPROVAL_TIMEOUT
        while True:
            if time.time() > deadline:
                return {"rc": -3, "stderr": f"approval unanswered after {APPROVAL_TIMEOUT}s"}
            time.sleep(POLL)
            st = self.http.get(f"/exec/{exec_id}").json()
            if st["status"] == "done":
                return st["result"]
            if st["status"] == "rejected":
                return {"rc": -2, "stderr": "rejected by user"}
            if st["status"] == "stale":
                # core already refused to replay it (node moved on / run gone):
                # waiting out APPROVAL_TIMEOUT on a dead card wedges the agent
                return {"rc": -3, "stderr": "approval went stale — node moved on"}

    def exec_via_core(self, run_id: str, node: dict[str, Any]) -> dict[str, Any]:
        """Run a tool through the core's exec mediator (sandbox + approvals)."""
        r = self.http.post(f"/runs/{run_id}/exec",
                           json={"node_id": node["id"], "tool": node["tool"],
                                 "args": node.get("args", {})})
        data = r.json()
        if r.status_code != 200:
            return {"rc": -1, "stderr": f"exec rejected: {data}"}
        if data["status"] == "done":
            return data["result"]
        return self._wait(data["exec_id"])

    # ---------- terminal report ----------
    _tok_mark = (0, 0)   # token counters at the previous report (per-node deltas)

    def report(self, run_id: str, node: dict[str, Any], state: str,
               result: Any = None, hint: str = "", before: int = 0) -> None:
        """DONE/FAILED with the node's LLM-call delta (budget governor input)
        and measured token usage (the provider's own counts, opencode-style).
        Real clients expose per-thread counts (llm.tl_counts): concurrent
        handle() threads share one client, so deltas are taken per thread and
        stay exact; plain counters fall back to the since-last-report marks.
        A 409 means the lease expired underneath us — the report is stale."""
        tl = self.llm.tl_counts() if hasattr(self.llm, "tl_counts") else None
        if tl is not None:
            while len(tl) < 5:      # [calls, in, out, mark_in, mark_out]
                tl.append(0)
            calls, tin, tout = tl[0] - before, tl[1] - tl[3], tl[2] - tl[4]
            tl[3], tl[4] = tl[1], tl[2]
        else:
            calls = self.llm.calls - before
            tin = getattr(self.llm, "tokens_in", 0) - self._tok_mark[0]
            tout = getattr(self.llm, "tokens_out", 0) - self._tok_mark[1]
            self._tok_mark = (getattr(self.llm, "tokens_in", 0),
                              getattr(self.llm, "tokens_out", 0))
        r = self.http.post(f"/runs/{run_id}/nodes/{node['id']}/result",
                           json={"state": state, "result": result, "hint": hint,
                                 "llm_calls": calls,
                                 "tokens_in": tin, "tokens_out": tout,
                                 "agent_id": AGENT_ID})
        if r.status_code == 409:
            print(f"[{AGENT_ID}] stale report for {node['id']} ignored (lease expired)")
