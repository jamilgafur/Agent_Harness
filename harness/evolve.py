"""Self-evolution: the two loops that let the harness adapt and grow on its own.

- compose: a plan naming a capability the tool registry lacks is a GAP, not an
  error — the LLM writes one declarative skill (desc / args / shell template) and
  the sandbox turns it into a real tool via the ordinary /create_skill path. New
  intents can demand tools that did not exist when the code was written.
- lessons: when a run goes quiet its outcome is distilled into one lesson (which
  tools worked, which failed, with an example failure) and persisted; the next
  plan for a similar task reads the relevant lessons first. Plans evolve instead
  of restarting from zero.

Deterministic parts (distillation, ranking) are pure over run dicts; the only LLM
call is compose_skill, whose seam tests replace. Nothing here imports core —
core wires these in (decompose/exec gaps, report, claim)."""
import re
from typing import Any

from .models import SkillIn

SKILL_NAME = re.compile(r"^[a-z][a-z0-9_]{0,40}$")   # same shape the sandbox files


class ComposeError(ValueError):
    """The composed spec is unusable — the caller falls back to its old error
    path (the 'unknown tool' validation error feeding the planner's repair loop)."""


# ---------- compose: capability gap -> new tool ----------
SKILL_SCHEMA = {
    "type": "object",
    "properties": {
        "desc": {"type": "string"},
        "required": {"type": "array", "items": {"type": "string"}},
        "cmd": {"type": "string"},
    },
    "required": ["desc", "required", "cmd"],
}

_SYSTEM = """You compose ONE new shell tool for an agent harness. Reply JSON only:
{"desc": "one line", "required": ["arg", ...], "cmd": "posix shell template"}.
- cmd runs in a shared workspace and must accomplish the task with standard
  command-line tools; use {arg} placeholders exactly for every name in required.
- Every placeholder in cmd MUST appear in required, and vice versa.
- No commentary, no markdown — the JSON object only."""


def _gap_prompt(gap: dict[str, Any]) -> str:
    return (f"Task the new tool must accomplish: {gap.get('intent', '')}\n"
            f"The plan calls it: {gap.get('tool', '')} "
            f"(keep the semantics of that name)\n"
            f"Argument names the plan passes: {list(gap.get('args') or [])}\n"
            f"Existing tools (do NOT re-invent these): "
            f"{', '.join(gap.get('available') or [])}")


def compose_skill(gap: dict[str, Any], cfg: dict[str, Any]) -> SkillIn:
    """One LLM call turns a capability gap into a validated SkillIn whose name is
    the tool name the plan already used. gap: {tool, intent, args (names), available}."""
    from .llm import make_llm          # lazy: importable with no runner configured

    tool = str(gap.get("tool") or "").strip()
    if not SKILL_NAME.match(tool):
        # the plan must reference the composed tool by its own name — a name the
        # sandbox cannot file is a gap no skill can fill
        raise ComposeError(f"tool name {tool!r} cannot become a skill name")
    out = make_llm(cfg).chat_json(_SYSTEM, _gap_prompt(gap), model=str(cfg.get("model") or ""),
                                  temperature=0.2, schema=SKILL_SCHEMA)
    if not isinstance(out, dict):
        raise ComposeError("composer returned no spec")
    required = [str(k).strip() for k in out.get("required") or [] if str(k).strip()]
    cmd = str(out.get("cmd") or "")
    if not cmd.strip():
        raise ComposeError("composer returned an empty cmd template")
    extra = set(re.findall(r"\{(\w+)\}", cmd)) - set(required)
    if extra:
        raise ComposeError(f"placeholder(s) {sorted(extra)} missing from required args")
    return SkillIn(name=tool, desc=str(out.get("desc") or "")[:200],
                   required=required, cmd=cmd)


# ---------- lessons: finished run -> one distilled row ----------
def finished(run: dict[str, Any]) -> bool:
    """A run is finished when nothing is live (PENDING/RUNNING/REPAIRING/WAITING)."""
    nodes = run.get("nodes") or {}
    return bool(nodes) and all(
        n.state.value not in ("PENDING", "RUNNING", "REPAIRING", "WAITING")
        for n in nodes.values())


def record(store, run: dict[str, Any]) -> bool:
    """Distill one finished run into one lesson row AND its tool outcomes into
    the cross-run track record. Idempotent per run (the store keys lessons by
    run_id): stats only bump when the lesson row actually lands."""
    if not finished(run):
        return False
    nodes = run["nodes"]
    head = nodes.get("root") or next(iter(nodes.values()))
    text = head.result.get("text") if isinstance(head.result, dict) else None
    outcome = "answered" if text else head.state.value.lower()
    ok: dict[str, int] = {}
    bad: dict[str, int] = {}
    hints: dict[str, str] = {}
    for n in nodes.values():
        if not n.tool or n.tool == "llm":
            continue
        if n.state.value == "DONE":
            ok[n.tool] = ok.get(n.tool, 0) + 1
        elif n.state.value in ("FAILED", "ESCALATED", "BLOCKED"):
            bad[n.tool] = bad.get(n.tool, 0) + 1
            hints.setdefault(n.tool, n.hint)
    detail = " · ".join([f"{t} ok×{c}" for t, c in sorted(ok.items())]
                        + [f"{t} failed×{c}" for t, c in sorted(bad.items())]) \
        or "no tool calls"
    first_hint = next(iter(hints.values()), "")
    if first_hint:
        detail += f" (e.g. {first_hint[:120]})"
    if not store.add_lesson(str(run.get("id", "?")), str(run.get("intent", ""))[:200],
                            outcome, detail[:400]):
        return False
    for t in ok:
        store.bump_tool(t, True)
    for t in bad:
        store.bump_tool(t, False, hints.get(t, ""))
    return True


def tool_brief(store, only: str | None = None) -> str:
    """Cross-run tool track record for the planner (and for one tool's repair):
    which capabilities have a history and what went wrong when they failed."""
    rows = store.tool_stats()
    if only:
        rows = [r for r in rows if r["tool"] == only]
    out = []
    for r in rows:
        s = f"{r['tool']}: {r['ok']} ok / {r['bad']} failed"
        if r.get("hint"):
            s += f" (last failure: {r['hint'][:80]})"
        out.append(s)
    return "; ".join(out)


# ---------- brief: the lessons a planner should see ----------
_STOP = {"the", "a", "an", "of", "for", "and", "or", "to", "in", "on", "with",
         "how", "what", "is", "are", "do", "does", "me", "my", "i", "it", "this",
         "that", "tell", "about", "please", "write", "make"}


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in _STOP}


def brief(store, task: str, k: int = 3) -> str:
    """The past-run lessons most relevant to `task`, formatted for a planner
    prompt. Empty when nothing relevant was learned yet — never noise."""
    rows = store.lessons(limit=50)
    want = _words(task)
    rel = [r for r in rows if want & _words(r["task"])]
    rel.sort(key=lambda r: (len(want & _words(r["task"])), r["ts"]), reverse=True)
    return "\n".join(f'- "{r["task"][:100]}" → {r["outcome"]}: {r["detail"]}'
                     for r in rel[:k])
