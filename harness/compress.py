"""Context compression: shrink tool output before it reaches an LLM prompt.

Deterministic and local (headroom-style rules, no model):
- logs are reduced to severity-relevant lines with "... <N lines omitted>" seams
  and error lines kept BYTE-FOR-BYTE,
- repeated JSON array rows are crushed to a small representative sample,
- error dumps and tracebacks pass through UNTOUCHED — there the middle IS the
  signal — and prose is left for the caller's char budget.

`squash` handles one text blob; `squash_val` walks a tool-result structure.
"""
import json
import re
from typing import Any

SMALL = 400          # chars — below this, compression only risks losing signal
MAX_ROWS = 12        # representative JSON array rows kept
_WARN_KEEP = 5       # deduped warning shapes kept
_ERR_KEEP = 10       # error lines kept from each end of the run
_CTX = 3             # context lines kept around every surviving line

_ERROR_KW = ("error", "fail", "exception", "traceback", "fatal", "panic", "crash")
# classification by the FIRST level word in the line (the level is a prefix
# field in real logs: "WARNING retry 3 failed" is a warning, not an error)
_LEVEL_RE = re.compile(
    r"\b(ERRORS?|EXCEPTION|TRACEBACK|FATAL|CRITICAL|FAILURE|FAILED|FAIL|"
    r"WARN(?:ING)?|INFO|DEBUG|TRACE)\b", re.I)
_SCORE = {"ERROR": 1.0, "ERRORS": 1.0, "EXCEPTION": 1.0, "TRACEBACK": 1.0,
          "FATAL": 1.0, "CRITICAL": 1.0, "FAILURE": 1.0,
          "FAILED": 1.0, "FAIL": 1.0, "WARNING": 0.5, "WARN": 0.5,
          "INFO": 0.1, "DEBUG": 0.05, "TRACE": 0.02}
# a summary/verdict line is worth keeping whole (headroom boosts summaries 0.4)
_SUMMARY = re.compile(r"\b(\d+/\d+|total|summary|overall|result|verdict|"
                      r"passed|completed|done)\b", re.I)


def _dense_error(text: str) -> bool:
    """Error dumps and tracebacks: nearly every line is failure signal and the
    middle frames matter — never touch these (headroom's error-protection rule,
    scoped to density so a lone error line in a big log still gets compressed)."""
    if "traceback (most recent call last)" in text.lower():
        return True
    lines = text.splitlines()
    n_err = sum(1 for ln in lines if _level(ln)[1])
    return n_err >= 3 and n_err * 2 >= len(lines)


def _norm(line: str) -> str:
    """Conservative shape key for repeat dedupe: timestamps/ids/paths differ per
    line while the message is the same ("retry 3 failed" == "retry 4 failed")."""
    s = re.sub(r"0x[0-9a-fA-F]+", "ADDR", line)
    s = re.sub(r"/[\w./-]+/", "/PATH/", s)
    return re.sub(r"\d+", "N", s)


def _level(ln: str) -> tuple[float, bool]:
    m = _LEVEL_RE.search(ln)
    score = _SCORE.get(m.group(1).upper(), 0.0) if m else 0.0
    if _SUMMARY.search(ln):
        score = max(score, min(1.0, (score or 0.4) + 0.4)) if m else 0.4
    return score, score >= 1.0


def _log(text: str) -> str:
    lines = text.splitlines()
    n = len(lines)
    tags = [_level(ln) for ln in lines]
    chosen: list[int] = []
    shapes: dict[str, int] = {}

    def pick(i: int, cap: int) -> None:
        if i in chosen:
            return
        k = _norm(lines[i])
        if shapes.get(k, 0) >= cap:
            return
        shapes[k] = shapes.get(k, 0) + 1
        chosen.append(i)

    errs = [i for i, (s, e) in enumerate(tags) if e]
    for i in errs[:_ERR_KEEP] + errs[-_ERR_KEEP:]:
        pick(i, 2)                              # repeated error shapes: first+last
    for i in (i for i, (s, e) in enumerate(tags) if s == 0.5):
        pick(i, 1)                              # repeated warning shapes: one example
    for i, (s, e) in enumerate(tags):
        if s >= 0.4 and not e:
            pick(i, 1)                          # summary/verdict lines
    for i in (0, n - 1):
        pick(i, 2)                              # anchors: how it started, how it ended
    keep = {j for i in chosen for j in range(i - _CTX, i + _CTX + 1) if 0 <= j < n}
    out: list[str] = []
    prev = -2
    for i in sorted(keep):                      # "... <N lines omitted>" seams
        if prev >= 0 and i > prev + 1:
            out.append(f"... <{i - prev - 1} lines omitted>")
        out.append(lines[i])
        prev = i
    if prev < n - 1:
        out.append(f"... <{n - prev - 1} lines omitted>")
    return "\n".join(out)


def _crush(items: list) -> list:
    """Shrink a homogeneous JSON array: keep error rows + the first/last rows +
    stride samples of the middle + one example of each distinct row, in original
    order (headroom's crusher, fixed sample instead of its Kneedle knee)."""
    n = len(items)

    def err(it: Any) -> bool:
        return any(kw in json.dumps(it, default=str).lower() for kw in _ERROR_KW)

    want = {i for i, it in enumerate(items) if err(it)}
    want |= set(range(min(3, n))) | set(range(max(0, n - 3), n))
    out: list[int] = []
    seen: set[str] = set()
    for i in sorted(want):
        s = json.dumps(items[i], sort_keys=True, default=str)
        if s not in seen:
            seen.add(s)
            out.append(i)
    for i in range(0, n, max(1, n // 8)):        # stride samples up to the budget
        if len(out) >= MAX_ROWS:
            break
        s = json.dumps(items[i], sort_keys=True, default=str)
        if s not in seen:
            seen.add(s)
            out.append(i)
    return [items[i] for i in sorted(out)]


def squash(text: str) -> str:
    """Compress one text blob for a prompt; unchanged when compression would
    lose signal (small text, error dumps/tracebacks, or prose)."""
    if not isinstance(text, str) or len(text) < SMALL:
        return text
    lines = text.splitlines()
    loglike = len(lines) >= 3 and sum(_LEVEL_RE.search(ln) is not None
                                      for ln in lines) >= 2
    if loglike and not _dense_error(text):
        return _log(text)                       # error lines inside stay verbatim
    if _dense_error(text):
        return text
    stripped = text.lstrip()
    if stripped[:1] in "[{":
        try:
            obj = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            obj = None
        if isinstance(obj, list) and len(obj) > 6:
            kept = _crush(obj)
            if len(kept) < len(obj):
                return (json.dumps(kept, default=str)
                        + f"\n... <{len(obj) - len(kept)} of {len(obj)} array rows omitted>")
    return text


def squash_val(v: Any) -> Any:
    """Walk a tool-result structure and squash every text leaf."""
    if isinstance(v, str):
        return squash(v)
    if isinstance(v, dict):
        return {k: squash_val(x) for k, x in v.items()}
    if isinstance(v, list):
        return [squash_val(x) for x in v]
    return v

