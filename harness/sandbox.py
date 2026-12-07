"""Sandbox: the ONLY place code runs. Shell + file ops confined to /workspace,
plus outbound web access (search/fetch) so runs can gather references —
`web_search` doesn't stop at snippets: it reads the top-3 pages (`_page_text`)
so downstream writers get real article text —
plus dynamic tools: drop a .py in /workspace/tools and it becomes a tool (P2).

Convenience boundary, not a security one (see plan.txt §7).
"""
import hashlib
import importlib.util
import json
import os
import re
import select
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .models import SKILL_NAME

WORKSPACE = Path(os.environ.get("WORKSPACE", "/workspace")).resolve()
SEARX_URL = os.environ.get("SEARX_URL", "http://host.docker.internal:8095")
TOOLS_DIR = WORKSPACE / "tools"
MAX_OUT = 20_000          # chars of output in a reply (head+tail clip)
CAPTURE_MAX = 262_144     # bytes buffered per stream — runaway bound, then kill
# full big outputs land in WORKSPACE/.spill (context-mode idea): the reply to the
# model stays small, the whole text stays on disk, read_file pages it back
app = FastAPI(title="harness-sandbox")


class ShellReq(BaseModel):
    cmd: str
    timeout: int = 30


class WriteReq(BaseModel):
    path: str
    content: str


class PathReq(BaseModel):
    path: str = "."


class ReadReq(PathReq):
    offset: int = 0     # 1-based first line to return; 0 = from the start
    limit: int = 0      # max lines returned; 0 = no line cap (char clip still applies)


class SearchReq(BaseModel):
    query: str
    max_results: int = 6


class FetchReq(BaseModel):
    url: str


def _confined(p: str) -> Path:
    full = (WORKSPACE / p).resolve()
    if not full.is_relative_to(WORKSPACE):   # prefix-strings pass ../workspace2- style escapes
        raise HTTPException(400, f"path escapes workspace: {p!r}")
    return full


def _clip(s: str) -> str:
    """Head+tail clip: the tail is where errors land, so it survives too."""
    if len(s) <= MAX_OUT:
        return s
    head, tail = MAX_OUT * 3 // 4, MAX_OUT // 4
    dropped = len(s) - head - tail
    return s[:head] + f"\n... <{dropped} chars dropped — use read_file offset/limit>" + s[-tail:]


def _spill(parts: dict[str, str]) -> tuple[str, int]:
    """context-mode's contract: the FULL output goes to disk, the reply stays
    small. Returns (workspace-relative path, chars stored)."""
    body = "".join(f"--- {k} ---\n{v.rstrip()}\n" for k, v in parts.items() if v)
    name = hashlib.sha1(body.encode()).hexdigest()[:12] + ".txt"
    d = WORKSPACE / ".spill"        # derived at call time (tests swap WORKSPACE)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(body)
    return f".spill/{name}", len(body)


def _run_shell(cmd: str, timeout: int) -> dict:
    """Run one command with BOUNDED output. capture_output buffers the whole
    stream in RAM before clipping, so a runaway `yes`/huge build log could OOM
    the sandbox container. Read both pipes with a byte cap; once both are full
    (or time is up) kill the whole process group (shell=True children included)."""
    # binary pipes: TextIOWrapper has no read1 (blocking read() would stall on
    # the other pipe); bytes are capped the same and decoded with errors="replace"
    p = subprocess.Popen(cmd, shell=True, cwd=WORKSPACE,
                         start_new_session=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = {"stdout": b"", "stderr": b""}
    streams = {p.stdout: "stdout", p.stderr: "stderr"}
    open_fds = set(streams)
    deadline = time.time() + timeout
    killed = timed_out = False
    while open_fds:
        if time.time() > deadline:
            killed = timed_out = True
            break
        ready, _, _ = select.select(list(open_fds), [], [], 0.2)
        for f in ready:
            chunk = f.read1(65536)
            if not chunk:
                open_fds.discard(f)
                continue
            k = streams[f]
            if len(out[k]) < CAPTURE_MAX:
                out[k] += chunk[:CAPTURE_MAX - len(out[k])]
            if len(out[k]) >= CAPTURE_MAX:
                killed = True      # cap hit: a runaway must die here, not at the timeout
                break
        if killed:
            break
    if killed:
        try:
            os.killpg(p.pid, 9)
        except OSError:
            pass
    rc = p.wait()
    dec = lambda b: b.decode("utf-8", "replace")   # noqa: E731 — one-shot decode
    full = {"stdout": dec(out["stdout"]), "stderr": dec(out["stderr"])}
    if timed_out:
        # teach the repair loop: interactive/GUI code can't be verified headless,
        # re-running it only times out again (live calculator app wedge)
        return {"rc": -1, "stdout": _clip(full["stdout"]),
                "stderr": f"timeout after {timeout}s — if the program waits for "
                          "input or opens a GUI, verify it with "
                          "`python -m py_compile <file>` instead of running it"}
    if killed:
        full["stderr"] += f"\n... <killed: output limit {CAPTURE_MAX} chars>"
    res = {"rc": rc, "stdout": _clip(full["stdout"]), "stderr": _clip(full["stderr"])}
    if len(full["stdout"]) + len(full["stderr"]) > MAX_OUT:
        # small reply + handle: the whole output stays readable via read_file
        try:
            res["spill"], res["chars"] = _spill(full)
        except OSError:
            pass                     # reply stays usable if .spill isn't writable
    return res


@app.post("/shell")
def shell(req: ShellReq) -> dict:
    try:
        return _run_shell(req.cmd, max(1, min(req.timeout, 60)))
    except Exception as e:
        return {"rc": -1, "stdout": "", "stderr": f"shell failed: {type(e).__name__}: {e}"[:300]}


READ_CAP = 2_000_000   # chars held for one read_file reply; the reply clips far below


@app.post("/read_file")
def read_file(req: ReadReq) -> dict:
    """Streamed line-wise: offset/limit pages big files (the way to read the rest
    of a spill file or a large source file). Never loads the whole file — a
    runaway `yes > big.txt` used to OOM the sandbox before _clip ever ran.
    shortcut: one giant single-line file still loads per line (file iteration is
    line-bound); upgrade to chunked reads if that ever shows up."""
    p = _confined(req.path)
    if not p.is_file():
        raise HTTPException(404, f"not a file: {req.path!r}")
    start = max(req.offset - 1, 0) if req.offset else 0
    chunk: list[str] = []
    total = taken = chars = 0
    with p.open(errors="replace") as f:
        for i, line in enumerate(f):
            total = i + 1
            if i < start:
                continue
            room = READ_CAP - chars
            if room <= 0 or (req.limit > 0 and taken >= req.limit):
                continue                     # keep counting for lines_total
            piece = line[:room]
            chars += len(piece)
            chunk.append(piece.rstrip("\r\n"))
            taken += 1
    res = {"content": _clip("\n".join(chunk)), "offset": start + 1,
           "lines": len(chunk), "lines_total": total}
    if start + len(chunk) < total:
        res["next_offset"] = start + len(chunk) + 1
    return res


@app.post("/write_file")
def write_file(req: WriteReq) -> dict:
    p = _confined(req.path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(req.content)
    return {"bytes": len(req.content)}


@app.post("/list_dir")
def list_dir(req: PathReq) -> dict:
    p = _confined(req.path)
    if not p.is_dir():
        raise HTTPException(404, f"not a dir: {req.path!r}")
    return {"entries": sorted(f"{e.name}/" if e.is_dir() else e.name for e in p.iterdir())[:500]}


# ---------- web tools ----------
# one shared pool for every outbound fetch: web_search fans out to 6 pages per
# call and the calls repeat per node — a fresh client per call paid a TCP
# handshake each time (sync client: thread-safe, shared with the fan-out pool)
_WEB = httpx.Client(timeout=15)


def _strip_tags(html: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"(?s)<[^>]+>", "", html))).strip()


def _html_to_text(html: str) -> str:
    h = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html)
    h = re.sub(r"(?is)<br\s*/?>|</(p|div|li|tr|h[1-6]|section|article)>", "\n", h)
    h = re.sub(r"[ \t]{2,}", " ", _strip_tags(h))
    return re.sub(r"\n\s*\n\s*\n+", "\n\n", h).strip()


def _parse_searx_html(html: str, limit: int) -> list:
    """Scrape SearXNG's HTML results (its JSON format is off by default)."""
    out = []
    for art in html.split('<article class="result ')[1:]:
        m = re.search(r'<h3>\s*<a href="([^"]+)"[^>]*>(.*?)</a>', art, re.S)
        if not m:
            continue
        snip = re.search(r'<p class="content">(.*?)</p>', art, re.S)
        out.append({"title": _strip_tags(m.group(2)), "url": m.group(1),
                    "snippet": _strip_tags(snip.group(1)) if snip else ""})
        if len(out) >= limit:
            break
    return out


def _page_text(c: httpx.Client, url: str, cap: int = 1500) -> str:
    """Fetch one page and extract readable text (the 'actually read it' step)."""
    try:
        r = c.get(url, headers={"User-Agent": "harness-research/0.1"},
                  timeout=12, follow_redirects=True)
        text = r.text
        if "html" in r.headers.get("content-type", ""):
            text = _html_to_text(text)
        return text[:cap]
    except Exception:
        return ""


@app.post("/web_search")
def web_search(req: SearchReq) -> dict:
    limit = min(max(req.max_results, 1), 10)
    try:
        c = _WEB
        r = c.get(f"{SEARX_URL}/search", params={"q": req.query, "format": "json"})
        results = None
        if r.status_code == 200:  # instance has JSON enabled
            try:
                data = r.json()
                if isinstance(data, dict):
                    results = [{"title": x.get("title", ""), "url": x.get("url", ""),
                                "snippet": x.get("content", "")}
                               for x in data.get("results", [])[:limit]]
            except ValueError:
                results = None   # 200 but HTML (JSON format disabled): fall back
        if results is None:
            r = c.get(f"{SEARX_URL}/search", params={"q": req.query})
            r.raise_for_status()
            results = _parse_searx_html(r.text, limit)
        # read the pages, not just snippets: fetch every hit concurrently
        def fetch(hit):
            body = _page_text(c, hit["url"], cap=2500)
            if body:
                hit["page_text"] = body
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(fetch, results))
        return {"results": results}
    except httpx.HTTPStatusError as e:
        return {"rc": -5, "stderr": f"search backend {e.response.status_code}"}
    except (httpx.ConnectError, httpx.TimeoutException) as e:
        return {"rc": -5, "stderr": f"search backend unreachable: {type(e).__name__}"}


@app.post("/http_fetch")
def http_fetch(req: FetchReq) -> dict:
    if not req.url.startswith(("http://", "https://")):
        raise HTTPException(400, "url must start with http:// or https://")
    try:
        r = _WEB.get(req.url, headers={"User-Agent": "harness-research/0.1"},
                     timeout=25, follow_redirects=True)
        text = r.text
        if "html" in r.headers.get("content-type", ""):
            text = _html_to_text(text)
        return {"status": r.status_code, "url": str(r.url), "content": _clip(text)}
    except httpx.HTTPStatusError as e:
        return {"rc": -5, "stderr": f"fetch {e.response.status_code}"}
    except (httpx.ConnectError, httpx.TimeoutException) as e:
        return {"rc": -5, "stderr": f"fetch failed: {type(e).__name__}"}


# ---------- MCP stdio client (P2): manifest-driven, hot-reloaded ----------
MCP_MANIFEST = TOOLS_DIR / "mcp.json"   # {"servers": {"name": {"command": [...]}}}


class _MCP:
    """One MCP server subprocess speaking newline-delimited JSON-RPC over stdio."""

    def __init__(self, command: list) -> None:
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        self._next_id = 0
        self._rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                 "clientInfo": {"name": "harness-sandbox", "version": "0"}})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, msg: dict) -> None:
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def _rpc(self, method: str, params: dict, timeout: float = 15) -> dict:
        self._next_id += 1
        self._send({"jsonrpc": "2.0", "id": self._next_id,
                    "method": method, "params": params})
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not select.select([self.proc.stdout], [], [], deadline - time.time())[0]:
                break
            line = self.proc.stdout.readline()
            if not line:
                break
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue                    # tolerate server banner noise
            if msg.get("id") != self._next_id:
                continue                    # skip notifications/other ids
            if "error" in msg:
                raise RuntimeError(str(msg["error"])[:200])
            return msg.get("result", {})
        raise TimeoutError(f"{method} timed out")

    def tools(self) -> list:
        return self._rpc("tools/list", {}).get("tools", [])

    def call(self, name: str, args: dict) -> dict:
        return self._rpc("tools/call", {"name": name, "arguments": args}, timeout=30)

    def close(self) -> None:
        try:
            self.proc.terminate()
        except Exception:
            pass


class _MCPMan:
    """Keeps MCP server processes in sync with the manifest (mtime = hot-reload)."""

    def __init__(self) -> None:
        self.manifest_mtime: float = 0.0
        self.servers: dict = {}   # name -> {"proc": _MCP, "sig": str}
        self.tools: dict = {}     # mcp_<srv>_<tool> -> {server, name, desc, required}

    def sync(self) -> None:
        try:
            raw = MCP_MANIFEST.read_text()
            mtime = MCP_MANIFEST.stat().st_mtime
        except OSError:
            if self.servers:
                for s in self.servers.values():
                    s["proc"].close()
                self.servers, self.tools, self.manifest_mtime = {}, {}, 0.0
            return
        if mtime == self.manifest_mtime:
            return
        try:
            wanted = {k: v for k, v in json.loads(raw).get("servers", {}).items()
                      if v.get("command")}
        except json.JSONDecodeError:
            return                          # broken manifest: keep current set
        for name in set(self.servers) - set(wanted) | {
                k for k in set(self.servers) & set(wanted)
                if self.servers[k]["sig"] != json.dumps(wanted[k], sort_keys=True)}:
            self.servers[name]["proc"].close()
            del self.servers[name]
        self.tools = {}
        for name, cfg in wanted.items():
            if name not in self.servers:
                try:
                    self.servers[name] = {"proc": _MCP(cfg["command"]),
                                          "sig": json.dumps(cfg, sort_keys=True)}
                except Exception:
                    continue               # server won't start: skip it, keep others
            try:
                for t in self.servers[name]["proc"].tools():
                    args = t.get("inputSchema", {})
                    self.tools[f"mcp_{name}_{t['name']}"] = {
                        "server": name, "name": t["name"],
                        "desc": t.get("description", "") or f"MCP {name}/{t['name']}",
                        "required": list(args.get("required", []))}
            except Exception:
                pass                        # list failed: keep server for retry next sync
        self.manifest_mtime = mtime

    def close_all(self) -> None:
        for s in self.servers.values():
            s["proc"].close()


MCP = _MCPMan()


# ---------- dynamic tools (P2): /workspace/tools/*.py → registry entries ----------
# sync EXECUTES module-level code here in the sandbox container by design (the
# sandbox is the designated blast radius); the human gate for a newly dropped
# tool is the "unvetted" approval card core shows on first use.
class RunToolReq(BaseModel):
    name: str
    args: dict = {}


class CreateSkillReq(BaseModel):
    """Declarative skill: one sentence of spec becomes a runnable tool module.
    shell-template only — drop a .py directly for a custom run() (same file,
    same discovery)."""
    name: str
    desc: str = ""
    required: list[str] = []
    cmd: str                          # shell template; {arg} placeholders


_SKILL_TEMPLATE = '''"""Skill {name!r}: {desc!r} (created via POST /create_skill)."""
import shlex
import subprocess

TOOL = {meta}

def run(**kwargs):
    cmd = {cmd!r}.format(**{{k: shlex.quote(str(v)) for k, v in kwargs.items()}})
    r = subprocess.run(cmd, shell=True, cwd={workspace!r}, capture_output=True,
                       text=True, timeout=60)
    return {{"rc": r.returncode, "stdout": r.stdout[:20000], "stderr": r.stderr[:2000]}}
'''


@app.post("/create_skill")
def create_skill(req: CreateSkillReq) -> dict:
    """The AI (or the UI) registers a NEW tool at runtime: validate the spec,
    write /workspace/tools/{name}.py — discovery picks it up on next sync."""
    if not SKILL_NAME.match(req.name):
        raise HTTPException(400, f"bad skill name {req.name!r} (lowercase, digits, _)")
    for bad_placeholder in set(re.findall(r"\{(\w+)\}", req.cmd)) - set(req.required):
        raise HTTPException(400, f"placeholder {{{bad_placeholder}}} is not a required arg")
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    (TOOLS_DIR / f"{req.name}.py").write_text(_SKILL_TEMPLATE.format(
        name=req.name, desc=req.desc, workspace=str(WORKSPACE), cmd=req.cmd,
        meta=json.dumps({"name": req.name, "desc": req.desc, "required": req.required})))
    return {"created": req.name, "file": f"{req.name}.py",
            "tool": _tool_modules().get(req.name)}


def _tool_modules() -> dict:
    """Dynamic tools = /workspace/tools/*.py (TOOL dict + run()) + MCP tools
    from the manifest (prefixed mcp_<server>_<tool>)."""
    out = {}
    if TOOLS_DIR.is_dir():
        for f in sorted(TOOLS_DIR.glob("*.py")):
            if f.name.startswith("_"):
                continue
            try:
                spec = importlib.util.spec_from_file_location(f"dyn_{f.stem}", f)
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
            except Exception:      # a broken tool file must not break discovery
                continue
            meta = getattr(m, "TOOL", None)
            if (isinstance(meta, dict) and "name" in meta
                    and callable(getattr(m, "run", None))):
                ent = {"file": f.name, "desc": meta.get("desc", ""),
                       "required": list(meta.get("required", []))}
                # optional: "check" = dotted result path judged deterministically;
                # "ground" = arg template used when the planner grounds a bare subtask
                for extra in ("check", "ground"):
                    if isinstance(meta.get(extra), (str, dict)) and meta.get(extra):
                        ent[extra] = meta[extra]
                out[meta["name"]] = ent
    MCP.sync()                   # hot-reload: manifest mtime drives respawn
    for name, t in MCP.tools.items():
        out[name] = {"file": f"mcp:{t['server']}", "desc": t["desc"],
                     "required": t["required"]}
    return out


@app.get("/discover_tools")
def discover_tools() -> dict:
    return {"tools": _tool_modules()}


@app.post("/run_tool")
def run_tool(req: RunToolReq) -> dict:
    MCP.sync()
    if req.name in MCP.tools:                    # MCP stdio tool (P2 hot-reload)
        t = MCP.tools[req.name]
        missing = [k for k in t["required"] if k not in req.args]
        if missing:
            return {"rc": -6, "stderr": f"missing required args: {missing}"}
        try:
            res = MCP.servers[t["server"]]["proc"].call(t["name"], req.args)
            text = "\n".join(c.get("text", "") for c in res.get("content", [])
                             if isinstance(c, dict) and c.get("type") == "text")
            text = text or json.dumps(res)[:MAX_OUT]
            if res.get("isError"):
                return {"rc": -6, "stderr": text[:300]}
            return {"text": text}
        except Exception as e:
            return {"rc": -6, "stderr": f"mcp {t['server']}: {type(e).__name__}: {e}"[:300]}
    mods = {k: v for k, v in _tool_modules().items() if not v["file"].startswith("mcp:")}
    if req.name not in mods:
        raise HTTPException(404, f"no dynamic tool {req.name!r} in {TOOLS_DIR}")
    f = TOOLS_DIR / mods[req.name]["file"]
    spec = importlib.util.spec_from_file_location(f"dyn_{f.stem}", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    missing = [k for k in mods[req.name]["required"] if k not in req.args]
    if missing:
        return {"rc": -6, "stderr": f"missing required args: {missing}"}
    try:
        res = m.run(**req.args)
        return res if isinstance(res, dict) else {"output": res}
    except Exception as e:
        return {"rc": -6, "stderr": f"{type(e).__name__}: {e}"[:300]}


@app.get("/health")
def health() -> dict:
    return {"ok": True, "workspace": str(WORKSPACE)}
