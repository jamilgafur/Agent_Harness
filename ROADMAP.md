# Roadmap

Open items, roughly ordered by value. Shipped history: `CHANGELOG.md` and
`plan.txt` (the design log, including rejected ideas and their reasons).

## Performance

Shipped (see CHANGELOG):

- **"Fog" on the WebSocket state push** — the broadcast carries the canvas view
  per node (state/intent/depth/… + a result char-count), never result payloads;
  the full node (args, result) is fetched on demand by the detail card and the
  output modal (`GET /runs/{id}/nodes/{nid}`). Measured on a 15-node research
  run: 135KB → 4.2KB per push (32×, 96.9%).
- **Claim sweep** — one pending-approvals query per sweep (was one per active
  run) and one pass over each run's nodes (lease requeue + work check merged).
- **Pooled HTTP client** — one keep-alive `httpx` pool per event loop for core's
  sandbox/ollama calls (incl. the UI's file proxy) and one shared sync client in
  the sandbox for the web-search page fan-out — no fresh TCP handshake per call.

Deferred:

- Run results in their own table (true delta persistence) — only worth it if
  `/data` moves to slow disk.

## Self-evolution (shipped — see CHANGELOG)

The harness adapts and grows as intents are added or restructured:

- **Capability gaps compose new tools** (`evolve.compose_skill` +
  `core._compose_gaps`) — a plan or exec naming an unregistered tool gets a skill
  composed for it (LLM spec → sandbox `/create_skill` → hot-reload into the
  registry), and the plan validates exactly as written. At most one compose per
  capability per run; a composed tool lands *unvetted* so its first execution
  still parks the human approval card (`auto_compose` policy turns the loop
  off).
- **Plans learn from finished runs** — each finished run distills one lesson
  (which tools worked / failed, with an example failure) into the `lessons`
  table; decomposition claims carry the relevant lessons in the planner prompt
  (`GET /lessons` exposes the memory).
- **Tool track record** (`tool_stats`) — per-tool ok/failed counts + last
  failure reason accumulate across runs and ride into the planner prompt, so a
  capability that keeps failing (composed or built-in) gets a different approach
  instead of retries.

Next, if the loops earn their keep: feed lessons/track record into repair and
judge prompts too, and prune composed tools that never succeed (registry
hygiene).

## Features

- **Loop bodies as multi-node subgraphs** — loops are requeue-per-iteration
  today (`shortcut:` comment in `core.report`); unroll when a body needs
  several nodes.
- **Repair creativity** — error-driven refinement now re-synthesizes the file
  a runtime traceback names (shipped). What remains: on the last repair attempt
  of a *predicate* failure, convert the failing tool node into an abstract node
  so the next claim re-plans instead of re-executing identical args.
- **Autosizer upgrade** — queue-depth + VRAM-aware agent sizing (today:
  ollama-ping latency bands).
- **Paper metrics not yet implemented**: EWC (needs learned edge weights),
  sustained-throughput (needs multi-run load).

## Hygiene / deferred

- Split `requirements.txt` into runtime vs dev (pytest ships in the image —
  the documented `docker run … pytest` flow depends on it).
- SearXNG `formats: [json]` → drop the HTML-scrape fallback.
- Point the MCP manifest at real servers (filesystem/github) when the sandbox
  image needs them.
- The UI is one 700-line `index.html`; it predates the document-shape
  features and is the likeliest extraction target for a new contributor.

## Non-goals (deliberate — see plan.txt §7 and SECURITY.md)

- Auth / public exposure: localhost-only by design; put auth in front if you
  must expose it.
- The sandbox as a security isolation boundary: it is a docker-exec-level
  convenience boundary, not a hostile-input boundary.
- Redis/NATS-style brokers: HTTP + WebSocket is enough at this scale.
