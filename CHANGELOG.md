# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **Big-corpus benchmark suite (`--suite big`)** — the comparison where
  decomposition should win: 6 tasks × 4 parts, each fact on a different page
  of a 24-page document set (20 distractor pages with decoy numbers the scorer
  can never false-hit). Flat takes all pages in one call; the tree retrieves
  top-k pages per branch. `--pages N` is the corpus-size knob (distractor
  pages per task). `examples/benchmark_decomposition.py` reports
  **measured tokens in/out per task per arm** so the comparison is
  coverage-per-token.
- **Concurrent independent branches (`AGENT_THREADS`, default 3)** — one
  agent process claims and handles several nodes at once on parallel threads;
  the heartbeat renews *every* held claim lease so slow calls never lose their
  node to a requeue. Per-node LLM usage is attributed per thread
  (`LLM.tl_counts`) and stays exact under concurrency.

- **Runs on the box-wide shared Ollama** (`../ollama/compose.yaml`): the default
  `OLLAMA_URL` (`http://ollama:11434`) resolves over `home-server-net` to the
  one model server the harness and second_brain share — a single scheduler over
  the 6GB GPU instead of per-stack Ollamas fighting over VRAM. Machines pointing
  elsewhere keep their `.env` override.

- **Context compression (`compress.py`)** — inspired by headroom: tool output
  is squashed before it enters any LLM prompt (judge, synthesis material,
  decomposition brief). Logs reduce to severity-relevant lines with
  "... <N lines omitted>" seams and error lines kept byte-for-byte; repeated
  JSON array rows crush to a representative sample with a count footer;
  tracebacks and error dumps pass through untouched. Deterministic, local,
  zero dependencies.
- **Small replies + spill files + paged reads** — inspired by context-mode and
  opencode's read tool: a big `/shell` output replies with head+tail plus a
  `.spill/<hash>.txt` handle, so the whole output stays on disk and reachable;
  `read_file` now takes `offset`/`limit` (line pages) and reports
  `lines_total`/`next_offset`; `_clip` keeps the tail (where errors land), not
  just the head. The sandbox capture bound moved to 256 KB (runaways are still
  killed) while replies stay at 20 KB.
- **Measured token usage** — the LLM clients accumulate the provider's own
  `prompt_eval_count`/`eval_count` (Ollama) and `usage` (OpenAI-compat)
  counts; each node report carries its per-node delta, run stats and
  `GET /metrics` total it, and the UI metrics chip shows it.

- **Self-evolution: composed capabilities + cross-run lessons (`evolve.py`)** —
  the harness now adapts and grows as intents change. (1) *Self-composing*: a
  plan or exec naming a tool the registry lacks is a capability GAP, not a
  rejection — the LLM composes a declarative skill (desc/args/shell template)
  for it, the sandbox files it through the ordinary `/create_skill` path, and
  the plan validates exactly as written (`auto_compose` policy, at most one
  compose per capability per run; a composed tool lands *unvetted* so its first
  execution still parks the human approval card). (2) *Self-evolving*: every
  finished run distills into one lesson (which tools worked, which failed, with
  an example failure) persisted in a new `lessons` table; the next plan for a
  similar task carries the relevant lessons in its decomposition prompt
  (`GET /lessons` shows the memory). (3) *Tool track record*: every finished run
  also folds its per-tool outcomes into a cross-run tally (ok/failed counts +
  last failure reason, `tool_stats` table) which decomposition claims carry into
  the planner prompt — as the registry grows, plans prefer proven capabilities
  and treat a failing one (e.g. a composed skill that never worked) as "needs a
  different approach", not a retry. Decompose and exec both route gaps through
  `core._compose_gaps`; `report` records lessons + stats; exec claims skip the
  memory lookups entirely.

- **Resource fog + pooled HTTP (`core.py`, `sandbox.py`, UI)** — the three
  roadmap performance wins. (1) The WebSocket state push now carries the canvas
  view per node (shape/state/labels + `has_result`/`result_chars`) and never
  result payloads; the detail card, args editor and output modal fetch the full
  node on demand (`GET /runs/{id}/nodes/{nid}`). Measured on a 15-node research
  run: **135KB → 4.2KB per push (32×, 96.9%)** — `model_dump` no longer walks
  page-text on every state change. (2) The claim sweep makes **one** pending-
  approvals query for all active runs (was one per run, every poll) and one pass
  over each run's nodes (lease requeue + work check merged). (3) Core's
  sandbox/ollama calls (incl. the UI file proxy) share one keep-alive `httpx`
  pool per event loop, and the sandbox's web tools share one sync client across
  the per-hit page fan-out — no fresh TCP handshake per call.

- **Better decomposition, guaranteed-valid plan wiring
  (`harness/agent/planning.py`)**: sibling deps the planner declares are wired
  topologically — a dep pointing at a *later* sibling now reorders the child
  list (edge preserved) instead of killing the whole plan (core rejects forward
  indices; live T3: 'cannot decompose' x3 → 1-node run), sibling cycles drop
  only the closing edge, and the Neighbors/Known ids the decompose prompt
  invites survive as real cross-branch information edges — kept only when they
  resolve to a run node, so an unknown id can never fail the plan. Near-duplicate
  children ('search pruning methods' twice) merge deterministically (first twin
  wins, absorbs its twin's deps, sibling indices remapped): the prompt's
  non-overlap rule is now enforced in shaping, not just preached, and the sink
  keeps its Known-id deps through the 'deps = all siblings' rewiring.

- **code-server in the stack (`compose.yaml`)**: browser VS Code with
  `/home/jgafur` bind-mounted, so you can program and edit/access your files
  from anywhere on the tailnet (`http://100.92.15.11:8443`, password auth via
  `CODE_SERVER_PASSWORD` in `.env`, required). Bound loopback + tailnet like
  core; settings/extensions persist in `~/.config/code-server` and
  `~/.local/share/code-server`.

- **BYOK — bring your own API key (`harness/llm.py`)**: any OpenAI-compatible
  `/chat/completions` endpoint (OpenAI, OpenRouter, Groq, DeepSeek, Together,
  xAI, vLLM, llama.cpp server, …) can serve the mesh instead of local Ollama —
  set `LLM_PROVIDER=openai`, `LLM_BASE_URL`, `LLM_API_KEY` (or the standard
  `OPENAI_API_KEY`/`OPENAI_BASE_URL` fallbacks) plus a hosted `MODEL`.
  Same chat/chat_json/repair-loop interface as the Ollama client (schema →
  `response_format`, bounded JSON generations), and 5xx/429 from the endpoint
  triages as infra (lease requeue) instead of burning a node's repairs. The
  key travels only in outbound auth headers — never logged, never returned by
  the API (`/health` reports `key_set`).
- **Breaks & waiting nodes visible at a glance**: broken nodes
  (failed/blocked/escalated) get a badge and a tinted card and red-dash the
  wires they break downstream; waiting nodes show ⏳. A header chip counts
  breaks/waiting across all runs and click-jumps through them (centers the
  node and opens its inspector), run tabs carry a ⛔ count, and the node
  inspector's new *why* row names exactly which deps/children a node waits on
  or which downstream nodes it is breaking.

- **Ensemble coordination (`harness/ensemble.py`)**: sampling → debate →
  voting over several attempts at the same node. Per-run params `samples`
  (1–5) and `debate_rounds` (0–3): llm-writer synthesis draws K drafts,
  revises each against its rivals, and a judge ballot picks the winner;
  decomposition samples K plans and votes on shaped plan digests; the judge
  becomes a strict-majority panel of K. New `debate`/`vote` prompts are
  per-run overridable like the rest. Off by default — samples=1,
  debate_rounds=0 keeps the exact pre-ensemble call pattern (all coordination
  calls ride the budget governor's `llm_calls` accounting).
- **`examples/audit_run.py`**: the product loop demonstrated and audited —
  intent → decomposed DAG → human checkpoints (plan approval, exec cards,
  edit-and-resubmit) → grounded answer, in-process. Checks: tree shape,
  first-pass success + repair recovery, grounding (cited URLs ⊆ gathered
  URLs), simulated-restart persistence, human-attention ledger, budget
  accounting. Deterministic offline mode is CI-verified
  (`tests/test_audit_run.py`); `--live --interactive` measures a real model
  and a real human at the cards.
- **`examples/benchmark_ensemble.py`**: measured accuracy / LLM-calls /
  wall-time of baseline vs sampled vs debated configs on a checkable
  arithmetic suite, as markdown — verifies measured calls against the exact
  cost model `samples × (1 + debate_rounds) + vote`; results reproduced in
  the README's Measurements section.
- **`examples/benchmark_decomposition.py`**: the product claim measured —
  flat (one call must answer every part of a multi-part question) vs tree
  (decompose → branch evidence → branch writers → head synthesis), same
  model on both arms, invented-fact corpora both arms receive in full
  (memory cannot cheat the comparison), deterministic per-part substring
  scoring. The canned sandbox serves the corpus through whichever
  retrieval tool the plan picks, so tool choice is not the measured
  variable. Tree arm audited (nodes, depth, grounding) like
  `audit_run.py`; results in the README's decomposition section.
- **`examples/intent-e2e.sh`**: live intent-run acceptance suite — five diverse
  tasks (calculator app, seeded-bug fix, CSV report, parallel-decomposition
  benchmark, invented-facts QA), each checked on BOTH product claims: plan
  shape after `plan_ready` (deps, branches, depth, tool mix, synthesis sink)
  and part-coverage scoring of the head answer. `--selfcheck` validates the
  checkers offline; runs pass/fail with a wedge dump when a run never settles.
  Suite grown from 8 to 12 tasks (+4 distractor-rich corpora) and the
  report now separates **pipeline reliability** (did the run settle) from
  **content quality** (parts a settled run kept) with a per-task matrix.
- **Runtime skills (`POST /skills`)**: the AI or the UI registers a new
  tool while the stack runs — a declarative spec (name, desc, required
  args, shell template) becomes a `/workspace/tools/*.py` module (sandbox
  generates it, args shlex-quoted), the registry hot-re-syncs, and the
  planner can pick it at the very next claim. First use keeps the human
  gate (unvetted card). Custom python tools unchanged: drop a `.py` in
  `/workspace/tools`.

### Changed

- **Graceful degradation when a plan never validates** (`worker.py`): after
  the decompose retries are exhausted the node now runs the minimal decomposed
  step itself — one gather (`web_search`, only when nothing was gathered yet),
  then ONE direct answer marked "answered directly" in the text and
  `decompose fallback` in the hint — instead of escalating an empty head. The
  old path burned up to 36 LLM calls per stubborn node and returned nothing
  (measured: qwen3:4b scored 0/48 at 36 calls/task). The fallback keeps its
  gather results on the node so grounding checks stay honest. Failure with no
  producible answer still reports FAILED and escalates, as before.
- **UI text is legible: rem type scale** (`static/index.html`): every HTML
  font size now derives from `--fs-*` tokens, raised across the board (body
  13→15px, hard floor 12px — the 9–10px labels are gone; log/inspector 11.5→13px,
  DAG node text 11→13px with taller/wider node boxes so nothing clips). The
  settings "font size" control (12–22px, default 16) now sets the root size and
  scales the entire UI; before, hard-coded px sizes ignored it. Stale saved
  settings from the old scale are discarded once (`v:2` marker).
- **`harness/core.py` restructured into classes**: `ToolCache` (TTL/LRU memo
  for idempotent read tools), `AgentRegistry` (heartbeat/position/phase),
  `EventBus` (WebSocket fan-out + event log) and `RunBook` (run lifecycle:
  settle/collapse/fail cascades, lease + budget governance, decompose
  application, state push). Routes are thin adapters; behavior and HTTP API
  unchanged. The testing seams survive (`core.store`, `core.RUNS`,
  `core._exec_tool`, `core._build_children`); `core.AGENTS` became
  `core.agents` (registry instance). Ruff (`E/F/I/UP`) is clean.
- **Escalation now collapses dead branches** (`RunBook.collapse_dead_branch`):
  a WAITING parent whose children all went terminal can never settle
  (settle requires all-DONE) — it escalates too, bubbling to the root, so
  a failed branch ends the run honestly instead of leaving unclaimable
  WAITING nodes spinning (measured: 3/8 benchmark runs never terminated).
- **Writer acceptance is honest about failure** (`writing._llm_ok`): whole-
  answer no-material cards like `[Missing specific recipe details]` fail
  the deterministic check, and the Sources footer no longer pads a thin
  body past the length bar — junk chains can no longer pass judging into
  run heads. Repair retries now also see WHY the previous attempt was
  rejected (hint rides the synthesis material).
- **Shell verdicts are deterministic** (`agent/judging.py`): `rc==0` is the
  only honest signal — a 3b LLM judge flunks large stdout dumps, which
  escalated entire benchmark runs over correct greps. Content predicates
  stay as planner guidance, same as writers.
- **User patches re-arm expired budgets** (`core.patch_run`): `max_seconds`
  counts from `created`, so fix&retry on a budget-terminated run died
  again within a second; a user patching the run is the supervision the
  budget stands in for. The plan bar also gains a "start partial plan
  anyway" escape hatch for planning stalls (`plan_ready` never firing).
- **UI redesigned** (`static/index.html`): design-token theme, header/
  tab chrome, three-column rail (node inspector · tools & skills panel ·
  workspace files), folded developer section, blur-backdrop modal. No
  build step; same single file.

- **Agent is a package (`harness/agent/`)**, split by duty with a
  mixin-inheritance structure — `base.py` (BaseAgent: transport, heartbeat,
  approvals), `planning.py` (PlannerMixin: decompose + deterministic
  shaping), `writing.py` (WriterMixin: grounded synthesis), `judging.py`
  (JudgeMixin), `worker.py` (`Agent` = mixins composed + claim loop).
  `python -m harness.agent` and the old function-level imports are unchanged;
  loop tunables (POLL, APPROVAL_TIMEOUT, …) live in `harness.agent.base`.
- **One skill-name rule** (`models.SKILL_NAME`): the `^[a-z][a-z0-9_]{0,40}$`
  regex existed as three copies (`core.py`, `sandbox.py`, `evolve.py`); core,
  `/create_skill` and `evolve.compose_skill` now share one definition.

### Removed

- **Dead static assets** (`static/js/{api,app,state,notifications}.js`,
  `static/css/app.css`, ~2.4k lines): never loaded — the live UI is
  `index.html`'s inline script and core serves only `/`. Zero references
  anywhere in the repo, docs or CI.

### Fixed

Each entry replays a measured live failure; the regression suite pins it.

#### Dec 2026 audit pass

- **A heartbeat now renews the claim lease** (`test_heartbeat_renews_the_claim_lease`).
  `agent/base.py`'s loop promises the 5s heartbeat keeps a long claim alive,
  but `/heartbeat` never touched `Node.claimed_at` — so any node working longer
  than `claim_lease_seconds` (120s default) was stolen by the requeue sweep and
  handed to a second agent mid-work. The beat now bumps `claimed_at`.
- **A result from a deposed agent no longer lands on the new claim**
  (`test_report_rejects_a_foreign_agents_result`). `/claim` stamps
  `Node.claimed_by`; `/result` 409s when a different agent owns the RUNNING
  node — the stale twin of the "stale report" check. The offline drivers
  (`examples/audit_run.py`, `examples/benchmark_decomposition.py`) now claim
  under the worker's `AGENT_ID` instead of a driver-side name that never
  matched the report.
- **The decompose repair loop POSTs every rebuilt plan**
  (`test_decompose_loop_posts_every_plan_and_retries_with_full_brief`). The
  loop posted at the top of an iteration and rebuilt at the bottom, so the
  *last* rebuilt plan was silently discarded (off-by-one), and rebuilds dropped
  `constraints`/`context`/`prompts`/`params` plus the ancestor ctx — repairs
  ran blind on defaults.
- **An unanswered DAG-approval card frees the node**
  (`test_unanswered_patch_card_reports_failed_instead_of_wedging`). On
  `rc=-3` (card timed out or went stale) the worker returned silently: the
  node sat RUNNING under a pending card the lease sweep never requeues. It now
  reports FAILED and re-enters the repair path.
- **Run markers survive a restart** (`test_run_markers_survive_a_restart`).
  `refined`/`retried`/`defer_retry` lived only on the run dict and died with
  the core process; they now persist in a `runs.markers` column (same
  ALTER-TABLE migration pattern). Two hardening fixes ride along: migrations
  swallow only "duplicate column" errors (anything else re-raises — swallowing
  it bricks `save_run`), and `load_runs` skips a corrupt row instead of
  killing core boot (`test_corrupt_nodes_row_skipped_not_boot_bricking`).
- **A huge file no longer OOMs the sandbox**
  (`test_read_file_streams_with_a_memory_cap`). `read_file` loaded the whole
  file with `read_text()` before clipping (a runaway `yes > big.txt` killed
  the container); it now streams line-wise under a char budget with the same
  `content/offset/lines/lines_total/next_offset` paging contract.
- **`web_search` survives SearXNG without JSON**
  (`test_web_search_falls_back_to_html_when_json_disabled`): `format=json`
  answering 200 with HTML made `r.json()` raise through the httpx excepts and
  500 the tool; it now falls back to the HTML scraper. **`/shell` clamps bad
  timeouts** (`test_shell_clamps_bad_timeouts`): `min(req.timeout, 60)` let a
  negative timeout reach `subprocess` (immediate kill).
- **Deleted runs no longer 500 the claim tail**
  (`test_push_state_tolerates_deleted_run`): `push_state` KeyError'd when a run
  was deleted between claim and the state push — one agent's `/claim` died
  after handing out the node.
- **Decision strings are normalized and validated**
  (`test_decision_normalized_and_validated`): a hand-built `{"decision":
  "Approve"}` fell through the reject branch — the verb is now case/whitespace
  normalized and anything but `approve`/`reject` 400s instead of silently
  meaning reject. **Result counters reject negatives**
  (`test_result_counters_reject_negatives`): `llm_calls=-5` used to decrement
  the run's budget (`ge=0` now).
- **A degenerate debate revision no longer destroys a good plan**
  (`test_degenerate_revision_keeps_the_previous_candidate`). A revision like
  `{"children": []}` is schema-valid and truthy, so `debate()` replaced a good
  candidate with it and the sample was lost; revisions must now pass a shape
  check before they replace anything.

#### Live-UI races

- **Run A's events no longer land in run B's log.** A slow
  `/runs/{id}/events` fetch from a previously selected run answered into the
  new run's log; `selRun`/`refreshRuns` carry stale-response tokens, and
  overlapping refreshes cannot clobber a newer snapshot with an older one.
- **The WS run-message fan-out is debounced.** Each node transition triggered
  a full ~13-call serial refresh; bursts now coalesce into one refresh
  (`refreshRunsSoon`, 250ms).

#### UI, approvals & startup

- **A plan edit no longer freezes claiming for every run.** "Break down
  further" deleted a subtree while other branches' nodes still depended on it
  (`Known material` wiring); the dangling dep raised `KeyError` in the claim
  sweep — one request that walks **all** runs — so every agent stopped getting
  work. Replan now strips dead dep references from every surviving node
  (`test_replan_strips_deps_into_the_deleted_subtree`).
- **Approving a card twice no longer runs the tool twice.** Two decisions on
  one card (double-click, second tab) both passed the pending check before
  either executed; `decide` now reserves the card before its first await and
  the loser gets 409 (`test_two_decisions_on_one_card_run_the_tool_once`).
- **Agents no longer wedge 30 minutes on dead cards.** `_wait` polls until
  `APPROVAL_TIMEOUT`, but core marks a card `stale` when the node moved on or
  the run was deleted — the agent now gives up immediately
  (`test_approval_wait_stops_on_stale_card`).
- **UI XSS sinks closed.** `esc()` did not escape quotes, so a file name, a
  template-DAG node id, or a discovered tool's `required` arg could break out
  of an inline `onclick` string or a `title` attribute and run JavaScript in
  the app origin. Values embedded in inline JS strings now go through `q()`
  (JS-string escaping — HTML entity escaping is not enough there, the browser
  decodes attributes before the JS runs).
- **UI survives a restarting core.** `boot()` no longer dead-ends when `/health`
  is unreachable at load (the reconnect loop was never armed and buttons failed
  silently); `api()` reports network failures instead of swallowing them.
- **The "⚑ need you" queue no longer crashes past 12 cached runs** (unguarded
  `ALL[run_id]` dereference) and **the canvas redraws after intent/args edits**
  (the dirty-check key ignored text changes, so edits looked unsaved).
- **Fresh clones start.** `compose.yaml` no longer hardcodes a machine-specific
  tailnet bind (it lives in the gitignored `docker-compose.override.yml` now),
  `.env.example` ships a usable `CODE_SERVER_PASSWORD`, and the quickstart says
  `cp .env.example .env`.
- **`/shell` output is bounded.** `capture_output` buffered a runaway
  command (`yes`, a huge build log) in RAM until the container OOMed; the
  sandbox now reads both pipes with a byte cap and kills the process group at
  the cap or the timeout (`test_run_shell_bounds_output_and_kills_runaways`).
- **The shipped `doc_writer` example no longer escapes the workspace.** Its
  `startswith(ws)` check passed `ws_evil/x`, and an absolute `output` argument
  (`ws / abs = abs`) wrote anywhere on disk — now confined with
  `is_relative_to`, like the sandbox itself.
- **`chat_json`'s repair round-trip is regression-tested** (bad JSON → error
  fed back → corrected JSON; repairs exhausted → `None`), and the benchmark
  scripts no longer `ZeroDivisionError` on an empty task slice.
- **CI lints `examples/` too**, releases tag `v0.1.0` (not `vv0.1.0` — the
  metadata-action prefix doubled the `v`), and dependabot watches the Docker
  base image. Five pre-existing ruff violations in the WIP are fixed, so lint
  is green again.
- **Accessibility/clearness**: keyboard activation and focus rings for tabs,
  graph nodes and chips (`role="button"`, Enter/Space, `:focus-visible`), a
  focus trap and focus restore in dialogs, `aria-live` toasts, `null%` metrics
  chip shows `—`, the partial-plan button says what it actually does, and the
  help lists the ▶ console dock tab.

#### Plan shaping

- **Code deliverables now get one complete file and run instructions.** The
  live calculator run's family of failures (sink prose and multi-block answers
  landing as `main.py`): when the deliverable is a `.py` file, the sink's ask
  is shaped to "output ONE complete self-contained file in a single fenced
  code block, and say how to run it" — matching what `intent-e2e.sh` T1
  asserts the answer must contain (`test_shape_children_code_deliverable_asks_one_file_and_run_instructions`).
- **Timeouts teach the repair loop instead of burning it.** A planned
  `python calculator/main.py` on a GUI/interactive app hung 30s, timed out,
  and re-ran the same command until the attempts were gone; the timeout error
  now names the headless alternative (`python -m py_compile`).

- **Plans no longer use one tool for everything.** The decomposition example now
  shows two different tools instead of repeating the registry's first one — the
  model imitates the example literally, and the single-tool example produced
  shell-for-everything plans (file reads as fragile greps, fixes planned as test
  runs).
- **Plans no longer route local-file work to the web.** Bare subtasks in a task
  naming a workspace file now ground onto the registry's path-taking gatherer
  (`read_file`) instead of `gather_tools[0]` — grounding produced web queries
  like "Extract total revenue" for a local CSV that return nothing usable. A
  path-required tool with no `ground` template now grounds to its `path` field
  instead of an invalid `query`.
- **Invented scripts get created before they run.** A shell invoking a bare
  script nobody writes (`python analyze_sales.py`) is split: the child becomes
  the script write (abstract — the sub-plan supplies real code) and the run is
  appended after it. The model regenerates invented scripts 3x per child even
  with `can't open file` in the hint (live T3), so repair alone never saved
  these steps. `-c`/`-m` invocations and scripts a sibling writes are untouched,
  and the split never fires inside a file-producing task (it recursed to 35
  nodes / depth 6 live).
- **The mutation sub-plan's sink produces the file.** A task promising corrected
  contents reframes the sink child to 'write the corrected contents of X' —
  framed as analysis ('locate the failing test') the sink answered prose and the
  write-back shipped it over the source (live T2). A 'to `path`' deliverable
  keeps the analysis framing (its text is prose for the report).
- **Plans never contain forward deps.** The synthesis sink moves to the end of
  the child list before its 'deps = all siblings' wiring — a top-up appended
  after the model's own sink pointed forward and core rejected the whole plan
  (live T3: `cannot decompose` x3, 1-node run).
- **Mutation sub-plans actually write the fix.** 'write the corrected contents
  of `X`' (the mutation top-up's own child intent) now shapes into read → sink →
  write of `X`, bound to the sink's text; previously the sub-plan ran a read and
  stopped (live T2: the bug survived). The trigger is narrow: 'summarize/read
  the contents of `X`' never marks `X` for rewriting.
- **Reads don't count as writes.** The mutation top-up ("fix X in `path`") only
  skips when some child actually writes the path; a `read_file` child carrying
  the path in its args used to suppress it and the bug survived.
- **Named input files get read whole.** A task naming a workspace file gains a
  read child on the registry's path-taking gatherer when nothing else reads it —
  field-extraction shells ('grep X | awk') left the sink with a guessed field and
  none of the requested facts. Deliverables are never read back.
- **Named deliverables get planned as writes.** An intent promising a file
  ("write a summary report to `data-lab/report.md`") gains a `write_file` child
  bound to the sink's text (`$from`), and an intent naming an in-place change
  ("fix the bugs in `bugfix-lab/analyze.py`") gains a mutation child — live runs
  computed answers while the promised file never appeared and the bug survived.
  Mutation targets stay abstract so the sub-plan writes the real content;
  read-only files named in the intent are never flagged for rewriting.

#### Write integrity

- **A source-file write needs a real statement.** The code gate requires a
  parsed module with a statement of substance — a bare placeholder like
  `fixed_content` parses as a lone expression and live T2 shipped exactly that
  into `analyze.py`, waving echo/template/parse checks on the way.
- **A `*.py` write lands as code, not analysis.** Synthesis text wraps the
  corrected file in prose and markdown fences — live T2's complete fix sat
  inside ` ```python … ``` ` while the write carried the analysis and every
  attempt was (correctly) refused. The payload now resolves `$from` bindings
  and, when the text doesn't parse, takes the largest fenced block that does.
- **A `*.py` write must be valid Python.** Unparseable content is dropped at
  plan time (so the fix top-up fires) and fails the judge at exec time (so
  repair retries instead of shipping it): live T2 wrote the status line
  `updated code in bugfix-lab/analyze.py` over the source and pytest died on it
  (rc=2) while the bytes check called it DONE.
- **Echo and template writes are dropped.** A `write_file` whose content is the
  task's own intent text or an unfilled `{{placeholder}}` template is not
  content — live T2 wrote instruction prose over source code (breaking it) and
  live T3 wrote `{{total_revenue}}` into the deliverable, both suppressing the
  top-ups that would have planned real writes. All-garbage plans get re-planned
  through the existing repair loop.

#### Answer assembly

- **The head node always holds the answer.** Root-level decompositions converge
  on one synthesis sink even when the plan is pure task shape (write_file/shell);
  file-based plans previously produced no writer child, so `root.result` ended as
  a dict of raw tool dumps with no `text` — `run-with-overrides.sh`'s
  `root.result.text` was empty.
- **The head answer carries tool output, not just sibling prose.** Head
  assembly collected only `text`-shaped dep results (other sinks) — shell
  stdout and read_file content were dropped outright, so a tool-only run found
  zero sections and the answer collapsed to the model's first sentence (live
  T5: 2 of 3 requested facts sat verbatim in the dep results and were lost).
  Any surviving material now becomes a verbatim section — including a single
  one, which regeneration paraphrased away (live T5: the lone read_file result
  held `Petra Lund` and the chat answer dropped the name). Only a head with no
  material at all falls back to one plain synthesis call.
- **A failed leaf no longer empties the head answer.** The synthesis sink is
  exempt from failure cascades and runs once its deps are terminal (resilient
  claim), answering from surviving material; when some siblings fail, the parent
  partial-settles with the writer's text instead of escalating answerless
  (live: 4/5 runs ended `ESCALATED` with 0-char answers). `$from` deliverable
  writers get the same survival — live T3's report write was cascade-blocked.

#### Liveness & repair

- **Runs can no longer deadlock after a branch dies.** A parent escalated by
  `_collapse_dead_branch` now blocks its dep-consumers too, and the collapse
  re-check fires on the DONE path when the last live sibling finishes after an
  earlier failure — both gaps left `WAITING` parents with all-terminal kids,
  holding `active` true until the budget governor's 2-hour cap
  (`examples/intent-e2e.sh` caught both variants live).
- **Repair retries actually repair.** A tool node whose execution failed now
  re-derives its `args` (and `success_predicate`) from the failure hint before
  re-executing — retries used to replay byte-identical args, so a wrong command
  ran three times and escalated. Repair generation is best-effort: an LLM hiccup
  replays the old args rather than stalling the node.
- **State predicates no longer fail on written files.** `read_file`, `write_file`
  and `list_dir` declare a `check` result path and are judged deterministically
  from the result — an LLM judge shown `{bytes: N}` rejected correctly written
  files ("the file contains …" is not visible in the result).
- **Runtime errors refine the code that caused them.** A terminal failure whose
  error names a workspace file reopens the chain that authored it: the content
  source re-synthesizes with the traceback in hand, the write re-lands, and the
  failed node re-runs behind the write (dep-ordered). Generated code failed at
  run time (`ModuleNotFoundError`, wrong column names) while its writer sat
  DONE and every runner burned retries against the broken artifact — the error
  never reached the author. Bounded: one refine per source, one retry per node.
  The runner's re-run is deferred behind the write's DONE report — no dep
  edges are touched: the runner's output feeds the sink, so an edge back closed
  a cycle and deadlocked a whole run (live: 1800s timeout). Only an execution
  error tail (`| rc=…`) attributes a failure to a file — the success predicate
  names every task path, and a predicate echo once rewrote a working fix into
  test code (live T2).
- **Failed tool hints carry the real error.** A judged-FAIL report now appends
  rc and the stderr/stdout tail — repair re-derives args from that hint, and
  without it the model regenerated the same invented script 3x while
  `can't open file 'analyze_sales.py'` never surfaced (live T3).
- **Repair never touches `$from` bindings.** They are structural; the repair
  model mangled them (live T2: bind id `root/analyze.py`) and the exec was then
  rejected outright, burning every retry.
- **`cannot decompose` hints show the real reason.** The repair loop's final
  hint kept the last rejection detail instead of overwriting it with `None`.
- **`POST /policy` depth bound matches the governor's own config.** `max_depth`
  clamps to `DEFAULT_MAX_DEPTH` (17) instead of 12, so a UI settings save can no
  longer shrink a configured depth.

## [0.1.0] — 2026-11-07

Initial public release.

### Added

- **Core** (FastAPI): DAG store + validation, plan checkpoint, atomic claim
  handout (Algorithm-2 routing with visited-set exclusion, claim leases,
  locality preference), budget governor (LLM calls / seconds / depth / nodes),
  approvals with edit-and-resubmit, patch validation, event log, WebSocket
  feed, single-page UI with live DAG canvas.
- **Agents**: claim → decompose (LLM, structured outputs + repair loop) or
  exec → judge → report; redirect handoffs; heartbeat liveness; llm-down
  release path (a wedged runner doesn't spend repair attempts).
- **Sandbox**: the only place tools run — shell/files (workspace-confined,
  clipped, timed), `web_search` (SearXNG, reads every hit's page text),
  `http_fetch`, hot-reload **Python tools**, **MCP** stdio servers
  (mtime-watched manifest), dynamic tool discovery.
- **Deterministic small-model scaffolding**: decomposition shape pinned in
  code (synthesis sink convergence, branch deepening, named-part coverage),
  so 3b-class models drive real runs; per-run prompt/param overrides.
- **Document-shaped runs**: named-parts detection, cross-branch writer
  wiring, knowledge tree (`GET /runs/{id}/knowledge` + UI tab), doc-aware
  head assembly.
- **Data flow**: `{"$from": node, "path": …}` arg bindings resolved
  server-side at exec time; `check` (dotted result path, judged without the
  LLM) and `ground` (arg template) tool declarations.
- **Checkpointing**: SQLite run snapshots (WAL journal, zlib-compressed
  nodes column, legacy-plain-JSON fallback), approvals, capped event log —
  core resumes exactly after restart.
- **Loop nodes** with bounded requeue + `max_iterations` fallback to
  escalation; **metrics** endpoint (latency, TSR, FRT, delegation depth,
  first-pass success); **save-as-template** snapshots; unattended
  template-DAG acceptance path (0 LLM calls, 0 approvals).

### Security

- API binds `127.0.0.1` only — there is no auth; approvals gate the UI, not
  the network (see SECURITY.md).
- Path confinement (`Path.is_relative_to`), output clipping, per-command
  timeouts in the sandbox.
- Stale-approval replay blocked (attempts epoch + terminal-state gate);
  unvetted (post-startup-synced) tools park a first-use approval card.
- Pinned dependencies; CI runs ruff, pytest, pip-audit, CodeQL, and a
  Docker build on every push/PR.
