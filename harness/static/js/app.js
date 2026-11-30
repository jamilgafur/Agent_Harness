/* ==========================================================================
   Agent Harness UI — app logic
   Flow: sidebar picks the run · stage shows its DAG · inspector shows the
   selected node · the focus drawer (F) is where every issue gets resolved.
   Rendering is memoized per panel and coalesced to one draw per animation
   frame — WS state messages arrive in bursts and must not trigger N redraws.
   ========================================================================== */
'use strict';

// ---------- state ----------
let RUN = null, ALL = {}, AGENTS = {}, WS = null; // ALL: run_id -> {intent,created,nodes,stats,active,pending:Set}
let FOREST = {};   // run_id -> {pos:{nid:{x,y}}, yOff, h}  (set by draw)
const SEEN = new Set(), POSPREV = {}, AGPOS = {}, ANIM = {};
let view = { x: 40, y: 30, k: 1 };
const W = 256, H = 76, CW = 352, RH = 100; // node-box geometry (px) — keep in step with .node font sizes
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------- toasts ----------
let TOAST_N = 0;
function toast(msg, kind = 'info', ms = 4200) {
  const t = document.createElement('div');
  t.className = 'toast ' + kind;
  t.innerHTML = `<div class="tmsg">${msg}</div><span class="tx">✕</span>`;
  $('toasts').appendChild(t);
  const kill = () => t.remove();
  t.querySelector('.tx').onclick = kill;
  setTimeout(kill, ms);
  while ($('toasts').children.length > 5) $('toasts').firstChild.remove();
  TOAST_N++;
}

// ---------- ui settings (localStorage) ----------
const SETDEF = { theme: 'dark', font: 16, anim: true, devOpen: true, autoFit: true, v: 2 };
const savedUI = JSON.parse(localStorage.getItem('harness_ui') || '{}');
const UI = { ...SETDEF, ...savedUI };
function saveUI(patch) {
  Object.assign(UI, patch);
  localStorage.setItem('harness_ui', JSON.stringify(UI));
  applyUI();
}
function applyUI() {
  document.body.dataset.theme = UI.theme;
  document.body.style.fontSize = UI.font + 'px';
  document.body.classList.toggle('no-anim', !UI.anim);
}
applyUI();

let POLICY = {};   // server policy mirror (ws + /policy), used by settings panel
const api = async (m, p, b) => {
  const r = await fetch(p, { method: m, headers: { 'content-type': 'application/json' }, body: b ? JSON.stringify(b) : undefined });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.status);
  return r.json();
};

// ---------- render coalescing: one paint per frame, never per message ----------
let NEED = null;
function scheduleDraw() {
  if (NEED) return;
  NEED = requestAnimationFrame(() => { NEED = null; draw(); drawRuns(); });
}

async function boot() {
  const h = await api('GET', '/health'); const lm = h.llm || {};
  $('health').textContent = `core ✓ · ${lm.provider || 'ollama'} ${h.llm_ok ? '✓' : '✗'}${lm.model ? ' ' + lm.model : ''}`;
  try { POLICY = await api('GET', '/policy'); } catch (e) {}
  await refreshRuns(); ws(); loadFiles(); loadTools();
  requestAnimationFrame(tick);
}

// ---------- websocket ----------
function ws() {
  const s = new WebSocket(`ws://${location.host}/ws`); WS = s;
  s.onmessage = ev => {
    const m = JSON.parse(ev.data);
    if (m.type === 'state') {
      const r = ALL[m.run_id] || (ALL[m.run_id] = {});
      r.nodes = m.nodes; r.stats = m.stats; r.active = m.active; r.pending = new Set(m.pending || []);
      r.phase = m.phase; r.constraints = m.constraints || []; r.plan_ready = m.plan_ready;
      r.prompts = m.prompts || {}; r.params = m.params || {}; r.warnings = m.warnings || [];
      scheduleDraw(); planBar(); attention();
      if (m.run_id === RUN) filesMaybeRefresh(m.nodes);
    }
    if (m.type === 'agents') { AGENTS = m.agents; drawAgentsPanel(); attention(); }
    if (m.type === 'log') { if (m.event.run_id === RUN) logLine(m.event); }
    if (m.type === 'approval') {
      attention(); const r = ALL[m.approval.run_id];
      if (r) {
        r.pending = r.pending || new Set();
        m.approval.status === 'pending' ? r.pending.add(m.approval.node_id) : r.pending.delete(m.approval.node_id);
        scheduleDraw();
      }
    }
    if (m.type === 'run') { refreshRuns(); }
    if (m.type === 'policy') { POLICY = m.policy || {}; }
    if (m.type === 'run_deleted') {
      delete ALL[m.run_id];
      if (RUN === m.run_id) { RUN = null; $('detail').innerHTML = `<div class="fempty">select a run, then click a node</div>`; }
      refreshRuns();
    }
  };
  s.onclose = () => setTimeout(ws, 3000);
}

async function refreshRuns() {
  const runs = await api('GET', '/runs');
  const ids = new Set(runs.map(r => r.id));
  for (const r of runs.slice(0, 12)) {
    const s = await api('GET', `/runs/${r.id}`);
    ALL[r.id] = {
      intent: r.intent, created: r.created, nodes: s.nodes, stats: s.stats, active: s.active,
      phase: s.phase, constraints: s.constraints || [], plan_ready: s.plan_ready,
      prompts: s.prompts || {}, params: s.params || {}, warnings: s.warnings || [],
      pending: new Set(s.pending || [])
    };
  }
  for (const id of Object.keys(ALL)) if (!ids.has(id)) delete ALL[id];
  if (!RUN && runs[0]) RUN = runs[0].id;
  if (RUN && !ALL[RUN]) RUN = runs[0] ? runs[0].id : null;
  drawRuns(); planBar();
  if (RUN) {
    $('log').innerHTML = '';
    (await api('GET', `/runs/${RUN}/events`)).forEach(logLine);
    scheduleDraw();
    if (UI.autoFit) fit();
  }
  const m = await api('GET', '/metrics');
  const t = m.total;
  $('metrics').textContent = t.tsr_pct === null ? 'no finished runs'
    : `TSR ${t.tsr_pct}% · ${(t.avg_latency_ms / 1000).toFixed(0)}s · depth ${t.max_delegation_depth} · 1st-pass ${t.first_pass_pct}%`;
  attention();
}

// ---------- sidebar: run list ----------
let RUNS_KEY = '';
function drawRuns() {
  // memoized: WS state messages arrive per node transition — skip identical renders
  const key = RUN + '|' + Object.entries(ALL).map(([rid, r]) => {
    const nodes = Object.values(r.nodes || {});
    return rid + nodes.length + nodes.filter(n => n.state === 'DONE').length +
      nodes.filter(isBreak).length + (r.pending || new Set()).size + (r.active ? 1 : 0) +
      (r.phase === 'planning' ? 1 : 0) + (r.plan_ready ? 1 : 0);
  }).join('|');
  if (key === RUNS_KEY) return;
  RUNS_KEY = key;
  $('runlist').innerHTML = Object.entries(ALL)
    .sort((a, b) => (b[1].created || 0) - (a[1].created || 0))
    .map(([rid, r]) => {
      const nodes = Object.values(r.nodes || {}), total = nodes.length;
      const done = nodes.filter(n => n.state === 'DONE').length;
      const brk = nodes.filter(isBreak).length, pend = (r.pending || new Set()).size;
      const escd = nodes.filter(n => n.state === 'ESCALATED').length;
      const color = r.plan_ready ? '#e3b341' : r.phase === 'planning' ? '#8b949e'
        : brk ? '#f85149' : pend + escd ? '#e3b341' : r.active ? '#58a6ff'
        : (done === total && total ? '#3fb950' : '#8b949e');
      return `<div class="runit ${rid === RUN ? 'on' : ''}" title="${esc(r.intent || '')}" onclick="selRun('${rid}')">
        <span class="sdot" style="background:${color};margin-top:5px"></span>
        <div class="rtitle">${r.phase === 'planning' ? '📋 ' : ''}${esc((r.intent || rid).slice(0, 42))}</div>
        <div class="rmeta"><span>${done}/${total}</span>
          ${brk ? `<span style="color:#f85149">⛔ ${brk}</span>` : ''}
          ${pend ? `<span style="color:#e3b341">⏸ ${pend}</span>` : ''}
          ${r.plan_ready ? '<span style="color:#e3b341">plan ready</span>' : ''}
          ${r.active || r.phase === 'planning' ? '' : '<span>✓</span>'}</div>
        <button class="rdel ghost" title="delete run" onclick="event.stopPropagation();delRun('${rid}')">✕</button>
      </div>`;
    }).join('') || `<div class="fempty">no runs yet — hit <b>＋ New run</b></div>`;
}

// ---------- plan checkpoint bar (plan first, user approves, then bottom-up) ----------
let PLANBAR_KEY = '';
function planBar() {
  const r = ALL[RUN], bar = $('planbar');
  if (!r || r.phase !== 'planning') { bar.style.display = 'none'; PLANBAR_KEY = ''; return; }
  bar.style.display = 'block';
  const n = Object.keys(r.nodes || {}).length;
  const gated = Object.values(r.nodes || {}).filter(x => !x.tool && x.state === 'PENDING' &&
    (x.deps || []).some(d => (r.nodes[d] || {}).tool)).length;
  // re-render only when something meaningful changed — the input must keep focus
  const key = RUN + '|' + n + '|' + gated + '|' + r.plan_ready + '|' + (r.constraints || []).join('§') +
    '|' + JSON.stringify(r.prompts || {}) + JSON.stringify(r.params || {});
  if (key === PLANBAR_KEY) return;
  PLANBAR_KEY = key;
  const pr = r.prompts || {}, pa = r.params || {};
  const cfHtml = `
    <details style="margin-top:8px"><summary style="cursor:pointer;color:var(--dim)">⚙ prompts &amp; parameters (advanced)</summary>
    <div style="margin-top:6px;color:var(--dim);font-size:var(--fs-xs)">blank = built-in default · applies to everything decomposed/written after saving</div>
    <div style="margin-top:4px;color:var(--dim);font-size:var(--fs-xs)">decompose prompt</div>
    <textarea id="p_decompose" placeholder="default (built-in)" style="min-height:40px">${esc(pr.decompose || '')}</textarea>
    <div style="margin-top:4px;color:var(--dim);font-size:var(--fs-xs)">synthesize prompt</div>
    <textarea id="p_synthesize" placeholder="default (built-in)" style="min-height:40px">${esc(pr.synthesize || '')}</textarea>
    <div style="margin-top:4px;color:var(--dim);font-size:var(--fs-xs)">judge prompt</div>
    <textarea id="p_judge" placeholder="default (built-in)" style="min-height:40px">${esc(pr.judge || '')}</textarea>
    <div class="row" style="margin-top:6px">
      <input id="pm_model" placeholder="default (env MODEL)" value="${esc(pa.model || '')}" title="model" style="min-width:150px">
      <input id="pm_temperature" type="number" min="0" max="1" step="0.05" placeholder="temperature" title="temperature 0..1" value="${pa.temperature ?? ''}" style="width:110px">
      <input id="pm_child_cap" type="number" min="1" max="6" placeholder="child cap" title="child cap 1..6" value="${pa.child_cap ?? ''}" style="width:90px">
      <input id="pm_max_results" type="number" min="3" max="10" placeholder="max results" title="max results 3..10" value="${pa.max_results ?? ''}" style="width:100px">
      <input id="pm_gather_tools" placeholder="gather tools, comma-separated" title="gather tools" value="${esc((pa.gather_tools || []).join(','))}" style="min-width:170px">
      <input id="pm_sink_tool" placeholder="sink tool" title="sink tool" value="${esc(pa.sink_tool || '')}" style="width:100px">
      <button onclick="saveConfig()">save overrides</button>
    </div>
    </details>`;
  const chips = (r.constraints || []).map((c, i) => `<span class="chip">${esc(c)} <b style="cursor:pointer;color:#f85149" onclick="delConstraint(${i})" title="remove">✕</b></span>`).join(' ');
  bar.innerHTML = `<b>📋 planning the run — nothing executes until you approve</b>
    <span class="chip">${r.plan_ready ? `plan ready · ${n} nodes` : `decomposing… ${n} nodes so far`}</span>
    ${gated ? `<span class="chip" title="these branches plan further once their searches return results">${gated} branch${gated === 1 ? '' : 'es'} refine after results</span>` : ''}
    ${(r.warnings || []).length ? `<span class="chip attn" title="${esc(r.warnings.join('\n'))}">⚠ ${r.warnings.length} warning${r.warnings.length === 1 ? '' : 's'} — hover</span>` : ''}
    <div style="margin-top:8px;color:var(--dim);font-size:var(--fs-sm);line-height:1.6">
      The agents broke your request into atomic steps (the tree below). Review it:
      add constraints or instructions (e.g. <i>ignore methodology</i>, <i>discuss cost</i>),
      <b>＋ add branches</b> (top-level or click a node → <b>add a branch here</b>) — nodes you add are
      reasoned out by the LLM using the neighbor context — ✎ edit intent rewrites any step,
      ✏️ break down further re-plans it. Then start the work.
      It runs <b>bottom-up</b>: leaves gather, each writer condenses its neighbours,
      and the head ends with the answer.</div>
    <div class="row" style="margin-top:8px">
      <input id="consinput" placeholder="add a constraint or instruction…" style="flex:1;min-width:220px;padding:6px 10px"
        onkeydown="if(event.key==='Enter')setConstraints([...(ALL[RUN].constraints||[]),this.value])">
      <button onclick="setConstraints([...(ALL[RUN].constraints||[]),document.getElementById('consinput').value])">add</button>
      ${chips}</div>
    <div class="row" style="margin-top:8px">
      <button class="ok" style="padding:7px 18px;font-weight:bold" onclick="goRun()" ${r.plan_ready ? '' : 'disabled title="planners still working…"'}>✔ plan is good — start bottom-up execution</button>
      ${!r.plan_ready ? `<button class="danger" onclick="goRun()" title="start with the plan as-is now${gated ? ` — ${gated} branch${gated === 1 ? '' : 'es'} will refine after results arrive` : ''}">⚠ start partial plan anyway</button>` : ''}
      <button onclick="addBranch('root')" title="add a new branch under the head — the LLM fleshes it out from what you type">＋ add a top-level branch</button>
    </div>${cfHtml}`;
}
async function saveConfig() {
  const prompts = {}, params = {};
  for (const k of ['decompose', 'synthesize', 'judge']) { const v = $('p_' + k).value.trim(); if (v) prompts[k] = v; }
  const model = $('pm_model').value.trim(); if (model) params.model = model;
  const t = $('pm_temperature').value; if (t !== '') params.temperature = +t;
  const cc = $('pm_child_cap').value; if (cc !== '') params.child_cap = +cc;
  const mr = $('pm_max_results').value; if (mr !== '') params.max_results = +mr;
  const gt = $('pm_gather_tools').value.trim(); if (gt) params.gather_tools = gt.split(',').map(s => s.trim()).filter(Boolean);
  const st = $('pm_sink_tool').value.trim(); if (st) params.sink_tool = st;
  await api('PUT', `/runs/${RUN}/config`, { prompts, params });
  toast('✓ prompts &amp; parameters saved — applies to everything decomposed from now on', 'ok');
  PLANBAR_KEY = ''; planBar();
}
async function setConstraints(list) {
  const clean = [...new Set(list.map(x => String(x).trim()).filter(Boolean))];
  PLANBAR_KEY = '';
  await api('PUT', `/runs/${RUN}/constraints`, { constraints: clean });
  toast('✓ constraints updated', 'ok');
  planBar();
}
async function delConstraint(i) {
  const r = ALL[RUN]; await setConstraints((r.constraints || []).filter((_, j) => j !== i));
}
async function goRun() {
  PLANBAR_KEY = ''; await api('POST', `/runs/${RUN}/go`);
  planBar(); toast('▶ plan approved — execution started', 'ok');
}

function askText(title, placeholder, onok) {
  $('modalbody').innerHTML = `<b>${title}</b>
    <div class="row" style="margin-top:8px"><input id="askv" placeholder="${esc(placeholder)}" style="flex:1;min-width:260px;padding:6px 10px"></div>
    <div class="row" style="margin-top:8px"><button id="askok" class="primary">ok</button><button onclick="$('modal').style.display='none'">cancel</button></div>`;
  $('modal').style.display = 'flex';
  const v = $('askv'); v.focus();
  $('askok').onclick = () => { const t = v.value.trim(); if (t) { $('modal').style.display = 'none'; onok(t); } };
  v.onkeydown = e => { if (e.key === 'Enter') $('askok').click(); };
}
function addBranch(parent) {
  askText(`＋ new branch under ${parent} — the LLM will break it down using the neighbor context`,
    'e.g. compare vLLM vs TGI for production serving', async text => {
      await api('POST', `/runs/${RUN}/nodes`, { intent: text, parent });
    });
}
async function editIntent(rid, nid) {
  askText(`✎ edit intent — ${nid}`, 'refined instruction', async text => {
    await api('PATCH', `/runs/${rid}/nodes/${nid}`, { intent: text });
    clickNode(nid);
  });
}
async function editArgs(rid, nid) {
  const n = (await fetchNode(rid, nid)) || {};
  $('modalbody').innerHTML = `<b>⚙ args — ${esc(nid)} <span style="color:var(--dim)">${esc(n.tool || '')}</span></b>
    <textarea id="argedit" style="min-height:220px;margin-top:6px">${esc(JSON.stringify(n.args || {}, null, 2))}</textarea>
    <div class="row" style="margin-top:8px"><button id="argsave" class="primary">save args</button><button onclick="$('modal').style.display='none'">cancel</button></div>`;
  $('modal').style.display = 'flex';
  $('argsave').onclick = async () => {
    let a; try { a = JSON.parse($('argedit').value); } catch (e) { return alert('bad JSON'); }
    await api('PATCH', `/runs/${rid}/nodes/${nid}`, { args: a });
    $('modal').style.display = 'none'; clickNode(nid);
  };
}
async function replanNode(rid, nid) {
  await api('POST', `/runs/${rid}/nodes/${nid}/replan`);
  $('detailhint').textContent = 'click a node'; scheduleDraw();
}
async function selRun(rid) {
  if (!ALL[rid] || rid === RUN) return;
  RUN = rid; PLANBAR_KEY = ''; RUNS_KEY = '';
  $('log').innerHTML = '';
  $('detailhint').textContent = 'click a node';
  $('detail').innerHTML = `<div class="fempty">click a node on the graph</div>`;
  (await api('GET', `/runs/${rid}/events`)).forEach(logLine);
  drawRuns(); planBar(); scheduleDraw();
  if (UI.autoFit) fit();
}
async function delRun(rid) {
  const active = ALL[rid] && ALL[rid].active;
  if (!confirm(active ? `run ${rid} is ACTIVE — stop it and delete?` : 'delete run ' + rid + '?')) return;
  await api('DELETE', `/runs/${rid}${active ? '?force=1' : ''}`);
  delete ALL[rid]; RUNS_KEY = ''; drawRuns();
}

// ---------- tools & skills (inspector) ----------
async function loadTools() {
  try {
    const t = await api('GET', '/tools');
    $('tools').innerHTML = Object.entries(t.tools || {}).map(([name, m]) =>
      `<div class="trow"><span class="tname">${esc(name)}</span>
       <span class="tmeta">${esc(m.desc || '')}</span>
       <span class="tag ${m.dynamic ? 'dyn' : ''}">${m.dynamic ? (m.unvetted ? 'unvetted' : 'skill') : 'built-in'}</span></div>`).join('')
      || '<span class="chip">none</span>';
  } catch (e) { $('tools').innerHTML = '<span class="chip">core unreachable</span>'; }
}
async function createSkill() {
  const body = {
    name: $('sk_name').value.trim(), desc: $('sk_desc').value.trim(),
    required: $('sk_args').value.split(',').map(s => s.trim()).filter(Boolean),
    cmd: $('sk_cmd').value
  };
  try {
    await api('POST', '/skills', body);
    $('skillhint').textContent = '✓ registered — usable at the next claim';
    loadTools();
  } catch (e) { $('skillhint').textContent = 'rejected — check name/placeholders'; }
}

// ---------- workspace files panel ----------
let FILESDIR = '', FILES_SIG = '';
function filesMaybeRefresh(nodes) {
  // auto-refresh only when a node produced new output — not on every state tick
  const produced = Object.values(nodes || {}).filter(n => n.has_result).length;
  const sig = RUN + ':' + produced;
  if (sig !== FILES_SIG) { FILES_SIG = sig; loadFiles(); }
}
async function loadFiles(dir) {
  FILESDIR = dir ?? FILESDIR;
  try {
    const f = await api('GET', '/workspace/files?path=' + encodeURIComponent(FILESDIR || '.'));
    $('filespath').textContent = '/' + (FILESDIR || '');
    $('files').innerHTML = (FILESDIR ? `<button onclick="loadFiles('')">..</button>` : '') +
      (f.entries || []).map(e => e.endsWith('/')
        ? `<button onclick="loadFiles('${esc((FILESDIR ? FILESDIR + '/' : '') + e.slice(0, -1))}')">📁 ${esc(e)}</button>`
        : `<button onclick="showFile('${esc((FILESDIR ? FILESDIR + '/' : '') + e)}')">${esc(e)}</button>`).join('')
      || '<span class="chip">empty</span>';
  } catch (e) { $('files').innerHTML = '<span class="chip">sandbox unreachable</span>'; }
}
async function showFile(p) {
  const f = await api('GET', '/workspace/file?path=' + encodeURIComponent(p));
  $('modalbody').innerHTML = `<b>${esc(p)}</b>
    <textarea readonly style="min-height:300px;margin-top:6px">${esc(f.content)}</textarea>
    <div class="row" style="margin-top:8px"><button onclick="$('modal').style.display='none'">close</button></div>`;
  $('modal').style.display = 'flex';
}
