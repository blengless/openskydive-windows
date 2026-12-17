/* OpenSkydive web console — vanilla ES module, no build step required. */

const $ = (id) => document.getElementById(id);
const enc = new TextEncoder();

const POLICIES = {
  permissive: "Ask only before destructive and financial actions; catastrophic commands are always blocked.",
  balanced: "Ask before sending, deleting, paying and system-changing actions; block catastrophic commands.",
  guide: "Preview actions as annotations without controlling the desktop.",
  strict: "Ask before every click, drag, keystroke and typed action.",
};

const ACTION_GLYPHS = {
  click: "◎", double_click: "◎", right_click: "◎", move: "➤", drag: "✥", scroll: "↕",
  type: "Aa", key: "⌘", wait: "…", annotate: "✎", done: "✓", ask: "?", noop: "·",
};

const state = {
  ws: null,
  connected: false,
  reconnectDelay: 800,
  settings: null,
  runtime: { mode: "virtual", size: [1280, 800] },
  status: { state: "idle", active: false, runtime: "virtual", step: 0 },
  sessions: [],
  memories: [],
  events: [],
  liveSessionId: null,
  viewingSessionId: null,
  viewingHistory: false,
  confirm: null,
  frame: { w: 1280, h: 800, seq: 0, ts: 0 },
  annotations: [],
  ripples: [],
  cursor: null,
  usage: { input_tokens: 0, output_tokens: 0, budget_tokens: 0 },
  usageTotal: { input_tokens: 0, output_tokens: 0 },
  narrationSeq: 0,
  voice: { listening: false, recognition: null, streaming: null, interim: "", final: "" },
  settingsOpen: false,
  lastEsc: 0,
  quickTasks: [],
};

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const trunc = (s, n) => { s = String(s ?? ""); return s.length > n ? s.slice(0, n - 1) + "…" : s; };
const fmtTime = (ts) => new Date((ts || Date.now() / 1000) * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
function timeAgo(ts) {
  const s = Math.max(0, Date.now() / 1000 - (ts || 0));
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}
const stateLabels = {
  idle: "Idle",
  running: "Agent running",
  waiting_confirmation: "Waiting for approval",
  waiting_user: "Waiting for your reply",
  paused: "Paused — you control mouse",
};

// ───────────────────────────────────────────────────────────── WebSocket
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  state.ws = ws;
  ws.onopen = () => {
    state.connected = true;
    state.reconnectDelay = 800;
    if (state.voice.streaming) state.voice.streaming.resume();
  };
  ws.onclose = () => {
    state.connected = false;
    setTimeout(connect, state.reconnectDelay);
    state.reconnectDelay = Math.min(8000, state.reconnectDelay * 1.6);
  };
  ws.onerror = () => { /* onclose handles reconnect */ };
  ws.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    handleMessage(msg);
  };
}

function send(msg) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify(msg));
    return true;
  }
  toast("Not connected to the OpenSkydive server.", "err");
  return false;
}

function handleMessage(msg) {
  switch (msg.type) {
    case "snapshot": return applySnapshot(msg.data);
    case "frame": return applyFrame(msg.data);
    case "event": return handleEngineEvent(msg.event);
    case "settings":
      state.settings = msg.data;
      renderStatus();
      renderSettingsForm(false);
      return;
    case "status":
      state.status = { ...(state.status || {}), ...(msg.data || {}) };
      renderStatus();
      return;
    case "memories":
      state.memories = msg.data || [];
      renderMemories();
      return;
    case "error":
      toast(msg.message || "Server error", "err");
      return;
    case "pong":
      return;
    default:
      return;
  }
}

function applySnapshot(data) {
  state.settings = data.settings;
  state.runtime = data.runtime || { mode: "virtual", size: [1280, 800] };
  state.status = data.status || state.status;
  state.sessions = data.sessions || [];
  state.memories = data.memories || [];
  state.usageTotal = data.usage_total || { input_tokens: 0, output_tokens: 0 };
  state.liveSessionId = state.status.session_id || null;
  state.usage = {
    input_tokens: state.status.input_tokens || 0,
    output_tokens: state.status.output_tokens || 0,
    budget_tokens: state.status.budget_tokens || 0,
  };
  if (data.session) {
    state.viewingSessionId = data.session.id;
    state.viewingHistory = false;
    state.events = data.session.events || [];
  } else {
    state.viewingSessionId = state.liveSessionId;
    state.viewingHistory = false;
    state.events = [];
  }
  if (state.status && state.status.confirmation) {
    state.confirm = state.status.confirmation;
    showConfirm(state.status.confirmation);
  } else {
    state.confirm = null;
    hideConfirm();
  }
  if ($("version-badge") && data.version) $("version-badge").textContent = "v" + data.version;
  renderAll();
  scrollTimeline(true);
}

function applyFrame(data) {
  const img = $("screen-img");
  img.src = "data:image/jpeg;base64," + data.jpeg;
  if (!img.classList.contains("visible")) {
    img.classList.add("visible");
    $("screen-placeholder").classList.add("hidden");
  }
  state.frame.w = data.w;
  state.frame.h = data.h;
  state.frame.seq = data.seq;
  state.frame.ts = data.ts;
  $("screen-dims").textContent = `${data.w} × ${data.h}`;
  const cap = data.capture_ms != null ? `${Number(data.capture_ms).toFixed(1)} ms cap` : "—";
  const encMs = data.encode_ms != null ? `${Number(data.encode_ms).toFixed(1)} ms enc` : "—";
  $("stream-stats").textContent = `${cap} · ${encMs} · frame ${data.seq}`;
}

// ─────────────────────────────────────────────────────── Engine events
function handleEngineEvent(ev) {
  if (!ev || !ev.type) return;
  const d = ev.data || {};
  if (ev.type === "state") {
    const prev = state.status.state;
    state.status.state = d.state;
    state.status.active = d.state !== "idle";
    if (d.session_id) state.liveSessionId = d.session_id;
    if (d.task) state.status.task = d.task;
    if (d.runtime) state.status.runtime = d.runtime;
    if (d.state === "running" && prev === "idle" && d.session_id && !d.reason) {
      // A fresh task session started → switch to live view.
      state.viewingHistory = false;
      state.viewingSessionId = d.session_id;
      state.liveSessionId = d.session_id;
      state.events = [];
      state.confirm = null;
      hideConfirm();
      renderTimeline();
      $("timeline-sub").textContent = "Realtime action audit trail";
    }
    if (d.state === "waiting_confirmation") { /* modal driven by confirm_request */ }
    if (d.state === "idle" && state.status.status) { /* noop */ }
    renderStatus();
    if (d.state === "idle") {
      hideConfirm();
      state.confirm = null;
      fetchSessions();
    }
    return;
  }
  if (ev.type === "task") {
    if (ev.session_id && !state.viewingHistory && state.viewingSessionId !== ev.session_id) {
      state.viewingSessionId = ev.session_id;
      state.events = [];
      renderTimeline();
    }
    if (ev.session_id) state.liveSessionId = ev.session_id;
  }
  // Ignore events from other sessions while browsing history.
  if (state.viewingHistory && ev.session_id && ev.session_id !== state.viewingSessionId) {
    if (ev.type === "session_end") fetchSessions();
    return;
  }
  if (ev.session_id && !state.viewingSessionId) state.viewingSessionId = ev.session_id;

  if (ev.type === "usage") {
    state.usage = {
      input_tokens: d.input_tokens || 0,
      output_tokens: d.output_tokens || 0,
      budget_tokens: d.budget_tokens || 0,
    };
    renderUsage();
    return;
  }
  if (ev.type === "annotation") {
    const a = Object.assign({}, d.annotation || {});
    a.expires_at = d.expires_at || Date.now() / 1000 + (a.ttl_ms || 4000) / 1000;
    a._born = performance.now();
    a._id = `${Date.now()}-${Math.random()}`;
    state.annotations.push(a);
    setNarration(`Annotating: ${a.shape}${a.text ? " — " + a.text : ""}`);
    addEvent(ev);
    return;
  }
  if (ev.type === "annotation_clear") {
    state.annotations = [];
    return;
  }
  if (ev.type === "confirm_request") {
    state.confirm = d;
    showConfirm(d);
  }
  if (ev.type === "confirm_result" && state.confirm && state.confirm.request_id === d.request_id) {
    // Guidance or a decision from another client can retire the open dialog.
    state.confirm = null;
    hideConfirm();
  }
  if (ev.type === "done") {
    setNarration(d.text || "Task complete.");
    toast("Task complete", "ok");
  }
  if (ev.type === "error") {
    setNarration(d.message || "Error");
    toast(d.message || "Error", "err");
  }
  if (ev.type === "stopped") {
    toast(`Stopped (${d.reason || "user"})`, "warn");
    hideConfirm();
    state.confirm = null;
  }
  if (ev.type === "ask") setNarration(d.text || "Waiting for your reply…");
  if (ev.type === "message" && d.text) setNarration(d.text);
  if (ev.type === "thought" && d.text) setNarration(d.text);
  if (ev.type === "action") {
    const a = d.action || {};
    if (["click", "double_click", "right_click"].includes(a.type)) {
      state.ripples.push({ x: a.x, y: a.y, t0: performance.now(), dur: 520 });
      state.cursor = { x: a.x, y: a.y, t0: performance.now() };
    } else if (["move", "drag"].includes(a.type)) {
      state.cursor = { x: a.to_x ?? a.x, y: a.to_y ?? a.y, t0: performance.now() };
    }
    if (a.type === "type" && d.ok) setNarration(`Typed ${String(a.text || "").length} characters`);
    else setNarration(`${d.describe || a.type}${d.detail ? " — " + d.detail : ""}`);
  }
  if (ev.type === "memory" && d.action === "added") {
    toast(`Remembered: ${trunc(d.text, 70)}`, "ok");
    fetchMemories();
  }
  if (ev.type === "session_end") {
    fetchSessions();
  }
  addEvent(ev);
}

function addEvent(ev) {
  state.events.push(ev);
  if (state.events.length > 600) state.events.splice(0, state.events.length - 600);
  appendEventToDOM(ev);
}

// ─────────────────────────────────────────────────────── Timeline DOM
function eventHTML(ev) {
  const d = ev.data || {};
  switch (ev.type) {
    case "task":
      return `<div class="ev ev-user"><div class="ev-body"><div class="ev-message"><strong>Task</strong> · ${esc(d.text)}</div></div></div>`;
    case "user_message":
      return `<div class="ev ev-user"><div class="ev-body"><div class="ev-message">${esc(d.text)}</div></div></div>`;
    case "thought":
      return `<div class="ev"><div class="ev-rail"><div class="ev-icon">✎</div></div><div class="ev-body"><div class="ev-thought">${esc(d.text)}</div></div></div>`;
    case "message":
      return `<div class="ev"><div class="ev-rail"><div class="ev-icon info">◆</div></div><div class="ev-body"><div class="ev-message">${esc(d.text)}</div></div></div>`;
    case "observation":
      return "";
    case "safety": {
      if (d.decision !== "block") return "";
      const tiers = tiersHTML(d.tiers, d.decision);
      return `<div class="ev"><div class="ev-rail"><div class="ev-icon fail">⊘</div></div><div class="ev-body"><div class="ev-card action-fail"><div class="ev-head"><span class="ev-safety-pill block">BLOCKED</span><span class="ev-title">${esc(d.describe)}</span></div><div class="ev-detail">${esc(d.reason)}</div>${tiers}</div></div></div>`;
    }
    case "confirm_request": {
      const tiers = tiersHTML(d.tiers, "confirm");
      return `<div class="ev"><div class="ev-rail"><div class="ev-icon warn">!</div></div><div class="ev-body"><div class="ev-card action-warn"><div class="ev-head"><span class="ev-safety-pill confirm">APPROVAL REQUESTED</span></div><div class="ev-line" style="margin-top:5px;font-weight:650">${esc(d.describe)}</div><div class="ev-detail">${esc(d.reason || "")}</div>${tiers}</div></div></div>`;
    }
    case "confirm_result":
      if (d.superseded) return '<div class="ev-system">Approval request superseded by new guidance</div>';
      return `<div class="ev-system">${d.approved ? "✓ Approval granted" : "✕ Action denied"}${d.describe ? " — " + esc(d.describe) : ""}</div>`;
    case "action": {
      const a = d.action || {};
      const blocked = !!d.blocked, denied = !!d.denied;
      const cls = d.ok ? "action-ok" : (denied ? "action-warn" : "action-fail");
      const iconCls = d.ok ? "ok" : (denied ? "warn" : "fail");
      const glyph = ACTION_GLYPHS[a.type] || "•";
      const badge = d.ok ? "" : `<span class="ev-safety-pill ${denied ? "confirm" : "block"}">${blocked ? "BLOCKED" : denied ? "DENIED" : "FAILED"}</span>`;
      const metaBits = [`step ${d.step ?? ""}`];
      if (d.latency_ms != null) metaBits.push(`${d.latency_ms} ms`);
      if (a.type === "click" && a.x != null) metaBits.push(`(${a.x}, ${a.y})`);
      return `<div class="ev"><div class="ev-rail"><div class="ev-icon ${iconCls}">${esc(glyph)}</div></div><div class="ev-body"><div class="ev-card ${cls}" title="${esc(JSON.stringify(a))}"><div class="ev-head"><span class="ev-title">${esc(d.describe || a.type)}</span>${badge}</div>${d.detail ? `<div class="ev-detail">${esc(d.detail)}</div>` : ""}<div class="ev-meta">${esc(metaBits.join(" · "))}</div></div></div></div>`;
    }
    case "done":
      return `<div class="ev"><div class="ev-rail"><div class="ev-icon ok">✓</div></div><div class="ev-body"><div class="ev-done">${esc(d.text || "Task complete.")}</div></div></div>`;
    case "error":
      return `<div class="ev"><div class="ev-rail"><div class="ev-icon fail">!</div></div><div class="ev-body"><div class="ev-error">${esc(d.message || "Error")}${d.hint ? `<span class="hint">${esc(d.hint)}</span>` : ""}</div></div></div>`;
    case "usage_limit":
      return `<div class="ev"><div class="ev-rail"><div class="ev-icon warn">!</div></div><div class="ev-body"><div class="ev-error">${esc(d.message || "Token budget reached")}</div></div></div>`;
    case "stopped":
      return `<div class="ev-system">■ Stopped · ${esc(d.reason || "user")}</div>`;
    case "ask":
      return `<div class="ev"><div class="ev-rail"><div class="ev-icon warn">?</div></div><div class="ev-body"><div class="ev-ask">${esc(d.text || "The agent needs your input.")}</div></div></div>`;
    case "annotation":
      return `<div class="ev-system">✎ ${esc((d.annotation || {}).shape || "annotation")}${(d.annotation || {}).text ? " — " + esc(d.annotation.text) : ""} annotation</div>`;
    case "memory":
      return `<div class="ev-system">✦ Memory saved: ${esc(d.text)}</div>`;
    case "stop_requested":
      return "";
    case "session_end":
      return "";
    default:
      return "";
  }
}

function tiersHTML(tiers, decision) {
  if (!tiers || !tiers.length) return "";
  return `<div class="tier-list">` + tiers.map((t) => {
    const dec = String(t.decision || "").toUpperCase();
    const cls = dec === "BLOCK" ? "block" : dec === "CONFIRM" ? "confirm" : dec === "ALLOW" ? "allow" : "confirm";
    return `<div class="tier-row"><span class="ev-safety-pill ${cls}">T${t.tier} ${esc(dec)}</span><span class="tier-name">${esc(t.category || "")}</span><span>${esc(t.reason || "")}${t.latency_ms != null ? ` <span class="muted">(${t.latency_ms} ms)</span>` : ""}</span></div>`;
  }).join("") + `</div>`;
}

function nearBottom() {
  const el = $("timeline");
  return el.scrollHeight - el.scrollTop - el.clientHeight < 120;
}

function appendEventToDOM(ev, forceScroll = false) {
  const html = eventHTML(ev);
  if (!html) return;
  const el = $("timeline");
  const empty = el.querySelector(".timeline-empty");
  if (empty) empty.remove();
  const wasNear = nearBottom();
  const wrap = document.createElement("div");
  wrap.innerHTML = html;
  while (wrap.firstChild) el.appendChild(wrap.firstChild);
  if (wasNear || forceScroll) scrollTimeline(false);
}

function renderTimeline() {
  const el = $("timeline");
  el.innerHTML = "";
  if (!state.events.length) {
    el.innerHTML = `<div class="timeline-empty"><div class="glyph">✦</div>No activity yet.<br>Start a task on the left and watch every thought, action, safety check and result stream here in real time.</div>`;
    return;
  }
  for (const ev of state.events) {
    const html = eventHTML(ev);
    if (!html) continue;
    const wrap = document.createElement("div");
    wrap.innerHTML = html;
    while (wrap.firstChild) el.appendChild(wrap.firstChild);
  }
}

function scrollTimeline(instant) {
  const el = $("timeline");
  if (instant) { el.scrollTop = el.scrollHeight; }
  else el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
}

// ─────────────────────────────────────────────────────── Status & sidebar
function renderStatus() {
  const st = state.status || {};
  const s = st.state || "idle";
  const dot = $("state-dot");
  dot.className = "dot " + s;
  $("state-label").textContent = stateLabels[s] || s;
  const mode = state.runtime.mode || st.runtime || "virtual";
  const mb = $("mode-badge");
  const screenName = mode === "virtual" ? "Virtual desktop" : mode === "browser" ? "Isolated browser" : "Live desktop";
  mb.textContent = state.settings?.vision_only ? screenName + " · Vision only" : screenName;
  mb.className = "badge" + (mode === "virtual" ? " sim" : "");
  const settings = state.settings;
  if (settings) {
    const pd = (settings.provider_defaults || {})[settings.provider] || {};
    $("provider-label").textContent = (pd.label || settings.provider) + (settings.codex_fast ? " · Fast requested" : "");
    $("model-label").textContent = st.model || settings.effective_model || settings.model || "—";
    const codex = settings.provider === "codex";
    if (codex && state.voice.listening) stopVoice();
    $("task-mic").disabled = $("voice-toggle-btn").disabled = codex;
    const pol = settings.policy || "balanced";
    $("policy-desc").textContent = POLICIES[pol] || "";
    document.querySelectorAll("#policy-seg button").forEach((b) => b.classList.toggle("active", b.dataset.policy === pol));
  }
  const active = !!st.active;
  const paused = s === "paused" && active;
  const resumeBtn = $("resume-btn");
  if (resumeBtn) resumeBtn.classList.toggle("hidden", !paused);
  const runBtn = $("run-btn");
  runBtn.innerHTML = active ? `Guide <span class="arrow">▸</span>` : `Run <span class="arrow">▸</span>`;
  $("task-input").placeholder = paused
    ? "Paused (you own mouse) — click Resume or send new guidance…"
    : (active ? "Send guidance to the running agent…" : "Tell OpenSkydive what to do…");
  $("composer-hint").textContent = paused
    ? "Mouse owned by you · click Resume ▶, send guidance, or Esc Esc to stop"
    : (active ? "Mid-task guidance · Esc Esc to stop" : "Enter to run · Shift+Enter newline");
  const guide = $("guide-input");
  const guideSend = $("guide-send");
  guide.disabled = !active;
  guideSend.disabled = !active;
  guide.placeholder = active
    ? (s === "waiting_user" ? "Reply to the agent's question…" : "Guide the agent mid-task…")
    : "Start a task to send guidance…";
  const task = st.task || "";
  $("current-task").textContent = active && task ? `▸ ${task}` : "No active task — pick a suggestion or describe what you want.";
  $("timeline-sub").textContent = state.viewingHistory ? "Replay · historical session" : "Realtime action audit trail";
}

function renderUsage() {
  const u = state.usage || {};
  const total = (u.input_tokens || 0) + (u.output_tokens || 0);
  $("usage-label").textContent = `${total.toLocaleString()} tokens`;
  const fill = $("usage-fill");
  const budget = u.budget_tokens || 0;
  if (budget > 0) {
    const pct = Math.min(100, (100 * total) / budget);
    fill.style.width = pct + "%";
    fill.classList.toggle("warn", pct >= 70);
    $("usage-sub").textContent = `Budget ${budget.toLocaleString()} tokens · ${pct.toFixed(0)}% used`;
  } else {
    fill.style.width = total > 0 ? "8%" : "0%";
    fill.classList.remove("warn");
    const tot = (state.usageTotal.input_tokens || 0) + (state.usageTotal.output_tokens || 0);
    $("usage-sub").textContent = `All-time ${tot.toLocaleString()} tokens · no screen or audio stored`;
  }
}

function renderSessions() {
  const list = $("sessions-list");
  const sessions = state.sessions || [];
  $("session-count").textContent = String(sessions.length);
  if (!sessions.length) {
    list.innerHTML = `<div class="empty-note">No sessions yet. Your tasks and audit trails will appear here.</div>`;
    return;
  }
  list.innerHTML = sessions.map((s) => {
    const activeCls = s.id === state.viewingSessionId ? " active" : "";
    const dotCls = ["done", "running", "stopped", "error"].includes(s.status) ? s.status : "";
    return `<button class="session-item${activeCls}" data-session="${esc(s.id)}">
      <span class="session-status-dot ${dotCls}"></span>
      <span class="session-body"><span class="session-task">${esc(trunc(s.task, 70))}</span>
      <span class="session-meta">${esc(s.status)} · ${s.step_count || 0} steps · ${timeAgo(s.started_at)}</span></span>
    </button>`;
  }).join("");
  list.querySelectorAll(".session-item").forEach((btn) => {
    btn.addEventListener("click", () => openSession(btn.dataset.session));
  });
}

function renderQuickTasks() {
  const virtual = (state.runtime.mode || "virtual") === "virtual";
  // The gateway can hide the planner's identity. Use tasks that work
  // both with the scripted demo and with a vision model.
  state.quickTasks = virtual
    ? [
        "Open Notes",
        'Open Notes, then type "Blue river" in the note.',
        "Open Files and select expenses.csv",
        "Open Photos",
      ]
    : state.runtime.mode === "browser" ? [
        "Describe the visible page without clicking",
        "Scroll down",
        "Find and highlight the main heading",
      ]
    : [
        "Summarize what's on my screen",
        "Open Notes and write a short TODO list",
        "Explain the current window and point to its main control",
        "Find the settings and tell me how to change the theme",
      ];
  $("quick-tasks").innerHTML = state.quickTasks.map((t) => `<button class="chip" type="button">${esc(t)}</button>`).join("");
  $("quick-tasks").querySelectorAll(".chip").forEach((chip, i) => {
    chip.addEventListener("click", () => {
      const text = state.quickTasks[i];
      $("task-input").value = text;
      if (!state.status.active && state.connected) submitTask(text);
      else $("task-input").focus();
    });
  });
}

function renderAll() {
  renderStatus();
  renderUsage();
  renderSessions();
  renderQuickTasks();
  renderTimeline();
}

// ─────────────────────────────────────────────────────── Task submission
function submitTask(text) {
  text = (text || "").trim();
  if (!text) return;
  if (!state.connected) { toast("Not connected to the OpenSkydive server.", "err"); return; }
  if (state.status.active) {
    if (send({ type: "message", text })) {
      $("task-input").value = "";
      toast("Guidance sent to the agent", "ok");
    }
    return;
  }
  if (send({ type: "task", text, source: "text" })) {
    $("task-input").value = "";
    setNarration("Starting task…");
  }
}

function sendGuidance(text) {
  text = (text || "").trim();
  if (!text) return false;
  if (!state.status.active) { toast("No active task. Start one first.", "warn"); return false; }
  if (send({ type: "message", text })) { $("guide-input").value = ""; return true; }
  return false;
}

async function openSession(id) {
  try {
    const r = await fetch(`/api/sessions/${encodeURIComponent(id)}`);
    if (!r.ok) throw new Error("Session not found");
    const data = await r.json();
    state.viewingSessionId = id;
    state.viewingHistory = id !== state.liveSessionId;
    state.events = data.events || [];
    renderTimeline();
    renderSessions();
    renderStatus();
    scrollTimeline(true);
  } catch (err) {
    toast(String(err.message || err), "err");
  }
}

async function fetchSessions() {
  try {
    const r = await fetch("/api/sessions?limit=24");
    if (!r.ok) return;
    const data = await r.json();
    state.sessions = data.sessions || [];
    renderSessions();
  } catch { /* ignore */ }
}

async function fetchMemories() {
  try {
    const r = await fetch("/api/memories");
    if (!r.ok) return;
    const data = await r.json();
    state.memories = data.memories || [];
    renderMemories();
  } catch { /* ignore */ }
}

// ─────────────────────────────────────────────────────── Confirm modal
function showConfirm(d) {
  $("confirm-action").textContent = d.describe || (d.action && d.action.type) || "Action";
  $("confirm-reason").textContent = d.reason || "";
  $("confirm-tiers").innerHTML = tiersHTML(d.tiers, "confirm");
  $("confirm-approve").disabled = false;
  $("confirm-deny").disabled = false;
  $("confirm-modal").classList.remove("hidden");
  $("confirm-approve").focus();
}

function hideConfirm() {
  $("confirm-modal").classList.add("hidden");
}

function resolveConfirm(approved) {
  const pending = state.confirm;
  if (!pending) { hideConfirm(); return; }
  const reqId = pending.request_id;
  state.confirm = null;
  hideConfirm();
  send({ type: "confirm", approved: !!approved, request_id: reqId });
}

// ─────────────────────────────────────────────────────── Settings modal
let directChoices = {};
let probeEpoch = 0;

function buildProviderOptions() {
  const sel = $("set-provider");
  if (!sel || !state.settings) return;
  if (state.settings.provider !== "gateway") directChoices = state.settings.provider_defaults || {};
  sel.replaceChildren();
  if (state.settings.provider === "gateway") sel.add(new Option("Restore previous direct settings", ""));
  for (const [id, d] of Object.entries(directChoices)) sel.add(new Option(d.label || id, id));
}

function updateConnection() {
  const gateway = $("set-connection").value === "gateway";
  const provider = $("set-provider").value;
  const codex = provider === "codex";
  const hasModel = !gateway && provider && provider !== "mock";
  const routes = {
    gateway, direct: !gateway, tier: !gateway && !codex, codex: !gateway && codex,
    "model-id": hasModel, model: hasModel && !codex,
  };
  for (const el of document.querySelectorAll("[data-route]")) {
    el.classList.toggle("hidden", !routes[el.dataset.route]);
  }
  const d = directChoices[provider] || {};
  const codexDefault = $("set-codex-fast").checked ? "gpt-6.3-astra" : "optional · Codex default";
  $("set-model").placeholder = codex ? codexDefault : d.model || "model ID";
  $("set-base-url").placeholder = d.base_url || "server URL";
  const base = ($("set-base-url").value.trim() || d.base_url || "").replace(/\/+$/, "");
  $("set-api-key-env").placeholder = base === d.base_url ? d.api_key_env : "optional";
  const s = state.settings;
  const same = s.provider === provider && base === s.effective_base_url;
  const saved = same && s.has_api_key && !$("clear-api-key").checked;
  $("set-api-key").placeholder = saved ? "leave blank to keep" : "optional for local servers";
  const status = $("api-key-status");
  if (!provider) {
    status.textContent = "Save to restore your previous direct settings, or select a new protocol.";
  } else if (provider === "mock") {
    status.textContent = "Virtual demo only. No model or network required.";
  } else if (codex) {
    status.textContent = "Sign in locally with codex login. Tasks and screenshots go to the cloud. " +
      "Codex suggests actions and OpenSkydive applies your safety policy. Text input only. " +
      "Switching clears the previous direct API key.";
  } else if (saved) {
    status.textContent = s.api_key_source.startsWith("env:") ? "Using " + s.api_key_source.slice(4)
      : "An API key is configured for this endpoint.";
  } else {
    status.textContent = "Use a vision model. Changing the protocol or URL clears the old key. " +
      (s.persist_settings ? "Pasted keys are stored locally in config.json." : "Settings last until this app exits.");
  }
  const keep = s.has_gateway_token && s.gateway_url === $("set-gateway-url").value.trim() && !$("clear-gateway-token").checked;
  $("set-gateway-token").placeholder = keep ? "leave blank to keep" : "optional";
  $("gateway-status").textContent = "Run SGLang, vLLM or a local model behind an OpenSkydive gateway. Use wss:// for remote servers.";
  $("model-list").replaceChildren();
  probeEpoch++;
}

function selectProtocol() {
  const s = state.settings;
  const restore = s.provider === $("set-provider").value;
  $("set-codex-fast").checked = restore && s.codex_fast === true;
  $("set-model").value = restore ? s.model || "" : "";
  $("set-base-url").value = restore ? s.base_url || "" : "";
  $("set-api-key-env").value = restore ? s.api_key_env || "" : "";
  $("set-api-key").value = "";
  $("clear-api-key").checked = false;
  updateConnection();
}

async function testProvider() {
  const button = $("provider-test-btn");
  const status = $("api-key-status");
  const epoch = ++probeEpoch;
  button.disabled = true;
  status.textContent = "Requesting model list…";
  const body = {
    provider: $("set-provider").value,
    base_url: $("set-base-url").value.trim(),
    api_key: $("set-api-key").value.trim(),
    clear_api_key: $("clear-api-key").checked,
  };
  try {
    const response = await fetch("/api/provider/test", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const data = await response.json();
    if (epoch !== probeEpoch) return;
    if (!data.ok) throw new Error(data.error || "Model list unavailable");
    $("model-list").replaceChildren(...data.models.map((id) => new Option(id, id)));
    status.textContent = "Connected in " + data.latency_ms + " ms · " + data.models.length +
      " models listed. Choose a model that accepts screenshots.";
  } catch (err) {
    if (epoch === probeEpoch) status.textContent = err.message + " You can also enter a model ID manually.";
  } finally {
    button.disabled = false;
  }
}

function renderSettingsForm(fill = true) {
  if (!state.settings) return;
  if (!fill) return;
  buildProviderOptions();
  const s = state.settings;
  $("set-gateway-url").value = s.gateway_url || "";
  $("set-gateway-profile").value = s.realtime && s.gateway_profile === "auto" ? "realtime" : (s.gateway_profile || "auto");
  $("set-gateway-token").value = "";
  $("set-connection").value = s.gateway_url ? "gateway" : "direct";
  $("clear-gateway-token").checked = false;
  $("set-provider").value = s.provider === "gateway" ? "" : s.provider;
  selectProtocol();
  $("set-policy").value = s.policy || "balanced";
  $("set-monitor").value = s.monitor || "auto";
  const speeds = ["0", "600", "1800", "5000"];
  $("set-speed").value = speeds.includes(String(s.cursor_speed)) ? String(s.cursor_speed) : "1800";
  $("set-fps").value = s.fps ?? 4;
  $("set-max-steps").value = s.max_steps ?? 40;
  $("set-tier-mode").value = s.tier_mode || "auto";
  $("set-tier-budget").value = s.tier_latency_budget_ms ?? 500;
  $("set-l2-url").value = s.l2_base_url || "";
  $("set-l2-model").value = s.l2_model || "";
  $("set-l2-format").value = s.l2_format || "compact";
  $("set-budget").value = s.budget_tokens ?? 0;
  $("set-instructions").value = s.custom_instructions || "";
  $("set-stream-actions").checked = s.stream_actions !== false;
  $("set-memory").checked = s.memory_enabled !== false;
  $("set-takeover").checked = s.takeover_guard !== false;
  $("set-vision-only").checked = s.vision_only === true;
  $("set-local-fast").checked = s.local_fast_commands !== false;
  $("set-local-fast").disabled = $("set-vision-only").checked;
  $("set-temporal").checked = s.temporal_context === true;

  renderMemories();
}

async function openSettings() {
  if (!state.settings) return;
  if (state.settings.provider === "gateway") {
    try {
      const r = await fetch("/api/providers");
      if (r.ok) directChoices = await r.json();
    } catch { toast("Could not load direct providers", "err"); }
  }
  renderSettingsForm(true);
  state.settingsOpen = true;
  $("settings-modal").classList.remove("hidden");
}

function closeSettings() {
  state.settingsOpen = false;
  probeEpoch++;
  $("set-api-key").value = $("set-gateway-token").value = "";
  $("settings-modal").classList.add("hidden");
}

async function testGateway() {
  const rawUrl = $("set-gateway-url").value.trim();
  const statusEl = $("gateway-status");
  if (!rawUrl) {
    if (statusEl) statusEl.textContent = "Enter a Gateway URL first (e.g. 127.0.0.1:8780).";
    return;
  }
  const btn = $("gateway-test-btn");
  if (btn) btn.disabled = true;
  if (statusEl) statusEl.textContent = "Testing gateway handshake…";
  try {
    const epoch = ++probeEpoch;
    const body = { gateway_url: rawUrl, clear_gateway_token: $("clear-gateway-token").checked };
    const tok = $("set-gateway-token").value.trim();
    if (tok) body.gateway_token = tok;
    const r = await fetch("/api/gateway/test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await r.json();
    if (epoch !== probeEpoch) return;
    if (data.gateway_url) $("set-gateway-url").value = data.gateway_url;
    if (data.ok) {
      const modes = (data.modes || []).join(" / ") || "step";
      if (statusEl) statusEl.textContent = `Connected (${data.latency_ms} ms) · modes: ${modes}`;
      toast("Gateway connected", "ok");
    } else {
      if (statusEl) statusEl.textContent = `Connection failed: ${data.error || "unreachable"}`;
      toast(data.error || "Gateway connection failed", "err");
    }
  } catch (err) {
    if (statusEl) statusEl.textContent = `Test error: ${err.message || err}`;
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function saveSettings() {
  const gateway = $("set-connection").value === "gateway";
  const gwUrl = gateway ? $("set-gateway-url").value.trim() : "";
  if (gateway && !gwUrl) return toast("Enter a gateway URL", "err");
  const patch = {
    gateway_url: gwUrl,
    gateway_profile: $("set-gateway-profile").value || "auto",
    policy: $("set-policy").value,
    monitor: $("set-monitor").value,
    cursor_speed: Number($("set-speed").value),
    fps: Number($("set-fps").value),
    max_steps: Number($("set-max-steps").value),
    tier_mode: $("set-tier-mode").value,
    realtime: gateway && ["realtime", "local-realtime"].includes($("set-gateway-profile").value),
    tier_latency_budget_ms: Number($("set-tier-budget").value),
    l2_base_url: $("set-l2-url").value.trim(),
    l2_model: $("set-l2-model").value.trim(),
    l2_format: $("set-l2-format").value,
    budget_tokens: Number($("set-budget").value),
    custom_instructions: $("set-instructions").value,
    stream_actions: $("set-stream-actions").checked,
    memory_enabled: $("set-memory").checked,
    takeover_guard: $("set-takeover").checked,
    vision_only: $("set-vision-only").checked,
    local_fast_commands: $("set-local-fast").checked,
    temporal_context: $("set-temporal").checked,
  };
  if (!gwUrl && $("set-provider").value) {
    patch.clear_api_key = $("clear-api-key").checked;
    patch.provider = $("set-provider").value;
    if (patch.provider === "codex") patch.codex_fast = $("set-codex-fast").checked;
    patch.model = $("set-model").value.trim();
    patch.base_url = $("set-base-url").value.trim();
    patch.api_key_env = $("set-api-key-env").value.trim();
    const key = $("set-api-key").value.trim();
    if (key) patch.api_key = key;
  } else if (gwUrl) {
    patch.clear_gateway_token = $("clear-gateway-token").checked;
    const gwTok = $("set-gateway-token").value.trim();
    if (gwTok) patch.gateway_token = gwTok;
  }
  const btn = $("settings-save");
  btn.disabled = true;
  try {
    const r = await fetch("/api/settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || "Could not save settings");
    state.settings = data;
    renderStatus();
    closeSettings();
    toast("Settings saved", "ok");
  } catch (err) {
    toast(String(err.message || err), "err");
  } finally {
    btn.disabled = false;
  }
}

async function savePolicy(policy) {
  if (!state.settings || state.settings.policy === policy) return;
  state.settings.policy = policy;
  renderStatus();
  try {
    const r = await fetch("/api/settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ policy }) });
    if (r.ok) state.settings = await r.json();
    renderStatus();
  } catch { /* ignore */ }
}

function renderMemories() {
  const list = $("memory-list");
  if (!list) return;
  const mems = state.memories || [];
  if (!mems.length) {
    list.innerHTML = `<div class="empty-note">Nothing remembered yet. Say “Remember that …” during a task, or add a note below.</div>`;
    return;
  }
  list.innerHTML = mems.map((m) => `<div class="memory-item"><span>${esc(m.text)}</span><button class="icon-btn" data-memory="${m.id}" title="Delete memory" aria-label="Delete memory">✕</button></div>`).join("");
  list.querySelectorAll("button[data-memory]").forEach((b) => b.addEventListener("click", async () => {
    await fetch(`/api/memories/${encodeURIComponent(b.dataset.memory)}`, { method: "DELETE" });
    fetchMemories();
  }));
}

// ─────────────────────────────────────────────────────── Voice input
async function toggleVoice() {
  if (state.voice.listening) stopVoice();
  else await startVoice();
}

async function startVoice() {
  if (state.voice.listening) return;
  if (state.settings?.provider === "codex") return toast("Use text input with Codex CLI.", "warn");
  state.voice.listening = true;
  state.voice.interim = "";
  state.voice.final = "";
  $("listening-pill").classList.remove("hidden");
  $("task-mic").classList.add("listening");
  $("voice-toggle-btn").classList.add("listening");
  send({ type: "voice_state", state: "listening" });
  // 1) Raw PCM16 mic stream (16 kHz mono) for realtime omni models / future ASR.
  try {
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.AudioContext) {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
      if (!state.voice.listening) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      const ctx = new AudioContext({ sampleRate: 16000 });
      const src = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(2048, 1, 1);
      const silent = ctx.createGain();
      silent.gain.value = 0;
      processor.onaudioprocess = (e) => {
        if (!state.voice.listening || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
        const input = e.inputBuffer.getChannelData(0);
        const out = new Int16Array(input.length);
        for (let i = 0; i < input.length; i++) {
          const s = Math.max(-1, Math.min(1, input[i]));
          out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        try { state.ws.send(out.buffer); } catch { /* ignore */ }
      };
      src.connect(processor);
      processor.connect(silent);
      silent.connect(ctx.destination);
      state.voice.streaming = { ctx, stream, src, processor };
    }
  } catch (err) {
    console.warn("mic stream unavailable", err);
  }
  // 2) Browser speech recognition for command transcripts (Chrome/Edge).
  if (!state.voice.listening) return;
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SR) {
    const rec = new SR();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = (state.settings && state.settings.voice_lang) || navigator.language || "en-US";
    rec.onresult = (ev) => {
      if (state.settings?.provider === "codex") return;
      let interim = "", final = "";
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        const r = ev.results[i];
        if (r.isFinal) final += r[0].transcript;
        else interim += r[0].transcript;
      }
      if (interim) { $("voice-interim").textContent = interim; $("voice-interim").classList.remove("hidden"); }
      if (final.trim()) {
        $("voice-interim").classList.add("hidden");
        const text = final.trim();
        $("voice-interim").textContent = "";
        if (!state.status.active) {
          $("task-input").value = text;
          submitTask(text);
        } else {
          send({ type: "message", text });
          toast("Voice guidance sent", "ok");
        }
      }
    };
    rec.onerror = (ev) => {
      if (ev.error === "not-allowed" || ev.error === "service-not-allowed") {
        toast("Microphone blocked by the browser — allow mic access or keep typing.", "warn");
        stopVoice();
      }
    };
    rec.onend = () => {
      if (state.voice.listening) {
        try { rec.start(); } catch { /* ignore */ }
      }
    };
    state.voice.recognition = rec;
    try { rec.start(); } catch { /* ignore */ }
  } else {
    toast("Speech recognition isn't available in this browser — mic streaming is on, type your command.", "warn");
  }
}

function stopVoice() {
  state.voice.listening = false;
  $("listening-pill").classList.add("hidden");
  $("task-mic").classList.remove("listening");
  $("voice-toggle-btn").classList.remove("listening");
  $("voice-interim").classList.add("hidden");
  $("voice-interim").textContent = "";
  const rec = state.voice.recognition;
  state.voice.recognition = null;
  if (rec) { try { rec.onend = null; rec.stop(); } catch { /* ignore */ } }
  const st = state.voice.streaming;
  state.voice.streaming = null;
  if (st) {
    try { st.processor.disconnect(); st.src.disconnect(); st.ctx.close(); } catch { /* ignore */ }
    try { st.stream.getTracks().forEach((t) => t.stop()); } catch { /* ignore */ }
  }
  send({ type: "voice_state", state: "stopped" });
}

// ─────────────────────────────────────────────────────── Overlay canvas
const canvas = $("overlay-canvas");
const cctx = canvas.getContext("2d");
let canvasDpr = 1;

function imageRect() {
  const vp = $("viewport").getBoundingClientRect();
  const cw = vp.width, ch = vp.height;
  const fw = state.frame.w || 1280, fh = state.frame.h || 800;
  const scale = Math.min(cw / fw, ch / fh);
  const w = fw * scale, h = fh * scale;
  return { x: (cw - w) / 2, y: (ch - h) / 2, w, h, scale, cw, ch };
}

function overlayLoop(now) {
  const vp = $("viewport").getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(vp.width * dpr) || canvas.height !== Math.round(vp.height * dpr)) {
    canvas.width = Math.max(1, Math.round(vp.width * dpr));
    canvas.height = Math.max(1, Math.round(vp.height * dpr));
  }
  canvasDpr = dpr;
  cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  cctx.clearRect(0, 0, vp.width, vp.height);
  const r = imageRect();
  const toX = (x) => r.x + x * r.scale;
  const toY = (y) => r.y + y * r.scale;
  const nowSec = Date.now() / 1000;

  // Agent cursor
  if (state.cursor) {
    const age = (performance.now() - state.cursor.t0) / 1000;
    if (age > 2.2) state.cursor = null;
    else {
      const a = age < 1.5 ? 1 : Math.max(0, 1 - (age - 1.5) / 0.7);
      const cx = toX(state.cursor.x), cy = toY(state.cursor.y);
      const pulse = 1 + 0.15 * Math.sin(age * 6);
      cctx.save();
      cctx.globalAlpha = a;
      cctx.strokeStyle = "#38bdf8";
      cctx.lineWidth = 2;
      cctx.beginPath(); cctx.arc(cx, cy, 13 * pulse, 0, Math.PI * 2); cctx.stroke();
      cctx.fillStyle = "rgba(56,189,248,0.85)";
      cctx.beginPath(); cctx.arc(cx, cy, 3, 0, Math.PI * 2); cctx.fill();
      cctx.restore();
    }
  }

  // Click ripples
  state.ripples = state.ripples.filter((rp) => performance.now() - rp.t0 < rp.dur);
  for (const rp of state.ripples) {
    const t = (performance.now() - rp.t0) / rp.dur;
    const cx = toX(rp.x), cy = toY(rp.y);
    cctx.save();
    cctx.globalAlpha = 1 - t;
    cctx.strokeStyle = "#2dd4bf";
    cctx.lineWidth = 2.5;
    cctx.beginPath(); cctx.arc(cx, cy, 6 + 26 * t, 0, Math.PI * 2); cctx.stroke();
    cctx.restore();
  }

  // Annotations
  state.annotations = state.annotations.filter((a) => (a.expires_at || 0) > nowSec);
  for (const a of state.annotations) {
    const ttl = (a.ttl_ms || 4000) / 1000;
    const remain = (a.expires_at || nowSec) - nowSec;
    const alpha = Math.min(1, remain / 0.5) * Math.min(1, (performance.now() - (a._born || 0)) / 160);
    const age = (performance.now() - (a._born || 0)) / 1000;
    const pop = Math.min(1, age / 0.18);
    const ease = 1 - Math.pow(1 - pop, 3);
    const amber = "#fbbf24";
    const halo = "rgba(2,6,23,0.92)";
    const x = a.x != null ? toX(a.x) : 0, y = a.y != null ? toY(a.y) : 0;
    cctx.save();
    cctx.globalAlpha = Math.max(0, alpha);
    cctx.lineCap = "round";
    cctx.lineJoin = "round";
    const shape = a.shape || "circle";
    if (shape === "circle") {
      let rad = 68;
      if (a.to_x != null && a.to_y != null) rad = Math.max(24, Math.hypot(a.to_x - a.x, a.to_y - a.y));
      const R = rad * r.scale * ease * (1 + 0.04 * Math.sin(age * 5));
      cctx.strokeStyle = halo; cctx.lineWidth = 8; cctx.beginPath(); cctx.arc(x, y, R, 0, Math.PI * 2); cctx.stroke();
      cctx.strokeStyle = amber; cctx.lineWidth = 4; cctx.beginPath(); cctx.arc(x, y, R, 0, Math.PI * 2); cctx.stroke();
    } else if (shape === "rect" || shape === "highlight") {
      const x2 = a.to_x != null ? toX(a.to_x) : x + 160 * r.scale;
      const y2 = a.to_y != null ? toY(a.to_y) : y + 80 * r.scale;
      const bx = Math.min(x, x2), by = Math.min(y, y2), bw = Math.abs(x2 - x), bh = Math.abs(y2 - y);
      if (shape === "highlight") {
        cctx.fillStyle = "rgba(251,191,36,0.22)";
        cctx.strokeStyle = amber; cctx.lineWidth = 2.5;
        cctx.beginPath(); cctx.roundRect(bx, by, bw, bh, 6); cctx.fill(); cctx.stroke();
      } else {
        cctx.strokeStyle = halo; cctx.lineWidth = 8; cctx.beginPath(); cctx.roundRect(bx, by, bw, bh, 8); cctx.stroke();
        cctx.strokeStyle = amber; cctx.lineWidth = 4; cctx.beginPath(); cctx.roundRect(bx, by, bw, bh, 8); cctx.stroke();
      }
    } else if (shape === "arrow") {
      const ex = a.to_x != null ? toX(a.to_x) : x + 130 * r.scale;
      const ey = a.to_y != null ? toY(a.to_y) : y + 60 * r.scale;
      cctx.strokeStyle = halo; cctx.lineWidth = 9; cctx.beginPath(); cctx.moveTo(x, y); cctx.lineTo(ex, ey); cctx.stroke();
      cctx.strokeStyle = amber; cctx.lineWidth = 4; cctx.beginPath(); cctx.moveTo(x, y); cctx.lineTo(ex, ey); cctx.stroke();
      const ang = Math.atan2(ey - y, ex - x);
      for (const delta of [2.6, -2.6]) {
        cctx.beginPath();
        cctx.moveTo(ex, ey);
        cctx.lineTo(ex + 22 * Math.cos(ang + delta), ey + 22 * Math.sin(ang + delta));
        cctx.strokeStyle = amber; cctx.lineWidth = 4; cctx.stroke();
      }
    }
    if (a.text) {
      const fs = Math.max(12, Math.round(14 * Math.min(1.25, r.scale * 1.1 + 0.4)));
      cctx.font = `700 ${fs}px "Inter", "Segoe UI", system-ui, sans-serif`;
      const tw = cctx.measureText(a.text).width;
      const lx = shape === "circle" ? x - tw / 2 : x;
      const ly = shape === "circle" ? y - (a.to_x != null && a.to_y != null ? Math.max(24, Math.hypot(a.to_x - a.x, a.to_y - a.y)) * r.scale : 68 * r.scale) - 36 : y - 34;
      const padX = 9, boxH = fs + 14;
      cctx.fillStyle = "rgba(2,6,23,0.9)";
      cctx.strokeStyle = "rgba(251,191,36,0.75)";
      cctx.lineWidth = 1.2;
      cctx.beginPath(); cctx.roundRect(lx - padX, ly - boxH / 2, tw + padX * 2, boxH, 8); cctx.fill(); cctx.stroke();
      cctx.fillStyle = amber;
      cctx.textBaseline = "middle";
      cctx.fillText(a.text, lx, ly + 1);
    }
    cctx.restore();
  }
  requestAnimationFrame(overlayLoop);
}

// ─────────────────────────────────────────────────────── Narration & toasts
function setNarration(text) {
  if (!text) return;
  const seq = ++state.narrationSeq;
  $("narration-text").textContent = trunc(text, 150);
  $("narration").classList.remove("hidden");
  clearTimeout(setNarration._t);
  setNarration._t = setTimeout(() => {
    if (state.narrationSeq === seq) $("narration").classList.add("hidden");
  }, 6000);
}

function toast(msg, kind = "") {
  const el = document.createElement("div");
  el.className = "toast " + kind;
  el.textContent = msg;
  $("toasts").appendChild(el);
  setTimeout(() => { el.style.opacity = "0"; el.style.transition = "opacity .3s"; setTimeout(() => el.remove(), 320); }, 3600);
}

function triggerStop(reason = "user") {
  if (!state.status.active) { toast("No active task.", "warn"); return; }
  if (send({ type: "stop", reason })) {
    hideConfirm();
    state.confirm = null;
    toast("Stopping…", "warn");
  }
}

// ─────────────────────────────────────────────────────── Event bindings
function bindEvents() {
  $("run-btn").addEventListener("click", () => submitTask($("task-input").value));
  $("task-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      submitTask($("task-input").value);
    }
  });
  $("task-mic").addEventListener("click", toggleVoice);
  $("voice-toggle-btn").addEventListener("click", toggleVoice);
  $("stop-listening-btn").addEventListener("click", stopVoice);

  $("guide-send").addEventListener("click", () => sendGuidance($("guide-input").value));
  $("guide-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); sendGuidance($("guide-input").value); }
  });

  document.querySelectorAll("#policy-seg button").forEach((b) => b.addEventListener("click", () => savePolicy(b.dataset.policy)));

  const resumeBtn = $("resume-btn");
  if (resumeBtn) {
    resumeBtn.addEventListener("click", () => {
      if (send({ type: "resume" })) toast("Resuming agent control…");
    });
  }

  $("clear-annotations-btn").addEventListener("click", () => {
    state.annotations = [];
    send({ type: "clear_annotations" });
  });

  $("scroll-bottom-btn").addEventListener("click", () => scrollTimeline(false));

  // Settings modal
  $("settings-btn").addEventListener("click", openSettings);
  $("settings-close").addEventListener("click", closeSettings);
  $("settings-cancel").addEventListener("click", closeSettings);
  $("settings-save").addEventListener("click", saveSettings);
  if ($("gateway-test-btn")) $("gateway-test-btn").addEventListener("click", testGateway);
  $("set-vision-only").addEventListener("change", () => {
    $("set-local-fast").disabled = $("set-vision-only").checked;
  });
  $("set-connection").addEventListener("change", updateConnection);
  $("set-codex-fast").addEventListener("change", updateConnection);
  $("set-provider").addEventListener("change", selectProtocol);
  $("provider-test-btn").addEventListener("click", testProvider);
  $("set-base-url").addEventListener("input", () => {
    $("set-api-key").value = $("set-api-key-env").value = "";
    updateConnection();
  });
  $("set-gateway-url").addEventListener("input", () => {
    $("set-gateway-token").value = "";
    updateConnection();
  });
  $("set-gateway-profile").addEventListener("change", () => {
    $("set-temporal").checked = ["realtime", "local-realtime"].includes($("set-gateway-profile").value);
  });
  for (const key of ["api-key", "gateway-token"]) {
    $("clear-" + key).addEventListener("change", () => {
      $("set-" + key).value = "";
      updateConnection();
    });
    $("set-" + key).addEventListener("input", () => {
      $("clear-" + key).checked = false;
      updateConnection();
    });
  }
  $("settings-modal").addEventListener("mousedown", (e) => { if (e.target === $("settings-modal")) closeSettings(); });

  // Memory
  $("memory-add-btn").addEventListener("click", async () => {
    const text = $("memory-input").value.trim();
    if (!text) return;
    await fetch("/api/memories", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    $("memory-input").value = "";
    fetchMemories();
  });
  $("memory-input").addEventListener("keydown", (e) => { if (e.key === "Enter") $("memory-add-btn").click(); });
  $("memory-clear-btn").addEventListener("click", async () => {
    await fetch("/api/memories", { method: "DELETE" });
    fetchMemories();
    toast("Memory reset", "ok");
  });

  // Confirm modal
  $("confirm-approve").addEventListener("click", () => resolveConfirm(true));
  $("confirm-deny").addEventListener("click", () => resolveConfirm(false));
  $("confirm-close").addEventListener("click", () => resolveConfirm(false));
  $("confirm-modal").addEventListener("mousedown", (e) => { if (e.target === $("confirm-modal")) resolveConfirm(false); });

  // Global keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (state.settingsOpen) { e.preventDefault(); closeSettings(); return; }
      const now = performance.now();
      if (now - state.lastEsc <= 1000) {
        state.lastEsc = 0;
        if (state.confirm) resolveConfirm(false);
        triggerStop("esc_twice");
      } else {
        state.lastEsc = now;
      }
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "d") {
      e.preventDefault();
      toggleVoice();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.code === "Space") {
      e.preventDefault();
      $("task-input").focus();
    }
  });

  window.addEventListener("resize", () => { /* overlay loop adjusts canvas automatically */ });
}

// ─────────────────────────────────────────────────────── Boot
bindEvents();
connect();
requestAnimationFrame(overlayLoop);
