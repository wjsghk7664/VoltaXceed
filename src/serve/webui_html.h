#pragma once
// Zero-CDN, self-contained Dark-Mode Bilingual (Korean / English) WebUI for VoltaXceed (`vx serve`).
// Served on `GET /` (when `Accept` includes `text/html`) and unconditionally on `GET /ui` / `GET /index.html`.
// Split into <8 KB chunks to stay safely below MSVC C2026 string literal limits.

#include <string>

namespace vx::serve {

inline const std::string& webui_playground_html() {
  static const std::string kHtml = []() {
    std::string h;
    h.reserve(24576);
    h += R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VoltaXceed WebUI</title>
<style>
:root{--bg:#0b0f17;--panel:#121826;--panel2:#182132;--border:#253147;--fg:#e6edf7;--muted:#93a4bd;--accent:#4f8cff;--accent2:#22c55e;--warn:#f59e0b;--danger:#ef4444;--user:#1e3a5f;--bot:#151d2e;--code:#0a0e17}
*{box-sizing:border-box}
html,body{height:100%;margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans KR",Roboto,sans-serif}
.app{display:flex;height:100vh;overflow:hidden}
.side{width:300px;min-width:250px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;padding:14px;gap:12px;overflow-y:auto}
.brand{display:flex;align-items:center;justify-content:space-between;gap:8px;padding-bottom:10px;border-bottom:1px solid var(--border)}
.brand h1{margin:0;font-size:15px;font-weight:700;letter-spacing:.2px;color:#fff}
.badge{font-size:11px;padding:2px 7px;border-radius:999px;background:rgba(79,140,255,.15);color:var(--accent);border:1px solid rgba(79,140,255,.35)}
.badge.ok{background:rgba(34,197,94,.14);color:var(--accent2);border-color:rgba(34,197,94,.35)}
.badge.warn{background:rgba(245,158,11,.14);color:var(--warn);border-color:rgba(245,158,11,.35)}
.grp{display:flex;flex-direction:column;gap:5px}
.grp label{font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.4px}
select,input,textarea{background:var(--panel2);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:7px 9px;font:inherit;outline:none}
select:focus,input:focus,textarea:focus{border-color:var(--accent)}
.row{display:flex;gap:8px;align-items:center}
.row>*{flex:1}
button{background:var(--panel2);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:7px 11px;font:13px/1.2 inherit;font-weight:600;cursor:pointer;transition:.12s}
button:hover{border-color:var(--accent);color:#fff}
button.pri{background:var(--accent);border-color:var(--accent);color:#fff}
button.pri:hover{filter:brightness(1.08)}
button.dan{background:rgba(239,68,68,.14);border-color:rgba(239,68,68,.4);color:#fca5a5}
button:disabled{opacity:.45;cursor:not-allowed}
.main{flex:1;display:flex;flex-direction:column;min-width:0}
.top{display:flex;align-items:center;justify-content:space-between;padding:10px 16px;border-bottom:1px solid var(--border);background:var(--panel);gap:10px;flex-wrap:wrap}
.stat{font-size:12px;color:var(--muted);display:flex;gap:12px;flex-wrap:wrap}
.stat b{color:var(--fg)}
.chat{flex:1;overflow-y:auto;padding:18px 20px;display:flex;flex-direction:column;gap:14px}
.msg{max-width:860px;padding:12px 15px;border-radius:12px;border:1px solid var(--border);white-space:pre-wrap;word-break:break-word}
.msg.user{align-self:flex-end;background:var(--user);border-color:#2b4f7d}
.msg.assistant{align-self:flex-start;background:var(--bot);width:100%}
.msg .role{font-size:11px;font-weight:700;color:var(--muted);margin-bottom:4px;text-transform:uppercase}
details.think{background:rgba(79,140,255,.07);border:1px solid rgba(79,140,255,.22);border-radius:8px;padding:6px 10px;margin-bottom:8px;font-size:12.5px;color:#b8c7df}
details.think summary{cursor:pointer;font-weight:600;color:var(--accent);user-select:none}
.msg pre{background:var(--code);border:1px solid var(--border);border-radius:8px;padding:10px;overflow-x:auto;font:12.5px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace}
.msg code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;background:rgba(255,255,255,.06);padding:1px 4px;border-radius:4px}
.msg pre code{background:none;padding:0}
.comp{padding:12px 16px;border-top:1px solid var(--border);background:var(--panel);display:flex;flex-direction:column;gap:8px}
.comp-row{display:flex;gap:8px;align-items:flex-end}
.comp textarea{flex:1;min-height:46px;max-height:180px;resize:vertical}
.hint{font-size:11px;color:var(--muted);display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
@media(max-width:780px){.app{flex-direction:column}.side{width:100%;max-height:40vh;border-right:none;border-bottom:1px solid var(--border)}}
</style>
</head>
<body>
<div class="app">
  <aside class="side">
    <div class="brand">
      <h1>VoltaXceed WebUI</h1>
      <button id="langBtn" style="padding:4px 8px;font-size:11px">KO / EN</button>
    </div>
    <div class="row">
      <span id="healthBadge" class="badge warn">Checking...</span>
      <span id="protoBadge" class="badge">v0.4.5</span>
    </div>
    <div class="grp">
      <label data-i18n="model">Model</label>
      <select id="modelSel"></select>
      <div class="row">
        <button id="loadBtn" data-i18n="load">Load</button>
        <button id="unloadBtn" class="dan" data-i18n="unload">Unload</button>
        <button id="refreshBtn" data-i18n="refresh">Refresh</button>
      </div>
    </div>
    <div class="grp">
      <label data-i18n="apiKey">API Key (Optional)</label>
      <input id="apiKey" type="password" placeholder="Bearer / x-api-key">
    </div>
    <div class="grp">
      <label data-i18n="sysPrompt">System Prompt</label>
      <textarea id="sysPrompt" rows="3" placeholder="You are a helpful assistant."></textarea>
    </div>
    <div class="row">
      <div class="grp"><label>Temp</label><input id="temp" type="number" step="0.05" min="0" max="2" value="0.7"></div>
      <div class="grp"><label>Max Tokens</label><input id="maxTok" type="number" step="64" min="16" max="32768" value="2048"></div>
    </div>
    <div class="row">
      <div class="grp"><label>Top P</label><input id="topP" type="number" step="0.05" min="0.05" max="1" value="0.95"></div>
      <div class="grp"><label data-i18n="thinking">Thinking</label>
        <select id="thinkMode">
          <option value="auto">Auto</option>
          <option value="on">On</option>
          <option value="off">Off</option>
        </select>
      </div>
    </div>
    <div class="row">
      <button id="clearBtn" data-i18n="clear">New Chat</button>
      <button id="exportBtn" data-i18n="export">Export JSON</button>
    </div>
  </aside>
  <main class="main">
    <div class="top">
      <div class="stat">
        <span><b id="activeModel">-</b></span>
        <span>CTX: <b id="ctxInfo">-</b></span>
        <span>Speed: <b id="tpsInfo">0.0 tok/s</b></span>
        <span>Tokens: <b id="tokInfo">0</b></span>
      </div>
    </div>
    <div id="chat" class="chat"></div>
    <div class="comp">
      <div class="comp-row">
        <textarea id="prompt" placeholder="Type a message... (Enter to send, Shift+Enter for newline)"></textarea>
        <button id="sendBtn" class="pri" data-i18n="send">Send</button>
        <button id="stopBtn" class="dan" style="display:none" data-i18n="stop">Stop</button>
      </div>
      <div class="hint">
        <span data-i18n="endpoints">OpenAI /v1/chat/completions &amp; /v1/responses · Anthropic /v1/messages · Ollama /api/chat &amp; /api/embed</span>
        <span id="statusMsg">Ready</span>
      </div>
    </div>
  </main>
</div>
)HTML";

    h += R"HTML(<script>
const I18N = {
  en: {
    model: "Model", load: "Load", unload: "Unload", refresh: "Refresh",
    apiKey: "API Key (Optional)", sysPrompt: "System Prompt", thinking: "Thinking",
    clear: "New Chat", export: "Export JSON", send: "Send", stop: "Stop",
    endpoints: "OpenAI /v1/chat/completions & /v1/responses · Anthropic /v1/messages · Ollama /api/chat & /api/embed",
    placeholder: "Type a message... (Enter to send, Shift+Enter for newline)",
    ready: "Ready", loading: "Loading model...", streaming: "Streaming...",
    thinkingHdr: "Thinking Process", noModels: "(no model loaded)"
  },
  ko: {
    model: "모델", load: "로드", unload: "언로드", refresh: "새로고침",
    apiKey: "API 키 (선택)", sysPrompt: "시스템 프롬프트", thinking: "추론 모드",
    clear: "새 대화", export: "JSON 내보내기", send: "전송", stop: "중지",
    endpoints: "OpenAI /v1/chat/completions & /v1/responses · Anthropic /v1/messages · Ollama /api/chat & /api/embed",
    placeholder: "메시지를 입력하세요... (Enter 전송, Shift+Enter 줄바꿈)",
    ready: "준비됨", loading: "모델 로딩 중...", streaming: "생성 중...",
    thinkingHdr: "사고 과정", noModels: "(로드된 모델 없음)"
  }
};
let lang = (navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en";
let historyMsgs = [];
let abortCtrl = null;
const $ = id => document.getElementById(id);

function applyI18n() {
  const t = I18N[lang];
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-i18n]").forEach(el => {
    const k = el.getAttribute("data-i18n");
    if (t[k]) el.textContent = t[k];
  });
  $("prompt").placeholder = t.placeholder;
  $("langBtn").textContent = lang === "ko" ? "EN" : "한국어";
}
$("langBtn").onclick = () => { lang = lang === "ko" ? "en" : "ko"; applyI18n(); };

function headers(json = true) {
  const h = {};
  if (json) h["Content-Type"] = "application/json";
  const k = $("apiKey").value.trim();
  if (k) h["Authorization"] = "Bearer " + k;
  return h;
}

function escapeHtml(s) {
  return s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
}

function renderMarkdownLite(txt) {
  const parts = txt.split(/```/);
  return parts.map((p, i) => {
    if (i % 2 === 1) {
      const nl = p.indexOf("\n");
      const code = nl >= 0 ? p.slice(nl + 1) : p;
      return "<pre><code>" + escapeHtml(code) + "</code></pre>";
    }
    return escapeHtml(p).replace(/`([^`]+)`/g, "<code>$1</code>");
  }).join("");
}

function addMsgBubble(role, content = "", reasoning = "") {
  const div = document.createElement("div");
  div.className = "msg " + role;
  const rEl = document.createElement("div");
  rEl.className = "role";
  rEl.textContent = role;
  div.appendChild(rEl);
  let thinkBody = null;
  if (role === "assistant") {
    const det = document.createElement("details");
    det.className = "think";
    det.style.display = reasoning ? "block" : "none";
    const sum = document.createElement("summary");
    sum.textContent = I18N[lang].thinkingHdr;
    thinkBody = document.createElement("div");
    thinkBody.textContent = reasoning;
    det.appendChild(sum);
    det.appendChild(thinkBody);
    div.appendChild(det);
  }
  const body = document.createElement("div");
  body.className = "body";
  body.innerHTML = renderMarkdownLite(content);
  div.appendChild(body);
  $("chat").appendChild(div);
  $("chat").scrollTop = $("chat").scrollHeight;
  return { div, body, thinkBody };
}

async function pollHealthAndModels() {
  try {
    const hr = await fetch("/health", { headers: headers(false) });
    const hj = await hr.json().catch(() => ({}));
    const b = $("healthBadge");
    if (hr.ok && hj.status === "ok") {
      b.className = "badge ok";
      b.textContent = hj.loaded === false ? "Router Ready" : "Online";
    } else if (hj.status === "loading" || hj.status === "swapping") {
      b.className = "badge warn";
      b.textContent = I18N[lang].loading;
      setTimeout(pollHealthAndModels, 1500);
    } else {
      b.className = "badge warn";
      b.textContent = "HTTP " + hr.status;
    }
  } catch (e) {
    $("healthBadge").className = "badge warn";
    $("healthBadge").textContent = "Offline";
  }
  try {
    const mr = await fetch("/v1/models", { headers: headers(false) });
    if (mr.ok) {
      const mj = await mr.json();
      const list = Array.isArray(mj.data) ? mj.data : [];
      const sel = $("modelSel");
      const prev = sel.value;
      sel.innerHTML = "";
      let activeId = "";
      for (const m of list) {
        const opt = document.createElement("option");
        opt.value = m.id;
        const tag = m.loaded === true ? " [loaded]" : (m.loaded === false ? " [unloaded]" : "");
        opt.textContent = m.id + tag;
        sel.appendChild(opt);
        if (m.loaded === true && !activeId) activeId = m.id;
      }
      if (prev && list.some(x => x.id === prev)) sel.value = prev;
      else if (activeId) sel.value = activeId;
      $("activeModel").textContent = activeId || (list[0] ? list[0].id : I18N[lang].noModels);
    }
  } catch (_) {}
  try {
    const pr = await fetch("/props", { headers: headers(false) });
    if (pr.ok) {
      const pj = await pr.json();
      const ctx = pj?.default_generation_settings?.n_ctx || pj?.max_context;
      if (ctx) $("ctxInfo").textContent = String(ctx);
      if (pj.model_alias) $("activeModel").textContent = pj.model_alias;
    }
  } catch (_) {}
}

$("refreshBtn").onclick = pollHealthAndModels;
$("loadBtn").onclick = async () => {
  const m = $("modelSel").value;
  if (!m) return;
  $("statusMsg").textContent = I18N[lang].loading;
  try {
    const r = await fetch("/v1/models/load", {
      method: "POST", headers: headers(true), body: JSON.stringify({ model: m })
    });
    const j = await r.json().catch(() => ({}));
    $("statusMsg").textContent = r.ok ? ("Loaded " + m) : (j?.error?.message || ("Error " + r.status));
  } catch (e) {
    $("statusMsg").textContent = String(e);
  }
  await pollHealthAndModels();
};
$("unloadBtn").onclick = async () => {
  try {
    const r = await fetch("/v1/models/unload", { method: "POST", headers: headers(true), body: "{}" });
    const j = await r.json().catch(() => ({}));
    $("statusMsg").textContent = r.ok ? "Unloaded" : (j?.error?.message || ("Error " + r.status));
  } catch (e) {
    $("statusMsg").textContent = String(e);
  }
  await pollHealthAndModels();
};
$("clearBtn").onclick = () => { historyMsgs = []; $("chat").innerHTML = ""; $("statusMsg").textContent = I18N[lang].ready; };
$("exportBtn").onclick = () => {
  const blob = new Blob([JSON.stringify(historyMsgs, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "voltaxceed-chat.json";
  a.click();
};

async function sendMessage() {
  const text = $("prompt").value.trim();
  if (!text || abortCtrl) return;
  $("prompt").value = "";
  historyMsgs.push({ role: "user", content: text });
  addMsgBubble("user", text);

  const msgs = [];
  const sys = $("sysPrompt").value.trim();
  if (sys) msgs.push({ role: "system", content: sys });
  for (const m of historyMsgs) msgs.push(m);

  const payload = {
    model: $("modelSel").value || $("activeModel").textContent || "default",
    messages: msgs,
    temperature: parseFloat($("temp").value) || 0.7,
    top_p: parseFloat($("topP").value) || 0.95,
    max_tokens: parseInt($("maxTok").value, 10) || 2048,
    stream: true,
    stream_options: { include_usage: true }
  };
  const tm = $("thinkMode").value;
  if (tm === "on") payload.chat_template_kwargs = { enable_thinking: true };
  else if (tm === "off") payload.chat_template_kwargs = { enable_thinking: false };

  const ui = addMsgBubble("assistant", "", "");
  abortCtrl = new AbortController();
  $("sendBtn").style.display = "none";
  $("stopBtn").style.display = "inline-block";
  $("statusMsg").textContent = I18N[lang].streaming;

  let accText = "", accReason = "", genTok = 0;
  const t0 = performance.now();
  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST", headers: headers(true), body: JSON.stringify(payload), signal: abortCtrl.signal
    });
    if (!resp.ok) {
      const errTxt = await resp.text();
      ui.body.textContent = "Error " + resp.status + ": " + errTxt;
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const frame = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        for (const line of frame.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (!data || data === "[DONE]") continue;
          let obj;
          try { obj = JSON.parse(data); } catch (_) { continue; }
          if (obj.usage && obj.usage.completion_tokens) genTok = obj.usage.completion_tokens;
          const dl = obj.choices && obj.choices[0] && obj.choices[0].delta;
          if (!dl) continue;
          if (dl.reasoning_content) {
            accReason += dl.reasoning_content;
            ui.thinkBody.parentElement.style.display = "block";
            ui.thinkBody.textContent = accReason;
            genTok++;
          }
          if (dl.content) {
            accText += dl.content;
            ui.body.innerHTML = renderMarkdownLite(accText);
            genTok++;
          }
          const dt = Math.max(0.001, (performance.now() - t0) / 1000);
          $("tpsInfo").textContent = (genTok / dt).toFixed(1) + " tok/s";
          $("tokInfo").textContent = String(genTok);
          $("chat").scrollTop = $("chat").scrollHeight;
        }
      }
    }
    if (accText || accReason) historyMsgs.push({ role: "assistant", content: accText });
  } catch (e) {
    if (e.name !== "AbortError") ui.body.textContent += "\n[Error: " + e + "]";
  } finally {
    abortCtrl = null;
    $("sendBtn").style.display = "inline-block";
    $("stopBtn").style.display = "none";
    $("statusMsg").textContent = I18N[lang].ready;
  }
}

$("sendBtn").onclick = sendMessage;
$("stopBtn").onclick = () => { if (abortCtrl) abortCtrl.abort(); };
$("prompt").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendMessage(); }
});
applyI18n();
pollHealthAndModels();
</script>
</body>
</html>
)HTML";
    return h;
  }();
  return kHtml;
}

}  // namespace vx::serve
