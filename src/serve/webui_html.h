#pragma once
// Modern Zero-CDN Bilingual (KO / EN) Browser WebUI for CUDAXceed Unified Server (`vx serve`).
// Served on `GET /` (when `Accept` includes `text/html`) and unconditionally on `GET /ui` / `GET /index.html`.
// Split into <8 KB chunks to stay well under MSVC C2026 (16,380-byte raw string literal limit).
#include <string>
#include <string_view>

namespace vx::serve {

inline const std::string& webui_playground_html() {
  static const std::string html = []() {
    static constexpr std::string_view kPart1 = R"HTML(<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"/>
<title>CUDAXceed WebUI</title>
<style>
:root{
  --bg:#0b0f17;--bg2:#101623;--panel:#131b2b;--panel2:#192338;--border:#24324c;
  --txt:#e6edf7;--muted:#8fa2bf;--acc:#38bdf8;--acc2:#2563eb;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;
  --code-bg:#0a0f19;--user-bg:#172554;--user-bd:#1e3a8a;--shadow:0 6px 24px rgba(0,0,0,.35);
}
[data-theme="light"]{
  --bg:#f4f7fb;--bg2:#eaf0f8;--panel:#ffffff;--panel2:#f1f5f9;--border:#d5dfed;
  --txt:#0f172a;--muted:#52637d;--acc:#0284c7;--acc2:#2563eb;--ok:#16a34a;--warn:#d97706;--err:#dc2626;
  --code-bg:#f8fafc;--user-bg:#dbeafe;--user-bd:#93c5fd;--shadow:0 4px 18px rgba(15,23,42,.08);
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;height:100dvh;background:var(--bg);color:var(--txt);font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans KR",sans-serif;overflow:hidden}
.app{display:flex;height:100dvh;width:100%}
.sidebar{width:260px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;flex-shrink:0;transition:transform .2s ease}
.side-top{padding:12px;border-bottom:1px solid var(--border);display:flex;gap:8px;align-items:center}
.chat-list{flex:1;overflow-y:auto;padding:8px;display:flex;flex-direction:column;gap:4px}
.chat-item{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:8px 10px;border-radius:8px;cursor:pointer;border:1px solid transparent;font-size:13px;color:var(--txt)}
.chat-item:hover{background:var(--panel2)}
.chat-item.active{background:var(--panel2);border-color:var(--acc)}
.chat-title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chat-del{background:none;border:none;color:var(--muted);padding:2px 5px;border-radius:4px;font-size:13px;cursor:pointer}
.chat-del:hover{color:var(--err);background:rgba(239,68,68,.12)}
.side-foot{padding:10px 12px;border-top:1px solid var(--border);display:flex;gap:6px;flex-wrap:wrap}
.main{flex:1;display:flex;flex-direction:column;min-width:0;height:100dvh}
header{padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.hdr-left,.hdr-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.brand{font-weight:700;font-size:15px;letter-spacing:-.2px}
.pill{font-size:11.5px;padding:2px 9px;border-radius:999px;background:var(--panel2);border:1px solid var(--border);color:var(--acc);font-family:ui-monospace,Consolas,monospace;display:inline-flex;align-items:center;gap:5px}
.pill.ok{color:var(--ok)}
.pill.warn{color:var(--warn)}
.pill.err{color:var(--err)}
.dot{width:7px;height:7px;border-radius:50%;background:currentColor;display:inline-block}
.kv-bar{width:64px;height:6px;background:var(--bg);border-radius:999px;overflow:hidden;border:1px solid var(--border);display:inline-block;vertical-align:middle}
.kv-fill{height:100%;background:var(--acc);width:0%;transition:width .3s}
button{background:var(--acc2);color:#fff;border:none;border-radius:8px;padding:7px 12px;font-weight:600;cursor:pointer;font-size:12.5px;display:inline-flex;align-items:center;gap:5px}
button:hover{filter:brightness(1.08)}
button:disabled{opacity:.5;cursor:not-allowed}
button.sec{background:var(--panel2);color:var(--txt);border:1px solid var(--border)}
button.danger{background:var(--err);color:#fff}
button.icon-btn{padding:6px 9px;background:var(--panel2);color:var(--txt);border:1px solid var(--border)}
select,input[type=number],input[type=password],input[type=text]{background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:7px;padding:5px 8px;font-size:12.5px}
.body-wrap{flex:1;display:flex;min-height:0;position:relative}
#chat{flex:1;overflow-y:auto;padding:18px 20px;display:flex;flex-direction:column;gap:14px;max-width:960px;width:100%;margin:0 auto}
.empty{margin:auto;text-align:center;color:var(--muted);max-width:520px;padding:24px}
.empty h2{margin:0 0 8px;color:var(--txt);font-size:19px}
.msg{padding:13px 16px;border-radius:12px;border:1px solid var(--border);background:var(--panel);word-break:break-word;box-shadow:var(--shadow)}
.msg.user{align-self:flex-end;background:var(--user-bg);border-color:var(--user-bd);max-width:86%}
.msg.assistant{align-self:flex-start;width:100%}
.msg-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;font-size:11.5px;color:var(--muted)}
.msg-actions{display:flex;gap:4px;opacity:.75}
.msg:hover .msg-actions{opacity:1}
.msg-act{background:none;border:1px solid var(--border);color:var(--muted);padding:2px 7px;border-radius:5px;font-size:11px;cursor:pointer}
.msg-act:hover{color:var(--txt);border-color:var(--acc)}
.md p{margin:0 0 8px}.md p:last-child{margin-bottom:0}
.md h1,.md h2,.md h3{margin:10px 0 6px;line-height:1.3}.md h1{font-size:18px}.md h2{font-size:16px}.md h3{font-size:14.5px}
.md ul,.md ol{margin:4px 0 8px;padding-left:22px}
.md blockquote{margin:6px 0;padding:4px 12px;border-left:3px solid var(--acc);color:var(--muted);background:var(--bg2);border-radius:0 6px 6px 0}
.md code{background:var(--code-bg);border:1px solid var(--border);padding:1px 5px;border-radius:4px;font-family:ui-monospace,Consolas,monospace;font-size:12.5px}
.code-wrap{margin:8px 0;border:1px solid var(--border);border-radius:8px;overflow:hidden;background:var(--code-bg)}
.code-bar{display:flex;justify-content:space-between;align-items:center;padding:5px 10px;background:var(--panel2);border-bottom:1px solid var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace}
.code-wrap pre{margin:0;padding:10px 12px;overflow-x:auto;font:12.5px/1.5 ui-monospace,Consolas,monospace}
.code-wrap pre code{background:none;border:none;padding:0}
.md table{border-collapse:collapse;width:100%;margin:8px 0;font-size:12.5px}
.md th,.md td{border:1px solid var(--border);padding:5px 8px;text-align:left}
.md th{background:var(--panel2)}
details.think{margin-bottom:10px;border:1px solid var(--border);border-radius:8px;background:var(--bg2);padding:6px 10px}
details.think summary{cursor:pointer;font-size:12px;color:var(--muted);font-weight:600;user-select:none}
.think-body{margin-top:6px;font-size:12.5px;color:var(--muted);white-space:pre-wrap;border-top:1px dashed var(--border);padding-top:6px}
.toolcall{font-size:12px;color:var(--acc);background:var(--code-bg);border:1px solid var(--border);border-radius:7px;padding:8px 10px;margin-top:8px;font-family:ui-monospace,Consolas,monospace;white-space:pre-wrap}
.meta{margin-top:9px;padding-top:7px;border-top:1px dashed var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace;display:flex;gap:12px;flex-wrap:wrap}
.meta .hit{color:var(--ok);font-weight:600}
.img-strip{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:6px}
.img-thumb{position:relative;border:1px solid var(--border);border-radius:8px;overflow:hidden;width:64px;height:64px;background:var(--bg2)}
.img-thumb img{width:100%;height:100%;object-fit:cover;display:block}
.img-thumb button{position:absolute;top:2px;right:2px;padding:0 5px;font-size:11px;border-radius:999px;background:rgba(0,0,0,.75);color:#fff}
.img-thumb.img-err{border-color:#ef4444;background:rgba(239,68,68,.15);display:flex;align-items:center;justify-content:center;text-align:center}
.img-thumb.img-loading{border-style:dashed;display:flex;align-items:center;justify-content:center;text-align:center}
.img-status{font-size:10px;line-height:1.2;padding:4px;color:var(--txt)}
.msg-imgs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px}
.msg-imgs img{max-height:160px;max-width:240px;border-radius:8px;border:1px solid var(--border)}
.settings{width:300px;background:var(--panel);border-left:1px solid var(--border);padding:14px;overflow-y:auto;display:none;flex-direction:column;gap:11px;flex-shrink:0}
.settings.open{display:flex}
.field{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--muted)}
.field label{display:flex;justify-content:space-between;align-items:center}
.field textarea{background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:7px;padding:7px 9px;font:12px/1.45 ui-monospace,Consolas,monospace;min-height:66px;resize:vertical}
.field-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
footer{background:var(--panel);border-top:1px solid var(--border);padding:10px 16px}
.composer{max-width:960px;margin:0 auto;display:flex;flex-direction:column;gap:7px}
.comp-row{display:flex;gap:8px;align-items:flex-end}
#promptBox{flex:1;background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:10px;padding:10px 12px;font:inherit;resize:none;min-height:46px;max-height:200px}
#promptBox.dragover{border-color:var(--acc);box-shadow:0 0 0 2px rgba(56,189,248,.25)}
.banner{background:rgba(245,158,11,.15);border-bottom:1px solid var(--warn);color:var(--warn);padding:7px 16px;font-size:12.5px;display:none;text-align:center}
.banner.show{display:block}
.banner.err-bar{background:rgba(239,68,68,.14);border-bottom-color:var(--err);color:var(--err);align-items:center;justify-content:center;gap:10px;flex-wrap:wrap}
.banner.err-bar.show{display:flex}
.banner.auth-bar{background:rgba(56,189,248,.14);border-bottom-color:var(--acc);color:var(--txt);align-items:center;justify-content:center;gap:8px;flex-wrap:wrap}
.banner.auth-bar.show{display:flex}
.mobile-only{display:none}
@media(max-width:860px){
  .mobile-only{display:inline-flex}
  .sidebar{position:fixed;left:0;top:0;bottom:0;z-index:30;transform:translateX(-100%);box-shadow:var(--shadow)}
  .sidebar.open{transform:translateX(0)}
  .settings{position:fixed;right:0;top:0;bottom:0;z-index:30;box-shadow:var(--shadow)}
}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar" id="sidebar">
    <div class="side-top">
      <button id="newChatBtn" style="flex:1">+ New Chat</button>
      <button class="icon-btn mobile-only" id="closeSideBtn">&times;</button>
    </div>
    <div class="chat-list" id="chatList"></div>
    <div class="side-foot">
      <button class="sec" id="exportMdBtn" style="flex:1">Export .md</button>
      <button class="sec" id="exportJsonBtn" style="flex:1">Export .json</button>
    </div>
  </aside>
  <div class="main">
    <header>
      <div class="hdr-left">
        <button class="icon-btn mobile-only" id="menuBtn">&#9776;</button>
        <span class="brand">CUDAXceed WebUI</span>
        <select id="modelSelect" title="Model"></select>
        <span class="pill" id="statusPill"><span class="dot"></span><span id="statusTxt">connecting...</span></span>
      </div>
      <div class="hdr-right">
        <span class="pill" id="kvPill" title="KV Pool"><span id="kvTxt">KV --</span> <span class="kv-bar"><span class="kv-fill" id="kvFill"></span></span></span>
        <button class="icon-btn" id="langBtn">KO/EN</button>
        <button class="icon-btn" id="themeBtn">Theme</button>
        <button class="icon-btn" id="settingsBtn">Settings</button>
      </div>
    </header>
    <div class="banner" id="loadBanner"></div>
    <div class="banner auth-bar" id="authBanner"><span id="authPromptTxt">API key required</span><input id="authKeyInput" type="password" placeholder="API key"/><button id="authKeyApplyBtn">Apply</button></div>
    <div class="banner err-bar" id="uiErrorBanner"><span id="uiErrorTxt"></span><button class="msg-act" id="uiErrorCloseBtn">&times;</button></div>
    <div class="banner" id="storageWarnBanner"></div>
    <div class="banner" id="recoveredDraftBanner"></div>
    <div class="body-wrap">
      <main id="chat"></main>
      <aside class="settings" id="settingsPane">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong data-i18n="settings">Settings</strong>
          <button class="icon-btn" id="closeSettingsBtn">&times;</button>
        </div>
        <div class="field"><label data-i18n="systemPrompt">System Prompt</label><textarea id="sysPrompt" placeholder="You are a helpful assistant."></textarea></div>
        <div class="field-grid">
          <div class="field"><label>Temp</label><input id="temp" type="number" step="0.05" min="0" max="2" value="0.0"/></div>
          <div class="field"><label>Max Tokens</label><input id="maxTok" type="number" step="64" min="16" max="131072" value="4096"/></div>
          <div class="field"><label>Top-P</label><input id="topP" type="number" step="0.05" min="0.01" max="1" value="1.0"/></div>
          <div class="field"><label>Top-K</label><input id="topK" type="number" step="1" min="0" max="1000" value="0"/></div>
          <div class="field"><label>Min-P</label><input id="minP" type="number" step="0.01" min="0" max="0.99" value="0.0"/></div>
          <div class="field"><label>Repeat Pen.</label><input id="repPen" type="number" step="0.05" min="0.5" max="2.5" value="1.0"/></div>
          <div class="field"><label>Seed</label><input id="seedBox" type="number" placeholder="auto"/></div>
          <div class="field"><label>Reasoning</label>
            <select id="reasonSel">
              <option value="auto" selected>auto</option><option value="low">low</option>
              <option value="medium">medium</option><option value="high">high</option>
              <option value="xhigh">xhigh</option><option value="none">none</option>
            </select>
          </div>
          <div class="field"><label>Reasoning Replay</label>
            <select id="reasonReplaySel" title="Controls whether prior assistant reasoning_content is replayed in multi-turn history">
              <option value="last-turn" selected>last-turn</option>
              <option value="none">none</option>
              <option value="all">all</option>
            </select>
          </div>
        </div>
        <div class="field"><label>API Key (Bearer / x-api-key)</label><input id="apiKey" type="password" placeholder="optional"/></div>
        <div class="field"><label data-i18n="jsonSchema">JSON Schema (Structured Outputs)</label>
          <textarea id="schemaBox" placeholder='{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}'></textarea>
        </div>
      </aside>
    </div>
    <footer>
      <div class="composer">
        <div class="img-strip" id="imgStrip"></div>
        <div class="comp-row">
          <input id="imgFile" type="file" accept="image/*" multiple style="display:none"/>
          <button class="sec" id="attachBtn" title="Attach image">Img</button>
          <textarea id="promptBox" rows="1" placeholder="Send a message... (Enter to send, Shift+Enter newline, Ctrl+V paste image)"></textarea>
          <button id="sendBtn">Send</button>
        </div>
      </div>
    </footer>
  </div>
</div>
)HTML";

    static constexpr std::string_view kPart2 = R"HTML(<script>
const I18N = {
  en: {
    newChat: "+ New Chat", settings: "Settings", systemPrompt: "System Prompt",
    jsonSchema: "JSON Schema (Structured Outputs)", send: "Send", stop: "Stop",
    placeholder: "Message... (Enter to send, Shift+Enter newline, Ctrl+V paste image)",
    emptyTitle: "CUDAXceed Unified Playground",
    emptyDesc: "Zero-dependency CUDA inference UI with OpenAI / Responses / Anthropic / Ollama APIs, Radix KV prefix cache, Vision paste/drop, and Router Mode.",
    thinking: "Thinking", copy: "Copy", copied: "Copied", regen: "Regenerate", edit: "Edit",
    loadingModel: "Loading model weights into GPU VRAM...", ready: "ready", offline: "offline"
  },
  ko: {
    newChat: "+ 새 대화", settings: "설정", systemPrompt: "시스템 프롬프트",
    jsonSchema: "JSON Schema (구조화 출력)", send: "전송", stop: "중단",
    placeholder: "메시지 입력... (Enter 전송, Shift+Enter 줄바꿈, Ctrl+V 이미지 붙여넣기)",
    emptyTitle: "CUDAXceed 통합 플레이그라운드",
    emptyDesc: "OpenAI / Responses / Anthropic / Ollama API, Radix KV 프리픽스 캐시, 비전 이미지 드래그·붙여넣기, 라우터 핫스왑을 지원하는 오프라인 WebUI입니다.",
    thinking: "추론 과정", copy: "복사", copied: "복사됨", regen: "재생성", edit: "편집",
    loadingModel: "GPU VRAM에 모델 가중치를 불러오는 중입니다...", ready: "준비됨", offline: "오프라인"
  }
};

let lang = localStorage.getItem("cx_lang") || ((navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en");
let theme = localStorage.getItem("cx_theme") || "dark";
const CHAT_KEY_PFX = "cx_chat_";
const CHAT_ORDER_KEY = "cx_chat_order";
const CHAT_DEL_KEY = "cx_chat_deleted";
const CHAT_MIGRATED_KEY = "cx_chat_migrated_v2";
const CHAT_LOCK_NAME = "cx_chat_store";
let _storageQueue = Promise.resolve();
function withStorageLock(fn){
  const run = async () => {
    if (typeof navigator !== "undefined" && navigator.locks && typeof navigator.locks.request === "function"){
      return navigator.locks.request(CHAT_LOCK_NAME, () => fn());
    }
    return fn();
  };
  const p = _storageQueue.then(run, run);
  _storageQueue = p.catch(() => {});
  return p;
}
function makeMsgId(){
  return "m_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
}
function ensureMessageIds(c){
  if (!c) return;
  if (!c.deletedMsgIds || typeof c.deletedMsgIds !== "object") c.deletedMsgIds = {};
  if (!Array.isArray(c.messages)) c.messages = [];
  for (let i = 0; i < c.messages.length; i++){
    const m = c.messages[i];
    if (m && !m.id) m.id = "legacy_" + (c.id || "chat") + "_" + i;
  }
}
function cloneMsg(m){
  const o = { ...m };
  if (Array.isArray(m.images)) o.images = m.images.slice();
  if (Array.isArray(m.tool_calls)) o.tool_calls = m.tool_calls.slice();
  return o;
}
function isMsgDeleted(m, delMap){
  if (!m || !delMap) return false;
  if (m.id && delMap[m.id]) return true;
  if (m.parentUserMsgId && delMap[m.parentUserMsgId]) return true;
  return false;
}
function sanitizeChatForDisk(c){
  ensureMessageIds(c);
  const del = { ...(c.deletedMsgIds || {}) };
  return {
    id: c.id,
    title: c.title || "",
    messages: (c.messages || []).filter(m => m && !isMsgDeleted(m, del)).map(cloneMsg),
    deletedMsgIds: del,
    rev: c.rev || 1,
    updatedAt: c.updatedAt || Date.now()
  };
}
function sameChatContent(a, b){
  if (!a || !b) return false;
  const am = a.messages || [], bm = b.messages || [];
  if (am.length !== bm.length) return false;
  for (let i = 0; i < am.length; i++){
    if (!am[i] || !bm[i]) return false;
    if (am[i].id !== bm[i].id || (am[i].text || "") !== (bm[i].text || "") || (am[i].reasoning || "") !== (bm[i].reasoning || "")) return false;
  }
  const ad = Object.keys(a.deletedMsgIds || {}).sort();
  const bd = Object.keys(b.deletedMsgIds || {}).sort();
  if (ad.length !== bd.length) return false;
  for (let i = 0; i < ad.length; i++){ if (ad[i] !== bd[i]) return false; }
  return true;
}
function mergeMessagesById(diskMsgs, localMsgs, mergedDel, activeTurnMsgId = null){
  const out = [];
  const seenIds = new Set();
  for (const m of (diskMsgs || [])){
    if (!m || isMsgDeleted(m, mergedDel)) continue;
    const cm = cloneMsg(m);
    if (!seenIds.has(cm.id)){
      seenIds.add(cm.id);
      out.push(cm);
    }
  }
  for (const m of (localMsgs || [])){
    if (!m || isMsgDeleted(m, mergedDel)) continue;
    const cm = cloneMsg(m);
    if (!seenIds.has(cm.id)){
      seenIds.add(cm.id);
      // P1-3: Restore regenerated/concurrent assistant replies right after their parentUserMsgId
      // so Q1 -> A1-new -> Q2 -> A2 ordering stays intact instead of appending A1-new at the end!
      if (cm.role === "assistant" && cm.parentUserMsgId){
        const pIdx = out.findIndex(x => x && x.id === cm.parentUserMsgId);
        if (pIdx >= 0){
          let insIdx = pIdx + 1;
          while (insIdx < out.length && out[insIdx] && out[insIdx].role === "assistant" && out[insIdx].parentUserMsgId === cm.parentUserMsgId){
            insIdx++;
          }
          out.splice(insIdx, 0, cm);
          continue;
        }
      }
      out.push(cm);
    } else if (activeTurnMsgId && cm.id === activeTurnMsgId){
      const exIdx = out.findIndex(x => x && x.id === cm.id);
      if (exIdx >= 0) out[exIdx] = cm;
    }
  }
  return out;
}
function mergeTwoChats(disk, local, baseRev, activeTurnMsgId = null){
  if (!disk){
    const s = sanitizeChatForDisk(local);
    s.rev = Math.max(1, s.rev || 1);
    return s;
  }
  ensureMessageIds(disk);
  ensureMessageIds(local);
  const dRev = disk.rev || 0;
  const lRev = local.rev || 0;
  const mergedDel = { ...(disk.deletedMsgIds || {}), ...(local.deletedMsgIds || {}) };
  // Clean fast-forward ONLY when disk has NOT advanced past this tab's baseRev!
  if (dRev <= baseRev && lRev > dRev){
    const s = sanitizeChatForDisk(local);
    s.deletedMsgIds = mergedDel;
    s.messages = s.messages.filter(m => !isMsgDeleted(m, mergedDel));
    return s;
  }
  // Concurrent write conflict (disk.rev > baseRev or same-rev race): merge non-deleted messages by
  // unique msg.id (respecting deletedMsgIds & parentUserMsgId, NEVER comparing text length!) and bump rev.
  const mergedMsgs = mergeMessagesById(disk.messages, local.messages, mergedDel, activeTurnMsgId);
  return {
    id: local.id,
    title: disk.title || local.title || "",
    messages: mergedMsgs,
    deletedMsgIds: mergedDel,
    rev: Math.max(dRev, lRev) + 1,
    updatedAt: Math.max(Date.now(), (disk.updatedAt || 0) + 1, (local.updatedAt || 0))
  };
}
function makeChat(){
  return { id: "c_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7), title: "", messages: [], deletedMsgIds: {}, rev: 1, updatedAt: Date.now(), _baseRev: 0, _dirty: true, _saveFailed: false };
}
function touchChat(c){
  if (!c) return;
  if (typeof c._baseRev !== "number") c._baseRev = c.rev || 0;
  c.rev = (c.rev || 0) + 1;
  c.updatedAt = Date.now();
  c._dirty = true;
}
function readJsonKey(k, fallback){
  try { const v = JSON.parse(localStorage.getItem(k) || ""); return v ?? fallback; } catch { return fallback; }
}
function migrateLegacyIfNeededSync(){
  if (localStorage.getItem(CHAT_MIGRATED_KEY) === "1") return true;
  const legacy = readJsonKey("cx_chats", null);
  if (!Array.isArray(legacy) || !legacy.length){
    try { localStorage.setItem(CHAT_MIGRATED_KEY, "1"); } catch {}
    return true;
  }
  const deleted = readJsonKey(CHAT_DEL_KEY, {});
  const createdKeys = [];
  try {
    const orderIds = [];
    for (const raw of legacy){
      if (!raw || !raw.id || deleted[raw.id]) continue;
      if (!raw.rev) raw.rev = 1;
      if (!raw.updatedAt) raw.updatedAt = Date.now();
      ensureMessageIds(raw);
      const k = CHAT_KEY_PFX + raw.id;
      const disk = readJsonKey(k, null);
      // P0-1: NEVER overwrite or merge stale legacy data into an already-existing v2 per-chat key!
      if (!disk){
        localStorage.setItem(k, JSON.stringify(sanitizeChatForDisk(raw)));
        createdKeys.push(k);
      }
      orderIds.push(raw.id);
    }
    const existingOrder = readJsonKey(CHAT_ORDER_KEY, []);
    const mergedOrder = Array.isArray(existingOrder) ? existingOrder.slice() : [];
    for (const id of orderIds){ if (!mergedOrder.includes(id)) mergedOrder.push(id); }
    localStorage.setItem(CHAT_ORDER_KEY, JSON.stringify(mergedOrder));
    localStorage.setItem(CHAT_MIGRATED_KEY, "1");
    return true;
  } catch (e) {
    for (const k of createdKeys){
      try { localStorage.removeItem(k); } catch {}
    }
    showStorageFullWarning();
    return false;
  }
}
function migrateLegacyIfNeeded(){
  return withStorageLock(() => migrateLegacyIfNeededSync());
}
)HTML";

    static constexpr std::string_view kPart2b = R"HTML(function loadChatsFromStorage(){
  const deleted = readJsonKey(CHAT_DEL_KEY, {});
  const order = readJsonKey(CHAT_ORDER_KEY, []);
  const byId = new Map();
  for (let i = 0; i < localStorage.length; i++){
    const k = localStorage.key(i);
    if (!k || !k.startsWith(CHAT_KEY_PFX)) continue;
    const id = k.slice(CHAT_KEY_PFX.length);
    if (deleted[id]) continue;
    const rec = readJsonKey(k, null);
    if (rec && rec.id){
      ensureMessageIds(rec);
      rec._baseRev = rec.rev || 1;
      rec._dirty = false;
      rec._saveFailed = false;
      byId.set(rec.id, rec);
    }
  }
  // Until explicit v2 migration succeeds for ALL legacy chats, ALWAYS merge legacy cx_chats so
  // editing 1 of N legacy chats NEVER hides the remaining unmodified chats!
  if (localStorage.getItem(CHAT_MIGRATED_KEY) !== "1"){
    const legacy = readJsonKey("cx_chats", []);
    if (Array.isArray(legacy)){
      for (const c of legacy){
        if (c && c.id && !deleted[c.id]){
          if (!c.rev) c.rev = 1;
          if (!c.updatedAt) c.updatedAt = Date.now();
          ensureMessageIds(c);
          if (!byId.has(c.id)){
            c._baseRev = c.rev;
            c._dirty = false;
            byId.set(c.id, c);
          }
        }
      }
    }
  }
  const out = [];
  if (Array.isArray(order)){
    for (const id of order){
      if (byId.has(id)){ out.push(byId.get(id)); byId.delete(id); }
    }
  }
  for (const rem of Array.from(byId.values()).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))){
    out.push(rem);
  }
  return out;
}
function mergeChatLists(localList, remoteList, deleted, turnState = null, needsPersistOut = null){
  const merged = new Map();
  for (const c of remoteList){
    if (!c || !c.id || deleted[c.id]) continue;
    ensureMessageIds(c);
    c._baseRev = c.rev || 1;
    c._dirty = false;
    merged.set(c.id, c);
  }
  for (const c of localList){
    if (!c || !c.id || deleted[c.id]) continue;
    ensureMessageIds(c);
    const ex = merged.get(c.id);
    const isActiveTurn = Boolean(turnState && turnState.chatId === c.id);
    const activeTurnMsgId = isActiveTurn ? turnState.msgId : null;
    if (!ex){
      if (c._dirty || isActiveTurn) merged.set(c.id, c);
      continue;
    }
    const cRev = c.rev || 0, eRev = ex.rev || 0;
    if (!c._dirty && !isActiveTurn){
      // P0-2: Even on equal rev & equal message count, compare message IDs/content to detect lockless
      // same-rev concurrent saves and recover + persist BOTH answers instead of dropping one!
      if (cRev === eRev && !sameChatContent(c, ex)){
        const rec = mergeTwoChats(ex, c, Math.min(cRev, eRev) - 1, null);
        rec._baseRev = rec.rev;
        rec._dirty = false;
        merged.set(c.id, rec);
        if (Array.isArray(needsPersistOut)) needsPersistOut.push(rec);
      } else {
        // P1-5: Unmodified tab cleanly adopts the newer remote record (NEVER unioning stale pre-edit messages!).
        merged.set(c.id, ex);
      }
      continue;
    }
    if (cRev === eRev && sameChatContent(c, ex)){
      if ((c.updatedAt || 0) >= (ex.updatedAt || 0)){
        c._baseRev = eRev;
        c._dirty = false;
        c._saveFailed = false;
        merged.set(c.id, c);
      }
      continue;
    }
    const baseRev = isActiveTurn ? turnState.baseRev : ((typeof c._baseRev === "number") ? c._baseRev : Math.max(0, cRev - 1));
    const rec = mergeTwoChats(ex, c, baseRev, activeTurnMsgId);
    rec._baseRev = isActiveTurn ? baseRev : (ex.rev || baseRev);
    rec._dirty = Boolean(c._dirty || isActiveTurn);
    rec._saveFailed = Boolean(c._saveFailed);
    merged.set(c.id, rec);
    if (!isActiveTurn && Array.isArray(needsPersistOut)) needsPersistOut.push(rec);
  }
  return Array.from(merged.values()).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
}
let chats = loadChatsFromStorage();
if (!chats.length) chats = [makeChat()];
let activeChatId = chats[0].id;
let pendingImages = [];
let pendingSlots = [];  // [{ seq, status: "pending"|"ready"|"error", dataUrl, name, promise, discarded, submitted }]
const chatDrafts = new Map();  // chatId -> { text, images, slots }
let recoveredDrafts = [];  // [{ id, text, images, slots, fromChatId, reason }]
let recoveredDraftSeq = 0;
let editingState = null;  // { chatId, msgId, baseRev, baseDiskRev, knownMsgIds, displayIdx, origText, orphaned? }
let abortCtrl = null;
let sendingPending = false;
let sendTokenSeq = 0;
let activeSendToken = 0;
let activeTurnToken = 0;
let draftEpoch = 0;
let attachFileSeq = 0;
let storageWarningActive = false;
let activeTurnState = null;  // { chatId, msgId, baseRev }
let serverInfo = { model: "", loaded: false, vision: false, max_context: 4096 };
let loadedModels = new Set();

const $ = id => document.getElementById(id);
const chatEl = $("chat"), promptEl = $("promptBox"), sendBtn = $("sendBtn");

function t(k){ return (I18N[lang] || I18N.en)[k] || k; }
function bumpDraftEpoch(){ draftEpoch++; }
function activeChat(){ return chats.find(c => c.id === activeChatId) || chats[0]; }
function saveComposerDraft(chatId){
  if (!chatId) return;
  reconcileDirectPendingImages();
  const txt = promptEl.value || "";
  pendingSlots.sort((a, b) => a.seq - b.seq);
  const slots = pendingSlots.slice();
  const imgs = readyUrlsFromSlots(slots);
  if (txt || slots.length) chatDrafts.set(chatId, { text: txt, images: imgs, slots });
  else chatDrafts.delete(chatId);
}
function loadComposerDraft(chatId){
  const d = (chatId && chatDrafts.get(chatId)) || { text: "", images: [], slots: [] };
  if (chatId) chatDrafts.delete(chatId);
  promptEl.value = d.text || "";
  promptEl.style.height = "auto";
  pendingSlots = Array.isArray(d.slots) && d.slots.length
    ? d.slots.slice().sort((a, b) => a.seq - b.seq)
    : makeSlotsFromUrls(d.images || []);
  syncPendingImagesFromSlots();
  bumpDraftEpoch();
  renderImageStrip();
  if (pendingSlots.some(s => s && s.status === "error")) showImageReadErrorBanner();
  else clearImageReadErrorBannerIfClean();
}
function switchActiveChat(nextChatId, skipSavePrev = false){
  if (!nextChatId) return;
  if (!skipSavePrev && activeChatId && activeChatId !== nextChatId){
    saveComposerDraft(activeChatId);
  }
  activeChatId = nextChatId;
  loadComposerDraft(nextChatId);
}
function renderRecoveredDraftBanner(){
  const b = $("recoveredDraftBanner");
  if (!b) return;
  if (!recoveredDrafts.length){
    b.innerHTML = "";
    b.classList.remove("show");
    return;
  }
  b.innerHTML = "";
  const list = document.createElement("div");
  list.style.cssText = "display:flex;flex-direction:column;gap:6px;";
  for (const item of recoveredDrafts){
    const hasSlots = Boolean(item && Array.isArray(item.slots) && item.slots.length);
    if (!item || (!item.text && !(item.images && item.images.length) && !hasSlots)) continue;
    const reasonMsg = (item.reason === "deleted" || item.reason === "deleted_edited")
      ? (lang === "ko" ? "삭제된 대화의 미전송 초안이 보관되었습니다." : "Unsent draft from deleted chat preserved.")
      : (item.reason === "displaced"
          ? (lang === "ko" ? "교체된 기존 입력 초안이 보관되었습니다." : "Previous composer draft preserved.")
          : (lang === "ko" ? "충돌로 취소된 제출 초안이 보관되었습니다." : "Canceled submission draft preserved."));
    const preview = (item.text || "").trim().slice(0, 60);
    const imgCnt = (item.images && item.images.length) || 0;
    const pendCnt = hasSlots ? item.slots.filter(s => s && s.status === "pending").length : 0;
    const errCnt = hasSlots ? item.slots.filter(s => s && s.status === "error").length : 0;
    const detail = [
      preview ? `"${preview}"` : "",
      imgCnt ? (lang === "ko" ? `이미지 ${imgCnt}개` : `${imgCnt} image(s)`) : "",
      pendCnt ? (lang === "ko" ? `읽는 중 ${pendCnt}개` : `${pendCnt} loading`) : "",
      errCnt ? (lang === "ko" ? `실패 ${errCnt}개` : `${errCnt} failed`) : ""
    ].filter(Boolean).join(" · ");
    const row = document.createElement("div");
    row.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;";
    const lbl = document.createElement("span");
    lbl.textContent = reasonMsg + (detail ? ` (${detail})` : "");
    const acts = document.createElement("span");
    acts.style.cssText = "display:inline-flex;gap:6px;flex-shrink:0;";
    const rb = document.createElement("button");
    rb.className = "msg-act";
    rb.textContent = lang === "ko" ? "현재 대화로 복구" : "Restore to Current Chat";
    rb.onclick = () => { restoreRecoveredDraftToActive(item.id); };
    const db = document.createElement("button");
    db.className = "msg-act";
    db.textContent = lang === "ko" ? "버리기" : "Discard";
    db.onclick = () => { discardRecoveredDraft(item.id); };
    acts.appendChild(rb);
    acts.appendChild(db);
    row.appendChild(lbl);
    row.appendChild(acts);
    list.appendChild(row);
  }
  b.appendChild(list);
  b.classList.add("show");
}
function preserveRecoveredDraft(text, imagesOrSlots, fromChatId, reason){
  const tStr = String(text || "");
  const slots = normalizeSlotsArg(imagesOrSlots);
  if (!tStr && !slots.length) return null;
  const imgs = readyUrlsFromSlots(slots);
  const item = { id: ++recoveredDraftSeq, text: tStr, images: imgs, slots, fromChatId: fromChatId || "", reason: reason || "conflict" };
  recoveredDrafts.push(item);
  renderRecoveredDraftBanner();
  return item;
}
function discardRecoveredDraft(id){
  const removed = recoveredDrafts.find(x => x && x.id === id);
  if (removed && removed.slots) discardSlots(removed.slots);
  recoveredDrafts = recoveredDrafts.filter(x => x && x.id !== id);
  renderRecoveredDraftBanner();
}
function restoreRecoveredDraftToActive(id = null){
  if (!recoveredDrafts.length) return;
  const idx = (id !== null && id !== undefined)
    ? recoveredDrafts.findIndex(x => x && x.id === id)
    : (recoveredDrafts.length - 1);
  if (idx < 0) return;
  const rd = recoveredDrafts.splice(idx, 1)[0];
  reconcileDirectPendingImages();
  // R9 P1-2 + R10 P1-1/P1-2 + R11/R12: Capture edit owner BEFORE exiting edit mode; preserve both
  // displaced composer content (including pending/error ordered slots!) AND stored chatDrafts[activeChatId]!
  const editOwnerId = editingState ? editingState.chatId : null;
  if (editingState) clearEditMode(false);
  if (promptEl.value || pendingSlots.length){
    const displacedSlots = pendingSlots.slice().sort((a, b) => a.seq - b.seq);
    recoveredDrafts.push({
      id: ++recoveredDraftSeq,
      text: promptEl.value || "",
      images: readyUrlsFromSlots(displacedSlots),
      slots: displacedSlots,
      fromChatId: editOwnerId || activeChatId || "",
      reason: "displaced"
    });
  }
  if (editOwnerId && activeChatId && editOwnerId !== activeChatId){
    displaceStoredDraft(activeChatId, "displaced");
  }
  promptEl.value = rd.text || "";
  promptEl.style.height = "auto";
  pendingSlots = Array.isArray(rd.slots) && rd.slots.length
    ? rd.slots.slice().sort((a, b) => a.seq - b.seq)
    : makeSlotsFromUrls(rd.images || []);
  syncPendingImagesFromSlots();
  bumpDraftEpoch();
  renderImageStrip();
  renderRecoveredDraftBanner();
  if (pendingSlots.some(s => s && s.status === "error")) showImageReadErrorBanner();
  else clearImageReadErrorBannerIfClean();
  promptEl.focus();
}
function updateStorageWarningBanner(){
  const b = $("storageWarnBanner");
  if (!b) return;
  const hasSaveFailure = chats.some(c => c && c._saveFailed);
  if (storageWarningActive || hasSaveFailure){
    b.textContent = lang === "ko"
      ? "브라우저 저장 공간이 가득 찼습니다 — 현재 세션에서는 메모리로 유지되지만, 오래된 대화를 내보내거나 삭제해 주세요."
      : "Browser storage is full — unsaved turns remain in memory for this session; export or delete old chats to persist.";
    b.classList.add("show");
  } else {
    b.textContent = "";
    b.classList.remove("show");
  }
}
function showStorageFullWarning(){
  storageWarningActive = true;
  updateStorageWarningBanner();
}
function clearStorageWarningIfClean(){
  if (!chats.some(c => c && c._saveFailed)){
    storageWarningActive = false;
  }
  updateStorageWarningBanner();
}
function buildEffectiveChat(disk, memChat){
  if (!disk){
    const c = { ...memChat, messages: (memChat.messages || []).map(cloneMsg), deletedMsgIds: { ...(memChat.deletedMsgIds || {}) } };
    ensureMessageIds(c);
    return c;
  }
  if (memChat && memChat._dirty){
    const bRev = (typeof memChat._baseRev === "number") ? memChat._baseRev : Math.max(0, (memChat.rev || 1) - 1);
    const m = mergeTwoChats(disk, memChat, bRev, null);
    return { ...m, _baseRev: disk.rev || 1, _dirty: true, _saveFailed: Boolean(memChat._saveFailed) };
  }
  const d = { ...disk, messages: (disk.messages || []).map(cloneMsg), deletedMsgIds: { ...(disk.deletedMsgIds || {}) }, _baseRev: disk.rev || 1, _dirty: false, _saveFailed: false };
  ensureMessageIds(d);
  return d;
}
function saveChatsSync(dirtyChat = null, baseRevOverride = null, activeTurnMsgId = null){
  let storageFailed = false;
  try {
    migrateLegacyIfNeededSync();
    const deleted = readJsonKey(CHAT_DEL_KEY, {});
    const toWrite = dirtyChat ? [dirtyChat] : chats.filter(x => x && (x._dirty || x._saveFailed));
    for (const c of toWrite){
      if (!c || !c.id || deleted[c.id]) continue;
      const disk = readJsonKey(CHAT_KEY_PFX + c.id, null);
      const baseRev = (baseRevOverride !== null && dirtyChat && c.id === dirtyChat.id)
        ? baseRevOverride
        : ((typeof c._baseRev === "number") ? c._baseRev : Math.max(0, (c.rev || 1) - 1));
      const nextRec = mergeTwoChats(disk, c, baseRev, (dirtyChat && c.id === dirtyChat.id) ? activeTurnMsgId : null);
      c.title = nextRec.title;
      c.messages = nextRec.messages;
      c.deletedMsgIds = nextRec.deletedMsgIds;
      c.rev = nextRec.rev;
      c.updatedAt = nextRec.updatedAt;
      try {
        localStorage.setItem(CHAT_KEY_PFX + c.id, JSON.stringify(nextRec));
        c._baseRev = nextRec.rev;
        c._dirty = false;
        c._saveFailed = false;
      } catch (we) {
        c._baseRev = disk ? (disk.rev || 1) : baseRev;
        c._dirty = true;
        c._saveFailed = true;
        storageFailed = true;
      }
    }
    const needsPersist = [];
    const merged = mergeChatLists(chats, loadChatsFromStorage(), deleted, activeTurnState, needsPersist);
    for (const rec of needsPersist){
      if (rec && rec.id && !deleted[rec.id]){
        try {
          localStorage.setItem(CHAT_KEY_PFX + rec.id, JSON.stringify(sanitizeChatForDisk(rec)));
          rec._baseRev = rec.rev;
          rec._dirty = false;
          rec._saveFailed = false;
        } catch (we) {
          rec._saveFailed = true;
          storageFailed = true;
        }
      }
    }
    chats = merged.length ? merged : [makeChat()];
    try {
      localStorage.setItem(CHAT_ORDER_KEY, JSON.stringify(chats.map(x => x.id)));
    } catch (we) {
      storageFailed = true;
    }
  } catch (e) {
    storageFailed = true;
  }
  if (storageFailed) showStorageFullWarning();
  else clearStorageWarningIfClean();
  return !storageFailed;
}
function saveChats(dirtyChat = null, baseRevOverride = null, activeTurnMsgId = null){
  return withStorageLock(() => saveChatsSync(dirtyChat, baseRevOverride, activeTurnMsgId));
}
function deleteChatByIdSync(chatId){
  try {
    migrateLegacyIfNeededSync();
    const deleted = readJsonKey(CHAT_DEL_KEY, {});
    deleted[chatId] = Date.now();
    localStorage.setItem(CHAT_DEL_KEY, JSON.stringify(deleted));
    localStorage.removeItem(CHAT_KEY_PFX + chatId);
  } catch (e) {
    showStorageFullWarning();
  }
}
function deleteChatById(chatId){
  return withStorageLock(() => deleteChatByIdSync(chatId));
}
)HTML";

    static constexpr std::string_view kPart2b2 = R"HTML(function makeSlotsFromUrls(urls){
  return (Array.isArray(urls) ? urls : []).filter(Boolean).map(u => ({
    seq: ++attachFileSeq,
    status: "ready",
    dataUrl: u,
    name: "",
    promise: null,
    discarded: false,
    submitted: false
  }));
}
function normalizeSlotsArg(imagesOrSlots){
  if (!Array.isArray(imagesOrSlots) || !imagesOrSlots.length) return [];
  const out = [];
  for (const it of imagesOrSlots){
    if (!it) continue;
    if (typeof it === "string"){
      out.push({ seq: ++attachFileSeq, status: "ready", dataUrl: it, name: "", promise: null, discarded: false, submitted: false });
    } else if (typeof it === "object" && ("status" in it)){
      out.push(it);
    }
  }
  out.sort((a, b) => a.seq - b.seq);
  return out;
}
function readyUrlsFromSlots(slots){
  return (Array.isArray(slots) ? slots.slice().sort((a, b) => a.seq - b.seq) : [])
    .filter(s => s && s.status === "ready" && s.dataUrl)
    .map(s => s.dataUrl);
}
function discardSlots(slots){
  if (!Array.isArray(slots)) return;
  for (const s of slots){
    if (s) s.discarded = true;
  }
}
function syncPendingImagesFromSlots(){
  pendingSlots.sort((a, b) => a.seq - b.seq);
  pendingImages = readyUrlsFromSlots(pendingSlots);
}
function reconcileDirectPendingImages(){
  const existing = readyUrlsFromSlots(pendingSlots);
  if (pendingImages.length > existing.length){
    let ei = 0;
    for (let i = 0; i < pendingImages.length; i++){
      if (ei < existing.length && pendingImages[i] === existing[ei]){ ei++; continue; }
      if (pendingImages[i]){
        pendingSlots.push({ seq: ++attachFileSeq, status: "ready", dataUrl: pendingImages[i], name: "", promise: null, discarded: false, submitted: false });
      }
    }
    syncPendingImagesFromSlots();
  }
}
function composerHasDraftOrReads(){
  reconcileDirectPendingImages();
  return Boolean(promptEl.value || pendingSlots.length);
}
function showUiErrorBanner(msg, tag = ""){
  const b = $("uiErrorBanner"), txt = $("uiErrorTxt");
  if (!b || !txt) return;
  txt.textContent = String(msg || "");
  if (tag) b.dataset.errTag = tag;
  else delete b.dataset.errTag;
  b.classList.add("show");
}
function clearUiErrorBanner(tag = ""){
  const b = $("uiErrorBanner"), txt = $("uiErrorTxt");
  if (!b) return;
  if (tag && b.dataset.errTag !== tag) return;
  delete b.dataset.errTag;
  if (txt) txt.textContent = "";
  b.classList.remove("show");
}
function showImageReadErrorBanner(){
  const msg = lang === "ko"
    ? "이미지 읽기에 실패한 첨부가 있습니다. 실패한 첨부를 제거(×)한 뒤 다시 전송하세요."
    : "One or more image attachments failed to read. Remove failed attachments (×) before sending.";
  showUiErrorBanner(msg, "imgErr");
}
function clearImageReadErrorBannerIfClean(){
  if (!pendingSlots.some(s => s && s.status === "error")){
    clearUiErrorBanner("imgErr");
  }
}
function displaceStoredDraft(chatId, reason = "displaced"){
  if (!chatId) return null;
  const stored = chatDrafts.get(chatId);
  chatDrafts.delete(chatId);
  if (!stored) return null;
  const slots = Array.isArray(stored.slots) && stored.slots.length
    ? stored.slots.slice().sort((a, b) => a.seq - b.seq)
    : makeSlotsFromUrls(stored.images || []);
  const hasContent = Boolean((stored.text && stored.text.trim()) || slots.length);
  if (!hasContent) return null;
  return preserveRecoveredDraft(stored.text || "", slots, chatId, reason);
}
function syncSlotOwner(slot){
  if (!slot || slot.discarded) return;
  if (pendingSlots.includes(slot)){
    syncPendingImagesFromSlots();
    bumpDraftEpoch();
    renderImageStrip();
    if (slot.status === "error") showImageReadErrorBanner();
    return;
  }
  for (const item of recoveredDrafts){
    if (item && Array.isArray(item.slots) && item.slots.includes(slot)){
      item.slots.sort((a, b) => a.seq - b.seq);
      item.images = readyUrlsFromSlots(item.slots);
      renderRecoveredDraftBanner();
      return;
    }
  }
  for (const [, draft] of chatDrafts.entries()){
    if (draft && Array.isArray(draft.slots) && draft.slots.includes(slot)){
      draft.slots.sort((a, b) => a.seq - b.seq);
      draft.images = readyUrlsFromSlots(draft.slots);
      return;
    }
  }
}
function showEditConflictBanner(isDeleted = false){
  const msg = isDeleted
    ? (lang === "ko"
        ? "편집 중이던 대화가 다른 탭에서 삭제되었습니다 — 초안은 유지됩니다. 다른 대화로 보내려면 먼저 편집 취소를 누르세요."
        : "Edited chat was deleted in another tab — draft preserved. Click Cancel before sending to another chat.")
    : (lang === "ko"
        ? "다른 대화의 편집 초안이 남아 있습니다 — 초안은 유지됩니다. 원래 대화로 돌아가거나 편집 취소를 누르세요."
        : "Draft belongs to another chat edit — preserved. Switch back or click Cancel before sending here.");
  showUiErrorBanner(msg, "editConflict");
  let eb = $("editBanner");
  if (!eb && promptEl && promptEl.parentNode){
    eb = document.createElement("div");
    eb.id = "editBanner";
    eb.style.cssText = "display:flex;align-items:center;justify-content:space-between;padding:4px 10px;margin-bottom:6px;border-radius:8px;background:rgba(245,158,11,.18);font-size:12px;";
    promptEl.parentNode.insertBefore(eb, promptEl);
  }
  if (eb){
    eb.innerHTML = `<span>${msg}</span>`;
    const acts = document.createElement("span");
    acts.style.cssText = "display:inline-flex;gap:6px;flex-shrink:0;";
    const keepBtn = document.createElement("button");
    keepBtn.className = "msg-act";
    keepBtn.textContent = lang === "ko" ? "초안 유지·편집 종료" : "Keep Draft & Close";
    keepBtn.onclick = () => {
      const editOwnerId = editingState ? editingState.chatId : null;
      clearEditMode(false);
      if (editOwnerId && activeChatId && editOwnerId !== activeChatId){
        displaceStoredDraft(activeChatId, "displaced");
      }
    };
    const discBtn = document.createElement("button");
    discBtn.className = "msg-act";
    discBtn.textContent = lang === "ko" ? "초안 삭제" : "Discard Draft";
    discBtn.onclick = () => {
      const wasOrphaned = Boolean(editingState && editingState.orphaned);
      clearEditMode(true);
      if (wasOrphaned) loadComposerDraft(activeChatId);
    };
    acts.appendChild(keepBtn);
    acts.appendChild(discBtn);
    eb.appendChild(acts);
  }
}
function syncFromStorageSync(){
  let storageFailed = false;
  try {
    const prevActiveId = activeChatId;
    const composerOwnerId = (editingState && editingState.chatId) ? editingState.chatId : prevActiveId;
    const deleted = readJsonKey(CHAT_DEL_KEY, {});
    // R9 P1-1 + R10 P1-2: Preserve any remotely-deleted chat's saved chatDrafts[delId] (and migrate
    // in-flight FileReaders) into recoveredDrafts BEFORE deleting its key (skipping composerOwnerId)!
    for (const delId of Object.keys(deleted || {})){
      if (delId !== composerOwnerId){
        displaceStoredDraft(delId, "deleted");
      } else {
        chatDrafts.delete(delId);
      }
    }
    const remote = loadChatsFromStorage();
    const needsPersist = [];
    chats = mergeChatLists(chats, remote, deleted, activeTurnState, needsPersist);
    for (const rec of needsPersist){
      if (rec && rec.id && !deleted[rec.id]){
        try {
          localStorage.setItem(CHAT_KEY_PFX + rec.id, JSON.stringify(sanitizeChatForDisk(rec)));
          rec._baseRev = rec.rev;
          rec._dirty = false;
          rec._saveFailed = false;
        } catch (we) {
          rec._saveFailed = true;
          storageFailed = true;
        }
      }
    }
    if (needsPersist.length){
      try { localStorage.setItem(CHAT_ORDER_KEY, JSON.stringify(chats.map(x => x.id))); } catch (we) { storageFailed = true; }
    }
    if (!chats.length) chats = [makeChat()];
    const activeWasDeleted = !chats.some(c => c.id === prevActiveId);
    const isForeignEdit = Boolean(editingState && editingState.chatId !== prevActiveId);
    const isEditingDeletedActive = Boolean(activeWasDeleted && editingState && editingState.chatId === prevActiveId);
    const preserveComposer = isEditingDeletedActive || isForeignEdit;
    if (activeWasDeleted){
      // R7 P1-1 + R10/R12: Never leave deleted Chat X's unsent text/slots inside Chat Z's composer!
      // Preserve X's unsent draft (+ ordered pending/ready/error slots) into recoveredDrafts and load Z's draft cleanly.
      reconcileDirectPendingImages();
      if (!preserveComposer && (promptEl.value || pendingSlots.length)){
        preserveRecoveredDraft(promptEl.value, pendingSlots, prevActiveId, "deleted");
        pendingSlots = [];
        syncPendingImagesFromSlots();
      }
      chatDrafts.delete(prevActiveId);
      activeChatId = chats[0].id;
      if (!preserveComposer){
        loadComposerDraft(activeChatId);
      }
    }
    // R5 P1-3: If the chat currently being edited was deleted remotely, mark editingState orphaned and
    // keep the user's draft safely blocked from being submitted onto another chat!
    if (editingState && (deleted[editingState.chatId] || !chats.some(c => c && c.id === editingState.chatId))){
      editingState.orphaned = true;
      showEditConflictBanner(true);
    }
  } catch (e) {
    storageFailed = true;
  }
  if (storageFailed) showStorageFullWarning();
  else clearStorageWarningIfClean();
}
window.addEventListener("storage", e => {
  if (!e || !e.key) return;
  if (e.key === CHAT_ORDER_KEY || e.key === CHAT_DEL_KEY || e.key === CHAT_MIGRATED_KEY || e.key.startsWith(CHAT_KEY_PFX)){
    withStorageLock(() => {
      syncFromStorageSync();
      renderSidebar();
      if (!abortCtrl) renderChat();
    });
  }
});
function clearEditMode(resetDraft = false){
  editingState = null;
  const eb = $("editBanner");
  if (eb) eb.remove();
  if (resetDraft) {
    promptEl.value = "";
    promptEl.style.height = "auto";
    discardSlots(pendingSlots);
    pendingSlots = [];
    syncPendingImagesFromSlots();
    bumpDraftEpoch();
    renderImageStrip();
    clearImageReadErrorBannerIfClean();
  }
}
function showEditMode(chatId, msgId, baseRev, displayIdx, origText = "", baseDiskRevArg = null, knownMsgIdsArg = null){
  const targetC = chats.find(x => x && x.id === chatId);
  const derivedDiskRev = (typeof baseDiskRevArg === "number")
    ? baseDiskRevArg
    : (targetC && targetC._dirty && typeof targetC._baseRev === "number" ? targetC._baseRev : baseRev);
  const derivedIds = Array.isArray(knownMsgIdsArg)
    ? knownMsgIdsArg.slice()
    : (targetC && Array.isArray(targetC.messages) ? targetC.messages.map(m => m && m.id).filter(Boolean) : []);
  editingState = { chatId, msgId, baseRev, baseDiskRev: derivedDiskRev, knownMsgIds: derivedIds, displayIdx, origText };
  let eb = $("editBanner");
  if (!eb) {
    eb = document.createElement("div");
    eb.id = "editBanner";
    eb.style.cssText = "display:flex;align-items:center;justify-content:space-between;padding:4px 10px;margin-bottom:6px;border-radius:8px;background:rgba(59,130,246,.14);font-size:12px;";
    promptEl.parentNode.insertBefore(eb, promptEl);
  }
  const num = (typeof displayIdx === "number" && displayIdx >= 0) ? (displayIdx + 1) : 1;
  const label = lang === "ko" ? `메시지 #${num} 편집 중 (전송 시 반영)` : `Editing message #${num} (applied on send)`;
  eb.innerHTML = `<span>${label}</span>`;
  const cb = document.createElement("button");
  cb.className = "msg-act";
  cb.textContent = lang === "ko" ? "취소" : "Cancel";
  cb.onclick = () => {
    clearEditMode(true);
  };
  eb.appendChild(cb);
}

function applyI18n(){
  $("newChatBtn").textContent = t("newChat");
  $("settingsBtn").textContent = t("settings");
  $("promptBox").placeholder = t("placeholder");
  $("langBtn").textContent = lang === "ko" ? "EN" : "KO";
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
  sendBtn.textContent = abortCtrl ? t("stop") : t("send");
  document.querySelectorAll("[data-i18n]").forEach(el => { el.textContent = t(el.dataset.i18n); });
  if (editingState){
    if (editingState.orphaned) showEditConflictBanner(true);
    else showEditMode(editingState.chatId, editingState.msgId, editingState.baseRev, editingState.displayIdx, editingState.origText, editingState.baseDiskRev, editingState.knownMsgIds);
  }
  updateStorageWarningBanner();
  updateAuthBannerText();
  renderRecoveredDraftBanner();
  renderImageStrip();
  renderChat();
}
)HTML";

    static constexpr std::string_view kPart2c = R"HTML(function applyTheme(){
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("cx_theme", theme);
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
}

function escHtml(s){
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function renderMarkdown(src){
  if (!src) return { html: "", blocks: [] };
  const blocks = [];
  let text = String(src).replace(/\r\n/g, "\n");
  text = text.replace(/```([a-zA-Z0-9_+#.-]*)\n([\s\S]*?)```/g, (_, langTag, code) => {
    const idx = blocks.length;
    blocks.push({ lang: langTag || "code", code });
    return "\x00CODEBLOCK_" + idx + "\x00";
  });
  const lines = text.split("\n");
  let out = "", inUl = false, inOl = false, inTbl = false;
  const closeLists = () => {
    if (inUl) { out += "</ul>"; inUl = false; }
    if (inOl) { out += "</ol>"; inOl = false; }
    if (inTbl) { out += "</tbody></table>"; inTbl = false; }
  };
  const inlineFmt = s => {
    let h = escHtml(s);
    h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    h = h.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    return h;
  };
  for (let i = 0; i < lines.length; i++){
    const ln = lines[i];
    const cbM = ln.match(/^\x00CODEBLOCK_(\d+)\x00$/);
    if (cbM){
      closeLists();
      const b = blocks[Number(cbM[1])];
      out += `<div class="code-wrap"><div class="code-bar"><span>${escHtml(b.lang)}</span><button class="msg-act copy-code" data-idx="${cbM[1]}">${t("copy")}</button></div><pre><code>${escHtml(b.code)}</code></pre></div>`;
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(ln)){
      const cells = ln.trim().slice(1, -1).split("|").map(c => c.trim());
      if (!inTbl){
        closeLists();
        const nextLn = lines[i + 1] || "";
        const isHdr = /^\s*\|[\s:|-]+\|\s*$/.test(nextLn);
        out += "<table><thead><tr>" + cells.map(c => `<th>${inlineFmt(c)}</th>`).join("") + "</tr></thead><tbody>";
        inTbl = true;
        if (isHdr) i++;
        continue;
      }
      out += "<tr>" + cells.map(c => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>";
      continue;
    }
    if (inTbl) closeLists();
    const hM = ln.match(/^(#{1,3})\s+(.*)$/);
    if (hM){ closeLists(); out += `<h${hM[1].length}>${inlineFmt(hM[2])}</h${hM[1].length}>`; continue; }
    const bqM = ln.match(/^>\s?(.*)$/);
    if (bqM){ closeLists(); out += `<blockquote>${inlineFmt(bqM[1])}</blockquote>`; continue; }
    const ulM = ln.match(/^\s*[-*]\s+(.*)$/);
    if (ulM){
      if (inOl){ out += "</ol>"; inOl = false; }
      if (!inUl){ out += "<ul>"; inUl = true; }
      out += `<li>${inlineFmt(ulM[1])}</li>`;
      continue;
    }
    const olM = ln.match(/^\s*\d+\.\s+(.*)$/);
    if (olM){
      if (inUl){ out += "</ul>"; inUl = false; }
      if (!inOl){ out += "<ol>"; inOl = true; }
      out += `<li>${inlineFmt(olM[1])}</li>`;
      continue;
    }
    if (!ln.trim()){ closeLists(); continue; }
    closeLists();
    out += `<p>${inlineFmt(ln)}</p>`;
  }
  closeLists();
  out = out.replace(/\x00CODEBLOCK_(\d+)\x00/g, (_, idx) => {
    const b = blocks[Number(idx)];
    return `<div class="code-wrap"><div class="code-bar"><span>${escHtml(b.lang)}</span><button class="msg-act copy-code" data-idx="${idx}">${t("copy")}</button></div><pre><code>${escHtml(b.code)}</code></pre></div>`;
  });
  return { html: out, blocks };
}

function copyTextToClipboard(text){
  const str = String(text ?? "");
  const fallbackCopy = () => {
    try {
      const ta = document.createElement("textarea");
      ta.value = str;
      ta.setAttribute("readonly", "");
      ta.style.cssText = "position:fixed;left:-9999px;top:-9999px;opacity:0;";
      document.body.appendChild(ta);
      ta.focus();
      ta.select();
      ta.setSelectionRange(0, str.length);
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return Boolean(ok);
    } catch {
      return false;
    }
  };
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function" && window.isSecureContext !== false){
    return navigator.clipboard.writeText(str).then(() => true, () => fallbackCopy());
  }
  return Promise.resolve(fallbackCopy());
}

function wireCopyButtons(container, blocks){
  container.querySelectorAll(".copy-code").forEach(btn => {
    btn.onclick = () => {
      const b = blocks[Number(btn.dataset.idx)];
      if (!b) return;
      copyTextToClipboard(b.code).then(ok => {
        if (!ok) return;
        btn.textContent = t("copied");
        setTimeout(() => btn.textContent = t("copy"), 1200);
      });
    };
  });
}
)HTML";

    static constexpr std::string_view kPart3 = R"HTML(function renderSidebar(){
  const list = $("chatList");
  list.innerHTML = "";
  for (const c of chats){
    const item = document.createElement("div");
    item.className = "chat-item" + (c.id === activeChatId ? " active" : "");
    const title = document.createElement("span");
    title.className = "chat-title";
    title.textContent = c.title || (lang === "ko" ? "새 대화" : "New Chat");
    const del = document.createElement("button");
    del.className = "chat-del";
    del.innerHTML = "&times;";
    del.onclick = e => {
      e.stopPropagation();
      reconcileDirectPendingImages();
      const deletingEdited = Boolean(editingState && editingState.chatId === c.id);
      const hadForeignOrphan = Boolean(editingState && editingState.chatId !== c.id && c.id === activeChatId);
      if (hadForeignOrphan && (promptEl.value || pendingSlots.length)){
        preserveRecoveredDraft(promptEl.value, pendingSlots, editingState.chatId, "deleted_edited");
        pendingSlots = [];
        syncPendingImagesFromSlots();
      } else if (deletingEdited || c.id === activeChatId){
        discardSlots(pendingSlots);
        pendingSlots = [];
        syncPendingImagesFromSlots();
      }
      if (deletingEdited || c.id === activeChatId) {
        clearEditMode(deletingEdited || hadForeignOrphan);
      }
      const cd = chatDrafts.get(c.id);
      if (cd && cd.slots) discardSlots(cd.slots);
      chatDrafts.delete(c.id);
      chats = chats.filter(x => x.id !== c.id);
      deleteChatById(c.id);
      if (!chats.length) chats.push(makeChat());
      if (activeChatId === c.id){
        activeChatId = chats[0].id;
        loadComposerDraft(activeChatId);
      }
      saveChats(); renderSidebar(); renderChat();
    };
    item.onclick = () => {
      if (c.id === activeChatId){ $("sidebar").classList.remove("open"); return; }
      reconcileDirectPendingImages();
      const hadForeignOrphan = Boolean(editingState && editingState.chatId !== activeChatId);
      const hadNormalEdit = Boolean(editingState && !hadForeignOrphan && editingState.chatId !== c.id);
      if (hadForeignOrphan && (promptEl.value || pendingSlots.length)){
        preserveRecoveredDraft(promptEl.value, pendingSlots, editingState.chatId, "deleted_edited");
        pendingSlots = [];
        syncPendingImagesFromSlots();
      }
      if (editingState && editingState.chatId !== c.id) clearEditMode(true);
      else if (editingState) clearEditMode(false);
      switchActiveChat(c.id, hadForeignOrphan || hadNormalEdit);
      $("sidebar").classList.remove("open");
      renderSidebar(); renderChat();
    };
    item.appendChild(title);
    item.appendChild(del);
    list.appendChild(item);
  }
}

function buildMsgNode(msg, idx){
  const d = document.createElement("div");
  d.className = "msg " + msg.role;
  const head = document.createElement("div");
  head.className = "msg-head";
  head.innerHTML = `<span>${msg.role === "user" ? (lang==="ko"?"사용자":"User") : (msg.model || serverInfo.model)}</span>`;
  const acts = document.createElement("div");
  acts.className = "msg-actions";
  const cpBtn = document.createElement("button");
  cpBtn.className = "msg-act";
  cpBtn.textContent = t("copy");
  cpBtn.onclick = () => {
    copyTextToClipboard(msg.text || "").then(ok => {
      if (!ok) return;
      cpBtn.textContent = t("copied");
      setTimeout(() => cpBtn.textContent = t("copy"), 1200);
    });
  };
  acts.appendChild(cpBtn);
  if (msg.role === "user"){
    const edBtn = document.createElement("button");
    edBtn.className = "msg-act";
    edBtn.textContent = t("edit");
    edBtn.onclick = () => {
      if (abortCtrl || sendingPending) return;
      const c = activeChat();
      ensureMessageIds(c);
      const targetMsg = c.messages[idx];
      if (!targetMsg || !targetMsg.id) return;
      reconcileDirectPendingImages();
      if (editingState && editingState.chatId !== c.id){
        if (promptEl.value || pendingSlots.length){
          preserveRecoveredDraft(promptEl.value, pendingSlots, editingState.chatId, "deleted_edited");
        }
      } else if (!editingState && (promptEl.value || pendingSlots.length)){
        preserveRecoveredDraft(promptEl.value, pendingSlots, c.id, "displaced");
      } else {
        discardSlots(pendingSlots);
      }
      displaceStoredDraft(c.id, "displaced");
      promptEl.value = targetMsg.text || "";
      pendingSlots = makeSlotsFromUrls(targetMsg.images || []);
      syncPendingImagesFromSlots();
      bumpDraftEpoch();
      renderImageStrip();
      clearImageReadErrorBannerIfClean();
      const baseDiskRev = (c._dirty && typeof c._baseRev === "number") ? c._baseRev : (c.rev || 1);
      const knownIds = c.messages.map(m => m && m.id).filter(Boolean);
      showEditMode(c.id, targetMsg.id, c.rev || 1, idx, targetMsg.text || "", baseDiskRev, knownIds);
      promptEl.focus();
    };
    acts.appendChild(edBtn);
  } else if (idx === activeChat().messages.length - 1){
    const rgBtn = document.createElement("button");
    rgBtn.className = "msg-act";
    rgBtn.textContent = t("regen");
    rgBtn.onclick = async () => {
      if (abortCtrl || sendingPending) return;
      const c = activeChat();
      if (editingState && editingState.chatId === c.id) clearEditMode(false);
      ensureMessageIds(c);
      const lastMsg = c.messages[c.messages.length - 1];
      if (!lastMsg || lastMsg.role !== "assistant") return;
      const regenBaseRev = (c._dirty && typeof c._baseRev === "number") ? c._baseRev : (c.rev || 1);
      runAssistantTurn({ chatId: c.id, replaceMsgId: lastMsg.id, baseRev: regenBaseRev });
    };
    acts.appendChild(rgBtn);
  }
  head.appendChild(acts);
  d.appendChild(head);

  if (msg.images && msg.images.length){
    const imRow = document.createElement("div");
    imRow.className = "msg-imgs";
    for (const src of msg.images){
      const img = document.createElement("img");
      img.src = src;
      imRow.appendChild(img);
    }
    d.appendChild(imRow);
  }

  let thinkDetails = null, thinkBody = null, thinkSum = null;
  if (msg.reasoning){
    thinkDetails = document.createElement("details");
    thinkDetails.className = "think";
    thinkSum = document.createElement("summary");
    thinkSum.textContent = t("thinking") + (msg.thinkSec ? ` (${msg.thinkSec.toFixed(1)}s)` : "");
    thinkBody = document.createElement("div");
    thinkBody.className = "think-body";
    thinkBody.textContent = msg.reasoning;
    thinkDetails.appendChild(thinkSum);
    thinkDetails.appendChild(thinkBody);
    d.appendChild(thinkDetails);
  }

  const body = document.createElement("div");
  body.className = "md";
  if (msg.role === "assistant"){
    const r = renderMarkdown(msg.text || "");
    body.innerHTML = r.html;
    wireCopyButtons(body, r.blocks);
  } else {
    body.style.whiteSpace = "pre-wrap";
    body.textContent = msg.text || "";
  }
  d.appendChild(body);

  if (msg.tool_calls && msg.tool_calls.length){
    for (const tc of msg.tool_calls){
      const tcEl = document.createElement("div");
      tcEl.className = "toolcall";
      tcEl.textContent = "tool_call: " + (tc.function ? tc.function.name + "(" + tc.function.arguments + ")" : JSON.stringify(tc));
      d.appendChild(tcEl);
    }
  }

  if (msg.meta){
    const m = document.createElement("div");
    m.className = "meta";
    m.innerHTML =
      `<span><b>${msg.meta.toks.toFixed(1)} tok/s</b></span>` +
      `<span>E[&tau;] = <b>${msg.meta.tau.toFixed(2)}</b></span>` +
      `<span>TTFT = <b>${msg.meta.ttft.toFixed(0)} ms</b></span>` +
      `<span class="${msg.meta.cached>0?'hit':''}">KV: <b>${msg.meta.cached}/${msg.meta.prompt}</b></span>`;
    d.appendChild(m);
  }
  return { wrap: d, body, thinkDetails, thinkBody, thinkSum };
}

function renderChat(){
  chatEl.innerHTML = "";
  const c = activeChat();
  if (!c.messages.length){
    chatEl.innerHTML = `<div class="empty"><h2>${t("emptyTitle")}</h2><p>${t("emptyDesc")}</p></div>`;
    return;
  }
  c.messages.forEach((m, i) => chatEl.appendChild(buildMsgNode(m, i).wrap));
  chatEl.scrollTop = chatEl.scrollHeight;
}

function renderImageStrip(){
  const strip = $("imgStrip");
  strip.innerHTML = "";
  pendingSlots.sort((a, b) => a.seq - b.seq);
  pendingSlots.forEach(slot => {
    if (!slot) return;
    const box = document.createElement("div");
    box.className = "img-thumb" + (slot.status === "error" ? " img-err" : (slot.status === "pending" ? " img-loading" : ""));
    box.dataset.status = slot.status;
    box.dataset.seq = String(slot.seq);
    if (slot.status === "ready" && slot.dataUrl){
      const img = document.createElement("img");
      img.src = slot.dataUrl;
      box.appendChild(img);
    } else {
      const lbl = document.createElement("span");
      lbl.className = "img-status";
      lbl.textContent = slot.status === "error"
        ? (lang === "ko" ? "읽기 실패" : "Read failed")
        : (lang === "ko" ? "읽는 중..." : "Loading...");
      box.appendChild(lbl);
    }
    const rm = document.createElement("button");
    rm.className = "img-rm";
    rm.dataset.status = slot.status;
    rm.dataset.seq = String(slot.seq);
    rm.innerHTML = "&times;";
    rm.onclick = () => {
      slot.discarded = true;
      pendingSlots = pendingSlots.filter(s => s !== slot);
      syncPendingImagesFromSlots();
      bumpDraftEpoch();
      renderImageStrip();
      clearImageReadErrorBannerIfClean();
    };
    box.appendChild(rm);
    strip.appendChild(box);
  });
}

function addImageFiles(files){
  reconcileDirectPendingImages();
  for (const f of files){
    if (!f || !f.type.startsWith("image/")) continue;
    bumpDraftEpoch();
    let done = false;
    let resolveRead;
    const promise = new Promise(res => { resolveRead = res; });
    const slot = {
      seq: ++attachFileSeq,
      status: "pending",
      dataUrl: null,
      name: f.name || "",
      promise,
      discarded: false,
      submitted: false
    };
    pendingSlots.push(slot);
    renderImageStrip();
    const r = new FileReader();
    const onFail = () => {
      if (done) return;
      done = true;
      slot.status = "error";
      slot.dataUrl = null;
      syncSlotOwner(slot);
      resolveRead({ ok: false, slot });
    };
    r.onload = () => {
      if (done) return;
      done = true;
      slot.dataUrl = r.result;
      slot.status = "ready";
      syncSlotOwner(slot);
      resolveRead({ ok: true, slot });
    };
    r.onerror = onFail;
    r.onabort = onFail;
    try {
      r.readAsDataURL(f);
    } catch (e) {
      onFail();
    }
  }
}

function authHeaders(){
  const h = { "Content-Type": "application/json" };
  const k = ($("apiKey").value || "").trim();
  if (k) h["Authorization"] = "Bearer " + k;
  return h;
}
)HTML";

    static constexpr std::string_view kPart4 = R"HTML(const API_KEY_STORAGE = "cx_api_key";
function updateAuthBannerText(){
  const pt = $("authPromptTxt"), btn = $("authKeyApplyBtn");
  if (pt) pt.textContent = lang === "ko" ? "API 키가 필요합니다 — 서버 API 키를 입력하세요:" : "API key required — enter server API key:";
  if (btn) btn.textContent = lang === "ko" ? "적용" : "Apply";
}
function showAuthBanner(show){
  const b = $("authBanner");
  if (!b) return;
  updateAuthBannerText();
  if (show) b.classList.add("show");
  else b.classList.remove("show");
}
function loadSavedApiKey(){
  try {
    const saved = sessionStorage.getItem(API_KEY_STORAGE) || "";
    if ($("apiKey")) $("apiKey").value = saved;
    if ($("authKeyInput")) $("authKeyInput").value = saved;
  } catch {}
}
function setApiKeyValue(val, repoll = true){
  const k = String(val || "").trim();
  if ($("apiKey") && $("apiKey").value !== k) $("apiKey").value = k;
  if ($("authKeyInput") && $("authKeyInput").value !== k) $("authKeyInput").value = k;
  try {
    if (k) sessionStorage.setItem(API_KEY_STORAGE, k);
    else sessionStorage.removeItem(API_KEY_STORAGE);
  } catch {}
  if (repoll) pollStatus();
}
function mergeToolCallDelta(list, tc){
  if (!tc || typeof tc !== "object") return;
  const idx = (Number.isInteger(tc.index) && tc.index >= 0) ? tc.index : list.length;
  while (list.length <= idx){
    list.push({ id: "", type: "function", function: { name: "", arguments: "" } });
  }
  const cur = list[idx];
  if (tc.id) cur.id = tc.id;
  if (tc.type) cur.type = tc.type;
  if (tc.function && typeof tc.function === "object"){
    if (!cur.function) cur.function = { name: "", arguments: "" };
    if (typeof tc.function.name === "string") cur.function.name += tc.function.name;
    if (typeof tc.function.arguments === "string") cur.function.arguments += tc.function.arguments;
  }
}

async function pollStatus(){
  try {
    const r = await fetch("/health");
    const d = await r.json();
    const pill = $("statusPill"), txt = $("statusTxt"), banner = $("loadBanner");
    if (r.status === 503 || d.status === "loading" || d.status === "swapping"){
      serverInfo = { ...serverInfo, loaded: false, model: d.model || serverInfo.model };
      loadedModels = new Set();
      pill.className = "pill warn";
      txt.textContent = d.status === "swapping" ? "swapping..." : "loading...";
      banner.textContent = t("loadingModel") + (d.model ? " (" + d.model + ")" : "");
      banner.classList.add("show");
      // Still populate model selector from /v1/models even while 503/loading!
      try {
        const mr = await fetch("/v1/models", { headers: authHeaders() });
        if (mr.status === 401){
          showAuthBanner(true);
        } else if (mr.ok){
          showAuthBanner(false);
          const md = await mr.json();
          const ms = $("modelSelect");
          const curVal = ms.value || d.model;
          ms.innerHTML = "";
          for (const m of (md.data || [])){
            if (m.loaded) loadedModels.add(m.id);
            const opt = document.createElement("option");
            opt.value = m.id;
            opt.textContent = (m.loaded ? "* " : "") + m.id;
            if (m.id === curVal || (!curVal && m.loaded)) opt.selected = true;
            ms.appendChild(opt);
          }
        }
      } catch {}
      return;
    }
    banner.classList.remove("show");
    serverInfo = d;
    loadedModels = new Set();
    if (d.loaded !== false && d.model) loadedModels.add(d.model);
    pill.className = "pill ok";
    txt.textContent = d.loaded === false ? "idle" : ((d.drafter ? "Spec " : "") + (d.kv_mode || t("ready")));
    if (Number.isFinite(d.max_context) && d.max_context > 0) $("maxTok").max = String(d.max_context);
    if (Number.isFinite(d.default_max_tokens) && d.default_max_tokens > 0 && !$("maxTok").dataset.touched){
      const cap = (Number.isFinite(d.max_context) && d.max_context > 0) ? Math.min(d.default_max_tokens, Math.max(16, d.max_context - 64)) : d.default_max_tokens;
      $("maxTok").value = String(cap);
    }
    $("attachBtn").style.display = (d.vision === false) ? "none" : "inline-flex";
    let authNeeded = false;
    const ms = $("modelSelect");
    const mr = await fetch("/v1/models", { headers: authHeaders() });
    if (mr.status === 401){
      authNeeded = true;
    } else if (mr.ok){
      const md = await mr.json();
      const curVal = ms.value || d.model;
      ms.innerHTML = "";
      for (const m of (md.data || [])){
        if (m.loaded) loadedModels.add(m.id);
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = (m.loaded ? "* " : "") + m.id;
        if (m.id === curVal || (!curVal && m.loaded)) opt.selected = true;
        ms.appendChild(opt);
      }
      if (!ms.options.length && d.model){
        const opt = document.createElement("option");
        opt.value = d.model; opt.textContent = d.model; ms.appendChild(opt);
      }
    }
    let actSlots = Number.isFinite(d.active_slots) ? d.active_slots : 0;
    let maxSlots = Number.isFinite(d.max_slots) && d.max_slots > 0 ? d.max_slots : 1;
    let kvPct = Number.isFinite(d.kv_used_pct) ? Math.min(100, Math.max(0, Math.round(d.kv_used_pct))) : 0;
    let hasSlotTelemetry = Number.isFinite(d.kv_used_pct) || Number.isFinite(d.max_slots);
    const sr = await fetch("/slots", { headers: authHeaders() });
    if (sr.status === 401){
      authNeeded = true;
    } else if (sr.ok){
      const sd = await sr.json();
      if (Array.isArray(sd)){
        actSlots = sd.filter(s => s && (s.is_processing || s.active || s.state === "decoding" || s.state === "prefilling")).length;
        maxSlots = sd.length || maxSlots;
        if (!Number.isFinite(d.kv_used_pct) && maxSlots > 0){
          kvPct = Math.min(100, Math.round(actSlots * 100 / maxSlots));
        }
      } else if (sd && typeof sd === "object"){
        const kp = sd.kv_pool || {};
        const tot = kp.total_pages || 0;
        const used = (kp.active_pinned_pages || 0) + (kp.cached_evictable_pages || 0);
        if (tot > 0){
          kvPct = Math.min(100, Math.round(used * 100 / tot));
        } else if (Number.isFinite(sd.kv_used_pct)){
          kvPct = Math.min(100, Math.max(0, Math.round(sd.kv_used_pct)));
        }
        if (sd.telemetry && Number.isFinite(sd.telemetry.active_slots)) actSlots = sd.telemetry.active_slots;
        else if (Number.isFinite(sd.active_slots)) actSlots = sd.active_slots;
        else if (Array.isArray(sd.slots)) actSlots = sd.slots.filter(s => s && (s.is_processing || s.active)).length;
        if (Number.isFinite(sd.max_slots) && sd.max_slots > 0) maxSlots = sd.max_slots;
        else if (Array.isArray(sd.slots) && sd.slots.length) maxSlots = sd.slots.length;
      }
      hasSlotTelemetry = true;
    }
    showAuthBanner(authNeeded);
    if (hasSlotTelemetry){
      $("kvTxt").textContent = `S:${actSlots}/${maxSlots} KV:${kvPct}%`;
      $("kvFill").style.width = kvPct + "%";
    }
  } catch {
    $("statusPill").className = "pill err";
    $("statusTxt").textContent = t("offline");
  }
}
)HTML";

    static constexpr std::string_view kPart4a = R"HTML(async function runAssistantTurn(opts){
  if (abortCtrl) return;
  const replaceMsgId = (opts && opts.replaceMsgId) || "";
  const pinnedChatId = (opts && opts.chatId) || "";
  const pinnedUserMsgId = (opts && opts.userMsgId) || "";
  const preStorageWarn = Boolean(opts && opts.storageWarn);
  const pinnedSendToken = (opts && typeof opts.sendToken === "number") ? opts.sendToken : 0;
  const turnChatId = pinnedChatId || activeChatId;
  const deletedPre = readJsonKey(CHAT_DEL_KEY, {});
  const releaseOwnedSend = () => {
    if (pinnedSendToken && activeSendToken === pinnedSendToken){
      sendingPending = false;
      activeSendToken = 0;
    }
  };
  if (!turnChatId || deletedPre[turnChatId]){ releaseOwnedSend(); return; }
  const c = pinnedChatId ? chats.find(x => x && x.id === pinnedChatId) : activeChat();
  if (!c){ releaseOwnedSend(); return; }
  ensureMessageIds(c);
  if (pinnedUserMsgId && !c.messages.some(m => m && m.id === pinnedUserMsgId)){ releaseOwnedSend(); return; }

  const apiMessages = [];
  const sys = ($("sysPrompt").value || "").trim();
  if (sys) apiMessages.push({ role: "system", content: sys });
  const replayMode = ($("reasonReplaySel") && $("reasonReplaySel").value) || "last-turn";
  const histSlice = [];
  for (const m of c.messages){
    if (replaceMsgId && m.id === replaceMsgId) break;
    histSlice.push(m);
    if (pinnedUserMsgId && m.id === pinnedUserMsgId) break;
  }
  let lastAsstIdx = -1;
  for (let i = histSlice.length - 1; i >= 0; i--){
    if (histSlice[i] && histSlice[i].role === "assistant"){ lastAsstIdx = i; break; }
  }
  for (let i = 0; i < histSlice.length; i++){
    const m = histSlice[i];
    if (m.role === "user" && m.images && m.images.length){
      const parts = m.images.map(u => ({ type: "image_url", image_url: { url: u } }));
      if (m.text) parts.push({ type: "text", text: m.text });
      apiMessages.push({ role: "user", content: parts });
    } else {
      const o = { role: m.role, content: m.text || "" };
      const keepReasoning = Boolean(m.reasoning) && (
        replayMode === "all" ||
        (replayMode === "last-turn" && (i === lastAsstIdx || (m.tool_calls && m.tool_calls.length)))
      );
      if (keepReasoning) o.reasoning_content = m.reasoning;
      if (m.tool_calls && m.tool_calls.length) o.tool_calls = m.tool_calls;
      apiMessages.push(o);
    }
  }

  const selectedModel = $("modelSelect").value || serverInfo.model || "";
  const chosenModel = selectedModel || "default";
  const turnBaseRev = (opts && typeof opts.baseRev === "number") ? opts.baseRev : ((c._dirty && typeof c._baseRev === "number") ? c._baseRev : (c.rev || 1));
  const turnMsgId = makeMsgId();
  let parentUserMsgId = pinnedUserMsgId;
  if (!parentUserMsgId && replaceMsgId){
    const oldIdx = c.messages.findIndex(m => m && m.id === replaceMsgId);
    if (oldIdx >= 0 && c.messages[oldIdx].parentUserMsgId){
      parentUserMsgId = c.messages[oldIdx].parentUserMsgId;
    } else {
      const start = oldIdx >= 0 ? oldIdx - 1 : c.messages.length - 1;
      for (let i = start; i >= 0; i--){
        if (c.messages[i] && c.messages[i].role === "user" && c.messages[i].id){ parentUserMsgId = c.messages[i].id; break; }
      }
    }
  }
  if (!parentUserMsgId){
    for (let i = c.messages.length - 1; i >= 0; i--){
      if (replaceMsgId && c.messages[i] && c.messages[i].id === replaceMsgId) continue;
      if (c.messages[i] && c.messages[i].role === "user" && c.messages[i].id){ parentUserMsgId = c.messages[i].id; break; }
    }
  }
  const aMsg = { id: turnMsgId, parentUserMsgId, role: "assistant", model: chosenModel, text: "", reasoning: "", tool_calls: [], thinkSec: 0, meta: null };
  const isViewingTurn = () => activeChatId === turnChatId;
  let wrap = null, bodyEl = null;
  if (replaceMsgId){
    if (isViewingTurn()){
      renderChat();
      const oldNodes = chatEl.querySelectorAll(".msg.assistant");
      if (oldNodes.length) oldNodes[oldNodes.length - 1].style.opacity = "0.45";
      const nodeObj = buildMsgNode(aMsg, c.messages.length);
      wrap = nodeObj.wrap;
      bodyEl = nodeObj.body;
      chatEl.appendChild(wrap);
      chatEl.scrollTop = chatEl.scrollHeight;
    }
  } else {
    c.messages.push(aMsg);
    if (isViewingTurn()){
      renderChat();
      const nodes = chatEl.querySelectorAll(".msg.assistant");
      wrap = nodes[nodes.length - 1];
      bodyEl = wrap ? wrap.querySelector(".md") : null;
    }
  }
  let thinkDetails = null, thinkBody = null, thinkSum = null;
  let thinkT0 = 0;
  let turnOk = false;
  let turnFailed = false;
  let turnAborted = false;
  let turnErrMsg = "";
  let sawDone = false;
  let sawFinishReason = false;
  let finishReason = "";

  const myToken = ++activeTurnToken;
  const myAbort = new AbortController();
  abortCtrl = myAbort;
  releaseOwnedSend();
  activeTurnState = { chatId: turnChatId, msgId: turnMsgId, baseRev: turnBaseRev };
  sendBtn.textContent = t("stop");
  sendBtn.className = "danger";

  try {
    // Auto-load selected unloaded model (even if its actual catalog ID is literally "default"!) before posting chat.
    const needsLoad = Boolean(selectedModel && (serverInfo.loaded === false || !loadedModels.has(selectedModel)));
    if (needsLoad){
      $("loadBanner").textContent = t("loadingModel") + " (" + chosenModel + ")";
      $("loadBanner").classList.add("show");
      const lr = await fetch("/v1/models/load", {
        method: "POST", headers: authHeaders(),
        body: JSON.stringify({ model: chosenModel }), signal: myAbort.signal
      });
      if (lr.status === 401) showAuthBanner(true);
      if (!lr.ok && lr.status !== 501){
        turnFailed = true;
        turnErrMsg = `HTTP ${lr.status}: ` + await lr.text();
        if (!replaceMsgId){ aMsg.text = turnErrMsg; if (bodyEl && isViewingTurn()) bodyEl.textContent = aMsg.text; }
        return;
      }
      await pollStatus();
    }
    const reqBody = {
      model: chosenModel,
      messages: apiMessages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: parseFloat($("temp").value || "0"),
      top_p: parseFloat($("topP").value || "1"),
      top_k: parseInt($("topK").value || "0", 10),
      min_p: parseFloat($("minP").value || "0"),
      repeat_penalty: parseFloat($("repPen").value || "1"),
      reasoning_effort: $("reasonSel").value || "auto"
    };
    const parsedMaxTok = parseInt($("maxTok").value || "", 10);
    if (Number.isFinite(parsedMaxTok) && parsedMaxTok >= 1) reqBody.max_tokens = parsedMaxTok;
    const seedStr = ($("seedBox").value || "").trim();
    if (seedStr !== "") reqBody.seed = parseInt(seedStr, 10);
    const rawSchema = ($("schemaBox").value || "").trim();
    if (rawSchema){
      reqBody.response_format = { type: "json_schema", json_schema: { name: "custom", strict: true, schema: JSON.parse(rawSchema) } };
    }

    const resp = await fetch("/v1/chat/completions", {
      method: "POST", headers: authHeaders(), body: JSON.stringify(reqBody), signal: myAbort.signal
    });
    if (resp.status === 401) showAuthBanner(true);
    if (!resp.ok){
      turnFailed = true;
      turnErrMsg = `HTTP ${resp.status}: ` + await resp.text();
      if (!replaceMsgId){ aMsg.text = turnErrMsg; if (bodyEl && isViewingTurn()) bodyEl.textContent = aMsg.text; }
      return;
    }
    clearUiErrorBanner("turnErr");
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "", finalMeta = null, finalUsage = null, renderTick = 0;
    const paintMd = () => {
      if (!bodyEl || !isViewingTurn()) return;
      const r = renderMarkdown(aMsg.text);
      bodyEl.innerHTML = r.html;
      wireCopyButtons(bodyEl, r.blocks);
      chatEl.scrollTop = chatEl.scrollHeight;
    };
    const processFrame = (frame) => {
      for (const line of frame.split("\n")){
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]"){ sawDone = true; continue; }
        const ev = JSON.parse(payload);
        if (ev.error){
          throw new Error((ev.error && ev.error.message) ? ev.error.message : JSON.stringify(ev.error));
        }
        if (ev.choices && ev.choices.length){
          const ch0 = ev.choices[0];
          const fr = ch0.finish_reason;
          if (typeof fr === "string" && fr.length > 0){
            finishReason = fr;
            sawFinishReason = (fr !== "cancelled" && fr !== "error");
          }
          const delta = ch0.delta || {};
          if (delta.reasoning_content){
            if (!thinkDetails && wrap && bodyEl && isViewingTurn()){
              thinkT0 = performance.now();
              thinkDetails = document.createElement("details");
              thinkDetails.className = "think";
              thinkDetails.open = true;
              thinkSum = document.createElement("summary");
              thinkBody = document.createElement("div");
              thinkBody.className = "think-body";
              thinkDetails.appendChild(thinkSum);
              thinkDetails.appendChild(thinkBody);
              wrap.insertBefore(thinkDetails, bodyEl);
            } else if (!thinkT0){
              thinkT0 = performance.now();
            }
            aMsg.reasoning += delta.reasoning_content;
            aMsg.thinkSec = (performance.now() - thinkT0) / 1000;
            if (thinkSum && thinkBody && isViewingTurn()){
              thinkSum.textContent = `${t("thinking")} (${aMsg.thinkSec.toFixed(1)}s)`;
              thinkBody.textContent = aMsg.reasoning;
            }
          }
          if (delta.content){
            if (thinkDetails && thinkDetails.open && !aMsg.text) thinkDetails.open = false;
            aMsg.text += delta.content;
            const now = performance.now();
            if (now - renderTick > 45){ renderTick = now; paintMd(); }
          }
          if (delta.tool_calls && delta.tool_calls.length){
            for (const tc of delta.tool_calls) mergeToolCallDelta(aMsg.tool_calls, tc);
          }
        }
        const evMeta = ev.meta_info || (ev.usage && ev.usage.vx);
        if (evMeta) finalMeta = evMeta;
        if (ev.usage) finalUsage = ev.usage;
      }
    };
    while (true){
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1){
        const frame = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        if (frame) processFrame(frame);
      }
    }
    if (buf.trim()) processFrame(buf.trim());
    paintMd();
    if (finalMeta || finalUsage){
      const fm = finalMeta || {};
      const fu = finalUsage || {};
      const cached = (fu.prompt_tokens_details && fu.prompt_tokens_details.cached_tokens) || fm.reused_prefix_tokens || 0;
      const compTok = Number(fu.completion_tokens || 0);
      const wins = Number(fm.windows || 0);
      const toks = Number(fm.decode_tok_per_s || fm.decode_tok_s || 0);
      const tau = (Number.isFinite(fm.spec_accept_length) && fm.spec_accept_length > 0)
        ? fm.spec_accept_length
        : (wins > 0 && compTok > 0 ? Math.max(1, compTok / wins) : 1);
      const ttft = Number(fm.prefill_ms || fm.ttft_ms || 0);
      aMsg.meta = { toks, tau, ttft, cached, prompt: Number(fu.prompt_tokens || 0) };
    }
    if (myAbort.signal.aborted) turnAborted = true;
    // R5/R6 P0-1: Require strict final answer content (non-empty text or completed tool call) AND clean finish_reason
    // before replacing an existing regenerated assistant answer (never replace on reasoning-only stop/length or error/content_filter)!
    const hasToolCalls = Boolean(aMsg.tool_calls && aMsg.tool_calls.some(tc => {
      if (!tc) return false;
      const fn = tc.function || tc;
      const name = (fn && typeof fn.name === "string") ? fn.name.trim() : "";
      if (!name) return false;
      if (finishReason === "length"){
        const rawArgs = (fn && typeof fn.arguments === "string") ? fn.arguments.trim() : "";
        if (!rawArgs) return false;
        try { JSON.parse(rawArgs); return true; } catch { return false; }
      }
      return true;
    }));
    const hasFinalOutput = Boolean((aMsg.text || "").trim().length > 0 || hasToolCalls);
    const hasReasoning = Boolean((aMsg.reasoning || "").trim().length > 0);
    if (!turnFailed && !turnAborted && sawDone && sawFinishReason &&
        finishReason !== "error" && finishReason !== "content_filter" && hasFinalOutput){
      turnOk = true;
    } else if (!turnAborted && !turnErrMsg){
      if (!hasFinalOutput && hasReasoning){
        turnErrMsg = "[Error: No final answer produced after reasoning; previous answer preserved]";
      } else if (!hasFinalOutput){
        turnErrMsg = "[Error: Empty response]";
      } else {
        turnErrMsg = "[Error: Incomplete SSE stream]";
      }
    }
  } catch (e){
    if (e && e.name === "AbortError"){
      turnAborted = true;
    } else {
      turnFailed = true;
      turnErrMsg = `[Error: ${e.message}]`;
      if (!replaceMsgId) aMsg.text += `\n${turnErrMsg}`;
    }
  } finally {
    if (activeTurnToken === myToken){
      abortCtrl = null;
      activeTurnState = null;
      releaseOwnedSend();
      sendBtn.textContent = t("send");
      sendBtn.className = "";
    }
    const deletedNow = readJsonKey(CHAT_DEL_KEY, {});
    const chatDeleted = Boolean(deletedNow[turnChatId]);
    let savedOk = true;
    if (replaceMsgId){
      if (turnOk && !chatDeleted){
        const targetChat = chats.find(x => x && x.id === turnChatId) || c;
        ensureMessageIds(targetChat);
        const repIdx = targetChat.messages.findIndex(m => m && m.id === replaceMsgId);
        if (repIdx >= 0) targetChat.messages[repIdx] = aMsg;
        else targetChat.messages.push(aMsg);
        targetChat.deletedMsgIds[replaceMsgId] = Date.now();
        targetChat._baseRev = turnBaseRev;
        touchChat(targetChat);
        savedOk = await saveChats(targetChat, turnBaseRev, turnMsgId);
      }
      renderSidebar(); renderChat();
      if (!turnOk && turnErrMsg){
        showUiErrorBanner(turnErrMsg, "turnErr");
      } else if (savedOk && !preStorageWarn){
        pollStatus();
      }
    } else {
      if (!chatDeleted){
        const targetChat = chats.find(x => x && x.id === turnChatId) || c;
        ensureMessageIds(targetChat);
        const exIdx = targetChat.messages.findIndex(m => m && m.id === turnMsgId);
        if (exIdx >= 0) targetChat.messages[exIdx] = aMsg;
        else targetChat.messages.push(aMsg);
        targetChat._baseRev = turnBaseRev;
        touchChat(targetChat);
        savedOk = await saveChats(targetChat, turnBaseRev, turnMsgId);
      }
      renderSidebar(); renderChat();
      if (savedOk && !preStorageWarn) pollStatus();
    }
    promptEl.focus();
  }
}
)HTML";

    static constexpr std::string_view kPart4b = R"HTML(async function sendOrStop(){
  if (abortCtrl){ abortCtrl.abort(); return; }
  // R5 P1-2: Synchronous pre-await guard prevents duplicate submits while awaiting storage lock!
  if (sendingPending) return;
  reconcileDirectPendingImages();
  const text = promptEl.value.trim();
  // R5 P1-3: NEVER submit a foreign or orphaned edit draft onto a different active chat!
  if (editingState && (editingState.orphaned || editingState.chatId !== activeChatId)){
    showEditConflictBanner(Boolean(editingState.orphaned));
    return;
  }
  // R12 P1-1: Block send BEFORE mutating composer or edit history if ANY attachment slot already failed!
  if (pendingSlots.some(s => s && s.status === "error")){
    showImageReadErrorBanner();
    return;
  }
  if (!text && !pendingSlots.length) return;
  // R4 P1-4 + R5 P1-2 + R6 P1-1/P1-2 + R11/R12: Pin target chat, edit state, and unified ordered slots
  // synchronously BEFORE any await!
  const initChat = activeChat();
  if (!initChat || !initChat.id) return;
  ensureMessageIds(initChat);
  const targetChatId = initChat.id;
  const pendingEdit = (editingState && editingState.chatId === targetChatId) ? { ...editingState } : null;
  const capturedPromptRaw = promptEl.value;
  pendingSlots.sort((a, b) => a.seq - b.seq);
  const submittedSlots = pendingSlots.slice();
  for (const s of submittedSlots) s.submitted = true;
  const uMsgId = makeMsgId();
  const localBaseRev = (initChat._dirty && typeof initChat._baseRev === "number") ? initChat._baseRev : (initChat.rev || 0);

  const mySendToken = ++sendTokenSeq;
  activeSendToken = mySendToken;
  sendingPending = true;

  // Transfer ownership of submitted text, ordered slots & pending edit state synchronously before awaiting FileReaders/storage lock!
  if (pendingEdit) clearEditMode(false);
  promptEl.value = "";
  promptEl.style.height = "auto";
  pendingSlots = [];
  syncPendingImagesFromSlots();
  chatDrafts.delete(targetChatId);
  bumpDraftEpoch();
  renderImageStrip();

  const restoreSubmittedDraft = (reason) => {
    for (const s of submittedSlots) s.submitted = false;
    submittedSlots.sort((a, b) => a.seq - b.seq);
    // R7 P1-1 & P1-2 + R11/R12: Restore directly into #promptBox ONLY when the same chat is STILL active,
    // was NOT deleted, and the user has NOT typed a newer draft or attached/started reading any image!
    const isDeleted = (reason === "deleted" || reason === "deleted_edited");
    if (!isDeleted && activeChatId === targetChatId && !composerHasDraftOrReads()){
      promptEl.value = capturedPromptRaw;
      promptEl.style.height = "auto";
      pendingSlots = submittedSlots.slice();
      syncPendingImagesFromSlots();
      bumpDraftEpoch();
      renderImageStrip();
      if (reason === "read_error" && pendingEdit && chats.some(c => c && c.id === targetChatId)){
        showEditMode(pendingEdit.chatId, pendingEdit.msgId, pendingEdit.baseRev, pendingEdit.displayIdx, pendingEdit.origText, pendingEdit.baseDiskRev, pendingEdit.knownMsgIds);
      }
      return;
    }
    preserveRecoveredDraft(capturedPromptRaw, submittedSlots, targetChatId, reason);
  };

  try {
    const inFlightSlots = submittedSlots.filter(s => s && s.status === "pending" && s.promise);
    if (inFlightSlots.length){
      await Promise.all(inFlightSlots.map(s => s.promise));
    }
    submittedSlots.sort((a, b) => a.seq - b.seq);
    const anyReadFailed = submittedSlots.some(s => s && s.status === "error");
    const imgsCopy = readyUrlsFromSlots(submittedSlots);
    if (anyReadFailed || (!text && !imgsCopy.length)){
      if (capturedPromptRaw || submittedSlots.length) restoreSubmittedDraft("read_error");
      showImageReadErrorBanner();
      return;
    }
    const commitRes = await withStorageLock(() => {
      migrateLegacyIfNeededSync();
      const deleted = readJsonKey(CHAT_DEL_KEY, {});
      if (deleted[targetChatId]){
        syncFromStorageSync();
        if (pendingEdit && editingState && editingState.chatId === targetChatId) editingState.orphaned = true;
        return { ok: false, reason: pendingEdit ? "deleted_edited" : "deleted" };
      }
      const disk = readJsonKey(CHAT_KEY_PFX + targetChatId, null);
      const memChat = chats.find(x => x && x.id === targetChatId) || initChat;
      // R5 P1-1: Merge _dirty unsaved in-memory turns (e.g. after QuotaExceededError) with latest disk record!
      const baseChat = buildEffectiveChat(disk, memChat);
      const baseRev = disk ? (disk.rev || 1) : (baseChat.rev || 1);

      if (pendingEdit){
        const editIdx = baseChat.messages.findIndex(m => m && m.id === pendingEdit.msgId);
        const diskRev = disk ? (disk.rev || 1) : (memChat.rev || 1);
        // R6 P0-1: Always compare disk.rev against immutable pinned baseDiskRev captured at edit-start
        // (NEVER mutable memChat._baseRev!), and also reject if unseen remote messages appeared in tail!
        const pinnedDiskRev = (typeof pendingEdit.baseDiskRev === "number") ? pendingEdit.baseDiskRev : pendingEdit.baseRev;
        const knownSet = Array.isArray(pendingEdit.knownMsgIds) ? new Set(pendingEdit.knownMsgIds) : null;
        const hasUnseenTail = Boolean(knownSet && editIdx >= 0 &&
          baseChat.messages.slice(editIdx).some(m => m && m.id && !knownSet.has(m.id)));
        const remoteChanged = Boolean(disk && diskRev !== pinnedDiskRev) || hasUnseenTail;
        if (editIdx < 0 || remoteChanged){
          syncFromStorageSync();
          return { ok: false, reason: "edit_conflict" };
        }
        const delTs = Date.now();
        const prefixUserIds = new Set();
        for (let i = 0; i < editIdx; i++){
          if (baseChat.messages[i] && baseChat.messages[i].role === "user" && baseChat.messages[i].id){
            prefixUserIds.add(baseChat.messages[i].id);
          }
        }
        const kept = baseChat.messages.slice(0, editIdx);
        for (let i = editIdx; i < baseChat.messages.length; i++){
          const m = baseChat.messages[i];
          if (!m) continue;
          if (m.role === "assistant" && m.parentUserMsgId && prefixUserIds.has(m.parentUserMsgId)){
            kept.push(m);
          } else if (m.id){
            baseChat.deletedMsgIds[m.id] = delTs;
          }
        }
        baseChat.messages = kept;
      }

      if (!baseChat.title) baseChat.title = (text || "Image chat").slice(0, 34);
      baseChat.messages.push({ id: uMsgId, role: "user", text, images: imgsCopy });
      baseChat._baseRev = disk ? baseRev : localBaseRev;
      touchChat(baseChat);
      const nextRec = mergeTwoChats(disk, baseChat, baseChat._baseRev, uMsgId);

      // R5 P1-4: On localStorage QuotaExceededError (e.g., large image attachment > 5 MiB browser storage),
      // keep existing disk history untouched, keep the full turn in memory with _dirty=true, show persistent
      // warning banner, and STILL proceed to runAssistantTurn() so inference succeeds!
      let storageFull = false;
      try {
        localStorage.setItem(CHAT_KEY_PFX + targetChatId, JSON.stringify(nextRec));
      } catch (we) {
        storageFull = true;
      }

      const updatedChat = storageFull
        ? { ...nextRec, _baseRev: disk ? (disk.rev || 1) : localBaseRev, _dirty: true, _saveFailed: true }
        : { ...nextRec, _baseRev: nextRec.rev, _dirty: false, _saveFailed: false };
      const liveIdx = chats.findIndex(x => x && x.id === targetChatId);
      if (liveIdx >= 0) chats[liveIdx] = updatedChat;
      else chats.unshift(updatedChat);

      const needsPersist = [];
      const merged = mergeChatLists(chats, loadChatsFromStorage(), deleted, activeTurnState, needsPersist);
      for (const rec of needsPersist){
        if (rec && rec.id && !deleted[rec.id]){
          try {
            localStorage.setItem(CHAT_KEY_PFX + rec.id, JSON.stringify(sanitizeChatForDisk(rec)));
            rec._baseRev = rec.rev;
            rec._dirty = false;
            rec._saveFailed = false;
          } catch (we) {
            rec._saveFailed = true;
            storageFull = true;
          }
        }
      }
      chats = merged.length ? merged : [makeChat()];
      try {
        localStorage.setItem(CHAT_ORDER_KEY, JSON.stringify(chats.map(x => x.id)));
      } catch (we) {
        storageFull = true;
      }
      if (storageFull) showStorageFullWarning();
      else clearStorageWarningIfClean();
      return {
        ok: true,
        storageFull,
        chatId: targetChatId,
        userMsgId: uMsgId,
        baseRev: updatedChat._baseRev
      };
    });

    if (!commitRes || !commitRes.ok){
      if (commitRes && commitRes.reason === "edit_conflict"){
        clearEditMode(false);
        restoreSubmittedDraft("edit_conflict");
        renderSidebar(); renderChat();
        showUiErrorBanner(lang === "ko"
          ? "편집 취소: 다른 탭에서 대화가 갱신되었습니다. 작성 중인 초안은 유지되었습니다."
          : "Edit canceled: this chat changed in another tab. Your draft was preserved.", "editConflict");
      } else if (commitRes && commitRes.reason === "deleted_edited"){
        if (editingState && editingState.chatId === targetChatId){
          reconcileDirectPendingImages();
          if (promptEl.value || pendingSlots.length){
            preserveRecoveredDraft(promptEl.value, pendingSlots, targetChatId, "deleted");
            pendingSlots = [];
            syncPendingImagesFromSlots();
          }
          clearEditMode(false);
          loadComposerDraft(activeChatId);
        }
        restoreSubmittedDraft("deleted_edited");
        renderSidebar(); renderChat();
      } else if (commitRes && commitRes.reason === "deleted"){
        restoreSubmittedDraft("deleted");
        renderSidebar(); renderChat();
      }
      return;
    }

    if (pendingEdit && editingState && editingState.chatId === targetChatId) clearEditMode(false);
    renderSidebar(); renderChat();
    await runAssistantTurn({
      chatId: commitRes.chatId,
      userMsgId: commitRes.userMsgId,
      baseRev: commitRes.baseRev,
      storageWarn: Boolean(commitRes.storageFull),
      sendToken: mySendToken
    });
  } finally {
    // R6 P1-1: ONLY clear sendingPending if this submission still owns activeSendToken!
    if (activeSendToken === mySendToken){
      sendingPending = false;
      activeSendToken = 0;
    }
  }
}

sendBtn.onclick = sendOrStop;
promptEl.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229){
    e.preventDefault();
    sendOrStop();
  }
});
promptEl.addEventListener("input", () => {
  bumpDraftEpoch();
  promptEl.style.height = "auto";
  promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
});
promptEl.addEventListener("paste", e => {
  const items = (e.clipboardData && e.clipboardData.items) || [];
  const files = [];
  for (const it of items) if (it.type && it.type.startsWith("image/")) files.push(it.getAsFile());
  if (files.length){ addImageFiles(files); e.preventDefault(); }
});
promptEl.addEventListener("dragover", e => { e.preventDefault(); promptEl.classList.add("dragover"); });
promptEl.addEventListener("dragleave", () => promptEl.classList.remove("dragover"));
promptEl.addEventListener("drop", e => {
  e.preventDefault(); promptEl.classList.remove("dragover");
  if (e.dataTransfer && e.dataTransfer.files) addImageFiles(e.dataTransfer.files);
});
$("attachBtn").onclick = () => $("imgFile").click();
$("imgFile").onchange = e => { addImageFiles(e.target.files || []); e.target.value = ""; };
$("maxTok").onchange = () => { $("maxTok").dataset.touched = "1"; };
$("newChatBtn").onclick = () => {
  reconcileDirectPendingImages();
  const hadForeignOrphan = Boolean(editingState && editingState.chatId !== activeChatId);
  const hadAnyEdit = Boolean(editingState);
  if (hadForeignOrphan && (promptEl.value || pendingSlots.length)){
    preserveRecoveredDraft(promptEl.value, pendingSlots, editingState.chatId, "deleted_edited");
    pendingSlots = [];
    syncPendingImagesFromSlots();
  }
  clearEditMode(hadAnyEdit);
  const nc = makeChat();
  chats.unshift(nc);
  switchActiveChat(nc.id, hadAnyEdit);
  saveChats(nc); renderSidebar(); renderChat();
  $("sidebar").classList.remove("open");
};
$("exportMdBtn").onclick = () => {
  const c = activeChat();
  const md = c.messages.map(m => `### ${m.role.toUpperCase()}\n\n${m.reasoning ? "<details><summary>Thinking</summary>\n\n"+m.reasoning+"\n</details>\n\n" : ""}${m.text}\n`).join("\n---\n\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown" }));
  a.download = (c.title || "chat").replace(/[^\w.-]+/g, "_") + ".md";
  a.click();
};
$("exportJsonBtn").onclick = () => {
  const c = activeChat();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(c, null, 2)], { type: "application/json" }));
  a.download = (c.title || "chat").replace(/[^\w.-]+/g, "_") + ".json";
  a.click();
};
$("langBtn").onclick = () => { lang = lang === "ko" ? "en" : "ko"; localStorage.setItem("cx_lang", lang); applyI18n(); renderSidebar(); };
$("themeBtn").onclick = () => { theme = theme === "dark" ? "light" : "dark"; applyTheme(); };
$("settingsBtn").onclick = () => $("settingsPane").classList.toggle("open");
$("closeSettingsBtn").onclick = () => $("settingsPane").classList.remove("open");
$("menuBtn").onclick = () => $("sidebar").classList.add("open");
$("closeSideBtn").onclick = () => $("sidebar").classList.remove("open");
$("modelSelect").onchange = async () => {
  const id = $("modelSelect").value;
  if (!id || (serverInfo.loaded !== false && loadedModels.has(id))) return;
  try {
    $("loadBanner").textContent = t("loadingModel") + " (" + id + ")";
    $("loadBanner").classList.add("show");
    await fetch("/v1/models/load", { method: "POST", headers: authHeaders(), body: JSON.stringify({ model: id }) });
    await pollStatus();
  } catch {}
};

$("uiErrorCloseBtn").onclick = () => clearUiErrorBanner();
$("apiKey").addEventListener("change", () => setApiKeyValue($("apiKey").value, true));
$("apiKey").addEventListener("input", () => setApiKeyValue($("apiKey").value, false));
$("authKeyApplyBtn").onclick = () => setApiKeyValue($("authKeyInput").value, true);
$("authKeyInput").addEventListener("keydown", e => {
  if (e.key === "Enter"){ e.preventDefault(); setApiKeyValue($("authKeyInput").value, true); }
});

loadSavedApiKey();
applyTheme();
applyI18n();
renderSidebar();
pollStatus();
setInterval(pollStatus, 4000);
</script>
</body>
</html>
)HTML";

    std::string combined;
    combined.reserve(kPart1.size() + kPart2.size() + kPart2b.size() + kPart2b2.size() + kPart2c.size() + kPart3.size() + kPart4.size() + kPart4a.size() + kPart4b.size());
    combined.append(kPart1);
    combined.append(kPart2);
    combined.append(kPart2b);
    combined.append(kPart2b2);
    combined.append(kPart2c);
    combined.append(kPart3);
    combined.append(kPart4);
    combined.append(kPart4a);
    combined.append(kPart4b);
    return combined;
  }();
  return html;
}

}  // namespace vx::serve
