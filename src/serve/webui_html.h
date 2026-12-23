#pragma once
// Modern Zero-CDN Bilingual (KO / EN) Browser WebUI for VoltaXceed (`vx serve`).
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
<title>VoltaXceed WebUI</title>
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
        <span class="brand">VoltaXceed WebUI</span>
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
    <div class="banner" id="storageBanner"></div>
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
    emptyTitle: "VoltaXceed Unified Playground",
    emptyDesc: "Zero-dependency CUDA inference UI with OpenAI / Responses / Anthropic / Ollama APIs, Radix KV prefix cache, Vision paste/drop, and Router Mode.",
    thinking: "Thinking", copy: "Copy", copied: "Copied", regen: "Regenerate", edit: "Edit",
    loadingModel: "Loading model weights into GPU VRAM...", ready: "ready", offline: "offline"
  },
  ko: {
    newChat: "+ 새 대화", settings: "설정", systemPrompt: "시스템 프롬프트",
    jsonSchema: "JSON Schema (구조화 출력)", send: "전송", stop: "중단",
    placeholder: "메시지 입력... (Enter 전송, Shift+Enter 줄바꿈, Ctrl+V 이미지 붙여넣기)",
    emptyTitle: "VoltaXceed 통합 플레이그라운드",
    emptyDesc: "OpenAI / Responses / Anthropic / Ollama API, Radix KV 프리픽스 캐시, 비전 이미지 드래그·붙여넣기, 라우터 핫스왑을 지원하는 오프라인 WebUI입니다.",
    thinking: "추론 과정", copy: "복사", copied: "복사됨", regen: "재생성", edit: "편집",
    loadingModel: "GPU VRAM에 모델 가중치를 불러오는 중입니다...", ready: "준비됨", offline: "오프라인"
  }
};

const CHATS_KEY = "vx_chats";
const DELETED_KEY = "vx_chats_deleted";

let lang = localStorage.getItem("vx_lang") || ((navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en");
let theme = localStorage.getItem("vx_theme") || "dark";

function makeMsgId(){
  return "m_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7);
}
function newChatObj(){
  const now = Date.now();
  return {
    id: "c_" + now + "_" + Math.random().toString(36).slice(2, 7),
    title: "",
    messages: [],
    rev: 1,
    updatedAt: now
  };
}
function normalizeMessage(m){
  if (!m || typeof m !== "object") return null;
  const copy = Object.assign({}, m);
  if (!copy.id) copy.id = makeMsgId();
  return copy;
}
function normalizeChat(c){
  if (!c || typeof c !== "object" || !c.id) return null;
  return {
    id: String(c.id),
    title: typeof c.title === "string" ? c.title : "",
    messages: Array.isArray(c.messages) ? c.messages.map(normalizeMessage).filter(Boolean) : [],
    rev: Number(c.rev) || 1,
    updatedAt: Number(c.updatedAt) || 0
  };
}
function readStoredChats(){
  try {
    const arr = JSON.parse(localStorage.getItem(CHATS_KEY) || "[]");
    return Array.isArray(arr) ? arr.map(normalizeChat).filter(Boolean) : [];
  } catch { return []; }
}
function readDeletedTombstones(){
  try {
    const obj = JSON.parse(localStorage.getItem(DELETED_KEY) || "{}");
    return (obj && typeof obj === "object" && !Array.isArray(obj)) ? obj : {};
  } catch { return {}; }
}
function isChatDeleted(chatId, refTs, delMap){
  const delAt = Number((delMap || deletedTombstones)[chatId]) || 0;
  return delAt > 0 && delAt >= (Number(refTs) || 0);
}
function mergeChats(localList, remoteList, localDel, remoteDel){
  const mergedDel = Object.assign({}, remoteDel || {});
  for (const [k, ts] of Object.entries(localDel || {})){
    const tNum = Number(ts) || 0;
    if (tNum > (Number(mergedDel[k]) || 0)) mergedDel[k] = tNum;
  }
  const byId = new Map();
  const consider = raw => {
    const c = normalizeChat(raw);
    if (!c) return;
    if (isChatDeleted(c.id, c.updatedAt, mergedDel)) return;
    const prev = byId.get(c.id);
    if (!prev) { byId.set(c.id, c); return; }
    const pickNew = (c.rev !== prev.rev) ? (c.rev > prev.rev) : (c.updatedAt >= prev.updatedAt);
    if (pickNew) byId.set(c.id, c);
  };
  for (const c of (remoteList || [])) consider(c);
  for (const c of (localList || [])) consider(c);
  const merged = Array.from(byId.values()).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  return { chats: merged, deleted: mergedDel };
}
function touchChat(c){
  if (!c) return;
  c.rev = (Number(c.rev) || 0) + 1;
  c.updatedAt = Math.max(Date.now(), (Number(c.updatedAt) || 0) + 1);
}

let deletedTombstones = readDeletedTombstones();
let chats = readStoredChats().filter(c => !isChatDeleted(c.id, c.updatedAt, deletedTombstones));
if (!chats.length) chats = [newChatObj()];
let activeChatId = chats[0].id;
let draftIdSeq = 0;
let recoverySeq = 0;
let attachSeq = 0;
function makeDraftId(){ return "d_" + (++draftIdSeq); }
function makeRecoveryId(){ return "rec_" + (++recoverySeq); }
let activeDraftId = makeDraftId();
let activeDraftDeletedOrigin = false;
let activeAttachments = []; // { id, seq, draftId, status: "pending"|"ready"|"error", dataUrl, error, promise }
let pendingImages = [];
let editingState = null;  // { chatId, msgId, index, tailMsgIds, sessionId }
let editSessionSeq = 0;
let editSubmitSeq = 0;
let activeEditSessionId = 0;
const canceledEditSessions = new Set();
const invalidatedDraftIds = new Set();
const inFlightEditDrafts = new Map();
const chatDrafts = new Map();
const recoveredEdits = new Map();
const unsavedAssistantTurns = new Map();
let abortCtrl = null;
let sendingPending = false;
let committingStream = false;
let draftEpoch = 0;
let activeStream = null;  // { chatId, msgId, parentUserMsgId, parentUserText, parentUserImages, parentUserImgSig, replaceMsgId, startedAt, msg }
let stickyErrorBanner = false;
let storageFullError = false;
let serverInfo = { model: "", loaded: false, provisional: false, status: "", vision: false, max_context: 4096 };
let modelsCatalog = [];
let userSelectedModelId = "";
const inFlightLoads = new Map();

const $ = id => document.getElementById(id);
const chatEl = $("chat"), promptEl = $("promptBox"), sendBtn = $("sendBtn");

function t(k){ return (I18N[lang] || I18N.en)[k] || k; }
function activeChat(){ return chats.find(c => c.id === activeChatId) || chats[0]; }
function isStreamOrCommitBusy(){ return Boolean(abortCtrl || sendingPending || committingStream); }
function imgSig(imgs){ return JSON.stringify(Array.isArray(imgs) ? imgs : []); }
function slotIdsSig(slots){ return JSON.stringify((Array.isArray(slots) ? slots : []).map(s => s ? s.id : "")); }
function makeReadySlot(url, draftId){
  const seq = ++attachSeq;
  return { id: "att_" + seq, seq, draftId: draftId || activeDraftId, status: "ready", dataUrl: url, error: "", promise: Promise.resolve(url) };
}
function syncPendingFromSlots(){
  pendingImages = activeAttachments.filter(s => s && s.status === "ready" && s.dataUrl).map(s => s.dataUrl);
}
function syncSlotsFromExternalPending(){
  if (pendingImages.length === 0 && activeAttachments.length > 0 && activeAttachments.every(s => s && s.status === "ready")) {
    activeAttachments = [];
  } else if (pendingImages.length > 0 && activeAttachments.length === 0) {
    activeAttachments = pendingImages.map(u => makeReadySlot(u, activeDraftId));
  }
}
function isDraftIdReferenced(did, ignoreActive = false){
  if (!did) return false;
  if (!ignoreActive && activeDraftId === did) return true;
  for (const d of chatDrafts.values()) if (d && d.draftId === did) return true;
  for (const r of recoveredEdits.values()) if (r && r.draftId === did) return true;
  for (const f of inFlightEditDrafts.values()) if (f && f.draftId === did) return true;
  return false;
}
function isDraftIdAlive(did){
  if (!did || invalidatedDraftIds.has(did)) return false;
  return isDraftIdReferenced(did, false);
}
function safeInvalidateDraftId(did, ignoreActive = false){
  // R11 P1-2: Unified single-owner draft disposal — NEVER invalidate a `draftId` still owned by
  // active composer, `chatDrafts`, `recoveredEdits`, or `inFlightEditDrafts`!
  if (!did) return;
  if (isDraftIdReferenced(did, ignoreActive)) return;
  invalidatedDraftIds.add(did);
}
function snapshotMatchesDraft(aText, aSlots, aDraftId, aEpoch, bText, bSlotIdsSig, bDraftId, bEpoch){
  if (aDraftId !== bDraftId || aEpoch !== bEpoch) return false;
  if ((aText || "") !== (bText || "")) return false;
  return slotIdsSig(aSlots) === bSlotIdsSig;
}
function cloneChatShallow(c){
  return Object.assign({}, c, {
    messages: Array.isArray(c.messages) ? c.messages.map(m => Object.assign({}, m)) : []
  });
}
function findLiveParentIdx(live, parentId, parentText, parentImgSig){
  if (!live || !Array.isArray(live.messages) || !parentId) return -1;
  return live.messages.findIndex(m =>
    m && m.role === "user" && m.id === parentId &&
    (m.text || "") === (parentText || "") &&
    imgSig(m.images) === (parentImgSig || "[]")
  );
}
let _storeLockQueue = Promise.resolve();
function withStoreLock(fn){
  if (typeof navigator !== "undefined" && navigator.locks && typeof navigator.locks.request === "function") {
    return navigator.locks.request("vx_chat_store", () => fn());
  }
  const next = _storeLockQueue.then(() => fn(), () => fn());
  _storeLockQueue = next.then(() => {}, () => {});
  return next;
}
function setStorageBanner(full){
  const msg = lang === "ko"
    ? "브라우저 저장 공간이 가득 찼습니다 — 오래된 대화를 내보내거나 삭제해 주세요."
    : "Browser storage is full — export or delete old chats to continue saving.";
  const sb = $("storageBanner");
  const lb = $("loadBanner");
  if (full){
    storageFullError = true;
    stickyErrorBanner = true;
    if (sb){ sb.textContent = msg; sb.classList.add("show"); }
    if (lb){ lb.textContent = msg; lb.classList.add("show"); }
  } else {
    const wasFull = storageFullError;
    storageFullError = false;
    if (sb){ sb.textContent = ""; sb.classList.remove("show"); }
    if (wasFull && lb && lb.textContent === msg){ lb.classList.remove("show"); }
  }
}
function unsavedKey(chatId, parentUserMsgId){
  return String(chatId || "") + "::" + String(parentUserMsgId || "");
}
function reconcileUnsavedTurns(targetChats, delMap, storedChats, ignoreChatId = ""){
  // R8 P0-3, R9 P0-1 & R10 P0-2: Protect quota-unsaved assistant turns across multi-tab `storage` events,
  // `mergeChats()`, AND card `Dismiss`! Return `dirtyIds` for every non-conflicted unsaved answer not yet in
  // `storedChats` so the clone-first save transaction applies `touchChat()` ONLY on clones before persistence!
  const dirtyIds = new Set();
  if (!unsavedAssistantTurns.size) return dirtyIds;
  for (const [key, u] of Array.from(unsavedAssistantTurns.entries())){
    if (ignoreChatId && u.chatId === ignoreChatId) continue;
    if (Array.isArray(storedChats)) {
      const sc = storedChats.find(x => x && x.id === u.chatId);
      if (sc && Array.isArray(sc.messages) && sc.messages.some(m => m && m.id === u.msg.id)) {
        unsavedAssistantTurns.delete(key);
        continue;
      }
    }
    const c = targetChats.find(x => x && x.id === u.chatId);
    if (!c || isChatDeleted(u.chatId, u.startedAt, delMap)) {
      if (!u.conflicted) u.dismissed = false;
      u.conflicted = true;
      continue;
    }
    if (c.messages.some(m => m && m.id === u.msg.id)) {
      u.conflicted = false;
      dirtyIds.add(c.id);
      continue;
    }
    const pIdx = findLiveParentIdx(c, u.parentUserMsgId, u.parentUserText, u.parentUserImgSig);
    if (pIdx < 0) {
      if (!u.conflicted) u.dismissed = false;
      u.conflicted = true;
      continue;
    }
    const nextIdx = pIdx + 1;
    if (nextIdx === c.messages.length) {
      c.messages.push(Object.assign({}, u.msg));
      u.conflicted = false;
      dirtyIds.add(c.id);
    } else if (c.messages[nextIdx] && c.messages[nextIdx].role === "user") {
      // Tab B appended a follow-up user turn directly after our parent user turn while A3 was unsaved;
      // splice A3 cleanly right after its parent user turn WITHOUT mutating live rev/updatedAt!
      c.messages.splice(nextIdx, 0, Object.assign({}, u.msg));
      u.conflicted = false;
      dirtyIds.add(c.id);
    } else if (u.replaceMsgId && c.messages[nextIdx] && c.messages[nextIdx].id === u.replaceMsgId && nextIdx === c.messages.length - 1) {
      c.messages[nextIdx] = Object.assign({}, u.msg);
      u.conflicted = false;
      dirtyIds.add(c.id);
    } else {
      if (!u.conflicted) u.dismissed = false;
      u.conflicted = true;
    }
  }
  return dirtyIds;
}
function buildDeletionOnlyFallback(latestStored, baseChats, delId, candDel){
  // R11 P0-1 & R12 P0-1: Keep disk payload STRICTLY separate from in-memory chats!
  // Disk payload clones `latestStored` minus `delId` (protecting persisted `A2` when a regen is over-quota).
  // In-memory chats re-attach ALL non-deleted in-memory-only chats (e.g. unsaved new chats!) so
  // `activeChatId` NEVER loses a newly created chat or falls back to `chats[0]`!
  const storedList = Array.isArray(latestStored) ? latestStored.map(cloneChatShallow) : [];
  const diskChats = storedList.filter(c => c && c.id !== delId && !isChatDeleted(c.id, c.updatedAt, candDel));
  if (!diskChats.length) {
    const fallbackNew = baseChats.find(x => x && x.id !== delId && (!x.messages || !x.messages.length));
    diskChats.push(fallbackNew ? cloneChatShallow(fallbackNew) : newChatObj());
  }
  const diskIds = new Set(diskChats.map(c => c.id));
  const memExtra = [];
  for (const b of (baseChats || [])) {
    if (!b || b.id === delId || diskIds.has(b.id) || isChatDeleted(b.id, b.updatedAt, candDel)) continue;
    memExtra.push(cloneChatShallow(b));
  }
  return { diskChats, memExtra };
}
function buildTouchedCandidate(baseChats, dirtyIds){
  return baseChats.map(c => {
    const cp = cloneChatShallow(c);
    if (dirtyIds && dirtyIds.has(cp.id)) touchChat(cp);
    return cp;
  });
}
)HTML";

    static constexpr std::string_view kPart3 = R"HTML(function validateEditTargetForChat(chatId, editSpec, showNotice = true){
  // R12 P1-1 & R14 P1-2: Shared edit-target validator verifying BOTH target message existence AND
  // `tailMsgIds` consistency! Used identically by `Restore`, `switchToChat()`, and `commitEditStreamResult()`.
  if (!editSpec || editSpec.chatId !== chatId || canceledEditSessions.has(editSpec.sessionId)) {
    return null;
  }
  const tc = chats.find(x => x && x.id === chatId);
  const mIdx = editSpec.msgId
    ? (tc && Array.isArray(tc.messages) ? tc.messages.findIndex(m => m && m.id === editSpec.msgId) : -1)
    : (tc && Array.isArray(tc.messages) && editSpec.index >= 0 && editSpec.index < tc.messages.length ? editSpec.index : -1);
  let mismatchKind = "";
  if (mIdx < 0) {
    mismatchKind = "missing";
  } else if (Array.isArray(editSpec.tailMsgIds)) {
    const liveTailIds = tc.messages.slice(mIdx + 1).map(m => m ? m.id : "");
    if (liveTailIds.length !== editSpec.tailMsgIds.length ||
        liveTailIds.some((id, i) => id !== editSpec.tailMsgIds[i])) {
      mismatchKind = "tail_changed";
    }
  }
  if (mismatchKind) {
    if (showNotice) {
      stickyErrorBanner = true;
      const b = $("loadBanner");
      if (b){
        b.textContent = mismatchKind === "tail_changed"
          ? (lang === "ko"
              ? "후속 메시지가 변경되어 편집 초안을 일반 초안으로 전환했습니다."
              : "Subsequent messages changed — restored edit as a plain draft.")
          : (lang === "ko"
              ? "원본 메시지가 없어 일반 초안으로 복원했습니다."
              : "Original message is gone — restored as a plain draft.");
        b.classList.add("show");
      }
    }
    return null;
  }
  const copy = Object.assign({}, editSpec);
  copy.index = mIdx;
  return copy;
}
function applyInvalidatedEditConversion(kind, obj){
  // R14 P1-2 & P2 unification: Single shared stale/missing-origin conversion across active composer,
  // parked `chatDrafts`, and `recoveredEdits` so local/remote deletion preserves drafts identically regardless of restore timing!
  if (kind === "recovered" && obj) {
    obj.deletedOrigin = true;
    obj.ownerChatId = null;
    obj.editSpec = null;
    obj.isPlain = true;
  } else if (kind === "parked" && obj) {
    obj.deletedOrigin = true;
    obj.editingState = null;
  } else if (kind === "active") {
    clearEditMode(false, false);
    activeDraftDeletedOrigin = true;
  }
}
function reconcileInvalidatedEditDrafts(chatList = chats, onlyChatId = "", includeActive = false){
  // R15 P2: Proactively convert parked `chatDrafts`, `recoveredEdits` (and optionally active `editingState`
  // during local deletion!) whose target message or tail was modified in another tab, eliminating restore-order differences!
  const prevChats = chats;
  chats = chatList || chats;
  try {
    for (const rec of recoveredEdits.values()) {
      if (!rec || rec.isPlain || rec.deletedOrigin || !rec.editSpec) continue;
      if (onlyChatId && rec.editSpec.chatId !== onlyChatId) continue;
      if (!validateEditTargetForChat(rec.editSpec.chatId, rec.editSpec, false)) {
        applyInvalidatedEditConversion("recovered", rec);
      }
    }
    for (const [cid, cd] of chatDrafts.entries()) {
      if (!cd || !cd.editingState || cd.deletedOrigin) continue;
      if (onlyChatId && cid !== onlyChatId) continue;
      if (!validateEditTargetForChat(cid, cd.editingState, false)) {
        applyInvalidatedEditConversion("parked", cd);
      }
    }
    if (includeActive && editingState && (!onlyChatId || editingState.chatId === onlyChatId)) {
      if (!validateEditTargetForChat(editingState.chatId, editingState, false)) {
        applyInvalidatedEditConversion("active", null);
      }
    }
  } finally {
    chats = prevChats;
  }
}
function parkIndependentDeletedDraft(text, attachments, draftId){
  const slots = Array.isArray(attachments) ? attachments.slice() : [];
  const hasContent = Boolean(text || slots.length);
  if (!hasContent) {
    if (draftId) safeInvalidateDraftId(draftId);
    return;
  }
  const tVal = text || "";
  const sSig = slotIdsSig(slots);
  // R13 P0-1: Deduplicate identical `(draftId, text, slotIds)` so staying on a remotely deleted chat with an
  // in-flight edit NEVER creates duplicate recovery cards!
  if (draftId) {
    for (const rec of recoveredEdits.values()) {
      if (rec && rec.deletedOrigin && rec.draftId === draftId &&
          (rec.text || "") === tVal && slotIdsSig(rec.attachments) === sSig) {
        return;
      }
    }
  }
  const rid = makeRecoveryId();
  recoveredEdits.set(rid, {
    recoveryId: rid,
    draftId: draftId || makeDraftId(),
    ownerChatId: null,
    deletedOrigin: true,
    editSpec: null,
    text: tVal,
    attachments: slots,
    isPlain: true
  });
}
function evacuateRemoteDeletedChatDrafts(deadChatId){
  // R12 P0-3 & R13 P0-1/P0-2: Single unified remote-delete evacuation! Convert ALL existing `recoveredEdits`,
  // parked `chatDrafts`, and non-canceled `inFlightEditDrafts` (preserving full `sentSlots` incl. pending FileReaders
  // AND original `draftId` ownership!) into independent `deletedOrigin: true` plain drafts.
  if (!deadChatId) return;
  for (const rec of recoveredEdits.values()) {
    if (!rec || rec.deletedOrigin) continue;
    if ((rec.editSpec && rec.editSpec.chatId === deadChatId) || rec.ownerChatId === deadChatId) {
      rec.deletedOrigin = true;
      rec.ownerChatId = null;
      rec.editSpec = null;
      rec.isPlain = true;
    }
  }
  const cd = chatDrafts.get(deadChatId);
  if (cd) {
    chatDrafts.delete(deadChatId);
    parkIndependentDeletedDraft(cd.text, cd.attachments, cd.draftId);
  }
  const inf = inFlightEditDrafts.get(deadChatId);
  if (inf) {
    inFlightEditDrafts.delete(deadChatId);
    if (!canceledEditSessions.has(inf.editSpec.sessionId)) {
      const infSlots = Array.isArray(inf.attachments) && inf.attachments.length
        ? inf.attachments.slice()
        : (inf.images || []).map(u => makeReadySlot(u, inf.draftId || makeDraftId()));
      if (inf.text || infSlots.length) {
        parkIndependentDeletedDraft(inf.text || "", infSlots, inf.draftId || makeDraftId());
      }
    }
  }
}
function evacuateAllDeletedChats(delMap, liveChats, excludeChatId = ""){
  let evacuated = false;
  const beforeRec = recoveredEdits.size;
  for (const [deadId, ts] of Object.entries(delMap || {})) {
    if (!deadId || deadId === excludeChatId) continue;
    if (Number(ts) > 0 && !(liveChats || []).some(c => c && c.id === deadId)) {
      evacuateRemoteDeletedChatDrafts(deadId);
    }
  }
  if (recoveredEdits.size !== beforeRec) evacuated = true;
  return evacuated;
}
function evacuateForeignEditAndSwitch(deadChatId, nextId, skipRender = true){
  // R10 P0-4, R11 P0-2, R12 P0-3 & R13 P0-1/P0-3: NEVER assign `activeChatId` directly! Preserve all parked drafts of
  // `deadChatId` AND evacuate ANY non-empty active composer draft (edit, target-missing converted edit, deletedOrigin,
  // or plain draft with text/images!) into an independent `deletedOrigin` recovery draft (deduplicated by draftId).
  evacuateRemoteDeletedChatDrafts(deadChatId);
  const hasForeignEdit = Boolean(editingState && editingState.chatId === deadChatId);
  const hasComposerContent = Boolean((promptEl.value || "").length || activeAttachments.length);
  if (hasForeignEdit || hasComposerContent) {
    parkIndependentDeletedDraft(promptEl.value || "", activeAttachments, activeDraftId);
    stickyErrorBanner = true;
    const b = $("loadBanner");
    if (b){
      b.textContent = lang === "ko"
        ? "현재 대화가 다른 탭에서 삭제되었습니다 — 작성 중인 초안을 보관했습니다."
        : "Active chat was deleted in another tab — draft preserved as a plain draft.";
      b.classList.add("show");
    }
  }
  switchToChat(nextId, { skipSavePrev: true, explicitCancelPrev: false, skipRender });
}
function ensureActiveChatExists(skipRender = true){
  if (chats.some(c => c.id === activeChatId)) return;
  evacuateForeignEditAndSwitch(activeChatId, chats[0].id, skipRender);
}
function persistMergedChats(nextChats = chats, nextDeleted = deletedTombstones){
  const prevChatsRaw = localStorage.getItem(CHATS_KEY);
  const prevDelRaw = localStorage.getItem(DELETED_KEY);
  try {
    localStorage.setItem(CHATS_KEY, JSON.stringify(nextChats));
    localStorage.setItem(DELETED_KEY, JSON.stringify(nextDeleted));
    for (const [key, u] of Array.from(unsavedAssistantTurns.entries())){
      if (u.conflicted) continue;
      const c = nextChats.find(x => x && x.id === u.chatId);
      if (c && Array.isArray(c.messages) && c.messages.some(m => m && m.id === u.msg.id)) {
        unsavedAssistantTurns.delete(key);
      }
    }
    setStorageBanner(false);
    return true;
  } catch (e) {
    try {
      if (prevChatsRaw === null) localStorage.removeItem && localStorage.removeItem(CHATS_KEY);
      else localStorage.setItem(CHATS_KEY, prevChatsRaw);
    } catch {}
    try {
      if (prevDelRaw === null) localStorage.removeItem && localStorage.removeItem(DELETED_KEY);
      else localStorage.setItem(DELETED_KEY, prevDelRaw);
    } catch {}
    setStorageBanner(true);
    return false;
  }
}
function saveChatsSync(mutateFn = null){
  // R9 P0-1 & P0-2: Unified clone-first save transaction!
  // Merge latest localStorage + tombstones first, touch clones ONLY for dirty/mutated chats,
  // and commit bumped `rev`/`updatedAt` to live `chats` ONLY if `persistMergedChats()` succeeds!
  const latestStored = readStoredChats();
  const latestDel = readDeletedTombstones();
  const merged = mergeChats(chats, latestStored, deletedTombstones, latestDel);
  const baseChats = merged.chats.length ? merged.chats : [newChatObj()];
  const baseDeleted = merged.deleted;
  const dirtyIds = reconcileUnsavedTurns(baseChats, baseDeleted, latestStored);
  const candChats = buildTouchedCandidate(baseChats, dirtyIds);
  const candDeleted = Object.assign({}, baseDeleted);
  if (typeof mutateFn === "function") {
    const extraDirty = mutateFn(candChats, candDeleted);
    if (extraDirty && typeof extraDirty[Symbol.iterator] === "function") {
      for (const id of extraDirty) {
        if (!dirtyIds.has(id)) {
          const tc = candChats.find(x => x && x.id === id);
          if (tc) touchChat(tc);
        }
      }
    }
  }
  const saved = persistMergedChats(candChats, candDeleted);
  if (saved) {
    chats = candChats.length ? candChats : [newChatObj()];
    deletedTombstones = candDeleted;
  } else {
    chats = baseChats;
    deletedTombstones = baseDeleted;
  }
  // R14 P0-1: Always evacuate remotely deleted chats BEFORE `ensureActiveChatExists()` / leaving `saveChatsSync()`!
  const evacuated = evacuateAllDeletedChats(deletedTombstones, chats);
  ensureActiveChatExists(true);
  if (evacuated) renderRecoveryBanner();
  return saved;
}
function saveChats(mutateFn = null){
  if (typeof navigator !== "undefined" && navigator.locks && typeof navigator.locks.request === "function") {
    return withStoreLock(() => saveChatsSync(mutateFn));
  }
  return Promise.resolve(saveChatsSync(mutateFn));
}
function deleteChatTransaction(delId){
  // R10 P0-3: Run deletion & tombstone strictly on candidate clones inside the store lock.
  // If saving alongside over-quota unsaved turns fails, commit a deletion-only fallback payload
  // while keeping remaining unsaved turns alive in memory + `unsavedAssistantTurns`!
  return withStoreLock(() => {
    const latestStored = readStoredChats();
    const latestDel = readDeletedTombstones();
    const merged = mergeChats(chats, latestStored, deletedTombstones, latestDel);
    const baseChats = merged.chats.length ? merged.chats : [newChatObj()];
    const baseDeleted = merged.deleted;
    const candDel = Object.assign({}, baseDeleted);
    candDel[delId] = Math.max(Date.now(), (Number(candDel[delId]) || 0) + 1);
    const afterDelBase = baseChats.filter(x => x.id !== delId).map(cloneChatShallow);
    if (!afterDelBase.length) afterDelBase.push(newChatObj());

    // Attempt 1: commit deletion + any reconciled unsaved turns for remaining chats.
    const cand1Base = afterDelBase.map(cloneChatShallow);
    const dirty1 = reconcileUnsavedTurns(cand1Base, candDel, latestStored, delId);
    const cand1 = buildTouchedCandidate(cand1Base, dirty1);
    let committedChats = null;
    let remainingUnsaved = false;
    if (persistMergedChats(cand1, candDel)) {
      committedChats = cand1;
    } else {
      // R11 P0-1 & R12 P0-1: Deletion-only disk fallback strictly from `latestStored`, then rebuild live
      // `memChats` preserving ALL non-deleted in-memory-only chats (unsaved new chats!) + unsaved turns!
      const fb = buildDeletionOnlyFallback(latestStored, baseChats, delId, candDel);
      if (persistMergedChats(fb.diskChats, candDel)) {
        const memChats = fb.memExtra.concat(fb.diskChats.map(cloneChatShallow));
        reconcileUnsavedTurns(memChats, candDel, fb.diskChats, delId);
        committedChats = memChats;
        for (const u of unsavedAssistantTurns.values()) {
          if (u.chatId !== delId) { remainingUnsaved = true; break; }
        }
        if (remainingUnsaved || fb.memExtra.length) setStorageBanner(true);
      }
    }
    if (!committedChats) {
      chats = baseChats;
      deletedTombstones = baseDeleted;
      evacuateAllDeletedChats(baseDeleted, chats);
      ensureActiveChatExists(true);
      return false;
    }
    // R14 P0-1: Evacuate any OTHER chats remotely deleted in `candDel` (distinct from intentional local `delId`)!
    evacuateAllDeletedChats(candDel, committedChats, delId);
    // R15 P2: Convert any parked/recovered/active drafts of `delId` whose target was already modified by another tab
    // BEFORE removing `delId`, evaluating against merged `baseChats` so local delete preserves them identically!
    reconcileInvalidatedEditDrafts(baseChats, delId, true);
    const deletingActive = (delId === activeChatId);
    const deletingEdited = Boolean(editingState && editingState.chatId === delId);
    clearSavedEditForChat(delId);
    const cd = chatDrafts.get(delId);
    chatDrafts.delete(delId);
    if (cd && cd.deletedOrigin) {
      parkIndependentDeletedDraft(cd.text, cd.attachments, cd.draftId);
    } else if (cd && cd.draftId) {
      safeInvalidateDraftId(cd.draftId);
    }
    clearUnsavedTurnsForChat(delId);
    chats = committedChats;
    deletedTombstones = candDel;
    if (deletingActive) {
      const deadActiveDid = activeDraftId;
      if (activeDraftDeletedOrigin && (promptEl.value || activeAttachments.length)) {
        parkIndependentDeletedDraft(promptEl.value || "", activeAttachments, deadActiveDid);
      }
      switchToChat(chats[0].id, { skipSavePrev: true, explicitCancelPrev: deletingEdited, skipRender: true });
      safeInvalidateDraftId(deadActiveDid);
    } else if (deletingEdited) {
      clearEditMode(true, true);
    }
    return true;
  });
}
)HTML";

    static constexpr std::string_view kPart4 = R"HTML(function commitStreamResult(spec, msgSnapshot){
  // P0-2 & R9 P0-1/P0-2/P0-7: Serialize read-merge-write with Web Locks, touch clones ONLY, and commit
  // bumped revisions ONLY on save success. On quota failure, keep live rev un-inflated and preserve parentUserImages!
  return withStoreLock(() => {
    const latestStored = readStoredChats();
    const latestDel = readDeletedTombstones();
    const merged = mergeChats(chats, latestStored, deletedTombstones, latestDel);
    const baseChats = merged.chats.length ? merged.chats : [newChatObj()];
    const baseDeleted = merged.deleted;
    const dirtyIds = reconcileUnsavedTurns(baseChats, baseDeleted, latestStored);
    const candChats = buildTouchedCandidate(baseChats, dirtyIds);
    let committed = false;
    let liveIdx = -1;
    let nextMsgs = null;
    if (spec && msgSnapshot && !isChatDeleted(spec.chatId, spec.startedAt, baseDeleted)) {
      liveIdx = baseChats.findIndex(x => x.id === spec.chatId);
      const live = liveIdx >= 0 ? baseChats[liveIdx] : null;
      const pIdx = findLiveParentIdx(live, spec.parentUserMsgId, spec.parentUserText, spec.parentUserImgSig);
      if (live && pIdx >= 0) {
        const nextIdx = pIdx + 1;
        if (spec.replaceMsgId) {
          const rIdx = live.messages.findIndex(m => m && m.id === spec.replaceMsgId);
          // P0-4: Only replace `A1` if it is STILL the tail message immediately following its parent `Q1`;
          // if another tab already appended follow-up turns `[Q2, A2]`, discard the stale regeneration!
          if (rIdx === nextIdx && rIdx === live.messages.length - 1) {
            nextMsgs = live.messages.slice();
            nextMsgs[rIdx] = msgSnapshot;
          } else if (nextIdx === live.messages.length) {
            nextMsgs = live.messages.concat([msgSnapshot]);
          }
        } else if (nextIdx === live.messages.length) {
          nextMsgs = live.messages.concat([msgSnapshot]);
        } else if (live.messages[nextIdx] && live.messages[nextIdx].id === msgSnapshot.id && nextIdx === live.messages.length - 1) {
          nextMsgs = live.messages.slice();
          nextMsgs[nextIdx] = msgSnapshot;
        }
        if (nextMsgs) {
          const nextChat = Object.assign(cloneChatShallow(live), { messages: nextMsgs });
          touchChat(nextChat);
          candChats[liveIdx] = nextChat;
          committed = true;
        }
      }
    }
    const saved = persistMergedChats(candChats, baseDeleted);
    if (saved) {
      chats = candChats;
      deletedTombstones = baseDeleted;
    } else {
      // R7 P0-1, R8 P0-3 & R9 P0-1/P0-2/P0-7: Keep un-inflated `baseChats` rev/updatedAt while holding the
      // unsaved turn in memory + `unsavedAssistantTurns` (including full `parentUserImages`)!
      const memChats = baseChats.map(cloneChatShallow);
      if (committed && liveIdx >= 0 && nextMsgs && spec && msgSnapshot) {
        memChats[liveIdx].messages = nextMsgs.map(m => Object.assign({}, m));
        const uk = unsavedKey(spec.chatId, spec.parentUserMsgId || msgSnapshot.id);
        unsavedAssistantTurns.set(uk, {
          key: uk,
          chatId: spec.chatId,
          parentUserMsgId: spec.parentUserMsgId || "",
          parentUserText: spec.parentUserText || "",
          parentUserImages: Array.isArray(spec.parentUserImages) ? spec.parentUserImages.slice() : [],
          parentUserImgSig: spec.parentUserImgSig || "[]",
          replaceMsgId: spec.replaceMsgId || "",
          startedAt: spec.startedAt || Date.now(),
          msg: Object.assign({}, msgSnapshot),
          conflicted: false,
          dismissed: false
        });
      }
      chats = memChats;
      deletedTombstones = baseDeleted;
    }
    evacuateAllDeletedChats(baseDeleted, chats);
    ensureActiveChatExists(true);
    return committed && saved;
  });
}
function commitEditStreamResult(editCommit, spec, msgSnapshot){
  // R5 P0-4/P0-5, R6 P0-2/P1-1, R9 P0-1/P0-2 & R13 P0-2/P1-1: Verify session was NOT explicitly canceled, msgId exists,
  // and tailMsgIds match; build mutated clones FIRST and commit live state ONLY if `persistMergedChats()` succeeds!
  return withStoreLock(() => {
    const latestStored = readStoredChats();
    const latestDel = readDeletedTombstones();
    const merged = mergeChats(chats, latestStored, deletedTombstones, latestDel);
    const baseChats = merged.chats.length ? merged.chats : [newChatObj()];
    const baseDeleted = merged.deleted;
    const dirtyIds = reconcileUnsavedTurns(baseChats, baseDeleted, latestStored);
    const ce = editCommit && editCommit.editSpec;
    const finalizeUnchanged = reason => {
      const candU = buildTouchedCandidate(baseChats, dirtyIds);
      const okU = persistMergedChats(candU, baseDeleted);
      chats = okU ? candU : baseChats;
      deletedTombstones = baseDeleted;
      evacuateAllDeletedChats(baseDeleted, chats);
      if (reason === "chat_deleted" && ce && ce.chatId) evacuateRemoteDeletedChatDrafts(ce.chatId);
      ensureActiveChatExists(true);
      return { ok: false, reason };
    };
    if (!ce || canceledEditSessions.has(ce.sessionId)) return finalizeUnchanged("canceled");
    if (!msgSnapshot || isChatDeleted(ce.chatId, spec ? spec.startedAt : Date.now(), baseDeleted)) {
      return finalizeUnchanged("chat_deleted");
    }
    const liveIdx = baseChats.findIndex(x => x.id === ce.chatId);
    const live = liveIdx >= 0 ? baseChats[liveIdx] : null;
    if (!live || isChatDeleted(ce.chatId, live.updatedAt, baseDeleted)) return finalizeUnchanged("chat_deleted");
    const mIdx = ce.msgId
      ? live.messages.findIndex(m => m && m.id === ce.msgId)
      : (ce.index >= 0 && ce.index < live.messages.length ? ce.index : -1);
    if (mIdx < 0) return finalizeUnchanged("msg_deleted");
    const liveTailIds = live.messages.slice(mIdx + 1).map(m => m ? m.id : "");
    const expTailIds = Array.isArray(ce.tailMsgIds) ? ce.tailMsgIds : null;
    const tailChanged = expTailIds !== null &&
      (liveTailIds.length !== expTailIds.length || liveTailIds.some((id, i) => id !== expTailIds[i]));
    if (tailChanged) return finalizeUnchanged("tail_changed");
    const candChats = buildTouchedCandidate(baseChats, dirtyIds);
    const nextChat = Object.assign(cloneChatShallow(live), {
      title: live.title || (editCommit.userMsg.text || "Image chat").slice(0, 34),
      messages: live.messages.slice(0, mIdx).concat([editCommit.userMsg, msgSnapshot])
    });
    touchChat(nextChat);
    candChats[liveIdx] = nextChat;
    if (!persistMergedChats(candChats, baseDeleted)){
      chats = baseChats;
      deletedTombstones = baseDeleted;
      evacuateAllDeletedChats(baseDeleted, chats);
      ensureActiveChatExists(true);
      return { ok: false, reason: "storage_full" };
    }
    chats = candChats;
    deletedTombstones = baseDeleted;
    evacuateAllDeletedChats(baseDeleted, chats);
    ensureActiveChatExists(true);
    // R11 P1-1, R12 P1-1 & R13 P1-1: Rebind ALL edit drafts targeting `(ce.chatId, ce.msgId)` AND re-validate ALL
    // other edit targets in `ce.chatId` (converting truncated downstream edits like Q2 into sendable plain drafts!).
    const newTailIds = nextChat.messages.slice(mIdx + 1).map(m => m ? m.id : "");
    const rebindSpec = sp => Object.assign({}, sp, {
      msgId: editCommit.userMsg.id,
      index: mIdx,
      tailMsgIds: newTailIds.slice()
    });
    for (const rec of recoveredEdits.values()) {
      if (!rec || rec.isPlain || rec.deletedOrigin || !rec.editSpec || rec.editSpec.chatId !== ce.chatId) continue;
      if (rec.editSpec.msgId === ce.msgId) {
        rec.editSpec = rebindSpec(rec.editSpec);
      } else if (!validateEditTargetForChat(ce.chatId, rec.editSpec, false)) {
        applyInvalidatedEditConversion("recovered", rec);
      }
    }
    const parkedCd = chatDrafts.get(ce.chatId);
    if (parkedCd && parkedCd.editingState) {
      if (parkedCd.editingState.msgId === ce.msgId) {
        parkedCd.editingState = rebindSpec(parkedCd.editingState);
      } else if (!validateEditTargetForChat(ce.chatId, parkedCd.editingState, false)) {
        applyInvalidatedEditConversion("parked", parkedCd);
      }
    }
    if (editingState && editingState.chatId === ce.chatId && editingState.sessionId !== ce.sessionId) {
      if (editingState.msgId === ce.msgId) {
        editingState = rebindSpec(editingState);
        renderEditBanner();
      } else {
        const stillValid = validateEditTargetForChat(ce.chatId, editingState, true);
        if (stillValid) {
          editingState = stillValid;
          renderEditBanner();
        } else {
          applyInvalidatedEditConversion("active", null);
        }
      }
    }
    return { ok: true, newMsgId: editCommit.userMsg.id, newTailIds };
  });
}
function clearSavedEditForChat(chatId, sessionId, recoveryId = "", matchSnap = null){
  const cur = inFlightEditDrafts.get(chatId);
  if (cur && (!sessionId || cur.editSpec.sessionId === sessionId)) {
    // R15 P0-1: Verify exact submission token & snapshot identity so an older edit commit NEVER erases a newer v2!
    const sameSubmit = !matchSnap ||
      ((!matchSnap.submitToken || cur.submitToken === matchSnap.submitToken) &&
       snapshotMatchesDraft(
         cur.text, cur.attachments, cur.draftId, cur.sentDraftEpoch,
         matchSnap.sentPromptText, matchSnap.sentSlotIdsSig, matchSnap.sentDraftId, matchSnap.sentDraftEpoch
       ));
    if (sameSubmit) inFlightEditDrafts.delete(chatId);
  }
  // R10 P0-5 & R11 P0-2/P1-2:
  // - Never delete `deletedOrigin` drafts when deleting an unrelated auto-selected chat `chatId`!
  // - When `sessionId` is provided, NEVER delete other revisions in `recoveredEdits`!
  // - Always remove from the container BEFORE calling `safeInvalidateDraftId()` so active/parked copies stay alive!
  if (!sessionId) {
    for (const [rk, rec] of Array.from(recoveredEdits.entries())) {
      if (!rec || rec.deletedOrigin) continue;
      if ((rec.editSpec && rec.editSpec.chatId === chatId) || rec.ownerChatId === chatId) {
        recoveredEdits.delete(rk);
        if (rec.draftId) safeInvalidateDraftId(rec.draftId);
      }
    }
  } else if (recoveryId) {
    const rec = recoveredEdits.get(recoveryId);
    recoveredEdits.delete(recoveryId);
    if (rec && rec.draftId) safeInvalidateDraftId(rec.draftId);
  }
  const cd = chatDrafts.get(chatId);
  if (cd && cd.editingState && (!sessionId || cd.editingState.sessionId === sessionId)) {
    const canDropCd = !matchSnap || snapshotMatchesDraft(
      cd.text, cd.attachments, cd.draftId, matchSnap.sentDraftEpoch,
      matchSnap.sentPromptText, matchSnap.sentSlotIdsSig, matchSnap.sentDraftId, matchSnap.sentDraftEpoch
    );
    if (canDropCd) {
      chatDrafts.delete(chatId);
      if (cd.draftId) safeInvalidateDraftId(cd.draftId);
    }
  }
}
function clearUnsavedTurnsForChat(chatId){
  for (const [k, u] of Array.from(unsavedAssistantTurns.entries())) {
    if (u.chatId === chatId) unsavedAssistantTurns.delete(k);
  }
}
function getRecoveredEditsForChat(chatId){
  const list = [];
  for (const [rk, rec] of recoveredEdits.entries()){
    if (!rec) continue;
    if (rec.deletedOrigin) {
      list.push([rk, rec]);
      continue;
    }
    if (rec.editSpec && canceledEditSessions.has(rec.editSpec.sessionId)) continue;
    const matchChat = rec.ownerChatId === chatId || (rec.editSpec && rec.editSpec.chatId === chatId);
    if (matchChat) list.push([rk, rec]);
  }
  return list;
}
)HTML";

    static constexpr std::string_view kPart5 = R"HTML(function renderRecoveryBanner(){
  let rb = $("recoveryBanner");
  const list = getRecoveredEditsForChat(activeChatId);
  if (!list.length){
    if (rb) rb.remove();
    return;
  }
  if (!rb) {
    rb = document.createElement("div");
    rb.id = "recoveryBanner";
    rb.style.cssText = "display:flex;flex-direction:column;gap:4px;padding:4px 10px;margin-bottom:6px;border-radius:8px;background:rgba(245,158,11,.15);font-size:12px;";
    promptEl.parentNode.insertBefore(rb, promptEl);
  }
  rb.innerHTML = "";
  for (const [rk, rec] of list){
    const row = document.createElement("div");
    row.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;";
    const label = document.createElement("span");
    label.textContent = rec.deletedOrigin
      ? (lang === "ko" ? "삭제된 대화의 편집 초안이 보관되어 있습니다." : "Edit draft from deleted chat preserved.")
      : (rec.isPlain
          ? (lang === "ko" ? "임시 보관된 입력 초안이 있습니다." : "Preserved draft available.")
          : (lang === "ko"
              ? `실패한 메시지 #${rec.editSpec.index + 1} 편집 초안이 보관되어 있습니다.`
              : `Failed edit draft for message #${rec.editSpec.index + 1} preserved.`));
    const grp = document.createElement("div");
    grp.style.cssText = "display:flex;gap:6px;";
    const rBtn = document.createElement("button");
    rBtn.className = "msg-act";
    rBtn.textContent = lang === "ko" ? "복원" : "Restore";
    rBtn.onclick = () => {
      const curRec = recoveredEdits.get(rk);
      if (!curRec) return;
      syncSlotsFromExternalPending();
      // R10 P0-5/P0-6 & R11 P0-2/P1-1/P1-2:
      // - Park current composer with its OWN `draftId` and ordered `attachments`!
      // - Restore `deletedOrigin` OR missing-target edit drafts cleanly as normal sendable PLAIN drafts!
      const curTxt = promptEl.value || "";
      const curAtts = activeAttachments.slice();
      const curDraftId = activeDraftId;
      const curDeletedOrigin = Boolean(activeDraftDeletedOrigin);
      const curEd = (!curDeletedOrigin && editingState && editingState.chatId === activeChatId)
        ? Object.assign({}, editingState)
        : null;
      recoveredEdits.delete(rk);
      if (curTxt || curAtts.length || curEd) {
        const parkRid = makeRecoveryId();
        const parkSid = ++editSessionSeq;
        const parkSpec = curDeletedOrigin
          ? null
          : (curEd
              ? Object.assign({}, curEd, { sessionId: parkSid })
              : { chatId: activeChatId, msgId: "", index: -1, tailMsgIds: [], sessionId: parkSid });
        recoveredEdits.set(parkRid, {
          recoveryId: parkRid,
          draftId: curDraftId,
          ownerChatId: curDeletedOrigin ? null : activeChatId,
          deletedOrigin: curDeletedOrigin,
          editSpec: parkSpec,
          text: curTxt,
          attachments: curAtts,
          isPlain: curDeletedOrigin || !curEd
        });
      }
      draftEpoch++;
      activeDraftId = curRec.draftId || makeDraftId();
      activeDraftDeletedOrigin = Boolean(curRec.deletedOrigin);
      activeAttachments = Array.isArray(curRec.attachments) ? curRec.attachments.slice() : [];
      if (!(curTxt || curAtts.length || curEd)) {
        safeInvalidateDraftId(curDraftId);
      }
      const resolvedSpec = (!curRec.isPlain && !curRec.deletedOrigin)
        ? validateEditTargetForChat(activeChatId, curRec.editSpec, true)
        : null;
      if (!resolvedSpec) {
        if (!curRec.isPlain && !curRec.deletedOrigin) applyInvalidatedEditConversion("active", null);
        else clearEditMode(false, false);
        promptEl.value = curRec.text || "";
      } else {
        editingState = resolvedSpec;
        activeEditSessionId = editingState.sessionId;
        promptEl.value = curRec.text || "";
        renderEditBanner();
      }
      syncPendingFromSlots();
      renderImageStrip();
      renderRecoveryBanner();
    };
    const dBtn = document.createElement("button");
    dBtn.className = "msg-act";
    dBtn.textContent = lang === "ko" ? "폐기" : "Discard";
    dBtn.onclick = () => {
      const dead = recoveredEdits.get(rk);
      recoveredEdits.delete(rk);
      if (dead && dead.draftId) safeInvalidateDraftId(dead.draftId);
      renderRecoveryBanner();
    };
    grp.appendChild(rBtn);
    grp.appendChild(dBtn);
    row.appendChild(label);
    row.appendChild(grp);
    rb.appendChild(row);
  }
}
function isUnmodifiedInFlightEdit(chatId){
  const inFl = inFlightEditDrafts.get(chatId);
  if (!inFl || !editingState || editingState.sessionId !== inFl.editSpec.sessionId) return false;
  return activeDraftId === inFl.draftId &&
         draftEpoch === inFl.sentDraftEpoch &&
         (promptEl.value || "") === (inFl.text || "") &&
         slotIdsSig(activeAttachments) === inFl.sentSlotIdsSig;
}
function saveComposerDraft(fromId){
  if (!fromId) return;
  syncSlotsFromExternalPending();
  // Never overwrite `fromId`'s draft with a foreign deleted-chat edit draft.
  if (editingState && editingState.chatId && editingState.chatId !== fromId) return;
  const inFl = inFlightEditDrafts.get(fromId);
  // R9 P0-4, R10 P0-6 & R11 P0-3: Skip saving ONLY when draftId, text, attachment slots, AND draftEpoch ALL match the in-flight edit!
  if (isUnmodifiedInFlightEdit(fromId)) {
    const cd = chatDrafts.get(fromId);
    if (cd && cd.editingState && cd.editingState.sessionId === inFl.editSpec.sessionId &&
        cd.draftId === inFl.draftId && slotIdsSig(cd.attachments) === inFl.sentSlotIdsSig &&
        (cd.text || "") === (inFl.text || "")) {
      chatDrafts.delete(fromId);
    }
    return;
  }
  const txt = promptEl.value || "";
  const atts = activeAttachments.slice();
  const isModifiedInFlight = Boolean(inFl && editingState && editingState.sessionId === inFl.editSpec.sessionId);
  const ed = (!isModifiedInFlight && editingState && editingState.chatId === fromId)
    ? Object.assign({}, editingState)
    : null;
  if (txt || atts.length || ed) {
    chatDrafts.set(fromId, {
      draftId: activeDraftId,
      deletedOrigin: Boolean(activeDraftDeletedOrigin),
      text: txt,
      attachments: atts,
      editingState: ed
    });
  } else {
    const old = chatDrafts.get(fromId);
    chatDrafts.delete(fromId);
    if (old && old.draftId) safeInvalidateDraftId(old.draftId, true);
  }
}
function switchToChat(nextId, opts = {}){
  // R9 P0-3, R10 P0-4/P0-6, R11 P1-2 & R12 P1-1: Single unified active-chat transition with strict single-owner
  // `chatDrafts.delete(nextId)` transfer, preserved `deletedOrigin` metadata, and live edit-target validation!
  const skipSavePrev = Boolean(opts && opts.skipSavePrev);
  const explicitCancelPrev = Boolean(opts && opts.explicitCancelPrev);
  const skipRender = Boolean(opts && opts.skipRender);
  const prevId = activeChatId;
  if (prevId === nextId && !skipSavePrev) {
    $("sidebar").classList.remove("open");
    return;
  }
  if (prevId && !skipSavePrev) saveComposerDraft(prevId);
  draftEpoch++;
  clearEditMode(true, explicitCancelPrev);
  activeChatId = nextId;
  const saved = chatDrafts.get(nextId);
  if (saved) {
    chatDrafts.delete(nextId);
    activeDraftId = saved.draftId || makeDraftId();
    activeDraftDeletedOrigin = Boolean(saved.deletedOrigin);
    const validEdit = saved.editingState ? validateEditTargetForChat(nextId, saved.editingState, true) : null;
    if (validEdit) {
      editingState = validEdit;
      activeEditSessionId = editingState.sessionId;
      renderEditBanner();
    } else if (saved.editingState) {
      // R13 P0-3 & R14 P1-2/P2: Unified conversion when restored edit target or tail is invalid!
      applyInvalidatedEditConversion("active", null);
    }
    promptEl.value = saved.text || "";
    activeAttachments = Array.isArray(saved.attachments) ? saved.attachments.slice() : [];
    syncPendingFromSlots();
    renderImageStrip();
  } else {
    activeDraftId = makeDraftId();
    activeDraftDeletedOrigin = false;
    activeAttachments = [];
    syncPendingFromSlots();
    renderImageStrip();
  }
  if (!skipRender) {
    renderRecoveryBanner();
    $("sidebar").classList.remove("open");
    renderSidebar(); renderChat();
  }
}
function parkFailedEditDraft(chatId, sessionId, overrideSlots = null, convertToPlain = false, submitToken = 0){
  const saved = inFlightEditDrafts.get(chatId);
  if (!saved || (sessionId && saved.editSpec.sessionId !== sessionId)) return;
  if (submitToken && saved.submitToken && saved.submitToken !== submitToken) return;
  if (canceledEditSessions.has(saved.editSpec.sessionId)) {
    inFlightEditDrafts.delete(chatId);
    return;
  }
  // R14 P0-1: Check chat existence BEFORE deleting ownership from `inFlightEditDrafts`!
  // If `chatId` was remotely deleted (e.g. merged by `saveChatsSync` before `/v1/cancel` arrived), evacuate cleanly!
  if (!chats.some(x => x.id === chatId)) {
    if (overrideSlots) saved.attachments = overrideSlots.slice();
    evacuateRemoteDeletedChatDrafts(chatId);
    renderRecoveryBanner();
    return;
  }
  inFlightEditDrafts.delete(chatId);
  syncSlotsFromExternalPending();
  const makeParkedEntry = () => {
    const rid = makeRecoveryId();
    const newDid = makeDraftId();
    const newSid = ++editSessionSeq;
    const slots = overrideSlots
      ? overrideSlots.map(s => Object.assign({}, s, { draftId: newDid }))
      : (saved.images || []).map(u => makeReadySlot(u, newDid));
    const entry = {
      recoveryId: rid,
      draftId: newDid,
      ownerChatId: chatId,
      deletedOrigin: false,
      editSpec: Object.assign({}, saved.editSpec, { sessionId: newSid }),
      text: saved.text || "",
      attachments: slots,
      isPlain: false
    };
    if (convertToPlain) applyInvalidatedEditConversion("recovered", entry);
    return entry;
  };
  if (activeChatId === chatId) {
    // R8 P0-1, R9 P0-4/P0-5 & R10 P0-5: Treat `editingState` and `(text, attachments)` as ONE atomic unit,
    // and assign a unique `recoveryId` + fresh `sessionId` when parking into `recoveredEdits`!
    const alreadySameEdit = Boolean(editingState && editingState.sessionId === saved.editSpec.sessionId);
    if (alreadySameEdit) {
      const unmodified = activeDraftId === saved.draftId &&
                         draftEpoch === saved.sentDraftEpoch &&
                         (promptEl.value || "") === (saved.text || "") &&
                         slotIdsSig(activeAttachments) === saved.sentSlotIdsSig;
      if (unmodified) {
        if (convertToPlain) applyInvalidatedEditConversion("active", null);
        return;
      }
      const entry = makeParkedEntry();
      recoveredEdits.set(entry.recoveryId, entry);
      renderRecoveryBanner();
      return;
    }
    if (!editingState && !promptEl.value && !activeAttachments.length) {
      draftEpoch++;
      const entry = makeParkedEntry();
      activeDraftId = entry.draftId;
      activeDraftDeletedOrigin = Boolean(entry.deletedOrigin);
      if (entry.editSpec) {
        editingState = Object.assign({}, entry.editSpec);
        activeEditSessionId = editingState.sessionId;
        renderEditBanner();
      }
      promptEl.value = entry.text;
      activeAttachments = entry.attachments.slice();
      syncPendingFromSlots();
      renderImageStrip();
    } else {
      const entry = makeParkedEntry();
      recoveredEdits.set(entry.recoveryId, entry);
      renderRecoveryBanner();
    }
  } else {
    const existingX = chatDrafts.get(chatId);
    const xHasDraft = Boolean(existingX && (existingX.text || (existingX.attachments && existingX.attachments.length) || existingX.editingState));
    const entry = makeParkedEntry();
    if (xHasDraft || convertToPlain) {
      recoveredEdits.set(entry.recoveryId, entry);
      renderRecoveryBanner();
    } else {
      chatDrafts.set(chatId, {
        draftId: entry.draftId,
        deletedOrigin: Boolean(entry.deletedOrigin),
        text: entry.text,
        attachments: entry.attachments.slice(),
        editingState: entry.editSpec ? Object.assign({}, entry.editSpec) : null
      });
    }
  }
}
function clearEditMode(resetDraft = false, explicitCancel = true){
  const prevDid = activeDraftId;
  if (explicitCancel && editingState) {
    if (editingState.sessionId) canceledEditSessions.add(editingState.sessionId);
    clearSavedEditForChat(editingState.chatId, editingState.sessionId);
  }
  editingState = null;
  activeEditSessionId = 0;
  const eb = $("editBanner");
  if (eb) eb.remove();
  if (resetDraft) {
    draftEpoch++;
    activeDraftId = makeDraftId();
    activeDraftDeletedOrigin = false;
    promptEl.value = "";
    promptEl.style.height = "auto";
    activeAttachments = [];
    syncPendingFromSlots();
    renderImageStrip();
  }
  if (explicitCancel) {
    safeInvalidateDraftId(prevDid);
    renderRecoveryBanner();
  }
}
function renderEditBanner(){
  if (!editingState) return;
  let eb = $("editBanner");
  if (!eb) {
    eb = document.createElement("div");
    eb.id = "editBanner";
    eb.style.cssText = "display:flex;align-items:center;justify-content:space-between;padding:4px 10px;margin-bottom:6px;border-radius:8px;background:rgba(59,130,246,.14);font-size:12px;";
    promptEl.parentNode.insertBefore(eb, promptEl);
  }
  const idx = editingState.index;
  const label = lang === "ko" ? `메시지 #${idx + 1} 편집 중 (전송 시 반영)` : `Editing message #${idx + 1} (applied on send)`;
  eb.innerHTML = `<span>${label}</span>`;
  const cb = document.createElement("button");
  cb.className = "msg-act";
  cb.textContent = lang === "ko" ? "취소" : "Cancel";
  cb.onclick = () => {
    clearEditMode(true, true);
  };
  eb.appendChild(cb);
}
function showEditMode(chatId, idx, msgId){
  draftEpoch++;
  const tc = chats.find(x => x.id === chatId);
  const resolvedId = msgId || (tc && tc.messages && tc.messages[idx] ? tc.messages[idx].id : "");
  const tailIds = (tc && tc.messages && idx >= 0 && idx < tc.messages.length)
    ? tc.messages.slice(idx + 1).map(m => m ? m.id : "")
    : [];
  const sid = ++editSessionSeq;
  activeEditSessionId = sid;
  editingState = { chatId, msgId: resolvedId, index: idx, tailMsgIds: tailIds, sessionId: sid };
  renderEditBanner();
}

function applyI18n(){
  $("newChatBtn").textContent = t("newChat");
  $("settingsBtn").textContent = t("settings");
  $("promptBox").placeholder = t("placeholder");
  $("langBtn").textContent = lang === "ko" ? "EN" : "KO";
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
  sendBtn.textContent = abortCtrl ? t("stop") : t("send");
  document.querySelectorAll("[data-i18n]").forEach(el => { el.textContent = t(el.dataset.i18n); });
  // R5 P0-6: Pure banner re-render only — NEVER re-capture `tailMsgIds` or `sessionId`!
  if (editingState) renderEditBanner();
  renderRecoveryBanner();
  if (storageFullError) setStorageBanner(true);
  renderChat();
}

function applyTheme(){
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("vx_theme", theme);
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
}

function escHtml(s){
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}
)HTML";

    static constexpr std::string_view kPart6 = R"HTML(function renderMarkdown(src){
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

function wireCopyButtons(container, blocks){
  container.querySelectorAll(".copy-code").forEach(btn => {
    btn.onclick = () => {
      const b = blocks[Number(btn.dataset.idx)];
      if (!b) return;
      navigator.clipboard?.writeText(b.code).then(() => {
        btn.textContent = t("copied");
        setTimeout(() => btn.textContent = t("copy"), 1200);
      });
    };
  });
}

function renderSidebar(){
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
    del.onclick = async e => {
      e.stopPropagation();
      await deleteChatTransaction(c.id);
      renderRecoveryBanner(); renderSidebar(); if (!abortCtrl) renderChat();
    };
    item.onclick = () => {
      switchToChat(c.id);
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
    navigator.clipboard?.writeText(msg.text || "").then(() => {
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
      if (isStreamOrCommitBusy()) return;
      activeDraftId = makeDraftId();
      activeDraftDeletedOrigin = false;
      promptEl.value = msg.text || "";
      activeAttachments = (msg.images || []).map(u => makeReadySlot(u, activeDraftId));
      syncPendingFromSlots();
      renderImageStrip();
      showEditMode(activeChat().id, idx, msg.id);
      promptEl.focus();
    };
    acts.appendChild(edBtn);
  } else if (idx === activeChat().messages.length - 1){
    const rgBtn = document.createElement("button");
    rgBtn.className = "msg-act";
    rgBtn.textContent = t("regen");
    rgBtn.onclick = () => {
      if (isStreamOrCommitBusy()) return;
      clearEditMode(Boolean(editingState));
      // BX P0-5: Keep the previous good assistant message intact in memory & localStorage during Regenerate;
      // exclude it only from the outgoing API request and replace it ONLY once regeneration succeeds.
      const c = activeChat();
      const parentUser = (idx > 0 && c.messages[idx - 1] && c.messages[idx - 1].role === "user") ? c.messages[idx - 1] : null;
      runAssistantTurn({
        chatId: c.id,
        messagesSnapshot: c.messages.slice(0, idx),
        startedAt: Math.max(Date.now(), Number(c.updatedAt) || 0),
        replaceMsgId: msg.id,
        excludeFromIdx: idx,
        parentUserMsg: parentUser
      });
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
  const pendingForChat = Array.from(unsavedAssistantTurns.values()).filter(
    u => !u.dismissed && (u.chatId === c.id || (u.conflicted && !chats.some(x => x.id === u.chatId)))
  );
  if (!c.messages.length && !pendingForChat.length){
    chatEl.innerHTML = `<div class="empty"><h2>${t("emptyTitle")}</h2><p>${t("emptyDesc")}</p></div>`;
    return;
  }
  c.messages.forEach((m, i) => chatEl.appendChild(buildMsgNode(m, i).wrap));
  // R8 P0-3: Render non-destructive recovery controls for any quota-unsaved assistant turns on this chat
  // (including conflicted turns whose parent was edited/deleted in another tab!) so answers are NEVER silently lost.
  for (const u of pendingForChat){
    const card = document.createElement("div");
    card.className = "msg assistant unsaved-recovery";
    const head = document.createElement("div");
    head.className = "msg-head";
    const note = u.conflicted
      ? (lang === "ko" ? "미저장 답변 (다른 탭 변경과 충돌 — 보관 중)" : "Unsaved reply (remote conflict — preserved)")
      : (lang === "ko" ? "미저장 답변 (저장 공간 확보 후 재저장 가능)" : "Unsaved reply (free space & retry save)");
    head.innerHTML = `<span>${note}</span>`;
    const acts = document.createElement("div");
    acts.className = "msg-actions";
    const cpBtn = document.createElement("button");
    cpBtn.className = "msg-act";
    cpBtn.textContent = t("copy");
    cpBtn.onclick = () => { navigator.clipboard?.writeText(u.msg.text || ""); };
    const retryBtn = document.createElement("button");
    retryBtn.className = "msg-act";
    retryBtn.textContent = lang === "ko" ? "재저장" : "Retry Save";
    retryBtn.onclick = async () => {
      if (u.conflicted) {
        // R9 P0-2, P0-3 & P0-7: Always preserve parent text AND images, re-bind assistant `parentUserMsgId`,
        // commit via clone-first `saveChats(mutateFn)`, and switch cleanly via `switchToChat(nc.id)`!
        const nc = newChatObj();
        const pImgs = Array.isArray(u.parentUserImages) ? u.parentUserImages.slice() : [];
        nc.title = (u.parentUserText || (pImgs.length ? "Image chat" : "Recovered reply")).slice(0, 34);
        const ansCopy = Object.assign({}, u.msg);
        if (u.parentUserText || pImgs.length || u.parentUserMsgId) {
          const newUserId = makeMsgId();
          nc.messages.push({ id: newUserId, role: "user", text: u.parentUserText || "", images: pImgs });
          ansCopy.parentUserMsgId = newUserId;
        }
        nc.messages.push(ansCopy);
        touchChat(nc);
        const ok = await saveChats(candChats => { candChats.unshift(nc); });
        if (ok) {
          unsavedAssistantTurns.delete(u.key);
          switchToChat(nc.id);
          return;
        }
      } else {
        // R9 P0-2: NEVER call `touchChat()` on live `chats` before save! Let `saveChats()` clone, touch, and commit only on success.
        await saveChats();
      }
      renderSidebar(); renderChat();
    };
    const disBtn = document.createElement("button");
    disBtn.className = "msg-act";
    disBtn.textContent = lang === "ko" ? "닫기" : "Dismiss";
    disBtn.onclick = () => {
      // R10 P0-2: Hide UI card ONLY for non-conflicted turns so `unsavedAssistantTurns` continues
      // tracking rev-bump until actual persistence succeeds!
      if (u.conflicted) unsavedAssistantTurns.delete(u.key);
      else u.dismissed = true;
      renderChat();
    };
    acts.appendChild(cpBtn);
    acts.appendChild(retryBtn);
    acts.appendChild(disBtn);
    head.appendChild(acts);
    card.appendChild(head);
    if (u.conflicted) {
      const body = document.createElement("div");
      body.className = "md";
      body.textContent = u.msg.text || "";
      card.appendChild(body);
    }
    chatEl.appendChild(card);
  }
  chatEl.scrollTop = chatEl.scrollHeight;
}

function renderImageStrip(){
  syncSlotsFromExternalPending();
  syncPendingFromSlots();
  const strip = $("imgStrip");
  strip.innerHTML = "";
  activeAttachments.forEach((slot, i) => {
    const box = document.createElement("div");
    box.className = "img-thumb" + (slot.status === "error" ? " err" : (slot.status === "pending" ? " loading" : ""));
    if (slot.status === "ready" && slot.dataUrl) {
      const img = document.createElement("img");
      img.src = slot.dataUrl;
      box.appendChild(img);
    } else {
      const tag = document.createElement("span");
      tag.textContent = slot.status === "error" ? "ERR" : "...";
      box.appendChild(tag);
    }
    const rm = document.createElement("button");
    rm.innerHTML = "&times;";
    rm.onclick = () => { draftEpoch++; activeAttachments.splice(i, 1); syncPendingFromSlots(); renderImageStrip(); };
    box.appendChild(rm);
    strip.appendChild(box);
  });
}

function addImageFiles(files){
  // R10 P0-6 & P1-1: Bind every FileReader read to a draft-owned ordered slot (`draftId` + `seq` + `promise`)
  // so Restore swaps & chat switches keep pending reads attached strictly to their originating draft, and
  // `sendOrStop()` awaits all pending reads before snapshotting!
  syncSlotsFromExternalPending();
  const targetDraftId = activeDraftId;
  for (const f of files){
    if (!f || !f.type.startsWith("image/")) continue;
    draftEpoch++;
    let resolveSlot = () => {};
    const promise = new Promise(res => { resolveSlot = res; });
    const seq = ++attachSeq;
    const slot = { id: "att_" + seq, seq, draftId: targetDraftId, status: "pending", dataUrl: "", error: "", promise };
    activeAttachments.push(slot);
    const r = new FileReader();
    r.onload = () => {
      if (!isDraftIdAlive(slot.draftId)) {
        slot.status = "cancelled";
        resolveSlot(null);
        return;
      }
      slot.status = "ready";
      slot.dataUrl = r.result;
      if (activeDraftId === slot.draftId) {
        syncPendingFromSlots();
        renderImageStrip();
      }
      resolveSlot(r.result);
    };
    r.onerror = () => {
      if (!isDraftIdAlive(slot.draftId)) {
        slot.status = "cancelled";
        resolveSlot(null);
        return;
      }
      slot.status = "error";
      slot.error = (r.error && r.error.message) ? r.error.message : "Image read error";
      if (activeDraftId === slot.draftId) {
        syncPendingFromSlots();
        renderImageStrip();
      }
      resolveSlot(null);
    };
    r.readAsDataURL(f);
  }
  syncPendingFromSlots();
  renderImageStrip();
}

function authHeaders(){
  const h = { "Content-Type": "application/json" };
  const k = ($("apiKey").value || "").trim();
  if (k) h["Authorization"] = "Bearer " + k;
  return h;
}
)HTML";

    static constexpr std::string_view kPart7 = R"HTML(function getSelectedRealModelId(){
  const ms = $("modelSelect");
  if (!ms || !ms.value) return "";
  const opts = Array.from(ms.options || []);
  const selOpt = opts.find(o => o && o.value === ms.value);
  if (selOpt && selOpt.dataset && selOpt.dataset.provisional === "1") return "";
  return ms.value;
}
function isProvisionalModelId(id){
  if (!id) return false;
  const ms = $("modelSelect");
  const opts = Array.from((ms && ms.options) || []);
  const opt = opts.find(o => o && o.value === id);
  if (opt && opt.dataset && opt.dataset.provisional === "1") return true;
  if (serverInfo.provisional && serverInfo.model === id && !modelsCatalog.some(m => m.id === id)) return true;
  return false;
}

async function pollStatus(){
  try {
    const r = await fetch("/health");
    const d = await r.json();
    const pill = $("statusPill"), txt = $("statusTxt"), banner = $("loadBanner");
    if (r.status === 503 || d.status === "loading" || d.status === "swapping"){
      serverInfo = Object.assign({}, d, {
        status: d.status || "loading",
        loaded: false,
        provisional: true
      });
      modelsCatalog = modelsCatalog.map(m => Object.assign({}, m, { loaded: false }));
      pill.className = "pill warn";
      txt.textContent = d.status === "swapping" ? "swapping..." : "loading...";
      banner.textContent = t("loadingModel") + (d.model ? " (" + d.model + ")" : "");
      banner.classList.add("show");
      const ms = $("modelSelect");
      if (d.model && !ms.options.length){
        const opt = document.createElement("option");
        opt.value = d.model;
        opt.textContent = d.model;
        opt.dataset.provisional = "1";
        opt.selected = true;
        ms.appendChild(opt);
      }
      return;
    }
    if (!stickyErrorBanner && !storageFullError) banner.classList.remove("show");
    serverInfo = Object.assign({}, d, { provisional: false });
    if (d.loaded === false) {
      // P1-2: Invalidate stale `loaded: true` entries immediately when /health reports unloaded.
      modelsCatalog = modelsCatalog.map(m => Object.assign({}, m, { loaded: false }));
    }
    pill.className = "pill ok";
    txt.textContent = d.loaded === false ? "idle" : ((d.drafter ? "Spec " : "") + (d.kv_mode || t("ready")));
    if (Number.isFinite(d.max_context) && d.max_context > 0) $("maxTok").max = String(d.max_context);
    // BX P1-2: Guard against negative default_max_tokens (-1 = unlimited) so max_tokens is never set to -1!
    if (Number.isFinite(d.default_max_tokens) && d.default_max_tokens > 0 && !$("maxTok").dataset.touched){
      const cap = (Number.isFinite(d.max_context) && d.max_context > 64)
        ? Math.min(d.default_max_tokens, d.max_context - 64)
        : d.default_max_tokens;
      $("maxTok").value = String(Math.max(1, cap));
    }
    $("attachBtn").style.display = (d.vision === false) ? "none" : "inline-flex";
    const ms = $("modelSelect");
    const mr = await fetch("/v1/models", { headers: authHeaders() });
    if (mr.ok){
      const md = await mr.json();
      modelsCatalog = Array.isArray(md.data) ? md.data : [];
      if (d.loaded === false) {
        modelsCatalog = modelsCatalog.map(m => Object.assign({}, m, { loaded: false }));
      }
      // R5 P1-1 & P1-4: Ignore provisional 503 placeholders, but NEVER clear or auto-replace an explicitly
      // chosen REAL model (`userSelectedModelId`) when it disappears from `/v1/models`!
      const prevRealVal = userSelectedModelId || getSelectedRealModelId();
      const hasPrevInCat = Boolean(prevRealVal && modelsCatalog.some(m => m.id === prevRealVal));
      const keepMissingExplicit = Boolean(userSelectedModelId && !hasPrevInCat);
      const preferredVal = hasPrevInCat
        ? prevRealVal
        : (keepMissingExplicit ? userSelectedModelId : (d.model || ""));
      ms.innerHTML = "";
      for (const m of modelsCatalog){
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = (m.loaded ? "* " : "") + m.id;
        opt.dataset.provisional = "0";
        if (m.id === preferredVal || (!preferredVal && m.loaded)) opt.selected = true;
        ms.appendChild(opt);
      }
      if (keepMissingExplicit){
        const opt = document.createElement("option");
        opt.value = userSelectedModelId;
        opt.textContent = userSelectedModelId + " (unavailable)";
        opt.dataset.provisional = "0";
        opt.dataset.unavailable = "1";
        opt.selected = true;
        ms.appendChild(opt);
      }
      if (!ms.options.length && d.model){
        const opt = document.createElement("option");
        opt.value = d.model; opt.textContent = d.model; opt.dataset.provisional = "0"; opt.selected = true; ms.appendChild(opt);
      }
      if (ms.options.length) {
        const chosenOpt = Array.from(ms.options).find(o => o.selected) || ms.options[0];
        ms.value = chosenOpt.value;
      }
    } else if (d.loaded === false && ms.options.length) {
      for (const opt of ms.options) opt.textContent = opt.value;
    }
    const sr = await fetch("/slots", { headers: authHeaders() });
    if (sr.ok){
      const sd = await sr.json();
      const kp = sd.kv_pool || {};
      const tot = kp.total_pages || 0;
      const used = (kp.active_pinned_pages || 0) + (kp.cached_evictable_pages || 0);
      const pct = tot > 0 ? Math.min(100, Math.round(used * 100 / tot)) : 0;
      const act = Array.isArray(sd) ? sd.filter(s => s.is_processing).length : ((sd.telemetry && sd.telemetry.active_slots) || 0);
      const mx = Array.isArray(sd) ? sd.length : (sd.max_slots || 1);
      $("kvTxt").textContent = `S:${act}/${mx} KV:${pct}%`;
      $("kvFill").style.width = pct + "%";
    }
  } catch {
    $("statusPill").className = "pill err";
    $("statusTxt").textContent = t("offline");
  }
}

async function ensureModelLoaded(modelId){
  // R4 P1-2, P1-3, P1-4 & P1-5:
  // - Separate provisional 503 loading placeholders from explicitly chosen real model IDs.
  // - NEVER silently substitute another model when an explicitly selected real model disappears.
  // - Deduplicate concurrent `/v1/models/load` calls per model ID via `inFlightLoads`.
  const explicitId = (modelId && !isProvisionalModelId(modelId)) ? modelId : "";
  if (explicitId && (modelsCatalog.length > 1 || (serverInfo.model && explicitId !== serverInfo.model))) {
    userSelectedModelId = explicitId;
  }
  if (explicitId && inFlightLoads.has(explicitId)) {
    return await inFlightLoads.get(explicitId);
  }
  let targetId = explicitId || getSelectedRealModelId() || (!serverInfo.provisional ? (serverInfo.model || "") : "");
  if (!targetId || serverInfo.loaded === false || serverInfo.provisional || (!serverInfo.model && !modelsCatalog.length)) {
    await pollStatus();
    if (serverInfo.provisional || serverInfo.status === "loading" || serverInfo.status === "swapping") {
      throw new Error(serverInfo.status === "swapping"
        ? "Model swap is in progress — please wait until it finishes."
        : "Model is still loading — please wait until startup finishes.");
    }
    // P1-2: Keep explicitly chosen real model ID (`explicitId`) even if absent from refreshed catalog;
    // only provisional/empty placeholders adopt the newly confirmed server/catalog model ID!
    targetId = explicitId || getSelectedRealModelId() || serverInfo.model || (modelsCatalog[0] ? modelsCatalog[0].id : "");
  }
  if (!targetId) {
    throw new Error("Model is still loading — please wait until a model is available.");
  }
  if (inFlightLoads.has(targetId)) {
    return await inFlightLoads.get(targetId);
  }
  const entry = modelsCatalog.find(m => m.id === targetId);
  // P1-1: Never trigger unnecessary `/v1/models/load` on an already-loaded server when `targetId` is active.
  if (serverInfo.loaded !== false && !serverInfo.provisional) {
    if (entry && entry.loaded === true) return targetId;
    if (serverInfo.model && serverInfo.model === targetId) return targetId;
    if (modelsCatalog.length === 1 && entry && entry.loaded !== false) return targetId;
  }
  const loadPromise = (async () => {
    const banner = $("loadBanner");
    if (banner) {
      banner.textContent = t("loadingModel") + " (" + targetId + ")";
      banner.classList.add("show");
    }
    const lr = await fetch("/v1/models/load", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({ model: targetId })
    });
    if (!lr.ok) {
      throw new Error(`Model '${targetId}' load failed (HTTP ${lr.status}): ` + await lr.text());
    }
    // P1-3: Pin the loaded model from `/v1/models/load` response (or `targetId`), rejecting mismatch!
    let loadedModel = targetId;
    try {
      const ld = await lr.json();
      if (ld && typeof ld.model === "string" && ld.model) {
        if (explicitId && ld.model !== explicitId) {
          throw new Error(`Model mismatch: requested '${explicitId}', server loaded '${ld.model}'`);
        }
        loadedModel = ld.model;
      }
    } catch (e) {
      if (e && e.message && e.message.startsWith("Model mismatch:")) throw e;
    }
    try { await pollStatus(); } catch {}
    return loadedModel;
  })();
  inFlightLoads.set(targetId, loadPromise);
  try {
    return await loadPromise;
  } finally {
    if (inFlightLoads.get(targetId) === loadPromise) inFlightLoads.delete(targetId);
  }
}
)HTML";

    static constexpr std::string_view kPart8 = R"HTML(async function runAssistantTurn(opts = {}){
  if (isStreamOrCommitBusy()) return;
  stickyErrorBanner = false;
  // R4 P1-1: Pin target chat & message snapshot explicitly; never re-read `activeChat()` after async awaits!
  const targetChat = (opts.chatId && chats.find(x => x.id === opts.chatId)) || activeChat();
  const streamChatId = opts.chatId || targetChat.id;
  const streamStartedAt = Number.isFinite(opts.startedAt) ? opts.startedAt : Math.max(Date.now(), Number(targetChat.updatedAt) || 0);
  const srcMsgs = Array.isArray(opts.messagesSnapshot)
    ? opts.messagesSnapshot.slice()
    : ((typeof opts.excludeFromIdx === "number" && opts.excludeFromIdx >= 0)
        ? targetChat.messages.slice(0, opts.excludeFromIdx)
        : targetChat.messages.slice());
  let parentUser = opts.parentUserMsg || null;
  if (!parentUser) {
    for (let i = srcMsgs.length - 1; i >= 0; --i) {
      if (srcMsgs[i] && srcMsgs[i].role === "user") { parentUser = srcMsgs[i]; break; }
    }
  }
  const apiMessages = [];
  const sys = ($("sysPrompt").value || "").trim();
  if (sys) apiMessages.push({ role: "system", content: sys });
  for (const m of srcMsgs){
    if (m.role === "user" && m.images && m.images.length){
      const parts = m.images.map(u => ({ type: "image_url", image_url: { url: u } }));
      if (m.text) parts.push({ type: "text", text: m.text });
      apiMessages.push({ role: "user", content: parts });
    } else {
      const o = { role: m.role, content: m.text || "" };
      if (m.reasoning) o.reasoning_content = m.reasoning;
      if (m.tool_calls && m.tool_calls.length) o.tool_calls = m.tool_calls;
      apiMessages.push(o);
    }
  }

  // P0-2 & BX P0-5: Do NOT push an empty assistant placeholder into `c.messages` or `localStorage` before tokens arrive!
  // Render a transient streaming DOM node and bind `activeStream` strictly to `parentUserMsgId`.
  const requestedModel = opts.pinnedModel || getSelectedRealModelId();
  const initialModel = requestedModel || (!serverInfo.provisional ? (serverInfo.model || "") : "");
  const aMsg = {
    id: makeMsgId(),
    parentUserMsgId: parentUser ? parentUser.id : "",
    role: "assistant",
    model: initialModel,
    text: "",
    reasoning: "",
    tool_calls: [],
    thinkSec: 0,
    meta: null
  };
  const streamSpec = {
    chatId: streamChatId,
    msgId: aMsg.id,
    parentUserMsgId: parentUser ? parentUser.id : "",
    parentUserText: parentUser ? (parentUser.text || "") : "",
    parentUserImages: (parentUser && Array.isArray(parentUser.images)) ? parentUser.images.slice() : [],
    parentUserImgSig: parentUser ? imgSig(parentUser.images) : "[]",
    replaceMsgId: opts.replaceMsgId || "",
    startedAt: streamStartedAt,
    msg: aMsg
  };
  activeStream = streamSpec;
  const streamNode = buildMsgNode(aMsg, srcMsgs.length);
  if (activeChatId === streamChatId) {
    renderChat();
    chatEl.appendChild(streamNode.wrap);
    chatEl.scrollTop = chatEl.scrollHeight;
  }
  const wrap = streamNode.wrap;
  const bodyEl = streamNode.body;
  let thinkDetails = null, thinkBody = null, thinkSum = null;
  let thinkT0 = 0;
  let streamError = "";
  let aborted = false;
  let sawDone = false;
  let finishReason = "";
  let modelMismatch = false;

  abortCtrl = new AbortController();
  sendBtn.textContent = t("stop");
  sendBtn.className = "danger";

  try {
    const chosenModel = opts.pinnedModel || await ensureModelLoaded(requestedModel);
    if (abortCtrl && abortCtrl.signal && abortCtrl.signal.aborted) {
      aborted = true;
      return;
    }
    aMsg.model = chosenModel;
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
    const parsedMaxTok = parseInt($("maxTok").value || "4096", 10);
    if (Number.isFinite(parsedMaxTok) && parsedMaxTok >= 1) reqBody.max_tokens = parsedMaxTok;
    const seedStr = ($("seedBox").value || "").trim();
    if (seedStr !== "") reqBody.seed = parseInt(seedStr, 10);
    const rawSchema = ($("schemaBox").value || "").trim();
    if (rawSchema){
      reqBody.response_format = { type: "json_schema", json_schema: { name: "custom", strict: true, schema: JSON.parse(rawSchema) } };
    }

    const resp = await fetch("/v1/chat/completions", {
      method: "POST", headers: authHeaders(), body: JSON.stringify(reqBody), signal: abortCtrl.signal
    });
    if (!resp.ok){
      streamError = `HTTP ${resp.status}: ` + await resp.text();
      bodyEl.textContent = streamError;
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "", finalMeta = null, finalUsage = null, renderTick = 0;
    const paintMd = () => {
      const r = renderMarkdown(aMsg.text);
      bodyEl.innerHTML = r.html;
      wireCopyButtons(bodyEl, r.blocks);
      chatEl.scrollTop = chatEl.scrollHeight;
    };
    const processFrame = frame => {
      for (const line of frame.split("\n")){
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") {
          sawDone = true;
          continue;
        }
        const ev = JSON.parse(payload);
        // BX P1-2: Surface HTTP-200 SSE `{"error": ...}` immediately and never persist an empty assistant message.
        if (ev && ev.error){
          streamError = typeof ev.error === "string" ? ev.error : (ev.error.message || JSON.stringify(ev.error));
          break;
        }
        // R4 P1-3: Verify SSE `ev.model` matches requested `chosenModel`; never mis-label an `A` reply as `B`!
        if (ev && typeof ev.model === "string" && ev.model) {
          if (chosenModel && ev.model !== chosenModel) {
            modelMismatch = true;
            streamError = `Model mismatch: requested '${chosenModel}', server responded with '${ev.model}'`;
            break;
          }
          aMsg.model = ev.model;
        }
        if (ev.choices && ev.choices.length){
          const ch0 = ev.choices[0];
          const fr = ch0 && ch0.finish_reason;
          if (typeof fr === "string" && fr) finishReason = fr;
          const delta = (ch0 && ch0.delta) || {};
          if (delta.reasoning_content){
            if (!thinkDetails){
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
            }
            aMsg.reasoning += delta.reasoning_content;
            aMsg.thinkSec = (performance.now() - thinkT0) / 1000;
            thinkSum.textContent = `${t("thinking")} (${aMsg.thinkSec.toFixed(1)}s)`;
            thinkBody.textContent = aMsg.reasoning;
          }
          if (delta.content){
            if (thinkDetails && thinkDetails.open && !aMsg.text) thinkDetails.open = false;
            aMsg.text += delta.content;
            const now = performance.now();
            if (now - renderTick > 45){ renderTick = now; paintMd(); }
          }
          if (delta.tool_calls && delta.tool_calls.length){
            for (const tc of delta.tool_calls) aMsg.tool_calls.push(tc);
          }
        }
        if (ev.meta_info) finalMeta = ev.meta_info;
        if (ev.usage) finalUsage = ev.usage;
      }
    };
    while (!streamError){
      const { value, done } = await reader.read();
      if (done) {
        buf += dec.decode();
        break;
      }
      buf += dec.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let idx;
      while (!streamError && (idx = buf.indexOf("\n\n")) !== -1){
        const frame = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        if (frame) processFrame(frame);
      }
    }
    if (!streamError && buf.trim()){
      processFrame(buf.replace(/\r\n/g, "\n").trim());
    }
    if (!streamError){
      paintMd();
      if (finalMeta && finalUsage){
        const cached = (finalUsage.prompt_tokens_details && finalUsage.prompt_tokens_details.cached_tokens) || 0;
        aMsg.meta = { toks: finalMeta.decode_tok_per_s || 0, tau: finalMeta.spec_accept_length || 1, ttft: finalMeta.prefill_ms || 0, cached, prompt: finalUsage.prompt_tokens || 0 };
      }
    }
  } catch (e){
    if (e && e.name === "AbortError") aborted = true;
    else streamError = (e && e.message) ? e.message : String(e);
  } finally {
    if (abortCtrl && abortCtrl.signal && abortCtrl.signal.aborted) aborted = true;
    // R15 P0-1: Keep `committingStream = true` and `sendBtn.disabled = true` until commit/cleanup finishes
    // so a second edit submission cannot race with an in-progress `commitEditStreamResult()` lock wait!
    committingStream = true;
    sendBtn.disabled = true;
    abortCtrl = null;
    activeStream = null;
    sendBtn.textContent = t("send");
    sendBtn.className = "";
    try {
      const hasFinalOutput = Boolean((aMsg.text && aMsg.text.trim()) || (aMsg.tool_calls && aMsg.tool_calls.length));
      const hasReasoning = Boolean(aMsg.reasoning && aMsg.reasoning.trim());
      const hasContent = hasFinalOutput || hasReasoning;
      const isRegen = Boolean(streamSpec.replaceMsgId);
      const editCommit = opts.editCommit || null;
      // R4 P0-4 & R6 P0-1: Require strict clean terminal completion + final output for BOTH Regenerate and Edit!
      // Partial EOF, server `/v1/cancel` (null finish_reason + [DONE]), reasoning-only length/stop, and content_filter
      // MUST preserve original history and edit draft untouched!
      const cleanComplete = !streamError && !modelMismatch && !aborted && sawDone && Boolean(finishReason) &&
        finishReason !== "error" && finishReason !== "content_filter" && hasFinalOutput;
      if (editCommit){
        if (!cleanComplete){
          parkFailedEditDraft(streamChatId, editCommit.editSpec.sessionId, null, false, editCommit.submitToken || 0);
          const editErr = streamError || (!aborted
            ? "Stream ended before completion; original conversation and edit draft preserved."
            : "");
          if (editErr){
            stickyErrorBanner = true;
            const b = $("loadBanner");
            if (b){ b.textContent = "Error: " + editErr; b.classList.add("show"); }
          }
          renderRecoveryBanner(); renderSidebar(); renderChat();
        } else {
          const cres = await commitEditStreamResult(editCommit, streamSpec, aMsg);
          if (cres && cres.ok){
            clearSavedEditForChat(streamChatId, editCommit.editSpec.sessionId, "", editCommit);
            if (editingState && editingState.sessionId === editCommit.editSpec.sessionId) {
              clearEditMode(false, false);
            }
            if (activeChatId === streamChatId && activeDraftId === editCommit.sentDraftId &&
                draftEpoch === editCommit.sentDraftEpoch && promptEl.value === editCommit.sentPromptText &&
                slotIdsSig(activeAttachments) === editCommit.sentSlotIdsSig){
              const oldDid = activeDraftId;
              activeDraftId = makeDraftId();
              activeDraftDeletedOrigin = false;
              promptEl.value = "";
              promptEl.style.height = "auto";
              activeAttachments = [];
              syncPendingFromSlots();
              renderImageStrip();
              safeInvalidateDraftId(oldDid);
            }
            renderRecoveryBanner(); renderSidebar(); renderChat(); pollStatus();
          } else {
            if (cres && cres.reason === "chat_deleted") {
              // R13 P0-2: Evacuate remote-deleted chat drafts BEFORE clearing `inFlightEditDrafts`!
              evacuateRemoteDeletedChatDrafts(streamChatId);
              clearSavedEditForChat(streamChatId, editCommit.editSpec.sessionId, "", editCommit);
              renderRecoveryBanner();
            } else if (cres && cres.reason === "canceled") {
              clearSavedEditForChat(streamChatId, editCommit.editSpec.sessionId, "", editCommit);
            } else {
              const invalidOrigin = Boolean(cres && (cres.reason === "tail_changed" || cres.reason === "msg_deleted"));
              parkFailedEditDraft(streamChatId, editCommit.editSpec.sessionId, null, invalidOrigin, editCommit.submitToken || 0);
            }
            if (cres && cres.reason && cres.reason !== "canceled" && cres.reason !== "storage_full"){
              stickyErrorBanner = true;
              const b = $("loadBanner");
              if (b){
                b.textContent = cres.reason === "tail_changed"
                  ? (lang === "ko" ? "다른 탭에서 새 대화가 추가되어 편집을 취소했습니다 — 초안을 보존했습니다." : "New messages were added in another tab — edit aborted and draft preserved.")
                  : (cres.reason === "msg_deleted"
                      ? (lang === "ko" ? "편집 중인 메시지가 다른 탭에서 삭제되었습니다 — 초안을 보존했습니다." : "Edited message was deleted in another tab — draft preserved.")
                      : (lang === "ko" ? "편집 중인 대화가 다른 탭에서 삭제되었습니다 — 초안을 보존했습니다." : "Edited chat was deleted in another tab — draft preserved."));
                b.classList.add("show");
              }
            }
            renderSidebar(); renderChat();
          }
        }
      } else if (modelMismatch || (isRegen && !cleanComplete)){
        const regenErr = streamError || (!aborted ? "Stream ended before completion; previous response preserved." : "");
        if (regenErr){
          stickyErrorBanner = true;
          const b = $("loadBanner");
          if (b){ b.textContent = "Error: " + regenErr; b.classList.add("show"); }
        }
        await commitStreamResult(streamSpec, null);
        renderSidebar(); renderChat();
      } else if (!hasContent){
        // P0-2 / BX P1-2 / BX P0-5: Never persist an empty assistant draft (error or abort); keep previous messages intact!
        if (streamError){
          stickyErrorBanner = true;
          const b = $("loadBanner");
          if (b){ b.textContent = "Error: " + streamError; b.classList.add("show"); }
        }
        await commitStreamResult(streamSpec, null);
        renderSidebar(); renderChat();
        if (streamError && activeChatId === streamChatId){
          const errEl = document.createElement("div");
          errEl.className = "msg assistant";
          errEl.textContent = "Error: " + streamError;
          chatEl.appendChild(errEl);
          chatEl.scrollTop = chatEl.scrollHeight;
        }
      } else {
        if (streamError) aMsg.text += `\n[Error: ${streamError}]`;
        await commitStreamResult(streamSpec, aMsg);
        renderRecoveryBanner(); renderSidebar(); renderChat(); pollStatus();
      }
    } finally {
      committingStream = false;
      sendBtn.disabled = false;
    }
    promptEl.focus();
  }
}
)HTML";

    static constexpr std::string_view kPart9 = R"HTML(async function sendOrStop(){
  if (abortCtrl){ abortCtrl.abort(); return; }
  if (isStreamOrCommitBusy()) return;
  syncSlotsFromExternalPending();
  const text = promptEl.value.trim();
  if (!text && !activeAttachments.length) return;
  stickyErrorBanner = false;
  // R12 P0-1: Guard strictly against missing `activeChatId` — NEVER silently fall back to `chats[0]`!
  const c = chats.find(x => x && x.id === activeChatId);
  if (!c) {
    stickyErrorBanner = true;
    const b = $("loadBanner");
    if (b){
      b.textContent = lang === "ko"
        ? "현재 대화를 찾을 수 없어 전송을 중단했습니다 — 초안을 보존했습니다."
        : "Active chat is no longer available — send aborted and draft preserved.";
      b.classList.add("show");
    }
    return;
  }
  const targetChatId = c.id;
  const curEdit = editingState ? Object.assign({}, editingState) : null;
  if (curEdit && curEdit.chatId !== targetChatId){
    stickyErrorBanner = true;
    const b = $("loadBanner");
    if (b){
      b.textContent = lang === "ko"
        ? "편집 중인 대화가 다른 탭에서 삭제되거나 변경되었습니다 — 초안을 보존했습니다."
        : "Edited chat was deleted or changed in another tab — draft preserved.";
      b.classList.add("show");
    }
    return;
  }
  const sentDraftId = activeDraftId;
  const sentSlots = activeAttachments.slice();
  const sentSlotIdsSig = slotIdsSig(sentSlots);
  const sentDraftEpoch = draftEpoch;
  const sentPromptText = promptEl.value;
  const requestedModel = getSelectedRealModelId();
  const submitToken = curEdit ? (++editSubmitSeq) : 0;
  // R11 P0-3 & R15 P0-1: Register `inFlightEditDrafts` SYNCHRONOUSLY with unique `submitToken` BEFORE first `await`!
  if (curEdit) {
    const cd = chatDrafts.get(targetChatId);
    if (cd && cd.editingState && cd.editingState.sessionId === curEdit.sessionId &&
        cd.draftId === sentDraftId && (cd.text || "") === sentPromptText &&
        slotIdsSig(cd.attachments) === sentSlotIdsSig) {
      chatDrafts.delete(targetChatId);
    }
    inFlightEditDrafts.set(targetChatId, {
      submitToken,
      draftId: sentDraftId,
      editSpec: Object.assign({}, curEdit),
      text: sentPromptText,
      attachments: sentSlots.slice(),
      images: sentSlots.filter(s => s && s.status === "ready" && s.dataUrl).map(s => s.dataUrl),
      sentImagesSig: "",
      sentSlotIdsSig,
      sentDraftEpoch
    });
    renderRecoveryBanner();
  }
  sendingPending = true;
  sendBtn.disabled = true;

  // R10 P1-1: Await ALL pending FileReader attachment slots for this draft BEFORE snapshotting & sending!
  const pendingSlots = sentSlots.filter(s => s && s.status === "pending" && s.promise);
  if (pendingSlots.length) {
    await Promise.all(pendingSlots.map(s => s.promise));
  }
  if (invalidatedDraftIds.has(sentDraftId) ||
      (curEdit && canceledEditSessions.has(curEdit.sessionId)) ||
      !chats.some(x => x.id === targetChatId)) {
    const chatGone = !chats.some(x => x.id === targetChatId);
    if (chatGone && !(curEdit && canceledEditSessions.has(curEdit.sessionId))) {
      evacuateRemoteDeletedChatDrafts(targetChatId);
      renderRecoveryBanner();
    }
    if (curEdit) {
      const inf = inFlightEditDrafts.get(targetChatId);
      if (inf && inf.editSpec.sessionId === curEdit.sessionId) inFlightEditDrafts.delete(targetChatId);
    }
    sendingPending = false;
    sendBtn.disabled = false;
    return;
  }
  if (sentSlots.some(s => s && s.status === "error")) {
    // R12 P0-2: If user switched away while an in-flight edit was awaiting FileReader, recover its text +
    // ALL attachment slots (ready + error) + edit mode via `parkFailedEditDraft(..., sentSlots)` instead of dropping!
    if (curEdit) {
      parkFailedEditDraft(targetChatId, curEdit.sessionId, sentSlots, false, submitToken);
    }
    sendingPending = false;
    sendBtn.disabled = false;
    stickyErrorBanner = true;
    const b = $("loadBanner");
    if (b){
      b.textContent = lang === "ko"
        ? "이미지 읽기에 실패했습니다 — 실패한 첨부를 제거한 뒤 다시 시도해 주세요."
        : "Image attachment failed to load — remove the failed image and try again.";
      b.classList.add("show");
    }
    renderImageStrip();
    return;
  }
  const imgsCopy = sentSlots
    .filter(s => s && s.status === "ready" && s.dataUrl)
    .sort((a, b) => a.seq - b.seq)
    .map(s => s.dataUrl);
  if (!text && !imgsCopy.length) {
    if (curEdit) {
      const inf = inFlightEditDrafts.get(targetChatId);
      if (inf && inf.editSpec.sessionId === curEdit.sessionId) inFlightEditDrafts.delete(targetChatId);
    }
    sendingPending = false;
    sendBtn.disabled = false;
    return;
  }
  const sentImagesSig = imgSig(imgsCopy);
  if (curEdit) {
    const inf = inFlightEditDrafts.get(targetChatId);
    if (inf && inf.editSpec.sessionId === curEdit.sessionId) {
      inf.images = imgsCopy.slice();
      inf.sentImagesSig = sentImagesSig;
    }
  }
  let chosenModel = "";
  try {
    // R4 P0-3: Verify model readiness & target model BEFORE mutating/truncating chat history or persisting user msg!
    chosenModel = await ensureModelLoaded(requestedModel);
  } catch (e) {
    if (curEdit) parkFailedEditDraft(targetChatId, curEdit.sessionId, null, false, submitToken);
    sendingPending = false;
    sendBtn.disabled = false;
    stickyErrorBanner = true;
    const b = $("loadBanner");
    if (b){ b.textContent = "Error: " + ((e && e.message) ? e.message : String(e)); b.classList.add("show"); }
    return;
  }
  // R5 P0-5 & R6 P1-1: Abort only if the user explicitly canceled this edit session while waiting for model load!
  if (curEdit && canceledEditSessions.has(curEdit.sessionId)){
    clearSavedEditForChat(targetChatId, curEdit.sessionId);
    sendingPending = false;
    sendBtn.disabled = false;
    return;
  }
  const userMsg = { id: makeMsgId(), role: "user", text, images: imgsCopy };
  let commitRes;
  try {
    commitRes = await withStoreLock(() => {
      const latestStored = readStoredChats();
      const merged = mergeChats(chats, latestStored, deletedTombstones, readDeletedTombstones());
      const baseChats = merged.chats.length ? merged.chats : [newChatObj()];
      const baseDeleted = merged.deleted;
      const dirtyIds = reconcileUnsavedTurns(baseChats, baseDeleted, latestStored);
      const finalizeUnchanged = (isChatDeletedReason = false) => {
        const candU = buildTouchedCandidate(baseChats, dirtyIds);
        const okU = persistMergedChats(candU, baseDeleted);
        chats = okU ? candU : baseChats;
        deletedTombstones = baseDeleted;
        evacuateAllDeletedChats(baseDeleted, chats);
        if (isChatDeletedReason) evacuateRemoteDeletedChatDrafts(targetChatId);
        ensureActiveChatExists(true);
      };
      if (curEdit && canceledEditSessions.has(curEdit.sessionId)){
        chats = baseChats;
        deletedTombstones = baseDeleted;
        return { ok: false, reason: "canceled" };
      }
      const liveIdx = baseChats.findIndex(x => x.id === targetChatId);
      const live = liveIdx >= 0 ? baseChats[liveIdx] : null;
      if (!live || isChatDeleted(targetChatId, live.updatedAt, baseDeleted)){
        finalizeUnchanged(true);
        return { ok: false, reason: "chat_deleted" };
      }
      if (curEdit){
        const mIdx = curEdit.msgId
          ? live.messages.findIndex(m => m && m.id === curEdit.msgId)
          : (curEdit.index >= 0 && curEdit.index < live.messages.length ? curEdit.index : -1);
        if (mIdx < 0){
          finalizeUnchanged();
          return { ok: false, reason: "msg_deleted" };
        }
        // R4 P0-4: Abort edit if another tab added/changed messages after the edited message!
        const liveTailIds = live.messages.slice(mIdx + 1).map(m => m ? m.id : "");
        const expTailIds = Array.isArray(curEdit.tailMsgIds) ? curEdit.tailMsgIds : null;
        const tailChanged = expTailIds !== null &&
          (liveTailIds.length !== expTailIds.length || liveTailIds.some((id, i) => id !== expTailIds[i]));
        if (tailChanged){
          finalizeUnchanged();
          return { ok: false, reason: "tail_changed" };
        }
        // R5 P0-4: Non-destructive edit — build outgoing snapshot WITHOUT truncating `live.messages` or clearing draft yet!
        chats = baseChats;
        deletedTombstones = baseDeleted;
        evacuateAllDeletedChats(baseDeleted, chats);
        const editSnap = live.messages.slice(0, mIdx).map(m => Object.assign({}, m));
        editSnap.push(userMsg);
        const startedAt = Math.max(Date.now(), Number(live.updatedAt) || 0);
        return { ok: true, isEdit: true, chatId: live.id, messages: editSnap, startedAt };
      }
      // R7 P0-1 & R9 P0-1/P0-2: Build outgoing user question + dirty reconciliations on clones FIRST!
      const candChats = buildTouchedCandidate(baseChats, dirtyIds);
      const nextChat = Object.assign(cloneChatShallow(live), {
        title: live.title || (text || "Image chat").slice(0, 34),
        messages: live.messages.concat([userMsg])
      });
      touchChat(nextChat);
      candChats[liveIdx] = nextChat;
      if (!persistMergedChats(candChats, baseDeleted)){
        chats = baseChats;
        deletedTombstones = baseDeleted;
        evacuateAllDeletedChats(baseDeleted, chats);
        ensureActiveChatExists(true);
        return { ok: false, reason: "storage_full" };
      }
      chats = candChats;
      deletedTombstones = baseDeleted;
      evacuateAllDeletedChats(baseDeleted, chats);
      ensureActiveChatExists(true);
      const msgSnap = nextChat.messages.map(m => Object.assign({}, m));
      const startedAt = Math.max(Date.now(), Number(nextChat.updatedAt) || 0);
      return { ok: true, isEdit: false, chatId: nextChat.id, messages: msgSnap, startedAt };
    });
  } finally {
    sendingPending = false;
    sendBtn.disabled = false;
  }
  if (!commitRes || !commitRes.ok){
    const r = commitRes ? commitRes.reason : "chat_deleted";
    const curSnap = curEdit ? { submitToken, sentDraftId, sentDraftEpoch, sentPromptText, sentSlotIdsSig } : null;
    if (r === "chat_deleted") {
      // R13 P0-2: Evacuate remote-deleted chat drafts BEFORE clearing `inFlightEditDrafts`!
      if (!(curEdit && canceledEditSessions.has(curEdit.sessionId))) {
        evacuateRemoteDeletedChatDrafts(targetChatId);
      }
      if (curEdit) clearSavedEditForChat(targetChatId, curEdit.sessionId, "", curSnap);
      renderRecoveryBanner();
    } else if (curEdit) {
      if (r === "canceled") clearSavedEditForChat(targetChatId, curEdit.sessionId, "", curSnap);
      else parkFailedEditDraft(targetChatId, curEdit.sessionId, null, r === "tail_changed" || r === "msg_deleted", submitToken);
    }
    if (r !== "canceled" && r !== "storage_full"){
      stickyErrorBanner = true;
      const b = $("loadBanner");
      if (b){
        b.textContent = r === "tail_changed"
          ? (lang === "ko" ? "다른 탭에서 새 대화가 추가되어 편집을 취소했습니다 — 초안을 보존했습니다." : "New messages were added in another tab — edit aborted and draft preserved.")
          : (r === "msg_deleted"
              ? (lang === "ko" ? "편집 중인 메시지가 다른 탭에서 삭제되었습니다 — 초안을 보존했습니다." : "Edited message was deleted in another tab — draft preserved.")
              : (lang === "ko" ? "편집 중인 대화가 다른 탭에서 삭제되었습니다 — 초안을 보존했습니다." : "Edited chat was deleted in another tab — draft preserved."));
        b.classList.add("show");
      }
    }
    renderSidebar(); renderChat();
    return;
  }
  if (commitRes.isEdit){
    // R5 P0-4/P0-5 & R6 P0-1/P1-1: Pass `editCommit` into `runAssistantTurn()` so history truncation & draft clear happen
    // ONLY AFTER strict cleanComplete & clone-first persistence!
    if (canceledEditSessions.has(curEdit.sessionId)) return;
    runAssistantTurn({
      chatId: commitRes.chatId,
      messagesSnapshot: commitRes.messages,
      startedAt: commitRes.startedAt,
      parentUserMsg: userMsg,
      pinnedModel: chosenModel,
      editCommit: { submitToken, editSpec: curEdit, userMsg, sentDraftId, sentDraftEpoch, sentPromptText, sentImagesSig, sentSlotIdsSig }
    });
    return;
  }
  // R4 P1-1, R5 P1-3, R8 P0-2 & R10 P1-1: Only clear composer if user is STILL on `targetChatId` and `sentDraftId`
  // with unchanged text & attachment slots!
  const parkedPlain = chatDrafts.get(targetChatId);
  if (parkedPlain && !parkedPlain.editingState && parkedPlain.draftId === sentDraftId &&
      parkedPlain.text === sentPromptText && slotIdsSig(parkedPlain.attachments) === sentSlotIdsSig) {
    chatDrafts.delete(targetChatId);
  }
  if (activeChatId === targetChatId && activeDraftId === sentDraftId &&
      draftEpoch === sentDraftEpoch && promptEl.value === sentPromptText &&
      slotIdsSig(activeAttachments) === sentSlotIdsSig){
    const oldDid = activeDraftId;
    activeDraftId = makeDraftId();
    activeDraftDeletedOrigin = false;
    promptEl.value = "";
    promptEl.style.height = "auto";
    activeAttachments = [];
    syncPendingFromSlots();
    renderImageStrip();
    safeInvalidateDraftId(oldDid);
  }
  renderSidebar(); renderChat();
  runAssistantTurn({
    chatId: commitRes.chatId,
    messagesSnapshot: commitRes.messages,
    startedAt: commitRes.startedAt,
    parentUserMsg: userMsg,
    pinnedModel: chosenModel
  });
}
)HTML";

    static constexpr std::string_view kPart10 = R"HTML(sendBtn.onclick = sendOrStop;
promptEl.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229){
    e.preventDefault();
    sendOrStop();
  }
});
promptEl.addEventListener("input", () => {
  draftEpoch++;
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
  const nc = newChatObj();
  chats.unshift(nc);
  switchToChat(nc.id);
  saveChats();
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
$("langBtn").onclick = () => { lang = lang === "ko" ? "en" : "ko"; localStorage.setItem("vx_lang", lang); applyI18n(); renderSidebar(); };
$("themeBtn").onclick = () => { theme = theme === "dark" ? "light" : "dark"; applyTheme(); };
$("settingsBtn").onclick = () => $("settingsPane").classList.toggle("open");
$("closeSettingsBtn").onclick = () => $("settingsPane").classList.remove("open");
$("menuBtn").onclick = () => $("sidebar").classList.add("open");
$("closeSideBtn").onclick = () => $("sidebar").classList.remove("open");
$("modelSelect").onchange = async () => {
  const id = getSelectedRealModelId();
  if (!id) return;
  userSelectedModelId = id;
  try {
    await ensureModelLoaded(id);
  } catch {}
};

window.addEventListener("storage", e => {
  if (e.key === CHATS_KEY || e.key === DELETED_KEY) {
    const latestStored = readStoredChats();
    const merged = mergeChats(chats, latestStored, deletedTombstones, readDeletedTombstones());
    chats = merged.chats.length ? merged.chats : [newChatObj()];
    deletedTombstones = merged.deleted;
    // R8 P0-3: Reconcile any quota-unsaved assistant turns so another tab's storage event NEVER wipes them!
    reconcileUnsavedTurns(chats, deletedTombstones, latestStored);
    // P0-2: Do NOT re-inject an uncommitted activeStream into `chats`; if another tab edited or deleted
    // the parent user message, `commitStreamResult` will cleanly discard the stale stream on completion.
    // R12 P0-3 & R13 P0-1/P0-2: Unified remote-delete evacuation for ALL tombstoned chats!
    evacuateAllDeletedChats(deletedTombstones, chats);
    // R15 P2: Proactively convert parked/recovered drafts whose edit target was modified in another tab!
    reconcileInvalidatedEditDrafts(chats);
    const prevActiveId = activeChatId;
    if (!chats.some(c => c.id === prevActiveId)) {
      evacuateForeignEditAndSwitch(prevActiveId, chats[0].id, true);
    }
    renderRecoveryBanner();
    renderSidebar();
    if (!abortCtrl) renderChat();
  } else if (e.key === "vx_lang" && e.newValue && e.newValue !== lang) {
    lang = e.newValue;
    applyI18n();
    renderSidebar();
  } else if (e.key === "vx_theme" && e.newValue && e.newValue !== theme) {
    theme = e.newValue;
    applyTheme();
  }
});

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
    combined.reserve(kPart1.size() + kPart2.size() + kPart3.size() + kPart4.size() + kPart5.size() + kPart6.size() + kPart7.size() + kPart8.size() + kPart9.size() + kPart10.size());
    combined.append(kPart1);
    combined.append(kPart2);
    combined.append(kPart3);
    combined.append(kPart4);
    combined.append(kPart5);
    combined.append(kPart6);
    combined.append(kPart7);
    combined.append(kPart8);
    combined.append(kPart9);
    combined.append(kPart10);
    return combined;
  }();
  return html;
}

}  // namespace vx::serve
