#include "serve/webui.h"

#include <string>
#include <string_view>

#ifndef CX_BRAND_NAME
#if defined(CX_ARCH_PACK_AMPERE)
#define CX_BRAND_NAME "AmpereXceed"
#elif defined(CX_ARCH_PACK_VOLTA)
#define CX_BRAND_NAME "VoltaXceed"
#else
#define CX_BRAND_NAME "CUDAXceed"
#endif
#endif

#ifndef VX_VERSION_STR
#define VX_VERSION_STR "dev"
#endif

namespace vx::serve {

std::string_view webui_favicon_svg() {
  static constexpr std::string_view kSvg = R"VXSVG(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<defs>
  <linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="#2563eb"/>
    <stop offset="55%" stop-color="#0ea5e9"/>
    <stop offset="100%" stop-color="#10b981"/>
  </linearGradient>
</defs>
<rect width="64" height="64" rx="16" fill="#0b1120"/>
<path d="M15 17h10l7 11 7-11h10L37 33l13 14H40l-8-10-8 10H14l13-14z" fill="url(#g)"/>
</svg>)VXSVG";
  return kSvg;
}

namespace {

// Each raw string literal chunk is kept strictly under 12 KB so MSVC (16,380-byte C2026 limit), GCC, and Clang compile cleanly.
std::string build_webui_html() {
  static constexpr std::string_view kChunks[] = {
      R"VXUI(<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1"/>
<title>)VXUI",
      CX_BRAND_NAME,
      R"VXUI( Studio</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg"/>
<style>
:root[data-theme="dark"]{
  --bg:#090d16;--bg-elev:#0f1624;--bg-card:#131c2e;--bg-hover:#1a2640;--bg-input:#0c1322;
  --border:#22304d;--border-soft:#19233a;--text:#ecf2ff;--text-dim:#94a3b8;--text-mute:#64748b;
  --accent:#38bdf8;--accent-2:#3b82f6;--accent-glow:rgba(56,189,248,.16);
  --ok:#10b981;--warn:#f59e0b;--err:#ef4444;--think-bg:#111a2c;--code-bg:#080c14;
  --user-msg:linear-gradient(135deg,#1d4ed8,#0284c7);--user-text:#ffffff;
  --shadow:0 12px 32px rgba(0,0,0,.42);
}
:root[data-theme="light"]{
  --bg:#f4f7fb;--bg-elev:#ffffff;--bg-card:#ffffff;--bg-hover:#eef3fa;--bg-input:#f8fafd;
  --border:#d5dfec;--border-soft:#e5ecf5;--text:#0f172a;--text-dim:#475569;--text-mute:#64748b;
  --accent:#0284c7;--accent-2:#2563eb;--accent-glow:rgba(2,132,199,.12);
  --ok:#059669;--warn:#d97706;--err:#dc2626;--think-bg:#f1f5fb;--code-bg:#0f172a;
  --user-msg:linear-gradient(135deg,#2563eb,#0284c7);--user-text:#ffffff;
  --shadow:0 8px 24px rgba(15,23,42,.07);
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Pretendard","Segoe UI",Roboto,Helvetica,Arial,sans-serif;font-size:14px;line-height:1.55;-webkit-font-smoothing:antialiased}
button,input,select,textarea{font:inherit;color:inherit}
button{cursor:pointer;border:none;background:none}
a{color:var(--accent);text-decoration:none}
.app{display:grid;grid-template-columns:272px 1fr;grid-template-rows:58px 1fr;height:100vh;overflow:hidden}
.topbar{grid-column:1/-1;display:flex;align-items:center;justify-content:space-between;padding:0 16px;background:var(--bg-elev);border-bottom:1px solid var(--border);gap:12px;z-index:20}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:15.5px;letter-spacing:-.01em;white-space:nowrap}
.brand-logo{width:30px;height:30px;border-radius:9px;background:linear-gradient(135deg,#2563eb,#06b6d4 60%,#10b981);display:grid;place-items:center;color:#fff;font-weight:900;font-size:14px;box-shadow:0 4px 14px rgba(14,165,233,.32)}
.ver-pill{font-size:11px;font-weight:600;padding:2px 7px;border-radius:999px;background:var(--accent-glow);color:var(--accent);border:1px solid rgba(56,189,248,.28)}
.nav-tabs{display:flex;align-items:center;gap:3px;background:var(--bg-input);padding:4px;border-radius:11px;border:1px solid var(--border-soft);flex-shrink:0;overflow-x:auto;scrollbar-width:none}
.nav-tabs::-webkit-scrollbar{display:none}
.nav-tab{padding:6px 11px;border-radius:8px;font-weight:600;font-size:12.5px;color:var(--text-dim);transition:.15s;white-space:nowrap;display:flex;align-items:center;gap:5px}
.nav-tab:hover{color:var(--text);background:var(--bg-hover)}
.nav-tab.active{background:var(--bg-card);color:var(--accent);box-shadow:0 2px 8px rgba(0,0,0,.14);border:1px solid var(--border)}
.top-right{display:flex;align-items:center;gap:6px;min-width:0}
.status-chip{display:flex;align-items:center;gap:7px;padding:5px 10px;border-radius:999px;background:var(--bg-input);border:1px solid var(--border);font-size:12px;font-weight:600;white-space:nowrap;max-width:240px;min-width:0}
#topModelLabel{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ok);box-shadow:0 0 8px var(--ok)}
.dot.warn{background:var(--warn);box-shadow:0 0 8px var(--warn)}
.dot.err{background:var(--err);box-shadow:0 0 8px var(--err)}
.icon-btn{padding:6px 10px;border-radius:8px;background:var(--bg-input);border:1px solid var(--border);font-size:12px;font-weight:600;color:var(--text-dim);transition:.15s;white-space:nowrap}
.icon-btn:hover{color:var(--text);border-color:var(--accent)}
.sidebar{background:var(--bg-elev);border-right:1px solid var(--border);display:flex;flex-direction:column;overflow:hidden}
.side-head{padding:12px;display:flex;flex-direction:column;gap:8px;border-bottom:1px solid var(--border-soft)}
.btn-primary{background:linear-gradient(135deg,var(--accent-2),var(--accent));color:#fff;font-weight:700;padding:9px 14px;border-radius:10px;display:flex;align-items:center;justify-content:center;gap:7px;font-size:13px;box-shadow:0 4px 14px rgba(37,99,235,.26);transition:transform .1s,opacity .15s}
.btn-primary:hover{opacity:.94}
.btn-primary:active{transform:scale(.985)}
.search-in{width:100%;padding:7px 10px;border-radius:8px;background:var(--bg-input);border:1px solid var(--border);font-size:12.5px;outline:none}
.search-in:focus{border-color:var(--accent)}
.conv-list{flex:1;overflow-y:auto;padding:8px;display:flex;flex-direction:column;gap:4px}
.conv-item{padding:9px 10px;border-radius:9px;display:flex;align-items:center;justify-content:space-between;gap:8px;cursor:pointer;border:1px solid transparent;transition:.12s}
.conv-item:hover{background:var(--bg-hover)}
.conv-item.active{background:var(--accent-glow);border-color:rgba(56,189,248,.32)}
.conv-title{font-size:13px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1}
.conv-meta{font-size:11px;color:var(--text-mute)}
.conv-del{opacity:0;font-size:12px;color:var(--text-mute);padding:2px 6px;border-radius:5px}
.conv-item:hover .conv-del{opacity:1}
.conv-del:hover{color:var(--err);background:rgba(239,68,68,.12)}
.side-foot{padding:11px 12px;border-top:1px solid var(--border-soft);font-size:11.5px;color:var(--text-dim);display:flex;flex-direction:column;gap:6px;background:var(--bg-input)}
.kv-bar{height:6px;border-radius:999px;background:var(--border-soft);overflow:hidden}
.kv-fill{height:100%;background:linear-gradient(90deg,var(--accent-2),var(--ok));width:0%;transition:width .35s}
)VXUI",
      R"VXUI(.main{display:flex;flex-direction:column;overflow:hidden;position:relative;background:var(--bg)}
.pane{display:none;flex:1;overflow:hidden}
.pane.active{display:flex;flex-direction:column}
.chat-layout{display:grid;grid-template-columns:1fr 300px;flex:1;overflow:hidden}
.chat-layout.hide-inspector{grid-template-columns:1fr}
.chat-col{display:flex;flex-direction:column;overflow:hidden}
.chat-scroll{flex:1;overflow-y:auto;padding:20px 24px;display:flex;flex-direction:column;gap:16px}
.empty-hero{margin:auto;max-width:620px;text-align:center;padding:28px 16px}
.empty-title{font-size:24px;font-weight:800;letter-spacing:-.02em;margin-bottom:8px}
.empty-sub{color:var(--text-dim);font-size:13.5px;margin-bottom:20px}
.chip-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:9px;text-align:left}
.prompt-chip{padding:12px 14px;border-radius:11px;background:var(--bg-card);border:1px solid var(--border);transition:.15s}
.prompt-chip:hover{border-color:var(--accent);transform:translateY(-1px)}
.prompt-chip b{display:block;font-size:13px;margin-bottom:3px;color:var(--text)}
.prompt-chip span{font-size:12px;color:var(--text-dim)}
.msg-row{display:flex;flex-direction:column;max-width:860px;width:100%;margin:0 auto;gap:6px}
.msg-row.user{align-items:flex-end}
.msg-bubble{padding:12px 16px;border-radius:14px;max-width:92%;word-break:break-word;box-shadow:var(--shadow)}
.msg-row.user .msg-bubble{background:var(--user-msg);color:var(--user-text);border-bottom-right-radius:4px;white-space:pre-wrap}
.msg-row.assistant .msg-bubble{background:var(--bg-card);border:1px solid var(--border);border-bottom-left-radius:4px;width:100%;max-width:100%}
.msg-head{display:flex;align-items:center;justify-content:space-between;font-size:11.5px;color:var(--text-mute);padding:0 4px;gap:10px}
.telemetry-bar{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;padding-top:9px;border-top:1px solid var(--border-soft);font-size:13.5px}
.t-pill{padding:4px 10px;border-radius:7px;font-weight:600;background:var(--bg-input);border:1px solid var(--border);color:var(--text-dim);font-family:ui-monospace,SFMono-Regular,Consolas,monospace}
.t-pill strong{color:var(--accent);font-weight:700}
.think-box{margin-bottom:10px;border-radius:10px;background:var(--think-bg);border:1px solid var(--border);overflow:hidden}
.think-sum{padding:7px 12px;font-size:12px;font-weight:600;color:var(--accent);cursor:pointer;user-select:none;display:flex;align-items:center;justify-content:space-between}
.think-body{padding:9px 12px;border-top:1px solid var(--border-soft);font-size:12.5px;color:var(--text-dim);white-space:pre-wrap;max-height:280px;overflow-y:auto}
.md-body p{margin-bottom:9px}.md-body p:last-child{margin-bottom:0}
.md-body h1,.md-body h2,.md-body h3{margin:12px 0 6px;line-height:1.3}
.md-body ul,.md-body ol{margin:6px 0 10px 20px}
.md-body code.inline{padding:1.5px 6px;border-radius:5px;background:var(--bg-input);border:1px solid var(--border);font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12.5px}
.code-wrap{margin:10px 0;border-radius:10px;overflow:hidden;border:1px solid #26344f;background:var(--code-bg);color:#e2e8f0}
.code-bar{display:flex;align-items:center;justify-content:space-between;padding:6px 12px;background:#11192b;font-size:11.5px;color:#94a3b8;border-bottom:1px solid #1e2b45}
.code-copy{color:#38bdf8;font-weight:600;font-size:11.5px;padding:2px 8px;border-radius:5px;background:rgba(56,189,248,.12)}
.code-wrap pre{padding:12px;overflow-x:auto;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12.5px;line-height:1.5}
.err-box{margin-top:8px;padding:8px 11px;border-radius:9px;background:rgba(239,68,68,.12);border:1px solid var(--err);color:var(--err);font-size:12.5px;font-weight:600;white-space:pre-wrap}
.composer-wrap{padding:12px 20px 16px;background:var(--bg-elev);border-top:1px solid var(--border)}
.composer{max-width:860px;margin:0 auto;background:var(--bg-input);border:1px solid var(--border);border-radius:14px;padding:10px 12px;display:flex;flex-direction:column;gap:8px;transition:border-color .15s,box-shadow .15s}
.composer:focus-within,.composer.drag-over{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-glow)}
.comp-notice{display:none;align-items:center;justify-content:space-between;gap:10px;padding:7px 11px;border-radius:9px;background:rgba(245,158,11,.14);border:1px solid var(--warn);color:var(--warn);font-size:12px;font-weight:600}
.comp-notice.show{display:flex}
.attach-tray{display:none;flex-wrap:wrap;gap:8px;padding-bottom:6px;border-bottom:1px solid var(--border-soft)}
.attach-tray.has-items{display:flex}
.att-card{display:flex;align-items:center;gap:8px;padding:5px 9px;border-radius:10px;background:var(--bg-card);border:1px solid var(--border);max-width:250px;font-size:12px}
.att-thumb{width:38px;height:38px;border-radius:7px;object-fit:cover;border:1px solid var(--border-soft);background:#000;flex-shrink:0}
.att-strip{display:flex;gap:2px;flex-shrink:0}
.att-strip img{width:24px;height:36px;object-fit:cover;border-radius:4px}
.att-info{overflow:hidden;flex:1;min-width:0}
.att-name{font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:12px}
.att-sub{font-size:10.5px;color:var(--text-mute);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.att-rm{color:var(--text-mute);font-size:12px;padding:2px 5px;border-radius:5px}
.att-rm:hover{color:var(--err);background:rgba(239,68,68,.14)}
.msg-media{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:8px}
.msg-img{max-width:220px;max-height:165px;border-radius:10px;object-fit:cover;border:1px solid rgba(255,255,255,.22);cursor:zoom-in}
.msg-vid-box{background:rgba(0,0,0,.22);border:1px solid rgba(255,255,255,.2);border-radius:10px;padding:7px 9px;width:100%}
.msg-vid-strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(78px,1fr));gap:5px;margin-top:6px}
.msg-vid-strip img{width:100%;height:58px;object-fit:cover;border-radius:6px;cursor:zoom-in}
.msg-file-det{background:rgba(0,0,0,.18);border:1px solid rgba(255,255,255,.22);border-radius:9px;padding:5px 9px;margin-bottom:6px;font-size:12px;width:100%}
.msg-file-det pre{margin-top:6px;max-height:160px;overflow:auto;font-size:11.5px;font-family:ui-monospace,Consolas,monospace;white-space:pre-wrap}
.composer textarea{width:100%;min-height:52px;max-height:200px;resize:none;background:transparent;border:none;outline:none;font-size:14px;line-height:1.5}
.comp-bar{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.comp-toggles{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.pill-toggle{padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--border);color:var(--text-dim);background:var(--bg-card)}
.pill-toggle.on{border-color:var(--accent);color:var(--accent);background:var(--accent-glow)}
.btn-stop{background:rgba(239,68,68,.16);color:var(--err);border:1px solid var(--err);font-weight:700;padding:7px 14px;border-radius:9px;font-size:13px}
.inspector{background:var(--bg-elev);border-left:1px solid var(--border);padding:14px;overflow-y:auto;display:flex;flex-direction:column;gap:12px}
.field{display:flex;flex-direction:column;gap:4px}
.field label{font-size:11.5px;font-weight:700;color:var(--text-dim);display:flex;justify-content:space-between}
.field input[type="number"],.field input[type="text"],.field input[type="password"],.field select,.field textarea{padding:7px 9px;border-radius:8px;background:var(--bg-input);border:1px solid var(--border);font-size:12.5px;outline:none}
.field input[type="range"]{accent-color:var(--accent)}
.grid-page{padding:20px 24px;overflow-y:auto;flex:1;display:flex;flex-direction:column;gap:16px;max-width:1320px;width:100%;margin:0 auto}
.kpi-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:11px}
.kpi-grid-4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:11px}
.card{background:var(--bg-card);border:1px solid var(--border);border-radius:14px;padding:14px 15px;box-shadow:var(--shadow);min-width:0}
.kpi-label{font-size:11.5px;font-weight:700;color:var(--text-dim);text-transform:uppercase;letter-spacing:.04em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.kpi-val{font-size:22px;font-weight:800;margin-top:4px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.kpi-sub{font-size:11.5px;color:var(--text-mute);margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.two-col{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:14px}
@media(max-width:1280px){.kpi-grid{grid-template-columns:repeat(3,minmax(0,1fr))}.kpi-grid-4{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:1180px){.two-col{grid-template-columns:1fr}}
@media(max-width:820px){.kpi-grid,.kpi-grid-4{grid-template-columns:repeat(2,minmax(0,1fr))}}
.table{width:100%;border-collapse:collapse;font-size:12.5px}
.table th,.table td{padding:8px 10px;border-bottom:1px solid var(--border-soft);text-align:left}
.table th{color:var(--text-dim);font-weight:700;font-size:11.5px}
.tok-chips{display:flex;flex-wrap:wrap;gap:5px;margin-top:10px;max-height:260px;overflow-y:auto;padding:10px;border-radius:10px;background:var(--bg-input);border:1px solid var(--border)}
.tok-chip{padding:3px 7px;border-radius:6px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;border:1px solid var(--border)}
.race-row{display:grid;grid-template-columns:84px 1fr 122px;align-items:center;gap:10px;font-size:12px;margin-bottom:7px}
.modal-backdrop{position:fixed;inset:0;background:rgba(0,0,0,.62);display:none;place-items:center;z-index:80;padding:16px}
.modal-backdrop.open{display:grid}
.modal{background:var(--bg-card);border:1px solid var(--border);border-radius:16px;padding:22px;max-width:420px;width:100%;box-shadow:var(--shadow);display:flex;flex-direction:column;gap:12px}
.mob-only{display:none}
@media(max-width:960px){
  .app{grid-template-columns:1fr}
  .sidebar{position:fixed;inset:58px auto 0 0;width:272px;z-index:40;transform:translateX(-102%);transition:transform .2s}
  .sidebar.open{transform:translateX(0)}
  .chat-layout{grid-template-columns:1fr}
  .inspector{display:none}
  .inspector.mob-open{display:flex;position:fixed;inset:58px 0 0 auto;width:300px;z-index:40}
  .two-col,.chip-grid{grid-template-columns:1fr}
  .mob-only{display:inline-flex}
}
</style>
</head>
)VXUI",
      R"VXUI(<body>
<div class="app">
  <header class="topbar">
    <div style="display:flex;align-items:center;gap:8px">
      <button class="icon-btn mob-only" id="btnMobSide" title="Menu" data-i18n-title="menu_tip">☰</button>
      <div class="brand">
        <div class="brand-logo">X</div>
        <span id="brandTitle">)VXUI",
      CX_BRAND_NAME,
      R"VXUI( Studio</span>
        <span class="ver-pill">v)VXUI",
      VX_VERSION_STR,
      R"VXUI(</span>
      </div>
    </div>
    <nav class="nav-tabs" role="tablist">
      <button class="nav-tab active" data-tab="chat" data-i18n="tab_chat">Chat Studio</button>
      <button class="nav-tab" data-tab="monitor" data-i18n="tab_monitor">Live Monitor</button>
      <button class="nav-tab" data-tab="bench" data-i18n="tab_bench">Benchmark Arena</button>
      <button class="nav-tab" data-tab="api" data-i18n="tab_api">Tokenizer &amp; API</button>
    </nav>
    <div class="top-right">
      <div class="status-chip" id="topStatusChip" title="Engine health &amp; active model" data-i18n-title="status_tip">
        <span class="dot" id="healthDot"></span>
        <span id="topModelLabel" data-i18n="connecting">Connecting...</span>
      </div>
      <button class="icon-btn" id="btnKeyModal" title="API Key Settings" data-i18n-title="key_tip">🔑</button>
      <button class="icon-btn" id="btnLang" title="Switch Language (EN / KO)" data-i18n-title="lang_tip">EN / KO</button>
      <button class="icon-btn" id="btnTheme" title="Toggle Light/Dark Theme" data-i18n-title="theme_tip">🌓</button>
    </div>
  </header>

  <aside class="sidebar" id="sidebar">
    <div class="side-head">
      <button class="btn-primary" id="btnNewChat">＋ <span data-i18n="new_chat">New Conversation</span></button>
      <input class="search-in" id="convSearch" type="text" placeholder="Search chats..." data-i18n-ph="search_ph"/>
    </div>
    <div class="conv-list" id="convList"></div>
    <div class="side-foot">
      <div style="display:flex;justify-content:space-between">
        <span id="sideArchLabel">GPU Engine</span>
        <strong id="sideDraftBadge" style="color:var(--accent)">Spec ON</strong>
      </div>
      <div class="kv-bar"><div class="kv-fill" id="sideVramBar"></div></div>
      <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--text-mute)">
        <span id="sideVramText">VRAM --</span>
        <span id="sideCtxText">CTX --</span>
      </div>
      <div style="display:flex;gap:6px;margin-top:3px">
        <button class="icon-btn" style="flex:1" id="btnExportMd" data-i18n="export_md">Export MD</button>
        <button class="icon-btn" style="flex:1" id="btnSleepToggle" data-i18n="sleep_btn">Sleep VRAM</button>
      </div>
    </div>
  </aside>

  <main class="main">
    <!-- TAB 1: CHAT STUDIO -->
    <section class="pane active" id="pane-chat">
      <div class="chat-layout" id="chatLayout">
        <div class="chat-col">
          <div class="chat-scroll" id="chatScroll"></div>
          <div class="composer-wrap">
            <div class="composer" id="composerBox">
              <div class="comp-notice" id="compNotice"><span id="compNoticeText"></span><button id="btnDismissNotice" title="Dismiss">✕</button></div>
              <div class="attach-tray" id="attachTray"></div>
              <input type="file" id="filePicker" multiple hidden accept=".txt,.md,.py,.cpp,.cu,.cuh,.h,.hpp,.c,.rs,.go,.js,.ts,.tsx,.jsx,.json,.jsonl,.csv,.tsv,.yaml,.yml,.toml,.xml,.html,.css,.sql,.sh,.ps1,.log,.ini,.cfg"/>
              <textarea id="chatInput" rows="2" placeholder="Type a message, or drag &amp; drop code / text files..." data-i18n-ph="chat_ph_text"></textarea>
              <div class="comp-bar">
                <div class="comp-toggles">
                  <button class="pill-toggle" id="btnAttach" title="Attach code or text files" data-i18n-title="attach_tip_text">📎 <span id="btnAttachLabel" data-i18n="attach_text">Attach Files</span></button>
                  <button class="pill-toggle" id="togThink" title="Toggle &lt;think&gt; reasoning mode" data-i18n-title="think_tip">🧠 <span data-i18n="thinking">Thinking</span></button>
                  <button class="pill-toggle on" id="togReuse" title="KV prefix &amp; conversation state reuse" data-i18n-title="reuse_tip">⚡ <span data-i18n="kv_reuse">KV Reuse</span></button>
                  <button class="pill-toggle" id="togInspector" title="Sampling &amp; JSON Schema settings" data-i18n-title="params_tip">⚙️ <span data-i18n="params">Parameters</span></button>
                  <span id="visionBadge" style="font-size:11.5px;color:var(--ok);font-weight:700;display:none">👁️ <span data-i18n="vision_badge">Vision</span></span>
                  <span id="liveStreamBadge" style="font-size:14.5px;color:var(--accent);font-weight:800;font-family:ui-monospace,monospace"></span>
                </div>
                <div style="display:flex;gap:8px;align-items:center">
                  <button class="btn-stop" id="btnStopGen" style="display:none" data-i18n="stop">Stop</button>
                  <button class="btn-primary" id="btnSend"><span data-i18n="send">Send</span> ↵</button>
                </div>
              </div>
            </div>
          </div>
        </div>
        <aside class="inspector" id="inspectorPane">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <strong style="font-size:13px" data-i18n="gen_settings">Generation &amp; Sampling</strong>
            <button class="icon-btn" id="btnResetParams" style="font-size:11px" data-i18n="reset">Reset</button>
          </div>
          <div class="field">
            <label><span data-i18n="sys_prompt">System Prompt</span></label>
            <textarea id="pSys" rows="3" placeholder="System prompt (optional)..." data-i18n-ph="sys_ph"></textarea>
          </div>
          <div class="field">
            <label><span data-i18n="lbl_temp">Temperature</span><strong id="vTemp">0.00</strong></label>
            <input type="range" id="pTemp" min="0" max="1.5" step="0.05" value="0"/>
          </div>
          <div class="field">
            <label><span data-i18n="lbl_top_p">Top-P</span><strong id="vTopP">0.95</strong></label>
            <input type="range" id="pTopP" min="0.05" max="1" step="0.05" value="0.95"/>
          </div>
          <div class="field">
            <label><span data-i18n="lbl_max_tok">Max Tokens</span></label>
            <input type="number" id="pMaxTok" min="16" max="32768" step="64" value="1024"/>
          </div>
          <div class="field">
            <label><span data-i18n="lbl_topk_rep">Top-K / Repeat Penalty</span></label>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
              <input type="number" id="pTopK" min="0" max="200" value="0" title="Top-K (0 = disabled)" data-i18n-title="topk_tip"/>
              <input type="number" id="pRepPen" min="1.0" max="1.5" step="0.02" value="1.00" title="Repetition Penalty" data-i18n-title="reppen_tip"/>
            </div>
          </div>
          <div class="field" id="vidFramesField" style="display:none">
            <label><span data-i18n="vid_frames">Video Keyframe Samples</span></label>
            <select id="pVidFrames">
              <option value="4" data-i18n="vf_4">4 Frames (Fast Summary)</option>
              <option value="6" selected data-i18n="vf_6">6 Frames (Uniform Sample)</option>
              <option value="8" data-i18n="vf_8">8 Frames (Detailed)</option>
              <option value="12" data-i18n="vf_12">12 Frames (High-Density)</option>
            </select>
          </div>
          <div class="field">
            <label><span data-i18n="out_fmt">Output Format (Grammar)</span></label>
            <select id="pFormat">
              <option value="text" data-i18n="fmt_text">Free Text / Markdown</option>
              <option value="json_object" data-i18n="fmt_json_obj">JSON Object</option>
              <option value="json_schema" data-i18n="fmt_json_schema">JSON Schema (Grammar-Guided)</option>
            </select>
          </div>
          <div class="field" id="schemaField" style="display:none">
            <label><span data-i18n="lbl_json_schema">JSON Schema</span></label>
            <textarea id="pSchema" rows="6" style="font-family:ui-monospace,monospace;font-size:11.5px">{
  "type": "object",
  "properties": {
    "summary": { "type": "string" },
    "items": { "type": "array", "items": { "type": "string" } }
  },
  "required": ["summary", "items"],
  "additionalProperties": false
}</textarea>
          </div>
        </aside>
      </div>
    </section>
)VXUI",
      R"VXUI(
    <!-- TAB 2: LIVE ENGINE MONITOR -->
    <section class="pane" id="pane-monitor">
      <div class="grid-page">
        <div class="kpi-grid">
          <div class="card">
            <div class="kpi-label" data-i18n="kpi_tps">Live Decode Throughput</div>
            <div class="kpi-val" id="mLiveTps">0.0 <span style="font-size:13px;color:var(--text-dim)">tok/s</span></div>
            <div class="kpi-sub" id="mPeakTps">Peak 0.0 tok/s · 0.0 rows/s</div>
          </div>
          <div class="card">
            <div class="kpi-label" data-i18n="kpi_prefill">Live Prefill Throughput</div>
            <div class="kpi-val" id="mLivePrefill">0.0 <span style="font-size:13px;color:var(--text-dim)">tok/s</span></div>
            <div class="kpi-sub" id="mPeakPrefill">Peak 0.0 tok/s · 0 tok</div>
          </div>
          <div class="card">
            <div class="kpi-label" data-i18n="kpi_spec">Accepted Tok/Win (E[τ])</div>
            <div class="kpi-val" id="mSpecTau">--</div>
            <div class="kpi-sub" id="mWinLatency">Verified -- rows/win · -- ms</div>
          </div>
          <div class="card">
            <div class="kpi-label" data-i18n="kpi_vram">Memory Tiering / VRAM Held</div>
            <div class="kpi-val" id="mVramHeld">-- GB</div>
            <div class="kpi-sub" id="mMissRate">Expert Misses: 0</div>
          </div>
          <div class="card">
            <div class="kpi-label" data-i18n="kpi_slots">Active Slots &amp; KV Prefix Reuse</div>
            <div class="kpi-val" id="mSlotsActive">0 / 1</div>
            <div class="kpi-sub" id="mReuseHits">Queued 0 · Reuse 0 (0 tok)</div>
          </div>
        </div>
        <div class="two-col">
          <div class="card" style="display:flex;flex-direction:column;gap:10px">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
              <strong data-i18n="chart_title">Live Accepted Decode &amp; Prefill Sparkline (Last 60 Samples)</strong>
              <div style="display:flex;align-items:center;gap:12px;font-size:11.5px">
                <span style="color:#38bdf8;font-weight:700">● <span data-i18n="leg_decode">Accepted Decode</span></span>
                <span style="color:#34d399;font-weight:700">● <span data-i18n="leg_prefill">Prefill</span></span>
                <span style="color:var(--text-mute)" id="mBackendName">--</span>
              </div>
            </div>
            <canvas id="tpsCanvas" width="680" height="210" style="width:100%;height:210px;border-radius:10px;background:var(--bg-input);border:1px solid var(--border-soft)"></canvas>
          </div>
          <div class="card" style="display:flex;flex-direction:column;gap:8px">
            <strong data-i18n="eng_counters">Engine &amp; Scheduler Telemetry</strong>
            <table class="table" id="mDetailTable"><tbody></tbody></table>
          </div>
        </div>
        <div class="card">
          <strong style="display:block;margin-bottom:8px" data-i18n="active_reqs">Per-Slot Request State</strong>
          <table class="table">
            <thead>
              <tr>
                <th data-i18n="th_id_slot">ID / Slot</th>
                <th data-i18n="th_state">State</th>
                <th data-i18n="th_prompt_gen">Prompt / Generated</th>
                <th data-i18n="th_ctx_pos">Context Pos</th>
              </tr>
            </thead>
            <tbody id="mReqBody"><tr><td colspan="4" style="color:var(--text-mute)" data-i18n="idle_waiting">Idle (waiting for requests)</td></tr></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 3: BENCHMARK ARENA -->
    <section class="pane" id="pane-bench">
      <div class="grid-page">
        <div class="card" style="display:flex;flex-direction:column;gap:14px">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">
            <div>
              <h2 style="font-size:17px" data-i18n="bench_title">Built-in Live Benchmark Arena</h2>
              <p style="font-size:12.5px;color:var(--text-dim)" data-i18n="bench_sub">Measure single-stream peak speed (C=1) up to 4 concurrent HTTP/1.1 browser streams (use CLI vx bench for C=8..16).</p>
            </div>
            <div style="display:flex;gap:8px">
              <button class="icon-btn" id="btnCopyBench" data-i18n="copy_report">Copy Report</button>
              <button class="btn-stop" id="btnStopBench" style="display:none" data-i18n="stop">Stop</button>
              <button class="btn-primary" id="btnRunBench">🚀 <span data-i18n="run_bench">Run Benchmark</span></button>
            </div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px">
            <div class="field">
              <label><span data-i18n="b_preset">Standard Domain Preset</span></label>
              <select id="bPreset">
                <option value="en_code" selected data-i18n="bp_en_code">EN · Python Binary Search + Tests (Code)</option>
                <option value="en_struct" data-i18n="bp_en_struct">EN · 1-&gt;200 Number Counting (Structured)</option>
                <option value="en_prose" data-i18n="bp_en_prose">EN · Hash-Table Systems Architecture (Prose)</option>
                <option value="en_json" data-i18n="bp_en_json">EN · Cluster Node Report (Free JSON)</option>
                <option value="json_guided" data-i18n="bp_json_guided">EN · Cluster Node Report (Grammar JSON Schema)</option>
                <option value="ko_code" data-i18n="bp_ko_code">KO · Python Binary Search + Tests (Korean Code)</option>
                <option value="ko_struct" data-i18n="bp_ko_struct">KO · 1-&gt;200 Number Counting (Korean Structured)</option>
                <option value="ko_prose" data-i18n="bp_ko_prose">KO · Hash-Table Systems Architecture (Korean Prose)</option>
                <option value="ko_json_guided" data-i18n="bp_ko_json_guided">KO · Cluster Node Report (Korean JSON Schema)</option>
              </select>
            </div>
            <div class="field">
              <label><span data-i18n="b_conc">Concurrent Streams</span></label>
              <select id="bConc" title="Browser HTTP/1.1 connection pool supports up to 4 parallel streams alongside telemetry; run CLI vx bench --n 8,16 for higher concurrency" data-i18n-title="b_conc_tip">
                <option value="1" data-i18n="bc_1">C = 1 (Single-Stream Peak)</option>
                <option value="2" data-i18n="bc_2">C = 2 (2 Concurrent Streams)</option>
                <option value="4" data-i18n="bc_4">C = 4 (4 Concurrent Streams)</option>
              </select>
            </div>
            <div class="field">
              <label><span data-i18n="lbl_max_tok">Max Tokens</span></label>
              <select id="bTokens">
                <option value="128" data-i18n="bt_128">128 tokens</option>
                <option value="256" selected data-i18n="bt_256">256 tokens (Standard)</option>
                <option value="512" data-i18n="bt_512">512 tokens</option>
              </select>
            </div>
            <div class="field">
              <label><span data-i18n="b_temp_reps">Temperature / Reps</span></label>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
                <select id="bTemp"><option value="0">T = 0.0</option><option value="0.7">T = 0.7</option></select>
                <select id="bReps">
                  <option value="1" data-i18n="br_1">1 rep</option>
                  <option value="3" selected data-i18n="br_3">3 reps (Best-of-3)</option>
                </select>
              </div>
            </div>
          </div>
        </div>
        <div class="kpi-grid-4">
          <div class="card"><div class="kpi-label" data-i18n="bk_peak">Best Steady Throughput</div><div class="kpi-val" id="bResPeak">-- tok/s</div><div class="kpi-sub" id="bResMed">Median: -- tok/s</div></div>
          <div class="card"><div class="kpi-label" data-i18n="bk_stream">Per-Stream Avg Speed</div><div class="kpi-val" id="bResStream">-- tok/s</div><div class="kpi-sub" id="bResConc">C = 1</div></div>
          <div class="card"><div class="kpi-label" data-i18n="bk_ttft">Min / Mean TTFT</div><div class="kpi-val" id="bResTtft">-- ms</div><div class="kpi-sub" id="bResTotalTok">Total: 0 tokens</div></div>
          <div class="card"><div class="kpi-label" data-i18n="bk_tau">Accepted E[τ] &amp; Rows/Win</div><div class="kpi-val" id="bResTau">--</div><div class="kpi-sub" id="bResStatus">Ready</div></div>
        </div>
        <div class="card">
          <strong style="display:block;margin-bottom:10px" data-i18n="live_streams">Live Per-Stream Progress</strong>
          <div id="bRaceBox" style="color:var(--text-mute);font-size:12.5px">Click Run Benchmark to visualize real-time per-stream decode progress.</div>
        </div>
      </div>
    </section>
)VXUI",
      R"VXUI(
    <!-- TAB 4: TOKENIZER & API CONNECT -->
    <section class="pane" id="pane-api">
      <div class="grid-page">
        <div class="two-col">
          <div class="card" style="display:flex;flex-direction:column;gap:10px">
            <div style="display:flex;justify-content:space-between;align-items:center">
              <strong data-i18n="tok_lab">Live Tokenizer Inspector (/tokenize)</strong>
              <span id="tokSummary" style="font-size:12px;color:var(--accent);font-weight:700">0 tokens</span>
            </div>
            <textarea id="tokInput" rows="4" class="search-in" style="font-size:13px" placeholder="Enter text or code to inspect live token breakdown and chars/token efficiency..." data-i18n-ph="tok_ph">)VXUI",
      CX_BRAND_NAME,
      R"VXUI( accelerates local LLM inference with lossless speculative decoding (DFlash2 / MTP) and VTQ quantization.</textarea>
            <div class="tok-chips" id="tokChips"></div>
          </div>
          <div class="card" style="display:flex;flex-direction:column;gap:10px">
            <strong data-i18n="sdk_title">1-Click Agent &amp; SDK Integration (OpenAI / Ollama Compatible)</strong>
            <div class="field">
              <label><span data-i18n="sdk_target">Integration Target</span></label>
              <select id="sdkSelect">
                <option value="curl" data-i18n="sdk_opt_curl">cURL (Streaming Chat Completions)</option>
                <option value="python" data-i18n="sdk_opt_py">Python (openai Official SDK)</option>
                <option value="claude" data-i18n="sdk_opt_agent">Coding Agents (OpenCode / Continue / Cursor / Aider)</option>
                <option value="ollama" data-i18n="sdk_opt_ollama">Ollama Compatible API (/api/chat)</option>
              </select>
            </div>
            <div class="code-wrap" style="margin:0">
              <div class="code-bar"><span id="sdkLabel">snippet</span><button class="code-copy" id="btnCopySdk" data-i18n="copy_btn">Copy</button></div>
              <pre id="sdkCode" style="max-height:220px"></pre>
            </div>
          </div>
        </div>
      </div>
    </section>
  </main>
</div>

<!-- LIGHTBOX MODAL -->
<div class="modal-backdrop" id="imgModal">
  <img id="imgModalTarget" src="" alt="preview" style="max-width:92vw;max-height:88vh;border-radius:12px;box-shadow:var(--shadow)"/>
</div>

<!-- API KEY MODAL -->
<div class="modal-backdrop" id="keyModal">
  <div class="modal">
    <h3 style="font-size:16px" data-i18n="key_modal_title">🔑 API Key Authentication</h3>
    <p style="font-size:12.5px;color:var(--text-dim)" data-i18n="key_modal_desc">When the server is protected with --api-key, enter your Bearer token below to authenticate all Studio requests.</p>
    <div class="field">
      <label><span data-i18n="key_label">Bearer API Key</span></label>
      <input type="password" id="apiKeyInput" placeholder="sk-..." autocomplete="off"/>
    </div>
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:4px">
      <button class="icon-btn" id="btnKeyClose" data-i18n="close_btn">Close</button>
      <button class="btn-primary" id="btnKeySave" data-i18n="save_key_btn">Save &amp; Reconnect</button>
    </div>
  </div>
</div>
<script>
(() => {
  const BRAND = ")VXUI",
      CX_BRAND_NAME,
      R"VXUI(";
  const I18N = {
    en: {
      menu_tip:"Menu", status_tip:"Engine health & active model", connecting:"Connecting...",
      offline_lbl:"Offline (disconnected)", auth_req_lbl:"Auth Required (401)", fault_tag:" (FAULT)",
      key_tip:"API Key Settings", lang_tip:"Switch Language (EN / KO)", theme_tip:"Toggle Light/Dark Theme",
      tab_chat:"Chat Studio", tab_monitor:"Live Monitor", tab_bench:"Benchmark Arena", tab_api:"Tokenizer & API",
      new_chat:"New Conversation", default_chat_title:"New Chat", msgs_unit:"msgs", delete_tip:"Delete",
      search_ph:"Search chats...",
      chat_ph:"Type a message, paste an image (Ctrl+V), or drag & drop files / images / videos...",
      chat_ph_text:"Type a message, or drag & drop code / text files...",
      attach:"Attach Media", attach_text:"Attach Files",
      attach_tip:"Attach images, videos (auto keyframe sampling), or code/text files",
      attach_tip_text:"Attach code or text files (current model is text-only)",
      think_tip:"Toggle <think> reasoning mode", reuse_tip:"KV prefix & conversation state reuse",
      params_tip:"Sampling & JSON Schema settings", vision_badge:"Vision",
      vid_frames:"Video Keyframe Samples",
      vf_4:"4 Frames (Fast Summary)", vf_6:"6 Frames (Uniform Sample)", vf_8:"8 Frames (Detailed)", vf_12:"12 Frames (High-Density)",
      thinking:"Thinking", kv_reuse:"KV Reuse", params:"Parameters", send:"Send", stop:"Stop",
      gen_settings:"Generation & Sampling", reset:"Reset", sys_prompt:"System Prompt", sys_ph:"System prompt (optional)...",
      lbl_temp:"Temperature", lbl_top_p:"Top-P", lbl_max_tok:"Max Tokens", lbl_topk_rep:"Top-K / Repeat Penalty",
      topk_tip:"Top-K (0 = disabled)", reppen_tip:"Repetition Penalty",
      out_fmt:"Output Format (Grammar)", fmt_text:"Free Text / Markdown", fmt_json_obj:"JSON Object", fmt_json_schema:"JSON Schema (Grammar-Guided)",
      lbl_json_schema:"JSON Schema",
      export_md:"Export MD", sleep_btn:"Sleep VRAM", wake_btn:"Wake GPU", sleep_tag:" (SLEEP)",
      spec_on:"Spec ON", spec_base:"Base", vram_na:"VRAM N/A", vram_sleep:"VRAM 0.0 GB (Sleep)",
      full_vram:"100% VRAM", tiered_vram:"% VRAM",
      kpi_tps:"Live Decode Throughput", kpi_prefill:"Live Prefill Throughput", kpi_spec:"Accepted Tok/Win (E[τ])",
      kpi_vram:"Memory Tiering / VRAM Held", kpi_slots:"Active Slots & KV Prefix Reuse",
      chart_title:"Live Accepted Decode & Prefill Sparkline (Last 60 Samples)",
      leg_decode:"Accepted Decode", leg_prefill:"Prefill",
      canvas_dec_max:"Accepted Max", canvas_pf_max:"Prefill Max",
      eng_counters:"Engine & Scheduler Telemetry", active_reqs:"Per-Slot Request State",
      th_id_slot:"ID / Slot", th_state:"State", th_prompt_gen:"Prompt / Generated", th_ctx_pos:"Context Pos",
      idle_waiting:"Idle (waiting for requests)",
      peak_lbl:"Peak", verified_lbl:"Verified", batch_lbl:"Batch", ready_badge:"READY", live_badge:"LIVE", last_badge:"LAST",
      max_win_rows:"Max Window Rows", queued_lbl:"Queued", reuse_lbl:"Reuse", active_lbl:"Active", parked_lbl:"Parked",
      miss_zero:"Expert Misses: 0", miss_some:"Expert Misses",
      tr_mode:"Backend Mode", tr_accepted:"Accepted Output", tr_verified:"Verified Rows",
      tr_prefill:"Prefill Engine", tr_requests:"Requests & KV", tr_power:"Power State",
      mode_lossy:"Lossy", mode_lossless:"Lossless",
      pwr_sleeping:"SLEEPING (0 VRAM)", pwr_awake:"AWAKE", pwr_faulted:"FAULTED", wakes_lbl:"Wakes",
      bench_title:"Built-in Live Benchmark Arena",
      bench_sub:"Measure single-stream peak speed (C=1) up to 4 concurrent HTTP/1.1 browser streams (use CLI vx bench for C=8..16).",
      run_bench:"Run Benchmark", copy_report:"Copy Report", b_preset:"Standard Domain Preset",
      bp_en_code:"EN · Python Binary Search + Tests (Code)",
      bp_en_struct:"EN · 1->200 Number Counting (Structured)",
      bp_en_prose:"EN · Hash-Table Systems Architecture (Prose)",
      bp_en_json:"EN · Cluster Node Report (Free JSON)",
      bp_json_guided:"EN · Cluster Node Report (Grammar JSON Schema)",
      bp_ko_code:"KO · Python Binary Search + Tests (Korean Code)",
      bp_ko_struct:"KO · 1->200 Number Counting (Korean Structured)",
      bp_ko_prose:"KO · Hash-Table Systems Architecture (Korean Prose)",
      bp_ko_json_guided:"KO · Cluster Node Report (Korean JSON Schema)",
      b_conc:"Concurrent Streams",
      b_conc_tip:"Browser HTTP/1.1 connection pool supports up to 4 parallel streams alongside telemetry; run CLI vx bench --n 8,16 for higher concurrency",
      bc_1:"C = 1 (Single-Stream Peak)", bc_2:"C = 2 (2 Concurrent Streams)", bc_4:"C = 4 (4 Concurrent Streams)",
      bt_128:"128 tokens", bt_256:"256 tokens (Standard)", bt_512:"512 tokens",
      b_temp_reps:"Temperature / Reps", br_1:"1 rep", br_3:"3 reps (Best-of-3)",
      bk_peak:"Best Steady Throughput", bk_stream:"Per-Stream Avg Speed",
      bk_ttft:"Min / Mean TTFT", bk_tau:"Accepted E[τ] & Rows/Win",
      median_lbl:"Median", total_lbl:"Total", tokens_unit:"tokens", stream_lbl:"Stream",
      bs_ready:"Ready", bs_running:"Running rep", bs_done_pre:"Done (", bs_done_post:" reps)",
      bs_stopped:"Stopped", bs_error:"Error: ",
      live_streams:"Live Per-Stream Progress",
      race_empty:"Click Run Benchmark to visualize real-time per-stream decode progress.",
      tok_lab:"Live Tokenizer Inspector (/tokenize)",
      tok_ph:"Enter text or code to inspect live token breakdown and chars/token efficiency...",
      tok_sample: BRAND + " accelerates local LLM inference with lossless speculative decoding (DFlash2 / MTP) and VTQ quantization.",
      more_tokens:"more...",
      sdk_title:"1-Click Agent & SDK Integration (OpenAI / Ollama Compatible)",
      sdk_target:"Integration Target",
      sdk_opt_curl:"cURL (Streaming Chat Completions)",
      sdk_opt_py:"Python (openai Official SDK)",
      sdk_opt_agent:"Coding Agents (OpenCode / Continue / Cursor / Aider)",
      sdk_opt_ollama:"Ollama Compatible API (/api/chat)",
      hello_prompt:"Hello from " + BRAND + "!",
      copy_btn:"Copy", copied_btn:"Copied!",
      key_modal_title:"🔑 API Key Authentication",
      key_modal_desc:"When the server is protected with --api-key, enter your Bearer token below to authenticate all Studio requests.",
      key_label:"Bearer API Key", close_btn:"Close", save_key_btn:"Save & Reconnect",
      you_label:"You", think_proc:"🧠 Thinking Process", chars_unit:"chars", regen_btn:"↻ Regenerate",
      pill_decode:"Decode", pill_prefill:"Prefill", pill_cached:"KV Cached", pill_tokens:"Tokens", pill_time:"Time",
      remove_tip:"Remove", processing:"Processing",
      default_media_prompt:"Please analyze the attached media in detail.",
      err_no_vision:"The active model/backend does not support Vision inputs (images/videos). Attach code or text files instead.",
      regen_reattach_warn:"Cannot regenerate: an attachment from that turn is no longer in memory after reload. Please re-attach the file to resend.",
      quota_file_warn:"Browser storage quota reached: large file text is kept in memory for this session only.",
      quota_full_warn:"Browser storage is full: existing chats are preserved, and new updates remain in memory for this session.",
      schema_err:"JSON Schema Error:", err_label:"Error",
      err_sse_eof:"Stream ended prematurely before [DONE].",
      err_sse_malformed:"Received malformed JSON in SSE stream.",
      err_gen_cancelled:"Generation was cancelled before completion.",
      err_bench_incomplete:"Benchmark stream cancelled or missing completion usage.",
      err_incomplete_turn:"Incomplete response (interrupted or unsaved before completion).",
      gen_stopped_lbl:"Generation stopped.",
      err_img_decode:"Failed to decode image: ",
      err_vid_timeout:"Video keyframe seek timed out",
      err_vid_decode:"Video decode error",
      err_vid_codec:"Unsupported browser video codec: ",
      err_file_read:"Failed to read file: ",
      hero_title: BRAND + " Inference Studio",
      hero_sub: "Ultra-low-latency Speculative Decoding (DFlash2 / MTP) · VTQ & FITQ Quantization · Honest Live Telemetry"
    },
)VXUI",
      R"VXUI(    ko: {
      menu_tip:"메뉴", status_tip:"엔진 상태 및 활성 모델", connecting:"연결 중...",
      offline_lbl:"오프라인 (연결 끊김)", auth_req_lbl:"인증 필요 (401)", fault_tag:" (장애)",
      key_tip:"API Key 인증 설정", lang_tip:"언어 전환 (KO / EN)", theme_tip:"라이트/다크 테마 전환",
      tab_chat:"채팅 스튜디오", tab_monitor:"실시간 모니터", tab_bench:"벤치마크 아레나", tab_api:"토크나이저 & API",
      new_chat:"새 대화 시작", default_chat_title:"새로운 대화", msgs_unit:"개 메시지", delete_tip:"삭제",
      search_ph:"대화 검색...",
      chat_ph:"메시지 입력, 이미지 붙여넣기(Ctrl+V), 또는 파일·이미지·동영상 드래그 앤 드롭...",
      chat_ph_text:"메시지 입력, 또는 코드·텍스트 파일 드래그 앤 드롭...",
      attach:"파일·미디어", attach_text:"파일 첨부",
      attach_tip:"이미지 / 동영상(자동 키프레임 추출) / 코드·텍스트 파일 첨부",
      attach_tip_text:"코드·텍스트 파일 첨부 (현재 모델은 텍스트 전용)",
      think_tip:"<think> 사고 추론 모드 전환", reuse_tip:"KV 프리픽스 및 대화 상태 재사용",
      params_tip:"샘플링 및 JSON 스키마 설정", vision_badge:"비전",
      vid_frames:"동영상 키프레임 추출 수",
      vf_4:"4 프레임 (빠른 요약)", vf_6:"6 프레임 (표준 균등 추출)", vf_8:"8 프레임 (정밀 분석)", vf_12:"12 프레임 (고밀도 타임라인)",
      thinking:"사고 모드", kv_reuse:"KV 재사용", params:"파라미터", send:"전송", stop:"중지",
      gen_settings:"생성 & 샘플링 설정", reset:"초기화", sys_prompt:"시스템 프롬프트", sys_ph:"시스템 지시사항 (선택)...",
      lbl_temp:"온도 (Temperature)", lbl_top_p:"Top-P", lbl_max_tok:"최대 생성 토큰", lbl_topk_rep:"Top-K / 반복 페널티",
      topk_tip:"Top-K (0 = 비활성)", reppen_tip:"반복 페널티 (Repetition Penalty)",
      out_fmt:"출력 형식 (Grammar)", fmt_text:"자유 텍스트 / 마크다운", fmt_json_obj:"JSON 객체 (JSON Object)", fmt_json_schema:"JSON 스키마 (GBNF 가이드)",
      lbl_json_schema:"JSON 스키마",
      export_md:"내보내기", sleep_btn:"절전 전환", wake_btn:"GPU 깨우기", sleep_tag:" (절전)",
      spec_on:"투기 ON", spec_base:"기본", vram_na:"VRAM 미측정", vram_sleep:"VRAM 0.0 GB (절전)",
      full_vram:"100% VRAM", tiered_vram:"% VRAM 상주",
      kpi_tps:"실시간 디코드 처리량", kpi_prefill:"실시간 프리필 처리량", kpi_spec:"평균 수락 토큰/윈도우 (E[τ])",
      kpi_vram:"메모리 티어링 / VRAM 적재", kpi_slots:"활성 슬롯 & KV 캐시 재사용",
      chart_title:"실시간 수락 디코드 & 프리필 스파크라인 (최근 60 샘플)",
      leg_decode:"수락 디코드", leg_prefill:"프리필",
      canvas_dec_max:"수락 디코드 최대", canvas_pf_max:"프리필 최대",
      eng_counters:"엔진 & 스케줄러 상세 지표", active_reqs:"슬롯별 요청 상태",
      th_id_slot:"요청 ID / 슬롯", th_state:"상태", th_prompt_gen:"프롬프트 / 생성 토큰", th_ctx_pos:"컨텍스트 위치",
      idle_waiting:"대기 중 (유휴 상태)",
      peak_lbl:"최고", verified_lbl:"검증", batch_lbl:"배치", ready_badge:"대기", live_badge:"실시간", last_badge:"최근",
      max_win_rows:"최대 윈도우 Rows", queued_lbl:"대기열", reuse_lbl:"재사용", active_lbl:"활성", parked_lbl:"파킹",
      miss_zero:"전문가 미스: 0", miss_some:"전문가 미스",
      tr_mode:"백엔드 모드", tr_accepted:"수락 출력 토큰", tr_verified:"검증 트리 Rows",
      tr_prefill:"프리필 엔진", tr_requests:"요청 & KV 캐시", tr_power:"전원 상태",
      mode_lossy:"완화(Relaxed)", mode_lossless:"무손실(Strict)",
      pwr_sleeping:"절전 상태 (0 VRAM)", pwr_awake:"활성 상태", pwr_faulted:"백엔드 장애", wakes_lbl:"깨움 횟수",
      bench_title:"내장 실시간 벤치마크 아레나",
      bench_sub:"단일 스트림 최고 속도(C=1)부터 브라우저 HTTP/1.1 4중 동시 스트림(C=4)까지 즉시 실측합니다 (C=8..16은 CLI vx bench 사용).",
      run_bench:"벤치마크 실행", copy_report:"결과 복사", b_preset:"표준 도메인 프리셋",
      bp_en_code:"EN · 영문 파이썬 이진 탐색 + 테스트 (Code)",
      bp_en_struct:"EN · 영문 1->200 숫자 카운팅 (Structured)",
      bp_en_prose:"EN · 영문 해시 테이블 아키텍처 해설 (Prose)",
      bp_en_json:"EN · 영문 클러스터 노드 리포트 (자유 JSON)",
      bp_json_guided:"EN · 영문 클러스터 노드 리포트 (JSON 스키마)",
      bp_ko_code:"KO · 파이썬 이진 탐색 + 테스트 (한국어 Code)",
      bp_ko_struct:"KO · 1->200 숫자 카운팅 (한국어 Structured)",
      bp_ko_prose:"KO · 해시 테이블 시스템 아키텍처 해설 (한국어 Prose)",
      bp_ko_json_guided:"KO · 클러스터 노드 리포트 (한국어 JSON 스키마)",
      b_conc:"동시 스트림 수 (Concurrency)",
      b_conc_tip:"브라우저 HTTP/1.1 연결 한도 내에서 텔레메트리와 간섭 없이 최대 4중 병렬 스트림을 보장합니다 (8~16중 측정은 CLI vx bench --n 8,16 권장)",
      bc_1:"C = 1 (단일 스트림 최고 속도)", bc_2:"C = 2 (2중 동시 요청)", bc_4:"C = 4 (4중 동시 요청)",
      bt_128:"128 토큰", bt_256:"256 토큰 (표준)", bt_512:"512 토큰",
      b_temp_reps:"온도 (Temp) / 반복 횟수", br_1:"1회", br_3:"3회 (Best-of-3)",
      bk_peak:"최고 안정 처리량", bk_stream:"스트림당 평균 속도",
      bk_ttft:"최소 / 평균 TTFT", bk_tau:"평균 수락 E[τ] & Rows/Win",
      median_lbl:"중앙값", total_lbl:"누적", tokens_unit:"토큰", stream_lbl:"스트림",
      bs_ready:"대기 중", bs_running:"실행 중:", bs_done_pre:"완료 (", bs_done_post:"회)",
      bs_stopped:"중지됨", bs_error:"오류: ",
      live_streams:"스트림별 실시간 진행률",
      race_empty:"벤치마크 실행 버튼을 누르면 실시간 스트림 레이스가 표시됩니다.",
      tok_lab:"실시간 토크나이저 인스펙터 (/tokenize)",
      tok_ph:"텍스트나 코드를 입력하면 실시간 토큰 분해 결과와 토큰당 글자 효율을 확인합니다...",
      tok_sample: BRAND + "는 무손실 투기적 디코딩(DFlash2 / MTP)과 VTQ 양자화로 초고속 로컬 추론을 제공합니다.",
      more_tokens:"개 더 있음...",
      sdk_title:"에이전트 & SDK 원클릭 연동 (OpenAI / Ollama 호환)",
      sdk_target:"연동 대상 선택",
      sdk_opt_curl:"cURL (스트리밍 Chat Completions)",
      sdk_opt_py:"Python (openai 공식 SDK)",
      sdk_opt_agent:"코딩 에이전트 환경변수 (OpenCode / Continue / Cursor / Aider)",
      sdk_opt_ollama:"Ollama 호환 API (/api/chat)",
      hello_prompt:"안녕하세요! " + BRAND + " 로컬 추론 테스트입니다.",
      copy_btn:"복사", copied_btn:"복사됨!",
      key_modal_title:"🔑 API Key 인증 설정",
      key_modal_desc:"서버가 --api-key로 보호되어 있을 때 Bearer 키를 입력하면 모든 요청에 자동 첨부됩니다.",
      key_label:"Bearer API 키", close_btn:"닫기", save_key_btn:"저장 및 재연결",
      you_label:"사용자", think_proc:"🧠 사고 과정", chars_unit:"자", regen_btn:"↻ 다시 생성",
      pill_decode:"디코드", pill_prefill:"프리필", pill_cached:"KV 재사용", pill_tokens:"토큰", pill_time:"소요",
      remove_tip:"제거", processing:"처리 중:",
      default_media_prompt:"첨부한 이미지/동영상 내용을 상세히 분석해 주세요.",
      err_no_vision:"현재 로드된 모델/백엔드는 비전(이미지·동영상) 입력을 지원하지 않습니다. 코드 또는 텍스트 파일을 첨부해 주세요.",
      regen_reattach_warn:"새로고침 이후 메모리에 남아 있지 않은 첨부 항목이 있어 다시 생성할 수 없습니다. 파일을 다시 첨부해 전송해 주세요.",
      quota_file_warn:"브라우저 저장소 용량 한도에 도달하여 대용량 첨부 본문은 현재 탭 세션 메모리에만 유지됩니다.",
      quota_full_warn:"브라우저 저장소가 가득 찼습니다: 기존 대화는 안전하게 보존되며 새 변경사항은 현재 세션 메모리에 유지됩니다.",
      schema_err:"JSON 스키마 오류:", err_label:"오류",
      err_sse_eof:"스트림이 [DONE] 수신 전에 비정상 종료되었습니다.",
      err_sse_malformed:"SSE 스트림에서 손상된 JSON 데이터가 수신되었습니다.",
      err_gen_cancelled:"응답 생성이 완료되기 전에 취소되었습니다.",
      err_bench_incomplete:"벤치마크 스트림이 취소되었거나 완료 usage 정보가 누락되었습니다.",
      err_incomplete_turn:"미완료 응답입니다 (완료 또는 저장 전에 중단됨).",
      gen_stopped_lbl:"생성이 중지되었습니다.",
      err_img_decode:"이미지 디코딩 실패: ",
      err_vid_timeout:"비디오 키프레임 탐색 시간 초과",
      err_vid_decode:"비디오 디코딩 오류",
      err_vid_codec:"브라우저에서 지원하지 않는 동영상 코덱입니다: ",
      err_file_read:"파일 읽기 실패: ",
      hero_title: BRAND + " 로컬 추론 스튜디오",
      hero_sub: "초저지연 투기적 디코딩(DFlash2 / MTP) · VTQ & FITQ 양자화 · 정직한 실시간 하드웨어 텔레메트리"
    }
  };
)VXUI",
      R"VXUI(
  const STARTERS = {
    en: [
      { title:"⚡ Python Binary Search & Unit Tests", sub:"Fast code generation & high speculative E[τ]", text:"Write clean Python implementations of binary_search, bisect_left, and bisect_right on a sorted list, complete with thorough assert-based unit tests covering edge cases." },
      { title:"🏗️ C++20 Lock-Free Ring Buffer", sub:"High-performance systems architecture", text:"Design a C++20 SPSC lock-free ring buffer using std::atomic acquire/release memory ordering, and explain how to prevent cache-line false sharing." },
      { title:"📊 MoE HBM Bandwidth & Quantization", sub:"Deep technical architecture summary", text:"Explain why HBM memory bandwidth dominates large MoE LLM decode latency and how non-linear lattice quantization combined with speculative decoding overcomes it." },
      { title:"🧩 Structured GPU Spec Extraction (JSON)", sub:"Clean machine-readable JSON generation", text:"Format the following GPUs as a clean JSON array with fields name, vram_gb, and bw_gbs: V100-SXM2 16GB (900 GB/s HBM2), RTX 3090 24GB (936 GB/s GDDR6X), A100 80GB (2039 GB/s HBM2e)." }
    ],
    ko: [
      { title:"⚡ Python 이진 탐색 & 단위 테스트", sub:"빠른 코드 생성 및 투기 디코딩 E[τ] 체감", text:"정렬된 리스트에서 target을 찾는 Python binary_search, bisect_left, bisect_right 함수와 경계 조건을 검증하는 assert 기반 단위 테스트 코드를 깔끔하게 작성해줘." },
      { title:"🏗️ C++20 Lock-Free 링버퍼 설계", sub:"고성능 시스템 프로그래밍 아키텍처", text:"C++20 std::atomic acquire/release 메모리 오더링을 사용한 SPSC Lock-Free Ring Buffer 구현과 캐시라인 false sharing 방지 기법을 설명해줘." },
      { title:"📊 MoE HBM 대역폭 & 양자화 원리", sub:"한국어 기술 심층 요약", text:"대규모 MoE LLM 추론에서 HBM 대역폭 병목이 발생하는 원리와 비선형 격자 양자화 + 투기적 디코딩 결합의 이점을 핵심 위주로 정리해줘." },
      { title:"🧩 구조화 데이터 추출 (JSON)", sub:"정확한 정형 포맷 응답 생성", text:"다음 GPU 사양을 name, vram_gb, bw_gbs 필드를 가진 JSON 배열로 정리해줘: V100-SXM2 16GB (900 GB/s HBM2), RTX 3090 24GB (936 GB/s GDDR6X), A100 80GB (2039 GB/s HBM2e)." }
    ]
  };

  const BENCH_SCHEMA = {
    type:"object",
    properties:{
      cluster:{type:"string"},
      nodes:{
        type:"array",
        items:{
          type:"object",
          properties:{ id:{type:"string"}, gpu:{type:"string"}, vram_gb:{type:"number"}, tok_s:{type:"number"}, healthy:{type:"boolean"} },
          required:["id","gpu","vram_gb","tok_s","healthy"],
          additionalProperties:false
        }
      }
    },
    required:["cluster","nodes"],
    additionalProperties:false
  };

  const BENCH_PROMPTS = {
    en_code: { msg:"binary_search\ndef binary_search(nums, target) -> int: index of target in a sorted list, or -1.\nOutput only Python source. No comments, no docstrings, no markdown fences. Then add tests and the helpers this needs. Keep writing code." },
    en_struct: { msg:"Count from 1 to 200. Output only the numbers, separated by spaces. No other text." },
    en_prose: { msg:"Compare open addressing and separate chaining in hash tables across cache locality, load-factor degradation, deletion handling, and resizing trade-offs in clear technical prose." },
    en_json: { msg:"Generate a detailed JSON status report for a 3-node GPU inference cluster with fields cluster and nodes (each node having id, gpu, vram_gb, tok_s, healthy). Output raw JSON only." },
    json_guided: { msg:"Generate a detailed JSON status report for a 3-node GPU inference cluster matching the required JSON schema.", schema: BENCH_SCHEMA },
    ko_code: { msg:"binary_search\ndef binary_search(nums, target) -> int: 정렬된 리스트에서 target의 인덱스를 반환하고, 없으면 -1을 반환합니다.\n파이썬 소스 코드만 출력하세요. 주석, 독스트링, 마크다운 코드 블록 없이 작성하고, 이어서 테스트 코드와 필요한 헬퍼 함수도 계속 작성하세요." },
    ko_struct: { msg:"1부터 200까지 순서대로 세어 출력해 주세요. 숫자만 공백으로 구분해서 출력하고, 다른 설명이나 텍스트는 절대 쓰지 마세요." },
    ko_prose: { msg:"해시 테이블에서 개방 주소법(open addressing)과 분리 연결법(separate chaining)의 캐시 지역성, 부하율 증가에 따른 성능 저하 특성, 리사이징 비용을 심층 비교해 서술하세요." },
    ko_json_guided: { msg:"추론 서버 노드 3개의 상태 리포트를 지정된 JSON 스키마에 맞춰 상세히 생성하세요.", schema: BENCH_SCHEMA }
  };

  const TEXT_ACCEPT = ".txt,.md,.py,.cpp,.cu,.cuh,.h,.hpp,.c,.rs,.go,.js,.ts,.tsx,.jsx,.json,.jsonl,.csv,.tsv,.yaml,.yml,.toml,.xml,.html,.css,.sql,.sh,.ps1,.log,.ini,.cfg";
  const VISION_ACCEPT = "image/*,video/*," + TEXT_ACCEPT;
  const CONV_ORDER_KEY = "vx_conv_order_v2";
  const CONV_ITEM_PREFIX = "vx_conv_item_";
  const CONV_REV_KEY = "vx_conv_revs_v2";
  const CONV_TOMB_KEY = "vx_conv_deleted_v2";

  const $ = id => document.getElementById(id);
  const detectDefaultLang = () => {
    const nav = String(navigator.language || (navigator.languages && navigator.languages[0]) || "en").toLowerCase();
    return nav.startsWith("ko") ? "ko" : "en";
  };
  let lang = localStorage.getItem("vx_lang") || detectDefaultLang();
  if (lang !== "ko" && lang !== "en") lang = "en";
  let theme = localStorage.getItem("vx_theme") || "dark";
  if (theme !== "light" && theme !== "dark") theme = "dark";
  let apiKey = sessionStorage.getItem("vx_api_key") || localStorage.getItem("vx_api_key") || "";
  let modelId = "default";
  let modelMeta = {};
  let isSleeping = false;
  let hasVision = false;
  let hasConnectedOnce = false;
  let pendingAtts = [];
  let thinkOn = false;
  let reuseOn = true;
  let convs = [];
  let activeId = null;
  let activeAbort = null;
  let activeReqId = null;
  let activeGenConvId = null;
  const deletedConvIds = new Set();
  let tpsHistory = new Array(60).fill(0);
  let pfHistory = new Array(60).fill(0);
  let slotHistory = new Array(60).fill(0);
  let prevSample = null;
  let lastStatusSnap = null;
  let pollInFlight = false;
  let sessionPeakTps = 0;
  let sessionPeakPfTps = 0;
  let lastDecTps = 0;
  let lastRowRate = 0;
  let lastPrefillTps = 0;
  let benchAbort = null;
  let userStoppedBench = false;
  let lastBenchReport = "";
  let benchPresetTouched = false;
  let benchStatusState = { kind:"ready", rep:0, reps:0, err:"" };
  let benchMetricsState = null;
  let benchRaceState = null;
  let lastTokState = null;
  let tokSeq = 0;
  let convIdCounter = 0;
  let writeTokenSeq = 0;

  function makeConvId() {
    convIdCounter = (convIdCounter + 1) & 0xffff;
    const rnd = Math.random().toString(36).slice(2, 7);
    return `c_${Date.now()}_${convIdCounter}_${rnd}`;
  }
  const TAB_UID = makeConvId();

  function normalizeLoadedConv(raw) {
    if (!raw || typeof raw !== "object" || !raw.id) return null;
    const msgs = Array.isArray(raw.msgs) ? raw.msgs.map(m => {
      const attsSrc = Array.isArray(m.atts) ? m.atts : (Array.isArray(m.attsMeta) ? m.attsMeta : []);
      const atts = attsSrc.map(a => {
        const isPersistedFile = (a.kind === "file" && a.persisted !== false && typeof a.text === "string");
        return {
          kind: a.kind,
          name: a.name,
          sub: a.sub,
          duration: a.duration,
          text: a.kind === "file" ? a.text : undefined,
          persisted: a.persisted !== false,
          storedInLs: isPersistedFile
        };
      });
      const wasPending = Boolean(m.pending || m.streaming || m.incomplete);
      const errMsg = String(m.errorMsg ?? "");
      const failed = Boolean(m.failed || m.errorOnly || errMsg || wasPending);
      const errorOnly = Boolean(m.errorOnly || (wasPending && !m.content && !m.reasoning));
      return {
        role: m.role,
        content: String(m.content ?? ""),
        reasoning: String(m.reasoning ?? ""),
        errorMsg: errMsg,
        incomplete: wasPending,
        pending: false,
        failed,
        stats: m.stats || {},
        errorOnly,
        atts
      };
    }) : [];
    return {
      id: String(raw.id),
      rev: Number(raw.rev || 1),
      dirty: false,
      ts: Number(raw.ts || Date.now()),
      updatedTs: Number(raw.updatedTs || raw.ts || Date.now()),
      title: String(raw.title || I18N[lang].default_chat_title),
      msgs
    };
  }

  function readOrderFromStorage() {
    try {
      const arr = JSON.parse(localStorage.getItem(CONV_ORDER_KEY) || "[]");
      return Array.isArray(arr) ? arr.filter(x => typeof x === "string" && x) : [];
    } catch { return []; }
  }

  function readConvItemFromStorage(id) {
    try {
      const raw = JSON.parse(localStorage.getItem(CONV_ITEM_PREFIX + id) || "null");
      return normalizeLoadedConv(raw);
    } catch { return null; }
  }

  function readTombstonesFromStorage() {
    try {
      const arr = JSON.parse(localStorage.getItem(CONV_TOMB_KEY) || "[]");
      return new Set(Array.isArray(arr) ? arr.filter(x => typeof x === "string" && x) : []);
    } catch { return new Set(); }
  }

  function readRevLedgerFromStorage() {
    try {
      const obj = JSON.parse(localStorage.getItem(CONV_REV_KEY) || "{}");
      return (obj && typeof obj === "object" && !Array.isArray(obj)) ? obj : {};
    } catch { return {}; }
  }

  function serializeConvForStorage(c, targetRev, dropNewFileBodies, writerToken = "") {
    return {
      id: c.id,
      rev: targetRev,
      writer: writerToken,
      ts: c.ts || Date.now(),
      updatedTs: c.updatedTs || Date.now(),
      title: c.title,
      msgs: (c.msgs || []).map(m => ({
        role: m.role,
        content: m.content,
        reasoning: m.reasoning,
        errorMsg: m.errorMsg || "",
        incomplete: Boolean(m.incomplete),
        pending: Boolean(m.pending || m.streaming),
        failed: Boolean(m.failed || m.errorOnly || m.errorMsg || m.incomplete),
        stats: m.stats,
        errorOnly: Boolean(m.errorOnly),
        atts: (m.atts || m.attsMeta || []).map(a => {
          if (a.kind === "file") {
            const keepText = a.persisted !== false && typeof a.text === "string" && (!dropNewFileBodies || Boolean(a.storedInLs));
            return { kind:"file", name:a.name, sub:a.sub, text: keepText ? a.text : undefined, persisted: keepText };
          }
          return { kind:a.kind, name:a.name, sub:a.sub, duration:a.duration, persisted:false };
        })
      }))
    };
  }
)VXUI",
      R"VXUI(
  function markAllFileBodiesStored(c) {
    for (const m of (c.msgs || [])) {
      const atts = Array.isArray(m.atts) ? m.atts : [];
      for (const a of atts) {
        if (a.kind === "file" && a.persisted !== false && typeof a.text === "string") {
          a.storedInLs = true;
        }
      }
    }
  }

  function hasUnstoredFileBodies(c) {
    for (const m of (c.msgs || [])) {
      const atts = Array.isArray(m.atts) ? m.atts : [];
      for (const a of atts) {
        if (a.kind === "file" && !a.storedInLs && a.persisted !== false && typeof a.text === "string") {
          return true;
        }
      }
    }
    return false;
  }

  function purgeDeletedConvInMemory(id) {
    if (!id) return false;
    deletedConvIds.add(id);
    const wasGeneratingThis = (activeGenConvId === id);
    convs = convs.filter(x => x.id !== id);
    if (wasGeneratingThis) cancelActiveGeneration(true);
    if (activeId === id) activeId = convs[0]?.id || null;
    return wasGeneratingThis;
  }

  function forkConflictingConv(c, storedSnap = null, insertStoredInMemory = false) {
    const oldId = c.id;
    const forkedId = makeConvId();
    c.id = forkedId;
    c.rev = 0;
    c.dirty = true;
    if (activeId === oldId) activeId = forkedId;
    if (activeGenConvId === oldId) activeGenConvId = forkedId;
    if (insertStoredInMemory && storedSnap && !convs.some(x => x.id === oldId)) {
      convs.push(storedSnap);
    }
    return forkedId;
  }

  function runWithCrossTabLock(fn) {
    if (navigator && navigator.locks && typeof navigator.locks.request === "function") {
      return navigator.locks.request("vx_studio_storage_v2", { mode: "exclusive" }, () => fn());
    }
    return Promise.resolve(fn());
  }

  function writeFreshOrderToStorage(targetId, bumpToTop, tombs) {
    const curOrder = readOrderFromStorage().filter(x => !deletedConvIds.has(x) && !tombs.has(x));
    let nextOrder;
    if (bumpToTop || !curOrder.includes(targetId)) {
      nextOrder = [targetId, ...curOrder.filter(x => x !== targetId)];
    } else {
      nextOrder = curOrder;
    }
    localStorage.setItem(CONV_ORDER_KEY, JSON.stringify(nextOrder));
  }

  // Unified multi-tab conversation persistence controller:
  // - Serializes via Web Locks API (navigator.locks) when available AND uses 2-phase revision ledger + CAS + tombstones for lockless safety
  // - Commits c.rev ONLY after localStorage writes succeed; preserves local-only attachment state on slimmed quota saves
  // - Never evicts existing chats, never strips already-saved attachment bodies, and never resurrects cross-tab deleted chats
  function saveConvRecordSync(c, bumpToTop = false, allowUnlisted = false) {
    if (!c || !c.id || deletedConvIds.has(c.id)) return false;
    if (!allowUnlisted && !convs.some(x => x.id === c.id)) return false;

    for (let attempt = 0; attempt < 4; ++attempt) {
      const tombs = readTombstonesFromStorage();
      const storedOrder = readOrderFromStorage();
      const ledger = readRevLedgerFromStorage();
      let prevItemRaw = null;
      try { prevItemRaw = localStorage.getItem(CONV_ITEM_PREFIX + c.id); } catch {}
      let stored = null;
      let prevParsedWriter = null;
      if (prevItemRaw) {
        try {
          const parsed = JSON.parse(prevItemRaw);
          prevParsedWriter = parsed?.writer || null;
          stored = normalizeLoadedConv(parsed);
        } catch { stored = null; }
      }
      const baseRev = Number(c.rev || 0);
      if (tombs.has(c.id) || (baseRev > 0 && (!stored || !storedOrder.includes(c.id)))) {
        purgeDeletedConvInMemory(c.id);
        return false;
      }
      const ledgerRev = Number(ledger[c.id]?.rev || 0);
      const effectiveStoredRev = Math.max(Number(stored?.rev || 0), ledgerRev);
      if (effectiveStoredRev > baseRev) {
        if ((!c.msgs || c.msgs.length === 0) && stored) {
          Object.assign(c, stored);
          c.dirty = false;
          return true;
        }
        forkConflictingConv(c, stored, !allowUnlisted);
        stored = null;
        prevItemRaw = null;
        prevParsedWriter = null;
        bumpToTop = true;
      }

      const targetId = c.id;
      const itemKey = CONV_ITEM_PREFIX + targetId;
      const curBaseRev = Number(c.rev || 0);
      const nextRev = Math.max(curBaseRev, Number(stored?.rev || 0), Number(readRevLedgerFromStorage()[targetId]?.rev || 0)) + 1;
      const myToken = `${TAB_UID}:${++writeTokenSeq}`;
      const prevLedgerEntry = readRevLedgerFromStorage()[targetId] || null;
      c.updatedTs = Date.now();

      const rollbackAttempt = () => {
        try {
          const curLed = readRevLedgerFromStorage();
          if (curLed[targetId]?.writer === myToken) {
            if (prevLedgerEntry) curLed[targetId] = prevLedgerEntry;
            else delete curLed[targetId];
            if (Object.keys(curLed).length) localStorage.setItem(CONV_REV_KEY, JSON.stringify(curLed));
            else localStorage.removeItem(CONV_REV_KEY);
          }
        } catch {}
        try {
          const curRaw = localStorage.getItem(itemKey);
          if (curRaw !== null) {
            let curW = null;
            try { curW = JSON.parse(curRaw)?.writer || null; } catch {}
            if (curW === myToken) {
              if (prevItemRaw === null) localStorage.removeItem(itemKey);
              else localStorage.setItem(itemKey, prevItemRaw);
            }
          } else if (prevItemRaw !== null && prevParsedWriter && !readTombstonesFromStorage().has(targetId)) {
            localStorage.setItem(itemKey, prevItemRaw);
          }
        } catch {}
      };

      const tryCommitPayload = (dropNewBodies) => {
        // Phase 1: Claim revision in ledger before writing item so any interleaved writer on targetId observes nextRev and forks
        const led1 = readRevLedgerFromStorage();
        led1[targetId] = { rev: nextRev, writer: myToken };
        const ledKeys = Object.keys(led1);
        if (ledKeys.length > 128) delete led1[ledKeys[0]];
        localStorage.setItem(CONV_REV_KEY, JSON.stringify(led1));

        // Verify no interleaved delete or item commit occurred during Phase 1
        if (readTombstonesFromStorage().has(targetId)) return "deleted";
        let midRaw = null;
        try { midRaw = localStorage.getItem(itemKey); } catch {}
        if (midRaw !== prevItemRaw) {
          let midRev = 0;
          try { midRev = Number(JSON.parse(midRaw || "null")?.rev || 0); } catch {}
          if ((curBaseRev > 0 && midRaw === null) || midRev > curBaseRev) {
            rollbackAttempt();
            return "retry";
          }
        }

        // Phase 2: Write conversation record
        const serialized = JSON.stringify(serializeConvForStorage(c, nextRev, dropNewBodies, myToken));
        localStorage.setItem(itemKey, serialized);

        // Verify no interleaved delete or item overwrite occurred during Phase 2
        const postTombs = readTombstonesFromStorage();
        if (postTombs.has(targetId)) {
          try { localStorage.removeItem(itemKey); } catch {}
          try {
            const cleanOrd = readOrderFromStorage().filter(x => x !== targetId && !postTombs.has(x));
            localStorage.setItem(CONV_ORDER_KEY, JSON.stringify(cleanOrd));
          } catch {}
          return "deleted";
        }
        let afterRaw = null;
        try { afterRaw = localStorage.getItem(itemKey); } catch {}
        let afterWriter = null;
        try { afterWriter = JSON.parse(afterRaw || "null")?.writer || null; } catch {}
        if (afterWriter !== myToken) return "retry";

        // Phase 3: Merge into fresh order list without clobbering concurrent new chats from other tabs
        writeFreshOrderToStorage(targetId, bumpToTop || !stored, postTombs);
        return "ok";
      };

      try {
        const res = tryCommitPayload(false);
        if (res === "deleted") { purgeDeletedConvInMemory(targetId); return false; }
        if (res === "retry") continue;
        c.rev = nextRev;
        c.dirty = false;
        markAllFileBodiesStored(c);
        return true;
      } catch {
        rollbackAttempt();
        if (hasUnstoredFileBodies(c)) {
          try {
            const resSlim = tryCommitPayload(true);
            if (resSlim === "deleted") { purgeDeletedConvInMemory(targetId); return false; }
            if (resSlim === "retry") continue;
            c.rev = nextRev;
            // Keep dirty=true when session-only file bodies remain in RAM so cross-tab conflict forks instead of losing them
            c.dirty = hasUnstoredFileBodies(c);
            showComposerNotice(I18N[lang].quota_file_warn);
            return true;
          } catch {
            rollbackAttempt();
          }
        }
        c.dirty = true;
        showComposerNotice(I18N[lang].quota_full_warn);
        return false;
      }
    }
    c.dirty = true;
    return false;
  }

  function saveConvRecord(c, bumpToTop = false, allowUnlisted = false) {
    return runWithCrossTabLock(() => saveConvRecordSync(c, bumpToTop, allowUnlisted));
  }

  function deleteConvRecordSync(id) {
    if (!id) return;
    // Remove large item first so tombstone & order updates succeed even when storage was 100% full
    try { localStorage.removeItem(CONV_ITEM_PREFIX + id); } catch {}
    const tombs = readTombstonesFromStorage();
    tombs.add(id);
    const tombArr = [...tombs];
    while (tombArr.length > 256) tombArr.shift();
    try { localStorage.setItem(CONV_TOMB_KEY, JSON.stringify(tombArr)); } catch {}
    try {
      const led = readRevLedgerFromStorage();
      if (Object.prototype.hasOwnProperty.call(led, id)) {
        delete led[id];
        if (Object.keys(led).length) localStorage.setItem(CONV_REV_KEY, JSON.stringify(led));
        else localStorage.removeItem(CONV_REV_KEY);
      }
    } catch {}
    try {
      const order = readOrderFromStorage().filter(x => x !== id && !tombs.has(x));
      localStorage.setItem(CONV_ORDER_KEY, JSON.stringify(order));
    } catch {}
  }

  function deleteConvRecord(id) {
    return runWithCrossTabLock(() => deleteConvRecordSync(id));
  }
)VXUI",
      R"VXUI(
  function loadConvsFromStorageSync(preserveStreamingId = null) {
    const tombs = readTombstonesFromStorage();
    for (const tid of tombs) {
      if (!deletedConvIds.has(tid)) purgeDeletedConvInMemory(tid);
    }
    let order = readOrderFromStorage().filter(x => !deletedConvIds.has(x));
    if (!order.length && !convs.length) {
      try {
        const legacy = JSON.parse(localStorage.getItem("vx_convs_v1") || "[]");
        if (Array.isArray(legacy) && legacy.length) {
          for (let i = legacy.length - 1; i >= 0; --i) {
            const norm = normalizeLoadedConv(legacy[i]);
            if (norm && !deletedConvIds.has(norm.id)) {
              norm.rev = 0;
              saveConvRecordSync(norm, true, true);
            }
          }
          order = readOrderFromStorage().filter(x => !deletedConvIds.has(x));
        }
      } catch {}
    }
    const orderSet = new Set(order);
    const prevList = convs.slice();
    const prevById = new Map();
    const memoryOnly = [];
    for (const loc of prevList) {
      if (!loc || !loc.id || deletedConvIds.has(loc.id)) continue;
      if (Number(loc.rev || 0) > 0) {
        const stillStored = orderSet.has(loc.id) && Boolean(readConvItemFromStorage(loc.id));
        if (!stillStored) {
          purgeDeletedConvInMemory(loc.id);
          continue;
        }
        prevById.set(loc.id, loc);
      } else {
        memoryOnly.push(loc);
      }
    }
    const next = [...memoryOnly];
    const seen = new Set(memoryOnly.map(c => c.id));
    for (const id of order) {
      if (deletedConvIds.has(id) || seen.has(id)) continue;
      const local = prevById.get(id);
      if (preserveStreamingId && id === preserveStreamingId && local) {
        next.push(local);
        seen.add(id);
        continue;
      }
      const loaded = readConvItemFromStorage(id);
      if (!loaded) continue;
      if (local) {
        const locRev = Number(local.rev || 0);
        const stoRev = Number(loaded.rev || 0);
        if (locRev >= stoRev) {
          next.push(local);
        } else if (local.dirty || hasUnstoredFileBodies(local)) {
          const forkedId = forkConflictingConv(local, null, false);
          next.unshift(local);
          seen.add(forkedId);
          next.push(loaded);
        } else {
          next.push(loaded);
        }
      } else {
        next.push(loaded);
      }
      seen.add(id);
    }
    convs = next;
    if (activeId && !convs.some(c => c.id === activeId)) {
      activeId = convs[0]?.id || null;
    }
  }

  function loadConvsFromStorage(preserveStreamingId = null) {
    loadConvsFromStorageSync(preserveStreamingId);
  }

  loadConvsFromStorage();

  function esc(s) {
    return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
  }

  function safeImgSrc(u) {
    const s = String(u ?? "");
    return /^data:image\/(png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=]+$/i.test(s) ? esc(s) : "";
  }

  let noticeTimer = null;
  function showComposerNotice(msg) {
    const box = $("compNotice");
    const txt = $("compNoticeText");
    if (!box || !txt) return;
    txt.textContent = msg;
    box.classList.add("show");
    clearTimeout(noticeTimer);
    noticeTimer = setTimeout(() => box.classList.remove("show"), 6500);
  }

  function syncVisionControls() {
    const d = I18N[lang];
    $("visionBadge").style.display = hasVision ? "inline-block" : "none";
    $("vidFramesField").style.display = hasVision ? "flex" : "none";
    $("filePicker").setAttribute("accept", hasVision ? VISION_ACCEPT : TEXT_ACCEPT);
    const phKey = hasVision ? "chat_ph" : "chat_ph_text";
    $("chatInput").setAttribute("data-i18n-ph", phKey);
    $("chatInput").setAttribute("placeholder", d[phKey]);
    const attLblKey = hasVision ? "attach" : "attach_text";
    const attTipKey = hasVision ? "attach_tip" : "attach_tip_text";
    $("btnAttachLabel").setAttribute("data-i18n", attLblKey);
    $("btnAttachLabel").textContent = d[attLblKey];
    $("btnAttach").setAttribute("data-i18n-title", attTipKey);
    $("btnAttach").setAttribute("title", d[attTipKey]);
  }

  function authHeaders(extra = {}) {
    const h = Object.assign({}, extra);
    if (apiKey) h["Authorization"] = "Bearer " + apiKey;
    return h;
  }

  async function apiFetch(url, opts = {}) {
    opts.headers = authHeaders(opts.headers || {});
    const res = await fetch(url, opts);
    if (res.status === 401) $("keyModal").classList.add("open");
    return res;
  }

  function renderBenchStatus() {
    const d = I18N[lang];
    const s = benchStatusState;
    let txt = d.bs_ready;
    if (s.kind === "running") txt = `${d.bs_running} ${s.rep} / ${s.reps}...`;
    else if (s.kind === "done") txt = `${d.bs_done_pre}${s.reps}${d.bs_done_post}`;
    else if (s.kind === "stopped") txt = d.bs_stopped;
    else if (s.kind === "error") txt = d.bs_error + s.err;
    $("bResStatus").textContent = txt;
    if (benchMetricsState) {
      $("bResMed").textContent = `${d.median_lbl}: ${benchMetricsState.med.toFixed(2)} tok/s`;
      $("bResTotalTok").textContent = `${d.total_lbl}: ${benchMetricsState.total} ${d.tokens_unit}`;
    } else {
      $("bResMed").textContent = `${d.median_lbl}: -- tok/s`;
      $("bResTotalTok").textContent = `${d.total_lbl}: 0 ${d.tokens_unit}`;
    }
  }

  function renderRaceFromState(mountFresh = true) {
    const box = $("bRaceBox");
    if (!box) return;
    const d = I18N[lang];
    if (!benchRaceState) {
      box.textContent = d.race_empty;
      return;
    }
    const { conc, maxTok, prog, streamTps } = benchRaceState;
    let fillEls = Array.from(box.querySelectorAll(".js-race-fill"));
    let statEls = Array.from(box.querySelectorAll(".js-race-stat"));
    if (mountFresh || fillEls.length !== conc) {
      box.innerHTML = prog.map((_, idx) =>
        `<div class="race-row"><strong>${esc(d.stream_lbl)} #${idx + 1}</strong><div class="kv-bar" style="height:9px"><div class="kv-fill js-race-fill" style="width:0%"></div></div><span class="js-race-stat" style="font-family:ui-monospace,monospace;text-align:right">0 tok · 0/s</span></div>`
      ).join("");
      fillEls = Array.from(box.querySelectorAll(".js-race-fill"));
      statEls = Array.from(box.querySelectorAll(".js-race-stat"));
    }
    for (let i = 0; i < conc; ++i) {
      const p = Math.min(100, (prog[i] / Math.max(1, maxTok)) * 100);
      if (fillEls[i]) fillEls[i].style.width = p.toFixed(1) + "%";
      if (statEls[i]) statEls[i].textContent = `${prog[i]} tok · ${streamTps[i].toFixed(0)}/s`;
    }
  }

  function renderTokenizerFromState() {
    const d = I18N[lang];
    if (!lastTokState || !lastTokState.textLen) {
      $("tokSummary").textContent = `0 ${d.tokens_unit}`;
      $("tokChips").innerHTML = "";
      return;
    }
    const { textLen, totalIds, chips } = lastTokState;
    const ratio = totalIds ? (textLen / totalIds).toFixed(2) : "0.00";
    $("tokSummary").textContent = `${totalIds} ${d.tokens_unit} · ${ratio} chars/tok`;
    const palette = ["rgba(56,189,248,.16)","rgba(16,185,129,.16)","rgba(168,85,247,.16)","rgba(245,158,11,.16)","rgba(236,72,153,.16)"];
    $("tokChips").innerHTML = chips.map((ch, i) =>
      `<span class="tok-chip" style="background:${palette[i % palette.length]}" title="${esc(ch.tip)}">${esc(ch.disp)} <small style="opacity:.62">${ch.id}</small></span>`
    ).join("") + (totalIds > chips.length ? `<span class="tok-chip">+${totalIds - chips.length} ${esc(d.more_tokens)}</span>` : "");
  }
)VXUI",
      R"VXUI(
  function applyThemeAndLang() {
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.setAttribute("lang", lang);
    const d = I18N[lang];
    $("btnLang").textContent = lang === "en" ? "EN / KO" : "KO / EN";
    document.querySelectorAll("[data-i18n]").forEach(el => {
      const k = el.getAttribute("data-i18n");
      if (k === "connecting" && hasConnectedOnce) return;
      if (d[k]) el.textContent = d[k];
    });
    document.querySelectorAll("[data-i18n-ph]").forEach(el => {
      const k = el.getAttribute("data-i18n-ph");
      if (d[k]) el.setAttribute("placeholder", d[k]);
    });
    document.querySelectorAll("[data-i18n-title]").forEach(el => {
      const k = el.getAttribute("data-i18n-title");
      if (d[k]) el.setAttribute("title", d[k]);
    });
    syncVisionControls();
    if (!benchPresetTouched) {
      $("bPreset").value = lang === "ko" ? "ko_code" : "en_code";
    }
    const curTok = $("tokInput").value;
    if (!curTok || curTok === I18N.en.tok_sample || curTok === I18N.ko.tok_sample) {
      $("tokInput").value = d.tok_sample;
      if ($("pane-api").classList.contains("active")) updateTokenizer();
      else renderTokenizerFromState();
    } else {
      renderTokenizerFromState();
    }
    for (const c of convs) {
      if (c.msgs.length === 0 && (c.title === I18N.en.default_chat_title || c.title === I18N.ko.default_chat_title)) {
        c.title = d.default_chat_title;
        saveConvRecord(c, false);
      }
    }
    $("btnSleepToggle").textContent = isSleeping ? d.wake_btn : d.sleep_btn;
    renderBenchStatus();
    renderRaceFromState(true);
    renderSidebar();
    renderAttachTray();
    renderChat();
    updateSdkSnippet();
    if (lastStatusSnap) {
      if (lastStatusSnap.offline) renderOfflineState(lastStatusSnap.authReq);
      else renderTelemetryView(lastStatusSnap.st, lastStatusSnap.ps, false);
    }
    drawSparkline();
  }

  function fmtBytes(b) {
    if (b < 1024) return b + " B";
    if (b < 1048576) return (b / 1024).toFixed(1) + " KB";
    return (b / 1048576).toFixed(2) + " MB";
  }

  function renderAttachTray() {
    const tray = $("attachTray");
    const d = I18N[lang];
    tray.classList.toggle("has-items", pendingAtts.length > 0);
    tray.innerHTML = pendingAtts.map((a, i) => {
      let lead = `<span style="font-size:20px">📄</span>`;
      if (a.kind === "image") {
        const sUrl = safeImgSrc(a.dataUrl);
        if (sUrl) lead = `<img class="att-thumb" src="${sUrl}" alt="img"/>`;
      } else if (a.kind === "video" && Array.isArray(a.frames)) {
        lead = `<div class="att-strip">${a.frames.slice(0, 3).map(f => {
          const sUrl = safeImgSrc(f.url);
          return sUrl ? `<img src="${sUrl}" alt="f"/>` : "";
        }).join("")}</div>`;
      }
      return `<div class="att-card">
        ${lead}
        <div class="att-info"><div class="att-name" title="${esc(a.name)}">${esc(a.name)}</div><div class="att-sub">${esc(a.sub)}</div></div>
        <button class="att-rm" data-rm-att="${i}" title="${esc(d.remove_tip)}">✕</button>
      </div>`;
    }).join("");
    tray.querySelectorAll("[data-rm-att]").forEach(btn => {
      btn.addEventListener("click", () => {
        pendingAtts.splice(Number(btn.getAttribute("data-rm-att")), 1);
        renderAttachTray();
      });
    });
  }

  function processImageFile(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        const maxEdge = 1536;
        let w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
        if (w > maxEdge || h > maxEdge) {
          const r = Math.min(maxEdge / w, maxEdge / h);
          w = Math.max(1, Math.round(w * r)); h = Math.max(1, Math.round(h * r));
        }
        const cv = document.createElement("canvas");
        cv.width = w; cv.height = h;
        const ctx = cv.getContext("2d");
        ctx.fillStyle = "#ffffff";
        const usePng = (file.type === "image/png" && file.size <= 1500000);
        if (!usePng) ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
        const dataUrl = usePng ? cv.toDataURL("image/png") : cv.toDataURL("image/jpeg", 0.90);
        URL.revokeObjectURL(url);
        resolve({ kind:"image", name: file.name || "clipboard.png", sub:`${w}×${h} · ${fmtBytes(file.size)}`, dataUrl, persisted:false });
      };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error(I18N[lang].err_img_decode + file.name)); };
      img.src = url;
    });
  }

  function processVideoFile(file, numFrames) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const vid = document.createElement("video");
      vid.preload = "auto";
      vid.muted = true;
      vid.playsInline = true;
      vid.onloadedmetadata = async () => {
        try {
          const dur = Number.isFinite(vid.duration) && vid.duration > 0 ? vid.duration : 1.0;
          const n = Math.max(2, Math.min(12, numFrames || 6));
          const maxEdge = 1024;
          let w = vid.videoWidth || 640, h = vid.videoHeight || 360;
          if (w > maxEdge || h > maxEdge) {
            const r = Math.min(maxEdge / w, maxEdge / h);
            w = Math.max(1, Math.round(w * r)); h = Math.max(1, Math.round(h * r));
          }
          const cv = document.createElement("canvas");
          cv.width = w; cv.height = h;
          const ctx = cv.getContext("2d");
          const frames = [];
          for (let i = 0; i < n; ++i) {
            const ts = n === 1 ? 0 : Math.min(Math.max(0.02, (dur * (i + 0.5)) / n), Math.max(0.02, dur - 0.05));
            await new Promise((resSeek, rejSeek) => {
              const to = setTimeout(() => rejSeek(new Error(I18N[lang].err_vid_timeout)), 6000);
              vid.onseeked = () => { clearTimeout(to); resSeek(); };
              vid.onerror = () => { clearTimeout(to); rejSeek(new Error(I18N[lang].err_vid_decode)); };
              vid.currentTime = ts;
            });
            ctx.drawImage(vid, 0, 0, w, h);
            frames.push({ ts: Number(ts.toFixed(2)), url: cv.toDataURL("image/jpeg", 0.86) });
          }
          URL.revokeObjectURL(url);
          resolve({ kind:"video", name:file.name, duration:Number(dur.toFixed(2)), sub:`${dur.toFixed(1)}s · ${frames.length} frames (${w}×${h})`, frames, persisted:false });
        } catch (err) {
          URL.revokeObjectURL(url);
          reject(err);
        }
      };
      vid.onerror = () => { URL.revokeObjectURL(url); reject(new Error(I18N[lang].err_vid_codec + file.name)); };
      vid.src = url;
    });
  }

  function processTextFile(file) {
    return new Promise((resolve, reject) => {
      const maxRead = 262144; // 256 KB safe context budget per file
      const slice = file.slice(0, maxRead);
      const fr = new FileReader();
      fr.onload = () => {
        let txt = String(fr.result ?? "");
        const truncated = file.size > maxRead;
        if (truncated) txt += `\n... [truncated at 256 KB of ${fmtBytes(file.size)}]`;
        const lines = txt.split(/\n/).length;
        resolve({ kind:"file", name:file.name, sub:`${fmtBytes(file.size)} · ${lines} lines`, text:txt, persisted:true, storedInLs:false });
      };
      fr.onerror = () => reject(new Error(I18N[lang].err_file_read + file.name));
      fr.readAsText(slice, "utf-8");
    });
  }

  function isVisualMediaFile(f) {
    const tp = String(f?.type || "");
    const nm = String(f?.name || "");
    return tp.startsWith("image/") || tp.startsWith("video/") || /\.(png|jpe?g|webp|gif|bmp|svg|mp4|webm|mov|m4v|ogg|avi|mkv)$/i.test(nm);
  }

  async function handleIncomingFiles(fileList) {
    if (!fileList || !fileList.length) return;
    const nFrames = Number($("pVidFrames")?.value || 6);
    for (const f of Array.from(fileList)) {
      if (isVisualMediaFile(f) && !hasVision) {
        showComposerNotice(I18N[lang].err_no_vision);
        continue;
      }
      try {
        $("liveStreamBadge").textContent = `${I18N[lang].processing} ${f.name}...`;
        if (String(f.type || "").startsWith("image/") || /\.(png|jpe?g|webp|gif|bmp)$/i.test(f.name || "")) {
          pendingAtts.push(await processImageFile(f));
        } else if (String(f.type || "").startsWith("video/") || /\.(mp4|webm|mov|m4v|ogg)$/i.test(f.name || "")) {
          pendingAtts.push(await processVideoFile(f, nFrames));
        } else {
          pendingAtts.push(await processTextFile(f));
        }
        renderAttachTray();
      } catch (e) {
        showComposerNotice(e.message);
      } finally {
        $("liveStreamBadge").textContent = "";
      }
    }
  }
)VXUI",
      R"VXUI(
  function ensureConv() {
    if (!convs.length) {
      const id = makeConvId();
      const fresh = { id, rev: 0, dirty: false, title: I18N[lang].default_chat_title, ts: Date.now(), updatedTs: Date.now(), msgs: [] };
      convs.unshift(fresh);
      activeId = id;
      saveConvRecord(fresh, true);
    }
    if (!activeId || !convs.find(c => c.id === activeId)) activeId = convs[0].id;
    return convs.find(c => c.id === activeId);
  }

  function cancelActiveGeneration(resetUiImmediate = false) {
    if (activeReqId && /^\d+$/.test(String(activeReqId))) {
      apiFetch("/v1/cancel", {
        method:"POST",
        headers:{"Content-Type":"application/json"},
        body:`{"request":${activeReqId}}`
      }).catch(() => {});
    }
    if (activeAbort) activeAbort.abort();
    if (resetUiImmediate) {
      activeAbort = null;
      activeReqId = null;
      activeGenConvId = null;
      $("btnStopGen").style.display = "none";
      $("btnSend").disabled = false;
      $("liveStreamBadge").textContent = "";
    }
  }

  function renderSidebar() {
    ensureConv();
    const d = I18N[lang];
    const q = ($("convSearch").value || "").trim().toLowerCase();
    const box = $("convList");
    box.innerHTML = convs.filter(c => !q || c.title.toLowerCase().includes(q)).map(c => `
      <div class="conv-item ${c.id === activeId ? "active" : ""}" data-cid="${esc(c.id)}">
        <div style="overflow:hidden;flex:1">
          <div class="conv-title">${esc(c.title)}</div>
          <div class="conv-meta">${c.msgs.length} ${esc(d.msgs_unit)}</div>
        </div>
        <button class="conv-del" data-del="${esc(c.id)}" title="${esc(d.delete_tip)}">✕</button>
      </div>`).join("");
    box.querySelectorAll(".conv-item").forEach(el => {
      el.addEventListener("click", e => {
        const del = e.target.getAttribute("data-del");
        if (del) {
          e.stopPropagation();
          purgeDeletedConvInMemory(del);
          deleteConvRecord(del);
          renderSidebar(); renderChat();
          return;
        }
        activeId = el.getAttribute("data-cid");
        $("sidebar").classList.remove("open");
        renderSidebar(); renderChat();
      });
    });
  }

  function renderMarkdown(raw) {
    if (!raw) return "";
    const d = I18N[lang];
    const blocks = [];
    let text = String(raw).replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lg, code) => {
      const idx = blocks.length;
      const langLabel = esc(lg || "code");
      const safeCode = esc(code.replace(/\n$/,""));
      blocks.push(`<div class="code-wrap"><div class="code-bar"><span>${langLabel}</span><button class="code-copy" data-copy-code="${idx}">${esc(d.copy_btn)}</button></div><pre>${safeCode}</pre></div>`);
      return `\x00VXCODE_${idx}\x00`;
    });
    text = esc(text);
    text = text.replace(/`([^`\n]+)`/g, '<code class="inline">$1</code>');
    text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/^### (.+)$/gm, "<h3>$1</h3>").replace(/^## (.+)$/gm, "<h2>$1</h2>").replace(/^# (.+)$/gm, "<h1>$1</h1>");
    const paras = text.split(/\n{2,}/).map(p => {
      if (/^\x00VXCODE_\d+\x00$/.test(p.trim())) return p.trim();
      if (/^<h[1-3]>/.test(p.trim())) return p.trim();
      if (/^(\s*[-*] .+(\n|$))+/.test(p)) {
        const items = p.trim().split(/\n/).map(l => `<li>${l.replace(/^\s*[-*]\s+/,"")}</li>`).join("");
        return `<ul>${items}</ul>`;
      }
      return `<p>${p.replace(/\n/g,"<br/>")}</p>`;
    }).join("");
    return paras.replace(/\x00VXCODE_(\d+)\x00/g, (_, i) => blocks[Number(i)] || "");
  }

  function splitThinkFromContent(content, reasoning) {
    let th = reasoning || "";
    let main = content || "";
    if (!th && main.startsWith("<think>")) {
      const end = main.indexOf("</think>");
      if (end >= 0) {
        th = main.slice(7, end).trim();
        main = main.slice(end + 8).replace(/^\n+/,"");
      } else {
        th = main.slice(7);
        main = "";
      }
    }
    return { th, main };
  }

  function buildTelemetryBarHtml(st) {
    if (!st) return "";
    const d = I18N[lang];
    const pills = [];
    if (st.tps > 0) {
      const prefix = st.tpsEst ? "~" : "";
      pills.push(`<span class="t-pill">${esc(d.pill_decode)} <strong>${prefix}${st.tps.toFixed(1)} tok/s</strong></span>`);
    }
    if (st.ttft > 0) pills.push(`<span class="t-pill">TTFT <strong>${st.ttft.toFixed(0)} ms</strong></span>`);
    if (st.pf_tps > 0) pills.push(`<span class="t-pill">${esc(d.pill_prefill)} <strong>${st.pf_tps.toFixed(0)} tok/s</strong></span>`);
    if (st.cached_tok > 0) pills.push(`<span class="t-pill">${esc(d.pill_cached)} <strong>${st.cached_tok} tok</strong></span>`);
    if (st.out_tok > 0) pills.push(`<span class="t-pill">${esc(d.pill_tokens)} <strong>${st.in_tok || 0} → ${st.out_tok}</strong></span>`);
    if (st.elapsed > 0) pills.push(`<span class="t-pill">${esc(d.pill_time)} <strong>${st.elapsed.toFixed(2)}s</strong></span>`);
    return pills.length ? `<div class="telemetry-bar">${pills.join("")}</div>` : "";
  }

  function buildThinkHtml(th, openDefault) {
    if (!th) return "";
    const d = I18N[lang];
    return `<details class="think-box" ${openDefault ? "open" : ""}>
      <summary class="think-sum"><span>${esc(d.think_proc)}</span><span class="js-think-len">${th.length} ${esc(d.chars_unit)}</span></summary>
      <div class="think-body js-think-text">${esc(th)}</div></details>`;
  }

  function buildErrorBoxHtml(m) {
    const errMsg = typeof m === "string" ? m : (m?.errorMsg || (m?.incomplete ? I18N[lang].err_incomplete_turn : ""));
    if (!errMsg) return "";
    return `<div class="err-box">[${esc(I18N[lang].err_label)}] ${esc(errMsg)}</div>`;
  }

  function bindCodeCopyButtons(root) {
    root.querySelectorAll(".code-copy[data-copy-code]").forEach(btn => {
      if (btn.__vxBound) return;
      btn.__vxBound = true;
      btn.addEventListener("click", () => {
        const pre = btn.closest(".code-wrap")?.querySelector("pre");
        if (pre) {
          navigator.clipboard.writeText(pre.textContent);
          btn.textContent = I18N[lang].copied_btn;
          setTimeout(() => { btn.textContent = I18N[lang].copy_btn; }, 1200);
        }
      });
    });
  }

  // O(1) incremental DOM update for the single active streaming assistant bubble (60 FPS rAF)
  function renderStreamingTurn(asst) {
    const sc = $("chatScroll");
    const row = sc.querySelector('.msg-row.assistant[data-streaming="1"]');
    if (!row) { renderChat(); return; }
    const nearBottom = (sc.scrollHeight - sc.scrollTop - sc.clientHeight) < 120;
    const { th, main } = splitThinkFromContent(asst.content, asst.reasoning);
    const thinkSlot = row.querySelector(".js-think-slot");
    if (thinkSlot) {
      if (!th) {
        if (thinkSlot.innerHTML) thinkSlot.innerHTML = "";
      } else {
        const existingDet = thinkSlot.querySelector("details.think-box");
        if (!existingDet) {
          thinkSlot.innerHTML = buildThinkHtml(th, !main);
        } else {
          const lenEl = existingDet.querySelector(".js-think-len");
          const txtEl = existingDet.querySelector(".js-think-text");
          if (lenEl) lenEl.textContent = `${th.length} ${I18N[lang].chars_unit}`;
          if (txtEl) txtEl.textContent = th;
          if (main && !existingDet.__vxAutoCollapsed) {
            existingDet.open = false;
            existingDet.__vxAutoCollapsed = true;
          }
        }
      }
    }
    const mdBody = row.querySelector(".js-md-body");
    if (mdBody) {
      const mdText = main || (asst.streaming ? "▍" : "");
      mdBody.innerHTML = mdText ? renderMarkdown(mdText) : "";
      bindCodeCopyButtons(mdBody);
    }
    const errSlot = row.querySelector(".js-err-slot");
    if (errSlot) errSlot.innerHTML = buildErrorBoxHtml(asst);
    const telSlot = row.querySelector(".js-telemetry-slot");
    if (telSlot) telSlot.innerHTML = buildTelemetryBarHtml(asst.stats);
    if (nearBottom) sc.scrollTop = sc.scrollHeight;
  }
)VXUI",
      R"VXUI(
  function getMsgAtts(m) {
    return Array.isArray(m?.atts) ? m.atts : (Array.isArray(m?.attsMeta) ? m.attsMeta : []);
  }

  function canReplayAttachments(atts) {
    for (const a of atts) {
      if (a.kind === "image" && !a.dataUrl) return false;
      if (a.kind === "video" && (!Array.isArray(a.frames) || !a.frames.length)) return false;
      if (a.kind === "file" && (a.persisted === false || typeof a.text !== "string")) return false;
    }
    return true;
  }

  function renderChat() {
    const conv = ensureConv();
    const sc = $("chatScroll");
    const d = I18N[lang];
    const cards = STARTERS[lang] || STARTERS.en;
    if (!conv.msgs.length) {
      sc.innerHTML = `<div class="empty-hero">
        <div class="empty-title">${esc(d.hero_title)}</div>
        <div class="empty-sub">${esc(d.hero_sub)}</div>
        <div class="chip-grid">${cards.map((s, i) => `
          <button class="prompt-chip" data-starter="${i}">
            <b>${esc(s.title)}</b><span>${esc(s.sub)}</span>
          </button>`).join("")}</div>
      </div>`;
      sc.querySelectorAll("[data-starter]").forEach(b => {
        b.addEventListener("click", () => {
          const card = (STARTERS[lang] || STARTERS.en)[Number(b.getAttribute("data-starter"))];
          if (card) { $("chatInput").value = card.text; sendMessage(null); }
        });
      });
      return;
    }
    sc.innerHTML = conv.msgs.map((m, idx) => {
      if (m.role === "user") {
        const atts = getMsgAtts(m);
        let mediaHtml = "";
        if (atts.length) {
          const imgs = atts.filter(a => a.kind === "image");
          const vids = atts.filter(a => a.kind === "video");
          const files = atts.filter(a => a.kind === "file");
          if (imgs.length) {
            mediaHtml += `<div class="msg-media">${imgs.map(a => {
              const sUrl = safeImgSrc(a.dataUrl);
              return sUrl
                ? `<img class="msg-img" src="${sUrl}" data-zoom="${sUrl}" title="${esc(a.name)}" alt="${esc(a.name)}"/>`
                : `<span class="t-pill">🖼️ ${esc(a.name)} (${esc(a.sub||"")})</span>`;
            }).join("")}</div>`;
          }
          for (const v of vids) {
            const strip = Array.isArray(v.frames) ? `<div class="msg-vid-strip">${v.frames.map(f => {
              const sUrl = safeImgSrc(f.url);
              const tsLbl = esc(String(f.ts ?? 0));
              return sUrl ? `<img src="${sUrl}" data-zoom="${sUrl}" title="t=${tsLbl}s" alt="t=${tsLbl}s"/>` : "";
            }).join("")}</div>` : "";
            mediaHtml += `<div class="msg-vid-box"><div style="font-size:12px;font-weight:700">🎬 ${esc(v.name)} <span style="opacity:.78;font-weight:400">(${esc(v.sub||"")})</span></div>${strip}</div>`;
          }
          for (const f of files) {
            mediaHtml += `<details class="msg-file-det"><summary style="cursor:pointer;font-weight:700">📄 ${esc(f.name)} <span style="opacity:.78;font-weight:400">(${esc(f.sub||"")})</span></summary>${f.text ? `<pre>${esc(f.text)}</pre>` : ""}</details>`;
          }
        }
        return `<div class="msg-row user"><div class="msg-head"><span>${esc(d.you_label)}</span></div><div class="msg-bubble">${mediaHtml}${m.content ? `<div>${esc(m.content)}</div>` : ""}</div></div>`;
      }
      const { th, main } = splitThinkFromContent(m.content, m.reasoning);
      const thinkHtml = buildThinkHtml(th, Boolean(m.streaming && !main));
      const mdText = main || (m.streaming ? "▍" : "");
      const errHtml = buildErrorBoxHtml(m);
      const bar = buildTelemetryBarHtml(m.stats);
      return `<div class="msg-row assistant" ${m.streaming ? 'data-streaming="1"' : ""}>
        <div class="msg-head"><span>${esc(modelId)}</span>
          ${!m.streaming && idx === conv.msgs.length - 1 ? `<button class="code-copy" id="btnRegenLast">${esc(d.regen_btn)}</button>` : ""}
        </div>
        <div class="msg-bubble"><div class="js-think-slot">${thinkHtml}</div><div class="md-body js-md-body">${mdText ? renderMarkdown(mdText) : ""}</div><div class="js-err-slot">${errHtml}</div><div class="js-telemetry-slot">${bar}</div></div>
      </div>`;
    }).join("");
    sc.querySelectorAll("[data-zoom]").forEach(img => {
      img.addEventListener("click", () => {
        const sUrl = safeImgSrc(img.getAttribute("data-zoom"));
        if (sUrl) {
          $("imgModalTarget").src = img.getAttribute("data-zoom");
          $("imgModal").classList.add("open");
        }
      });
    });
    bindCodeCopyButtons(sc);
    const rg = $("btnRegenLast");
    if (rg) rg.addEventListener("click", () => {
      if (activeAbort || conv.msgs.length < 2) return;
      const candUser = conv.msgs[conv.msgs.length - 2];
      const candAsst = conv.msgs[conv.msgs.length - 1];
      if (!candUser || candUser.role !== "user" || !candAsst || candAsst.role !== "assistant") return;
      const candAtts = getMsgAtts(candUser);
      if (!canReplayAttachments(candAtts)) {
        showComposerNotice(I18N[lang].regen_reattach_warn);
        return;
      }
      sendMessage({ isRegen: true, conv, prevUser: candUser, prevAsst: candAsst, prevTitle: conv.title });
    });
    sc.scrollTop = sc.scrollHeight;
  }

  function buildOpenAiContent(m) {
    const atts = getMsgAtts(m);
    let textBlock = m.content || "";
    const fileAtts = atts.filter(a => a.kind === "file" && typeof a.text === "string" && a.text.length > 0);
    if (fileAtts.length) {
      const filePrefix = fileAtts.map(f => `<attached_file name="${f.name}">\n${f.text}\n</attached_file>`).join("\n\n");
      textBlock = textBlock ? `${filePrefix}\n\n${textBlock}` : filePrefix;
    }
    if (!hasVision) return textBlock;
    const visualParts = [];
    for (const a of atts) {
      if (a.kind === "image" && a.dataUrl) {
        visualParts.push({ type:"image_url", image_url:{ url:a.dataUrl } });
      } else if (a.kind === "video" && Array.isArray(a.frames) && a.frames.length) {
        const tsList = a.frames.map(f => `${f.ts}s`).join(", ");
        textBlock = `[Video Attachment: ${a.name}, duration=${a.duration}s, ${a.frames.length} sampled keyframes at ${tsList}]\n` + textBlock;
        for (const f of a.frames) {
          visualParts.push({ type:"image_url", image_url:{ url:f.url } });
        }
      }
    }
    if (!visualParts.length) return textBlock;
    const parts = [...visualParts];
    parts.push({ type:"text", text: textBlock || I18N[lang].default_media_prompt });
    return parts;
  }

  // Unified SSE stream parser shared by Chat Studio and Benchmark Arena (requires [DONE], tracks finish_reason & usage)
  async function consumeSseStream(res, handlers) {
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    let sawDone = false;
    let finishReason = null;
    let lastUsage = null;
    const processLine = (rawLine, chunkNow) => {
      const line = rawLine.trim();
      if (!line.startsWith("data:")) return false;
      const payload = line.slice(5).trim();
      if (!payload) return false;
      if (payload === "[DONE]") { sawDone = true; return true; }
      let j;
      try { j = JSON.parse(payload); } catch { throw new Error(I18N[lang].err_sse_malformed); }
      if (j && j.error) {
        const msg = typeof j.error === "string" ? j.error : (j.error.message || JSON.stringify(j.error));
        throw new Error(msg);
      }
      const ch0 = j?.choices?.[0];
      if (ch0 && ch0.finish_reason !== undefined && ch0.finish_reason !== null && ch0.finish_reason !== "") {
        finishReason = String(ch0.finish_reason);
      }
      const delta = ch0?.delta;
      if (delta && handlers.onDelta) handlers.onDelta(delta, chunkNow);
      if (j?.usage) {
        lastUsage = j.usage;
        if (handlers.onUsage) handlers.onUsage(j.usage, chunkNow);
      }
      return false;
    };
    while (!sawDone) {
      const { value, done } = await reader.read();
      if (done) {
        buf += dec.decode();
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const ln = buf.slice(0, nl);
          buf = buf.slice(nl + 1);
          if (processLine(ln, performance.now())) break;
        }
        if (!sawDone && buf.trim()) processLine(buf, performance.now());
        break;
      }
      const chunkNow = performance.now();
      buf += dec.decode(value, { stream:true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const ln = buf.slice(0, nl);
        buf = buf.slice(nl + 1);
        if (processLine(ln, chunkNow)) break;
      }
      if (handlers.onChunkBatch) handlers.onChunkBatch(chunkNow);
    }
    if (!sawDone) {
      throw new Error(I18N[lang].err_sse_eof);
    }
    return { sawDone, finishReason, usage: lastUsage };
  }
)VXUI",
      R"VXUI(
  async function sendMessage(regenOpt = null) {
    if (activeAbort) return;
    const regenCtx = (regenOpt && regenOpt.isRegen === true) ? regenOpt : null;
    const conv = regenCtx ? regenCtx.conv : ensureConv();
    if (!conv || deletedConvIds.has(conv.id)) return;
    const txt = regenCtx ? String(regenCtx.prevUser.content || "").trim() : ($("chatInput").value || "").trim();
    const candidateAtts = regenCtx ? getMsgAtts(regenCtx.prevUser) : pendingAtts;
    if (!txt && !candidateAtts.length) return;
    if (!hasVision && candidateAtts.some(a => a.kind === "image" || a.kind === "video")) {
      showComposerNotice(I18N[lang].err_no_vision);
      return;
    }
    let responseFormat = undefined;
    const fmt = $("pFormat").value;
    if (fmt === "json_object") responseFormat = { type:"json_object" };
    else if (fmt === "json_schema") {
      try {
        responseFormat = { type:"json_schema", json_schema:{ name:"StudioResponse", strict:true, schema:JSON.parse($("pSchema").value) } };
      } catch (e) {
        showComposerNotice(`${I18N[lang].schema_err} ${e.message}`);
        return;
      }
    }

    let curAtts;
    let regenBaseLen = 0;
    const asst = { role:"assistant", content:"", reasoning:"", errorMsg:"", incomplete:false, pending:true, failed:false, streaming:true, errorOnly:false, stats:{} };
    if (regenCtx) {
      curAtts = candidateAtts.map(a => ({ ...a }));
      regenBaseLen = Math.max(0, conv.msgs.length - 2);
      conv.msgs.splice(regenBaseLen, 2, { role:"user", content:txt, atts:curAtts }, asst);
    } else {
      curAtts = pendingAtts.splice(0, pendingAtts.length);
      renderAttachTray();
      const isFirstTurn = conv.msgs.length === 0;
      if (isFirstTurn) conv.title = (txt || curAtts[0]?.name || I18N[lang].default_chat_title).slice(0, 34);
      conv.msgs.push({ role:"user", content:txt, atts:curAtts });
      conv.msgs.push(asst);
      $("chatInput").value = "";
      await saveConvRecord(conv, true);
      if (deletedConvIds.has(conv.id)) {
        renderSidebar(); renderChat();
        return;
      }
    }
    renderSidebar(); renderChat();

    const sys = ($("pSys").value || "").trim();
    const messages = [];
    if (sys) messages.push({ role:"system", content:sys });
    const isFailedAsst = m => Boolean(m && m.role === "assistant" && (m.failed || m.incomplete || m.pending || m.errorOnly || m.errorMsg));
    const isUnreplayableUser = m => {
      if (!m || m.role !== "user") return false;
      const atts = getMsgAtts(m);
      if (atts.length && !canReplayAttachments(atts)) return true;
      const payload = buildOpenAiContent(m);
      return !(payload || Array.isArray(payload));
    };
    for (let i = 0; i < conv.msgs.length - 1; ++i) {
      const m = conv.msgs[i];
      if (m.role === "assistant") {
        if (isFailedAsst(m)) continue;
        if (i > 0 && conv.msgs[i - 1]?.role === "user" && isUnreplayableUser(conv.msgs[i - 1])) continue;
        messages.push({ role:"assistant", content: m.content });
        continue;
      }
      if (m.role === "user") {
        if (isUnreplayableUser(m)) continue;
        if (i + 1 < conv.msgs.length - 1 && isFailedAsst(conv.msgs[i + 1])) continue;
        messages.push({ role:"user", content: buildOpenAiContent(m) });
      } else {
        messages.push({ role: m.role, content: m.content });
      }
    }
    const topK = Math.max(0, Math.trunc(Number($("pTopK").value) || 0));
    const body = {
      model: modelId,
      messages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: Number($("pTemp").value),
      top_p: Number($("pTopP").value),
      top_k: topK,
      max_tokens: Number($("pMaxTok").value),
      repetition_penalty: Number($("pRepPen").value),
      vx_reuse: reuseOn,
      chat_template_kwargs: { enable_thinking: thinkOn }
    };
    if (responseFormat) body.response_format = responseFormat;

    const ctrl = new AbortController();
    activeAbort = ctrl;
    activeReqId = null;
    activeGenConvId = conv.id;
    $("btnStopGen").style.display = "inline-block";
    $("btnSend").disabled = true;

    const t0 = performance.now();
    let tFirst = 0;
    let tLast = 0;
    let deltaEvents = 0;
    let serverDecodeTps = 0;
    let serverTtftMs = 0;
    let regenSucceeded = false;
    let skipFinalSave = false;

    try {
      const res = await apiFetch("/v1/chat/completions", {
        method:"POST",
        headers:{ "Content-Type":"application/json" },
        body:JSON.stringify(body),
        signal:ctrl.signal
      });
      if (activeAbort === ctrl) activeReqId = res.headers.get("X-VX-Request");
      if (!res.ok) {
        const errTxt = await res.text();
        throw new Error(`HTTP ${res.status}: ${errTxt}`);
      }
      const sseRes = await consumeSseStream(res, {
        onDelta(delta, chunkNow) {
          const rc = delta.reasoning_content || delta.reasoning || "";
          const cc = delta.content || "";
          if (!rc && !cc) return;
          if (!tFirst) { tFirst = chunkNow; asst.stats.ttft = tFirst - t0; }
          tLast = chunkNow;
          asst.reasoning += rc;
          asst.content += cc;
          ++deltaEvents;
          const decSec = (chunkNow - tFirst) / 1000;
          if (decSec >= 0.15 && deltaEvents > 1 && !serverDecodeTps) {
            const est = (deltaEvents - 1) / decSec;
            asst.stats.tps = est;
            asst.stats.tpsEst = true;
            if (activeAbort === ctrl) $("liveStreamBadge").textContent = `~${est.toFixed(1)} tok/s`;
          }
        },
        onUsage(u) {
          asst.stats.in_tok = u.prompt_tokens || 0;
          asst.stats.out_tok = u.completion_tokens || 0;
          asst.stats.cached_tok = u.prompt_tokens_details?.cached_tokens || 0;
          if (u.vx) {
            if (u.vx.ttft_ms > 0) { serverTtftMs = u.vx.ttft_ms; asst.stats.ttft = serverTtftMs; }
            if (u.vx.decode_tok_s > 0) serverDecodeTps = u.vx.decode_tok_s;
            if (u.vx.prefill_tok_s > 0) {
              asst.stats.pf_tps = u.vx.prefill_tok_s;
            } else {
              const pfTok = Math.max(0, asst.stats.in_tok - asst.stats.cached_tok);
              if (pfTok > 0 && u.vx.prefill_ms > 0) {
                asst.stats.pf_tps = pfTok / (u.vx.prefill_ms / 1000);
              }
            }
          }
        },
        onChunkBatch() {
          if (!window.__vxChatRaf) {
            window.__vxChatRaf = true;
            requestAnimationFrame(() => {
              window.__vxChatRaf = false;
              if (asst.streaming && activeId === conv.id && !deletedConvIds.has(conv.id)) renderStreamingTurn(asst);
            });
          }
        }
      });
      const compTok = sseRes.usage?.completion_tokens;
      const hasValidChatUsage = (typeof compTok === "number" && Number.isInteger(compTok) && compTok >= 0);
      if (!sseRes.sawDone || !hasValidChatUsage ||
          (sseRes.finishReason !== "stop" && sseRes.finishReason !== "length" && sseRes.finishReason !== "tool_calls")) {
        throw new Error(I18N[lang].err_gen_cancelled);
      }
      const tEnd = performance.now();
      const tFinalTok = tLast > tFirst ? tLast : tEnd;
      asst.stats.elapsed = (tFinalTok - t0) / 1000;
      if (serverDecodeTps > 0) {
        asst.stats.tps = serverDecodeTps;
        asst.stats.tpsEst = false;
        if (serverDecodeTps > sessionPeakTps) sessionPeakTps = serverDecodeTps;
      } else if (tFirst > 0 && (tFinalTok - tFirst) >= 100 && (asst.stats.out_tok || deltaEvents) > 1) {
        const nTok = asst.stats.out_tok || deltaEvents;
        asst.stats.tps = (nTok - 1) / ((tFinalTok - tFirst) / 1000);
        asst.stats.tpsEst = !asst.stats.out_tok;
      } else {
        asst.stats.tps = 0;
        asst.stats.tpsEst = false;
      }
      asst.pending = false;
      regenSucceeded = true;
    } catch (e) {
      asst.pending = false;
      const isUserAbort = (e.name === "AbortError" || ctrl.signal.aborted);
      const wasDeleted = deletedConvIds.has(conv.id) || !convs.some(x => x.id === conv.id);
      if (!wasDeleted) {
        if (regenCtx) {
          conv.msgs.splice(regenBaseLen, conv.msgs.length - regenBaseLen, regenCtx.prevUser, regenCtx.prevAsst);
          conv.title = regenCtx.prevTitle;
          const prevWasFailed = Boolean(regenCtx.prevAsst.failed || regenCtx.prevAsst.incomplete || regenCtx.prevAsst.errorOnly || regenCtx.prevAsst.errorMsg);
          if (!isUserAbort) {
            if (prevWasFailed) {
              regenCtx.prevAsst.failed = true;
              regenCtx.prevAsst.incomplete = false;
              regenCtx.prevAsst.errorMsg = e.message;
            } else {
              skipFinalSave = true;
              showComposerNotice(`${I18N[lang].err_label}: ${e.message}`);
            }
          } else {
            skipFinalSave = true;
          }
        } else if (!isUserAbort) {
          asst.failed = true;
          if (!asst.content && !asst.reasoning) asst.errorOnly = true;
          asst.errorMsg = e.message;
        } else {
          asst.incomplete = true;
          asst.failed = true;
          if (!asst.content && !asst.reasoning) asst.errorOnly = true;
          asst.errorMsg = I18N[lang].gen_stopped_lbl;
        }
      }
    } finally {
      asst.streaming = false;
      asst.pending = false;
      if (activeAbort === ctrl) {
        activeAbort = null;
        activeReqId = null;
        activeGenConvId = null;
        $("btnStopGen").style.display = "none";
        $("btnSend").disabled = false;
        $("liveStreamBadge").textContent = "";
      }
      let wasDeleted = deletedConvIds.has(conv.id) || !convs.some(x => x.id === conv.id);
      if (!wasDeleted) {
        if (!skipFinalSave) await saveConvRecord(conv, Boolean(regenCtx && regenSucceeded));
        wasDeleted = deletedConvIds.has(conv.id) || !convs.some(x => x.id === conv.id);
      }
      renderSidebar();
      if (wasDeleted || activeId === conv.id) renderChat();
    }
  }
)VXUI",
      R"VXUI(
  function drawSparkline() {
    const cv = $("tpsCanvas");
    if (!cv) return;
    const d = I18N[lang];
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const maxV = Math.max(50, ...tpsHistory) * 1.14;
    const maxPf = Math.max(200, ...pfHistory) * 1.14;
    ctx.strokeStyle = theme === "dark" ? "rgba(148,163,184,0.13)" : "rgba(15,23,42,0.09)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 3; ++i) {
      const y = (H / 4) * i;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }
    ctx.beginPath();
    pfHistory.forEach((v, i) => {
      const x = (i / (pfHistory.length - 1)) * (W - 16) + 8;
      const y = H - 14 - (v / maxPf) * (H - 34);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 2.2;
    ctx.stroke();
    const pfGrad = ctx.createLinearGradient(0, 0, 0, H);
    pfGrad.addColorStop(0, "rgba(52,211,153,0.22)");
    pfGrad.addColorStop(1, "rgba(52,211,153,0.0)");
    ctx.lineTo(W - 8, H - 14); ctx.lineTo(8, H - 14); ctx.closePath();
    ctx.fillStyle = pfGrad; ctx.fill();

    ctx.beginPath();
    tpsHistory.forEach((v, i) => {
      const x = (i / (tpsHistory.length - 1)) * (W - 16) + 8;
      const y = H - 14 - (v / maxV) * (H - 34);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.6;
    ctx.stroke();
    const grad = ctx.createLinearGradient(0, 0, 0, H);
    grad.addColorStop(0, "rgba(56,189,248,0.28)");
    grad.addColorStop(1, "rgba(56,189,248,0.0)");
    ctx.lineTo(W - 8, H - 14); ctx.lineTo(8, H - 14); ctx.closePath();
    ctx.fillStyle = grad; ctx.fill();

    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = theme === "dark" ? "#38bdf8" : "#0284c7";
    ctx.fillText(`${d.canvas_dec_max}: ${maxV.toFixed(0)} tok/s`, 10, 16);
    const pfLabel = `${d.canvas_pf_max}: ${maxPf.toFixed(0)} tok/s`;
    ctx.fillStyle = theme === "dark" ? "#34d399" : "#059669";
    ctx.fillText(pfLabel, W - ctx.measureText(pfLabel).width - 10, 16);
  }

  function renderOfflineState(authReq) {
    const d = I18N[lang];
    hasConnectedOnce = true;
    $("healthDot").className = "dot " + (authReq ? "warn" : "err");
    $("topModelLabel").textContent = authReq ? d.auth_req_lbl : d.offline_lbl;
  }

  function renderTelemetryView(st, ps, advanceHistory) {
    const d = I18N[lang];
    const m0 = ps.models?.[0] || {};
    if (m0.name) modelId = m0.name;
    modelMeta = m0;
    const bk = st.backend || {};
    const sc = st.scheduler || {};
    const en = st.engine || {};
    const ed = st.engine_detail || {};
    const reqObj = (st.requests && typeof st.requests === "object" && !Array.isArray(st.requests)) ? st.requests : {};
    const faulted = Boolean(st.faulted || bk.faulted);
    isSleeping = Boolean(ed.sleeping || reqObj.sleeping);
    const nextVision = Boolean(bk.vision);
    if (nextVision !== hasVision) {
      hasVision = nextVision;
      syncVisionControls();
    }
    hasConnectedOnce = true;

    $("healthDot").className = "dot" + (faulted ? " err" : (isSleeping ? " warn" : ""));
    const qLvl = m0.details?.quantization_level ? ` · ${m0.details.quantization_level}` : "";
    const stateTag = faulted ? d.fault_tag : (isSleeping ? d.sleep_tag : "");
    $("topModelLabel").textContent = `${modelId}${qLvl}${stateTag}`;
    $("sideArchLabel").textContent = (bk.name || "GPU").slice(0, 26);
    $("sideDraftBadge").textContent = bk.drafter ? d.spec_on : d.spec_base;
    $("sideCtxText").textContent = `CTX ${bk.context || m0.context_length || "--"}`;

    // Honest VRAM residency & sleep reporting
    const sizeGb = (m0.size || 0) / 1e9;
    const vramBytes = m0.size_vram || 0;
    const vramGb = vramBytes / 1e9;
    const hasResMetric = typeof bk.expert_residency === "number";
    const resPct = hasResMetric ? Math.max(0, Math.min(100, bk.expert_residency * 100)) : 0;
    if (isSleeping) {
      $("sideVramBar").style.width = "0%";
      $("sideVramText").textContent = d.vram_sleep;
      $("mVramHeld").textContent = "0.00 GB";
      $("mMissRate").textContent = d.pwr_sleeping;
    } else if (vramGb > 0) {
      const pct = sizeGb > 0 ? Math.min(100, (vramGb / sizeGb) * 100) : (hasResMetric ? resPct : 100);
      $("sideVramBar").style.width = pct.toFixed(0) + "%";
      $("sideVramText").textContent = `VRAM ${vramGb.toFixed(1)} GB`;
      $("mVramHeld").textContent = `${vramGb.toFixed(2)} GB`;
      $("mMissRate").textContent = (en.misses || 0) === 0
        ? `${d.miss_zero}${!bk.offloading ? " (" + d.full_vram + ")" : ""}`
        : `${d.miss_some}: ${en.misses} (${((en.miss_bytes || 0) / 1e6).toFixed(1)} MB)`;
    } else if (hasResMetric && bk.name && bk.name !== "mock" && bk.name !== "scripted-mock") {
      $("sideVramBar").style.width = resPct.toFixed(0) + "%";
      $("sideVramText").textContent = bk.offloading ? `${resPct.toFixed(0)}${d.tiered_vram}` : d.full_vram;
      $("mVramHeld").textContent = bk.offloading ? `${resPct.toFixed(0)}${d.tiered_vram}` : d.full_vram;
      $("mMissRate").textContent = (en.misses || 0) === 0
        ? d.miss_zero
        : `${d.miss_some}: ${en.misses} (${((en.miss_bytes || 0) / 1e6).toFixed(1)} MB)`;
    } else {
      $("sideVramBar").style.width = "0%";
      $("sideVramText").textContent = d.vram_na;
      $("mVramHeld").textContent = "-- GB";
      $("mMissRate").textContent = (en.misses || 0) === 0
        ? d.miss_zero
        : `${d.miss_some}: ${en.misses} (${((en.miss_bytes || 0) / 1e6).toFixed(1)} MB)`;
    }

    const nReplicas = Math.max(1, Number(bk.replicas || 1));
    const curAccTok = sc.accepted_tokens ?? en.accepted_tokens ?? 0;
    const curDecTok = sc.decode_tokens ?? en.decode_tokens ?? 0;
    const curDecWins = sc.windows || en.windows || 0;
    const curDecMs = ((sc.decode_ms || 0) > 0 ? sc.decode_ms : en.decode_ms) || 0;
    const curEngRows = en.decode_rows || 0;
    const curEngWins = en.windows || 0;
    const curEngDecMs = nReplicas > 1 ? curDecMs : (en.decode_ms || curDecMs || 0);
    const curPfTok = en.prefill_tokens || sc.prefill_tokens || 0;
    const curPfMs = en.prefill_ms || 0;

    let liveTps = 0;
    let liveRowRate = 0;
    let livePfTps = 0;
    if (advanceHistory) {
      const now = performance.now();
      if (prevSample) {
        const dt = (now - prevSample.t) / 1000;
        const dDecTok = curDecTok - prevSample.decTok;
        const dDecMs = curDecMs - prevSample.decMs;
        if (dDecTok > 0) {
          // With multiple replicas running concurrently, wall-clock dt (or max-replica curDecMs delta) captures true cluster aggregate tok/s
          liveTps = (nReplicas > 1 && dt > 0.03)
            ? (dDecTok / dt)
            : (dDecMs > 0.5 ? (dDecTok / (dDecMs / 1000)) : (dt > 0.03 ? dDecTok / dt : 0));
          if (liveTps > 0) lastDecTps = liveTps;
        }
        const dRows = curEngRows - prevSample.rows;
        const dEngDecMs = curEngDecMs - prevSample.engDecMs;
        if (dRows > 0) {
          liveRowRate = (nReplicas > 1 && dt > 0.03)
            ? (dRows / dt)
            : (dEngDecMs > 0.5 ? (dRows / (dEngDecMs / 1000)) : (dt > 0.03 ? dRows / dt : 0));
          if (liveRowRate > 0) lastRowRate = liveRowRate;
        }
        const dPfTok = curPfTok - prevSample.pfTok;
        const dPfMs = curPfMs - prevSample.pfMs;
        if (dPfTok > 0) {
          livePfTps = (nReplicas > 1 && dt > 0.05)
            ? (dPfTok / dt)
            : (dPfMs > 0.05 ? (dPfTok / (dPfMs / 1000)) : (dt > 0.05 ? dPfTok / dt : 0));
          if (livePfTps > 0) lastPrefillTps = livePfTps;
        }
      } else {
        if (curPfTok > 0 && curPfMs > 0.05) lastPrefillTps = curPfTok / (curPfMs / 1000);
        if (curDecTok > 0 && curDecMs > 0.5) lastDecTps = curDecTok / (curDecMs / 1000);
        if (curEngRows > 0 && curEngDecMs > 0.5) lastRowRate = curEngRows / (curEngDecMs / 1000);
      }
      prevSample = {
        t: now, decTok: curDecTok, decMs: curDecMs,
        rows: curEngRows, engDecMs: curEngDecMs, pfTok: curPfTok, pfMs: curPfMs
      };
      if (liveTps > sessionPeakTps) sessionPeakTps = liveTps;
    }

    const ewmaPfTps = (sc.est_prefill_us_per_token || 0) > 0.1 ? (1e6 / sc.est_prefill_us_per_token) : 0;
    const avgPfTps = (curPfTok > 0 && curPfMs > 0.05) ? (curPfTok / (curPfMs / 1000)) : 0;
    const shownPfTps = livePfTps > 0 ? livePfTps : (lastPrefillTps > 0 ? lastPrefillTps : (avgPfTps > 0 ? avgPfTps : ewmaPfTps));
    if (shownPfTps > sessionPeakPfTps) sessionPeakPfTps = shownPfTps;

    const avgDecTps = (curDecTok > 0 && curDecMs > 0.5) ? (curDecTok / (curDecMs / 1000)) : 0;
    if (sessionPeakTps === 0 && avgDecTps > 0) sessionPeakTps = avgDecTps;
    const shownDecTps = liveTps > 0 ? liveTps : (lastDecTps || sessionPeakTps || avgDecTps || 0);

    const avgRowRate = (curEngRows > 0 && curEngDecMs > 0.5) ? (curEngRows / (curEngDecMs / 1000)) : 0;
    const shownRowRate = liveRowRate > 0 ? liveRowRate : (lastRowRate || avgRowRate || 0);

    // Only mark LIVE when decode tokens actually advanced in this sample (never during pure prefill or idle)
    const isDecLive = (liveTps > 0);
    const decBadge = isDecLive ? d.live_badge : (curDecWins > 0 ? d.last_badge : d.ready_badge);
    if (advanceHistory) {
      tpsHistory.push(isDecLive ? liveTps : 0); tpsHistory.shift();
      pfHistory.push(livePfTps); pfHistory.shift();
      slotHistory.push(sc.active || 0); slotHistory.shift();
    }

    $("mLiveTps").innerHTML = `${shownDecTps.toFixed(1)} <span style="font-size:12px;color:${isDecLive ? "var(--ok)" : "var(--text-dim)"}">tok/s (${esc(decBadge)})</span>`;
    $("mPeakTps").textContent = `${d.peak_lbl} ${sessionPeakTps.toFixed(1)} tok/s · ${d.verified_lbl} ${shownRowRate.toFixed(1)} rows/s`;

    const pfBadge = livePfTps > 0 ? d.live_badge : (curPfTok > 0 ? d.last_badge : d.ready_badge);
    $("mLivePrefill").innerHTML = `${shownPfTps.toFixed(1)} <span style="font-size:12px;color:${livePfTps > 0 ? "var(--ok)" : "var(--text-dim)"}">tok/s (${esc(pfBadge)})</span>`;
    $("mPeakPrefill").textContent = `${d.peak_lbl} ${sessionPeakPfTps.toFixed(1)} tok/s · ${curPfTok} tok`;

    const curSlotWins = sc.decode_rows || curDecWins;
    const etau = curSlotWins > 0 ? (curDecTok / curSlotWins) : 0;
    const batchTokWin = (curDecWins > 0 && curSlotWins > curDecWins) ? ` · ${d.batch_lbl} ${(curDecTok / curDecWins).toFixed(1)} tok/win` : "";
    const rowsPerWin = curEngWins > 0 ? (curEngRows / curEngWins) : 0;
    $("mSpecTau").textContent = etau > 0 ? `${etau.toFixed(2)} tok/win` : (bk.drafter ? d.ready_badge : "1.00 tok/win");
    const rawEngDecMs = en.decode_ms || curDecMs || 0;
    const winMs = (curEngWins > 0 && rawEngDecMs > 0) ? (rawEngDecMs / curEngWins) : ((sc.est_window_us || 0) / 1000);
    $("mWinLatency").textContent = (rowsPerWin > 0 && winMs > 0)
      ? `${d.verified_lbl} ${rowsPerWin.toFixed(2)} rows/win · ${winMs.toFixed(2)} ms`
      : `${d.max_win_rows}: R=${bk.rows || 16}`;

    const totalSlots = (bk.slots || 1) * nReplicas;
    $("mSlotsActive").textContent = `${sc.active || 0} / ${totalSlots}`;
    $("mReuseHits").textContent = `${d.queued_lbl} ${sc.queued || 0} · ${d.reuse_lbl} ${sc.reuse_hits || 0} (${sc.reused_tokens || 0} tok)`;
    $("mBackendName").textContent = bk.name || "";

    const isLossy = Array.isArray(bk.lossy) ? bk.lossy.length > 0 : Boolean(bk.lossy);
    const snapHeld = sc.snapshots ?? ed.snapshots_held ?? 0;
    const snapMb = ed.snapshot_bytes ? ` (${(ed.snapshot_bytes / 1e6).toFixed(1)} MB)` : "";
    const pwrText = faulted
      ? `${d.pwr_faulted}: ${st.fault_error || "backend error"}`
      : (isSleeping ? d.pwr_sleeping : `${d.pwr_awake} (${d.wakes_lbl}: ${ed.wakes || 0})`);
    const rows = [
      [d.tr_mode, `${bk.mode || "default"} · Drafter=${bk.drafter ? "ON" : "OFF"} · Vision=${hasVision ? "ON" : "OFF"} · ${isLossy ? d.mode_lossy : d.mode_lossless}`],
      [d.tr_accepted, `${curAccTok} tok (${curDecTok} decode) · Avg ${avgDecTps.toFixed(1)} tok/s · E[τ]=${etau > 0 ? etau.toFixed(2) : "--"} tok/win${batchTokWin}`],
      [d.tr_verified, `${curEngWins} win · ${curEngRows} rows (${rowsPerWin > 0 ? rowsPerWin.toFixed(2) : "--"} rows/win) · ${shownRowRate.toFixed(1)} rows/s · ${rawEngDecMs.toFixed(0)} ms`],
      [d.tr_prefill, `${curPfTok} tok (${sc.prefill_calls || 0} calls) · ${curPfMs.toFixed(1)} ms · Avg ${avgPfTps.toFixed(1)} tok/s · ${d.peak_lbl} ${sessionPeakPfTps.toFixed(1)} tok/s`],
      [d.tr_requests, `Done ${sc.finished || 0}/${sc.submitted || 0} · Err ${sc.errors || 0} · Snapshots ${snapHeld}${snapMb} · ${d.parked_lbl} ${sc.parked || 0}`],
      [d.tr_power, pwrText]
    ];
    $("mDetailTable").querySelector("tbody").innerHTML = rows.map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join("");

    const reqs = Array.isArray(st.requests) ? st.requests : (reqObj.requests || reqObj.active || []);
    if (Array.isArray(reqs) && reqs.length) {
      $("mReqBody").innerHTML = reqs.map(r => {
        const promptCnt = r.prompt ?? r.prompt_tokens ?? 0;
        const fedCnt = r.fed ?? promptCnt;
        const genCnt = r.generated ?? r.tokens ?? 0;
        const ctxPos = r.pos ?? (fedCnt + genCnt);
        const slotStr = (r.slot !== undefined && r.slot >= 0) ? ` (S${r.slot})` : "";
        return `<tr><td>#${esc(r.id ?? 0)}${esc(slotStr)}</td><td>${esc(r.state || "active")}</td><td>${esc(promptCnt)} / ${esc(genCnt)}</td><td>${esc(ctxPos)}</td></tr>`;
      }).join("");
    } else {
      $("mReqBody").innerHTML = `<tr><td colspan="4" style="color:var(--text-mute)">${esc(d.active_lbl)}: ${sc.active || 0} · ${esc(d.parked_lbl)}: ${sc.parked || 0} · ${esc(d.queued_lbl)}: ${sc.queued || 0}</td></tr>`;
    }
    $("btnSleepToggle").textContent = d[isSleeping ? "wake_btn" : "sleep_btn"];
    drawSparkline();
  }
)VXUI",
      R"VXUI(
  async function pollTelemetry() {
    if (pollInFlight) return;
    pollInFlight = true;
    try {
      const [stRes, psRes] = await Promise.all([apiFetch("/v1/status"), apiFetch("/api/ps")]);
      if (stRes.status === 401) {
        lastStatusSnap = { offline: true, authReq: true };
        renderOfflineState(true);
        return;
      }
      if (!stRes.ok && stRes.status !== 503) {
        lastStatusSnap = { offline: true, authReq: false };
        renderOfflineState(false);
        return;
      }
      const st = await stRes.json();
      const ps = psRes.ok ? await psRes.json() : {};
      lastStatusSnap = { offline: false, st, ps };
      renderTelemetryView(st, ps, true);
    } catch {
      lastStatusSnap = { offline: true, authReq: false };
      renderOfflineState(false);
    } finally {
      pollInFlight = false;
    }
  }

  async function runBenchmark() {
    if (benchAbort) return;
    const presetKey = $("bPreset").value;
    const preset = BENCH_PROMPTS[presetKey] || BENCH_PROMPTS.en_code;
    const conc = Math.min(4, Math.max(1, Number($("bConc").value) || 1));
    const maxTok = Number($("bTokens").value);
    const temp = Number($("bTemp").value);
    const reps = Number($("bReps").value);

    const ctrl = new AbortController();
    benchAbort = ctrl;
    userStoppedBench = false;
    let firstBenchErr = null;
    $("btnStopBench").style.display = "inline-block";
    $("btnRunBench").disabled = true;
    $("bResConc").textContent = `C = ${conc}`;
    $("bResPeak").textContent = "-- tok/s";
    $("bResStream").textContent = "-- tok/s";
    $("bResTtft").textContent = "-- ms";
    $("bResTau").textContent = "--";
    benchMetricsState = null;

    const repTps = [];
    const allTtfts = [];
    let grandTokens = 0;
    let grandDecTok = 0;
    let grandReqWin = 0;

    try {
      const stBeforeRes = await apiFetch("/v1/status");
      const stBefore = (stBeforeRes.ok || stBeforeRes.status === 503) ? await stBeforeRes.json().catch(() => ({})) : {};
      for (let rep = 0; rep < reps; ++rep) {
        if (rep > 0) await new Promise(r => setTimeout(r, 700));
        benchStatusState = { kind:"running", rep: rep + 1, reps, err:"" };
        renderBenchStatus();
        const prog = new Array(conc).fill(0);
        const streamTps = new Array(conc).fill(0);
        benchRaceState = { conc, maxTok, prog, streamTps };
        renderRaceFromState(true);

        const tStart = performance.now();
        let tFirstAny = 0;
        let tLastAny = 0;
        const runOne = async (idx) => {
          const b = {
            model: modelId,
            messages: [{ role:"user", content: preset.msg + (conc > 1 ? ` [stream ${idx}]` : "") }],
            stream: true,
            stream_options: { include_usage: true },
            temperature: temp,
            max_tokens: maxTok,
            vx_reuse: false,
            chat_template_kwargs: { enable_thinking: false }
          };
          if (preset.schema) {
            b.response_format = { type:"json_schema", json_schema:{ name:"BenchSchema", strict:true, schema:preset.schema } };
          }
          const tReq0 = performance.now();
          let tReqFirst = 0, chunks = 0, outTok = 0, reqWins = 0, srvDecTps = 0;
          try {
            const r = await apiFetch("/v1/chat/completions", {
              method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(b), signal:ctrl.signal
            });
            if (!r.ok) {
              const errBody = await r.text();
              throw new Error(`HTTP ${r.status}: ${errBody}`);
            }
            const sseRes = await consumeSseStream(r, {
              onDelta(d, now) {
                if (!(d.content || d.reasoning_content)) return;
                if (!tReqFirst) { tReqFirst = now; allTtfts.push(now - tReq0); if (!tFirstAny) tFirstAny = now; }
                if (now > tLastAny) tLastAny = now;
                ++chunks; prog[idx] = chunks;
                if (now - tReqFirst >= 100 && !srvDecTps) streamTps[idx] = (chunks - 1) / ((now - tReqFirst) / 1000);
              },
              onUsage(u) {
                if (u.completion_tokens !== undefined) {
                  outTok = u.completion_tokens;
                  prog[idx] = outTok;
                }
                if (u.vx) {
                  if (u.vx.windows > 0) reqWins = u.vx.windows;
                  if (u.vx.decode_tok_s > 0) { srvDecTps = u.vx.decode_tok_s; streamTps[idx] = srvDecTps; }
                }
              },
              onChunkBatch() {
                if (!window.__vxRaceRaf) {
                  window.__vxRaceRaf = true;
                  requestAnimationFrame(() => { window.__vxRaceRaf = false; renderRaceFromState(false); });
                }
              }
            });
            const hasValidFinish = (sseRes.finishReason === "stop" || sseRes.finishReason === "length");
            const compTok = sseRes.usage?.completion_tokens;
            if (!sseRes.sawDone || !hasValidFinish || typeof compTok !== "number" || !Number.isInteger(compTok) || compTok <= 0) {
              throw new Error(I18N[lang].err_bench_incomplete);
            }
            const finalTok = compTok;
            renderRaceFromState(false);
            return { tok: finalTok, decTok: Math.max(0, finalTok - 1), wins: reqWins, srvDecTps };
          } catch (err) {
            if (!userStoppedBench && err.name !== "AbortError" && !firstBenchErr) firstBenchErr = err;
            if (err.name !== "AbortError") ctrl.abort();
            throw err;
          }
        };

        const outs = await Promise.all(Array.from({ length: conc }, (_, i) => runOne(i)));
        const tEnd = tLastAny > (tFirstAny || tStart) ? tLastAny : performance.now();
        const sumTok = outs.reduce((a, o) => a + o.tok, 0);
        const sumDecTok = outs.reduce((a, o) => a + o.decTok, 0);
        const sumWins = outs.reduce((a, o) => a + o.wins, 0);
        grandTokens += sumTok;
        grandDecTok += sumDecTok;
        grandReqWin += sumWins;

        let aggTps = 0;
        if (conc === 1 && outs[0].srvDecTps > 0) {
          aggTps = outs[0].srvDecTps;
        } else {
          const steadyWindowSec = (tEnd - (tFirstAny || tStart)) / 1000;
          aggTps = (steadyWindowSec > 0.02 && sumDecTok > 0) ? (sumDecTok / steadyWindowSec) : 0;
        }
        repTps.push(aggTps);

        const sorted = [...repTps].sort((a, b) => a - b);
        const best = sorted[sorted.length - 1];
        const med = sorted[Math.floor(sorted.length / 2)];
        benchMetricsState = { med, total: grandTokens };
        $("bResPeak").textContent = `${best.toFixed(2)} tok/s`;
        $("bResStream").textContent = `${(best / conc).toFixed(2)} tok/s`;
        const minTtft = allTtfts.length ? Math.min(...allTtfts) : 0;
        const meanTtft = allTtfts.length ? allTtfts.reduce((a, b) => a + b, 0) / allTtfts.length : 0;
        $("bResTtft").textContent = `${minTtft.toFixed(0)} / ${meanTtft.toFixed(0)} ms`;
        renderBenchStatus();
      }
      const stAfterRes = await apiFetch("/v1/status");
      const stAfter = (stAfterRes.ok || stAfterRes.status === 503) ? await stAfterRes.json().catch(() => ({})) : {};
      // Request-scoped E[tau] from usage.vx.windows (immune to concurrent external requests)
      const etau = grandReqWin > 0 ? (grandDecTok / grandReqWin).toFixed(2) : "--";
      const expectedReqs = conc * reps;
      const dSubmitted = (stAfter.scheduler?.submitted || 0) - (stBefore.scheduler?.submitted || 0);
      const dFinished = (stAfter.scheduler?.finished || 0) - (stBefore.scheduler?.finished || 0);
      const isolatedRun = (dSubmitted === expectedReqs && dFinished === expectedReqs && (stBefore.scheduler?.active || 0) === 0);
      const dEngWin = (stAfter.engine?.windows || 0) - (stBefore.engine?.windows || 0);
      const dRows = (stAfter.engine?.decode_rows || 0) - (stBefore.engine?.decode_rows || 0);
      const rowsPerWin = (isolatedRun && dEngWin > 0) ? (dRows / dEngWin).toFixed(2) : null;
      $("bResTau").textContent = grandReqWin > 0 ? (rowsPerWin ? `${etau} (${rowsPerWin}r)` : `${etau} tok/w`) : "--";
      benchStatusState = { kind:"done", rep: reps, reps, err:"" };
      renderBenchStatus();
      lastBenchReport = `[${BRAND} Studio Bench] model=${modelId} preset=${presetKey} C=${conc} T=${temp} max_tokens=${maxTok} | Peak=${$("bResPeak").textContent} (Median: ${benchMetricsState ? benchMetricsState.med.toFixed(2) : "--"} tok/s) | TTFT=${$("bResTtft").textContent} | E[tau]=${etau} tok/win${rowsPerWin ? " | Rows/Win=" + rowsPerWin : ""}`;
    } catch (e) {
      benchMetricsState = null;
      $("bResPeak").textContent = "-- tok/s";
      $("bResStream").textContent = "-- tok/s";
      $("bResTtft").textContent = "-- ms";
      $("bResTau").textContent = "--";
      if (userStoppedBench && !firstBenchErr) benchStatusState = { kind:"stopped", rep:0, reps, err:"" };
      else benchStatusState = { kind:"error", rep:0, reps, err: (firstBenchErr || e).message };
      renderBenchStatus();
    } finally {
      benchAbort = null;
      $("btnStopBench").style.display = "none";
      $("btnRunBench").disabled = false;
    }
  }
)VXUI",
      R"VXUI(
  function buildLosslessTokenChips(ids, tokenBytes) {
    const strictDec = new TextDecoder("utf-8", { fatal: true });
    const fmtVis = s => s.replace(/\n/g, "↵").replace(/\r/g, "␍").replace(/\t/g, "⇥").replace(/ /g, "·");
    const toHex = arr => arr.map(b => "0x" + Number(b).toString(16).toUpperCase().padStart(2, "0")).join(" ");
    const n = Math.min(ids.length, Array.isArray(tokenBytes) ? tokenBytes.length : 0, 128);
    const chips = [];
    let i = 0;
    while (i < n) {
      const bArr = Array.isArray(tokenBytes[i]) ? tokenBytes[i] : [];
      const u8 = new Uint8Array(bArr);
      let singleStr = null;
      try { singleStr = strictDec.decode(u8); } catch { singleStr = null; }
      if (singleStr !== null) {
        const disp = fmtVis(singleStr) || (bArr.length ? `⟨${toHex(bArr)}⟩` : `#${ids[i]}`);
        chips.push({ id: ids[i], disp, tip: `Token ID: ${ids[i]} (${bArr.length}B)` });
        ++i;
        continue;
      }
      // Reconstruct multi-token UTF-8 character across up to 4 contiguous byte-level BPE tokens without U+FFFD loss
      let spanEnd = -1;
      let spanStr = null;
      let combined = bArr.slice();
      for (let j = i + 1; j < Math.min(n, i + 4); ++j) {
        const nextB = Array.isArray(tokenBytes[j]) ? tokenBytes[j] : [];
        combined = combined.concat(nextB);
        try {
          spanStr = strictDec.decode(new Uint8Array(combined));
          spanEnd = j;
          break;
        } catch {}
      }
      if (spanEnd > i && spanStr !== null) {
        const vis = fmtVis(spanStr);
        for (let k = i; k <= spanEnd; ++k) {
          const kb = Array.isArray(tokenBytes[k]) ? tokenBytes[k] : [];
          const hx = toHex(kb);
          const disp = k === i ? `${vis} ⟨${hx}⟩` : `↳ ⟨${hx}⟩`;
          chips.push({ id: ids[k], disp, tip: `Token ID: ${ids[k]} · UTF-8 "${vis}" (${hx})` });
        }
        i = spanEnd + 1;
      } else {
        const hx = toHex(bArr);
        chips.push({ id: ids[i], disp: hx ? `⟨${hx}⟩` : `#${ids[i]}`, tip: `Token ID: ${ids[i]} (${hx || "0B"})` });
        ++i;
      }
    }
    return chips;
  }

  let tokTimer = null;
  async function updateTokenizer() {
    const mySeq = ++tokSeq;
    const text = $("tokInput").value || "";
    if (!text) {
      lastTokState = null;
      renderTokenizerFromState();
      return;
    }
    try {
      const r = await apiFetch("/tokenize", {
        method:"POST", headers:{ "Content-Type":"application/json" },
        body:JSON.stringify({ content:text, parse_special:true, with_pieces:true })
      });
      if (!r.ok || mySeq !== tokSeq) return;
      const j = await r.json();
      if (mySeq !== tokSeq) return;
      const ids = Array.isArray(j.tokens) ? j.tokens : [];
      const chips = buildLosslessTokenChips(ids, j.token_bytes || []);
      lastTokState = { textLen: text.length, totalIds: ids.length, chips };
      renderTokenizerFromState();
    } catch {}
  }

  function updateSdkSnippet() {
    const origin = window.location.origin;
    const keyHdr = apiKey ? ` \\\n  -H "Authorization: Bearer ${apiKey}"` : "";
    const keyVal = apiKey || "vx-local";
    const kind = $("sdkSelect").value;
    const d = I18N[lang];
    $("sdkLabel").textContent = `${origin} · ${modelId}`;
    if (kind === "curl") {
      $("sdkCode").textContent = `curl -N ${origin}/v1/chat/completions \\\n  -H "Content-Type: application/json"${keyHdr} \\\n  -d '{\n    "model": "${modelId}",\n    "stream": true,\n    "messages": [{"role": "user", "content": "${d.hello_prompt}"}]\n  }'`;
    } else if (kind === "python") {
      $("sdkCode").textContent = `from openai import OpenAI\n\nclient = OpenAI(base_url="${origin}/v1", api_key="${keyVal}")\nstream = client.chat.completions.create(\n    model="${modelId}",\n    messages=[{"role": "user", "content": "Write binary_search in Python."}],\n    stream=True,\n)\nfor chunk in stream:\n    print(chunk.choices[0].delta.content or "", end="", flush=True)`;
    } else if (kind === "claude") {
      $("sdkCode").textContent = `# OpenAI-compatible coding agents (OpenCode / Continue / Cursor / Aider)\nexport OPENAI_BASE_URL="${origin}/v1"\nexport OPENAI_API_KEY="${keyVal}"\nexport OPENAI_MODEL="${modelId}"`;
    } else {
      $("sdkCode").textContent = `curl -N ${origin}/api/chat \\\n  -H "Content-Type: application/json"${keyHdr} \\\n  -d '{\n    "model": "${modelId}",\n    "messages": [{"role": "user", "content": "${d.hello_prompt}"}],\n    "stream": true\n  }'`;
    }
  }

  // Event bindings
  window.addEventListener("storage", e => {
    if (!e || !e.key) return;
    if (e.key === CONV_ORDER_KEY || e.key === CONV_TOMB_KEY || e.key === CONV_REV_KEY || e.key.startsWith(CONV_ITEM_PREFIX)) {
      runWithCrossTabLock(() => {
        const prevActive = activeId;
        const streamingConvId = (activeAbort && activeGenConvId && !deletedConvIds.has(activeGenConvId)) ? activeGenConvId : null;
        loadConvsFromStorageSync(streamingConvId);
        renderSidebar();
        if (!activeAbort || activeId !== prevActive || activeId !== activeGenConvId) renderChat();
      });
    } else if (e.key === "vx_lang" && (e.newValue === "en" || e.newValue === "ko") && e.newValue !== lang) {
      lang = e.newValue;
      applyThemeAndLang();
    } else if (e.key === "vx_theme" && (e.newValue === "dark" || e.newValue === "light") && e.newValue !== theme) {
      theme = e.newValue;
      applyThemeAndLang();
    }
  });

  document.querySelectorAll(".nav-tab").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach(x => x.classList.remove("active"));
      document.querySelectorAll(".pane").forEach(x => x.classList.remove("active"));
      btn.classList.add("active");
      $("pane-" + btn.getAttribute("data-tab")).classList.add("active");
      if (btn.getAttribute("data-tab") === "api") { updateSdkSnippet(); updateTokenizer(); }
      if (btn.getAttribute("data-tab") === "monitor") drawSparkline();
    });
  });

  $("btnDismissNotice").addEventListener("click", () => $("compNotice").classList.remove("show"));
  $("imgModal").addEventListener("click", () => $("imgModal").classList.remove("open"));
  $("btnMobSide").addEventListener("click", () => $("sidebar").classList.toggle("open"));
  $("btnLang").addEventListener("click", () => {
    lang = lang === "ko" ? "en" : "ko";
    localStorage.setItem("vx_lang", lang);
    applyThemeAndLang();
  });
  $("btnTheme").addEventListener("click", () => {
    theme = theme === "dark" ? "light" : "dark";
    localStorage.setItem("vx_theme", theme);
    applyThemeAndLang();
  });
  $("btnNewChat").addEventListener("click", () => {
    if (activeAbort) return;
    const id = makeConvId();
    const fresh = { id, rev: 0, dirty: false, title: I18N[lang].default_chat_title, ts: Date.now(), updatedTs: Date.now(), msgs: [] };
    convs.unshift(fresh);
    activeId = id;
    saveConvRecord(fresh, true);
    renderSidebar(); renderChat(); $("chatInput").focus();
  });
  $("convSearch").addEventListener("input", renderSidebar);
  $("togThink").addEventListener("click", () => { thinkOn = !thinkOn; $("togThink").classList.toggle("on", thinkOn); });
  $("togReuse").addEventListener("click", () => { reuseOn = !reuseOn; $("togReuse").classList.toggle("on", reuseOn); });
  $("togInspector").addEventListener("click", () => {
    if (window.innerWidth <= 960) $("inspectorPane").classList.toggle("mob-open");
    else $("chatLayout").classList.toggle("hide-inspector");
    $("togInspector").classList.toggle("on");
  });
  $("pTemp").addEventListener("input", e => $("vTemp").textContent = Number(e.target.value).toFixed(2));
  $("pTopP").addEventListener("input", e => $("vTopP").textContent = Number(e.target.value).toFixed(2));
  $("pFormat").addEventListener("change", e => $("schemaField").style.display = e.target.value === "json_schema" ? "flex" : "none");
  $("btnResetParams").addEventListener("click", () => {
    $("pTemp").value = 0; $("vTemp").textContent = "0.00";
    $("pTopP").value = 0.95; $("vTopP").textContent = "0.95";
    $("pMaxTok").value = 1024; $("pTopK").value = 0; $("pRepPen").value = 1.00;
    $("pFormat").value = "text"; $("schemaField").style.display = "none";
  });
  $("bPreset").addEventListener("change", () => { benchPresetTouched = true; });
  $("btnSend").addEventListener("click", () => sendMessage(null));
  $("btnAttach").addEventListener("click", () => $("filePicker").click());
  $("filePicker").addEventListener("change", async e => {
    await handleIncomingFiles(e.target.files);
    e.target.value = "";
  });
  $("chatInput").addEventListener("paste", e => {
    const items = Array.from(e.clipboardData?.items || []);
    const mediaFiles = items.filter(it => it.kind === "file").map(it => it.getAsFile()).filter(Boolean);
    if (mediaFiles.length) {
      e.preventDefault();
      handleIncomingFiles(mediaFiles);
    }
  });
  ["dragenter","dragover"].forEach(ev => $("pane-chat").addEventListener(ev, e => {
    e.preventDefault(); $("composerBox").classList.add("drag-over");
  }));
  ["dragleave","drop"].forEach(ev => $("pane-chat").addEventListener(ev, e => {
    e.preventDefault(); $("composerBox").classList.remove("drag-over");
  }));
  $("pane-chat").addEventListener("drop", e => {
    if (e.dataTransfer?.files?.length) handleIncomingFiles(e.dataTransfer.files);
  });
  $("chatInput").addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendMessage(null); }
  });
  $("btnStopGen").addEventListener("click", () => cancelActiveGeneration(false));
  $("btnExportMd").addEventListener("click", () => {
    const conv = ensureConv();
    const md = `# ${conv.title}\n\n` + conv.msgs.filter(m => !m.errorOnly).map(m => `### ${m.role.toUpperCase()}\n\n${m.content}\n`).join("\n---\n\n");
    const a = document.createElement("a");
    const blobUrl = URL.createObjectURL(new Blob([md], { type:"text/markdown;charset=utf-8" }));
    a.href = blobUrl;
    a.download = `${conv.title.replace(/[^a-zA-Z0-9가-힣_-]/g,"_") || "chat"}.md`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
  });
  $("btnSleepToggle").addEventListener("click", async () => {
    await apiFetch(isSleeping ? "/v1/wake" : "/v1/sleep", { method:"POST", headers:{"Content-Type":"application/json"}, body:"{}" });
    pollTelemetry();
  });
  $("btnRunBench").addEventListener("click", runBenchmark);
  $("btnStopBench").addEventListener("click", () => { userStoppedBench = true; if (benchAbort) benchAbort.abort(); });
  $("btnCopyBench").addEventListener("click", () => {
    if (lastBenchReport) {
      navigator.clipboard.writeText(lastBenchReport);
      $("btnCopyBench").textContent = I18N[lang].copied_btn;
      setTimeout(() => { $("btnCopyBench").textContent = I18N[lang].copy_report; }, 1200);
    }
  });
  $("tokInput").addEventListener("input", () => { clearTimeout(tokTimer); tokTimer = setTimeout(updateTokenizer, 220); });
  $("sdkSelect").addEventListener("change", updateSdkSnippet);
  $("btnCopySdk").addEventListener("click", () => {
    navigator.clipboard.writeText($("sdkCode").textContent);
    $("btnCopySdk").textContent = I18N[lang].copied_btn;
    setTimeout(() => { $("btnCopySdk").textContent = I18N[lang].copy_btn; }, 1200);
  });
  $("btnKeyModal").addEventListener("click", () => { $("apiKeyInput").value = apiKey; $("keyModal").classList.add("open"); });
  $("btnKeyClose").addEventListener("click", () => $("keyModal").classList.remove("open"));
  $("btnKeySave").addEventListener("click", () => {
    apiKey = ($("apiKeyInput").value || "").trim();
    if (apiKey) {
      sessionStorage.setItem("vx_api_key", apiKey);
    } else {
      sessionStorage.removeItem("vx_api_key");
      localStorage.removeItem("vx_api_key");
    }
    $("keyModal").classList.remove("open");
    pollTelemetry(); updateSdkSnippet();
  });

  // Init
  applyThemeAndLang();
  pollTelemetry();
  setInterval(pollTelemetry, 150);
})();
</script>
</body>
</html>)VXUI",
  };

  size_t total = 0;
  for (const std::string_view sv : kChunks) total += sv.size();
  std::string out;
  out.reserve(total);
  for (const std::string_view sv : kChunks) out.append(sv);
  return out;
}

}  // namespace

std::string_view webui_html() {
  static const std::string kHtml = build_webui_html();
  return kHtml;
}

}  // namespace vx::serve
