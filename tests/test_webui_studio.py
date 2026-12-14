#!/usr/bin/env python3
"""End-to-end static, i18n, MSVC chunk-size, and multi-tab JS persistence regression suite for VoltaXceed Studio (/ui)."""

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile


JS_HARNESS = r'''
const fs = require("fs");
const js = fs.readFileSync(process.argv[2], "utf8");
const cpp = fs.readFileSync(process.argv[3], "utf8");

function makeSharedWebLocks() {
  const queues = new Map();
  return {
    request(name, optsOrCb, maybeCb) {
      const cb = typeof optsOrCb === "function" ? optsOrCb : maybeCb;
      const prev = queues.get(name) || Promise.resolve();
      const next = prev.then(() => cb());
      queues.set(name, next.catch(() => {}));
      return next;
    }
  };
}

function bootTab(sharedStore, initLang = "en-US", fetchImpl, getQuota = () => Infinity, sharedLocks = null) {
  const els = new Map();
  const makeEl = (id = "", tag = "div", attrs = {}) => {
    const el = {
      id, tag, attrs: { ...attrs },
      textContent: "", _innerHTML: "", value: attrs.value || "",
      disabled: false, open: false,
      scrollTop: 0, scrollHeight: 500, clientHeight: 400,
      width: 680, height: 210, style: {}, listeners: {}, _children: [],
      get innerHTML() { return this._innerHTML; },
      set innerHTML(html) {
        this._innerHTML = String(html ?? "");
        this._children = [];
        if (this._innerHTML.includes('id="btnRegenLast"')) {
          makeEl("btnRegenLast", "button");
        }
        if (id === "convList") {
          const itemRe = /class="conv-item[^"]*"\s+data-cid="([^"]+)"[\s\S]*?data-del="([^"]+)"/g;
          let im;
          while ((im = itemRe.exec(this._innerHTML)) !== null) {
            const cid = im[1], delId = im[2];
            const itemEl = makeEl("", "div", { class: "conv-item", "data-cid": cid });
            itemEl._delId = delId;
            this._children.push(itemEl);
          }
        }
      },
      classList: {
        _s: new Set((attrs.class || "").split(/\s+/).filter(Boolean)),
        add(c) { this._s.add(c); },
        remove(c) { this._s.delete(c); },
        toggle(c, f) { if (f === undefined) { if (this._s.has(c)) this._s.delete(c); else this._s.add(c); } else if (f) this._s.add(c); else this._s.delete(c); },
        contains(c) { return this._s.has(c); }
      },
      getAttribute(k) { return this.attrs[k] ?? null; },
      setAttribute(k, v) { this.attrs[k] = String(v); },
      addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
      click(customTarget) {
        const tgt = customTarget || this;
        (this.listeners.click || []).forEach(fn => fn({ target: tgt, stopPropagation(){}, preventDefault(){} }));
      },
      focus() {},
      querySelector(sel) {
        if (sel === "tbody") return this._tbody || (this._tbody = makeEl(id + "_tbody", "tbody"));
        return null;
      },
      querySelectorAll(sel) {
        if (sel === ".conv-item") return this._children;
        if (sel === ".js-race-fill") return (this._fills || []);
        if (sel === ".js-race-stat") return (this._stats || []);
        return [];
      },
      getContext() {
        return {
          clearRect(){}, beginPath(){}, moveTo(){}, lineTo(){}, stroke(){}, fill(){}, closePath(){},
          fillRect(){}, drawImage(){}, fillText(){}, measureText(s){ return { width: s.length * 7 }; },
          createLinearGradient(){ return { addColorStop(){} }; }
        };
      }
    };
    if (id) els.set(id, el);
    return el;
  };
  const allI18nEls = [];
  const tagRe = /<([a-zA-Z0-9]+)([^>]*)>/g;
  let m;
  while ((m = tagRe.exec(cpp)) !== null) {
    const tag = m[1], attrStr = m[2];
    const getA = name => { const r = new RegExp(name + '="([^"]*)"').exec(attrStr); return r ? r[1] : undefined; };
    const id = getA("id") || "";
    const attrs = {};
    for (const k of ["data-i18n", "data-i18n-ph", "data-i18n-title", "data-tab", "class", "value"]) {
      const v = getA(k);
      if (v !== undefined) attrs[k] = v;
    }
    if (id || attrs["data-i18n"] || attrs["data-i18n-ph"] || attrs["data-i18n-title"] || attrs["data-tab"]) {
      const el = id && els.has(id) ? (Object.assign(els.get(id).attrs, attrs), els.get(id)) : makeEl(id, tag, attrs);
      allI18nEls.push(el);
    }
  }
  const sstore = {};
  const win = {
    location: { origin: "http://127.0.0.1:8080" },
    innerWidth: 1280,
    listeners: {},
    addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
    dispatchStorage(key, newValue = null) {
      (this.listeners.storage || []).forEach(fn => fn({ key, newValue }));
    }
  };
  const doc = {
    documentElement: makeEl("html", "html"),
    getElementById: id => els.get(id) || makeEl(id),
    querySelectorAll: sel => {
      if (sel === "[data-i18n]") return allI18nEls.filter(e => e.attrs["data-i18n"]);
      if (sel === "[data-i18n-ph]") return allI18nEls.filter(e => e.attrs["data-i18n-ph"]);
      if (sel === "[data-i18n-title]") return allI18nEls.filter(e => e.attrs["data-i18n-title"]);
      if (sel === ".nav-tab") return allI18nEls.filter(e => (e.attrs.class || "").includes("nav-tab"));
      if (sel === ".pane") return allI18nEls.filter(e => (e.attrs.class || "").includes("pane"));
      return [];
    }
  };
  const calcUsedBytes = (store) => Object.entries(store).reduce((sum, [k, v]) => sum + Buffer.byteLength(k) + Buffer.byteLength(String(v)), 0);
  const ls = {
    getItem: k => Object.prototype.hasOwnProperty.call(sharedStore, k) ? sharedStore[k] : null,
    setItem: (k, v) => {
      const sv = String(v);
      if (typeof win.beforeWrite === "function") win.beforeWrite(k, sv);
      const next = { ...sharedStore, [k]: sv };
      if (calcUsedBytes(next) > getQuota()) {
        const err = new Error("QuotaExceededError");
        err.name = "QuotaExceededError";
        throw err;
      }
      sharedStore[k] = sv;
    },
    removeItem: k => { delete sharedStore[k]; }
  };
  const ss = { getItem: k => sstore[k] ?? null, setItem: (k, v) => { sstore[k] = String(v); }, removeItem: k => { delete sstore[k]; } };
  const nav = { language: initLang, clipboard: { writeText(){} } };
  if (sharedLocks) nav.locks = sharedLocks;
  let nowVal = 1000;
  const perf = { now: () => nowVal };
  class MockFileReader {
    readAsText(blob) {
      Promise.resolve().then(() => {
        this.result = blob._text || "";
        if (this.onload) this.onload();
      });
    }
  }
  const fn = new Function("window", "document", "localStorage", "sessionStorage", "navigator", "fetch", "performance", "requestAnimationFrame", "setInterval", "FileReader", js);
  fn(win, doc, ls, ss, nav, fetchImpl, perf, cb => cb(), () => 1, MockFileReader);
  return { els, allI18nEls, win, doc, calcUsedBytes: () => calcUsedBytes(sharedStore) };
}

function makeSseResponse(lines, delayMs = 0, signal = null) {
  const enc = new TextEncoder();
  let idx = 0;
  return {
    ok: true, status: 200,
    headers: { get: (h) => h === "X-VX-Request" ? "42" : null },
    body: {
      getReader: () => ({
        read: async () => {
          if (signal && signal.aborted) {
            const ae = new Error("Aborted");
            ae.name = "AbortError";
            throw ae;
          }
          if (delayMs > 0) {
            await new Promise((res, rej) => {
              const t = setTimeout(res, delayMs);
              if (signal) {
                signal.addEventListener("abort", () => {
                  clearTimeout(t);
                  const ae = new Error("Aborted");
                  ae.name = "AbortError";
                  rej(ae);
                }, { once: true });
              }
            });
          }
          if (idx >= lines.length) return { value: undefined, done: true };
          const chunk = enc.encode(lines[idx++]);
          return { value: chunk, done: false };
        }
      })
    }
  };
}

const okSse = (txt, tok = 21, tps = 1001.2) => [
  `data: {"choices":[{"delta":{"content":${JSON.stringify(txt)}}}]}\n\n`,
  `data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n`,
  `data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":${tok},"prompt_tokens_details":{"cached_tokens":60},"vx":{"ttft_ms":12,"prefill_tokens":40,"prefill_ms":5,"prefill_tok_s":8000,"windows":2,"decode_tok_s":${tps}}}}\n\n`,
  `data: [DONE]\n\n`
];

(async () => {
  let lastChatBody = null;
  let cancelCalled = 0;
  let statusMode = "ok";
  let chatHttpErr = 0;
  let sseDelayMs = 0;
  let onBeforeStreamHook = null;
  let sseLines = okSse("Hello world");
  let sseByPrompt = null;

  const fetchMock = async (url, opts = {}) => {
    if (url === "/v1/cancel") {
      ++cancelCalled;
      return { ok: true, status: 200, json: async () => ({ cancelled: true }) };
    }
    if (url === "/v1/status") {
      if (statusMode === "fault") {
        return { ok: false, status: 503, json: async () => ({ faulted: true, fault_error: "CUDA ECC fault", backend: { name: "gpu", slots: 8, replicas: 2, faulted: true }, scheduler: {}, engine: {} }) };
      }
      if (statusMode === "sleep") {
        return { ok: true, status: 200, json: async () => ({ faulted: false, backend: { name: "gpu", slots: 4, replicas: 1, vision: false, lossy: [] }, scheduler: { windows: 22, decode_rows: 22, decode_tokens: 253, accepted_tokens: 254, decode_ms: 252.7 }, engine: { windows: 22, decode_rows: 295, decode_ms: 252.7, misses: 0 }, requests: { sleeping: true, requests: [] }, engine_detail: { sleeping: true } }) };
      }
      if (statusMode === "batched_c4") {
        return { ok: true, status: 200, json: async () => ({ faulted: false, backend: { name: "gpu", slots: 4, replicas: 1, drafter: true, vision: false, lossy: [] }, scheduler: { submitted: 4, finished: 4, active: 0, windows: 10, decode_rows: 40, decode_tokens: 160, accepted_tokens: 164, decode_ms: 160.0 }, engine: { windows: 10, decode_rows: 480, decode_ms: 160.0, misses: 0 }, requests: { sleeping: false, requests: [] }, engine_detail: { sleeping: false } }) };
      }
      return { ok: true, status: 200, json: async () => ({ faulted: false, backend: { name: "gpu", slots: 4, replicas: 2, vision: false, offloading: false, expert_residency: 1.0, lossy: [] }, scheduler: { submitted: 1, finished: 1, active: 1, windows: 22, decode_rows: 22, decode_tokens: 253, accepted_tokens: 254, decode_ms: 252.7, prefill_tokens: 4096 }, engine: { windows: 22, decode_rows: 295, decode_ms: 505.4, prefill_tokens: 4096, prefill_ms: 512.0, misses: 0 }, requests: { sleeping: false, requests: [] }, engine_detail: { sleeping: false } }) };
    }
    if (url === "/api/ps") {
      if (statusMode === "sleep") return { ok: true, status: 200, json: async () => ({ models: [] }) };
      return { ok: true, status: 200, json: async () => ({ models: [{ name: "qwen4-35b", size: 21e9, size_vram: 21e9, context_length: 32768 }] }) };
    }
    if (url === "/v1/chat/completions") {
      lastChatBody = JSON.parse(opts.body);
      if (onBeforeStreamHook) onBeforeStreamHook();
      if (chatHttpErr > 0) {
        return { ok: false, status: chatHttpErr, headers: { get: () => "99" }, text: async () => "server overloaded" };
      }
      let chosenLines = sseLines;
      if (sseByPrompt) {
        const lastMsg = String(lastChatBody.messages?.at(-1)?.content || "");
        for (const [k, v] of Object.entries(sseByPrompt)) {
          if (lastMsg.includes(k)) { chosenLines = v; break; }
        }
      }
      return makeSseResponse(chosenLines, sseDelayMs, opts.signal);
    }
    if (url === "/tokenize") {
      return { ok: true, status: 200, json: async () => ({ tokens: [101, 102, 103], token_bytes: [[0xED], [0x95], [0x9C]] }) };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  };

  // 1. Multi-tab non-overwrite & telemetry & UTF-8 tokenizer & KO->EN dynamic localization
  const shared = {};
  const tabA = bootTab(shared, "en-US", fetchMock);
  const tabB = bootTab(shared, "en-US", fetchMock);
  await new Promise(r => setTimeout(r, 20));
  tabA.els.get("chatInput").value = "Tab A important message";
  tabA.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 30));
  if (lastChatBody.top_k !== 0) throw new Error("Expected explicit top_k=0");
  if (!tabA.els.get("chatScroll").innerHTML.includes("1001.2 tok/s")) throw new Error("Missing authoritative decode tok/s");

  tabB.els.get("btnNewChat").click();
  tabB.els.get("chatInput").value = "Tab B second conversation";
  tabB.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 30));

  const tabC = bootTab(shared, "en-US", fetchMock);
  await new Promise(r => setTimeout(r, 20));
  if (!tabC.els.get("convList").innerHTML.includes("Tab A important message") ||
      !tabC.els.get("convList").innerHTML.includes("Tab B second conversation")) {
    throw new Error("Multi-tab persistence lost a conversation");
  }

  // 2. [R3-P0-1] Preserving previously saved file attachment bodies when subsequent turn hits storage quota
  const p01Store = {};
  let p01Quota = 100000;
  const tabP01 = bootTab(p01Store, "en-US", fetchMock, () => p01Quota);
  await new Promise(r => setTimeout(r, 20));
  const savedBody = "SAVED_CONFIG_BODY_" + "X".repeat(5000);
  tabP01.els.get("filePicker").files = [{ name: "config.yaml", type: "text/yaml", size: savedBody.length, slice: () => ({ _text: savedBody }) }];
  for (const fn of (tabP01.els.get("filePicker").listeners.change || [])) await fn({ target: tabP01.els.get("filePicker") });
  sseLines = okSse("Config stored");
  tabP01.els.get("chatInput").value = "Turn 1 with saved attachment";
  tabP01.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));

  // Now tighten quota so Turn 2's new 40 KB attachment overflows, while Turn 1's 5 KB attachment + Turn 2 text fits!
  p01Quota = tabP01.calcUsedBytes() + 4096;
  const hugeBody = "NEW_HUGE_BODY_" + "Y".repeat(40000);
  tabP01.els.get("filePicker").files = [{ name: "huge.py", type: "text/x-python", size: hugeBody.length, slice: () => ({ _text: hugeBody }) }];
  for (const fn of (tabP01.els.get("filePicker").listeners.change || [])) await fn({ target: tabP01.els.get("filePicker") });
  sseLines = okSse("Turn 2 reply");
  tabP01.els.get("chatInput").value = "Turn 2 under tight quota";
  tabP01.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));

  // Reload in a brand-new tab and confirm Turn 1's 5,000-char config.yaml body survived intact AND is sent in Turn 3 prompt!
  const tabP01Reload = bootTab(p01Store, "en-US", fetchMock, () => 100000);
  await new Promise(r => setTimeout(r, 20));
  if (!tabP01Reload.els.get("chatScroll").innerHTML.includes("SAVED_CONFIG_BODY_XXXX")) {
    throw new Error("R3-P0-1 failed: previously saved file attachment body was stripped on quota fallback!");
  }
  sseLines = okSse("Turn 3 reply");
  tabP01Reload.els.get("chatInput").value = "Turn 3 follow-up after reload";
  tabP01Reload.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));
  if (!JSON.stringify(lastChatBody.messages).includes("SAVED_CONFIG_BODY_XXXX")) {
    throw new Error("R3-P0-1 failed: previously saved attachment body missing from Turn 3 prompt!");
  }

  // 3. [R3-P0-2] Failed save under quota must NOT advance committed rev or overwrite sibling tab's newer turns!
  const p02Store = {};
  let p02Quota = 100000;
  sseLines = okSse("Initial shared answer");
  const tab1 = bootTab(p02Store, "en-US", fetchMock, () => p02Quota);
  await new Promise(r => setTimeout(r, 20));
  tab1.els.get("chatInput").value = "Initial shared question";
  tab1.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));
  const sharedOrder0 = JSON.parse(p02Store["vx_conv_order_v2"]);
  const sharedCid = sharedOrder0[0];

  const tab2 = bootTab(p02Store, "en-US", fetchMock, () => p02Quota);
  await new Promise(r => setTimeout(r, 20));

  // Lock quota in Tab 1 so both pre-send and post-send saves fail!
  p02Quota = 10;
  sseLines = okSse("Tab 1 unsaved quota answer");
  tab1.els.get("chatInput").value = "Tab 1 unsaved quota question";
  tab1.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));

  // Free quota; Tab 2 sends and commits rev+2 ("TAB2_COMMITTED_ANSWER")
  p02Quota = 100000;
  sseLines = okSse("TAB2_COMMITTED_ANSWER");
  tab2.els.get("chatInput").value = "TAB2_COMMITTED_QUESTION";
  tab2.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));

  // Without even dispatching storage event first, Tab 1 sends again — MUST fork and NEVER overwrite TAB2_COMMITTED_ANSWER!
  sseLines = okSse("Tab 1 forked answer");
  tab1.els.get("chatInput").value = "Tab 1 follow-up after quota recovery";
  tab1.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));

  const originalRecord = JSON.parse(p02Store["vx_conv_item_" + sharedCid]);
  if (!JSON.stringify(originalRecord).includes("TAB2_COMMITTED_ANSWER")) {
    throw new Error("R3-P0-2 failed: Tab 1's failed-save rev overwrote Tab 2's committed conversation!");
  }
  const finalOrder = JSON.parse(p02Store["vx_conv_order_v2"]);
  if (finalOrder.length < 2) {
    throw new Error("R3-P0-2 failed: expected forked conversation alongside Tab 2's conversation!");
  }

  // Also verify memory-only (rev=0) conversation created under full quota survives storage events from another tab
  p02Quota = 10;
  tab1.els.get("btnNewChat").click();
  sseLines = okSse("Memory-only reply");
  tab1.els.get("chatInput").value = "MEMORY_ONLY_CHAT_TITLE";
  tab1.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));
  tab1.win.dispatchStorage("vx_conv_order_v2", p02Store["vx_conv_order_v2"]);
  if (!tab1.els.get("convList").innerHTML.includes("MEMORY_ONLY_CHAT_TITLE")) {
    throw new Error("R3-P0-2b failed: memory-only chat was lost during storage sync!");
  }
  p02Quota = 100000;

  // 4. [R3-P1-3] Cross-tab deletion of an actively streaming conversation cancels stream, updates view, and never resurrects!
  const p13Store = {};
  sseLines = okSse("Conversation Y answer");
  const tabDelA = bootTab(p13Store, "en-US", fetchMock);
  await new Promise(r => setTimeout(r, 20));
  tabDelA.els.get("chatInput").value = "KEEP_CONV_Y";
  tabDelA.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));

  tabDelA.els.get("btnNewChat").click();
  sseLines = okSse("Streaming X answer");
  sseDelayMs = 40;
  cancelCalled = 0;
  tabDelA.els.get("chatInput").value = "DELETE_ACTIVE_X";
  tabDelA.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 15)); // X is streaming in Tab A!

  // Tab B deletes X and fires storage event on Tab A
  const tabDelB = bootTab(p13Store, "en-US", fetchMock);
  await new Promise(r => setTimeout(r, 10));
  const bItems = tabDelB.els.get("convList").querySelectorAll(".conv-item");
  const xItemInB = bItems[0];
  xItemInB.click({ getAttribute: k => k === "data-del" ? xItemInB._delId : null });
  tabDelA.win.dispatchStorage("vx_conv_order_v2", p13Store["vx_conv_order_v2"]);

  if (cancelCalled === 0) throw new Error("R3-P1-3a failed: cross-tab delete did not cancel active generation in Tab A!");
  if (tabDelA.els.get("chatScroll").innerHTML.includes("DELETE_ACTIVE_X") ||
      !tabDelA.els.get("chatScroll").innerHTML.includes("KEEP_CONV_Y")) {
    throw new Error("R3-P1-3b failed: Tab A view did not immediately switch to surviving conversation Y!");
  }
  await new Promise(r => setTimeout(r, 140));
  sseDelayMs = 0;
  if (JSON.stringify(p13Store).includes("DELETE_ACTIVE_X")) {
    throw new Error("R3-P1-3c failed: cross-tab deleted conversation X was resurrected on stream finish!");
  }
  // Also test race where storage event arrives AFTER generation finishes (deleted from p13Store mid-flight without storage event)
  tabDelA.els.get("btnNewChat").click();
  const raceOrder = JSON.parse(p13Store["vx_conv_order_v2"]);
  const raceCid = raceOrder[0];
  onBeforeStreamHook = () => {
    delete p13Store["vx_conv_item_" + raceCid];
    p13Store["vx_conv_order_v2"] = JSON.stringify(raceOrder.filter(x => x !== raceCid));
  };
  sseLines = okSse("Raced answer");
  tabDelA.els.get("chatInput").value = "RACED_DELETED_Z";
  tabDelA.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 40));
  onBeforeStreamHook = null;
  if (JSON.stringify(p13Store).includes("RACED_DELETED_Z")) {
    throw new Error("R3-P1-3d failed: conversation deleted in storage before finally was resurrected!");
  }

  // 5. [R3-P1-4] Incomplete / pending turn across mid-stream reload OR post-stream quota failure excluded from next prompt!
  const p14Store = {};
  let p14Quota = 100000;
  const tabP14 = bootTab(p14Store, "en-US", fetchMock, () => p14Quota);
  await new Promise(r => setTimeout(r, 20));
  sseLines = okSse("Turn 1 complete");
  tabP14.els.get("chatInput").value = "Turn 1 complete question";
  tabP14.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));

  // Simulate initial save succeeding (pending:true written) and final save failing due to quota
  onBeforeStreamHook = () => { p14Quota = 10; };
  sseLines = okSse("Huge unsaved completion");
  tabP14.els.get("chatInput").value = "Turn 2 interrupted save question";
  tabP14.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));
  onBeforeStreamHook = null;
  p14Quota = 100000;

  // Reload from p14Store: Turn 2 had pending:true in storage => must load as incomplete/failed and be excluded from Turn 3 prompt!
  const tabP14Reload = bootTab(p14Store, "en-US", fetchMock, () => p14Quota);
  await new Promise(r => setTimeout(r, 20));
  if (!tabP14Reload.els.get("chatScroll").innerHTML.includes("err-box")) {
    throw new Error("R3-P1-4a failed: reloaded pending turn did not render incomplete error box!");
  }
  sseLines = okSse("Turn 3 clean");
  tabP14Reload.els.get("chatInput").value = "Turn 3 after reload";
  tabP14Reload.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));
  const p14Msgs = JSON.stringify(lastChatBody.messages);
  if (p14Msgs.includes("Turn 2 interrupted save question") || lastChatBody.messages.some(m => m.role === "assistant" && m.content === "")) {
    throw new Error("R3-P1-4b failed: incomplete reloaded turn leaked into subsequent messages: " + p14Msgs);
  }

  // 6. [R2/R3] Regenerate rollback + malformed SSE JSON + missing chat usage + non-integer benchmark usage + C=4 E[tau]
  const tabExtra = bootTab({}, "en-US", fetchMock);
  await new Promise(r => setTimeout(r, 20));
  sseLines = okSse("GOLDEN_ANSWER");
  tabExtra.els.get("chatInput").value = "Prompt";
  tabExtra.els.get("btnSend").click();
  await new Promise(r => setTimeout(r, 35));

  // Regenerate with malformed SSE JSON => must fail and roll back to GOLDEN_ANSWER!
  sseLines = ['data: {corrupted_json\n\n', 'data: [DONE]\n\n'];
  tabExtra.els.get("btnRegenLast").click();
  await new Promise(r => setTimeout(r, 35));
  if (!tabExtra.els.get("chatScroll").innerHTML.includes("GOLDEN_ANSWER")) {
    throw new Error("Regenerate rollback on malformed SSE JSON failed!");
  }

  // Regenerate with missing chat usage => must fail and roll back to GOLDEN_ANSWER!
  sseLines = [
    'data: {"choices":[{"delta":{"content":"no usage"}}]}\n\n',
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
    'data: [DONE]\n\n'
  ];
  tabExtra.els.get("btnRegenLast").click();
  await new Promise(r => setTimeout(r, 35));
  if (!tabExtra.els.get("chatScroll").innerHTML.includes("GOLDEN_ANSWER")) {
    throw new Error("Regenerate rollback on missing usage failed!");
  }

  // Benchmark rejects non-integer string completion_tokens ("3")
  tabExtra.els.get("bReps").value = "1";
  sseLines = [
    'data: {"choices":[{"delta":{"content":"tok"}}]}\n\n',
    'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n',
    'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":"3"}}\n\n',
    'data: [DONE]\n\n'
  ];
  tabExtra.els.get("btnRunBench").click();
  await new Promise(r => setTimeout(r, 40));
  if (!tabExtra.els.get("bResStatus").textContent.startsWith("Error:")) {
    throw new Error("Benchmark accepted non-integer string completion_tokens!");
  }

  statusMode = "batched_c4";
  const tabBatch = bootTab({}, "en-US", fetchMock);
  await new Promise(r => setTimeout(r, 20));
  if (tabBatch.els.get("mSpecTau").textContent !== "4.00 tok/win") {
    throw new Error("Expected 4.00 tok/win for C=4 batched decode");
  }
  statusMode = "ok";

  // 7. [R4-P0-1] Interleaved concurrent multi-tab save/delete/new-chat (both lockless beforeWrite & Web Locks API!)
  // (7a) Tab B deletes X right inside Tab A's final save beforeWrite => X MUST NOT resurrect!
  {
    const data = {};
    const a = bootTab(data, "en-US", fetchMock);
    await new Promise(r => setTimeout(r, 20));
    sseLines = okSse("Y_REPLY");
    a.els.get("chatInput").value = "KEEP_Y";
    a.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));
    a.els.get("btnNewChat").click();
    sseLines = okSse("X_REPLY");
    a.els.get("chatInput").value = "DELETE_X";
    a.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));
    const b = bootTab(data, "en-US", fetchMock);
    await new Promise(r => setTimeout(r, 15));
    const cid = JSON.parse(data["vx_conv_order_v2"])[0];
    let interleaved = false;
    a.win.beforeWrite = (key, val) => {
      if (key !== "vx_conv_item_" + cid || interleaved || JSON.parse(val).msgs.at(-1).pending) return;
      interleaved = true;
      const item = b.els.get("convList").querySelectorAll(".conv-item").find(it => it._delId === cid);
      item.click({ getAttribute: k => k === "data-del" ? cid : null });
    };
    sseLines = okSse("A_FINAL_ANSWER");
    a.els.get("chatInput").value = "A_NEXT_Q";
    a.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 40));
    a.win.beforeWrite = null;
    if (JSON.parse(data["vx_conv_order_v2"]).includes(cid) || data["vx_conv_item_" + cid]) {
      throw new Error("R4-P0-1a failed: interleaved cross-tab delete resurrected deleted conversation!");
    }
  }

  // (7b) Tab B creates a new chat right inside Tab A's final save beforeWrite => B's new chat MUST remain in order list!
  {
    const data = {};
    const a = bootTab(data, "en-US", fetchMock);
    await new Promise(r => setTimeout(r, 20));
    sseLines = okSse("SAVED_SEED");
    a.els.get("chatInput").value = "SEED";
    a.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));
    const b = bootTab(data, "en-US", fetchMock);
    await new Promise(r => setTimeout(r, 15));
    const cid = JSON.parse(data["vx_conv_order_v2"])[0];
    let interleaved = false;
    a.win.beforeWrite = (k, v) => {
      if (k !== "vx_conv_item_" + cid || interleaved || JSON.parse(v).msgs.at(-1).pending) return;
      interleaved = true;
      b.els.get("btnNewChat").click();
      sseLines = okSse("B_NEW_CHAT_ANSWER");
      b.els.get("chatInput").value = "B_NEW_CONVERSATION";
      b.els.get("btnSend").click();
    };
    sseLines = okSse("A_STREAMED_ANSWER");
    a.els.get("chatInput").value = "A_NEW_QUESTION";
    a.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 50));
    a.win.beforeWrite = null;
    const r = bootTab(data, "en-US", fetchMock);
    await new Promise(res => setTimeout(res, 20));
    if (!r.els.get("convList").innerHTML.includes("B_NEW_CONVERSATION") || JSON.parse(data["vx_conv_order_v2"]).length < 2) {
      throw new Error("R4-P0-1b failed: interleaved new chat from Tab B was dropped from order list!");
    }
  }

  // (7c) Tab B submits to the SAME conversation right inside Tab A's final save beforeWrite => BOTH answers survive via fork!
  {
    const data = {};
    const a = bootTab(data, "en-US", fetchMock);
    await new Promise(r => setTimeout(r, 20));
    sseLines = okSse("SEED_ANS");
    a.els.get("chatInput").value = "SEED_Q";
    a.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));
    const b = bootTab(data, "en-US", fetchMock);
    await new Promise(r => setTimeout(r, 15));
    const cid = JSON.parse(data["vx_conv_order_v2"])[0];
    let interleaved = false;
    a.win.beforeWrite = (k, v) => {
      if (k !== "vx_conv_item_" + cid || interleaved || JSON.parse(v).msgs.at(-1).pending) return;
      interleaved = true;
      b.win.dispatchStorage("vx_conv_order_v2", data["vx_conv_order_v2"]);
      sseLines = okSse("B_CONCURRENT_ANSWER");
      b.els.get("chatInput").value = "B_CONCURRENT_QUESTION";
      b.els.get("btnSend").click();
    };
    sseLines = okSse("A_COMPLETED_ANSWER");
    a.els.get("chatInput").value = "A_CONCURRENT_QUESTION";
    a.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 60));
    a.win.beforeWrite = null;
    const dumpAll = JSON.stringify(data);
    if (!dumpAll.includes("A_COMPLETED_ANSWER") || !dumpAll.includes("B_CONCURRENT_ANSWER") || JSON.parse(data["vx_conv_order_v2"]).length < 2) {
      throw new Error("R4-P0-1c failed: concurrent save to same conversation lost a completed answer! Dump=" + dumpAll);
    }
  }

  // (7d) Web Locks API (navigator.locks) cross-tab serialization check
  {
    const data = {};
    const locks = makeSharedWebLocks();
    const a = bootTab(data, "en-US", fetchMock, () => Infinity, locks);
    const b = bootTab(data, "en-US", fetchMock, () => Infinity, locks);
    await new Promise(r => setTimeout(r, 25));
    sseByPrompt = { LOCK_A_Q: okSse("LOCK_A_ANS"), LOCK_B_Q: okSse("LOCK_B_ANS") };
    a.els.get("chatInput").value = "LOCK_A_Q";
    a.els.get("btnSend").click();
    b.els.get("btnNewChat").click();
    b.els.get("chatInput").value = "LOCK_B_Q";
    b.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 60));
    sseByPrompt = null;
    const dumpLocks = JSON.stringify(data);
    if (!dumpLocks.includes("LOCK_A_ANS") || !dumpLocks.includes("LOCK_B_ANS")) {
      throw new Error("R4-P0-1d failed: Web Locks concurrent multi-tab writes lost data!");
    }
  }

  // 8. [R4-P1-2] Slimmed quota save keeps memory-only file body alive across cross-tab sync (forks instead of overwriting)!
  {
    const s = {};
    const tA = bootTab(s, "en-US", fetchMock, () => 4500);
    await new Promise(r => setTimeout(r, 20));
    const memBody = "MEMORY_ONLY_BODY_" + "X".repeat(9000);
    tA.els.get("filePicker").files = [{ name: "data.txt", type: "text/plain", size: memBody.length, slice: () => ({ _text: memBody }) }];
    for (const fn of (tA.els.get("filePicker").listeners.change || [])) await fn({ target: tA.els.get("filePicker") });
    sseLines = okSse("Summarized file");
    tA.els.get("chatInput").value = "Summarize attached file";
    tA.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));

    const tB = bootTab(s, "en-US", fetchMock, () => 4500);
    await new Promise(r => setTimeout(r, 15));
    sseLines = okSse("Tab B reply");
    tB.els.get("chatInput").value = "Tab B extra turn";
    tB.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));

    tA.win.dispatchStorage("vx_conv_order_v2", s["vx_conv_order_v2"]);
    await new Promise(r => setTimeout(r, 15));
    if (!tA.els.get("chatScroll").innerHTML.includes("MEMORY_ONLY_BODY_XXXX")) {
      throw new Error("R4-P1-2a failed: memory-only file body disappeared from Tab A view on cross-tab sync!");
    }
    sseLines = okSse("Tab A follow-up reply");
    tA.els.get("chatInput").value = "Tab A follow-up using file";
    tA.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));
    if (!JSON.stringify(lastChatBody.messages).includes("MEMORY_ONLY_BODY_XXXX")) {
      throw new Error("R4-P1-2b failed: memory-only file body lost from Tab A follow-up prompt after cross-tab sync!");
    }
  }

  // 9. [R4-P1-3] Unreplayable file-only turn after reload excludes BOTH user & paired assistant (strict role alternation)!
  {
    const data = {};
    const a = bootTab(data, "en-US", fetchMock, () => 7000);
    await new Promise(r => setTimeout(r, 20));
    sseLines = okSse("SEED_OK");
    a.els.get("chatInput").value = "SEED_PROMPT";
    a.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));

    const bigFile = "FILE_ONLY_" + "Z".repeat(12000);
    a.els.get("filePicker").files = [{ name: "only.txt", type: "text/plain", size: bigFile.length, slice: () => ({ _text: bigFile }) }];
    for (const fn of (a.els.get("filePicker").listeners.change || [])) await fn({ target: a.els.get("filePicker") });
    sseLines = okSse("ORPHAN_CANDIDATE_ANSWER");
    a.els.get("chatInput").value = "";
    a.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));

    const reloaded = bootTab(data, "en-US", fetchMock, () => 7000);
    await new Promise(r => setTimeout(r, 20));
    sseLines = okSse("POST_RELOAD_ANSWER");
    reloaded.els.get("chatInput").value = "QUESTION_AFTER_RELOAD";
    reloaded.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));

    const roles = lastChatBody.messages.map(m => m.role).join("->");
    if (roles !== "user->assistant->user" || JSON.stringify(lastChatBody.messages).includes("ORPHAN_CANDIDATE_ANSWER")) {
      throw new Error("R4-P1-3 failed: orphaned assistant included without user attachment! Roles=" + roles);
    }
  }

  // 10. [R4-P1-4] Stopping generation after partial reasoning OR partial content marks turn incomplete & excludes after reload!
  for (const useReasoning of [true, false]) {
    const s = {};
    const t = bootTab(s, "en-US", fetchMock);
    await new Promise(r => setTimeout(r, 20));
    sseLines = okSse("GOOD_A");
    t.els.get("chatInput").value = "GOOD_Q";
    t.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));

    const firstDelta = useReasoning
      ? 'data: {"choices":[{"delta":{"reasoning_content":"PARTIAL_STOPPED_TOK"}}]}\n\n'
      : 'data: {"choices":[{"delta":{"content":"PARTIAL_STOPPED_TOK"}}]}\n\n';
    sseLines = [firstDelta, ...okSse("NEVER_REACHED").slice(1)];
    sseDelayMs = 45;
    t.els.get("chatInput").value = "STOPPED_Q";
    t.els.get("btnSend").click();
    for (let i = 0; i < 25 && !t.els.get("chatScroll").innerHTML.includes("PARTIAL_STOPPED_TOK"); ++i) {
      await new Promise(r => setTimeout(r, 10));
    }
    t.els.get("btnStopGen").click();
    await new Promise(r => setTimeout(r, 60));
    sseDelayMs = 0;

    const tReload = bootTab(s, "en-US", fetchMock);
    await new Promise(r => setTimeout(r, 20));
    sseLines = okSse("FOLLOWUP_A");
    tReload.els.get("chatInput").value = "FOLLOWUP_Q";
    tReload.els.get("btnSend").click();
    await new Promise(r => setTimeout(r, 35));
    const sent = JSON.stringify(lastChatBody.messages);
    if (sent.includes("STOPPED_Q") || sent.includes("PARTIAL_STOPPED_TOK") || lastChatBody.messages.some(m => m.content === "")) {
      throw new Error(`R4-P1-4 (reasoning=${useReasoning}) failed: user-stopped partial turn leaked into next prompt: ${sent}`);
    }
  }

  // 11. [R4-P2-1] Legacy vx_convs_v1 migration preserves pre-existing v1 chats without mistaking them for deleted rev=1 items
  {
    const legacyStore = {
      vx_convs_v1: JSON.stringify([{
        id: "c_legacy_v1", ts: 1734776150, title: "Legacy V1 Chat",
        msgs: [{ role: "user", content: "Legacy V1 question" }, { role: "assistant", content: "LEGACY_V1_ANSWER" }]
      }])
    };
    const migTab = bootTab(legacyStore, "en-US", fetchMock);
    await new Promise(r => setTimeout(r, 20));
    if (!migTab.els.get("chatScroll").innerHTML.includes("LEGACY_V1_ANSWER") ||
        !JSON.parse(legacyStore["vx_conv_order_v2"] || "[]").includes("c_legacy_v1")) {
      throw new Error("R4-P2-1 failed: legacy vx_convs_v1 chat was not migrated cleanly!");
    }
  }

  console.log("vx-webui-studio: ALL JS MULTI-TAB, QUOTA, REGEN, RELOAD & SSE CHECKS PASSED!");
})().catch(e => { console.error(e); process.exit(1); });
'''


def find_node_binary() -> str | None:
    found = shutil.which("node")
    if found:
        return found
    if os.name == "nt":
        candidates = []
        for env_key in ("APPDATA", "LOCALAPPDATA", "ProgramFiles"):
            base = os.environ.get(env_key)
            if not base:
                continue
            candidates.extend(glob.glob(os.path.join(base, "fnm", "node-versions", "*", "installation", "node.exe")))
            candidates.extend(glob.glob(os.path.join(base, "nvm", "*", "node.exe")))
            candidates.append(os.path.join(base, "nodejs", "node.exe"))
        for c in sorted(candidates, reverse=True):
            if os.path.isfile(c):
                return c
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--webui-cpp", required=True)
    args = ap.parse_args()

    with open(args.webui_cpp, "r", encoding="utf-8") as f:
        src = f.read()

    # 1. Forbidden strings check (dynamically constructed so this test file stays 100% clean)
    forbidden = [
        ("Tensor" + "Fold").lower(),
        "\ud150\uc11c\ud3f4\ub4dc",
        "/mnt/" + "memory-20tb",
    ]
    low_src = src.lower()
    for bad in forbidden:
        if bad in low_src:
            raise AssertionError(f"Forbidden literal found in webui.cpp: {bad}")

    # 2. MSVC C2026 raw string chunk size check (< 16,380 UTF-8 bytes)
    chunks = re.findall(r'R"VXUI\(([\s\S]*?)\)VXUI"', src)
    assert len(chunks) >= 8, f"Expected chunked raw string literals, found {len(chunks)}"
    max_bytes = max(len(c.encode("utf-8")) for c in chunks)
    assert max_bytes <= 15500, f"Raw string chunk {max_bytes} B exceeds safe 15,500 B budget (MSVC limit 16,380 B)"

    # 3. Reconstruct HTML & JS and audit 100% EN/KO i18n coverage + 0 Hangul in EN
    m_fn = re.search(r"std::string build_webui_html\(\) \{([\s\S]*?)size_t total = 0;", src)
    assert m_fn, "Could not locate build_webui_html()"
    tokens = re.findall(r'R"VXUI\(([\s\S]*?)\)VXUI"|(CX_BRAND_NAME|VX_VERSION_STR)', m_fn.group(1))
    html = "".join(
        ("VoltaXceed" if sym == "CX_BRAND_NAME" else ("0.5.0" if sym == "VX_VERSION_STR" else raw))
        for raw, sym in tokens
    )
    hangul_re = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]")

    html_no_script = re.sub(r"<script>[\s\S]*?</script>", "", html)
    assert not hangul_re.search(html_no_script), "Found Hangul inside static HTML!"

    js = re.search(r"<script>([\s\S]*?)</script>", html).group(1)
    m_en = re.search(r"en:\s*\{([\s\S]*?)\n    \},\s*\n    ko:\s*\{([\s\S]*?)\n    \}\s*\n  \};", js)
    assert m_en, "Could not parse I18N.en / I18N.ko blocks"
    strip_strs = lambda s: re.sub(r'"(?:\\.|[^"\\])*"', '""', s)
    en_keys = set(re.findall(r"\b([a-zA-Z0-9_]+)\s*:", strip_strs(m_en.group(1))))
    ko_keys = set(re.findall(r"\b([a-zA-Z0-9_]+)\s*:", strip_strs(m_en.group(2))))
    assert en_keys == ko_keys, f"I18N key mismatch: en-ko={en_keys - ko_keys}, ko-en={ko_keys - en_keys}"
    assert not hangul_re.search(m_en.group(1)), "Found Hangul inside I18N.en!"

    dom_keys = set(re.findall(r'data-i18n(?:-ph|-title)?="([^"]+)"', html_no_script))
    missing_dom = dom_keys - en_keys
    assert not missing_dom, f"DOM data-i18n keys missing from I18N dictionary: {missing_dom}"

    js_scrubbed = js.replace(m_en.group(2), "")
    m_st_ko = re.search(r"ko:\s*\[([\s\S]*?)\]\s*\n  \};", js_scrubbed)
    if m_st_ko:
        js_scrubbed = js_scrubbed.replace(m_st_ko.group(1), "")
    js_scrubbed = re.sub(r"ko_(?:code|struct|prose|json_guided):\s*\{[^\n]*\}", "", js_scrubbed)
    js_scrubbed = js_scrubbed.replace("가-힣", "")
    assert not hangul_re.search(js_scrubbed), "Found Hangul in executable JS outside ko dictionaries!"

    # 4. Run Node.js multi-tab persistence, quota, regenerate, reload, and SSE runtime suite when Node is available
    node_bin = find_node_binary()
    if node_bin:
        with tempfile.TemporaryDirectory() as td:
            js_file = os.path.join(td, "extracted_webui.js")
            harness_file = os.path.join(td, "harness.js")
            with open(js_file, "w", encoding="utf-8") as f:
                f.write(js)
            with open(harness_file, "w", encoding="utf-8") as f:
                f.write(JS_HARNESS)
            proc = subprocess.run([node_bin, harness_file, js_file, args.webui_cpp], capture_output=True, text=True)
            if proc.returncode != 0:
                sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
                raise AssertionError(f"Node WebUI harness failed with exit code {proc.returncode}")
            print(proc.stdout.strip())
    else:
        print("vx-webui-studio: node not found in PATH; static chunk & EN/KO i18n checks passed")

    print(f"vx-webui-studio: {len(chunks)} chunks (max {max_bytes} B), {len(en_keys)} EN/KO i18n keys OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
