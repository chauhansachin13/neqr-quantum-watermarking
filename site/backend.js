"use strict";
// PhotoShield, in-browser build: the page side of the bridge.
//
// The installed app sends its requests to a local Python server.  This build has no server: the
// same Python package runs inside the page (Pyodide, in a web worker) and answers the same
// requests.  app.js only sees window.PhotoShieldBackend.call(path, body).
(function () {
  const worker = new Worker("worker.js");
  const pending = new Map();
  const listeners = [];
  let seq = 0;
  let isReady = false;
  let resolveReady;
  let rejectReady;
  const ready = new Promise((resolve, reject) => {
    resolveReady = resolve;
    rejectReady = reject;
  });
  ready.catch(() => {}); // a failed start is reported through the "error" message

  worker.onmessage = (event) => {
    const m = event.data;
    if (m.id) {
      const done = pending.get(m.id);
      pending.delete(m.id);
      if (done) done(m.out);
      return;
    }
    if (m.type === "ready") {
      isReady = true;
      resolveReady(m);
    }
    if (m.type === "error") rejectReady(new Error(m.text));
    for (const fn of listeners) fn(m);
  };
  worker.onerror = (event) => {
    const m = { type: "error", text: event.message || "The page could not start its worker." };
    rejectReady(new Error(m.text));
    for (const fn of listeners) fn(m);
  };

  async function request(method, path, body) {
    await ready;
    const out = await new Promise((resolve) => {
      const id = ++seq;
      pending.set(id, resolve);
      worker.postMessage({ id, method, path, body: body === undefined ? null : JSON.stringify(body) });
    });
    return JSON.parse(out);
  }

  window.PhotoShieldBackend = {
    ready,
    isReady: () => isReady,
    on: (fn) => listeners.push(fn),
    // same contract as fetch + JSON in app.js: the answer, or an Error with the server's message
    async call(path, body) {
      const r = await request(body === undefined ? "GET" : "POST", path, body);
      const data = r.json || {};
      if (r.status >= 400 || data.error) {
        const err = new Error(data.error || `HTTP ${r.status}`);
        err.loading = Boolean(data.loading);
        throw err;
      }
      return data;
    },
    async bytes(path) {
      const r = await request("GET", path);
      if (r.status !== 200 || !r.base64) throw new Error("not found");
      const text = atob(r.base64);
      const out = new Uint8Array(text.length);
      for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
      return out;
    },
  };
})();
