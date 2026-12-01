"use strict";
// PhotoShield, in-browser build: Python runs here, in a web worker, so the page never freezes.
//
// Order of work:
//   1. Pyodide, numpy and OpenCV  -> protect / edit / check / repair work ("ready")
//   2. in the background: more sample photos, then scikit-learn and the ready-made
//      classifier -> the AI guess and "Ask a question" work ("ai-ready")
// The research tools need Qiskit, which does not run in a browser; they stay in the installed app.

let bridge = null;
const post = (type, extra) => self.postMessage({ type, ...(extra || {}) });

async function fileBytes(pyodide, url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return pyodide.toPy(new Uint8Array(await res.arrayBuffer()));
}

async function start() {
  const build = await (await fetch("build.json")).json();
  const base = `https://cdn.jsdelivr.net/pyodide/v${build.pyodide}/full/`;
  post("progress", { text: "Loading Python into the page" });
  importScripts(base + "pyodide.js");
  const pyodide = await loadPyodide({ indexURL: base });
  post("progress", { text: "Loading the image tools" });
  await pyodide.loadPackage(["numpy", "opencv-python"], { messageCallback: () => {} });
  post("progress", { text: "Starting PhotoShield" });
  pyodide.FS.mkdirTree("/app");
  pyodide.unpackArchive(await (await fetch("app.zip")).arrayBuffer(), "zip", { extractDir: "/app" });
  pyodide.runPython("import sys\nsys.path.insert(0, '/app')");
  bridge = pyodide.pyimport("qwm.web.browser");
  const version = bridge.boot();
  await Promise.all(build.samples.map(async (s) => bridge.add_image(s.name, await fileBytes(pyodide, "samples/" + s.file))));
  post("ready", { version });
  later(pyodide, build); // not awaited: the page is usable now
}

async function later(pyodide, build) {
  // more sample photos, fetched from their public source (the same one `qwm download-images` uses)
  const photos = (async () => {
    let added = 0;
    await Promise.all(
      (build.remote_samples || []).map(async (s) => {
        try {
          bridge.add_image(s.name, await fileBytes(pyodide, s.url));
          added += 1;
        } catch (_) {
          /* no network to that host: the bundled samples are enough */
        }
      })
    );
    if (added) post("samples");
  })();
  // the AI part
  const ai = (async () => {
    try {
      await pyodide.loadPackage(["scipy", "scikit-learn"], { messageCallback: () => {} });
      if (build.classifier) {
        const c = build.classifier;
        bridge.load_classifier(await fileBytes(pyodide, c.file), c.features, c.threshold, c.info);
      } else {
        bridge.train_and_use_classifier(24); // a build without a ready-made model trains a small one here
      }
      post("ai-ready");
    } catch (err) {
      post("ai-failed", { text: String((err && err.message) || err) });
    }
  })();
  await Promise.all([photos, ai]);
}

const started = start();
started.catch((err) => post("error", { text: String((err && err.message) || err) }));

self.onmessage = async (event) => {
  const { id, method, path, body } = event.data;
  let out;
  try {
    await started;
    out = bridge.call(method, path, body);
  } catch (err) {
    out = JSON.stringify({ status: 500, type: "application/json", json: { error: String((err && err.message) || err) } });
  }
  self.postMessage({ id, out });
};
