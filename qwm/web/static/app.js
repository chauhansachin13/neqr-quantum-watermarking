"use strict";
// PhotoShield front end. One page, five views (hash routes):
//   #/       protect a photo: choose -> protected -> try to edit -> check and repair
//   #/check  check a protected photo that was saved earlier
//   #/how    the steps in plain words, plus the animation (inside.js)
//   #/ask    the project assistant
//   #/lab    research tools: every mode, one block through the circuits, noise test, paper checks

const $ = (id) => document.getElementById(id);

// The installed app talks to its own local server.  The in-browser build (the live demo) runs the
// same Python inside the page and offers it as window.PhotoShieldBackend (see site/backend.js).
const BACKEND = window.PhotoShieldBackend || null;

const ROUTES = ["protect", "check", "how", "ask", "lab"];
const STEPS = ["choose", "protected", "edit", "result"];
const MAX_UPLOAD = 8 * 1024 * 1024;
const NO_PEOPLE = new Set(["lena", "barbara", "woman_blonde", "woman_darkhair", "astronaut", "man", "cameraman", "camera", "livingroom"]);

const LOCAL_LABEL = {
  blackout: "a part was erased",
  splice: "a piece of another photo was pasted in",
  text_overlay: "text was written on the photo",
  copy_move: "one part was copied over another",
  local_blur: "a part was blurred",
  lsb_preserving_splice: "a piece was pasted in and the hidden bits were kept",
};
const GLOBAL_LABEL = {
  gaussian_noise: "noise was added",
  jpeg_compression: "the photo was saved as JPEG",
  rotation: "the photo was rotated",
  cropping: "a corner was cropped",
  median_filter: "the photo was smoothed",
  histogram_equalization: "the contrast was raised",
};
const AI_LABEL = {
  "No attack": "no change",
  "Gaussian noise": "added noise (grain)",
  "Salt-and-pepper noise": "white and black dots",
  "Median filter": "smoothing",
  "Histogram equalization": "a contrast change",
  "JPEG compression": "JPEG saving",
  Cropping: "a part cut out",
  Rotation: "rotation",
  "Text addition": "added text",
};
const MODE_NAME = {
  "recovery-dual": "Find edits and repair them",
  "keyed-opt": "Find edits only",
  recovery: "Find edits and repair them (one backup)",
  keyed: "Find edits only (plain)",
};

const state = {
  meta: null,
  session: null,
  coverUrl: "",
  protectedUrl: "",
  canRepair: true,
  reached: 0, // index of the furthest step that may be opened
  canvasDirty: false,
  paintValue: 255,
  editSize: 0.2,
  checkFile: null,
  resultToken: 0,
  lastTopic: null,
  lab: { ready: false, session: null, row: 0, col: 0 },
};

// --------------------------------------------------------------------------- small helpers
const fmt = (v, d = 2) => (v === null || v === undefined ? "-" : !isFinite(v) ? "no limit" : Number(v).toFixed(d));

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), 6000);
}

async function api(path, body) {
  if (BACKEND) return BACKEND.call(path, body);
  const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path.replace(/^\//, ""), opts); // relative, so the app also works below a sub-path
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok || data.error) {
    const err = new Error(data.error || `HTTP ${res.status}`);
    err.loading = Boolean(data.loading);
    throw err;
  }
  return data;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Address of a sample thumbnail: a server URL, or a picture made by the in-page backend.
async function sampleSrc(name) {
  const path = `/api/sample/${encodeURIComponent(name)}.png`;
  if (!BACKEND) return path.slice(1);
  return URL.createObjectURL(new Blob([await BACKEND.bytes(path)], { type: "image/png" }));
}

function explain(err) {
  const m = String((err && err.message) || err);
  if (err && err.loading) return "This part is still loading in your browser. Please try again in a moment.";
  if (/expired session/.test(m)) {
    resetWizard();
    return "This photo is no longer in memory, because the app was restarted. Please choose the photo again.";
  }
  if (/could not decode/.test(m)) return "This file could not be read as a photo. Please use a PNG or JPG file.";
  if (/too large/.test(m)) return "This file is too large.";
  if (/not a PhotoShield photo/.test(m)) return "This is not a PhotoShield photo. A protected photo is 256 by 256 pixels.";
  if (/Failed to fetch|NetworkError|Load failed/.test(m)) return "The app is not reachable. Check that it is still running.";
  return m;
}

// Show the "working" box while fn runs; errors become a plain message.
async function run(text, fn) {
  $("busy").hidden = false;
  try {
    if (BACKEND && !BACKEND.isReady()) {
      $("busy-text").textContent = "Getting PhotoShield ready. This takes a little while the first time.";
      await BACKEND.ready;
    }
    $("busy-text").textContent = text;
    return await fn();
  } catch (err) {
    toast(explain(err));
    return undefined;
  } finally {
    $("busy").hidden = true;
  }
}

function newPhotoId() {
  const letters = "abcdefghijkmnpqrstuvwxyz23456789";
  let id = "";
  for (const b of crypto.getRandomValues(new Uint8Array(10))) id += letters[b % letters.length];
  return id;
}

function readAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(new Error("could not decode the file"));
    r.readAsDataURL(file);
  });
}

// Centre square of the chosen picture as a PNG data URL (at most `side` pixels wide).
async function fileToSquarePng(file, side = 768) {
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error("could not decode the image"));
      img.src = url;
    });
    const s = Math.min(img.naturalWidth, img.naturalHeight);
    if (s < 16) throw new Error("This picture is too small. Please choose a larger photo.");
    const out = Math.min(side, s);
    const c = document.createElement("canvas");
    c.width = c.height = out;
    c.getContext("2d").drawImage(img, (img.naturalWidth - s) / 2, (img.naturalHeight - s) / 2, s, s, 0, 0, out, out);
    return c.toDataURL("image/png");
  } finally {
    URL.revokeObjectURL(url);
  }
}

function setupDrop(dropEl, inputEl, onFile) {
  // the box can also be reached and opened with the keyboard
  dropEl.tabIndex = 0;
  dropEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      inputEl.click();
    }
  });
  inputEl.addEventListener("change", () => {
    const f = inputEl.files[0];
    inputEl.value = "";
    if (f) onFile(f);
  });
  for (const ev of ["dragenter", "dragover"]) {
    dropEl.addEventListener(ev, (e) => {
      e.preventDefault();
      dropEl.classList.add("over");
    });
  }
  for (const ev of ["dragleave", "drop"]) {
    dropEl.addEventListener(ev, (e) => {
      e.preventDefault();
      dropEl.classList.remove("over");
    });
  }
  dropEl.addEventListener("drop", (e) => {
    const f = e.dataTransfer && e.dataTransfer.files[0];
    if (f) onFile(f);
  });
}

function fillRows(tbody, rows) {
  tbody.textContent = "";
  for (const cells of rows) {
    const tr = document.createElement("tr");
    for (const c of cells) {
      const td = document.createElement("td");
      if (c instanceof Node) td.appendChild(c);
      else td.textContent = String(c);
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
}

function chip(label, value) {
  const s = document.createElement("span");
  s.className = "chip";
  const b = document.createElement("b");
  b.textContent = value;
  s.append(b, document.createTextNode(label));
  return s;
}

// --------------------------------------------------------------------------- routing
function route() {
  const name = location.hash.replace(/^#\/?/, "") || "protect";
  const cur = ROUTES.includes(name) ? name : "protect";
  for (const r of ROUTES) $("view-" + r).hidden = r !== cur;
  document.querySelectorAll(".tabs a").forEach((a) => a.classList.toggle("active", a.dataset.route === cur));
  if (cur !== "how") stopAnimation();
  if (cur === "lab") labInit();
  window.scrollTo(0, 0);
}

// --------------------------------------------------------------------------- the four steps
function showStep(step) {
  const idx = STEPS.indexOf(step);
  state.reached = Math.max(state.reached, idx);
  for (const s of STEPS) $("step-" + s).hidden = s !== step;
  document.querySelectorAll("#stepper li").forEach((li, k) => {
    li.classList.toggle("current", k === idx);
    li.classList.toggle("done", k < idx);
    li.querySelector("button").disabled = k > state.reached;
  });
  window.scrollTo(0, 0);
}

function resetWizard() {
  state.session = null;
  state.reached = 0;
  showStep("choose");
}

function renderSamples(samples) {
  const row = $("samples");
  row.textContent = "";
  for (const s of samples.slice(0, 8)) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sample";
    const img = document.createElement("img");
    img.alt = "";
    img.onerror = () => b.remove();
    sampleSrc(s.name).then((src) => (img.src = src), () => b.remove());
    const label = document.createElement("span");
    label.textContent = s.label;
    b.append(img, label);
    b.addEventListener("click", () => protect({ image: s.name }));
    row.appendChild(b);
  }
  row.parentElement.hidden = samples.length === 0;
}

async function protectFile(file) {
  if (!/^image\//.test(file.type)) return toast("This is not a picture file. Please choose a PNG or JPG photo.");
  await run("Reading your photo", async () => {
    const upload = await fileToSquarePng(file);
    await protect({ upload }, true);
  });
}

async function protect(source, nested = false) {
  const work = async () => {
    const mode = document.querySelector('input[name="opt-mode"]:checked').value;
    const r = await api("/api/embed", { mode, key: $("opt-key").value.trim() || "demo-key", nonce: newPhotoId(), ...source });
    state.session = r.session;
    state.coverUrl = r.cover;
    state.protectedUrl = r.watermarked;
    state.canRepair = mode.startsWith("recovery");
    state.reached = 2; // a new photo: the old result no longer applies
    $("p-cover").src = r.cover;
    $("p-protected").src = r.watermarked;
    $("p-diff").src = r.difference;
    const dl = $("p-download");
    dl.href = r.watermarked;
    dl.download = r.download_name;
    const m = r.metrics;
    $("p-line").textContent = `It looks the same as the original. Picture quality is ${fmt(m.psnr, 1)} dB; above 40 dB the eye sees no difference.`;
    const facts = [
      ["Protection type", MODE_NAME[mode] || mode],
      ["Password", r.key],
      ["Photo ID", r.photo_id],
      ["Picture quality (PSNR)", `${fmt(m.psnr, 2)} dB`],
      ["Similarity (SSIM)", fmt(m.ssim, 4)],
      ["Hidden data", "2 bits in every pixel"],
      ["Time taken", `${fmt(m.embed_ms, 1)} ms`],
    ];
    const dlist = $("p-facts");
    dlist.textContent = "";
    for (const [k, v] of facts) {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      dlist.append(dt, dd);
    }
    showStep("protected");
  };
  return nested ? work() : run("Protecting the photo", work);
}

// ----- step 3: the edit canvas
function loadCanvas(src) {
  const c = $("canvas");
  const ctx = c.getContext("2d");
  const im = new Image();
  im.onload = () => {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(im, 0, 0, c.width, c.height);
  };
  im.src = src;
}

function enterEdit() {
  loadCanvas(state.protectedUrl);
  state.canvasDirty = false;
  $("edit-note").textContent = "Draw on the photo with your mouse, or pick an edit on the right.";
  showStep("edit");
}

function setupPaint() {
  const c = $("canvas");
  const ctx = c.getContext("2d");
  let drawing = false;
  let last = null;
  const pos = (ev) => {
    const r = c.getBoundingClientRect();
    return [((ev.clientX - r.left) / r.width) * c.width, ((ev.clientY - r.top) / r.height) * c.height];
  };
  const stroke = (p) => {
    const v = state.paintValue;
    ctx.strokeStyle = ctx.fillStyle = `rgb(${v},${v},${v})`;
    ctx.lineWidth = Number($("brush").value);
    ctx.lineCap = "round";
    ctx.beginPath();
    if (last) {
      ctx.moveTo(last[0], last[1]);
      ctx.lineTo(p[0], p[1]);
      ctx.stroke();
    } else {
      ctx.arc(p[0], p[1], ctx.lineWidth / 2, 0, 2 * Math.PI);
      ctx.fill();
    }
    last = p;
    if (!state.canvasDirty) {
      state.canvasDirty = true;
      $("edit-note").textContent = "You drew on the photo. Press Check this photo when you are ready.";
    }
  };
  c.addEventListener("pointerdown", (e) => {
    drawing = true;
    last = null;
    c.setPointerCapture(e.pointerId);
    stroke(pos(e));
  });
  c.addEventListener("pointermove", (e) => drawing && stroke(pos(e)));
  for (const ev of ["pointerup", "pointercancel"]) {
    c.addEventListener(ev, () => {
      drawing = false;
      last = null;
    });
  }
  $("swatches").addEventListener("click", (e) => {
    const b = e.target.closest(".sw");
    if (!b) return;
    state.paintValue = Number(b.dataset.v);
    document.querySelectorAll(".sw").forEach((s) => s.classList.toggle("active", s === b));
  });
}

// Send what was drawn by hand to the server, so that the next edit is applied on top of it.
async function syncCanvas() {
  if (!state.canvasDirty) return;
  await api("/api/attack", { session: state.session, kind: "paint", image: $("canvas").toDataURL("image/png") });
  state.canvasDirty = false;
}

async function applyEdit(body, label) {
  await run("Editing the photo", async () => {
    await syncCanvas();
    const r = await api("/api/attack", { session: state.session, seed: Math.floor(Math.random() * 1e6), stack: true, ...body });
    loadCanvas(r.attacked);
    $("edit-note").textContent =
      r.changed_pixels > 0
        ? `Done: ${label}. ${r.changed_pixels.toLocaleString()} pixels are different now. Add more edits, or check the photo.`
        : "This edit changed no pixel. Try another one.";
  });
}

async function removeEdits() {
  await run("Removing the edits", async () => {
    await api("/api/attack", { session: state.session, kind: "none" });
    state.canvasDirty = false;
    loadCanvas(state.protectedUrl);
    $("edit-note").textContent = "All edits are removed. This is the clean protected photo again.";
  });
}

async function checkEdited() {
  await run("Checking the photo", async () => {
    await syncCanvas();
    const r = await api("/api/verify", { session: state.session });
    const showAi = renderResult($("wiz-result"), r, $("canvas").toDataURL("image/png"), {});
    showStep("result");
    if (showAi) loadAiGuess($("wiz-result"), state.session);
  });
}

// --------------------------------------------------------------------------- result block (step 4 and "check a photo")
function renderResult(box, r, checkedUrl, opts) {
  box.textContent = "";
  box.appendChild($("tpl-result").content.cloneNode(true));
  box.dataset.token = String(++state.resultToken);
  const q = (name) => box.querySelector(`[data-r="${name}"]`);
  const share = r.blocks_total ? r.blocks_failed / r.blocks_total : 0;
  const pct = share > 0 && share < 0.001 ? "less than 0.1" : fmt(100 * share, 1);
  let kind = "bad";
  let icon = "#i-alert";
  let title = "";
  let text = "";
  let showOverlay = true;
  let showRecovered = Boolean(r.recovered);

  if (opts.noMatch) {
    kind = "warn";
    title = "This photo does not match.";
    text = "Almost every block failed the check. Either the password or the Photo ID is wrong, or the photo was resized or saved as JPEG, or it was never protected with PhotoShield.";
    showOverlay = false;
    showRecovered = false;
  } else if (r.verdict === "authentic") {
    kind = "ok";
    icon = "#i-check";
    title = "No edit found.";
    text = `All ${r.blocks_total.toLocaleString()} blocks of this photo passed the check, so the photo is genuine.`;
    showOverlay = false;
    showRecovered = false;
  } else if (share > 0.6) {
    title = "The whole photo was changed.";
    text = `${pct}% of its blocks failed the check. This happens when the whole photo is changed, for example by noise, JPEG saving, rotation or resizing. Such a change cannot be repaired, because the hidden backups are damaged too.`;
    showRecovered = false;
  } else {
    title = "An edit was found.";
    text = `${pct}% of the photo was changed. The changed area is marked in red.`;
    if (r.recovered) {
      const rebuilt = fmt(100 * r.restored_fraction, 0);
      text += rebuilt === "100" ? " All damaged blocks were rebuilt from hidden backups." : ` ${rebuilt}% of the damaged blocks were rebuilt from hidden backups, and the rest were filled in from their surroundings.`;
    } else {
      text += " This protection type only finds edits; it does not repair them.";
    }
  }

  q("banner").classList.add(kind);
  q("icon").setAttribute("href", icon);
  q("title").textContent = title;
  q("text").textContent = text;
  q("checked").src = checkedUrl;
  q("fig-overlay").hidden = !showOverlay;
  if (showOverlay) {
    q("overlay").src = r.overlay;
    q("dl-overlay").href = r.overlay;
  }
  q("fig-recovered").hidden = !showRecovered;
  if (showRecovered) {
    q("recovered").src = r.recovered;
    q("dl-recovered").href = r.recovered;
  }
  const shown = 1 + Number(showOverlay) + Number(showRecovered);
  q("images").classList.toggle("two", shown === 2);
  q("images").classList.toggle("one", shown === 1);
  return !opts.noMatch && r.verdict !== "authentic";
}

async function loadAiGuess(box, session, tries = 0) {
  const token = box.dataset.token;
  const ai = box.querySelector('[data-r="ai"]');
  const line = box.querySelector('[data-r="ai-line"]');
  const bars = box.querySelector('[data-r="ai-bars"]');
  if (!ai) return;
  ai.hidden = false;
  try {
    const r = await api("/api/classify", { session });
    if (box.dataset.token !== token) return; // a newer result replaced this one
    if (!r.ready) {
      line.textContent = "The AI is still getting ready. This takes a little while after the app starts.";
      if (tries < 40) setTimeout(() => box.dataset.token === token && loadAiGuess(box, session, tries + 1), 3000);
      return;
    }
    const name = AI_LABEL[r.predicted] || r.predicted;
    const sure = fmt(100 * r.confidence, 0);
    line.textContent = r.is_unknown
      ? `The AI is not sure. Its closest guess is ${name}, but it is only ${sure}% sure, which is too low to trust.`
      : `The AI says: ${name} (${sure}% sure).`;
    bars.textContent = "";
    r.probabilities.slice(0, 4).forEach((p, i) => {
      const row = document.createElement("div");
      row.className = "bar" + (i === 0 ? " best" : "");
      const label = document.createElement("span");
      label.textContent = AI_LABEL[p.name] || p.name;
      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("div");
      fill.className = "fill";
      fill.style.width = `${(100 * p.p).toFixed(1)}%`;
      track.appendChild(fill);
      const pctEl = document.createElement("span");
      pctEl.className = "pct";
      pctEl.textContent = `${(100 * p.p).toFixed(0)}%`;
      row.append(label, track, pctEl);
      bars.appendChild(row);
    });
  } catch (err) {
    if (box.dataset.token === token) line.textContent = "The AI could not be asked. " + explain(err);
  }
}

// --------------------------------------------------------------------------- check a saved photo
function setCheckFile(file) {
  state.checkFile = file;
  $("check-name").textContent = file.name;
  $("check-drop").classList.add("has-file");
  $("check-run").disabled = false;
  $("check-result").textContent = "";
  $("check-id-row").hidden = true;
  $("check-id").value = "";
}

async function runCheck() {
  const f = state.checkFile;
  if (!f) return;
  if (f.size > MAX_UPLOAD) return toast("This file is too large. A protected photo is a small PNG file.");
  await run("Checking the photo", async () => {
    const upload = await readAsDataUrl(f);
    const r = await api("/api/check", { upload, filename: f.name, key: $("check-key").value.trim() || "demo-key", photo_id: $("check-id").value.trim() });
    if (r.needs_photo_id) {
      $("check-id-row").hidden = false;
      $("check-id").focus();
      toast("This file does not carry its Photo ID. Type the Photo ID and press Check again.");
      return;
    }
    const showAi = renderResult($("check-result"), r, r.checked, { noMatch: !r.matches });
    if (!r.matches) $("check-id-row").hidden = false;
    if (showAi) loadAiGuess($("check-result"), r.session);
  });
}

// --------------------------------------------------------------------------- how it works: the animation
async function playAnimation() {
  if (!window.InsideSim) return;
  $("inside-view").hidden = false;
  $("how-play").hidden = true;
  let cover = state.coverUrl;
  let wm = state.protectedUrl;
  if (!cover) {
    const first = state.meta && state.meta.samples && state.meta.samples[0];
    try {
      const r = await api("/api/embed", { image: first ? first.name : "moon", mode: "keyed-opt", key: "demo-key", nonce: "animation" });
      cover = r.cover;
      wm = r.watermarked;
    } catch (_) {
      /* the animation still runs without the two pictures */
    }
  }
  window.InsideSim.open({ coverUrl: cover, wmUrl: wm });
}

function stopAnimation() {
  if (window.InsideSim) window.InsideSim.close();
  $("inside-view").hidden = true;
  $("how-play").hidden = false;
}

function setupAnimation() {
  const sim = () => window.InsideSim;
  $("how-play").addEventListener("click", playAnimation);
  $("inside-play").addEventListener("click", () => sim() && sim().togglePlay());
  $("inside-prev").addEventListener("click", () => sim() && sim().prev());
  $("inside-next").addEventListener("click", () => sim() && sim().next());
  $("inside-replay").addEventListener("click", () => sim() && sim().replay());
  $("inside-speed").addEventListener("click", () => sim() && sim().cycleSpeed());
  $("inside-labels").addEventListener("click", () => sim() && sim().togglePaperLabels());
  $("inside-scrub").addEventListener("click", (e) => {
    const r = $("inside-scrub").getBoundingClientRect();
    if (sim()) sim().scrubRatio((e.clientX - r.left) / r.width);
  });
}

// --------------------------------------------------------------------------- ask a question
function appendRich(parent, line) {
  for (const part of line.split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g)) {
    if (!part) continue;
    let el = null;
    if (part.startsWith("**") && part.endsWith("**")) {
      el = document.createElement("strong");
      el.textContent = part.slice(2, -2);
    } else if (part.startsWith("*") && part.endsWith("*")) {
      el = document.createElement("em");
      el.textContent = part.slice(1, -1);
    } else if (part.startsWith("`") && part.endsWith("`")) {
      el = document.createElement("code");
      el.textContent = part.slice(1, -1);
    }
    parent.appendChild(el || document.createTextNode(part));
  }
}

function appendMsg(role, title, text, sources = [], suggestions = []) {
  const thread = $("ask-messages");
  const msg = document.createElement("div");
  msg.className = `msg ${role}`;
  if (title) {
    const t = document.createElement("span");
    t.className = "msg-title";
    t.textContent = title;
    msg.appendChild(t);
  }
  let list = null;
  for (const raw of String(text || "").split("\n")) {
    const line = raw.trim();
    if (!line) {
      list = null;
      continue;
    }
    if (line.startsWith("• ") || line.startsWith("- ")) {
      if (!list) {
        list = document.createElement("ul");
        msg.appendChild(list);
      }
      const li = document.createElement("li");
      appendRich(li, line.slice(2));
      list.appendChild(li);
    } else {
      list = null;
      const p = document.createElement("p");
      appendRich(p, line);
      msg.appendChild(p);
    }
  }
  if (sources.length) {
    const row = document.createElement("div");
    row.className = "sources";
    for (const s of sources) {
      const tag = document.createElement("span");
      tag.className = "src";
      tag.textContent = `Source: ${s}`;
      row.appendChild(tag);
    }
    msg.appendChild(row);
  }
  if (suggestions.length) {
    const row = document.createElement("div");
    row.className = "followups";
    for (const q of suggestions.slice(0, 3)) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chipbtn";
      b.textContent = q;
      b.addEventListener("click", () => ask(q));
      row.appendChild(b);
    }
    msg.appendChild(row);
  }
  thread.appendChild(msg);
  // show the start of a new answer, not its end
  thread.scrollTop = role === "bot" ? msg.offsetTop - thread.offsetTop - 8 : thread.scrollHeight;
  return msg;
}

async function ask(question) {
  const q = (question || "").trim();
  if (!q) return;
  appendMsg("user", "", q);
  $("ask-input").value = "";
  const waiting = appendMsg("bot", "", "Looking it up.");
  try {
    let r;
    for (let attempt = 0; ; attempt++) {
      try {
        r = await api("/api/ask", { question: q, last_topic: state.lastTopic });
        break;
      } catch (err) {
        // the in-browser build loads the assistant a little after the page
        if (!(err.loading && attempt < 60)) throw err;
        waiting.querySelector("p").textContent = "The assistant is still loading in your browser. One moment.";
        await sleep(2500);
      }
    }
    waiting.remove();
    if (r.topic_id) state.lastTopic = r.topic_id;
    appendMsg("bot", r.title || "", r.answer, r.sources || [], r.suggestions || []);
  } catch (err) {
    waiting.remove();
    appendMsg("bot", "Something went wrong", explain(err));
  }
}

// --------------------------------------------------------------------------- research tools
function labInit() {
  if (state.lab.ready || !state.meta) return;
  state.lab.ready = true;
  const names = state.meta.images.filter((n) => !NO_PEOPLE.has(n));
  for (const n of names) $("lab-image").add(new Option(n, n));
  const first = state.meta.samples && state.meta.samples[0];
  if (first && names.includes(first.name)) $("lab-image").value = first.name;
  for (const [mode, label] of Object.entries(state.meta.modes)) $("lab-mode").add(new Option(`${mode}: ${label}`, mode));
  $("lab-mode").value = "keyed";
}

async function labEmbed() {
  await run("Embedding", async () => {
    const r = await api("/api/embed", { image: $("lab-image").value, mode: $("lab-mode").value, key: $("lab-key").value.trim() || "demo-key" });
    state.lab.session = r.session;
    $("lab-cover").src = r.cover;
    $("lab-wm").src = r.watermarked;
    $("lab-diff").src = r.difference;
    $("lab-images").hidden = false;
    $("pickbox").hidden = true;
    $("block-out").hidden = true;
    $("block-hint").textContent = "Click a spot on the cover image to send that block through the circuits.";
    const m = r.metrics;
    const box = $("lab-metrics");
    box.textContent = "";
    box.append(
      chip("PSNR", `${fmt(m.psnr)} dB`),
      chip("SSIM", fmt(m.ssim, 4)),
      chip("MSE", fmt(m.mse, 3)),
      chip("payload", "2 bits per pixel"),
      chip("embedding time", `${fmt(m.embed_ms, 1)} ms`),
      chip("stored bits needed for checking", Number(m.side_information_bits).toLocaleString())
    );
  });
}

function labPickBlock(ev) {
  if (!state.lab.session) return;
  const img = $("lab-cover");
  const rect = img.getBoundingClientRect();
  const size = 256;
  const x = Math.floor(((ev.clientX - rect.left) / rect.width) * size);
  const y = Math.floor(((ev.clientY - rect.top) / rect.height) * size);
  const row = Math.max(0, Math.min(size / 2 - 1, Math.floor(y / 2)));
  const col = Math.max(0, Math.min(size / 2 - 1, Math.floor(x / 2)));
  const scale = rect.width / size;
  const side = Math.max(10, 2 * scale);
  const box = $("pickbox");
  box.style.width = box.style.height = `${side}px`;
  box.style.left = `${(col * 2 + 1) * scale - side / 2}px`;
  box.style.top = `${(row * 2 + 1) * scale - side / 2}px`;
  box.hidden = false;
  labInspect(row, col);
}

async function labInspect(row, col) {
  await run("Running the block through the circuits", async () => {
    const r = await api("/api/block", { session: state.lab.session, row, col });
    state.lab.row = row;
    state.lab.col = col;
    const t = r.trace;
    fillRows($("block-kv"), [
      ["Block (row, column)", `(${row}, ${col})`],
      ["Pixels", r.pixels.join(", ")],
      ["In bits", r.binary.join("  ")],
      ["Sum and rounded average", `${t.sum} and ${t.aa}`],
      ["Watermark bits", t.watermark.join("")],
    ]);
    fillRows(
      $("block-circuits").querySelector("tbody"),
      r.circuits.map((c) => [c.name, c.qubits, c.result])
    );
    $("neqr").src = r.neqr;
    $("block-out").hidden = false;
    $("block-hint").textContent = `Block (${row}, ${col}) was simulated just now.`;
  });
}

async function labNoise() {
  if (!state.lab.session) return toast("Embed a photo first (part 1 on this page).");
  await run("Running the noise test", async () => {
    const r = await api("/api/nisq_block", {
      session: state.lab.session,
      row: state.lab.row,
      col: state.lab.col,
      p2: Number($("nisq-p2").value),
      t1_us: Number($("nisq-t1").value),
    });
    fillRows(
      $("nisq-tbl").querySelector("tbody"),
      r.rows.map((x) => [x.name, x.qubits, x.two_qubit_gates, x.depth, fmt(x.duration_us, 1), `${fmt(100 * x.success, 1)}%`])
    );
    $("nisq-tbl").hidden = false;
  });
}

async function labPaper() {
  await run("Computing the tables", async () => {
    const r = await api("/api/paper");
    fillRows(
      $("paper-families-tbl").querySelector("tbody"),
      r.circuit_families.map((x) => [x.circuit, x.family, x.qubits, x.cnot_count, x.cnot_level_depth])
    );
    fillRows(
      $("paper-bounds-tbl").querySelector("tbody"),
      r.psnr_bounds.map((x) => [x.method, fmt(x.mse, 4), fmt(x.psnr_db, 2)])
    );
    fillRows(
      $("paper-t9-tbl").querySelector("tbody"),
      r.table9.map((x) => {
        const s = document.createElement("span");
        s.className = "status " + (x.consistent ? "ok" : "bad");
        s.textContent = x.consistent ? "possible" : "not possible";
        return [x.image, x.fidelity, x.trace_distance, x.purity, s];
      })
    );
    fillRows(
      $("paper-comp-tbl").querySelector("tbody"),
      r.complexity.map((x) => [x.image, x.n, Number(x.FRQI).toLocaleString(), Number(x.NEQR).toLocaleString()])
    );
    const w = r.worked;
    $("paper-worked-note").textContent = `Worked block 50, 60, 48, 32: average ${w.aa}, watermark ${w.watermark.join("")}, the embedding circuit run backwards gives the block back: ${w.unitary_inverse ? "yes" : "no"}. In Table 9, ${r.table9_violations} of ${r.table9.length} rows are not possible.`;
    $("paper-tables").hidden = false;
  });
}

// --------------------------------------------------------------------------- start
// The in-browser build: a loading bar while Python arrives, and a note on the research tab.
function setupBrowserBuild() {
  document.documentElement.classList.add("in-browser");
  $("lab-install-note").hidden = false;
  const boot = $("boot");
  boot.hidden = false;
  BACKEND.on((m) => {
    if (m.type === "progress") $("boot-text").textContent = `${m.text}. Nothing is uploaded: your photos stay on this computer.`;
    if (m.type === "ready") boot.hidden = true;
    if (m.type === "samples") api("/api/meta").then((meta) => renderSamples((state.meta = meta).samples || []), () => {});
    if (m.type === "error") {
      boot.hidden = false;
      boot.classList.add("failed");
      $("boot-title").textContent = "PhotoShield could not start in this browser.";
      $("boot-text").textContent = `${m.text} Please reload the page, or use a current version of Chrome, Edge or Firefox.`;
    }
  });
}

async function init() {
  const status = $("foot-status");
  if (BACKEND) setupBrowserBuild();
  try {
    state.meta = await api("/api/meta");
    renderSamples(state.meta.samples || []);
    status.textContent = BACKEND ? "Running in your browser" : "App is running";
    status.className = "on";
    if (!$("view-lab").hidden) labInit();
  } catch (err) {
    status.textContent = BACKEND ? "Could not start" : "App is not reachable";
    status.className = "off";
    toast(explain(err));
  }
}

document.addEventListener("DOMContentLoaded", () => {
  window.addEventListener("hashchange", route);
  // a file dropped outside an upload box must not replace the page
  for (const ev of ["dragover", "drop"]) window.addEventListener(ev, (e) => e.preventDefault());

  // step 1
  setupDrop($("drop"), $("file"), protectFile);
  // a photo copied elsewhere (a screenshot, a picture from a web page) can be pasted with Ctrl+V
  document.addEventListener("paste", (e) => {
    const item = [...((e.clipboardData && e.clipboardData.items) || [])].find((i) => i.kind === "file" && i.type.startsWith("image/"));
    const file = item && item.getAsFile();
    if (!file) return;
    if (!$("view-check").hidden) {
      e.preventDefault();
      setCheckFile(new File([file], file.name || "pasted.png", { type: file.type }));
    } else if (!$("view-protect").hidden && !$("step-choose").hidden) {
      e.preventDefault();
      protectFile(file);
    }
  });
  // step 2
  $("p-next").addEventListener("click", enterEdit);
  $("p-restart").addEventListener("click", () => showStep("choose"));
  // step 3
  setupPaint();
  $("local-tools").addEventListener("click", (e) => {
    const b = e.target.closest("[data-local]");
    if (b) applyEdit({ kind: "local", name: b.dataset.local, fraction: state.editSize }, LOCAL_LABEL[b.dataset.local]);
  });
  $("global-tools").addEventListener("click", (e) => {
    const b = e.target.closest("[data-global]");
    if (!b) return;
    const params = b.dataset.param ? { [b.dataset.param]: Number(b.dataset.value) } : {};
    applyEdit({ kind: "global", name: b.dataset.global, params }, GLOBAL_LABEL[b.dataset.global]);
  });
  $("edit-size").addEventListener("click", (e) => {
    const b = e.target.closest("[data-size]");
    if (!b) return;
    state.editSize = Number(b.dataset.size);
    document.querySelectorAll("#edit-size button").forEach((x) => x.classList.toggle("active", x === b));
  });
  $("edit-reset").addEventListener("click", removeEdits);
  $("edit-check").addEventListener("click", checkEdited);
  // step 4
  $("r-again").addEventListener("click", async () => {
    await run("Getting the clean photo", () => api("/api/attack", { session: state.session, kind: "none" }));
    if (state.session) enterEdit();
  });
  $("r-new").addEventListener("click", resetWizard);
  $("stepper").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-step]");
    if (b && !b.disabled) showStep(b.dataset.step);
  });

  // check a photo
  setupDrop($("check-drop"), $("check-file"), setCheckFile);
  $("check-run").addEventListener("click", runCheck);

  // how it works, ask, research tools
  setupAnimation();
  $("ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    ask($("ask-input").value);
  });
  $("ask-chips").addEventListener("click", (e) => {
    const b = e.target.closest("[data-q]");
    if (b) ask(b.dataset.q);
  });
  $("lab-run").addEventListener("click", labEmbed);
  $("lab-cover").addEventListener("click", labPickBlock);
  $("nisq-p2").addEventListener("input", () => ($("nisq-p2-v").textContent = $("nisq-p2").value));
  $("nisq-t1").addEventListener("input", () => ($("nisq-t1-v").textContent = $("nisq-t1").value));
  $("nisq-run").addEventListener("click", labNoise);
  $("paper-load").addEventListener("click", labPaper);

  route();
  init();
});
