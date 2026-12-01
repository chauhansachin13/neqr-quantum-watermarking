// Run the in-browser build of PhotoShield under Node: the same Pyodide, the same app.zip and the
// same bridge as in the page, so a failure here is a failure of the live demo.
//
//   node scripts/browser_check.mjs _site                 smoke test
//   node scripts/browser_check.mjs _site --train         also train the classifier and add it to the site
//
// Needs the npm package "pyodide" in the version named in <site>/build.json
// (npm install --no-save pyodide@<version>), or PYODIDE_DIR pointing at that package.
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const site = resolve(args.find((a) => !a.startsWith("--")) || "_site");
const train = args.includes("--train");
const coversAt = args.indexOf("--covers");
const covers = resolve(coversAt >= 0 ? args[coversAt + 1] : site + ".train");
const build = JSON.parse(readFileSync(join(site, "build.json"), "utf8"));

const pyodideModule = process.env.PYODIDE_DIR ? pathToFileURL(join(resolve(process.env.PYODIDE_DIR), "pyodide.mjs")).href : "pyodide";
const { loadPyodide, version } = await import(pyodideModule);
assert.equal(version, build.pyodide, `the site is built for Pyodide ${build.pyodide}, but npm has ${version}`);

const quiet = { messageCallback: () => {} };
const clock = () => Number(process.hrtime.bigint() / 1000000n);
let t = clock();
const lap = (label) => {
  const now = clock();
  console.log(`  ${label}: ${((now - t) / 1000).toFixed(1)} s`);
  t = now;
};

const pyodide = await loadPyodide();
await pyodide.loadPackage(["numpy", "opencv-python"], quiet);
pyodide.FS.mkdirTree("/app");
pyodide.unpackArchive(new Uint8Array(readFileSync(join(site, "app.zip"))), "zip", { extractDir: "/app" }); // not a Node Buffer
pyodide.runPython("import sys\nsys.path.insert(0, '/app')");
const bridge = pyodide.pyimport("qwm.web.browser");
assert.equal(bridge.boot(), build.version);
for (const s of build.samples) bridge.add_image(s.name, pyodide.toPy(new Uint8Array(readFileSync(join(site, "samples", s.file)))));
lap("Python, numpy, OpenCV and the app");

const call = (method, path, body) => JSON.parse(bridge.call(method, path, body === undefined ? null : JSON.stringify(body)));
const ok = (r) => {
  assert.equal(r.status, 200, JSON.stringify(r.json));
  return r.json;
};

// ---- the main flow needs nothing but numpy and OpenCV
const meta = ok(call("GET", "/api/meta"));
const names = meta.samples.map((s) => s.name);
for (const s of build.samples) assert.ok(names.includes(s.name), `sample ${s.name} is missing`);
assert.equal(meta.classifier.ready, false);
const emb = ok(call("POST", "/api/embed", { image: build.samples[0].name, mode: "recovery-dual", key: "check", nonce: "node1234" }));
assert.ok(emb.metrics.psnr > 40 && emb.metrics.ssim > 0.9, "the protected photo must look like the original");
ok(call("POST", "/api/attack", { session: emb.session, kind: "local", name: "blackout", fraction: 0.2, seed: 3 }));
ok(call("POST", "/api/attack", { session: emb.session, kind: "global", name: "jpeg_compression", params: { quality: 70 }, stack: true }));
ok(call("POST", "/api/attack", { session: emb.session, kind: "none" }));
ok(call("POST", "/api/attack", { session: emb.session, kind: "local", name: "splice", fraction: 0.2, seed: 5 }));
const ver = ok(call("POST", "/api/verify", { session: emb.session }));
assert.equal(ver.verdict, "tampered");
assert.ok(ver.recovered && ver.psnr_recovered > ver.psnr_attacked, "the repair must improve the edited photo");
const good = ok(call("POST", "/api/check", { upload: emb.watermarked, key: "check" }));
assert.ok(good.matches && good.verdict === "authentic" && good.mode === "recovery-dual");
assert.equal(ok(call("POST", "/api/check", { upload: emb.watermarked, key: "wrong password" })).matches, false);
const thumb = call("GET", `/api/sample/${build.samples[0].name}.png`);
assert.ok(thumb.status === 200 && thumb.base64.length > 1000);
assert.equal(call("POST", "/api/block", { session: emb.session, row: 0, col: 0 }).status, 501, "the research tools must say they need the installed app");
assert.equal(call("POST", "/api/ask", { question: "What is this project?" }).status, 503, "the assistant must say it is still loading");
lap(`protect, edit, repair, check (PSNR ${emb.metrics.psnr.toFixed(2)} dB, repaired ${ver.psnr_recovered.toFixed(1)} dB)`);

// ---- the AI part
if (train || build.classifier) {
  await pyodide.loadPackage(["scipy", "scikit-learn"], quiet);
  lap("scipy and scikit-learn");
  if (train) {
    assert.ok(existsSync(covers), `training covers not found: ${covers} (run scripts/build_site.py first)`);
    for (const f of readdirSync(covers).filter((n) => n.endsWith(".png"))) {
      bridge.add_image(f.slice(0, -4), pyodide.toPy(new Uint8Array(readFileSync(join(covers, f)))));
    }
    const built = bridge.train_classifier(60).toJs({ dict_converter: Object.fromEntries });
    assert.ok(built.holdout_accuracy > 0.9, `hold-out accuracy ${built.holdout_accuracy}`);
    writeFileSync(join(site, "classifier.joblib"), built.model);
    build.classifier = {
      file: "classifier.joblib",
      features: built.features,
      threshold: built.threshold,
      info: built.info,
      samples: built.samples,
      holdout_accuracy: built.holdout_accuracy,
    };
    writeFileSync(join(site, "build.json"), JSON.stringify(build, null, 1) + "\n");
    lap(`classifier trained on ${built.samples} pictures (hold-out accuracy ${(100 * built.holdout_accuracy).toFixed(1)} %)`);
  }
  const c = build.classifier;
  bridge.load_classifier(pyodide.toPy(new Uint8Array(readFileSync(join(site, c.file)))), c.features, c.threshold, c.info);
  const emb2 = ok(call("POST", "/api/embed", { image: build.samples[1].name, mode: "keyed-opt", key: "check", nonce: "node5678" }));
  ok(call("POST", "/api/attack", { session: emb2.session, kind: "global", name: "jpeg_compression", params: { quality: 40 } }));
  const guess = ok(call("POST", "/api/classify", { session: emb2.session }));
  assert.ok(guess.ready && guess.probabilities.length === 9);
  assert.equal(guess.predicted, "JPEG compression");
  const answer = ok(call("POST", "/api/ask", { question: "What tests did you run?" }));
  assert.ok(answer.answer && answer.answer.length > 80);
  lap(`AI guess (${guess.predicted}, ${(100 * guess.confidence).toFixed(0)} %) and the assistant`);
}

const mb = (f) => (statSync(join(site, f)).size / 1e6).toFixed(2);
console.log(`ok: PhotoShield ${build.version} runs on Pyodide ${version} (app.zip ${mb("app.zip")} MB${build.classifier ? `, classifier ${mb(build.classifier.file)} MB` : ""})`);
