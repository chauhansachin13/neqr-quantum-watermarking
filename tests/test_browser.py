"""The server-free build: the bridge, the shared dispatcher and the light import path."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import textwrap

import cv2
import numpy as np
import pytest

from qwm.web import browser
from qwm.web.server import DemoApp, handle_api


def call(method: str, path: str, body: dict | None = None):
    r = json.loads(browser.call(method, path, json.dumps(body) if body is not None else None))
    return r["status"], r.get("json", r.get("base64"))


@pytest.fixture(scope="module", autouse=True)
def booted():
    version = browser.boot()
    assert version
    yield


def test_bridge_runs_the_whole_protect_edit_check_flow():
    status, meta = call("GET", "/api/meta")
    assert status == 200 and "recovery-dual" in meta["modes"] and meta["classifier"]["ready"] is False
    status, emb = call("POST", "/api/embed", {"image": "gradient", "mode": "recovery-dual", "key": "pw", "nonce": "abcd1234"})
    assert status == 200 and emb["metrics"]["psnr"] > 40 and emb["download_name"] == "photoshield_abcd1234.png"
    sid = emb["session"]
    status, att = call("POST", "/api/attack", {"session": sid, "kind": "local", "name": "blackout", "fraction": 0.2, "seed": 3})
    assert status == 200 and att["changed_pixels"] > 0
    status, ver = call("POST", "/api/verify", {"session": sid})
    assert status == 200 and ver["verdict"] == "tampered" and ver["recovered"].startswith("data:image/png;base64,")
    status, chk = call("POST", "/api/check", {"upload": emb["watermarked"], "key": "pw"})
    assert status == 200 and chk["matches"] and chk["verdict"] == "authentic" and chk["mode"] == "recovery-dual"
    status, chk = call("POST", "/api/check", {"upload": emb["watermarked"], "key": "not the password"})
    assert status == 200 and chk["matches"] is False


def test_bridge_answers_like_the_http_handler():
    status, health = call("GET", "/api/health")
    assert status == 200 and health["status"] == "ok"
    assert call("GET", "/api/nothing")[0] == 404
    assert call("POST", "/api/nothing", {})[0] == 404
    status, err = call("POST", "/api/verify", {"session": "missing"})
    assert status == 400 and "session" in err["error"]
    status, err = call("POST", "/api/embed", {"mode": "no-such-mode"})
    assert status == 400 and "unknown mode" in err["error"]
    bad = json.loads(browser.call("POST", "/api/embed", "{not json"))
    assert bad["status"] == 400
    status, payload, ctype = handle_api(DemoApp(prepare_classifier=False), "POST", "/api/embed", None)
    assert status == 400 and ctype == "application/json" and "JSON object" in payload["error"]


def test_sample_pictures_come_back_as_png_bytes():
    status, meta = call("GET", "/api/meta")
    names = [s["name"] for s in meta["samples"]]
    assert names, "scikit-image samples are always available in the test environment"
    status, b64 = call("GET", f"/api/sample/{names[0]}.png")
    assert status == 200
    img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.shape == (160, 160)
    assert call("GET", "/api/sample/no-such-photo.png")[0] == 404


def test_add_image_keeps_a_fetched_photo(tmp_path, monkeypatch):
    import qwm.data as data

    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    assert not data.available_offline("boat")
    ok, png = cv2.imencode(".png", np.dstack([np.full((40, 60), v, np.uint8) for v in (10, 120, 250)]))
    assert ok
    assert browser.add_image("boat", png.tobytes()) == "boat"
    assert data.available_offline("boat")
    img = data.load_image("boat", 32)
    assert img.shape == (32, 32) and img.dtype == np.uint8
    # a ready-made copy of a scikit-image sample is used before scikit-image is asked
    browser.add_image("coins", png.tobytes())
    assert np.array_equal(data.load_image("coins", 32), img)
    with pytest.raises(KeyError):
        browser.add_image("not-a-known-name", png.tobytes())
    with pytest.raises(RuntimeError):
        browser.add_image("boat", b"this is not a picture")


def test_classifier_can_be_trained_once_and_loaded_from_bytes():
    built = browser.train_classifier(samples_per_class=6)
    assert built["features"] == "descriptors_v2" and built["samples"] == 54 and 0 < built["threshold"] <= 1
    browser.load_classifier(built["model"], built["features"], built["threshold"], built["info"])
    status, emb = call("POST", "/api/embed", {"image": "gradient", "mode": "keyed-opt", "key": "pw", "nonce": "ai"})
    call("POST", "/api/attack", {"session": emb["session"], "kind": "global", "name": "jpeg_compression", "params": {"quality": 40}})
    status, res = call("POST", "/api/classify", {"session": emb["session"]})
    assert status == 200 and res["ready"] and len(res["probabilities"]) == 9
    assert abs(sum(p["p"] for p in res["probabilities"]) - 1) < 1e-6
    assert call("GET", "/api/meta")[1]["classifier"]["ready"] is True


LIGHT_PATH = """
import json, sys
for name in {blocked!r}:
    sys.modules[name] = None      # importing any of these now fails
from qwm.web import browser
browser.boot()
def call(method, path, body=None):
    r = json.loads(browser.call(method, path, json.dumps(body) if body is not None else None))
    return r["status"], r.get("json", r.get("base64"))
out = {{}}
status, emb = call("POST", "/api/embed", {{"image": "gradient", "mode": "recovery-dual", "key": "k", "nonce": "abcd1234"}})
out["embed"] = status
sid = emb["session"]
out["local"] = call("POST", "/api/attack", {{"session": sid, "kind": "local", "name": "splice", "seed": 5}})[0]
out["global"] = call("POST", "/api/attack", {{"session": sid, "kind": "global", "name": "jpeg_compression", "params": {{"quality": 60}}, "stack": True}})[0]
status, ver = call("POST", "/api/verify", {{"session": sid}})
out["verify"] = [status, ver["verdict"], "recovered" in ver]
status, chk = call("POST", "/api/check", {{"upload": emb["watermarked"], "key": "k"}})
out["check"] = [status, chk["matches"], chk["verdict"]]
out["meta"] = call("GET", "/api/meta")[0]
out["classify"] = call("POST", "/api/classify", {{"session": sid}})[1]["ready"]
out["block"] = call("POST", "/api/block", {{"session": sid, "row": 0, "col": 0}})
out["ask"] = call("POST", "/api/ask", {{"question": "what is this"}})
out["still_blocked"] = all(sys.modules.get(n) is None for n in {blocked!r})
print(json.dumps(out))
"""


def test_a_local_attack_works_with_no_network_and_no_scikit_image(tmp_path):
    """The donor picture for a splice used to come from a download, with a
    scikit-image sample as the only fallback - so with the mirror unreachable the
    in-browser build answered a splice with 501 "needs install"."""
    blocked = ("qiskit", "qiskit_aer", "matplotlib", "pandas", "sklearn", "scipy", "skimage", "joblib", "pylatexenc", "PIL")
    script = """
import json, pathlib, sys, urllib.request
for name in {blocked!r}:
    sys.modules[name] = None
def no_network(*a, **k):
    raise OSError("no network in this test")
urllib.request.urlopen = no_network          # nothing may be downloaded either
from qwm import data
data.DATA_DIR = pathlib.Path({empty!r})      # and nothing is cached on disk
from qwm.web import browser
browser.boot()
def call(method, path, body=None):
    r = json.loads(browser.call(method, path, json.dumps(body) if body is not None else None))
    return r["status"], r.get("json", r.get("base64"))
status, emb = call("POST", "/api/embed", {{"image": "gradient", "mode": "recovery-dual", "key": "k", "nonce": "abcd1234"}})
sid = emb["session"]
out = {{"embed": status}}
for name in ("splice", "text_overlay", "blackout"):
    out[name] = call("POST", "/api/attack", {{"session": sid, "kind": "local", "name": name, "seed": 5}})[0]
status, ver = call("POST", "/api/verify", {{"session": sid}})
out["verify"] = [status, ver["verdict"]]
print(json.dumps(out))
"""
    proc = subprocess.run(  # noqa: S603 - our own interpreter and our own script
        [sys.executable, "-c", textwrap.dedent(script).format(blocked=blocked, empty=str(tmp_path / "no_images"))],
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["embed"] == 200
    assert out["splice"] == out["text_overlay"] == out["blackout"] == 200, out
    assert out["verify"] == [200, "tampered"]


def test_main_flows_need_only_numpy_and_opencv():
    """Protect, edit, check and repair must run with every heavy library missing (this is the in-browser build)."""
    blocked = ("qiskit", "qiskit_aer", "matplotlib", "pandas", "sklearn", "scipy", "skimage", "joblib", "pylatexenc", "PIL")
    proc = subprocess.run(  # noqa: S603 - our own interpreter and our own script
        [sys.executable, "-c", textwrap.dedent(LIGHT_PATH).format(blocked=blocked)], capture_output=True, text=True, timeout=240
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["embed"] == out["local"] == out["global"] == out["meta"] == 200
    assert out["verify"] == [200, "tampered", True]
    assert out["check"] == [200, True, "authentic"]
    assert out["classify"] is False
    status, msg = out["block"]
    assert status == 501 and "installed app" in msg["error"]
    status, msg = out["ask"]
    assert status == 503 and msg["loading"] is True
    assert out["still_blocked"] is True
