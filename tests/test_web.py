"""Smoke tests of the demo web server (stdlib HTTP server on a free port)."""

import base64
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from qwm.web.server import (
    data_url_bytes,
    from_data_url,
    make_server,
    png_add_text,
    png_read_text,
    to_data_url,
)


@pytest.fixture(scope="module")
def server():
    httpd, app = make_server("127.0.0.1", 0, prepare_classifier=False)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base, app
    httpd.shutdown()
    httpd.server_close()


def _get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.status, r.read()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_data_url_roundtrip():
    img = np.arange(64, dtype=np.uint8).reshape(8, 8)
    assert np.array_equal(from_data_url(to_data_url(img)), img)


def test_static_files_and_traversal(server):
    base, _ = server
    status, body = _get(base + "/")
    assert status == 200 and b"NEQR Quantum Watermarking" in body and b"research-base-paper.pdf" in body
    # the upload-first page: one upload box, the four steps and the five views
    for marker in (b'id="drop"', b'id="stepper"', b'id="view-check"', b'id="view-how"', b'id="view-ask"', b'id="view-lab"'):
        assert marker in body
    for path in ("/style.css", "/app.js", "/inside.js"):
        assert _get(base + path)[0] == 200
    with urllib.request.urlopen(base + "/research-base-paper.pdf", timeout=30) as r:
        assert r.status == 200
        assert r.headers.get("Content-Type") == "application/pdf"
        assert r.read().startswith(b"%PDF-")
    with pytest.raises(urllib.error.HTTPError) as err:
        _get(base + "/../server.py")
    assert err.value.code == 404


def test_meta(server):
    base, _ = server
    status, body = _get(base + "/api/meta")
    meta = json.loads(body)
    assert status == 200 and "camera" in meta["images"] and {"paper", "lsb", "opap", "keyed", "keyed-opt", "recovery", "recovery-dual"}.issubset(meta["modes"])
    status_def, emb_def = _post(base + "/api/embed", {"mode": "recovery-dual"})
    assert status_def == 200 and emb_def["nonce"] in ("airplane", "rocket")


@pytest.mark.parametrize("mode", ["keyed", "recovery", "lsb", "paper"])
def test_embed_attack_verify(server, mode):
    base, _ = server
    status, emb = _post(base + "/api/embed", {"image": "camera", "mode": mode, "key": "k", "nonce": "n"})
    assert status == 200 and emb["metrics"]["psnr"] > 38
    sid = emb["session"]
    status, ver = _post(base + "/api/verify", {"session": sid})
    assert status == 200 and ver["verdict"] == "authentic"
    status, att = _post(base + "/api/attack", {"session": sid, "kind": "local", "name": "blackout", "fraction": 0.2, "seed": 1})
    assert status == 200 and att["changed_pixels"] > 0
    status, ver = _post(base + "/api/verify", {"session": sid})
    assert status == 200
    if mode == "paper":
        assert ver["verdict"] == "authentic"  # the literal rule cannot detect anything (documented)
    else:
        assert ver["verdict"] == "tampered"
    if mode == "recovery":
        assert ver["psnr_recovered"] > ver["psnr_attacked"] + 5


def test_block_endpoint_runs_qiskit_on_a_request_thread(server):
    base, _ = server
    _, emb = _post(base + "/api/embed", {"image": "camera", "mode": "keyed", "key": "k"})
    status, blk = _post(base + "/api/block", {"session": emb["session"], "row": 10, "col": 20})
    assert status == 200
    names = [c["name"] for c in blk["circuits"]]
    assert any("Lean generation" in n for n in names) and blk["neqr"].startswith("data:image/png")
    assert blk["trace"]["watermark"] == [int(b) for b in blk["circuits"][0]["result"].split("Wb ")[1]]


def test_errors_are_json(server):
    base, _ = server
    with urllib.request.urlopen(base + "/api/health") as resp:
        assert resp.status == 200
        health = json.loads(resp.read().decode())
    assert health["status"] == "ok" and "version" in health
    status, body = _post(base + "/api/verify", {"session": "nope"})
    assert status == 400 and "session" in body["error"]
    status, body = _post(base + "/api/embed", {"image": "camera", "mode": "bogus"})
    assert status == 400
    status, body = _post(base + "/api/embed", [])
    assert status == 400 and "JSON object" in body["error"]


def test_png_text_chunk_roundtrip():
    img = np.arange(64, dtype=np.uint8).reshape(8, 8)
    plain = data_url_bytes(to_data_url(img))
    assert png_read_text(plain, "PhotoShield") is None and png_read_text(b"not a png", "PhotoShield") is None
    tagged = png_add_text(plain, "PhotoShield", "hello")
    assert png_read_text(tagged, "PhotoShield") == "hello" and png_read_text(tagged, "Other") is None
    # the extra chunk does not change the picture
    assert np.array_equal(from_data_url(to_data_url(img, {"id": "abc"})), img)
    with pytest.raises(ValueError):
        png_add_text(b"not a png", "k", "v")
    with pytest.raises(ValueError):
        data_url_bytes("no comma here")


def test_sample_photos_and_thumbnails(server):
    base, _ = server
    meta = json.loads(_get(base + "/api/meta")[1])
    names = [s["name"] for s in meta["samples"]]
    assert "coins" in names and all(s["label"] for s in meta["samples"])
    assert not {"lena", "barbara", "astronaut", "woman_blonde", "woman_darkhair"} & set(names)
    with urllib.request.urlopen(base + "/api/sample/coins.png", timeout=30) as r:
        assert r.status == 200 and r.headers.get("Content-Type") == "image/png"
        first = r.read()
    assert first.startswith(b"\x89PNG") and _get(base + "/api/sample/coins.png")[1] == first  # served from the cache
    for bad in ("/api/sample/lena.png", "/api/sample/..%2Fserver.png"):
        with pytest.raises(urllib.error.HTTPError) as err:
            _get(base + bad)
        assert err.value.code == 404


def test_embed_tags_the_protected_photo(server):
    base, _ = server
    _, emb = _post(base + "/api/embed", {"image": "coins", "mode": "recovery-dual", "key": "pw", "nonce": "abcd1234xy"})
    assert emb["photo_id"] == "abcd1234xy" and emb["download_name"] == "photoshield_abcd1234xy.png"
    tag = json.loads(png_read_text(data_url_bytes(emb["watermarked"]), "PhotoShield"))
    # v2 adds the layout, so a photo protected by 3.4.0 (v1, no layout) is still read with
    # the placement it was made with instead of being repaired from the wrong blocks
    assert tag == {"v": 2, "mode": "recovery-dual", "id": "abcd1234xy", "layout": "spread"}
    # an ID that is not safe for a file name, and a mode without a key
    _, odd = _post(base + "/api/embed", {"image": "coins", "mode": "keyed", "key": "pw", "nonce": "my photo/1"})
    assert odd["download_name"] == "photoshield_protected.png"
    _, lsb = _post(base + "/api/embed", {"image": "coins", "mode": "lsb"})
    assert png_read_text(data_url_bytes(lsb["watermarked"]), "PhotoShield") is None


@pytest.mark.parametrize("mode", ["recovery-dual", "recovery", "keyed", "keyed-opt"])
def test_check_a_saved_photo(server, mode):
    base, _ = server
    _, emb = _post(base + "/api/embed", {"image": "coins", "mode": mode, "key": "pw", "nonce": "abcd1234xy"})
    # untouched file: mode and ID come from the text chunk inside the PNG
    status, ok = _post(base + "/api/check", {"upload": emb["watermarked"], "key": "pw"})
    assert status == 200 and ok["verdict"] == "authentic" and ok["matches"] and ok["mode"] == mode and "recovered" not in ok
    # edited in another program: pixels changed, text chunk lost, ID still in the file name
    img = from_data_url(emb["watermarked"]).copy()
    img[60:110, 80:140] = 0
    status, bad = _post(base + "/api/check", {"upload": to_data_url(img), "key": "pw", "filename": "photoshield_abcd1234xy copy.png"})
    assert status == 200 and bad["verdict"] == "tampered" and bad["matches"] and 0 < bad["blocks_failed"] < 0.2 * bad["blocks_total"]
    assert bad["overlay"].startswith("data:image/png") and bad["checked"].startswith("data:image/png")
    if mode.startswith("recovery"):
        assert bad["mode"] == mode and bad["restored_fraction"] > 0.8 and bad["recovered"].startswith("data:image/png")
    else:
        assert bad["mode"] == "keyed" and "recovered" not in bad
    # the result can be passed on to the classifier endpoint
    assert _post(base + "/api/classify", {"session": bad["session"]})[0] == 200
    # wrong password: nothing matches, and no repair is offered
    status, wrong = _post(base + "/api/check", {"upload": to_data_url(img), "key": "other", "photo_id": "abcd1234xy"})
    assert status == 200 and not wrong["matches"] and "recovered" not in wrong


def test_check_asks_for_the_id_and_rejects_bad_files(server):
    base, _ = server
    _, emb = _post(base + "/api/embed", {"image": "coins", "mode": "keyed", "key": "pw", "nonce": "abcd1234xy"})
    stripped = to_data_url(from_data_url(emb["watermarked"]))
    assert _post(base + "/api/check", {"upload": stripped, "key": "pw", "filename": "holiday.png"}) == (200, {"needs_photo_id": True})
    status, typed = _post(base + "/api/check", {"upload": stripped, "key": "pw", "photo_id": "abcd1234xy"})
    assert status == 200 and typed["verdict"] == "authentic"
    # a broken text chunk is ignored
    junk = "data:image/png;base64," + base64.b64encode(png_add_text(data_url_bytes(stripped), "PhotoShield", "[1, 2")).decode()
    assert _post(base + "/api/check", {"upload": junk, "key": "pw"})[1] == {"needs_photo_id": True}
    listy = "data:image/png;base64," + base64.b64encode(png_add_text(data_url_bytes(stripped), "PhotoShield", "[1, 2]")).decode()
    assert _post(base + "/api/check", {"upload": listy, "key": "pw"})[1] == {"needs_photo_id": True}
    status, body = _post(base + "/api/check", {"upload": to_data_url(np.zeros((1500, 1500), np.uint8)), "key": "pw", "photo_id": "abcd"})
    assert status == 400 and "PhotoShield photo" in body["error"]
    status, body = _post(base + "/api/check", {"upload": "data:image/png;base64,aGVsbG8=", "key": "pw"})
    assert status == 400 and "decode" in body["error"]
    assert _post(base + "/api/check", {"key": "pw"})[0] == 400


def test_edits_can_stack(server):
    base, _ = server
    _, emb = _post(base + "/api/embed", {"image": "coins", "mode": "recovery-dual", "key": "pw"})
    sid = emb["session"]
    _, one = _post(base + "/api/attack", {"session": sid, "kind": "local", "name": "blackout", "fraction": 0.15, "seed": 3})
    _, two = _post(base + "/api/attack", {"session": sid, "kind": "local", "name": "text_overlay", "fraction": 0.3, "seed": 9, "stack": True})
    assert two["changed_pixels"] > one["changed_pixels"] > 0
    # without "stack" an edit starts again from the clean protected photo
    _, alone = _post(base + "/api/attack", {"session": sid, "kind": "local", "name": "blackout", "fraction": 0.15, "seed": 3})
    assert alone["changed_pixels"] == one["changed_pixels"]
    _, clean = _post(base + "/api/attack", {"session": sid, "kind": "none"})
    assert clean["changed_pixels"] == 0


def test_a_photo_protected_before_the_layout_change_still_checks_out(server):
    """A v1 file names no layout, so both have to be tried.

    Until v3.5.0 the backup copies went anywhere; now they are spread on purpose.  The two
    placements sign different tags, so a 3.4.0 photo read with the new default reports as
    wholly tampered -- which is why the check endpoint tries the old placement as well.
    Before the layout was part of the tag it instead verified cleanly and then repaired
    itself from the wrong blocks, scoring below leaving the edit alone.
    """
    from qwm.data import load_image
    from qwm.secure.recovery import DualPartnerSelfRecoveringWatermark

    base, _ = server
    cover = load_image("coins", 128)
    old_tag = {"v": 1, "mode": "recovery-dual", "id": "oldphoto12"}
    marked = DualPartnerSelfRecoveringWatermark("pw", "oldphoto12", layout="random").embed(cover)

    status, ok = _post(base + "/api/check", {"upload": to_data_url(marked, old_tag), "key": "pw"})
    assert status == 200 and ok["verdict"] == "authentic" and ok["matches"]

    edited = marked.copy()
    edited[40:70, 40:70] = 0
    status, bad = _post(base + "/api/check", {"upload": to_data_url(edited, old_tag), "key": "pw"})
    assert status == 200 and bad["verdict"] == "tampered" and bad["matches"]
    # the edit is found, not the whole picture -- that is the sign the right layout was used
    assert 0 < bad["blocks_failed"] < 0.3 * bad["blocks_total"]
    assert bad["restored_fraction"] > 0.8
