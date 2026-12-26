"""The semi-fragile keyed watermark: innocent JPEG passes, a real edit is still located."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import cv2
import numpy as np
import pytest

from qwm.data import load_image
from qwm.metrics.image import psnr
from qwm.robust import BLOCK, TAG_COEFS, SemiFragileWatermark, recommended_delta
from qwm.tamper import apply_manipulation


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    assert ok
    flag = cv2.IMREAD_COLOR if img.ndim == 3 else cv2.IMREAD_GRAYSCALE
    out = cv2.imdecode(buf, flag)
    return out


@pytest.fixture(scope="module")
def covers():
    return {n: load_image(n, 128) for n in ("camera", "coins", "moon", "clock")}


def test_embedding_is_invisible_and_verifies_clean(covers):
    for name, cover in covers.items():
        s = SemiFragileWatermark("key", name, bits_per_block=4, delta=12.0)
        wm = s.embed(cover)
        assert wm.shape == cover.shape and wm.dtype == np.uint8
        assert psnr(cover, wm) > 34.0, name
        res = s.verify(wm)
        assert res.authentic and res.tampered_fraction == 0.0, name
        assert res.tamper_map.shape == (cover.shape[0] // BLOCK, cover.shape[1] // BLOCK)
        assert res.bit_errors.max() == 0


def test_innocent_jpeg_is_tolerated(covers):
    """The whole point: re-saving the photo must not look like tampering."""
    for quality in (95, 90, 85):
        rates = []
        for name, cover in covers.items():
            s = SemiFragileWatermark("key", name, bits_per_block=4, delta=12.0)
            rates.append(s.verify(jpeg(s.embed(cover), quality)).tampered_fraction)
        assert np.mean(rates) < 0.02, f"JPEG {quality} raised {100 * np.mean(rates):.1f}% false alarms"


def test_a_local_edit_is_still_caught_after_jpeg(covers):
    """Semi-fragile, not robust: the edit must still be found and located."""
    donor = load_image("baboon", 128)
    for kind in ("splice", "blackout", "text_overlay"):
        caught, false_alarms = [], []
        for name, cover in covers.items():
            s = SemiFragileWatermark("key", name, bits_per_block=4, delta=12.0)
            wm = s.embed(cover)
            edited, mask = apply_manipulation(kind, wm, np.random.default_rng(3), donor, 0.25)
            res = s.verify(jpeg(edited, 90))
            grid = mask.reshape(mask.shape[0] // BLOCK, BLOCK, mask.shape[1] // BLOCK, BLOCK)
            touched = grid.swapaxes(1, 2).any(axis=(2, 3))
            assert touched.any()
            caught.append(float(res.tamper_map[touched].mean()))
            false_alarms.append(float(res.tamper_map[~touched].mean()))
        assert np.mean(caught) > 0.80, f"{kind}: only {100 * np.mean(caught):.0f}% of edited blocks caught"
        assert np.mean(false_alarms) < 0.02, f"{kind}: {100 * np.mean(false_alarms):.1f}% false alarms"


def test_the_wrong_key_or_nonce_does_not_verify(covers):
    cover = covers["camera"]
    s = SemiFragileWatermark("right key", "img-1", bits_per_block=8, delta=12.0)
    wm = s.embed(cover)
    assert s.verify(wm).authentic
    for other in (SemiFragileWatermark("wrong key", "img-1", bits_per_block=8, delta=12.0),
                  SemiFragileWatermark("right key", "img-2", bits_per_block=8, delta=12.0)):
        # without the key the tag is unpredictable: almost every block must fail
        assert other.verify(wm).tampered_fraction > 0.9


def test_more_bits_mean_a_smaller_chance_of_missing_a_changed_block(covers):
    cover = covers["coins"]
    rng = np.random.default_rng(0)
    for bits in (1, 4, 8):
        s = SemiFragileWatermark("key", "coins", bits_per_block=bits, delta=12.0)
        assert s.forgery_probability == 2.0**-bits
        wm = s.embed(cover)
        # replace one block with unrelated content and see whether that block is flagged
        hits = 0
        trials = 40
        for t in range(trials):
            edited = wm.copy()
            r, c = 3 + (t % 5), 2 + (t // 5)
            edited[r * BLOCK:(r + 1) * BLOCK, c * BLOCK:(c + 1) * BLOCK] = rng.integers(0, 256, (BLOCK, BLOCK), dtype=np.uint8)
            hits += bool(s.verify(edited).tamper_map[r, c])
        rate = hits / trials
        assert rate >= min(0.75, 1 - 2.0**-bits - 0.15), f"{bits} bits caught only {100 * rate:.0f}%"


def test_colour_images_are_supported(covers):
    colour = np.dstack([covers["camera"], covers["coins"], covers["moon"]])
    s = SemiFragileWatermark("key", "rgb", bits_per_block=4, delta=12.0)
    wm = s.embed(colour)
    assert wm.shape == colour.shape and s.verify(wm).authentic
    edited = wm.copy()
    edited[16:48, 16:48, 1] = 0            # change one channel only
    res = s.verify(edited)
    assert res.tamper_map[2:6, 2:6].mean() > 0.6


def test_recommended_delta_grows_as_the_design_quality_drops():
    assert recommended_delta(95) < recommended_delta(90) < recommended_delta(75)
    assert recommended_delta(90) > 0
    # fewer bits use lower frequencies, which JPEG keeps more finely, so a smaller step is enough
    assert recommended_delta(90, 4) <= recommended_delta(90, 12)
    with pytest.raises(ValueError):
        recommended_delta(0)
    with pytest.raises(ValueError):
        recommended_delta(90, 0)


def test_bad_input_is_refused(covers):
    s = SemiFragileWatermark("key", "n", bits_per_block=4, delta=12.0)
    with pytest.raises(ValueError):
        s.embed(np.zeros((30, 32), np.uint8))          # not a multiple of the block size
    with pytest.raises(ValueError):
        s.embed(np.zeros((32, 32, 2), np.uint8))       # not grey and not 3-channel
    with pytest.raises(ValueError):
        SemiFragileWatermark("k", "n", bits_per_block=0)
    with pytest.raises(ValueError):
        SemiFragileWatermark("k", "n", bits_per_block=len(TAG_COEFS) + 1)
    with pytest.raises(ValueError):
        SemiFragileWatermark("k", "n", delta=0.0)
    with pytest.raises(ValueError):
        SemiFragileWatermark("k", "n", feature_step=0.0)


LIGHT = """
import sys
for name in ("qiskit", "qiskit_aer", "matplotlib", "pandas", "sklearn", "scipy", "skimage", "joblib", "PIL"):
    sys.modules[name] = None
import numpy as np
from qwm.robust import SemiFragileWatermark
img = (np.arange(64 * 64).reshape(64, 64) % 251).astype(np.uint8)
s = SemiFragileWatermark("k", "n", bits_per_block=4, delta=12.0)
wm = s.embed(img)
assert s.verify(wm).authentic
edited = wm.copy(); edited[8:24, 8:24] = 0
assert s.verify(edited).tamper_map.any()
print("OK")
"""


def test_runs_on_the_light_path_without_the_heavy_libraries():
    """Protecting and checking must keep working with only numpy (the browser build)."""
    proc = subprocess.run(  # noqa: S603 - our own interpreter and our own script
        [sys.executable, "-c", textwrap.dedent(LIGHT)], capture_output=True, text=True, timeout=240
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().endswith("OK")
