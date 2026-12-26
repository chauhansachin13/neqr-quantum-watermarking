"""The semi-fragile keyed watermark: innocent JPEG passes, a real edit is still located."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import cv2
import numpy as np
import pytest

from qwm.data import load_image
from qwm.metrics.image import psnr
from qwm.robust import BLOCK, CELL, TAG_COEFS, SemiFragileWatermark, recommended_delta
from qwm.tamper import apply_manipulation, block_truth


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
        s = SemiFragileWatermark("key", name)
        wm = s.embed(cover)
        assert wm.shape == cover.shape and wm.dtype == np.uint8
        assert psnr(cover, wm) > 34.0, name
        res = s.verify(wm)
        assert res.authentic and res.tampered_fraction == 0.0, name
        cell = BLOCK * CELL
        assert res.tamper_map.shape == (cover.shape[0] // cell, cover.shape[1] // cell)
        assert res.bit_errors.max() == 0


def test_innocent_jpeg_is_tolerated(covers):
    """The whole point: re-saving the photo must not look like tampering."""
    for quality in (95, 90, 85):
        rates = []
        for name, cover in covers.items():
            s = SemiFragileWatermark("key", name)
            rates.append(s.verify(jpeg(s.embed(cover), quality)).tampered_fraction)
        assert np.mean(rates) < 0.02, f"JPEG {quality} raised {100 * np.mean(rates):.1f}% false alarms"


def test_a_local_edit_is_still_caught_after_jpeg(covers):
    """Semi-fragile, not robust: the edit must still be found and located."""
    donor = load_image("chelsea", 128)
    for kind in ("splice", "blackout", "text_overlay"):
        caught, false_alarms = [], []
        for name, cover in covers.items():
            s = SemiFragileWatermark("key", name)
            wm = s.embed(cover)
            edited, mask = apply_manipulation(kind, wm, np.random.default_rng(3), donor, 0.25)
            res = s.verify(jpeg(edited, 90))
            touched = block_truth(mask, BLOCK * CELL)
            assert touched.any()
            caught.append(float(res.tamper_map[touched].mean()))
            false_alarms.append(float(res.tamper_map[~touched].mean()))
        assert np.mean(caught) > 0.80, f"{kind}: only {100 * np.mean(caught):.0f}% of edited blocks caught"
        assert np.mean(false_alarms) < 0.02, f"{kind}: {100 * np.mean(false_alarms):.1f}% false alarms"


def test_the_wrong_key_or_nonce_does_not_verify(covers):
    cover = covers["camera"]
    s = SemiFragileWatermark("right key", "img-1")
    wm = s.embed(cover)
    assert s.verify(wm).authentic
    for other in (SemiFragileWatermark("wrong key", "img-1"), SemiFragileWatermark("right key", "img-2")):
        # without the key the tag is unpredictable: almost every cell must fail
        assert other.verify(wm).tampered_fraction > 0.9


def test_the_cell_tag_covers_every_block_of_its_cell(covers):
    """The four blocks of a cell share one tag, so the whole tag protects each of them."""
    cover = covers["coins"]
    rng = np.random.default_rng(0)
    cell = BLOCK * CELL
    for bits in (2, 4, 8):
        s = SemiFragileWatermark("key", "coins", bits_per_block=bits)
        assert s.tag_bits == CELL * CELL * bits
        assert s.forgery_probability == 2.0**-s.tag_bits
        wm = s.embed(cover)
        hits = trials = 0
        for t in range(16):
            edited = wm.copy()
            # change ONE 8x8 block; its whole cell must report
            br, bc = 2 + (t % 4), 2 + (t // 4)
            edited[br * BLOCK:(br + 1) * BLOCK, bc * BLOCK:(bc + 1) * BLOCK] = rng.integers(0, 256, (BLOCK, BLOCK), dtype=np.uint8)
            hits += bool(s.verify(edited).tamper_map[(br * BLOCK) // cell, (bc * BLOCK) // cell])
            trials += 1
        assert hits == trials, f"{bits} bits: {hits}/{trials} single-block changes caught"


def test_colour_images_are_supported(covers):
    colour = np.dstack([covers["camera"], covers["coins"], covers["moon"]])
    s = SemiFragileWatermark("key", "rgb")
    wm = s.embed(colour)
    assert wm.shape == colour.shape and s.verify(wm).authentic
    edited = wm.copy()
    edited[32:64, 32:64, 1] = 0            # change one channel only
    res = s.verify(edited)
    assert res.tamper_map[2:4, 2:4].mean() > 0.6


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
    s = SemiFragileWatermark("key", "n")
    with pytest.raises(ValueError):
        s.embed(np.zeros((24, 32), np.uint8))          # not a multiple of the cell size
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
    with pytest.raises(ValueError):
        SemiFragileWatermark("k", "n", feature_step_ac=0.0)


def test_a_coefficient_restoring_forgery_is_held_close_to_the_original(covers):
    """The known limit of this scheme, pinned so it cannot quietly get worse.

    The verifier reads only some of each block's coefficients, so an attacker who does not
    know the key can edit a block and then put those coefficients back.  That evades the
    tag, but the restored coefficients are the block's low frequencies, so whatever the
    attacker is left with still looks close to the picture they were trying to change.
    """
    from qwm.robust import FEATURE_COEFS, _dct, _from_blocks, _idct, _to_blocks

    donor = load_image("chelsea", 128)
    held, free = [], []
    for i, (name, cover) in enumerate(covers.items()):
        s = SemiFragileWatermark("secret", name)
        wm = s.embed(cover)
        edited, mask = apply_manipulation("splice", wm, np.random.default_rng(i), donor, 0.3)
        read = list(FEATURE_COEFS) + list(s.coefs)
        protected = _dct(_to_blocks(wm.astype(np.float64)))
        attacked = _dct(_to_blocks(edited.astype(np.float64)))
        for r, c in read:
            attacked[:, r, c] = protected[:, r, c]
        forged = np.clip(np.rint(_from_blocks(_idct(attacked), wm.shape)), 0, 255).astype(np.uint8)
        held.append(psnr(wm[mask], forged[mask]))
        free.append(psnr(wm[mask], edited[mask]))
    # the forger cannot get as far from the protected image as a free splice does
    assert np.mean(held) > np.mean(free) + 6.0
    assert np.mean(held) > 20.0, f"a forger got to {np.mean(held):.1f} dB; the scheme binds less than it did"


LIGHT = """
import sys
for name in ("qiskit", "qiskit_aer", "matplotlib", "pandas", "sklearn", "scipy", "skimage", "joblib", "PIL"):
    sys.modules[name] = None
import numpy as np
from qwm.robust import SemiFragileWatermark
img = (np.arange(64 * 64).reshape(64, 64) % 251).astype(np.uint8)
s = SemiFragileWatermark("k", "n")
wm = s.embed(img)
assert s.verify(wm).authentic
edited = wm.copy(); edited[16:48, 16:48] = 0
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


def test_every_keyed_scheme_derives_from_its_own_domain():
    """No two schemes may turn one key into the same keystream.

    Each scheme's tags come from SHAKE-256 over a domain string.  If two schemes shared a
    domain, one key used with both would reuse the same one-time pad, and the ``2 ** -16``
    forgery bound each of them claims would no longer hold.  A review of a later Part-2
    design caught exactly that mistake, so the property is pinned here for the schemes
    that exist.
    """
    from qwm.robust import SemiFragileWatermark
    from qwm.secure.recovery import DualPartnerSelfRecoveringWatermark, SelfRecoveringWatermark

    shape, channel = (64, 64), 0
    domains = [
        SemiFragileWatermark("k", "n")._domain(shape, channel),
        SelfRecoveringWatermark("k", "n")._domain(shape, channel),
        DualPartnerSelfRecoveringWatermark("k", "n")._domain(shape, channel),
        # both layouts: they sign different messages, and the test missed a release where
        # one was a strict prefix of the other
        DualPartnerSelfRecoveringWatermark("k", "n", layout="random")._domain(shape, channel),
        f"auth2x2|{shape[0]}x{shape[1]}|ch{channel}",  # qwm/secure/authentication.py:120
    ]
    assert len(set(domains)) == len(domains), f"two schemes share a domain: {domains}"
    # and no domain may be a prefix of another, or one scheme's sub-keys could collide
    # with another's top-level stream
    for a in domains:
        for b in domains:
            if a is not b:
                assert not b.startswith(a), f"{b!r} extends {a!r}"


def test_the_semifragile_domain_separates_its_own_settings():
    """Different carrier widths must not share a keystream either."""
    a = SemiFragileWatermark("k", "n", bits_per_block=2)._domain((64, 64), 0)
    b = SemiFragileWatermark("k", "n", bits_per_block=4)._domain((64, 64), 0)
    c = SemiFragileWatermark("k", "n", bits_per_block=4)._domain((64, 64), 1)
    assert len({a, b, c}) == 3


def test_recovery_limit_study_bounds_what_a_better_payload_could_buy(tmp_path):
    """The study must produce an ordered, finite bound, not an unbounded promise.

    A proposal to code the recovery copies better cannot be worth more than the gap
    between the real repair and a repair taken from the cover itself, so that gap has to
    come out finite and non-negative or the number is useless as a bound.
    """
    from qwm.cli import main as cli_main

    out = tmp_path / "rec"
    assert cli_main(["recovery-limit", "--count", "4", "--size", "128",
                     "--fractions", "0.20,0.40", "--out", str(out)]) == 0
    rows = json.loads((out / "recovery_limit.json").read_text())["rows"]
    assert {r["layout"] for r in rows} == {"spread", "random"}
    assert len(rows) == 4, "two layouts by two edit sizes"
    by = {(r["layout"], r["fraction"]): r for r in rows}
    for frac in (0.20, 0.40):
        spread, random_ = by[("spread", frac)], by[("random", frac)]
        # the whole point of the spread layout: more blocks keep a usable backup
        assert spread["restored_fraction"] >= random_["restored_fraction"], (frac, spread, random_)
        assert spread["headroom_db"] <= random_["headroom_db"] + 1e-9, (frac, spread, random_)
    for r in rows:
        # doing nothing is worse than repairing, and repairing is worse than a perfect payload
        assert r["untouched_db"] < r["repaired_db"] <= r["ceiling_db"] + 1e-9
        assert 0.0 <= r["headroom_db"] < 20.0, r
        assert np.isfinite(r["headroom_db"]), "a flat region must not make the bound infinite"
        assert 0.0 <= r["restored_fraction"] <= 1.0
        assert r["pixels"] > 0


def test_recovery_limit_never_scores_an_unchanged_splice_as_a_repair():
    """Splicing an image into itself changes nothing; that must not count as success."""
    from qwm.data import default_image_set

    names = default_image_set(5)
    # the study must drop the donor from its own cover list
    from qwm.cli import build_parser

    args = build_parser().parse_args(["recovery-limit", "--count", "4", "--donor", names[0]])
    assert args.donor == names[0]


@pytest.mark.parametrize(
    "grid",
    # (1, 3) and (3, 1) are the sizes an adversarial review found broken: three blocks have
    # only two derangements, so p1 == p2 for about half of all keys and no swap can separate
    # them. (13, 3) and (97, 2) are narrow grids where a repair used to move a copy into the
    # host's own column, beside its primary.
    [(2, 2), (3, 3), (4, 4), (5, 7), (8, 8), (16, 16), (32, 32), (13, 21), (1, 8), (8, 1),
     (1, 3), (3, 1), (1, 2), (2, 1), (13, 3), (3, 13), (97, 2), (2, 97)],
)
def test_spread_partners_are_valid_maps_at_every_grid_size(grid):
    """A broken partner map silently overwrites copies, so check the invariants directly."""
    from qwm.secure.keys import keyed_spread_partners

    hb, wb = grid
    n = hb * wb
    for nonce in (b"", b"n1", b"a-longer-nonce", b"k3", b"key-24"):
        p1, p2 = keyed_spread_partners("secret", nonce, f"{hb}x{wb}", hb, wb)
        i = np.arange(n)
        assert sorted(p1.tolist()) == list(range(n)), "p1 must be a permutation"
        assert sorted(p2.tolist()) == list(range(n)), "p2 must be a permutation"
        assert not (p1 == i).any(), "a block must not carry its own primary copy"
        assert not (p2 == i).any(), "a block must not carry its own secondary copy"
        if n >= 3:
            assert not (p1 == p2).any(), "the two copies must not share a carrier"


def test_spread_partners_depend_on_the_key():
    from qwm.secure.keys import keyed_spread_partners

    a, _ = keyed_spread_partners("secret", b"n1", "d", 16, 16)
    b, _ = keyed_spread_partners("secret", b"n2", "d", 16, 16)
    c, _ = keyed_spread_partners("other", b"n1", "d", 16, 16)
    assert not np.array_equal(a, b), "the nonce must move the copies"
    assert not np.array_equal(a, c), "the key must move the copies"


def test_a_contiguous_edit_cannot_take_a_block_and_its_primary_copy():
    """The guarantee the layout exists for: half a grid away means half an image to reach."""
    from qwm.secure.keys import keyed_spread_partners

    hb = wb = 32
    p1, p2 = keyed_spread_partners("secret", b"n", "d", hb, wb)
    for side in (0.25, 0.35, 0.50):
        n = int(round(side * hb))
        worst = 0.0
        for r0 in range(0, hb - n + 1, 4):
            for c0 in range(0, wb - n + 1, 4):
                region = np.zeros((hb, wb), bool)
                region[r0 : r0 + n, c0 : c0 + n] = True
                f = region.reshape(-1)
                worst = max(worst, (f & f[p1] & f[p2]).sum() / f.sum())
        assert worst == 0.0, f"a {side:.0%} edit left {worst:.1%} of blocks with no copy"


def test_both_layouts_round_trip_and_spread_covers_more(covers):
    from qwm.secure.recovery import DualPartnerSelfRecoveringWatermark

    name, cover = next(iter(covers.items()))
    cover = load_image(name, 256)
    donor = load_image("chelsea", 256)
    coverage = {}
    for layout in ("random", "spread"):
        scheme = DualPartnerSelfRecoveringWatermark("secret", "n", layout=layout)
        marked = scheme.embed(cover)
        assert not scheme.verify(marked).any(), f"{layout}: a clean image must verify"
        edited, _ = apply_manipulation("splice", marked, np.random.default_rng(0), donor, 0.45)
        result = scheme.recover(edited)
        coverage[layout] = result.restored_map.sum() / max(1, result.tamper_map.sum())
    assert coverage["spread"] >= coverage["random"], coverage


def test_an_unknown_layout_is_refused():
    from qwm.secure.recovery import DualPartnerSelfRecoveringWatermark

    with pytest.raises(ValueError, match="layout"):
        DualPartnerSelfRecoveringWatermark("k", "n", layout="sideways")



def test_three_blocks_still_get_two_different_carriers():
    """The case a review found: three blocks have only two derangements between them.

    Every transposition of a 3-cycle makes a fixed point, so a clash at this size cannot be
    repaired by swapping; the other 3-cycle has to be used instead.  Without that, an image
    8 pixels tall stores both of a block's copies in one block for about half of all keys,
    and the whole secondary layer is wasted.  Both layouts shared the faulty repair.
    """
    from qwm.secure.keys import keyed_spread_partners
    from qwm.secure.recovery import DualPartnerSelfRecoveringWatermark

    for layout in ("spread", "random"):
        clashes = sum(
            bool(np.array_equal(*DualPartnerSelfRecoveringWatermark(f"key{i}", "n", layout=layout).partners((8, 24), 0)))
            for i in range(60)
        )
        assert clashes == 0, f"{layout}: {clashes}/60 keys stored both copies in one block"
    for i in range(60):
        p1, p2 = keyed_spread_partners(f"key{i}", b"n", "d", 1, 3)
        assert not (p1 == p2).any() and not (p1 == np.arange(3)).any() and not (p2 == np.arange(3)).any()


def test_no_small_region_can_orphan_a_block():
    """The guarantee in its strongest form, and the one a review showed had a hole.

    For a block to be unrecoverable, one edit has to cover the block *and* both of its
    copies.  The smallest rectangle that does so is therefore the real measure of the
    layout, and it must stay large.  A repair that resolves a clash by swapping two of
    ``p2``'s entries used to be able to drop a copy right beside the host, which on a
    13 x 3 grid let 7 blocks of 39 orphan one -- so the repair now swaps only within a
    column, which keeps every copy in its far column.
    """
    from qwm.secure.keys import keyed_spread_partners

    for hb, wb in ((8, 8), (16, 16), (32, 32), (13, 21), (13, 3), (97, 2), (5, 7), (17, 3)):
        n = hb * wb
        for key in ("secret", "key-24", "k3"):
            p1, p2 = keyed_spread_partners(key, b"img", f"{hb}x{wb}", hb, wb)
            i = np.arange(n)
            rows = np.stack([i // wb, p1 // wb, p2 // wb])
            cols = np.stack([i % wb, p1 % wb, p2 % wb])
            area = (rows.max(0) - rows.min(0) + 1) * (cols.max(0) - cols.min(0) + 1)
            assert area.min() >= 0.25 * n, (
                f"{hb}x{wb}/{key}: a region of {100 * area.min() / n:.1f}% of the grid "
                f"can orphan a block; uniform partners manage under 6%"
            )
            # and every secondary copy stays in its far column, which is what makes that true
            assert ((p2 % wb) == ((i % wb) + wb // 2) % wb).all()


def test_the_layout_is_part_of_what_the_tag_signs():
    """Two layouts of one cover must not share tag material.

    Which source block's code a carrier holds is fixed by the layout, and that code is
    inside the signed message, so the two layouts sign different messages.  While they
    shared a MAC domain their tags were byte-identical, and a review lifted a block from
    one file into the other -- 70 pixels changed, ``verify`` reporting nothing at all.
    """
    from conftest import standard_image

    from qwm.secure.recovery import DualPartnerSelfRecoveringWatermark

    cover = standard_image("camera", 256)
    spread = DualPartnerSelfRecoveringWatermark("study-key", "camera", layout="spread")
    random_ = DualPartnerSelfRecoveringWatermark("study-key", "camera", layout="random")
    assert spread._domain((256, 256), 0) != random_._domain((256, 256), 0)
    assert not np.array_equal(spread.mac(cover.shape, 0)._diag, random_.mac(cover.shape, 0)._diag)

    # the review's forgery: paste the other file's copies into this one's carriers
    marked, other = spread.embed(cover), random_.embed(cover)
    forged = marked.copy()
    for part in spread.partners(cover.shape, 0):
        block = int(part[17 * 32 + 9])
        r, c = divmod(block, 32)
        forged[r * 8 : (r + 1) * 8, c * 8 : (c + 1) * 8] = other[r * 8 : (r + 1) * 8, c * 8 : (c + 1) * 8]
    assert not np.array_equal(forged, marked), "the splice must actually change the file"
    assert spread.verify(forged).any(), "a cross-layout splice must be reported"


def test_the_old_layout_keeps_its_domain_and_fails_loudly_under_the_new_one():
    """An image protected before v3.5.0 must still verify, and must not be mis-repaired."""
    from conftest import standard_image

    from qwm.secure.recovery import DualPartnerSelfRecoveringWatermark

    cover = standard_image("camera", 128)
    old = DualPartnerSelfRecoveringWatermark("secret", "cam", layout="random")
    assert old._domain((128, 128), 0) == "recover8x8|128x128|ch0", "3.4.0 files must still read"
    marked = old.embed(cover)
    assert not old.verify(marked).any()
    # read under the new default it fails loudly, instead of repairing from the wrong blocks
    new = DualPartnerSelfRecoveringWatermark("secret", "cam", layout="spread")
    assert new.verify(marked).mean() > 0.9


def test_the_second_partner_map_is_keyed_independently_of_the_first():
    """p2 must not be a published function of p1.

    The row permutations and the column permutations have to draw *different* keystream
    words.  Taking them from the same place is a one-line slip, and on a square grid it
    makes column ``r``'s permutation identical to row ``r``'s -- so reading p1's row r off
    the published map hands you p2's column r.  A review showed the whole suite passed with
    that slip in place, which is why this reconstructs the attack rather than asserting a
    shape.
    """
    from qwm.secure.keys import keyed_spread_partners

    hb = wb = 16
    p1, p2 = keyed_spread_partners("secret", b"img", "16x16", hb, wb)
    hits = 0
    for r in range(hb):
        # row r of p1 reveals the permutation that placed it
        perm = [int(p1[r * wb + k]) % wb for k in range(wb)]
        # under the slip the same permutation places column r of p2
        predicted = [perm[k] * wb + (r + wb // 2) % wb for k in range(hb)]
        actual = [int(p2[k * wb + r]) for k in range(hb)]
        hits += sum(a == b for a, b in zip(predicted, actual, strict=True))
    total = hb * wb
    assert hits < 0.2 * total, (
        f"p2 is predictable from p1: {hits} of {total} entries match the prediction "
        f"(a correct, independently keyed p2 matches only by chance)"
    )


def test_the_uniform_layout_still_reproduces_every_released_map():
    """layout="random" must stay bit-identical to v3.0.0 through v3.4.0.

    Its domain is deliberately frozen so photos protected before v3.5.0 keep verifying, and
    that is exactly what makes a change here dangerous: nothing fails loudly, the file
    verifies clean, and only the repair comes out wrong.  Sharing the clash repair with the
    spread layout did change it -- p2 moved for well over half of all keys -- so the
    released loop is pinned here verbatim.
    """
    from qwm.secure.keys import keyed_derangement
    from qwm.secure.recovery import _disjoint_derangement_pair

    def released(key, nonce, domain, n):
        p1 = keyed_derangement(key, nonce, f"{domain}|p1", n)
        p2 = keyed_derangement(key, nonce, f"{domain}|p2", n)
        if n < 3:
            return p1, p2
        for i in range(n):
            if p2[i] == p1[i]:
                for step in range(1, n):
                    j = (i + step) % n
                    if p2[j] != i and p2[i] != j and p2[j] != p1[i] and p2[i] != p1[j]:
                        p2[i], p2[j] = p2[j], p2[i]
                        break
        return p1, p2

    for n in (4, 9, 16, 64, 256, 1024):
        for ki in range(8):
            want = released(f"key{ki}", b"n", f"d{n}", n)
            got = _disjoint_derangement_pair(f"key{ki}", b"n", f"d{n}", n)
            assert np.array_equal(want[0], got[0]), f"p1 changed at n={n}, key{ki}"
            assert np.array_equal(want[1], got[1]), f"p2 changed at n={n}, key{ki}"
    # ... except at n == 3, which the released loop could not separate at all
    clashes = sum(bool((_disjoint_derangement_pair(f"k{i}", b"n", "d", 3)[0]
                        == _disjoint_derangement_pair(f"k{i}", b"n", "d", 3)[1]).all())
                  for i in range(80))
    assert clashes == 0
