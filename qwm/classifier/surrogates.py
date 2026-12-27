"""
Surrogate "something else happened" attacks, used to train an explicit
background class.

A max-probability gate has nothing to say about *what* an unknown attack looks
like: it only notices that the known classes disagree.  Giving the model a tenth
"none of these" label lets it learn the appearance of being outside the nine
known classes - but only from the examples it is given, so what goes in the pool
decides what the gate can recognise.

Two rules make the resulting number honest:

1. **Disjoint from the evaluation set.**  None of these families is one of the
   nine known classes (:data:`qwm.attacks.ATTACK_NAMES`) or one of the eight
   reserved evaluation attacks (:data:`qwm.attacks.UNSEEN_ATTACKS`), so the
   attacks the open-set study is scored on stay genuinely never-seen.
   :func:`check_disjoint` asserts it.
2. **Named duplicates.**  Five of the twelve families reproduce a *known* class
   in all but name - CLAHE is adaptive histogram equalisation, uniform noise
   looks like Gaussian noise to every descriptor here, a bright grid looks like
   added text, a shear leaves rotation's black wedges, and blanked blocks look
   like cropping.  Teaching the background class those shapes teaches it to
   claim a known attack, which shows up as a false alarm on real traffic rather
   than as a better unknown detector.  :data:`DUPLICATES_KNOWN_CLASS` records
   which, and :data:`SURROGATE_POOLS` offers a pool without them, so the cost of
   either choice can be measured instead of argued about.

Note what pruning costs: every ``"structure"`` family is a duplicate, so the
pruned pool covers four distortion directions instead of five.  The coverage
matrix is what shows whether that matters.

numpy and OpenCV only.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from qwm.attacks import ATTACK_NAMES, UNSEEN_ATTACKS

__all__ = [
    "DUPLICATES_KNOWN_CLASS",
    "SURROGATE_DIRECTION",
    "SURROGATE_DIRECTIONS",
    "SURROGATE_FAMILIES",
    "SURROGATE_POOLS",
    "apply_surrogate",
    "check_disjoint",
    "pool_names",
    "random_surrogate_params",
]


def _u8(image) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError("expected a 2-D grayscale image")
    if img.dtype != np.uint8:
        img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


# --------------------------------------------------------------------------- #
# smoothing
# --------------------------------------------------------------------------- #
def box_blur(image, kernel: int = 3, **_) -> np.ndarray:
    k = max(2, int(kernel))
    return cv2.blur(_u8(image), (k, k))


def bilateral(image, sigma_color: float = 60.0, **_) -> np.ndarray:
    return cv2.bilateralFilter(_u8(image), 7, float(sigma_color), 7.0)


def nlmeans(image, strength: float = 10.0, **_) -> np.ndarray:
    return cv2.fastNlMeansDenoising(_u8(image), None, float(strength), 7, 21)


# --------------------------------------------------------------------------- #
# resampling
# --------------------------------------------------------------------------- #
def nearest_down(image, factor: float = 0.5, **_) -> np.ndarray:
    """Down- and up-sample with nearest neighbour (blocky, unlike ``rescale``)."""
    img = _u8(image)
    h, w = img.shape
    small = cv2.resize(img, (max(1, int(w * factor)), max(1, int(h * factor))), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


# --------------------------------------------------------------------------- #
# tone
# --------------------------------------------------------------------------- #
def posterize(image, bits: int = 3, **_) -> np.ndarray:
    b = int(np.clip(bits, 1, 7))
    step = 1 << (8 - b)
    return (np.clip(np.rint(_u8(image).astype(np.float64) / step), 0, (1 << b) - 1) * step).astype(np.uint8)


def clahe(image, clip_limit: float = 2.5, **_) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8)).apply(_u8(image))


def vignette(image, strength: float = 0.5, **_) -> np.ndarray:
    img = _u8(image)
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2)
    fade = 1.0 - float(strength) * np.clip(r, 0.0, 1.0) ** 2
    return np.clip(img.astype(np.float64) * fade, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# noise
# --------------------------------------------------------------------------- #
def uniform_noise(image, amplitude: float = 25.0, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = float(amplitude)
    return np.clip(_u8(image).astype(np.float64) + rng.uniform(-a, a, _u8(image).shape), 0, 255).astype(np.uint8)


def poisson_noise(image, scale: float = 20.0, seed: int | None = None) -> np.ndarray:
    """Shot noise: variance grows with intensity, unlike additive Gaussian noise."""
    rng = np.random.default_rng(seed)
    lam = max(1e-3, float(scale))
    z = _u8(image).astype(np.float64) / 255.0 * lam
    return np.clip(rng.poisson(z) / lam * 255.0, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# structure
# --------------------------------------------------------------------------- #
def grid_overlay(image, step: int = 16, value: int = 220, **_) -> np.ndarray:
    out = _u8(image).copy()
    s = max(2, int(step))
    out[::s, :] = int(value)
    out[:, ::s] = int(value)
    return out


def shear(image, amount: float = 0.1, **_) -> np.ndarray:
    img = _u8(image)
    h, w = img.shape
    s = float(amount)
    m = np.array([[1.0, s, -s * h / 2.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def dropout_blocks(image, count: int = 6, block: int = 8, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = _u8(image)
    out = img.copy()
    bs = int(np.clip(block, 2, min(img.shape) - 1))
    for _ in range(int(count)):
        r = int(rng.integers(0, img.shape[0] - bs))
        c = int(rng.integers(0, img.shape[1] - bs))
        out[r : r + bs, c : c + bs] = int(np.mean(img[r : r + bs, c : c + bs]))
    return out


SURROGATE_FAMILIES: dict[str, Callable[..., np.ndarray]] = {
    "box_blur": box_blur,
    "bilateral": bilateral,
    "nlmeans": nlmeans,
    "nearest_down": nearest_down,
    "posterize": posterize,
    "clahe": clahe,
    "vignette": vignette,
    "uniform_noise": uniform_noise,
    "poisson_noise": poisson_noise,
    "grid_overlay": grid_overlay,
    "shear": shear,
    "dropout_blocks": dropout_blocks,
}

#: The distortion direction each family pushes the image along.
SURROGATE_DIRECTION: dict[str, str] = {
    "box_blur": "smooth",
    "bilateral": "smooth",
    "nlmeans": "smooth",
    "nearest_down": "resample",
    "posterize": "tone",
    "clahe": "tone",
    "vignette": "tone",
    "uniform_noise": "noise",
    "poisson_noise": "noise",
    "grid_overlay": "structure",
    "shear": "structure",
    "dropout_blocks": "structure",
}

SURROGATE_DIRECTIONS = ("smooth", "resample", "tone", "noise", "structure")

#: Families that reproduce a known class in effect.  Keeping them in the pool
#: teaches the background class to claim a known attack.
DUPLICATES_KNOWN_CLASS: dict[str, str] = {
    "clahe": "histogram_equalization",
    "uniform_noise": "gaussian_noise",
    "grid_overlay": "text_addition",
    "shear": "rotation",
    "dropout_blocks": "cropping",
}

#: ``"full12"`` is every family; ``"pruned7"`` drops the five that duplicate a
#: known class - which also removes the whole ``"structure"`` direction.
SURROGATE_POOLS: dict[str, tuple[str, ...]] = {
    "full12": tuple(SURROGATE_FAMILIES),
    "pruned7": tuple(n for n in SURROGATE_FAMILIES if n not in DUPLICATES_KNOWN_CLASS),
}

_SEEDED = ("uniform_noise", "poisson_noise", "dropout_blocks")


def pool_names(pool: str = "full12") -> tuple[str, ...]:
    if pool not in SURROGATE_POOLS:
        raise ValueError(f"unknown surrogate pool {pool!r}; expected one of {tuple(SURROGATE_POOLS)}")
    return SURROGATE_POOLS[pool]


def check_disjoint() -> None:
    """Raise if any surrogate name collides with a known or reserved attack."""
    clash = set(SURROGATE_FAMILIES) & (set(ATTACK_NAMES) | set(UNSEEN_ATTACKS))
    if clash:
        raise RuntimeError(f"surrogate families collide with evaluated attacks: {sorted(clash)}")
    missing = set(SURROGATE_FAMILIES) ^ set(SURROGATE_DIRECTION)
    if missing:
        raise RuntimeError(f"every surrogate family needs a direction; mismatched: {sorted(missing)}")


def random_surrogate_params(name: str, rng: np.random.Generator) -> dict:
    """Randomised parameters, over roughly the strength range of the known attacks."""
    if name == "box_blur":
        return {"kernel": int(rng.choice([3, 5]))}
    if name == "bilateral":
        return {"sigma_color": float(rng.uniform(30.0, 90.0))}
    if name == "nlmeans":
        return {"strength": float(rng.uniform(5.0, 15.0))}
    if name == "nearest_down":
        return {"factor": float(rng.uniform(0.35, 0.7))}
    if name == "posterize":
        return {"bits": int(rng.integers(2, 5))}
    if name == "clahe":
        return {"clip_limit": float(rng.uniform(1.5, 4.0))}
    if name == "vignette":
        return {"strength": float(rng.uniform(0.3, 0.8))}
    if name == "uniform_noise":
        return {"amplitude": float(rng.uniform(10.0, 50.0))}
    if name == "poisson_noise":
        return {"scale": float(rng.uniform(8.0, 40.0))}
    if name == "grid_overlay":
        return {"step": int(rng.integers(8, 24)), "value": int(rng.integers(0, 256))}
    if name == "shear":
        return {"amount": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.15))}
    if name == "dropout_blocks":
        return {"count": int(rng.integers(3, 10)), "block": int(rng.integers(4, 12))}
    raise KeyError(f"unknown surrogate family {name!r}")


def apply_surrogate(image, name: str, seed: int | None = None, **params) -> np.ndarray:
    if name not in SURROGATE_FAMILIES:
        raise KeyError(f"unknown surrogate family {name!r}; choose from {list(SURROGATE_FAMILIES)}")
    if name in _SEEDED:
        params["seed"] = seed
    return SURROGATE_FAMILIES[name](image, **params)


def surrogate_overlap(
    cover_names: tuple[str, ...] = ("camera", "moon", "coffee"),
    size: int = 256,
    draws: int = 3,
    top: int = 6,
    seed: int = 0,
) -> list[dict]:
    """How close each surrogate family gets to each reserved family, in effect.

    :func:`check_disjoint` compares *names*, which is necessary and not
    sufficient: ``box_blur`` and ``gaussian_blur`` are different functions with
    different parameters that can still produce nearly the same picture.  The
    study's claim is that what it scores on stays genuinely never-seen, and that
    claim is about images, not identifiers.

    Each draw samples fresh parameters from the same ranges the corpus itself
    draws from (:func:`random_surrogate_params`,
    :func:`qwm.attacks.random_unseen_params`), so this measures the overlap over
    the ranges actually used rather than at one default setting.  Passing a seed
    and relying on it was not enough: seven of the eight reserved families and
    nine of the twelve surrogates ignore it, so every draw was byte-identical
    and ``draws`` did nothing.

    ``margin_db`` is computed **per cover and then averaged**.  Within one cover
    it is the mean PSNR over every (surrogate draw, reserved draw) pair, minus
    the mean PSNR between that same cover and its own reserved outputs.  Both
    terms are means over their own draws, and that symmetry is the whole point.

    **This metric carried a sampling asymmetry three times, each fix
    reproducing it one level down.**  Every version's figures are withdrawn:

    1. A max over covers minus a *mean* over covers.  That hands a transform
       which does nothing about ``+6 dB`` on this pool purely because the best
       cover beats the average one, and the floor grows with the cover count.
    2. Subtraction moved inside the cover, but the surrogate side became a max
       over ``draws ** 2`` surrogate/reserved pairs against a baseline that was
       a max over ``draws``.
    3. The pairing removed that, leaving a max over ``draws`` surrogate draws
       against a baseline with **no pool at all** - the same ``draws``-to-one
       ratio as the version it replaced.  Margins still climbed with ``draws``:
       on a blur fixture the best margin ran ``+5.72 dB`` at one draw to
       ``+47.22`` at eight under version 2 and ``+23.34`` under version 3.

    The lesson, which took three rounds: **a "best over N tries" means nothing
    against a baseline given no tries**, and doing nothing admits none.  So this
    credits the attacker with no parameter search and reports what a surrogate
    family typically achieves.  ``draws`` now only sharpens ``margin_db`` - but
    **not** ``margin_db_worst_cover``, which is a minimum over noisy per-cover
    estimates and so rises as their noise shrinks; see its note below.

    Two guards are needed, each catching what the other cannot.  A surrogate
    that reproduces the cover exactly must score ``0.00``, and that is the only
    guard which catches defect 1, whose floor does not depend on ``draws``.  But
    an identity surrogate's draws are byte-identical, so every max over them
    collapses and it passes defects 2 and 3 verbatim; those need a surrogate
    whose draws genuinely vary.  Both are in the suite.

    Two further defects, found after the metric itself was right, because
    neither lives in the formula:

    4. An attack that is the *identity* on some cover.  ``psnr`` returns a
       ``99 dB`` sentinel for identical images, so one such draw swamps a mean
       of six: ``contrast_stretch`` is ``x -> x`` on ``horse``, and that one
       cover supplied 98 % of the family's published margin.  Such draws are
       dropped and the count is reported in ``draws_dropped_as_no_ops``.
       Recording only the all-draws case was not enough either - a cover whose
       margin rested on one surviving draw of six still reported the full
       ``n_covers`` with nothing to say so.
    5. ``n_covers_above_zero`` compared the *raw* per-cover margin against zero
       where every other field rounds to 2 dp.  ``top_psnr`` means over a 2-D
       array while the baseline means over a 1-D one, so the identity case lands
       1 to 3 ULP either side of zero rather than on it, and 42 of 213 exactly
       tied margins were counted as wins - a row could report "no better than
       doing nothing" and "beats doing nothing on every cover" at once.

    Defects 4 and 5 are also why the guards are what they are.  Neither of the
    two metric guards covers them: removing the no-op filter outright, keeping
    it but dropping its bookkeeping, filtering the surrogate side while leaving
    the baseline over all draws, and counting ties as wins ALL passed the full
    suite until a test was written that puts a no-op draw in deliberately.  That
    third one is this project's recurring sampling asymmetry one level further
    down, and nothing else in the suite can see it.

    A pair whose ``margin_db`` is positive is one where the surrogate family
    typically lands closer to the reserved attack than doing nothing does, so
    the background class has seen something like it.  ``margin_db_worst_cover``
    is the same quantity on the least favourable cover, because a mean over a
    handful of covers can be carried by one of them.  All three reported figures
    are means over the same covers.
    """
    from qwm.attacks import UNSEEN_ATTACKS, apply_unseen_attack, random_unseen_params
    from qwm.data import load_image

    def psnr(a: np.ndarray, b: np.ndarray) -> float:
        mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        return 99.0 if mse < 1e-12 else float(10.0 * np.log10(255.0**2 / mse))

    rng = np.random.default_rng(seed)
    margins: dict[tuple[str, str], list[float]] = {}
    best_abs: dict[tuple[str, str], list[float]] = {}
    clean_ref: dict[str, list[float]] = {name: [] for name in UNSEEN_ATTACKS}
    # (cover, reserved family) -> how many of its ``draws`` the attack left
    # untouched.  Counting only the all-draws case would hide the partial one,
    # where a cover's margin quietly rests on one or two surviving draws while
    # the row still reports the full ``n_covers``.
    skipped_no_ops: dict[tuple[str, str], int] = {}
    for cover_name in cover_names:
        cover = load_image(cover_name, size)
        reserved = {}
        for name in UNSEEN_ATTACKS:
            outs = [
                apply_unseen_attack(cover, name, seed=int(rng.integers(0, 2**31 - 1)), **random_unseen_params(name, rng))
                for _ in range(draws)
            ]
            # An attack that leaves this cover byte-identical has reproduced
            # nothing, so there is nothing for a surrogate to be close to.  Feed
            # it in and ``psnr`` returns its 99 dB sentinel, which is 80 dB above
            # a typical value and swamps the mean: ``contrast_stretch`` is the
            # identity on ``horse`` (its 1st and 99th percentiles are already 0
            # and 255, so the stretch is x -> x), and that one cover supplied
            # 98 % of the published contrast_stretch margin and the whole of its
            # -40.89 dB worst cover.  Dropped, and counted in the result so the
            # drop is visible rather than silent.
            kept = [o for o in outs if not np.array_equal(o, cover)]
            if len(kept) != len(outs):
                skipped_no_ops[(cover_name, name)] = len(outs) - len(kept)
            outs = kept
            if not outs:
                continue
            reserved[name] = outs
            # A mean over the draws, matching the surrogate side below, which is
            # also a mean.  There is nothing to maximise over here: the cover is
            # one fixed image.  So any max on the surrogate side would be a
            # best-of-``draws`` set against a best-of-one, and that is the whole
            # defect this metric has now had three times.
            clean_ref[name].append(float(np.mean([psnr(cover, o) for o in outs])))
        for sname in SURROGATE_FAMILIES:
            souts = [
                apply_surrogate(cover, sname, seed=int(rng.integers(0, 2**31 - 1)), **random_surrogate_params(sname, rng))
                for _ in range(draws)
            ]
            for rname, routs in reserved.items():
                # A plain mean over every (surrogate draw, reserved draw) pair -
                # no max anywhere, because the baseline above has no max either.
                #
                # This metric carried a sampling asymmetry three times running,
                # each fix reproducing it one level down.  First a max over
                # covers minus a mean over covers.  Then, when the subtraction
                # moved inside the cover, a max over ``draws ** 2`` surrogate/
                # reserved pairs minus a max over ``draws``.  Then, when the
                # pairing removed that, a max over ``draws`` surrogate draws
                # minus a baseline with no pool at all - the SAME ``draws``-to-one
                # ratio as the version it replaced, so margins still climbed with
                # ``draws`` (gaussian_blur's worst-cover margin ran +0.56 dB at
                # one draw to +10.19 at twelve).
                #
                # The lesson that took three rounds: a "best over N tries" is
                # only meaningful against a baseline given the same N tries, and
                # doing nothing admits no tries.  So this credits the attacker
                # with no parameter search and reports what a surrogate family
                # typically achieves.  ``draws`` now only sharpens ``margin_db``
                # - but NOT ``margin_db_worst_cover``, which is a minimum over
                # per-cover estimates and so rises as their noise shrinks.
                top_psnr = float(np.mean([[psnr(s, r) for s in souts] for r in routs]))
                key = (sname, rname)
                # the subtraction happens inside this cover, never across covers
                margins.setdefault(key, []).append(top_psnr - clean_ref[rname][-1])
                best_abs.setdefault(key, []).append(top_psnr)

    # Only families that survived on at least one cover.  Taking the mean of an
    # empty list gives nan and two RuntimeWarnings, which a single-cover call on
    # ``horse`` reaches today: contrast_stretch is the identity there, so its
    # list is empty.  No row exists for such a family, so the nan was unused -
    # but it printed into the study's console, and CI does not escalate it.
    baseline = {k: float(np.mean(v)) for k, v in clean_ref.items() if v}
    rows = [
        {
            "surrogate": s,
            "reserved": r,
            # a mean over every (surrogate draw, reserved draw) pair.  Named
            # ``best_psnr_db`` until the metric stopped taking a best of
            # anything, which understated the pool's actual best by up to 8 dB
            # under a field name that promised the opposite.
            "mean_psnr_db": round(float(np.mean(best_abs[(s, r)])), 2),
            "clean_vs_reserved_db": round(baseline[r], 2),
            "margin_db": round(float(np.mean(v)), 2),
            # The minimum of ``n_covers`` noisy per-cover estimates, so it is
            # biased low and the bias shrinks as ``draws`` rises - unlike
            # ``margin_db``, which is draws-independent.  Measured on the
            # published pool, gaussian_blur's worst cover runs +0.56 dB at one
            # draw to +6.84 at twelve while its mean margin stays at +9.5 +- 0.3.
            # So read this with ``margin_db_cover_spread`` beside it, and treat
            # "clears zero on every cover" as a statement at the published
            # ``draws``, not a draws-free fact.
            "margin_db_worst_cover": round(float(np.min(v)), 2),
            # ddof=1, matching every published +- in this project.  ``None``
            # rather than 0.0 on a single cover: a spread of zero reads as
            # "every cover agrees" where the honest answer is undefined.
            "margin_db_cover_spread": round(float(np.std(v, ddof=1)), 2) if len(v) > 1 else None,
            # the ROUNDED margin, matching the published figures and the
            # ``margin_db_worst_cover > 0`` test in studies.py.  On the raw value
            # an identity surrogate scores +1 to +3 ULP rather than exactly zero
            # - ``top_psnr`` means over a 2-D array where the baseline means over
            # a 1-D one - so 42 of 213 exactly-tied margins counted as wins, and
            # a row could report "no better than doing nothing" and "beats doing
            # nothing on every cover" at once.
            "n_covers_above_zero": int(sum(round(x, 2) > 0 for x in v)),
            "n_covers": len(v),
        }
        for (s, r), v in margins.items()
    ]
    rows.sort(key=lambda d: -d["margin_db"])
    # Always emitted, so a consumer need not guess whether the key is there.
    for row in rows:
        row["draws_dropped_as_no_ops"] = {
            c: n for (c, r), n in sorted(skipped_no_ops.items()) if r == row["reserved"]
        }
        row["covers_where_the_attack_was_a_no_op"] = sorted(
            c for (c, r), n in skipped_no_ops.items() if r == row["reserved"] and n == draws
        )
    return rows[:top]
