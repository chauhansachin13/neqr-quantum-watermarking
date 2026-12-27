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

    ``margin_db`` is computed **per cover and then averaged**: for each cover it
    is the best PSNR between a surrogate output and a reserved output, minus the
    best PSNR between that same cover and its own reserved outputs.  Doing the
    subtraction inside the cover matters.  An earlier version took the best over
    covers and subtracted the *mean* over covers, which hands a transform that
    does nothing a margin of about ``+6 dB`` on this pool purely because the best
    cover beats the average one - a floor that grows with the cover count and
    says nothing about similarity.  With the subtraction inside the cover, a
    surrogate that reproduces the cover exactly scores ``0.00``.

    A pair whose ``margin_db`` is positive is one where the surrogate lands
    closer to the reserved attack than doing nothing does, so the background
    class has seen something like it.  ``margin_db_worst_cover`` is the same
    quantity on the least favourable cover, because a mean over a handful of
    covers can be carried by one of them.  All three reported figures are means
    over the same covers, so they stay coherent with each other: mixing a max
    over covers with a mean over covers is what put the floor there to begin
    with.  Published with the study rather than asserted away.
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
    for cover_name in cover_names:
        cover = load_image(cover_name, size)
        reserved = {}
        for name in UNSEEN_ATTACKS:
            outs = [
                apply_unseen_attack(cover, name, seed=int(rng.integers(0, 2**31 - 1)), **random_unseen_params(name, rng))
                for _ in range(draws)
            ]
            reserved[name] = outs
            # the mean over draws, not the max: the surrogate side below is a max
            # over the surrogate draws for *each* reserved image, so a max here
            # too would compare a max over draws with a max over draws x draws
            clean_ref[name].append(float(np.mean([psnr(cover, o) for o in outs])))
        for sname in SURROGATE_FAMILIES:
            souts = [
                apply_surrogate(cover, sname, seed=int(rng.integers(0, 2**31 - 1)), **random_surrogate_params(sname, rng))
                for _ in range(draws)
            ]
            for rname, routs in reserved.items():
                # Pair each reserved draw with the best surrogate draw for *that*
                # image, then average.  Taking one max over every (surrogate,
                # reserved) pair instead would be a max over ``draws ** 2``
                # samples set against a baseline that is a max over ``draws``,
                # and that asymmetry grows with ``draws`` - a second floor of
                # the same kind as the max-vs-mean one this metric already had.
                # Paired this way an identity surrogate still scores exactly
                # 0.00 whatever ``draws`` is, because each of its draws equals
                # the cover and so matches the baseline term exactly.
                top_psnr = float(np.mean([max(psnr(s, r) for s in souts) for r in routs]))
                key = (sname, rname)
                # the subtraction happens inside this cover, never across covers
                margins.setdefault(key, []).append(top_psnr - clean_ref[rname][-1])
                best_abs.setdefault(key, []).append(top_psnr)

    baseline = {k: float(np.mean(v)) for k, v in clean_ref.items()}
    rows = [
        {
            "surrogate": s,
            "reserved": r,
            "best_psnr_db": round(float(np.mean(best_abs[(s, r)])), 2),
            "clean_vs_reserved_db": round(baseline[r], 2),
            "margin_db": round(float(np.mean(v)), 2),
            "margin_db_worst_cover": round(float(np.min(v)), 2),
            "n_covers": len(v),
        }
        for (s, r), v in margins.items()
    ]
    rows.sort(key=lambda d: -d["margin_db"])
    return rows[:top]
