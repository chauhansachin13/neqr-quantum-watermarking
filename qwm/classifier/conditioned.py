"""
Cover-conditioned descriptors for open-set attack detection.

``image_descriptors_v2`` is 162-d, but only 52 of those coordinates describe a
*distortion*.  The other 110 describe the *picture*: 32 histogram bins, the
8x8 thumbnail, mean/std/skew/kurtosis, ``used_levels``, ``hist_spread``, the
six percentiles, ``iqr_95_05`` and ``hist_spike_ratio``.  A forest trained on
twenty-odd covers can use those to recognise *which cover it is looking at* and
then apply cover-specific rules; a cover it has never seen falls outside every
rule, confidence collapses, and a max-probability gate reads that collapse as
"unknown attack" whether or not the attack was unknown.

This module builds a descriptor that keeps the distortion coordinates and
replaces the content ones with two cover-relative views:

``[52 distortion | 52 signed relative difference | 64 anomaly | 64 saturation]``

* **distortion** - ``image_descriptors_v2`` restricted to :data:`DISTORTION_COORDS`.
* **signed relative difference** - the same 52 coordinates compared against a
  *pseudo-cover*: a blind restoration of the suspect image (median then
  Gaussian).  The comparison is ``(v - vp) / (|v| + |vp| + eps)``, which is
  bounded in ``[-1, 1]``, keeps the sign of signed coordinates such as
  ``grad_aniso_hv`` (motion blur at 0 degrees and at 90 degrees must not look
  alike), and is free of a single absolute epsilon deciding coordinates whose
  natural magnitude is far below it.
* **anomaly grid** - an 8x8 grid of mean ``|x - pseudo_cover(x)|`` divided by
  the image-wide mean of the same quantity.  Per-image normalisation is what
  makes this cover-relative: it measures *where* the image departs from its own
  smoothed version relative to how much it departs on average, so a busy cover
  and a flat cover give comparable grids.
* **saturation grid** - the same pooling of ``(x == 0) | (x == 255)``, which is
  what cropping fill, rotation corners and bright text leave behind.  It does
  the thumbnail's job without carrying the thumbnail's content.

:func:`descriptor_views` computes the 162-d vector and the 232-d vector in one
pass (the former is a by-product of the latter), so a study can compare the two
without extracting twice.

scipy is reached only through :func:`image_descriptors_v2`, which imports it
inside the function; nothing here needs more than numpy and OpenCV at import
time.  That keeps the package import light - it does **not** make the descriptor
computable without scipy, and no part of this module claims otherwise.
"""

from __future__ import annotations

import cv2
import numpy as np

from qwm.classifier.features import descriptor_v2_names, image_descriptors_v2

__all__ = [
    "CONDITIONED_VIEWS",
    "cells_from_width",
    "CONTENT_COORDS",
    "DISTORTION_COORDS",
    "EXPECTED_N_DISTORTION",
    "N_DISTORTION",
    "PSEUDO_COVER_KINDS",
    "RELATIVE_EPS",
    "anomaly_grid",
    "conditioned_descriptors",
    "conditioned_length",
    "conditioned_names",
    "descriptor_views",
    "pseudo_cover",
    "view_matrix",
]

#: Names of :func:`descriptor_v2_names` entries that describe the picture rather
#: than a distortion of it.
CONTENT_PREFIXES = ("hist_bin_", "thumb_", "pct_")
CONTENT_EXACT = frozenset(
    {
        "mean",
        "std",
        "skewness",
        "kurtosis",
        "used_levels",
        "hist_spread",
        "iqr_95_05",
        "hist_spike_ratio",
    }
)

#: Pseudo-cover operators.  Only ``"median_gauss"`` has been measured end to end;
#: the other two are provided for ablation and are not used by any default.
PSEUDO_COVER_KINDS = ("median_gauss", "bilateral", "nlmeans")

#: Divide-by-zero guard in the relative difference.  It is deliberately far
#: below every coordinate's resolution: it is a guard, not a scale, so no
#: coordinate's value is decided by it.
RELATIVE_EPS = 1e-9


def _split_v2_coordinates() -> tuple[tuple[int, ...], tuple[int, ...]]:
    distortion, content = [], []
    for i, name in enumerate(descriptor_v2_names()):
        target = content if (name.startswith(CONTENT_PREFIXES) or name in CONTENT_EXACT) else distortion
        target.append(i)
    return tuple(distortion), tuple(content)


DISTORTION_COORDS, CONTENT_COORDS = _split_v2_coordinates()

#: Size of the distortion block, derived from the descriptor names.
N_DISTORTION = len(DISTORTION_COORDS)

#: What :data:`N_DISTORTION` is at the descriptor revision this module was
#: measured on.  ``tests/test_openset.py`` pins the two together, so adding or
#: renaming a descriptor fails a test rather than silently changing the length
#: of every conditioned vector ever written to disk.
EXPECTED_N_DISTORTION = 52


def _as_gray_u8(image: np.ndarray, size: int) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError("expected a 2-D grayscale image")
    if img.shape != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img.astype(np.uint8))


def pseudo_cover(image: np.ndarray, kind: str = "median_gauss") -> np.ndarray:
    """A blind restoration of ``image``, used as a stand-in for the unknown cover.

    The true cover is not available to a forensic tool: the watermark's own
    recovery payload is destroyed by exactly the filtering and re-compression
    the attack classifier exists to recognise, so a reference built from it is
    missing precisely when it is needed.  A smoothed copy of the suspect image
    is the only reference that always exists.
    """
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError("expected a 2-D grayscale image")
    img = np.ascontiguousarray(img.astype(np.uint8))
    if kind == "median_gauss":
        return cv2.GaussianBlur(cv2.medianBlur(img, 3), (3, 3), 0.8)
    if kind == "bilateral":
        return cv2.bilateralFilter(img, 5, 50.0, 5.0)
    if kind == "nlmeans":
        return cv2.fastNlMeansDenoising(img, None, 8.0, 7, 21)
    raise ValueError(f"unknown pseudo-cover kind {kind!r}; expected one of {PSEUDO_COVER_KINDS}")


def _pool(values: np.ndarray, cells: int) -> np.ndarray:
    """Mean-pool a square array into a ``cells x cells`` grid.

    Square only: pooling a non-square array by its first axis would silently
    crop to the top-left square and never look at the rest of the picture.
    :func:`descriptor_views` resizes to ``size x size`` first, so every caller
    in the study is square by construction; this is here for direct callers.
    """
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"expected a square array to pool, got shape {values.shape}")
    side = (values.shape[0] // cells) * cells
    if side < cells:
        raise ValueError(f"an image of {values.shape[0]} px cannot be pooled into {cells} cells")
    step = side // cells
    block = values[:side, :side].reshape(cells, step, cells, step)
    return block.mean(axis=(1, 3))


def anomaly_grid(image: np.ndarray, cells: int = 8, kind: str = "median_gauss") -> np.ndarray:
    """``2 * cells * cells`` values: the per-image-normalised residual grid, then saturation.

    The residual grid is divided by the image-wide mean residual, so it carries
    *where* the image is unusual for itself rather than how textured the cover
    happens to be.
    """
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError("expected a 2-D grayscale image")
    img = np.ascontiguousarray(img.astype(np.uint8))
    residual = np.abs(img.astype(np.float64) - pseudo_cover(img, kind).astype(np.float64))
    grid = _pool(residual, cells) / (residual.mean() + 1e-6)
    saturated = ((img == 0) | (img == 255)).astype(np.float64)
    return np.r_[grid.ravel(), _pool(saturated, cells).ravel()]


def _relative_difference(v: np.ndarray, vp: np.ndarray) -> np.ndarray:
    """``(v - vp) / (|v| + |vp| + eps)``, bounded in ``[-1, 1]``.

    Zero in both inputs maps to exactly zero and the guard epsilon is too small
    to set any coordinate's value.  The property that matters is weaker than
    "flipping ``v`` flips the output" - which is false whenever ``|v| < |vp|``
    and the two share a sign, since the denominator is unsigned - and is simply
    that the *numerator* is signed, so a distortion that moves a coordinate up
    and one that moves it down cannot land on the same value.  A ratio of
    magnitudes cannot express that distinction at all.
    """
    return (v - vp) / (np.abs(v) + np.abs(vp) + RELATIVE_EPS)


def descriptor_views(
    image: np.ndarray,
    size: int = 256,
    cells: int = 8,
    pseudo: str = "median_gauss",
) -> dict[str, np.ndarray]:
    """Both descriptor vectors from one pass over ``image``.

    Returns ``{"descriptors_v2": (162,), "conditioned": (4 * N_DISTORTION_or_grid,)}``.
    The 162-d vector is computed on the way to the conditioned one, so asking
    for both costs nothing beyond the second (pseudo-cover) extraction that the
    conditioned vector needs anyway.
    """
    img = _as_gray_u8(image, size)
    v2 = image_descriptors_v2(img, size).astype(np.float64)
    reference = pseudo_cover(img, pseudo)
    v2p = image_descriptors_v2(reference, size).astype(np.float64)
    # The pseudo-cover of a near-flat image is exactly constant, so its shape
    # moments are 0/0 and come back NaN.  Left alone that NaN propagates into the
    # relative-difference block and the 232-d vector is non-finite where the
    # 162-d vector is clean - the conditioning would be *creating* the defect,
    # and ``_reject_non_finite`` would then abort the whole study on a cover the
    # 162-d path handles fine.  (An earlier version of this comment said the row
    # would be dropped silently; it would not - that check raises and names the
    # coordinate, the family and the cover.  Zero-filling here is still the right
    # answer, but it is trading a loud stop for a defined value, not fixing a
    # silent one.)  A
    # constant reference has no skew and no excess kurtosis, so zero is the
    # value those coordinates are reaching for.  ``v2`` itself is untouched,
    # non-finite coordinates included, so published v2 numbers do not move.
    v2p = np.nan_to_num(v2p, nan=0.0, posinf=0.0, neginf=0.0)
    keep = v2[list(DISTORTION_COORDS)]
    ratio = _relative_difference(keep, v2p[list(DISTORTION_COORDS)])
    grids = anomaly_grid(img, cells, pseudo)
    conditioned = np.concatenate([keep, ratio, grids]).astype(np.float32)
    return {"descriptors_v2": v2.astype(np.float32), "conditioned": conditioned}


def conditioned_descriptors(
    image: np.ndarray,
    size: int = 256,
    cells: int = 8,
    pseudo: str = "median_gauss",
) -> np.ndarray:
    """The cover-conditioned descriptor vector (232-d at the default ``cells``)."""
    return descriptor_views(image, size, cells, pseudo)["conditioned"]


def conditioned_length(cells: int = 8) -> int:
    return 2 * N_DISTORTION + 2 * cells * cells


def conditioned_names(cells: int = 8) -> list[str]:
    """Names of the entries of :func:`conditioned_descriptors`, in order."""
    v2 = descriptor_v2_names()
    kept = [v2[i] for i in DISTORTION_COORDS]
    names = list(kept)
    names += [f"rel_{n}" for n in kept]
    names += [f"anomaly_{r}{c}" for r in range(cells) for c in range(cells)]
    names += [f"saturation_{r}{c}" for r in range(cells) for c in range(cells)]
    return names


def _view_indices(cells: int = 8) -> dict[str, tuple[int, ...]]:
    n = N_DISTORTION
    grid = 2 * cells * cells
    keep = tuple(range(0, n))
    ratio = tuple(range(n, 2 * n))
    grids = tuple(range(2 * n, 2 * n + grid))
    return {
        "keep": keep,
        "keep_ratio": keep + ratio,
        "keep_grid": keep + grids,
        "ratio_grid": ratio + grids,
        "conditioned": keep + ratio + grids,
    }


#: Named column subsets of the conditioned vector, so an ablation selects a view
#: instead of re-extracting features.  The shipped conditioned arm uses
#: ``"conditioned"``, the whole 232-d vector; the other views exist so
#: :func:`qwm.classifier.openset_eval.view_ablation` can price every subset of
#: it on the same folds.
CONDITIONED_VIEWS = _view_indices()


def cells_from_width(width: int) -> int:
    """Recover the grid size from a conditioned matrix's width."""
    grid = int(width) - 2 * N_DISTORTION
    if grid <= 0:
        raise ValueError(f"{width} is narrower than the {2 * N_DISTORTION} distortion and comparison coordinates alone")
    cells = int(round((grid / 2.0) ** 0.5))
    if conditioned_length(cells) != int(width):
        raise ValueError(f"{width} is not the width of a conditioned descriptor with {N_DISTORTION} distortion coordinates")
    return cells


def view_matrix(conditioned: np.ndarray, view: str) -> np.ndarray:
    """Columns of a conditioned feature matrix named by :data:`CONDITIONED_VIEWS`.

    The grid size is read off the matrix width, so a vector built with a
    different ``cells`` is sliced correctly instead of silently mis-sliced.
    """
    matrix = np.asarray(conditioned)
    if matrix.ndim != 2:
        raise ValueError("expected a 2-D feature matrix")
    views = _view_indices(cells_from_width(matrix.shape[1]))
    if view not in views:
        raise ValueError(f"unknown conditioned view {view!r}; expected one of {tuple(views)}")
    return matrix[:, list(views[view])]
