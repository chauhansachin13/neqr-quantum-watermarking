"""
An open-set evaluation protocol that can see its own failure.

The protocol this replaces could not.  Three defects, all confirmed in the code:

* ``qwm/studies.py`` built the unseen-attack set from **all** covers
  (``unseen_attack_samples(covers, ...)``) and scored it against a forest fitted
  on ``splits["random"]`` - a stratified 80:20 split in which every cover appears
  in training.  So the headline open-set figure had no held-out cover at all,
  which is worse than the "mostly training cover" it was first described as.
  (``splits["cover_disjoint"]`` is a separate arm with its own, much lower,
  published number.)
* ``qwm/classifier/benchmark.py::open_set_evaluation`` read the threshold off
  the test fold.  That number is not available at deployment time, and it pins
  the false-flag rate to its nominal value by construction, which is what hides
  how calibration transfers.  Which way it then moves the reported *rejection*
  rate is not systematic: on the shipped pool the oracle threshold sits below the
  honestly calibrated one in 16 of 25 arm-folds and far above it on fold 0, so
  the mean difference is a wash.  An earlier version of this docstring read a
  direction off one run and stated it as the defect; the defect is the pinning.
* ``benchmark_splits`` took ``next(sgkf.split(...))``: one fold of five, so the
  cover-disjoint arm rested on a fifth of the covers with no error bar.  This
  applies to that arm, not to the headline figure above it.

What this module does instead:

**Three disjoint cover groups per fold.**  Covers are split five ways; the
held-out group is the test group; a contiguous quarter of the remainder,
rotated by the fold index, becomes the calibration group, so the calibration
duty walks the pool instead of landing on the same covers every time.  Knowns
from the fit group train the model, knowns from the calibration group set the
threshold, knowns from the test group measure the false-flag rate, surrogates
from the fit group train the background class, and the eight reserved attacks
are drawn only from test-group covers.  :func:`dual_holdout_splits` asserts all
of it.

**Five folds, and statistics resampled at the fold.**  The eight reserved
families within one fold share a model, a threshold and a known test set - only
the unknown set changes - so they are a *reporting* axis, not forty independent
trials, and the realised false-flag rate is literally identical across them.
What pooling them would buy is a p-value that cannot be earned: with five
paired folds the smallest two-sided signed-rank p is 0.0625, so no threshold
below that is reachable however large the effect.  (Measured on this study's own
data, pooling the 40 cells narrows the resampled range of the *headline*
comparison by about a sixth on AUROC and a third on the flagged share.  An
earlier version of this paragraph gave "essentially unchanged" and "about 13 %",
which is the average over the four comparison arms and understates the headline
by roughly 2.5x.  Either way the objection to pooling is not the size of that
effect, it is that pooling claims independence the design does not have.)  :func:`cluster_bootstrap` resamples folds, reports an exact
signed-rank p, and explains why the range it prints is not a confidence
interval.

**One oracle number, labelled.**  The ``tpr_at_fpr`` column is read at a
threshold taken from the *test* knowns - the same operation listed above as the
old protocol's second defect.  It is kept because it is the standard way to
compare two score distributions at one operating point, as a point on the ROC
curve rather than a deployable setting, and it is always published beside
``flagged_at_tau``, which uses the honestly calibrated threshold.  Any sentence
quoting the first without the second would be the old defect again.

**Both halves of the operating point.**  A flagged share means nothing without
the false-flag rate it was bought at, so every row carries the pair, at the
calibrated threshold *and* at a threshold matched to 5 % on the test knowns.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from qwm.attacks import (
    ATTACK_NAMES,
    UNSEEN_ATTACKS,
    apply_attack,
    apply_unseen_attack,
    random_attack_params,
    random_unseen_params,
)
from qwm.classifier.conditioned import conditioned_length, descriptor_views
from qwm.classifier.dataset import augment_cover
from qwm.classifier.features import descriptor_v2_names
from qwm.classifier.surrogates import (
    SURROGATE_DIRECTION,
    apply_surrogate,
    check_disjoint,
    pool_names,
    random_surrogate_params,
)

__all__ = [
    "METHOD_SPECS",
    "OpenSetData",
    "OpenSetSplit",
    "build_open_set_data",
    "cluster_bootstrap",
    "coverage_matrix",
    "dual_holdout_splits",
    "eta_squared_by_cover",
    "fusion_ablation",
    "method_matrix",
    "open_set_metrics",
    "per_known_false_flag",
    "run_open_set_study",
    "view_ablation",
]

KNOWN, SURROGATE, UNKNOWN = "known", "surrogate", "unknown"

#: ``name -> (feature matrix, column view, detector, surrogate pool)``.  The
#: first four are the 2x2 ablation of the two changes this item makes; the fifth
#: measures what pruning the duplicate surrogates costs.
#:
#: The conditioned arms use the whole 232-d vector.  :func:`view_ablation`
#: measures every subset of it on the same folds, and the top three - the full
#: vector, ``ratio_grid`` and ``keep_grid`` - are separated by less than the
#: spread between folds, so the full vector is shipped because it is the
#: superset, not because five folds chose it.
METHOD_SPECS: dict[str, dict] = {
    "maxprob_v2": {"matrix": "descriptors_v2", "view": None, "detector": "maxprob", "pool": None},
    "maxprob_conditioned": {"matrix": "conditioned", "view": "conditioned", "detector": "maxprob", "pool": None},
    "background_v2": {"matrix": "descriptors_v2", "view": None, "detector": "background", "pool": "full12"},
    "background_conditioned": {"matrix": "conditioned", "view": "conditioned", "detector": "background", "pool": "full12"},
    "background_conditioned_pruned": {"matrix": "conditioned", "view": "conditioned", "detector": "background", "pool": "pruned7"},
}

DEFAULT_METHODS = tuple(METHOD_SPECS)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class OpenSetData:
    """Every image generated once; every feature view computed from it.

    ``features`` holds both descriptor vectors, as
    :class:`qwm.classifier.benchmark.BenchmarkData` already does, because the
    162-d vector is *not* a subvector of the conditioned one - the content
    coordinates are removed by construction - so a baseline arm that is not
    stored cannot be computed later.
    """

    y: np.ndarray  # 0..8 for knowns, -1 for surrogate and reserved-unknown rows
    groups: np.ndarray  # cover index
    kind: np.ndarray  # known | surrogate | unknown
    family: np.ndarray  # attack / surrogate name
    features: dict[str, np.ndarray]
    size: int
    cover_names: tuple[str, ...] = ()
    counts: dict[str, int] = field(default_factory=dict)
    build_time_s: float = 0.0

    @property
    def n_covers(self) -> int:
        return int(len(np.unique(self.groups)))

    def mask(self, kind: str) -> np.ndarray:
        return self.kind == kind

    def save(self, path) -> Path:
        # np.savez_compressed appends .npz when the name lacks it, so returning
        # the argument unchanged would hand back a path that does not exist and
        # break the obvious round trip OpenSetData.load(data.save(p)).
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(path.suffix + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            y=self.y,
            groups=self.groups,
            kind=self.kind,
            family=self.family,
            size=self.size,
            cover_names=np.asarray(self.cover_names),
            **{f"X_{k}": v for k, v in self.features.items()},
        )
        return path

    @classmethod
    def load(cls, path) -> OpenSetData:
        blob = np.load(path, allow_pickle=False)
        features = {k[2:]: blob[k] for k in blob.files if k.startswith("X_")}
        return cls(
            y=blob["y"],
            groups=blob["groups"],
            kind=blob["kind"].astype(str),
            family=blob["family"].astype(str),
            features=features,
            size=int(blob["size"]),
            cover_names=tuple(blob["cover_names"].astype(str).tolist()),
        )


def _samples_for_cover(
    cover: np.ndarray,
    cover_index: int,
    per_class: int,
    per_surrogate: int,
    per_unknown: int,
    size: int,
    mode: str,
    surrogates: tuple[str, ...],
    seed: int,
    cells: int,
) -> dict:
    """Generate and featurise every sample of one cover (one parallel task)."""
    from qwm.watermark.embedding import embed_image

    rng = np.random.default_rng(seed)
    rows: list[tuple[int, str, str]] = []
    v2: list[np.ndarray] = []
    cond: list[np.ndarray] = []

    def take(label: int, kind: str, name: str, attacked: np.ndarray) -> None:
        views = descriptor_views(attacked, size, cells)
        v2.append(views["descriptors_v2"])
        cond.append(views["conditioned"])
        rows.append((label, kind, name))

    for label, name in enumerate(ATTACK_NAMES):
        for _ in range(per_class):
            base = augment_cover(cover, rng, size)
            watermarked, _ = embed_image(base, mode=mode)
            attacked = apply_attack(watermarked, name, seed=int(rng.integers(0, 2**31 - 1)), **random_attack_params(name, rng))
            take(label, KNOWN, name, attacked)
    for name in surrogates:
        for _ in range(per_surrogate):
            base = augment_cover(cover, rng, size)
            watermarked, _ = embed_image(base, mode=mode)
            attacked = apply_surrogate(watermarked, name, seed=int(rng.integers(0, 2**31 - 1)), **random_surrogate_params(name, rng))
            take(-1, SURROGATE, name, attacked)
    for name in UNSEEN_ATTACKS:
        for _ in range(per_unknown):
            base = augment_cover(cover, rng, size)
            watermarked, _ = embed_image(base, mode=mode)
            attacked = apply_unseen_attack(watermarked, name, seed=int(rng.integers(0, 2**31 - 1)), **random_unseen_params(name, rng))
            take(-1, UNKNOWN, name, attacked)

    return {
        "cover": cover_index,
        "y": np.asarray([r[0] for r in rows], dtype=np.int64),
        "kind": np.asarray([r[1] for r in rows]),
        "family": np.asarray([r[2] for r in rows]),
        "descriptors_v2": np.asarray(v2, dtype=np.float32),
        "conditioned": np.asarray(cond, dtype=np.float32),
    }


def build_open_set_data(
    cover_names: list[str] | None = None,
    per_class: int = 12,
    per_surrogate: int = 6,
    per_unknown: int = 6,
    size: int = 256,
    mode: str = "lsb",
    seed: int = 42,
    cells: int = 8,
    n_jobs: int | None = None,
    verbose: bool = False,
) -> OpenSetData:
    """Generate the whole open-set corpus, cover-balanced, and featurise it twice.

    Unlike :func:`qwm.classifier.dataset.iter_attacked_samples`, which draws the
    cover at random per sample, every cover contributes the same number of
    samples of every class.  A grouped protocol needs that: with random draws the
    per-(cover, class) count is uncontrolled, so a fold can be short of a class.
    """
    from qwm.data import load_image

    check_disjoint()
    if min(per_class, per_surrogate, per_unknown) < 1:
        raise ValueError("per_class, per_surrogate and per_unknown must all be at least 1")
    if size < 8 * cells:
        raise ValueError(f"size {size} is too small for a {cells}x{cells} grid")
    if cover_names is None:
        cover_names = default_cover_names()
    covers = [load_image(n, size) for n in cover_names]
    if len(covers) < 5:
        raise ValueError(f"the protocol needs at least 5 covers for 5 cover folds, got {len(covers)}")
    surrogates = pool_names("full12")

    t0 = time.perf_counter()
    jobs = [
        (cover, i, per_class, per_surrogate, per_unknown, size, mode, surrogates, seed + 1000 * i, cells)
        for i, cover in enumerate(covers)
    ]
    if n_jobs is not None and n_jobs != 1:
        from joblib import Parallel, delayed

        parts = Parallel(n_jobs=n_jobs, verbose=5 if verbose else 0)(delayed(_samples_for_cover)(*j) for j in jobs)
    else:
        parts = []
        for j in jobs:
            parts.append(_samples_for_cover(*j))
            if verbose:
                print(f"  cover {j[1] + 1}/{len(jobs)} ({cover_names[j[1]]})")

    groups = np.concatenate([np.full(len(p["y"]), p["cover"], dtype=np.int64) for p in parts])
    data = OpenSetData(
        y=np.concatenate([p["y"] for p in parts]),
        groups=groups,
        kind=np.concatenate([p["kind"] for p in parts]),
        family=np.concatenate([p["family"] for p in parts]),
        features={
            "descriptors_v2": np.concatenate([p["descriptors_v2"] for p in parts]),
            "conditioned": np.concatenate([p["conditioned"] for p in parts]),
        },
        size=size,
        cover_names=tuple(cover_names),
        build_time_s=time.perf_counter() - t0,
    )
    data.counts = {
        "images": int(len(data.y)),
        "known": int(data.mask(KNOWN).sum()),
        "surrogate": int(data.mask(SURROGATE).sum()),
        "unknown": int(data.mask(UNKNOWN).sum()),
        "covers": data.n_covers,
        "per_class": int(per_class),
        "per_surrogate": int(per_surrogate),
        "per_unknown": int(per_unknown),
    }
    expected = {"descriptors_v2": len(descriptor_v2_names()), "conditioned": conditioned_length(cells)}
    for key, width in expected.items():
        if data.features[key].shape[1] != width:
            raise RuntimeError(f"feature view {key!r} is {data.features[key].shape[1]}-d, expected {width}-d")
    _reject_non_finite(data, cells)
    return data


def _reject_non_finite(data: OpenSetData, cells: int) -> None:
    """Refuse to hand a study a feature matrix with a NaN in it.

    ``image_descriptors_v2`` returns NaN for ``skewness``, ``kurtosis``,
    ``median_res_kurtosis`` and ``hp_kurtosis`` on a degenerate image - a
    constant one, or any image the 3x3 median filter reproduces exactly, which
    makes the residual all zeros and its kurtosis 0/0.  That is a property of
    the existing descriptor, not of the conditioning, but a study that trains on
    it would report a number nobody could interpret, so it stops here and says
    which coordinate and which sample.
    """
    from qwm.classifier.conditioned import conditioned_names

    names = {"descriptors_v2": descriptor_v2_names(), "conditioned": conditioned_names(cells)}
    for key, matrix in data.features.items():
        bad = ~np.isfinite(matrix)
        if bad.any():
            row, col = (int(i[0]) for i in np.nonzero(bad))
            label = names.get(key, [f"column {col}"] * matrix.shape[1])[col]
            raise RuntimeError(
                f"feature view {key!r} holds a non-finite value: coordinate {label!r} of the "
                f"{data.kind[row]} sample from family {data.family[row]!r} on cover "
                f"{data.cover_names[data.groups[row]] if data.groups[row] < len(data.cover_names) else data.groups[row]}"
            )


def default_cover_names(offline_only: bool = True) -> list[str]:
    """Every cover this study uses: the standard set plus the scikit-image set.

    No new cover is registered here.  Widening the pool (document scans,
    textures, medical images, procedural covers) is a separate piece of work: it
    needs the loader's upscaling path fixed first, since several candidates are
    smaller than 256 px on their shorter side and would arrive already
    cubically upsampled - which is exactly what ``rescale``, one of the eight
    reserved families, looks like.
    """
    from qwm.data import SKIMAGE_IMAGES, STANDARD_IMAGES, available_offline

    names = list(STANDARD_IMAGES) + list(SKIMAGE_IMAGES)
    if offline_only:
        offline = [n for n in names if available_offline(n)]
        if len(offline) < len(names):
            # Say so rather than quietly measuring a smaller pool: on a clean
            # clone the standard set has not been fetched yet, and a study that
            # silently ran on a third of the covers would still print a number
            # that looks like the published one.
            missing = [n for n in names if n not in set(offline)]
            warnings.warn(
                f"{len(missing)} of {len(names)} covers are not on disk yet "
                f"({', '.join(missing[:4])}{', ...' if len(missing) > 4 else ''}); "
                "measuring the remaining "
                f"{len(offline)}. Run `qwm evaluate` once, or pass offline_only=False, "
                "to fetch them and reproduce the published pool.",
                RuntimeWarning,
                stacklevel=2,
            )
        names = offline
    return names


def without_cover(data: OpenSetData, name: str) -> OpenSetData:
    """The same corpus with one cover's rows removed and the groups renumbered."""
    if name not in data.cover_names:
        raise ValueError(f"{name!r} is not in this corpus; have {list(data.cover_names)}")
    drop = data.cover_names.index(name)
    keep_rows = data.groups != drop
    remaining = [n for i, n in enumerate(data.cover_names) if i != drop]
    renumber = {old: new for new, old in enumerate(i for i in range(len(data.cover_names)) if i != drop)}
    return OpenSetData(
        y=data.y[keep_rows],
        groups=np.asarray([renumber[int(g)] for g in data.groups[keep_rows]]),
        kind=data.kind[keep_rows],
        family=data.family[keep_rows],
        cover_names=tuple(remaining),
        features={k: v[keep_rows] for k, v in data.features.items()},
        size=data.size,
    )


def drop_cover_control(
    data: OpenSetData,
    covers: tuple[str, ...],
    method: str = "background_conditioned",
    baseline: str = "maxprob_v2",
    keep: float = 0.95,
    fpr: float = 0.05,
    seed: int = 42,
    n_cover_folds: int = 5,
) -> list[dict]:
    """Re-run the headline comparison with one cover removed, once per named cover.

    This exists because of a claim that was published before it was measured.
    The pool contains a near-duplicate pair (see :func:`cover_similarity`), and
    the stated reason for keeping it was that dropping one moves the headline no
    more than dropping an unrelated cover does.  That is a control, and a control
    nobody can run is not evidence, so it runs here and its numbers are written
    into the study's summary beside the similarity table.

    Removing any cover re-shuffles all five folds, so the rows are *not* a clean
    ablation of that cover - which is the point: the comparison that matters is
    between the twin's row and the control cover's row, not between either and
    the full pool.
    """
    rows = []
    for label in ("none", *covers):
        subset = data if label == "none" else without_cover(data, label)
        splits = dual_holdout_splits(subset, n_cover_folds=n_cover_folds, seed=seed)
        scores: dict[str, list[dict]] = {method: [], baseline: []}
        for split in splits:
            for arm in (method, baseline):
                _, known, unknown, _ = _fit_and_score(subset, split, arm, keep=keep, seed=seed)
                scores[arm].append(open_set_metrics(known["score"], unknown["score"], tau=known["threshold"], fpr=fpr))
        row = {"dropped": label, "n_covers": len(subset.cover_names)}
        for key in ("auroc", "tpr_at_fpr", "flagged_at_tau"):
            a = float(np.mean([m[key] for m in scores[method]]))
            b = float(np.mean([m[key] for m in scores[baseline]]))
            row[f"{key}_{method}"] = a
            row[f"{key}_gain"] = a - b
        rows.append(row)
    return rows


def cover_similarity(cover_names: list[str], size: int = 256, top: int = 5) -> list[dict]:
    """The most correlated cover pairs, as a standing check on the disjointness claim.

    Splitting covers into disjoint groups only buys independence if the covers
    are themselves different pictures.  This pool contains one pair that is not
    quite: ``cameraman`` (the standard set) and ``camera`` (scikit-image) are two
    frames of the same photograph - same subject, same tripod, same background,
    different pose - and they correlate far above every other pair.  They are
    kept, because dropping one would re-shuffle all five folds, so the change
    would measure re-splitting as much as de-duplication.  An earlier version of
    this docstring also gave as a reason that dropping an unrelated cover moves
    the headline by the same amount; that was measured against a single control
    cover and does not survive the full leave-one-out sweep, which puts the twin
    above the median shift on all three headline metrics.  It is still never the
    most disruptive cover.  What is not acceptable is leaving any of this
    undisclosed, so the study reports this table, and the full sweep, beside the
    result.
    """
    from qwm.data import load_image

    images = {}
    for name in cover_names:
        img = load_image(name, size).astype(np.float64).ravel()
        images[name] = (img - img.mean()) / (img.std() + 1e-12)
    names = list(images)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pairs.append({"a": a, "b": b, "pearson_r": float(np.mean(images[a] * images[b]))})
    pairs.sort(key=lambda d: -abs(d["pearson_r"]))
    return pairs[:top]


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
@dataclass
class OpenSetSplit:
    fold: int
    fit_covers: tuple[int, ...]
    calib_covers: tuple[int, ...]
    test_covers: tuple[int, ...]
    fit_known: np.ndarray
    calib_known: np.ndarray
    test_known: np.ndarray
    background_fit: np.ndarray
    unknown_test: np.ndarray


def dual_holdout_splits(
    data: OpenSetData,
    n_cover_folds: int = 5,
    calib_every: int = 4,
    seed: int = 42,
) -> list[OpenSetSplit]:
    """Five folds of three disjoint cover groups, with every index checked.

    ``calib_every`` picks every *n*-th cover of the sorted non-test covers as the
    calibration group, so the threshold is never set on a cover that trained the
    model nor on one it is scored against.
    """
    covers = np.unique(data.groups)
    if len(covers) < n_cover_folds:
        raise ValueError(f"{len(covers)} covers cannot make {n_cover_folds} folds")
    if calib_every < 2:
        raise ValueError("calib_every must be at least 2, or the fit group would be empty")
    rng = np.random.default_rng(seed)
    shuffled = covers[rng.permutation(len(covers))]
    chunks = np.array_split(shuffled, n_cover_folds)

    known, surrogate, unknown = data.mask(KNOWN), data.mask(SURROGATE), data.mask(UNKNOWN)
    splits: list[OpenSetSplit] = []
    for fold, test in enumerate(chunks):
        test_covers = tuple(sorted(int(c) for c in test))
        rest = sorted(int(c) for c in covers if int(c) not in set(test_covers))
        # Take a contiguous block of the remainder, rotated by the fold, so the
        # calibration duty walks the pool.  ``calib_every`` keeps its meaning -
        # one cover in every ``calib_every`` calibrates - but it is now a block
        # size rather than a stride.  Measured on the shipped 27-cover pool:
        # a fixed ``rest[::calib_every]`` had one cover calibrating in 4 folds of
        # 5 (and never training a model) with 11 covers never calibrating;
        # offsetting the stride's phase gave 19 covers and a maximum of 3, with
        # groups of uneven size that can empty on a small pool; this gives 21 of
        # 27 covers and a maximum of 2, with every group the same size.
        block = max(1, len(rest) // calib_every)
        start = (fold * block) % len(rest)
        calib_covers = tuple(sorted((rest[start:] + rest[:start])[:block]))
        fit_covers = tuple(c for c in rest if c not in set(calib_covers))
        if not fit_covers or not calib_covers:
            raise RuntimeError(f"fold {fold} has an empty fit or calibration group; use more covers")
        in_fit = np.isin(data.groups, fit_covers)
        in_calib = np.isin(data.groups, calib_covers)
        in_test = np.isin(data.groups, test_covers)
        split = OpenSetSplit(
            fold=fold,
            fit_covers=fit_covers,
            calib_covers=calib_covers,
            test_covers=test_covers,
            fit_known=np.flatnonzero(known & in_fit),
            calib_known=np.flatnonzero(known & in_calib),
            test_known=np.flatnonzero(known & in_test),
            background_fit=np.flatnonzero(surrogate & in_fit),
            unknown_test=np.flatnonzero(unknown & in_test),
        )
        _check_split(data, split)
        splits.append(split)
    return splits


def _check_split(data: OpenSetData, split: OpenSetSplit) -> None:
    groups = {"fit": set(split.fit_covers), "calib": set(split.calib_covers), "test": set(split.test_covers)}
    for a, b in (("fit", "calib"), ("fit", "test"), ("calib", "test")):
        if groups[a] & groups[b]:
            raise RuntimeError(f"fold {split.fold}: {a} and {b} cover groups overlap on {sorted(groups[a] & groups[b])}")
    checks = (
        (split.fit_known, KNOWN, "fit"),
        (split.calib_known, KNOWN, "calib"),
        (split.test_known, KNOWN, "test"),
        (split.background_fit, SURROGATE, "fit"),
        (split.unknown_test, UNKNOWN, "test"),
    )
    for idx, kind, group in checks:
        if idx.size == 0:
            raise RuntimeError(f"fold {split.fold}: the {kind} set for the {group} group is empty")
        if not np.all(data.kind[idx] == kind):
            raise RuntimeError(f"fold {split.fold}: the {group} {kind} set contains other sample kinds")
        if not np.all(np.isin(data.groups[idx], sorted(groups[group]))):
            raise RuntimeError(f"fold {split.fold}: the {group} {kind} set reaches outside its cover group")
    missing = sorted(set(range(len(ATTACK_NAMES))) - set(data.y[split.fit_known].tolist()))
    if missing:
        raise RuntimeError(f"fold {split.fold}: the fit group is missing known class(es) {missing}")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def open_set_metrics(score_known: np.ndarray, score_unknown: np.ndarray, tau: float | None = None, fpr: float = 0.05) -> dict:
    """Separation of unknown from known, plus both halves of each operating point."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    sk = np.asarray(score_known, dtype=float)
    su = np.asarray(score_unknown, dtype=float)
    if sk.size == 0 or su.size == 0:
        raise ValueError("both score arrays must be non-empty")
    labels = np.r_[np.zeros(len(sk)), np.ones(len(su))]
    scores = np.r_[sk, su]
    matched = float(np.quantile(sk, 1.0 - fpr))
    out = {
        "n_known": int(sk.size),
        "n_unknown": int(su.size),
        "auroc": float(roc_auc_score(labels, scores)),
        "aupr_unknown": float(average_precision_score(labels, scores)),
        "tpr_at_fpr": float(np.mean(su > matched)),
        "fpr_target": float(fpr),
        "threshold_at_fpr": matched,
        "realised_fpr_at_matched": float(np.mean(sk > matched)),
        "fpr_at_tpr95": float(np.mean(sk > float(np.quantile(su, 0.05)))),
    }
    if tau is not None:
        out["tau"] = float(tau)
        out["flagged_at_tau"] = float(np.mean(su > tau))
        out["realised_fpr_at_tau"] = float(np.mean(sk > tau))
    return out


def eta_squared_by_cover(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Share of *within-class* feature variance explained by cover identity.

    A high value means the vector carries which picture this is, which is what
    lets a model learn cover-specific rules that a new cover breaks.  Reported
    per block rather than as one number: the blocks differ by more than the
    whole-vector figure suggests, and a single gate would hide that.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    groups = np.asarray(groups)
    ratios = []
    for cls in np.unique(y):
        m = y == cls
        if m.sum() < 3:
            continue
        xs, gs = X[m], groups[m]
        total = ((xs - xs.mean(axis=0)) ** 2).sum(axis=0)
        between = np.zeros(xs.shape[1])
        for g in np.unique(gs):
            gm = gs == g
            between += gm.sum() * (xs[gm].mean(axis=0) - xs.mean(axis=0)) ** 2
        ratios.append(between / np.clip(total, 1e-12, None))
    if not ratios:
        raise ValueError("no class had enough samples to estimate eta^2")
    return float(np.mean([r.mean() for r in ratios]))


def spearman_rho(a, b) -> float:
    """Spearman's rank correlation, with ties given average ranks.

    Here so the write-up can quote a number the command computes rather than one
    measured by hand once and then left to drift.  Written out rather than taken
    from scipy because this module stays importable without it.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError(f"spearman_rho needs equal lengths, got {len(a)} and {len(b)}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        # argsort puts NaN last, so without this a NaN silently ranks as the
        # largest value and the function returns a plausible number where scipy
        # returns nan.
        return float("nan")
    if len(a) < 3:
        raise ValueError(f"spearman_rho needs at least 3 points, got {len(a)}")

    def ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v), dtype=float)
        r[order] = np.arange(1, len(v) + 1, dtype=float)
        for value in np.unique(v):
            tied = v == value
            r[tied] = r[tied].mean()
        return r

    ra, rb = ranks(a), ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra**2).sum() * (rb**2).sum()))
    return 0.0 if denom == 0.0 else float((ra * rb).sum() / denom)


def eta_squared_chance_floor(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_permutations: int = 20, seed: int = 0) -> float:
    """What :func:`eta_squared_by_cover` returns when cover identity means nothing.

    The uncorrected eta-squared is biased upward: with ``k`` covers and ``n``
    samples a share of the variance falls between groups by chance alone, and at
    this study's counts that floor is far from zero.  Shuffling the cover labels
    within each class destroys any real cover effect while keeping the group
    sizes, so the result is the floor the published figures should be read
    against.  Reported beside them rather than subtracted from them, because the
    comparison between blocks - which is the actual claim - is unaffected either
    way.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    draws = []
    for _ in range(n_permutations):
        shuffled = np.asarray(groups).copy()
        for cls in np.unique(y):
            m = y == cls
            shuffled[m] = rng.permutation(shuffled[m])
        draws.append(eta_squared_by_cover(X, y, shuffled))
    return float(np.mean(draws))


EXACT_SIGNED_RANK_MAX_N = 18
"""Largest ``n`` :func:`exact_signed_rank_p` will enumerate.

Measured with ``tracemalloc`` around the call, not estimated: n = 18 peaks at
75 MB, n = 20 at 336 MB and n = 22 at 1.48 GB - the function builds three
``(2**n, n)`` float64 arrays, so the cost is ``3 * 2**n * n * 8`` bytes and
quadruples every two steps.  18 is where that is small enough for a test to call
it repeatedly on a shared CI runner, and far above the five paired folds this
module actually compares.  n = 40, the pooled per-family comparison this module
argues against, would be 352 TB for one array, which is how that input kills the
process instead of raising.
"""


def exact_signed_rank_p(diff: np.ndarray) -> float:
    """Exact two-sided Wilcoxon signed-rank p, by enumerating all ``2**n`` sign patterns.

    No normal approximation and no scipy: with five folds there are 32 patterns,
    so the exact null distribution is cheaper to enumerate than to approximate.
    Zero differences are dropped, which is the standard Wilcoxon treatment.  It
    is not uniformly conservative - against Pratt's treatment, which keeps them,
    dropping zeros can report a *smaller* p - but it does raise the attainable
    floor from ``2**(1-n)`` to ``2**(1-n')`` over the ``n'`` non-zero
    differences, which is what :func:`cluster_bootstrap` reports.  With ``n`` non-zero differences all of one
    sign the answer is ``2**(1-n)`` - ``0.0625`` at ``n = 5`` - which is the
    floor :func:`cluster_bootstrap` reports as ``smallest_reachable_two_sided_p``.
    """
    d = np.asarray([x for x in np.asarray(diff, dtype=float) if x != 0.0])
    n = len(d)
    if n == 0:
        return 1.0
    if n > EXACT_SIGNED_RANK_MAX_N:
        # 2**n sign patterns: at n = 40 that is 10**12 rows and the process dies.
        # Refusing is right rather than approximating, because this function is
        # quoted as exact; anything this long is also not a fold-level input.
        raise ValueError(
            f"exact_signed_rank_p enumerates 2**n sign patterns and refuses n > {EXACT_SIGNED_RANK_MAX_N}; "
            f"got {n} non-zero differences. A paired test over that many units is not the fold-level "
            f"comparison this module makes - check the unit of independence before widening this."
        )
    magnitude = np.abs(d)
    order = np.argsort(magnitude, kind="stable")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1, dtype=float)
    # average ranks over ties, so a tie cannot inflate the statistic
    for value in np.unique(magnitude):
        tied = magnitude == value
        ranks[tied] = ranks[tied].mean()
    observed = ranks[d > 0].sum()
    signs = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(float)
    null = signs @ ranks
    centre = ranks.sum() / 2.0
    return float(np.mean(np.abs(null - centre) >= abs(observed - centre) - 1e-12))


def cluster_bootstrap(per_fold: list[dict], a: str, b: str, key: str = "auroc", n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired difference ``a - b`` over folds, with the evidence that five folds can carry.

    The fold is the unit of independence: inside one fold the reserved families
    share a model, a threshold and a known test set, so eight families is one
    trial, not eight.

    **The resampled range is not a 95 % confidence interval, and is deliberately
    not named one.**  A percentile bootstrap of a mean over five values is a
    convex combination of those five values, so it cannot contain zero once all
    five differences share a sign - whatever their size.  Its realised coverage
    at ``n = 5`` is about ``0.84``, not ``0.95``, so reading its exclusion of
    zero as a rejection at ``alpha = 0.05`` would claim exactly the significance
    that ``smallest_reachable_two_sided_p`` says five folds cannot reach.  It is
    reported because its *width* is a usable summary of the spread between
    folds, and for no other purpose.

    The evidence to quote instead is in the same dict and is complete:
    ``per_fold_difference`` (all five numbers), the sign counts, and
    ``exact_two_sided_p``, which is exact rather than approximate.
    """
    # This function exists to police the unit of independence, so it must not
    # accept the one input mistake it exists to prevent.  Handed the per-family
    # rows that sit right beside per_fold in the study's output, the dict
    # comprehension below would silently keep whichever family happens to come
    # last and return a dict shaped exactly like a correct fold-level answer,
    # n_folds included - quietly dropping 35 of the 40 paired cells.
    for method in (a, b):
        rows = [r for r in per_fold if r["method"] == method]
        seen: set = set()
        repeated = sorted({r["fold"] for r in rows if r["fold"] in seen or seen.add(r["fold"])})
        if repeated:
            extra = sorted(set(rows[0]) - {"method", "fold", key})
            raise ValueError(
                f"cluster_bootstrap takes one row per (method, fold); {method!r} has several rows for "
                f"fold(s) {repeated}. These look like per-family or per-class rows"
                + (f" (they also carry {extra})" if extra else "")
                + " - the fold is the unit of independence here, so aggregate to one row per fold first."
            )

    by_fold_a = {r["fold"]: r[key] for r in per_fold if r["method"] == a}
    by_fold_b = {r["fold"]: r[key] for r in per_fold if r["method"] == b}
    folds = sorted(set(by_fold_a) & set(by_fold_b))
    if not folds:
        raise ValueError(f"no fold has both {a!r} and {b!r}")
    diff = np.asarray([by_fold_a[f] - by_fold_b[f] for f in folds], dtype=float)
    rng = np.random.default_rng(seed)
    draws = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    return {
        "a": a,
        "b": b,
        "key": key,
        "n_folds": int(len(folds)),
        "mean_difference": float(diff.mean()),
        "per_fold_difference": [float(d) for d in diff],
        "resampled_low": float(np.quantile(draws, 0.025)),
        "resampled_high": float(np.quantile(draws, 0.975)),
        "folds_favouring_a": int((diff > 0).sum()),
        "folds_favouring_b": int((diff < 0).sum()),
        "folds_tied": int((diff == 0).sum()),
        "n_nonzero_folds": int(np.count_nonzero(diff)),
        "exact_two_sided_p": exact_signed_rank_p(diff),
        # The floor has to be computed from the folds the exact p actually uses.
        # Taking it from len(diff) advertises a floor a comparison with tied folds
        # cannot reach, and contradicts the p printed beside it.
        "smallest_reachable_two_sided_p": (
            float(2.0 ** (1 - int(np.count_nonzero(diff)))) if np.count_nonzero(diff) else 1.0
        ),
    }


# --------------------------------------------------------------------------- #
# Study
# --------------------------------------------------------------------------- #
def method_matrix(data: OpenSetData, method: str) -> np.ndarray:
    from qwm.classifier.conditioned import view_matrix

    spec = METHOD_SPECS[method]
    X = data.features[spec["matrix"]]
    return X if spec["view"] is None else view_matrix(X, spec["view"])


def _detector(spec: dict, keep: float, seed: int, estimator=None):
    from qwm.classifier.openset import BackgroundOpenSetDetector, MaxProbOpenSetDetector

    if spec["detector"] == "background":
        return BackgroundOpenSetDetector(estimator, keep=keep, seed=seed)
    return MaxProbOpenSetDetector(estimator, keep=keep, seed=seed)


def _background_indices(data: OpenSetData, split: OpenSetSplit, pool: str | None, directions: tuple[str, ...] | None = None) -> np.ndarray:
    if pool is None:
        return np.asarray([], dtype=np.int64)
    names = set(pool_names(pool))
    if directions is not None:
        names = {n for n in names if SURROGATE_DIRECTION[n] in directions}
    if not names:
        return np.asarray([], dtype=np.int64)
    keep = np.isin(data.family[split.background_fit], sorted(names))
    return split.background_fit[keep]


def _fit_and_score(
    data: OpenSetData,
    split: OpenSetSplit,
    method: str,
    keep: float,
    seed: int,
    estimator=None,
    directions: tuple[str, ...] | None = None,
):
    spec = METHOD_SPECS[method]
    X = method_matrix(data, method)
    background = _background_indices(data, split, spec["pool"], directions)
    detector = _detector(spec, keep, seed, estimator)
    detector.fit(X[split.fit_known], data.y[split.fit_known], X[background] if background.size else None)
    detector.calibrate(X[split.calib_known], data.groups[split.calib_known])
    known = detector.predict_with_rejection(X[split.test_known])
    unknown = detector.predict_with_rejection(X[split.unknown_test])
    return detector, known, unknown, int(background.size)


def run_open_set_study(
    data: OpenSetData,
    methods: tuple[str, ...] = DEFAULT_METHODS,
    keep: float = 0.95,
    fpr: float = 0.05,
    seed: int = 42,
    verbose: bool = False,
) -> dict:
    """Fit, calibrate and score every method on every fold.

    Returns ``per_fold`` (the unit of independence), ``per_family`` (a reporting
    breakdown inside each fold) and ``false_flags`` (which known classes the
    background class absorbs).
    """
    splits = dual_holdout_splits(data, seed=seed)
    families = tuple(dict.fromkeys(data.family[data.mask(UNKNOWN)].tolist()))
    per_fold: list[dict] = []
    per_family: list[dict] = []
    false_flags: list[dict] = []
    t0 = time.perf_counter()

    for method in methods:
        if method not in METHOD_SPECS:
            raise ValueError(f"unknown method {method!r}; expected one of {tuple(METHOD_SPECS)}")
        for split in splits:
            detector, known, unknown, n_background = _fit_and_score(data, split, method, keep, seed)
            accuracy = float(np.mean(known["pred_index"] == data.y[split.test_known]))
            row = {
                "method": method,
                "fold": split.fold,
                "n_fit_covers": len(split.fit_covers),
                "n_calib_covers": len(split.calib_covers),
                "n_test_covers": len(split.test_covers),
                "n_background": n_background,
                "closed_set_accuracy": accuracy,
                "calibration_fpr": float(getattr(detector, "calibration_fpr_", float("nan"))),
                **open_set_metrics(known["score"], unknown["score"], detector.threshold, fpr),
            }
            per_fold.append(row)
            if verbose:
                print(
                    f"  [{method:30s}] fold {split.fold}: AUROC {row['auroc']:.3f}  "
                    f"flagged {row['flagged_at_tau']:.3f} @ FPR {row['realised_fpr_at_tau']:.3f}  "
                    f"TPR@FPR{int(100 * fpr)} {row['tpr_at_fpr']:.3f}  acc {accuracy:.3f}"
                )
            for family in families:
                m = data.family[split.unknown_test] == family
                if not m.any():
                    continue
                su = unknown["score"][m]
                per_family.append(
                    {
                        "method": method,
                        "fold": split.fold,
                        "family": family,
                        "n": int(m.sum()),
                        **open_set_metrics(known["score"], su, detector.threshold, fpr),
                        "most_often_called": ATTACK_NAMES[int(np.bincount(unknown["pred_index"][m], minlength=len(ATTACK_NAMES)).argmax())],
                    }
                )
            false_flags.extend(per_known_false_flag(data, split, method, known, detector.threshold))

    return {
        "per_fold": per_fold,
        "per_family": per_family,
        "false_flags": false_flags,
        "methods": list(methods),
        "families": list(families),
        "n_folds": len(splits),
        "keep": float(keep),
        "fpr_target": float(fpr),
        "study_time_s": time.perf_counter() - t0,
        "splits": [
            {
                "fold": s.fold,
                "fit_covers": [data.cover_names[c] if c < len(data.cover_names) else str(c) for c in s.fit_covers],
                "calib_covers": [data.cover_names[c] if c < len(data.cover_names) else str(c) for c in s.calib_covers],
                "test_covers": [data.cover_names[c] if c < len(data.cover_names) else str(c) for c in s.test_covers],
            }
            for s in splits
        ],
    }


def per_known_false_flag(data: OpenSetData, split: OpenSetSplit, method: str, known: dict, tau: float) -> list[dict]:
    """Which of the nine *known* attacks get flagged as unknown, and how often.

    This is the honest counterpart to the coverage matrix.  A background class
    trained on families that duplicate a known attack learns to claim that
    attack, and the cost lands here, as a false alarm on real traffic, not in
    the headline unknown-detection number.
    """
    rows = []
    y = data.y[split.test_known]
    for label, name in enumerate(ATTACK_NAMES):
        m = y == label
        if not m.any():
            continue
        rows.append(
            {
                "method": method,
                "fold": split.fold,
                "known_class": name,
                "n": int(m.sum()),
                "flagged_unknown": float(np.mean(known["score"][m] > tau)),
                "accuracy": float(np.mean(known["pred_index"][m] == label)),
            }
        )
    return rows


def coverage_matrix(
    data: OpenSetData,
    method: str = "background_conditioned",
    keep: float = 0.95,
    fpr: float = 0.05,
    seed: int = 42,
    verbose: bool = False,
) -> list[dict]:
    """Leave one surrogate *direction* out at a time, and see what stops working.

    This is the real leave-out axis, and the only experiment here that tells a
    reader whether a flagged unknown was genuinely novel or merely a near
    duplicate of something in the background pool.  It must be published beside
    the headline number: an unknown family that only gets caught because a
    surrogate two steps away was in training is not evidence that a *new* kind of
    attack would be caught.
    """
    from qwm.classifier.surrogates import SURROGATE_DIRECTIONS

    if METHOD_SPECS[method]["pool"] is None:
        raise ValueError(f"{method!r} trains no background class, so no surrogate direction can be left out")
    splits = dual_holdout_splits(data, seed=seed)
    families = tuple(dict.fromkeys(data.family[data.mask(UNKNOWN)].tolist()))
    pool = set(pool_names(METHOD_SPECS[method]["pool"]))
    present = tuple(d for d in SURROGATE_DIRECTIONS if any(SURROGATE_DIRECTION[n] == d for n in pool))
    rows = []
    for dropped in ("none", *present):
        directions = present if dropped == "none" else tuple(d for d in present if d != dropped)
        if not directions:
            continue
        for split in splits:
            det, known, unknown, n_background = _fit_and_score(data, split, method, keep, seed, directions=directions)
            for family in families:
                m = data.family[split.unknown_test] == family
                if not m.any():
                    continue
                rows.append(
                    {
                        "method": method,
                        "dropped_direction": dropped,
                        "fold": split.fold,
                        "family": family,
                        "n_background": n_background,
                        **open_set_metrics(known["score"], unknown["score"][m], det.threshold, fpr),
                    }
                )
        if verbose:
            print(f"  coverage: dropped {dropped}")
    return rows


def view_ablation(
    data: OpenSetData,
    views: tuple[str, ...] = ("keep", "keep_ratio", "keep_grid", "ratio_grid", "conditioned"),
    pool: str = "full12",
    keep: float = 0.95,
    fpr: float = 0.05,
    seed: int = 42,
) -> list[dict]:
    """What each block of the conditioned vector is worth, on identical folds.

    The ratio block has to earn its place here: the pilot that motivated it put
    ``keep_grid`` ahead of the full vector on flagged share, and its stated
    justification was closed-set accuracy, so it stays only if that holds up.
    """
    from qwm.classifier.conditioned import view_matrix

    splits = dual_holdout_splits(data, seed=seed)
    rows = []
    for view in views:
        X = view_matrix(data.features["conditioned"], view)
        for split in splits:
            spec = {"detector": "background", "pool": pool}
            background = _background_indices(data, split, pool)
            detector = _detector(spec, keep, seed)
            detector.fit(X[split.fit_known], data.y[split.fit_known], X[background])
            detector.calibrate(X[split.calib_known], data.groups[split.calib_known])
            known = detector.predict_with_rejection(X[split.test_known])
            unknown = detector.predict_with_rejection(X[split.unknown_test])
            rows.append(
                {
                    "view": view,
                    "dim": int(X.shape[1]),
                    "fold": split.fold,
                    "closed_set_accuracy": float(np.mean(known["pred_index"] == data.y[split.test_known])),
                    **open_set_metrics(known["score"], unknown["score"], detector.threshold, fpr),
                }
            )
    return rows


def fusion_ablation(
    data: OpenSetData,
    method: str = "background_conditioned",
    keep: float = 0.95,
    fpr: float = 0.05,
    seed: int = 42,
) -> list[dict]:
    """What the two terms of the unknown score are worth alone and together.

    The fusion ``max(P(background), 1 - max P(known))`` is an empirical rule, and
    the only honest reason to prefer it is that it beats both of its terms on
    identical folds.  If it does not, it should be dropped for whichever term
    does better.
    """
    spec = METHOD_SPECS[method]
    if spec["pool"] is None:
        raise ValueError(f"{method!r} trains no background class, so there is nothing to fuse")
    from qwm.classifier.openset import BackgroundOpenSetDetector

    X = method_matrix(data, method)
    rows = []
    for split in dual_holdout_splits(data, seed=seed):
        background = _background_indices(data, split, spec["pool"])
        for fusion in ("max", "background_only", "maxprob_only"):
            detector = BackgroundOpenSetDetector(keep=keep, fusion=fusion, seed=seed)
            detector.fit(X[split.fit_known], data.y[split.fit_known], X[background])
            detector.calibrate(X[split.calib_known], data.groups[split.calib_known])
            known = detector.predict_with_rejection(X[split.test_known])
            unknown = detector.predict_with_rejection(X[split.unknown_test])
            rows.append(
                {
                    "method": fusion,
                    "fold": split.fold,
                    "closed_set_accuracy": float(np.mean(known["pred_index"] == data.y[split.test_known])),
                    **open_set_metrics(known["score"], unknown["score"], detector.threshold, fpr),
                }
            )
    return rows
