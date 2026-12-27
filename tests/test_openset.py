"""Cover-conditioned descriptors, the background class and the open-set protocol."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import warnings
from collections import Counter
from unittest import mock

import cv2
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from qwm.attacks import ATTACK_NAMES, UNSEEN_ATTACKS, apply_unseen_attack, motion_blur
from qwm.classifier.conditioned import (
    CONDITIONED_VIEWS,
    CONTENT_COORDS,
    DISTORTION_COORDS,
    EXPECTED_N_DISTORTION,
    N_DISTORTION,
    PSEUDO_COVER_KINDS,
    _relative_difference,
    anomaly_grid,
    cells_from_width,
    conditioned_descriptors,
    conditioned_names,
    descriptor_views,
    pseudo_cover,
    view_matrix,
)
from qwm.classifier.dataset import augment_cover
from qwm.classifier.features import (
    descriptor_v2_names,
    extract_features,
    feature_length,
    image_descriptors_v2,
)
from qwm.classifier.openset import (
    N_KNOWN_CLASSES,
    BackgroundOpenSetDetector,
    MaxProbOpenSetDetector,
    _known_columns,
)
from qwm.classifier.openset_eval import (
    EXACT_SIGNED_RANK_MAX_N,
    KNOWN,
    METHOD_SPECS,
    SURROGATE,
    UNKNOWN,
    OpenSetData,
    _background_indices,
    _fit_and_score,
    _reject_non_finite,
    build_open_set_data,
    cluster_bootstrap,
    cover_similarity,
    coverage_matrix,
    drop_cover_control,
    dual_holdout_splits,
    eta_squared_by_cover,
    eta_squared_chance_floor,
    exact_signed_rank_p,
    fusion_ablation,
    method_matrix,
    open_set_metrics,
    run_open_set_study,
    spearman_rho,
    view_ablation,
    without_cover,
)
from qwm.classifier.surrogates import (
    DUPLICATES_KNOWN_CLASS,
    SURROGATE_DIRECTION,
    SURROGATE_FAMILIES,
    SURROGATE_POOLS,
    apply_surrogate,
    check_disjoint,
    pool_names,
    random_surrogate_params,
    surrogate_overlap,
)
from qwm.data import load_image
from qwm.watermark.embedding import embed_image

#: Covers scikit-image ships inside the package, so a test using them needs no
#: network.  The 16 "standard" covers are fetched from a public mirror on first
#: use (see ``tests/conftest.py::standard_image``), and a mirror outage must not
#: turn this project's build red.
OFFLINE_COVERS = ("camera", "moon", "coins", "astronaut", "coffee", "chelsea", "horse", "clock", "rocket")

# --------------------------------------------------------------------------- #
# The descriptor
# --------------------------------------------------------------------------- #
def test_the_conditioned_descriptor_keeps_its_shape_and_its_contract():
    assert N_DISTORTION == EXPECTED_N_DISTORTION == 52
    assert len(DISTORTION_COORDS) + len(CONTENT_COORDS) == len(descriptor_v2_names()) == 162
    assert set(DISTORTION_COORDS).isdisjoint(CONTENT_COORDS)
    assert feature_length("conditioned", 128) == 232
    assert len(conditioned_names()) == 232
    assert CONDITIONED_VIEWS["keep_grid"] == tuple(range(52)) + tuple(range(104, 232))

    img = load_image("camera", 128)
    vec = conditioned_descriptors(img, 128)
    assert vec.shape == (232,) and vec.dtype == np.float32 and np.all(np.isfinite(vec))
    # the same picture typed differently must give the same vector
    assert np.array_equal(vec, conditioned_descriptors(img.astype(np.int32), 128))
    assert np.array_equal(vec, extract_features(img, "conditioned", 128))

    # the ratio block is bounded
    assert np.all(np.abs(vec[52:104]) <= 1.0 + 1e-6)

    with pytest.raises(ValueError):
        conditioned_descriptors(np.zeros((8, 8, 3), dtype=np.uint8), 8)
    with pytest.raises(ValueError):
        view_matrix(np.zeros((4, 99), dtype=np.float32), "keep_grid")
    with pytest.raises(ValueError):
        pseudo_cover(img, "not_a_kind")
    assert cells_from_width(232) == 8


@pytest.mark.parametrize("kind", PSEUDO_COVER_KINDS)
def test_every_pseudo_cover_operator_returns_a_usable_image(kind):
    img = load_image("coins", 64)
    reference = pseudo_cover(img, kind)
    assert reference.shape == img.shape and reference.dtype == np.uint8
    grid = anomaly_grid(img, 8, kind)
    assert grid.shape == (128,) and np.all(np.isfinite(grid)) and grid.min() >= 0.0


def test_comparing_magnitudes_cannot_express_a_sign_and_the_relative_difference_can():
    """Exact algebra first: ``log((|v| + e) / (|vp| + e))`` is a function of the two
    *magnitudes*, so flipping the sign of ``v`` leaves it untouched.  The signed
    relative difference this module uses flips with it.  That matters because
    ``grad_aniso_hv`` exists to tell motion blur along one axis from motion blur
    along the other, and ``motion_blur`` is one of the eight reserved families.
    """
    v, vp = 0.4, 0.1

    def log_of(a, b):
        return np.log((abs(a) + 1e-3) / (abs(b) + 1e-3))

    assert log_of(v, vp) == pytest.approx(log_of(-v, vp)), "the magnitude form is sign-blind by construction"
    assert _relative_difference(np.array([v]), np.array([vp]))[0] == pytest.approx(-_relative_difference(np.array([-v]), np.array([-vp]))[0])

    # zero on both sides is exactly zero, not an epsilon artefact, and the form is bounded
    assert _relative_difference(np.zeros(3), np.zeros(3)).tolist() == [0.0, 0.0, 0.0]
    big = _relative_difference(np.array([1e6, -1e6, 1e-9]), np.array([0.0, 0.0, 0.0]))
    assert np.all(np.abs(big) <= 1.0) and big[0] > 0 > big[1]


def test_motion_blur_along_two_axes_really_does_get_opposite_signs():
    """The property above, on real watermarked images.

    Measured on five covers at three blur lengths, fourteen of the fifteen
    configurations flip sign.  The one that does not (coins at length 11) has the
    coordinate almost at zero for the 0-degree case, where no sign is meaningful.
    """
    index = descriptor_v2_names().index("grad_aniso_hv")
    position = DISTORTION_COORDS.index(index)
    flips = 0
    for cover_name in ("camera", "coffee", "astronaut"):
        cover = load_image(cover_name, 128)
        watermarked, _ = embed_image(cover, mode="lsb")
        signed = [float(descriptor_views(motion_blur(watermarked, length=9, angle=a), 128)["conditioned"][52 + position]) for a in (0.0, 90.0)]
        flips += signed[0] * signed[1] < 0
        assert all(abs(s) <= 1.0 for s in signed)
    assert flips == 3, "every one of these three covers should separate the two blur directions by sign"


def test_the_grid_block_carries_less_cover_identity_than_the_content_it_replaces():
    """The grids are the reason the conditioned vector leaks less cover identity.

    This is the honest version of the claim: it is *not* that each kept
    coordinate became cover-invariant - the 52 distortion coordinates are about
    as cover-determined as the content ones - but that the block replacing the
    thumbnail and the histogram is markedly less so.
    """
    covers = [load_image(n, 64) for n in ("camera", "moon", "coins", "astronaut", "coffee", "chelsea")]
    rng = np.random.default_rng(5)
    rows, y, groups = [], [], []
    for ci, cover in enumerate(covers):
        for label, name in enumerate(ATTACK_NAMES):
            for _ in range(2):
                base = augment_cover(cover, rng, 64)
                watermarked, _ = embed_image(base, mode="lsb")
                from qwm.attacks import apply_attack, random_attack_params

                attacked = apply_attack(watermarked, name, seed=int(rng.integers(0, 2**31 - 1)), **random_attack_params(name, rng))
                views = descriptor_views(attacked, 64)
                rows.append((views["descriptors_v2"], views["conditioned"]))
                y.append(label)
                groups.append(ci)
    v2 = np.asarray([r[0] for r in rows], dtype=np.float64)
    cond = np.asarray([r[1] for r in rows], dtype=np.float64)
    y, groups = np.asarray(y), np.asarray(groups)

    content = eta_squared_by_cover(v2[:, list(CONTENT_COORDS)], y, groups)
    grids = eta_squared_by_cover(cond[:, 2 * N_DISTORTION :], y, groups)
    assert grids + 0.10 < content, f"grid eta^2 {grids:.3f} is not clearly below content eta^2 {content:.3f}"
    assert eta_squared_by_cover(cond, y, groups) < eta_squared_by_cover(v2, y, groups)
    with pytest.raises(ValueError):
        eta_squared_by_cover(v2[:1], y[:1], groups[:1])


# --------------------------------------------------------------------------- #
# The surrogate pool
# --------------------------------------------------------------------------- #
def test_surrogates_are_disjoint_from_everything_they_are_scored_against():
    check_disjoint()
    assert set(SURROGATE_FAMILIES).isdisjoint(set(ATTACK_NAMES) | set(UNSEEN_ATTACKS))
    assert set(SURROGATE_DIRECTION) == set(SURROGATE_FAMILIES)
    assert set(DUPLICATES_KNOWN_CLASS) <= set(SURROGATE_FAMILIES)
    assert set(DUPLICATES_KNOWN_CLASS.values()) <= set(ATTACK_NAMES)
    assert len(pool_names("full12")) == 12 and len(pool_names("pruned7")) == 7
    with pytest.raises(ValueError):
        pool_names("nope")
    with pytest.raises(KeyError):
        apply_surrogate(np.zeros((16, 16), dtype=np.uint8), "not_a_family")
    with pytest.raises(KeyError):
        random_surrogate_params("not_a_family", np.random.default_rng(0))


def test_pruning_the_duplicate_surrogates_removes_a_whole_distortion_direction():
    """Worth stating plainly: the five duplicates are every ``structure`` family.

    So pruning is not a free improvement - it buys a lower false-alarm rate on
    known attacks at the cost of one of the five directions the background class
    can learn, which is exactly what the coverage matrix measures.
    """
    pruned = set(pool_names("pruned7"))
    assert pruned == set(SURROGATE_FAMILIES) - set(DUPLICATES_KNOWN_CLASS)
    assert not any(SURROGATE_DIRECTION[n] == "structure" for n in pruned)
    assert {SURROGATE_DIRECTION[n] for n in SURROGATE_POOLS["full12"]} - {SURROGATE_DIRECTION[n] for n in pruned} == {"structure"}


@pytest.mark.parametrize("name", sorted(SURROGATE_FAMILIES))
def test_every_surrogate_family_is_well_formed_and_reproducible(name):
    rng = np.random.default_rng(11)
    cover = load_image("gradient", 64)
    watermarked, _ = embed_image(cover, mode="lsb")
    params = random_surrogate_params(name, rng)
    first = apply_surrogate(watermarked, name, seed=7, **params)
    assert first.dtype == np.uint8 and first.shape == watermarked.shape
    assert np.array_equal(first, apply_surrogate(watermarked, name, seed=7, **params))
    changed = float(np.mean(first != watermarked))
    assert changed > 0.01, f"{name} changed only {100 * changed:.2f} % of pixels"


# --------------------------------------------------------------------------- #
# The detector
# --------------------------------------------------------------------------- #
def _toy_known(rng, n_per_class=14, dim=6):
    X, y = [], []
    for label in range(9):
        centre = np.zeros(dim)
        centre[label % dim] = 3.0 + label * 0.4
        X.append(centre + rng.normal(0, 0.4, (n_per_class, dim)))
        y += [label] * n_per_class
    return np.vstack(X), np.asarray(y)


def test_the_detector_answers_one_of_the_nine_known_classes_and_nothing_else():
    rng = np.random.default_rng(3)
    X, y = _toy_known(rng)
    background = rng.normal(-4.0, 0.6, (40, X.shape[1]))
    for detector in (
        MaxProbOpenSetDetector(keep=0.9, seed=1),
        BackgroundOpenSetDetector(keep=0.9, seed=1),
        BackgroundOpenSetDetector(keep=0.9, fusion="background_only", seed=1),
        BackgroundOpenSetDetector(keep=0.9, fusion="maxprob_only", seed=1),
    ):
        detector.fit(X, y, background)
        detector.calibrate(X, np.zeros(len(X)))
        out = detector.predict_with_rejection(np.vstack([X, background]))
        assert set(np.unique(out["pred_index"])) <= set(range(9))
        assert out["score"].min() >= 0.0 and out["score"].max() <= 1.0
        assert out["probs"].shape[1] == 9
        assert np.allclose(out["probs"].sum(axis=1), 1.0)

    with pytest.raises(RuntimeError):
        BackgroundOpenSetDetector(seed=1).fit(X, y, background).predict_with_rejection(X)
    with pytest.raises(ValueError):
        BackgroundOpenSetDetector(seed=1).fit(X, y, None)
    with pytest.raises(ValueError):
        MaxProbOpenSetDetector(keep=1.5)
    with pytest.raises(ValueError):
        BackgroundOpenSetDetector(fusion="average")


def test_the_calibrated_threshold_delivers_the_false_flag_rate_it_promises():
    """A threshold at the ``keep`` quantile of the calibration score is a tautology
    on the calibration set itself.  What has to be checked is that it transfers:
    on a *fresh* draw from the same distribution the realised rate is near
    ``1 - keep``, and that the fused score really does rise with the background
    probability rather than being some other monotone function of the inputs.
    """
    rng = np.random.default_rng(17)
    X, y = _toy_known(rng, n_per_class=40)
    background = rng.normal(-4.0, 0.6, (120, X.shape[1]))
    detector = BackgroundOpenSetDetector(keep=0.95, seed=2).fit(X, y, background)

    # calibrating on data the model was fitted on does NOT transfer: the scores
    # are over-confident, the threshold comes out too low, and a fresh draw is
    # flagged far more often than the nominal rate.  This is the defect the
    # protocol exists to avoid, so it is worth pinning rather than only avoiding.
    detector.calibrate(X[::2], np.zeros(len(X[::2])))
    assert detector.calibration_covers == (0,)
    fresh, _ = _toy_known(np.random.default_rng(18), n_per_class=40)
    leaky = float(np.mean(detector.score(fresh) > detector.threshold))
    assert leaky > 0.15, f"calibrating on training data should over-flag, but realised only {leaky:.3f}"

    # calibrated on a held-out draw instead, the rate transfers to a third draw
    held_out, _ = _toy_known(np.random.default_rng(19), n_per_class=40)
    detector.calibrate(held_out, np.zeros(len(held_out)))
    realised = float(np.mean(detector.score(fresh) > detector.threshold))
    assert realised == pytest.approx(0.05, abs=0.05), f"a 5 % nominal rate realised {realised:.3f}"

    # the background class is weighted to count as one known class, not twelve
    assert detector.background_weight_ == pytest.approx(len(X) / 9 / len(background))

    # the fused score is the larger of its two terms, by construction and in fact
    raw = detector.raw_proba(background)
    fused = detector.score_from_raw(raw)
    assert np.all(fused >= raw[:, detector.background_col_] - 1e-12)
    assert np.all(fused >= 1.0 - detector.known_from_raw(raw).max(axis=1) - 1e-12)
    assert float(np.mean(fused)) > float(np.mean(detector.score(X))), "background samples must score more unknown than knowns"

    with pytest.raises(ValueError):
        detector.calibrate(np.zeros((0, X.shape[1])))


def test_a_training_fold_missing_a_known_class_is_refused_not_mis_scored():
    """``predict_proba``'s columns follow ``classes_``, not the label values.

    If a fold never saw class 8, column 8 is the background and a positional
    slice would silently score nonsense.  Refusing is the only safe answer.
    """
    assert list(_known_columns(np.array([0, 1, 2, 9]), 3)) == [0, 1, 2]
    with pytest.raises(ValueError, match="never saw class"):
        _known_columns(np.array([0, 1, 3, 9]), 4)

    rng = np.random.default_rng(4)
    X, y = _toy_known(rng, n_per_class=6)
    keep = y != 8
    with pytest.raises(ValueError, match="never saw class"):
        BackgroundOpenSetDetector(seed=1).fit(X[keep], y[keep], rng.normal(-4, 0.5, (20, X.shape[1])))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_open_set_metrics_agree_with_a_hand_count():
    known = np.arange(20) / 19.0
    unknown = np.asarray([0.9, 0.96, 0.97, 1.0])
    m = open_set_metrics(known, unknown, tau=0.5, fpr=0.05)
    assert m["threshold_at_fpr"] == pytest.approx(0.95)
    assert m["tpr_at_fpr"] == pytest.approx(0.75)  # three of the four above 0.95
    assert m["realised_fpr_at_matched"] == pytest.approx(0.05)  # one of twenty
    assert m["flagged_at_tau"] == pytest.approx(1.0)
    assert m["realised_fpr_at_tau"] == pytest.approx(float(np.mean(known > 0.5)))
    assert m["fpr_at_tpr95"] == pytest.approx(float(np.mean(known > float(np.quantile(unknown, 0.05)))))
    assert (m["n_known"], m["n_unknown"]) == (20, 4)

    perfect = open_set_metrics(np.zeros(20), np.ones(20))
    assert perfect["auroc"] == pytest.approx(1.0) and perfect["aupr_unknown"] == pytest.approx(1.0)
    assert "flagged_at_tau" not in perfect
    same = open_set_metrics(np.arange(20) / 19.0, np.arange(20) / 19.0)
    assert same["auroc"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        open_set_metrics(np.zeros(0), np.ones(3))


def test_the_bootstrap_resamples_cover_folds_and_says_how_few_there_are():
    """Forty (fold, family) cells are not forty trials: inside a fold the eight
    families share a model, a threshold and a known test set.  Resampling the
    cells would give an interval about sqrt(8) too narrow and a p-value that
    cannot be earned.
    """
    rows = [{"method": "a", "fold": f, "auroc": 0.90 + 0.01 * f} for f in range(5)]
    rows += [{"method": "b", "fold": f, "auroc": 0.80 + 0.01 * f} for f in range(5)]
    out = cluster_bootstrap(rows, "a", "b", n_boot=2000, seed=0)
    assert out["n_folds"] == 5
    assert out["mean_difference"] == pytest.approx(0.10)
    assert out["folds_favouring_a"] == 5
    assert out["resampled_low"] == pytest.approx(0.10) and out["resampled_high"] == pytest.approx(0.10)
    assert out["smallest_reachable_two_sided_p"] == pytest.approx(0.0625)
    with pytest.raises(ValueError):
        cluster_bootstrap(rows, "a", "missing")


# --------------------------------------------------------------------------- #
# The protocol
# --------------------------------------------------------------------------- #
def _synthetic_data(n_covers=6, per_class=4, per_surrogate=2, per_unknown=2, seed=0) -> OpenSetData:
    """An OpenSetData with the right shape and no image generation at all."""
    rng = np.random.default_rng(seed)
    v2_dim, cond_dim = len(descriptor_v2_names()), 232
    y, groups, kind, family, v2, cond = [], [], [], [], [], []

    def add(label, row_kind, name, cover, offset):
        base = rng.normal(offset, 0.5, cond_dim) + 0.6 * cover
        v2.append(rng.normal(offset, 0.5, v2_dim) + 0.6 * cover)
        cond.append(base)
        y.append(label)
        groups.append(cover)
        kind.append(row_kind)
        family.append(name)

    for cover in range(n_covers):
        for label, name in enumerate(ATTACK_NAMES):
            for _ in range(per_class):
                add(label, KNOWN, name, cover, label)
        for name in SURROGATE_FAMILIES:
            for _ in range(per_surrogate):
                add(-1, SURROGATE, name, cover, -5.0)
        for name in UNSEEN_ATTACKS:
            for _ in range(per_unknown):
                add(-1, UNKNOWN, name, cover, -4.0)
    return OpenSetData(
        y=np.asarray(y, dtype=np.int64),
        groups=np.asarray(groups, dtype=np.int64),
        kind=np.asarray(kind),
        family=np.asarray(family),
        features={"descriptors_v2": np.asarray(v2, dtype=np.float32), "conditioned": np.asarray(cond, dtype=np.float32)},
        size=64,
        cover_names=tuple(f"cover{i}" for i in range(n_covers)),
    )


def test_the_three_cover_groups_never_leak_into_each_other():
    """The test that would have caught both defects in the published protocol:
    an unseen-attack set drawn from training covers, and a threshold read off
    the test fold.
    """
    data = _synthetic_data()
    splits = dual_holdout_splits(data, seed=1)
    assert len(splits) == 5

    seen_test = []
    for split in splits:
        groups = (set(split.fit_covers), set(split.calib_covers), set(split.test_covers))
        assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
        assert groups[0] | groups[1] | groups[2] == set(range(6))
        assert np.all(data.kind[split.background_fit] == SURROGATE)
        assert np.all(np.isin(data.groups[split.background_fit], sorted(groups[0])))
        assert np.all(data.kind[split.unknown_test] == UNKNOWN)
        assert np.all(np.isin(data.groups[split.unknown_test], sorted(groups[2])))
        assert np.all(data.kind[split.calib_known] == KNOWN)
        assert np.all(np.isin(data.groups[split.calib_known], sorted(groups[1])))
        seen_test.append(split.test_known)

    # across the five folds every known sample is tested exactly once
    concatenated = np.concatenate(seen_test)
    assert len(concatenated) == len(set(concatenated.tolist())) == int(data.mask(KNOWN).sum())

    with pytest.raises(ValueError):
        dual_holdout_splits(_synthetic_data(n_covers=3), n_cover_folds=5)
    with pytest.raises(ValueError):
        dual_holdout_splits(data, calib_every=1)


def test_the_whole_study_runs_on_synthetic_data_and_reports_both_halves():
    data = _synthetic_data()
    out = run_open_set_study(data, methods=("maxprob_v2", "background_conditioned"), seed=1)
    assert out["n_folds"] == 5
    assert len(out["per_fold"]) == 10
    assert {r["method"] for r in out["per_fold"]} == {"maxprob_v2", "background_conditioned"}
    assert len(out["per_family"]) == 2 * 5 * len(UNSEEN_ATTACKS)
    assert len(out["false_flags"]) == 2 * 5 * len(ATTACK_NAMES)
    for row in out["per_fold"]:
        assert 0.0 <= row["auroc"] <= 1.0
        assert "flagged_at_tau" in row and "realised_fpr_at_tau" in row
        assert row["n_fit_covers"] + row["n_calib_covers"] + row["n_test_covers"] == 6
    for split in out["splits"]:
        assert set(split) == {"fold", "fit_covers", "calib_covers", "test_covers"}
        assert all(name.startswith("cover") for name in split["test_covers"])

    views = view_ablation(data, views=("keep", "keep_grid"), seed=1)
    assert {r["view"] for r in views} == {"keep", "keep_grid"}
    assert {r["dim"] for r in views} == {52, 180}

    coverage = coverage_matrix(data, seed=1)
    dropped = {r["dropped_direction"] for r in coverage}
    assert dropped == {"none", "smooth", "resample", "tone", "noise", "structure"}
    with pytest.raises(ValueError):
        coverage_matrix(data, method="maxprob_v2")
    with pytest.raises(ValueError):
        run_open_set_study(data, methods=("not_a_method",))


def test_the_background_class_separates_unknowns_at_least_as_well_as_the_old_gate():
    """A deliberately loose sanity bound on real images.

    At this scale the spread between folds is far larger than the effect, so the
    headline comparison lives in the study output, not here; what this protects
    is that the new arm cannot be *much* worse, which would mean a wiring bug.
    """
    data = build_open_set_data(
        ["camera", "moon", "coins", "astronaut", "coffee", "chelsea"],
        per_class=3,
        per_surrogate=2,
        per_unknown=2,
        size=64,
        seed=5,
        n_jobs=1,
    )
    assert data.counts == {
        "images": 6 * (9 * 3 + 12 * 2 + 8 * 2),
        "known": 6 * 27,
        "surrogate": 6 * 24,
        "unknown": 6 * 16,
        "covers": 6,
        "per_class": 3,
        "per_surrogate": 2,
        "per_unknown": 2,
    }
    assert data.features["descriptors_v2"].shape[1] == 162
    assert data.features["conditioned"].shape[1] == 232

    out = run_open_set_study(data, methods=("maxprob_v2", "background_conditioned"), seed=5)
    auroc = {m: float(np.mean([r["auroc"] for r in out["per_fold"] if r["method"] == m])) for m in out["methods"]}
    assert auroc["background_conditioned"] >= auroc["maxprob_v2"] - 0.05, auroc
    accuracy = {m: float(np.mean([r["closed_set_accuracy"] for r in out["per_fold"] if r["method"] == m])) for m in out["methods"]}
    assert accuracy["background_conditioned"] > 0.5, accuracy

    with pytest.raises(ValueError):
        build_open_set_data(["camera", "moon"], per_class=1, per_surrogate=1, per_unknown=1, size=64, n_jobs=1)
    with pytest.raises(ValueError):
        build_open_set_data(["camera"] * 6, per_class=0, size=64, n_jobs=1)
    with pytest.raises(ValueError):
        build_open_set_data(["camera"] * 6, per_class=1, per_surrogate=1, per_unknown=1, size=32, n_jobs=1)


def test_the_reserved_attacks_are_never_in_the_training_pool():
    """However the pool is configured, the eight families the study scores on
    must never be generated as background training data."""
    data = build_open_set_data(
        ["camera", "moon", "coins", "astronaut", "coffee"],
        per_class=1,
        per_surrogate=1,
        per_unknown=1,
        size=64,
        seed=2,
        n_jobs=1,
    )
    trained_on = set(data.family[data.mask(SURROGATE)].tolist())
    scored_on = set(data.family[data.mask(UNKNOWN)].tolist())
    assert trained_on == set(SURROGATE_FAMILIES)
    assert scored_on == set(UNSEEN_ATTACKS)
    assert trained_on.isdisjoint(scored_on)
    for split in dual_holdout_splits(data, seed=2):
        assert set(data.family[split.background_fit].tolist()).isdisjoint(scored_on)


# --------------------------------------------------------------------------- #
# Dependencies and the CLI
# --------------------------------------------------------------------------- #
LIGHT_IMPORT = """
import sys
for name in ["sklearn", "scipy", "pandas", "joblib", "matplotlib"]:
    sys.modules[name] = None
import qwm.classifier.conditioned, qwm.classifier.surrogates, qwm.classifier.openset, qwm.classifier.openset_eval
import numpy as np
from qwm.classifier.surrogates import apply_surrogate
out = {"imported": True}
out["surrogate"] = int(apply_surrogate(np.full((32, 32), 120, dtype=np.uint8), "box_blur", kernel=3).sum() > 0)
try:
    from qwm.classifier.conditioned import conditioned_descriptors
    conditioned_descriptors(np.full((32, 32), 120, dtype=np.uint8), 32, 4)
    out["extraction"] = "worked"
except Exception as exc:
    out["extraction"] = type(exc).__name__
import json; print(json.dumps(out))
"""


def test_the_new_modules_import_without_the_heavy_libraries_but_do_not_pretend_to_run():
    """Importing the package must stay cheap, which these modules respect.

    It does not follow that the detector runs without scikit-learn and scipy -
    the extractor reaches scipy inside ``image_descriptors_v2`` - and this test
    pins that honestly rather than implying an in-browser path that does not
    exist.  The in-browser build already reports the classifier as unavailable.
    """
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(LIGHT_IMPORT)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["imported"] is True
    assert out["surrogate"] == 1
    assert out["extraction"] != "worked", "the conditioned extractor cannot work without scipy; do not claim it can"


def test_cli_openset_benchmark_writes_every_output(tmp_path):
    from qwm.cli import main

    code = main(
        [
            "openset-benchmark",
            "--size",
            "64",
            "--per-class",
            "2",
            "--per-surrogate",
            "1",
            "--per-unknown",
            "1",
            "--covers",
            "6",
            "--jobs",
            "1",
            "--no-ablation",
            "--no-coverage",
            "--quiet",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    for name in ("openset_per_fold.csv", "openset_per_family.csv", "openset_false_flags.csv", "openset_summary.json", "openset.png"):
        assert (tmp_path / name).exists(), name
    summary = json.loads((tmp_path / "openset_summary.json").read_text())
    assert summary["protocol"]["n_folds"] == 5
    assert summary["protocol"]["smallest_reachable_two_sided_p"] == pytest.approx(0.0625)
    assert len(summary["methods"]) == 5
    for method in summary["methods"]:
        assert method["n_folds"] == 5
        assert 0.0 <= method["auroc_mean"] <= 1.0
    assert set(summary["eta_squared_by_cover"]) >= {"v2_content_110", "conditioned_grids_128"}


@pytest.mark.parametrize(
    "bad",
    [["--keep", "1.5"], ["--fpr", "0"], ["--per-class", "0"], ["--size", "abc"], ["--jobs", "0"], ["--jobs", "x"]],
)
def test_cli_openset_benchmark_refuses_nonsense(bad):
    from qwm.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["openset-benchmark", *bad])
    assert exc.value.code == 2


def test_the_published_open_set_gate_is_untouched():
    """The old number has to stay reproducible: this item adds an arm, it does
    not rewrite the one the report already states."""
    from qwm.classifier.benchmark import CalibratedOpenSetDetector, open_set_evaluation

    assert CalibratedOpenSetDetector(None, keep=0.95).threshold == 0.5
    assert open_set_evaluation.__doc__ and "keeps" in open_set_evaluation.__doc__
    cover = load_image("camera", 64)
    watermarked, _ = embed_image(cover, mode="lsb")
    assert apply_unseen_attack(watermarked, "gaussian_blur", sigma=1.2).shape == watermarked.shape


def test_the_fused_score_is_measured_against_its_own_two_terms(tmp_path):
    """The fusion is a heuristic, so the study has to be able to price it.

    On the real corpus the fused score beats both terms; here the only claim is
    that the comparison runs and returns one row per (term, fold), because that
    is what makes the claim checkable at all.
    """
    data = _synthetic_data()
    rows = fusion_ablation(data, seed=1)
    assert {r["method"] for r in rows} == {"max", "background_only", "maxprob_only"}
    assert len(rows) == 3 * 5
    for r in rows:
        assert 0.0 <= r["auroc"] <= 1.0 and "flagged_at_tau" in r
    # the three arms share a model, so the nine-way answer cannot differ between them
    accuracy = {r["method"]: r["closed_set_accuracy"] for r in rows if r["fold"] == 0}
    assert len(set(accuracy.values())) == 1
    with pytest.raises(ValueError):
        fusion_ablation(data, method="maxprob_v2")

    # a corpus survives a round trip to disk with both feature views intact
    # save() must return a path that exists: np.savez_compressed appends .npz
    bare = data.save(tmp_path / "corpus_without_a_suffix")
    assert bare.suffix == ".npz" and bare.exists()
    assert OpenSetData.load(bare).n_covers == data.n_covers
    path = data.save(tmp_path / "corpus.npz")
    assert path.exists()
    again = OpenSetData.load(path)
    assert again.n_covers == data.n_covers and again.cover_names == data.cover_names
    assert np.array_equal(again.y, data.y) and np.array_equal(again.kind, data.kind)
    assert set(again.features) == set(data.features)
    for key, matrix in data.features.items():
        assert np.array_equal(again.features[key], matrix)


def test_a_non_finite_feature_stops_the_study_and_says_which_coordinate():
    """``image_descriptors_v2`` returns NaN on a degenerate image - a constant one,
    or any image the 3x3 median filter reproduces exactly, which makes the
    residual all zeros and its kurtosis 0/0.  That predates this work, but a
    study that trained on it would report an uninterpretable number, so the
    corpus builder refuses it by name.
    """
    flat = np.full((128, 128), 120, dtype=np.uint8)
    names = descriptor_v2_names()
    with warnings.catch_warnings():  # scipy warns about the 0/0 moment, which is the point
        warnings.simplefilter("ignore", RuntimeWarning)
        vector = image_descriptors_v2(flat, 128)
    non_finite = {names[i] for i in np.flatnonzero(~np.isfinite(vector))}
    assert non_finite == {"skewness", "kurtosis", "median_res_kurtosis", "hp_kurtosis"}

    data = _synthetic_data(n_covers=5, per_class=1, per_surrogate=1, per_unknown=1)
    data.features["conditioned"][3, 60] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        _reject_non_finite(data, 8)


# --------------------------------------------------------------------------- #
# Mutation guards
#
# An adversarial review mutated this module and ran the suite.  Every mutation
# below survived: the suite was green while the code did the wrong thing.  Each
# test here is written against one of those mutations and fails when it is
# applied, so the behaviour the study depends on is pinned rather than assumed.
# --------------------------------------------------------------------------- #
def _study_corpus(n_covers=6, size=64, cells=8, seed=5):
    """A real (small) corpus, so these guards exercise the shipped code paths."""
    return build_open_set_data(
        cover_names=OFFLINE_COVERS[:n_covers],
        size=size,
        cells=cells,
        per_class=1,
        per_surrogate=1,
        per_unknown=1,
        seed=seed,
        n_jobs=1,
    )


def test_the_threshold_is_set_on_the_calibration_covers_and_a_study_that_used_the_test_ones_would_fail():
    """The defect this whole module exists to fix, pinned where it happens.

    Reading the threshold off the test group is published defect 2.  Nothing
    checked that ``_fit_and_score`` does not do it: the detector records the
    covers it calibrated on, so assert against that record, for the study and
    for both ablations that fit their own detectors.
    """
    data = _study_corpus()
    splits = dual_holdout_splits(data, n_cover_folds=3, seed=1)
    for split in splits:
        det = _fit_and_score(data, split, "background_conditioned", keep=0.95, seed=0)[0]
        assert det.calibration_covers == split.calib_covers
        assert not set(det.calibration_covers) & set(split.test_covers)
        assert not set(det.calibration_covers) & set(split.fit_covers)


def test_each_arm_really_is_fed_its_own_feature_matrix():
    """Make every arm share one matrix and the 2x2 ablation compares a method with itself.

    The headline is a difference between arms, so a wiring bug here would report
    a true gain of zero as whatever noise the seeds produced - with a green suite.
    """
    data = _study_corpus()
    widths = {m: method_matrix(data, m).shape[1] for m in METHOD_SPECS}
    assert widths["maxprob_v2"] == 162 and widths["background_v2"] == 162
    assert widths["maxprob_conditioned"] == 232 and widths["background_conditioned"] == 232
    v2 = method_matrix(data, "maxprob_v2")
    conditioned = method_matrix(data, "background_conditioned")
    assert not np.array_equal(v2, conditioned[:, :162])
    # the two arms must actually score differently on the same fold
    split = dual_holdout_splits(data, n_cover_folds=3, seed=1)[0]
    _, known_a, unknown_a, _ = _fit_and_score(data, split, "maxprob_v2", keep=0.95, seed=0)
    _, known_b, unknown_b, _ = _fit_and_score(data, split, "maxprob_conditioned", keep=0.95, seed=0)
    a = open_set_metrics(known_a["score"], unknown_a["score"], fpr=0.05)
    b = open_set_metrics(known_b["score"], unknown_b["score"], fpr=0.05)
    assert a["auroc"] != b["auroc"], "the two arms scored identically, so they shared a matrix"


def test_the_background_class_sees_only_fit_covers_only_its_pool_and_only_the_kept_directions():
    """Three filters, each of which survived being deleted.

    The fit-cover restriction is defect 1 on the surrogate side; the pool is what
    the pruning result compares; the direction filter is the whole coverage matrix.
    """
    data = _study_corpus()
    split = dual_holdout_splits(data, n_cover_folds=3, seed=1)[0]

    full = _background_indices(data, split, "full12")
    assert full.size
    assert set(data.groups[full]) <= set(split.fit_covers)
    assert not set(data.groups[full]) & (set(split.calib_covers) | set(split.test_covers))
    assert set(data.kind[full]) == {SURROGATE}
    assert len(set(data.family[full])) == 12

    pruned = _background_indices(data, split, "pruned7")
    assert len(set(data.family[pruned])) == 7
    assert set(data.family[pruned]) < set(data.family[full])
    assert pruned.size < full.size

    for direction in sorted(set(SURROGATE_DIRECTION.values())):
        kept = tuple(d for d in sorted(set(SURROGATE_DIRECTION.values())) if d != direction)
        subset = _background_indices(data, split, "full12", directions=kept)
        gone = {f for f in set(data.family[full]) if SURROGATE_DIRECTION[f] == direction}
        assert gone, direction
        assert not set(data.family[subset]) & gone
        assert subset.size < full.size

    assert _background_indices(data, split, None).size == 0


def test_the_rejection_answer_means_what_its_keys_say():
    """``is_unknown`` and ``confidence`` are what a caller acts on, and neither was pinned."""
    rng = np.random.default_rng(3)
    X_known = rng.normal(size=(180, 6))
    y = np.repeat(np.arange(9), 20)
    X_known += y[:, None] * 2.0
    X_bg = rng.normal(loc=-9.0, size=(40, 6))
    det = BackgroundOpenSetDetector(seed=0, keep=0.95)
    det.fit(X_known, y, X_bg)
    det.calibrate(X_known)
    out = det.predict_with_rejection(np.r_[X_known, X_bg])

    assert np.array_equal(out["is_unknown"], out["score"] > out["threshold"])
    # an obvious outlier is flagged; the training knowns are mostly not
    assert out["is_unknown"][len(X_known):].mean() > 0.9
    assert out["is_unknown"][: len(X_known)].mean() < 0.5
    # confidence is the probability OF the predicted class, not of some other one
    rows = np.arange(len(out["probs"]))
    assert np.allclose(out["confidence"], out["probs"][rows, out["pred_index"]])
    # ">= min" is also true of the minimum, so pin the maximum, which is not
    spread = out["probs"].max(axis=1) - out["probs"].min(axis=1)
    assert (spread > 1e-9).sum() > len(spread) // 2, "degenerate rows cannot tell max from min"
    assert np.allclose(out["confidence"], out["probs"].max(axis=1))
    assert np.allclose(out["probs"].sum(axis=1), 1.0)


def test_the_bootstrap_reports_the_sign_count_and_an_exact_p_that_a_constant_cannot_fake():
    """The old test fed a constant difference, where every implementation agrees.

    Vary the folds, and check the parts that carry the evidence: the exact
    signed-rank p, the sign counts (ties counted as ties, not as losses) and the
    range being a convex combination of the per-fold differences.
    """
    per_fold = []
    for fold, (a, b) in enumerate([(0.9, 0.8), (0.7, 0.65), (0.8, 0.82), (0.75, 0.75), (0.95, 0.80)]):
        per_fold += [
            {"fold": fold, "method": "a", "auroc": a},
            {"fold": fold, "method": "b", "auroc": b},
        ]
    out = cluster_bootstrap(per_fold, "a", "b", key="auroc", seed=0)
    assert out["folds_favouring_a"] == 3 and out["folds_favouring_b"] == 1 and out["folds_tied"] == 1
    assert "ci_low" not in out and "ci_high" not in out  # it is not a confidence interval
    diffs = np.asarray(out["per_fold_difference"])
    assert diffs.tolist() == pytest.approx([0.1, 0.05, -0.02, 0.0, 0.15])
    # it must actually resample: a mean repeated n_boot times also sits inside
    # [min, max], so pin that the range has width and that more spread widens it
    assert out["resampled_high"] > out["resampled_low"]
    spread = out["resampled_high"] - out["resampled_low"]
    wider = cluster_bootstrap(
        [
            {"fold": f, "method": m, "auroc": v}
            for f, (a, b) in enumerate([(0.99, 0.5), (0.7, 0.65), (0.8, 0.82), (0.75, 0.75), (0.95, 0.80)])
            for m, v in (("a", a), ("b", b))
        ],
        "a",
        "b",
        key="auroc",
        seed=0,
    )
    assert wider["resampled_high"] - wider["resampled_low"] > spread
    # hand-enumerated, not a self-comparison: the four non-zero differences are
    # +0.10, +0.05, -0.02, +0.15, whose |d| ranks are 3, 2, 1, 4; W+ = 3+2+4 = 9
    # against a centre of 5, and 4 of the 16 sign patterns are at least that far
    assert out["exact_two_sided_p"] == pytest.approx(0.25)
    assert out["n_nonzero_folds"] == 4
    # the floor must come from the folds the exact p actually used, not from all 5
    assert out["smallest_reachable_two_sided_p"] == pytest.approx(0.125)

    # all of one sign: the range cannot contain zero, and the exact p hits the floor
    one_sided = [
        {"fold": f, "method": m, "auroc": v}
        for f, (a, b) in enumerate([(0.9, 0.8), (0.7, 0.6), (0.8, 0.7), (0.75, 0.70), (0.95, 0.80)])
        for m, v in (("a", a), ("b", b))
    ]
    agreed = cluster_bootstrap(one_sided, "a", "b", key="auroc", seed=0)
    assert agreed["folds_favouring_a"] == 5
    assert agreed["resampled_low"] > 0  # <- the structural point: it cannot contain zero
    assert agreed["exact_two_sided_p"] == pytest.approx(0.0625)
    assert agreed["n_nonzero_folds"] == 5 and agreed["folds_tied"] == 0
    assert agreed["smallest_reachable_two_sided_p"] == pytest.approx(0.0625)
    assert agreed["exact_two_sided_p"] > 0.05  # five folds cannot reach significance


def test_the_exact_signed_rank_p_agrees_with_scipy():
    """The enumeration replaces scipy here, so check it against scipy where scipy exists."""
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(11)
    for n in range(3, 9):
        for _ in range(6):
            d = rng.normal(size=n)
            mine = exact_signed_rank_p(d)
            theirs = stats.wilcoxon(d, method="exact").pvalue
            assert mine == pytest.approx(theirs, abs=1e-12), (n, d, mine, theirs)
    assert exact_signed_rank_p(np.zeros(5)) == 1.0


def test_the_non_finite_report_names_the_row_and_the_column_the_right_way_round():
    """Transposing the reported row and column left the old test green."""
    data = _synthetic_data(n_covers=5, per_class=1, per_surrogate=1, per_unknown=1)
    row, col = 3, 60
    data.features["conditioned"][row, col] = np.inf
    with pytest.raises(RuntimeError) as excinfo:
        _reject_non_finite(data, 8)
    message = str(excinfo.value)
    assert conditioned_names(8)[col] in message
    assert data.family[row] in message and data.kind[row] in message
    assert data.cover_names[int(data.groups[row])] in message


def test_the_calibration_duty_rotates_over_the_covers():
    """A fixed stride made one cover set the threshold in most folds and a third never.

    Fold-level resampling assumes the folds are exchangeable; they are less so
    when the same cover supplies the threshold every time.
    """
    data = _synthetic_data(n_covers=27, per_class=1, per_surrogate=1, per_unknown=1)
    splits = dual_holdout_splits(data, n_cover_folds=5, calib_every=4, seed=42)
    duty = Counter(c for s in splits for c in s.calib_covers)
    # before the stride was offset by the fold: one cover calibrated in 4 of the 5
    # folds and 11 of the 27 covers never calibrated at all
    assert max(duty.values()) <= 3, duty
    assert len(duty) >= 18, f"only {len(duty)} of 27 covers ever calibrate"
    for s in splits:
        assert not set(s.calib_covers) & (set(s.fit_covers) | set(s.test_covers))


def test_the_pool_reports_its_most_correlated_cover_pair():
    """Disjoint cover *indices* say nothing about whether the pictures differ.

    This pool has one near-duplicate pair, and the study has to keep saying so.
    """
    # pooling a non-square array would crop to the top-left square in silence
    with pytest.raises(ValueError, match="square"):
        anomaly_grid(np.zeros((64, 128), dtype=np.uint8), cells=8)

    pairs = cover_similarity(OFFLINE_COVERS[:8], size=64, top=3)
    assert len(pairs) == 3
    assert abs(pairs[0]["pearson_r"]) >= abs(pairs[1]["pearson_r"])
    assert all(p["a"] != p["b"] for p in pairs)

    # cameraman comes from the public mirror; skip rather than redden the build
    from qwm.data import available_offline

    if not available_offline("cameraman"):
        pytest.skip("cameraman has not been fetched; the mirror is not this project's")
    twins = cover_similarity(["cameraman", "camera", "moon", "astronaut"], size=64, top=1)
    assert {twins[0]["a"], twins[0]["b"]} == {"cameraman", "camera"}
    assert twins[0]["pearson_r"] > 0.4


def test_a_corpus_that_is_missing_covers_says_so_instead_of_measuring_fewer():
    """A clean clone has not fetched the standard set, and a silent 11-cover run
    would still print a number that looks like the published 27-cover one."""
    import qwm.classifier.openset_eval as module

    real = module.default_cover_names
    with mock.patch("qwm.data.available_offline", side_effect=lambda n: n in {"camera", "moon"}):
        with pytest.warns(RuntimeWarning, match="not on disk yet"):
            names = real(offline_only=True)
    assert names == ["camera", "moon"]


def test_tied_magnitudes_get_average_ranks_and_scipy_is_not_the_oracle_there():
    """The tie branch is the one piece of new statistical logic, and scipy cannot judge it.

    ``scipy.stats.wilcoxon(method="exact")`` applies the untied null even when
    magnitudes tie, and says so nowhere, so these expectations are enumerated by
    hand instead.
    """
    # |d| = 1,1,1,2 -> average ranks 2,2,2,4, sum 10, centre 5; the three positives
    # give W+ = 6, and every one of the 16 sign patterns is at least 1 from the
    # centre, so p = 1.0.  Taking the tie group's HIGHEST rank instead (3,3,3,4)
    # moves the centre to 6.5 and the answer to 0.625, so this case pins .mean().
    assert exact_signed_rank_p(np.array([1.0, 1.0, 1.0, -2.0])) == pytest.approx(1.0)
    # same magnitudes, two positives: W+ = 4, p = 1.0 again.  The tie group's
    # LOWEST rank (1,1,1,4) would give 0.875, so this case pins it from below.
    assert exact_signed_rank_p(np.array([1.0, 1.0, -1.0, -2.0])) == pytest.approx(1.0)
    # |d| all equal -> every rank is 2.0; W+ = 2, centre 3, all 8 patterns >= 1 away
    assert exact_signed_rank_p(np.array([2.0, -2.0, -2.0])) == pytest.approx(1.0)
    # |d| = 1,1,2,3,4 -> ranks 1.5,1.5,3,4,5; one negative at rank 1.5
    assert exact_signed_rank_p(np.array([1.0, -1.0, 2.0, 3.0, 4.0])) == pytest.approx(0.1875)
    # order must not matter
    for tied in (np.array([1.0, -1.0, 2.0, 3.0, 4.0]), np.array([1.0, 1.0, 1.0, -2.0])):
        assert exact_signed_rank_p(tied) == pytest.approx(exact_signed_rank_p(tied[::-1]))
    assert exact_signed_rank_p(np.array([1.0, -1.0, 2.0, 3.0, 4.0])) == pytest.approx(
        exact_signed_rank_p(np.array([3.0, 2.0, -1.0, 4.0, 1.0]))
    )
    # replacing average ranks with the raw order would change this answer
    assert exact_signed_rank_p(np.array([1.0, -1.0, 2.0, 3.0, 4.0])) != pytest.approx(0.125)


class _WeightSpy(BaseEstimator, ClassifierMixin):
    """Records exactly what ``fit`` was handed, so the weighting can be checked directly."""

    def __init__(self, seen_weight=None):
        self.seen_weight = seen_weight

    def fit(self, X, y, sample_weight=None):
        self.seen_weight_ = None if sample_weight is None else np.asarray(sample_weight, dtype=float).copy()
        # X and y are recorded too: a weight vector is only right if it lines up
        # with the rows it weighs, and checking the vector alone cannot tell a
        # correct one from the same vector applied to a different row order.
        self.seen_X_ = np.asarray(X, dtype=float).copy()
        self.seen_y_ = np.asarray(y).copy()
        self.classes_ = np.unique(y)
        self.n_rows_ = len(y)
        return self

    def predict_proba(self, X):
        return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))


def test_the_background_class_is_actually_down_weighted():
    """Pinning only ``background_weight_`` let ``sample_weight=`` be deleted from the
    ``fit`` call while the attribute kept its value, and the suite stayed green.

    This checks the weights the estimator is actually handed rather than how a
    forest responds to them: an earlier version asserted the response, and the
    two numbers came out 0.3231 against 0.3207 on one CI platform while this
    machine measured 0.0001 against 0.3207.  How sklearn reacts to weights is
    sklearn's contract; what this module owes is handing over the right ones.
    """
    rng = np.random.default_rng(7)
    y = np.repeat(np.arange(N_KNOWN_CLASSES), 10)
    X_known = rng.normal(size=(len(y), 4))
    X_bg = rng.normal(size=(900, 4))

    det = BackgroundOpenSetDetector(estimator=_WeightSpy(), seed=0).fit(X_known, y, X_bg)
    w = det.model_.seen_weight_
    assert w is not None, "the estimator was fitted without sample_weight at all"
    assert det.model_.n_rows_ == len(X_known) + len(X_bg)
    assert len(w) == len(X_known) + len(X_bg)
    # every known row counts once ...
    assert np.all(w[: len(X_known)] == 1.0)
    # ... and the whole background pool together counts as one known class
    assert w[len(X_known) :].sum() == pytest.approx(len(X_known) / N_KNOWN_CLASSES)
    assert np.all(w[len(X_known) :] == pytest.approx(w[len(X_known)]))
    assert det.background_weight_ == pytest.approx(w[len(X_known)])
    # the pool is down-weighted, not up-weighted
    assert w[len(X_known) :].sum() < w[: len(X_known)].sum()

    # The weight vector is only right if it lines up with the rows it weighs:
    # the same vector handed to a different row order would pass every assertion
    # above. Check the recorded X and y, not just the weights.
    seen_X, seen_y = det.model_.seen_X_, det.model_.seen_y_
    assert np.array_equal(seen_X[: len(X_known)], X_known), "the known rows were reordered or altered before fitting"
    assert np.array_equal(seen_X[len(X_known) :], X_bg), "the background rows were reordered or altered before fitting"
    assert np.array_equal(seen_y[: len(X_known)], y), "the known labels do not match the rows weighted 1.0"
    # det.background_label, NOT background_label_: the fitted-attribute spelling
    # does not exist, so an earlier `hasattr(det, "background_label_")` branch was
    # dead and the fallback compared the recorded labels against their own first
    # element - which cannot catch a wrong label, only a non-constant one.
    bg_label = det.background_label
    assert np.all(seen_y[len(X_known) :] == bg_label), (
        f"a down-weighted row does not carry the background label {bg_label}: "
        f"got {sorted(set(seen_y[len(X_known):].tolist()))}"
    )
    assert bg_label not in set(y.tolist()), "the background label collides with a known class"

    # and the size of the pool must not change its total say
    bigger = BackgroundOpenSetDetector(estimator=_WeightSpy(), seed=0).fit(X_known, y, np.r_[X_bg, X_bg])
    assert bigger.model_.seen_weight_[len(X_known) :].sum() == pytest.approx(w[len(X_known) :].sum())


def test_the_chance_floor_tracks_the_structure_it_is_a_floor_for():
    """``eta_squared_chance_floor`` sets the bar the published 0.291 is read against."""
    rng = np.random.default_rng(4)
    y = np.repeat(np.arange(4), 24)
    groups = np.tile(np.repeat(np.arange(8), 3), 4)
    structured = rng.normal(size=(96, 5)) + groups[:, None] * 6.0
    noise = rng.normal(size=(96, 5))
    assert eta_squared_chance_floor(structured, y, groups) < 0.5 * eta_squared_by_cover(structured, y, groups)
    # with no cover structure the statistic is already at its floor
    assert eta_squared_by_cover(noise, y, groups) == pytest.approx(eta_squared_chance_floor(noise, y, groups), abs=0.08)
    # and the floor is the analytic (k-1)/(n-1) of the within-class design
    assert eta_squared_chance_floor(noise, y, groups) == pytest.approx(7 / 23, abs=0.05)


def test_the_anomaly_grid_is_normalised_per_image():
    """Without the divisor the grid block carries global texture, i.e. cover identity."""
    rng = np.random.default_rng(2)
    smooth = np.full((128, 128), 120, dtype=np.uint8)
    smooth[32:96, 32:96] = 140
    busy = rng.integers(60, 200, (128, 128)).astype(np.uint8)
    blurred = tuple(cv2.GaussianBlur(img, (7, 7), 2.0) for img in (smooth, busy))
    grids = [anomaly_grid(img, cells=8)[:64] for img in blurred]
    # the residual grid is divided by the image's own mean residual, so both
    # images' grids live on the same scale however different their texture
    assert 0.2 < grids[0].mean() / grids[1].mean() < 5.0
    for g in grids:
        assert g.mean() == pytest.approx(1.0, abs=0.9)


def test_the_near_duplicate_control_runs_and_is_reported_per_metric():
    """The claim that dropping the twin moves the headline no more than dropping
    an unrelated cover is a control, and a control nobody can run is not evidence."""
    data = _study_corpus(n_covers=9, size=64)
    smaller = without_cover(data, data.cover_names[2])
    assert len(smaller.cover_names) == len(data.cover_names) - 1
    assert set(np.unique(smaller.groups)) == set(range(len(smaller.cover_names)))
    assert len(smaller.y) < len(data.y)
    assert data.cover_names[2] not in smaller.cover_names
    with pytest.raises(ValueError, match="not in this corpus"):
        without_cover(data, "not_a_cover")

    rows = drop_cover_control(data, (data.cover_names[1],), keep=0.95, seed=0, n_cover_folds=3)
    assert [r["dropped"] for r in rows] == ["none", data.cover_names[1]]
    assert rows[0]["n_covers"] == 9 and rows[1]["n_covers"] == 8
    assert all("auroc_gain" in r and "tpr_at_fpr_gain" in r and "flagged_at_tau_gain" in r for r in rows)


def test_a_surrogate_that_reproduces_a_reserved_attack_is_measured_not_assumed():
    """``check_disjoint`` compares names; this compares pictures."""
    rows = surrogate_overlap(("camera", "moon"), size=64, draws=2, top=96)
    assert {r["surrogate"] for r in rows} <= set(SURROGATE_FAMILIES)
    assert {r["reserved"] for r in rows} <= set(UNSEEN_ATTACKS)
    for r in rows:
        # all three figures are means over the same covers, so they stay coherent -
        # mixing a max over covers with a mean over covers is what put a +6 dB floor
        # in margin_db in the first place
        assert r["margin_db"] == pytest.approx(r["mean_psnr_db"] - r["clean_vs_reserved_db"], abs=0.02)
        assert r["margin_db_worst_cover"] <= r["margin_db"] + 1e-9
    assert rows == sorted(rows, key=lambda r: -r["margin_db"])
    # the smoothing surrogates land closer to the blur families than doing nothing
    smooth_rows = [r for r in rows if r["surrogate"] in {"box_blur", "bilateral", "nlmeans"} and r["reserved"] == "gaussian_blur"]
    assert smooth_rows and max(r["margin_db"] for r in smooth_rows) > 3.0


def test_the_overlap_margin_has_no_floor_for_a_transform_that_does_nothing():
    """``margin_db`` used to be a max over covers minus a *mean* over covers.

    That hands an identity transform about ``+6 dB`` on this pool purely because
    the best cover beats the average one, and the floor grows with the cover
    count - so a positive margin carried no evidence of similarity at all.  Five
    of the eight published margins sat below that floor.
    """
    import qwm.classifier.surrogates as S

    real_families, real_apply, real_params = S.SURROGATE_FAMILIES, S.apply_surrogate, S.random_surrogate_params
    try:
        S.SURROGATE_FAMILIES = ("identity",)
        S.apply_surrogate = lambda img, name, **kw: img.copy()
        S.random_surrogate_params = lambda name, rng: {}
        rows = S.surrogate_overlap(OFFLINE_COVERS[:3], size=64, draws=2, top=96)
    finally:
        S.SURROGATE_FAMILIES, S.apply_surrogate, S.random_surrogate_params = real_families, real_apply, real_params

    assert len(rows) == len(UNSEEN_ATTACKS)
    for r in rows:
        assert r["margin_db"] == pytest.approx(0.0, abs=1e-9), f"{r['reserved']} floor {r['margin_db']}"
        assert r["margin_db_worst_cover"] == pytest.approx(0.0, abs=1e-9)
        assert r["n_covers"] == 3


def test_each_overlap_draw_really_draws_different_parameters():
    """``draws`` was a no-op: seven of the eight reserved families and nine of the
    twelve surrogates ignore ``seed``, so every draw was byte-identical and the
    overlap was measured at one default setting, not over the corpus's ranges."""
    import qwm.classifier.surrogates as S
    from qwm.attacks import apply_unseen_attack, random_unseen_params

    # at 64 px clahe's clip limit saturates and adjacent draws collide, which is a
    # property of the image size, not of the parameter plumbing
    cover = load_image(OFFLINE_COVERS[0], 128)
    rng = np.random.default_rng(0)
    for name in UNSEEN_ATTACKS:
        outs = [apply_unseen_attack(cover, name, seed=int(rng.integers(0, 2**31 - 1)), **random_unseen_params(name, rng)) for _ in range(4)]
        assert any(not np.array_equal(outs[0], o) for o in outs[1:]), f"{name} is identical across parameter draws"
    for name in SURROGATE_FAMILIES:
        outs = [apply_surrogate(cover, name, seed=int(rng.integers(0, 2**31 - 1)), **random_surrogate_params(name, rng)) for _ in range(4)]
        assert any(not np.array_equal(outs[0], o) for o in outs[1:]), f"{name} is identical across parameter draws"

    # The above shows the helpers vary with their parameters.  This shows
    # surrogate_overlap actually draws them - both sweeps, each caught on its own,
    # since dropping only one still leaves the other varying the margin.
    import qwm.attacks as A

    seen: dict[str, list] = {"reserved": [], "surrogate": []}
    real_unseen, real_surrogate = A.random_unseen_params, S.random_surrogate_params

    def spy_unseen(name, rng):
        params = real_unseen(name, rng)
        seen["reserved"].append((name, tuple(sorted(params.items()))))
        return params

    def spy_surrogate(name, rng):
        params = real_surrogate(name, rng)
        seen["surrogate"].append((name, tuple(sorted(params.items()))))
        return params

    A.random_unseen_params = spy_unseen
    S.random_surrogate_params = spy_surrogate
    try:
        S.surrogate_overlap(OFFLINE_COVERS[:2], size=64, draws=3, top=96, seed=0)
    finally:
        A.random_unseen_params, S.random_surrogate_params = real_unseen, real_surrogate

    for side, families in (("reserved", UNSEEN_ATTACKS), ("surrogate", SURROGATE_FAMILIES)):
        calls = seen[side]
        assert calls, f"surrogate_overlap never drew {side} parameters"
        assert len(calls) == 2 * 3 * len(families), f"{side}: {len(calls)} draws, expected 2 covers x 3 draws x {len(families)} families"
        varied = {name for name, _ in calls if len({p for n, p in calls if n == name}) > 1}
        assert len(varied) >= len(families) - 1, f"{side}: only {sorted(varied)} drew more than one parameter set"

    # Drawing them is not using them.  Spy on the two appliers and require that
    # what each receives is exactly what was drawn for it, in order - a version
    # that sampled the parameters and then called the attack without them would
    # satisfy every assertion above.
    applied: dict[str, list] = {"reserved": [], "surrogate": []}
    real_apply_u, real_apply_s = A.apply_unseen_attack, S.apply_surrogate

    def spy_apply_unseen(img, name, seed=None, **kw):
        applied["reserved"].append((name, tuple(sorted(kw.items()))))
        return real_apply_u(img, name, seed=seed, **kw)

    def spy_apply_surrogate(img, name, seed=None, **kw):
        applied["surrogate"].append((name, tuple(sorted(kw.items()))))
        return real_apply_s(img, name, seed=seed, **kw)

    seen["reserved"].clear()
    seen["surrogate"].clear()
    A.random_unseen_params, S.random_surrogate_params = spy_unseen, spy_surrogate
    A.apply_unseen_attack, S.apply_surrogate = spy_apply_unseen, spy_apply_surrogate
    try:
        S.surrogate_overlap(OFFLINE_COVERS[:2], size=64, draws=3, top=96, seed=0)
    finally:
        A.random_unseen_params, S.random_surrogate_params = real_unseen, real_surrogate
        A.apply_unseen_attack, S.apply_surrogate = real_apply_u, real_apply_s

    for side in ("reserved", "surrogate"):
        assert applied[side] == seen[side], (
            f"{side}: what reached the attack is not what was drawn for it "
            f"({len(applied[side])} applications against {len(seen[side])} draws)"
        )
        assert all(kw for _, kw in applied[side]), f"{side}: an application got no parameters at all"


def test_cluster_bootstrap_refuses_the_one_input_it_exists_to_prevent():
    """Handed per-family rows it used to keep whichever family came last and
    return a dict shaped exactly like a correct fold-level answer."""
    rows = []
    for method in ("a", "b"):
        for fold in range(5):
            for family in ("blur", "noise", "rescale"):
                rows.append({"method": method, "fold": fold, "family": family, "auroc": 0.5 + 0.1 * (method == "a")})
    with pytest.raises(ValueError, match="one row per"):
        cluster_bootstrap(rows, "a", "b", key="auroc")
    with pytest.raises(ValueError, match="unit of independence"):
        cluster_bootstrap(rows, "a", "b", key="auroc")
    # the aggregated form is accepted
    folded = [{"method": m, "fold": f, "auroc": 0.5 + 0.1 * (m == "a")} for m in ("a", "b") for f in range(5)]
    assert cluster_bootstrap(folded, "a", "b", key="auroc")["n_folds"] == 5


def test_the_conditioning_never_creates_a_non_finite_coordinate():
    """The pseudo-cover of a near-flat image is exactly constant, so its shape
    moments are 0/0.  That NaN used to propagate into the relative-difference
    block, making the 232-d vector non-finite where the 162-d vector is clean -
    and ``build_open_set_data`` would then drop the row without saying so."""
    near_flat = np.full((64, 64), 128, dtype=np.uint8)
    near_flat[0, 0] = 129
    cases = {
        "near_flat": near_flat,
        "flat": np.full((64, 64), 128, dtype=np.uint8),
        "black": np.zeros((64, 64), dtype=np.uint8),
        "white": np.full((64, 64), 255, dtype=np.uint8),
        "real": load_image(OFFLINE_COVERS[0], 64),
    }
    for name, img in cases.items():
        v2 = np.asarray(image_descriptors_v2(img), dtype=float)
        views = descriptor_views(img)
        for view, vec in views.items():
            vec = np.asarray(vec, dtype=float)
            created = int((~np.isfinite(vec)).sum()) - int((~np.isfinite(v2)).sum())
            assert created <= 0, f"{name}/{view} has {created} more non-finite coordinates than descriptors_v2"
    # and the near-flat case is clean on both, which is the regression that mattered
    assert np.all(np.isfinite(np.asarray(descriptor_views(near_flat)["conditioned"], dtype=float)))


def test_spearman_rho_matches_scipy_including_ties():
    """The write-up quotes this number, so it is computed rather than measured by
    hand once.  Unlike the signed-rank p, scipy is a valid oracle here."""
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    for n in (3, 5, 8, 20):
        a, b = rng.normal(size=n), rng.normal(size=n)
        assert spearman_rho(a, b) == pytest.approx(scipy_stats.spearmanr(a, b).statistic)
    tied_a, tied_b = [1, 1, 2, 3, 3], [5, 4, 4, 2, 1]
    assert spearman_rho(tied_a, tied_b) == pytest.approx(scipy_stats.spearmanr(tied_a, tied_b).statistic)
    assert spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman_rho([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert spearman_rho([1, 1, 1, 1], [1, 2, 3, 4]) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="equal lengths"):
        spearman_rho([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="at least 3"):
        spearman_rho([1, 2], [1, 2])


def test_the_calibration_rotation_hits_its_published_duty_distribution():
    """The published property is "21 of the 27 covers take a turn, none more than
    twice".  The earlier bounds were loose enough that the phase-offset stride the
    docstring rejects (19 covers, maximum 3) satisfied them too, so a regression
    back to it would have left the suite green - which is also why a stale "24 of
    27" sat in the code comment unnoticed."""
    data = _synthetic_data(n_covers=27, per_class=1, per_surrogate=1, per_unknown=1)
    duty: dict[int, int] = {}
    for split in dual_holdout_splits(data, n_cover_folds=5, calib_every=4, seed=42):
        fit, calib, test = set(split.fit_covers), set(split.calib_covers), set(split.test_covers)
        assert not (fit & calib) and not (fit & test) and not (calib & test)
        assert len(calib) == 5, f"fold {split.fold} calibration group has {len(calib)} covers, not 5"
        for cover in calib:
            duty[int(cover)] = duty.get(int(cover), 0) + 1
    assert len(duty) == 21, f"{len(duty)} covers calibrate, not the published 21"
    assert max(duty.values()) == 2, f"a cover calibrates {max(duty.values())} times, not the published 2"
    assert sorted(duty.values()).count(2) == 4


def test_the_exact_p_refuses_an_n_it_cannot_enumerate():
    """``2**n`` sign patterns: at n = 40 the process is killed outright, which is
    how a pooled 40-cell comparison fails rather than being rejected."""
    assert exact_signed_rank_p(np.arange(1, EXACT_SIGNED_RANK_MAX_N + 1, dtype=float)) > 0.0
    with pytest.raises(ValueError, match="unit of independence"):
        exact_signed_rank_p(np.arange(1, EXACT_SIGNED_RANK_MAX_N + 2, dtype=float))
    # zeros are dropped before the count, so padding with them stays allowed
    padded = np.r_[np.arange(1, EXACT_SIGNED_RANK_MAX_N + 1, dtype=float), np.zeros(50)]
    assert exact_signed_rank_p(padded) == pytest.approx(exact_signed_rank_p(np.arange(1, EXACT_SIGNED_RANK_MAX_N + 1, dtype=float)))


def test_cover_disjoint_folds_really_are_five_disjoint_folds():
    """The whole point of commit 8193cac: ``benchmark_splits`` hands back one of
    these, and that one fold inverts the comparison the write-ups draw from all
    five. Nothing pinned the helper that replaced it."""
    from sklearn.model_selection import StratifiedGroupKFold

    from qwm.classifier.benchmark import benchmark_splits, cover_disjoint_folds

    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(9), 40)
    groups = np.tile(np.arange(20), 18)
    rng.shuffle(groups)

    folds = cover_disjoint_folds(y, groups, seed=42)
    assert len(folds) == 5, f"{len(folds)} folds, not 5 - the five-fold mean the write-ups quote assumes five"
    for i, (tr, te) in enumerate(folds):
        assert not set(groups[tr]) & set(groups[te]), f"fold {i} leaks a cover between train and test"
        assert len(tr) and len(te)
    # every row is tested exactly once across the five folds
    tested = np.concatenate([te for _, te in folds])
    assert sorted(tested.tolist()) == list(range(len(y))), "the folds do not partition the rows"

    # fold 0 must be the fold benchmark_splits returns, because the write-ups say
    # "fold 0, the one benchmark_splits returns" and name it as the inverting one
    single = benchmark_splits(y, groups, seed=42)["cover_disjoint"]
    assert np.array_equal(np.sort(folds[0][1]), np.sort(single[1])), (
        "fold 0 is not the fold benchmark_splits returns, so every write-up that "
        "names fold 0 as the one it returns is pointing at a different fold"
    )
    # and it is the same five folds sklearn would give directly
    direct = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(len(y)), y, groups))
    assert all(np.array_equal(np.sort(a[1]), np.sort(b[1])) for a, b in zip(folds, direct, strict=True))

    # and the seed has to reach sklearn: with one literal used throughout, a
    # helper that ignored its ``seed`` argument satisfied every assertion above.
    other = cover_disjoint_folds(y, groups, seed=7)
    assert not np.array_equal(np.sort(folds[0][1]), np.sort(other[0][1])), (
        "seed=42 and seed=7 give the same fold 0, so the seed is not reaching "
        "StratifiedGroupKFold and every per-seed result is the same run"
    )
    direct7 = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7).split(np.arange(len(y)), y, groups))
    assert all(np.array_equal(np.sort(a[1]), np.sort(b[1])) for a, b in zip(other, direct7, strict=True))


def test_a_reserved_draw_that_leaves_the_cover_untouched_is_dropped_and_counted():
    """A no-op attack draw is excluded, recorded, and excluded from BOTH terms.

    ``psnr`` returns a 99 dB sentinel for identical images, ~80 dB above a
    typical value, so one no-op draw swamps a mean of six. It happens for real:
    ``contrast_stretch`` is the identity on the ``horse`` cover, where it
    supplied 98 % of that family's published margin.

    Three separate things are pinned here, because each was a mutation that
    survived the whole suite before this test existed:

    1. that the filter exists at all - no test's cover list contained ``horse``,
       so deleting the filter outright changed nothing;
    2. that a PARTIAL no-op is recorded, not just an all-draws one, since a
       cover whose margin rests on one surviving draw of six still reported the
       full ``n_covers`` with nothing to say so;
    3. that the baseline and the surrogate term are measured over the SAME
       surviving draws. Filtering one side and not the other reproduces this
       project's recurring sampling asymmetry one level further down, and it is
       invisible in every other assertion in this file.
    """
    import qwm.attacks as A
    import qwm.classifier.surrogates as S

    target = "gaussian_blur"
    real = A.apply_unseen_attack

    def _noop_first(n_noop):
        box = {"i": 0}

        def patched(img, name, **kw):
            if name != target:
                return real(img, name, **kw)
            box["i"] += 1
            # A byte-identical return: exactly what the real attack does on a
            # cover whose percentiles already span the full range.
            return img.copy() if box["i"] <= n_noop else real(img, name, **kw)

        return patched

    def _run(n_noop, draws=4):
        with mock.patch.object(A, "apply_unseen_attack", _noop_first(n_noop)):
            rows = S.surrogate_overlap(OFFLINE_COVERS[:1], size=64, draws=draws, top=96, seed=5)
        return next(r for r in rows if r["reserved"] == target)

    clean = _run(0)
    assert clean["draws_dropped_as_no_ops"] == {}, "nothing was a no-op, so nothing should be recorded"
    assert clean["covers_where_the_attack_was_a_no_op"] == []

    # (1) and (2): a partial no-op is both dropped and recorded.
    partial = _run(2)
    assert partial["draws_dropped_as_no_ops"] == {OFFLINE_COVERS[0]: 2}, (
        "two of four reserved draws left the cover untouched and the row does not say so"
    )
    # Not an all-draws no-op, so the cover is not in the all-draws list.
    assert partial["covers_where_the_attack_was_a_no_op"] == []

    # (3) the decisive one. The two surviving draws are draws 3 and 4 in both
    # runs - same parameters, same RNG consumption, since the patch changes only
    # which image comes back. So the margin must stay in the same place. Were
    # the baseline measured over all four draws while the surrogate term used
    # the two survivors, the two 99 dB sentinels would lift the baseline by
    # roughly 2 * (99 - 30) / 4 = +34 dB and the margin would collapse by about
    # as much.
    assert abs(partial["margin_db"] - clean["margin_db"]) < 10.0, (
        f"margin moved {partial['margin_db'] - clean['margin_db']:+.2f} dB when two of four "
        f"reserved draws were dropped ({clean['margin_db']:+.2f} -> {partial['margin_db']:+.2f}); "
        "the baseline and the surrogate term are not being measured over the same draws"
    )

    # And an all-draws no-op removes the family altogether rather than scoring it.
    with mock.patch.object(A, "apply_unseen_attack", _noop_first(4)):
        rows = S.surrogate_overlap(OFFLINE_COVERS[:1], size=64, draws=4, top=96, seed=5)
    assert not [r for r in rows if r["reserved"] == target], (
        "the attack was the identity on every draw of the only cover, so it has reproduced "
        "nothing and must not be scored"
    )
    assert all(r["covers_where_the_attack_was_a_no_op"] == [] for r in rows), (
        "the all-draws list is per reserved family, so an unaffected family's list stays empty"
    )


def test_a_transform_that_does_nothing_scores_zero_at_every_draws():
    """The identity case: a surrogate that reproduces the cover exactly must
    score 0.00 however many draws there are.

    One of **two** guards, and the only one that catches the metric's first
    defect - a max over covers minus a mean over covers, whose floor does not
    depend on ``draws`` at all and which the varying-surrogate test below does
    not detect. It earns its place.

    What it cannot do is catch the later two defects: an identity surrogate's
    draws are byte-identical, so any max over them collapses to a single value
    by construction, which is exactly the degenerate case a max-over-draws floor
    cannot show up in. It passes verbatim on both of those. That is what the
    varying-surrogate test below is for. Each catches what the other cannot."""
    import qwm.classifier.surrogates as S

    real_families, real_apply, real_params = S.SURROGATE_FAMILIES, S.apply_surrogate, S.random_surrogate_params
    S.SURROGATE_FAMILIES = ("identity",)
    S.apply_surrogate = lambda img, name, seed=None, **kw: img.copy()
    S.random_surrogate_params = lambda name, rng: {"unused": float(rng.random())}
    try:
        for draws in (1, 2, 3, 6):
            rows = S.surrogate_overlap(OFFLINE_COVERS[:2], size=64, draws=draws, top=96, seed=1)
            assert rows, "no rows"
            assert {r["margin_db"] for r in rows} == {0.0}, (
                f"draws={draws}: a transform that does nothing scores "
                f"{sorted({r['margin_db'] for r in rows})} instead of 0.00 - the metric has a floor again"
            )
            assert {r["margin_db_worst_cover"] for r in rows} == {0.0}
            # The one field computed from the RAW per-cover margins rather than
            # the rounded ones.  ``top_psnr`` means over a 2-D array where the
            # baseline means over a 1-D one, so the identity case lands 1 to 3
            # ULP either side of zero instead of exactly on it, and a strict
            # ``> 0`` on the raw value counted 42 of 213 exact ties as wins - a
            # row reporting "no better than doing nothing" and "beats doing
            # nothing on every cover" at the same time.  This is the degenerate
            # case that field has to get right, and it is the write-ups' basis
            # for "clears zero on every cover".
            assert {r["n_covers_above_zero"] for r in rows} == {0}, (
                f"draws={draws}: a transform that does nothing is counted as beating "
                f"doing nothing on {sorted({r['n_covers_above_zero'] for r in rows})} covers"
            )
    finally:
        S.SURROGATE_FAMILIES, S.apply_surrogate, S.random_surrogate_params = real_families, real_apply, real_params


def test_more_draws_do_not_inflate_the_margin_of_a_surrogate_whose_draws_vary():
    """The guard the identity test cannot be: a surrogate family whose draws
    genuinely differ, where any max over those draws shows up as a climb.

    This metric carried a sampling asymmetry three times. The third survived a
    full review round because the only test on it used an identity surrogate,
    whose draws are identical and whose max therefore collapses. Here each draw
    perturbs the cover by a different amount, so a ``max`` over the surrogate
    draws finds a better match the more draws it is given, while a mean does
    not. Both superseded versions of the metric fail this; the current one
    passes.

    The statistic is the margin for ONE named reserved family, averaged over
    twenty seeds. Two earlier versions of it were themselves too noisy to carry
    the bound, and this is the measurement that settled the third:

    - taking the max over all eight families at a single seed is a selection max
      over eight noisy estimates at two different noise levels;
    - averaging one family over THREE seeds is still not enough. Sweeping 60
      seeds in overlapping windows, the correct metric's climb at three seeds
      has a spread of ``2.54 dB`` against a ``2.0`` bound and reaches ``2.0`` in
      11 of 58 windows - the test would have failed about one run in five, and
      the shipped triple only happened to sit at ``+0.07``. At twenty seeds no
      window of 41 reaches ``2.0`` and the worst is ``+1.84``.

    So: twenty seeds, and a bound of ``4.0`` rather than ``2.0``, which leaves
    ``2.2 dB`` over the worst window measured. Measured at seeds 0-19,
    draws 1 -> 8: the current metric moves ``-2.04 dB``, the round-5 version
    climbs ``+10.17`` and the round-4 version ``+20.67``. The bound sits 6.0 dB
    above the first and 6.2 dB below the next, so it separates them with room on
    both sides. Cost: 0.5 s."""
    import cv2

    import qwm.classifier.surrogates as S

    real_families, real_apply, real_params = S.SURROGATE_FAMILIES, S.apply_surrogate, S.random_surrogate_params

    def _varying(img, name, seed=None, sigma=1.0, **kw):
        # A blur whose radius is drawn per call, so each draw sits a different
        # distance from the reserved blur and a max over draws can pick the
        # closest. Noise around the cover will not do: its best draw is the
        # identity, so the max saturates at 0.00 and the climb is invisible -
        # the first attempt at this test made that mistake and passed on both
        # superseded metrics.
        return cv2.GaussianBlur(img, (0, 0), max(float(sigma), 0.1))

    S.SURROGATE_FAMILIES = ("varying",)
    S.apply_surrogate = _varying
    S.random_surrogate_params = lambda name, rng: {"sigma": float(rng.uniform(0.3, 6.0))}
    try:
        # One named family, averaged over TWENTY seeds.  Three was not enough:
        # the dominant noise is a single surrogate draw at ``draws=1`` with
        # sigma anywhere in U(0.3, 6.0) (sd 5.26 dB against 1.35 at draws=8),
        # and averaging three seeds cuts that by only sqrt(3).
        scored = {}
        for draws in (1, 8):
            vals = []
            for sd in range(20):
                rows = S.surrogate_overlap(OFFLINE_COVERS[:2], size=64, draws=draws, top=96, seed=sd)
                vals.append(next(r["margin_db"] for r in rows if r["reserved"] == "gaussian_blur"))
            scored[draws] = sum(vals) / len(vals)
        climb = scored[8] - scored[1]
        assert climb < 4.0, (
            "the margin climbs with draws on its own: "
            + ", ".join(f"draws={d} -> {v:+.2f} dB" for d, v in scored.items())
            + f" (a climb of {climb:+.2f} dB). Something on the surrogate side is a "
            "max over the draws while the clean baseline has no pool to match it - "
            "the same sampling asymmetry this metric has already had three times."
        )

        # And every surrogate draw must actually reach the margin. Reducing the
        # surrogate side to its first draw (``souts[:1]``) passed the whole
        # suite otherwise - the same "draws was a no-op" defect the module
        # docstring records as having happened once already, on the reserved
        # side. Comparing margins across ``draws`` cannot catch it, because the
        # reserved side still varies and moves the number either way.
        #
        # So: hold the first draw fixed and change only the LATER ones. If every
        # draw is used the margin must move; if only the first is read, the two
        # runs are identical.
        def _cycling(sigmas):
            box = {"i": 0}

            def gen(name, rng):
                s = sigmas[box["i"] % len(sigmas)]
                box["i"] += 1
                return {"sigma": s}

            return gen

        def _margin(sigmas):
            S.random_surrogate_params = _cycling(sigmas)
            rows = S.surrogate_overlap(OFFLINE_COVERS[:2], size=64, draws=4, top=96, seed=5)
            return next(r["margin_db"] for r in rows if r["reserved"] == "gaussian_blur")

        first_draw_only = _margin([0.3, 0.3, 0.3, 0.3])
        later_draws_differ = _margin([0.3, 6.0, 6.0, 6.0])
        assert first_draw_only != later_draws_differ, (
            f"changing draws 2-4 of the surrogate left the margin at "
            f"{first_draw_only:+.2f} dB either way, so only the first surrogate "
            "draw reaches the reported number and ``draws`` is a no-op on that side"
        )
    finally:
        S.SURROGATE_FAMILIES, S.apply_surrogate, S.random_surrogate_params = real_families, real_apply, real_params
