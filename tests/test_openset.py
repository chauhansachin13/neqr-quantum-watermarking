"""Cover-conditioned descriptors, the background class and the open-set protocol."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest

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
from qwm.classifier.openset import BackgroundOpenSetDetector, MaxProbOpenSetDetector, _known_columns
from qwm.classifier.openset_eval import (
    KNOWN,
    SURROGATE,
    UNKNOWN,
    OpenSetData,
    _reject_non_finite,
    build_open_set_data,
    cluster_bootstrap,
    coverage_matrix,
    dual_holdout_splits,
    eta_squared_by_cover,
    fusion_ablation,
    open_set_metrics,
    run_open_set_study,
    view_ablation,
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
)
from qwm.data import load_image
from qwm.watermark.embedding import embed_image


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
    for cover_name in ("barbara", "baboon", "camera"):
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
    assert out["ci_low"] == pytest.approx(0.10) and out["ci_high"] == pytest.approx(0.10)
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


@pytest.mark.parametrize("bad", [["--keep", "1.5"], ["--fpr", "0"], ["--per-class", "0"], ["--size", "abc"]])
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
    path = data.save(tmp_path / "corpus.npz")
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
