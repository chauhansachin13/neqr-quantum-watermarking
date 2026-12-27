"""
Open-set attack detectors: say "I don't know this one" instead of naming the
nearest known class.

Two detectors with the same interface, so a study can compare them on identical
splits:

* :class:`MaxProbOpenSetDetector` - the published gate.  Score ``1 - max P(k)``
  over the nine known classes.  It is kept here unchanged in behaviour so it can
  serve as the baseline arm; :class:`qwm.classifier.benchmark.CalibratedOpenSetDetector`
  also stays as it is, so every number already reported stays reproducible.
* :class:`BackgroundOpenSetDetector` - a tenth "none of these" class trained on
  the surrogate pool of :mod:`qwm.classifier.surrogates`, fused with the
  max-probability term.

Both calibrate their threshold on a **held-out calibration group**, never on the
test fold.  Reading the operating point off the test fold is not available at
deployment time, and because confidences are lower on covers the model has never
seen, it moves the threshold in the flattering direction.

Why the fusion.  The unknown score is

``score = max(P(background), 1 - max_k P_known(k))``

where ``P_known`` is renormalised over the nine known columns.  This is an
*empirically chosen* rule, not a principled one, and it should be read as such:
``P(background)`` alone collapses for an unknown attack that sits between a
known class and the background, and the ``1 - max`` term recovers those.  The
two terms are *not* anti-correlated, which an earlier version of this docstring
asserted "by construction": measured on this study's folds they run strongly
together on known samples (``r`` between ``+0.44`` and ``+0.77``) and only
weakly apart on unknown ones (``-0.05`` to ``-0.24``).  The study reports what
the fusion is worth against each term alone, which is the only reason to
believe it.

The reported attack name is always ``argmax`` over the nine known columns, so
adding the background class never makes the answer "background" - the nine-way
answer and its accuracy stay comparable with the published ones.

scikit-learn is imported inside the methods, so importing this module costs
nothing.  It does *not* follow that the detector runs without scikit-learn: it
does not, and neither does the feature extractor it is fed from.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "BACKGROUND_LABEL",
    "BackgroundOpenSetDetector",
    "MaxProbOpenSetDetector",
    "N_KNOWN_CLASSES",
]

#: The nine known attack classes occupy labels ``0..8``.
N_KNOWN_CLASSES = 9

#: Label of the "none of these" class.
BACKGROUND_LABEL = 9


def _known_columns(classes: np.ndarray, n_known: int) -> np.ndarray:
    """Column positions of labels ``0..n_known-1``, raising if any is absent."""
    classes = np.asarray(classes)
    missing = [k for k in range(n_known) if k not in classes]
    if missing:
        raise ValueError(
            f"the fitted estimator never saw class(es) {missing}; the nine known classes must all be "
            "present in the training fold or the column layout of predict_proba no longer matches "
            "the class labels"
        )
    return np.asarray([int(np.flatnonzero(classes == k)[0]) for k in range(n_known)])


class MaxProbOpenSetDetector:
    """The published gate: unknown-ness is ``1 - max P(known class)``.

    ``keep`` is the share of calibration samples that stay accepted, so a
    threshold at the ``keep`` quantile of the calibration score gives a nominal
    false-flag rate of ``1 - keep``.  What it *realises* on covers the model has
    never seen is a different number, and the study reports both.
    """

    name = "maxprob"

    def __init__(self, estimator=None, *, keep: float = 0.95, n_known: int = N_KNOWN_CLASSES, seed: int = 42):
        if not 0.0 < keep < 1.0:
            raise ValueError(f"keep must be in (0, 1), got {keep}")
        self.estimator = estimator
        self.keep = float(keep)
        self.n_known = int(n_known)
        self.seed = int(seed)
        self.threshold: float | None = None
        self.calibration_covers: tuple[int, ...] = ()

    def _new_estimator(self):
        if self.estimator is not None:
            from sklearn.base import clone

            return clone(self.estimator)
        from qwm.classifier.train import make_classifier

        return make_classifier(self.seed)

    def fit(self, X_known: np.ndarray, y_known: np.ndarray, X_background: np.ndarray | None = None):
        """Fit on the known classes only; ``X_background`` is ignored (kept for a common interface)."""
        self.model_ = self._new_estimator().fit(np.asarray(X_known), np.asarray(y_known))
        self.known_cols_ = _known_columns(self.model_.classes_, self.n_known)
        return self

    def raw_proba(self, X: np.ndarray) -> np.ndarray:
        """The estimator's own probability matrix, columns in ``classes_`` order."""
        return np.asarray(self.model_.predict_proba(np.asarray(X)), dtype=float)

    def known_from_raw(self, raw: np.ndarray) -> np.ndarray:
        """Probabilities over the nine known classes, renormalised to sum to one.

        A row where no known class has any mass at all - possible once a
        background class exists - has no meaningful nine-way answer.  Returning
        it as zeros would leave ``probs.sum() == 0``, which propagates NaN
        through any later renormalisation and makes the row's *confidence*
        meaningless; a uniform row at least keeps the probabilities a
        probability distribution.  It does **not** stop ``argmax`` naming class
        0 - ``argmax`` of a uniform row is still index 0 - so the guarantee is
        only that :meth:`maxprob_from_raw` pins such a row at the maximum
        unknown-ness.  The score says "unknown"; the nine-way name is arbitrary
        and should not be read.
        """
        probs = np.asarray(raw, dtype=float)[:, self.known_cols_]
        mass = probs.sum(axis=1, keepdims=True)
        uniform = np.full_like(probs, 1.0 / probs.shape[1])
        return np.where(mass > 0.0, probs / np.where(mass > 0.0, mass, 1.0), uniform)

    def maxprob_from_raw(self, raw: np.ndarray) -> np.ndarray:
        """``1 - max P(known class)``, with an empty known mass scoring a full 1."""
        probs = np.asarray(raw, dtype=float)[:, self.known_cols_]
        mass = probs.sum(axis=1)
        return np.where(mass > 0.0, 1.0 - self.known_from_raw(raw).max(axis=1), 1.0)

    def score_from_raw(self, raw: np.ndarray) -> np.ndarray:
        """Unknown-ness in ``[0, 1]``; larger means less like any known class."""
        return self.maxprob_from_raw(raw)

    def known_proba(self, X: np.ndarray) -> np.ndarray:
        return self.known_from_raw(self.raw_proba(X))

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.score_from_raw(self.raw_proba(X))

    def calibrate(self, X_calib: np.ndarray, covers: np.ndarray | None = None):
        """Set the threshold at the ``keep`` quantile of the calibration score."""
        scores = self.score(X_calib)
        if scores.size == 0:
            raise ValueError("the calibration set is empty")
        self.threshold = float(np.quantile(scores, self.keep))
        self.calibration_fpr_ = float(np.mean(scores > self.threshold))
        if covers is not None:
            self.calibration_covers = tuple(sorted({int(c) for c in np.asarray(covers)}))
        return self

    def predict_with_rejection(self, X: np.ndarray) -> dict:
        if self.threshold is None:
            raise RuntimeError("calibrate() must run before predict_with_rejection()")
        raw = self.raw_proba(X)
        known = self.known_from_raw(raw)
        score = self.score_from_raw(raw)
        idx = known.argmax(axis=1)
        return {
            "probs": known,
            "pred_index": idx,
            "confidence": known[np.arange(len(known)), idx],
            "score": score,
            "is_unknown": score > self.threshold,
            "threshold": float(self.threshold),
        }


class BackgroundOpenSetDetector(MaxProbOpenSetDetector):
    """A tenth "none of these" class, fused with the max-probability term.

    The background class is weighted so that, however many surrogate families
    are in the pool, its total weight equals that of one known class - otherwise
    twelve surrogate families outvote each single attack and the model learns
    that almost everything is background.
    """

    name = "background"

    def __init__(
        self,
        estimator=None,
        *,
        keep: float = 0.95,
        fusion: str = "max",
        n_known: int = N_KNOWN_CLASSES,
        background_label: int = BACKGROUND_LABEL,
        seed: int = 42,
    ):
        super().__init__(estimator, keep=keep, n_known=n_known, seed=seed)
        if fusion not in ("max", "background_only", "maxprob_only"):
            raise ValueError(f"unknown fusion {fusion!r}; expected max, background_only or maxprob_only")
        self.fusion = fusion
        self.background_label = int(background_label)

    def fit(self, X_known: np.ndarray, y_known: np.ndarray, X_background: np.ndarray | None = None):
        X_known = np.asarray(X_known)
        y_known = np.asarray(y_known)
        if X_background is None or len(X_background) == 0:
            raise ValueError("BackgroundOpenSetDetector needs background samples; use MaxProbOpenSetDetector instead")
        X_background = np.asarray(X_background)
        X = np.vstack([X_known, X_background])
        y = np.concatenate([y_known, np.full(len(X_background), self.background_label, dtype=y_known.dtype)])
        per_known_class = len(X_known) / float(self.n_known)
        weight = np.ones(len(y), dtype=float)
        weight[len(X_known) :] = per_known_class / len(X_background)
        self.background_weight_ = float(weight[len(X_known)])
        self.model_ = self._new_estimator().fit(X, y, sample_weight=weight)
        self.known_cols_ = _known_columns(self.model_.classes_, self.n_known)
        background = np.flatnonzero(np.asarray(self.model_.classes_) == self.background_label)
        if background.size != 1:
            raise ValueError(
                f"the fitted estimator has no single column for the background label {self.background_label}; "
                f"its classes are {list(self.model_.classes_)}"
            )
        self.background_col_ = int(background[0])
        return self

    def background_proba(self, X: np.ndarray) -> np.ndarray:
        return self.raw_proba(X)[:, self.background_col_]

    def score_from_raw(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=float)
        background = raw[:, self.background_col_]
        maxprob = self.maxprob_from_raw(raw)
        if self.fusion == "background_only":
            return background
        if self.fusion == "maxprob_only":
            return maxprob
        return np.maximum(background, maxprob)
