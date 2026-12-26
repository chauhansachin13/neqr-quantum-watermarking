"""AI-assisted attack classification with a Random Forest.

The names below are loaded on first use.  The class names and the dataset
builder need only numpy and OpenCV; training and evaluation need scikit-learn
and scipy.  Loading lazily keeps the app's main path (and the in-browser
build) free of the heavy libraries until the AI guess is asked for.
"""

from __future__ import annotations

import importlib

_HOME = {
    "CLASS_LABELS": "dataset",
    "CLASS_NAMES": "dataset",
    "PRETTY_NAMES": "dataset",
    "AttackDataset": "dataset",
    "build_dataset": "dataset",
    "FEATURE_KINDS": "features",
    "BackgroundOpenSetDetector": "openset",
    "MaxProbOpenSetDetector": "openset",
    "CONDITIONED_VIEWS": "conditioned",
    "DISTORTION_COORDS": "conditioned",
    "anomaly_grid": "conditioned",
    "conditioned_descriptors": "conditioned",
    "conditioned_names": "conditioned",
    "descriptor_views": "conditioned",
    "pseudo_cover": "conditioned",
    "view_matrix": "conditioned",
    "SURROGATE_FAMILIES": "surrogates",
    "SURROGATE_POOLS": "surrogates",
    "apply_surrogate": "surrogates",
    "OpenSetData": "openset_eval",
    "build_open_set_data": "openset_eval",
    "coverage_matrix": "openset_eval",
    "dual_holdout_splits": "openset_eval",
    "open_set_metrics": "openset_eval",
    "run_open_set_study": "openset_eval",
    "extract_features": "features",
    "image_descriptors": "features",
    "image_descriptors_v2": "features",
    "image_to_feature": "features",
    "HYPERPARAMETERS": "train",
    "EvaluationResult": "train",
    "binomial_test_vs_chance": "train",
    "confidence_interval": "train",
    "cross_validate": "train",
    "evaluate": "train",
    "make_classifier": "train",
    "plot_confusion_matrix": "train",
    "run_experiment": "train",
    "split_dataset": "train",
}

__all__ = sorted(_HOME)


def __getattr__(name: str):
    if name in _HOME:
        value = getattr(importlib.import_module(f"qwm.classifier.{_HOME[name]}"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_HOME))
