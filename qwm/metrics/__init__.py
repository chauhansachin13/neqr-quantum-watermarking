"""Image-quality and quantum-state metrics.

The image metrics need only numpy and OpenCV.  The quantum-state metrics need
Qiskit and are loaded on first use, so that code which only measures picture
quality (the app's main path, the in-browser build) does not import Qiskit.
"""

from __future__ import annotations

import importlib

from qwm.metrics.image import (
    histogram,
    histogram_similarity,
    mse,
    psnr,
    quality_report,
    ssim,
    ssim_global,
)

_QUANTUM = (
    "NOISE_MODELS",
    "apply_noise",
    "block_metrics",
    "fidelity",
    "image_metrics",
    "purity",
    "purity_ratio",
    "trace_distance",
)

__all__ = [
    "NOISE_MODELS",
    "apply_noise",
    "block_metrics",
    "fidelity",
    "histogram",
    "histogram_similarity",
    "image_metrics",
    "mse",
    "psnr",
    "purity",
    "purity_ratio",
    "quality_report",
    "ssim",
    "ssim_global",
    "trace_distance",
]


def __getattr__(name: str):
    if name in _QUANTUM:
        value = getattr(importlib.import_module("qwm.metrics.quantum"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_QUANTUM))
