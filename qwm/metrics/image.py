"""Image quality metrics: MSE, PSNR, SSIM (Eqs. 17-19) and histograms."""

from __future__ import annotations

import numpy as np


def _pair(a, b) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return a, b


def mse(original, distorted) -> float:
    """Mean squared error (Eq. 17)."""
    a, b = _pair(original, distorted)
    return float(np.mean((a - b) ** 2))


def psnr(original, distorted, peak: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB (Eq. 18); ``inf`` for identical images."""
    err = mse(original, distorted)
    if err == 0:
        return float("inf")
    return float(10.0 * np.log10(peak**2 / err))


def ssim_global(original, distorted, peak: float = 255.0, k1: float = 0.01, k2: float = 0.03) -> float:
    """Structural similarity computed with global statistics (Eq. 19)."""
    x, y = _pair(original, distorted)
    c1, c2 = (k1 * peak) ** 2, (k2 * peak) ** 2
    mu_x, mu_y = x.mean(), y.mean()
    var_x, var_y = x.var(), y.var()
    cov = np.mean((x - mu_x) * (y - mu_y))
    num = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    return float(num / den)


def _ssim_plane(x: np.ndarray, y: np.ndarray, peak: float, win: int, k1: float, k2: float) -> float:
    import cv2

    flat = x.ndim == 1  # a plain list of pixel values: a 1-D window, as the standard implementation does
    if flat:
        x, y = x.reshape(1, -1), y.reshape(1, -1)
    size = (win, 1) if flat else (win, win)  # OpenCV order: (width, height)

    def box(a: np.ndarray) -> np.ndarray:
        return cv2.blur(a, size, borderType=cv2.BORDER_REFLECT)

    x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
    n = win if flat else win * win
    cov_norm = n / (n - 1.0)  # sample covariance, as in the standard implementation
    ux, uy = box(x), box(y)
    vx = cov_norm * (box(x * x) - ux * ux)
    vy = cov_norm * (box(y * y) - uy * uy)
    vxy = cov_norm * (box(x * y) - ux * uy)
    c1, c2 = (k1 * peak) ** 2, (k2 * peak) ** 2
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    pad = (win - 1) // 2  # the border, where the window leaves the image, is not counted
    inner = s[:, pad:-pad] if flat else s[pad:-pad, pad:-pad]
    return float(inner.mean(dtype=np.float64))


def ssim(original, distorted, peak: float = 255.0, win: int = 7, k1: float = 0.01, k2: float = 0.03) -> float:
    """Windowed SSIM (7x7 uniform window, standard implementation).

    The numbers equal ``skimage.metrics.structural_similarity`` with its default
    settings (the tests compare the two), but only OpenCV is needed, so the
    hot path of the app does not have to import scikit-image.  A grey image, a
    colour image (channels last) or a flat list of pixel values is accepted.
    """
    x, y = _pair(original, distorted)
    if x.ndim not in (1, 2, 3):
        raise ValueError(f"expected a 1-D, 2-D or colour image, got shape {x.shape}")
    if min(x.shape[: min(x.ndim, 2)]) < win:
        raise ValueError(f"the image must be at least {win} pixels wide and high for SSIM")
    if x.ndim == 3:  # colour: the mean over the channels
        return float(np.mean([_ssim_plane(x[..., c], y[..., c], peak, win, k1, k2) for c in range(x.shape[2])]))
    return _ssim_plane(x, y, peak, win, k1, k2)


def histogram(image, bins: int = 256) -> np.ndarray:
    """Grey-level histogram (frequency of every intensity)."""
    hist, _ = np.histogram(np.asarray(image).ravel(), bins=bins, range=(0, bins))
    return hist


def histogram_similarity(original, distorted, bins: int = 256) -> float:
    """Histogram intersection in ``[0, 1]`` (1 = identical histograms)."""
    h1, h2 = histogram(original, bins), histogram(distorted, bins)
    return float(np.minimum(h1, h2).sum() / max(h1.sum(), 1))


def quality_report(original, distorted) -> dict[str, float]:
    """All image metrics in one dictionary."""
    return {
        "mse": mse(original, distorted),
        "psnr": psnr(original, distorted),
        "ssim": ssim(original, distorted),
        "ssim_global": ssim_global(original, distorted),
        "histogram_similarity": histogram_similarity(original, distorted),
    }
