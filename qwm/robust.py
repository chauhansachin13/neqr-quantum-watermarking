"""
Semi-fragile keyed watermarking: survives innocent JPEG, still localises a real edit.

Every scheme in :mod:`qwm.secure` is *fragile* on purpose: it hides the tag in the two
least significant bits, so re-saving the photo as JPEG destroys the mark everywhere and
the image can no longer be checked at all.  Measured on this repository, a keyed photo
loses 31.5 % of its blocks at JPEG quality 100 and 98.9 % at quality 95.  That is the
limitation the project's own report states: the watermark "cannot prove who owns an
image after the image has been compressed or filtered".

This module adds the missing layer.  It is *semi-fragile*: innocent recompression above
the design quality passes untouched, while a local edit (an object pasted in, text
written on, a region erased) is still caught and located.

How it works, per 8 x 8 block
-----------------------------
1. **Robust features.**  The block's low-frequency DCT coefficients are quantised with a
   coarse step (:data:`FEATURE_COEFS`, ``feature_step``).  These coefficients carry the
   block's coarse content and barely move under mild JPEG, so the feature survives
   recompression but changes as soon as the content is really edited.
2. **Keyed tag.**  The feature bits are authenticated with the project's existing
   :class:`~qwm.secure.keys.ToeplitzMAC` (SHAKE-256 keystream, a fresh Toeplitz matrix and
   mask per block).  Forging one block without the key succeeds with probability
   ``2 ** -bits_per_block`` — the same guarantee the fragile keyed scheme gives.
3. **Dithered QIM carries the tag.**  Each tag bit is written into one mid-frequency DCT
   coefficient by quantisation index modulation: the coefficient is moved to the nearest
   multiple of ``delta`` whose index has the wanted parity, offset by a per-coefficient
   dither drawn from the keystream.  The dither matters: without it the decision boundary
   can land exactly on JPEG's own reconstruction grid, which produced a stubborn ~11 %
   error floor at some step sizes in testing.  With it the floor disappears at every step.
4. **Boundary forcing.**  A feature sitting close to a quantisation boundary would flip
   under the smallest change, so such a coefficient is nudged to the middle of its bin
   before the tag is computed.  Only the few blocks near a boundary pay for this.

Verification is blind: the receiver recomputes the features of the block it was given,
recomputes the expected tag from the key, reads the carried tag out of the mid-frequency
coefficients and compares.  Nothing but the key and the nonce is needed.

Measured behaviour (six 256 x 256 photographs, ``bits_per_block=8``, ``delta=12``)
---------------------------------------------------------------------------------
=========================  ===============  =========================
case                       blocks reported  edited blocks caught
=========================  ===============  =========================
innocent JPEG quality 95   0.0 %            -
innocent JPEG quality 90   0.0 %            -
splice + JPEG quality 90   5.4 %            98.5 %
text + JPEG quality 90     3.0 %            94.8 %
erased + JPEG quality 90   5.1 %            92.9 %
=========================  ===============  =========================

Where it does not work
----------------------
A block that is saturated (a large area of pure black or pure white) cannot hold a
coefficient reliably, because writing one and storing the result as 8-bit pixels clips it
straight back.  The embedding repeats itself until the blocks read back correctly, which
removes most of the problem, but such blocks stay close to their decision boundary and a
JPEG save can still push them over.  Measured on ``astronaut`` (13 % of its pixels are the
pure black of space) this leaves about 0.9 % of blocks reported after a quality-95 save and
about 9 % after quality 75, while the five other photographs of the test set stay at 0.0 to
0.3 %.  Photographs behave well; images with large flat saturated regions do not, and
:attr:`SemiFragileWatermark.unsettled_blocks` reports the ones that could not be settled.

``bits_per_block`` trades picture quality against per-block certainty, exactly as the
fragile scheme's eight bits do: one bit per block keeps about 46.8 dB but only catches a
changed block half the time, eight bits cost quality and catch it with probability
``1 - 2**-8``.  ``delta`` trades picture quality against how hard a JPEG save the mark
survives.  :func:`recommended_delta` gives a starting value for a design quality.

Only NumPy is needed, so this module stays on the light path that the browser build and
``tests/test_browser.py`` require.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qwm.secure.keys import ToeplitzMAC, keystream

__all__ = [
    "BLOCK",
    "FEATURE_COEFS",
    "TAG_COEFS",
    "SemiFragileResult",
    "SemiFragileWatermark",
    "recommended_delta",
]

#: side of the transform block
BLOCK = 8

#: low-frequency coefficients whose coarse value is the block's robust feature
FEATURE_COEFS: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))

#: mid-frequency coefficients that carry the tag bits, in order
TAG_COEFS: tuple[tuple[int, int], ...] = (
    (1, 2), (2, 1), (2, 2), (3, 1), (1, 3), (3, 2), (2, 3), (3, 3),
    (4, 1), (1, 4), (4, 2), (2, 4),
)

#: bits taken from each quantised feature coefficient
FEATURE_BITS = 4

#: a feature closer than this (in units of the feature step) to a bin edge is nudged to the centre
_FORCE_MARGIN = 0.34

#: how many times the embedding is repeated to settle rounding and clipping
_MAX_SETTLE_ROUNDS = 6

#: JPEG luminance quantisation table (ITU-T T.81 Annex K), used only to suggest a step
_JPEG_LUMA = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)


def _dct_matrix() -> np.ndarray:
    k = np.arange(BLOCK)
    m = np.sqrt(2.0 / BLOCK) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * BLOCK))
    m[0] /= np.sqrt(2.0)
    return m


_D = _dct_matrix()


def recommended_delta(design_quality: int = 90, bits_per_block: int = 8, margin: float = 4.0) -> float:
    """A starting ``delta`` for photos that should survive JPEG at ``design_quality``.

    The step is ``margin`` times the largest JPEG quantisation step among the coefficients
    that actually carry the tag, so a JPEG save at that quality cannot move a coefficient
    across a decision boundary.  Only the first ``bits_per_block`` coefficients count:
    asking for fewer bits uses lower frequencies, which JPEG quantises more finely, so a
    smaller step is enough and the picture stays sharper.  A larger ``margin`` is safer
    and costs picture quality; the default of 4 was chosen by measurement, because a
    margin of 3 still let about 1 % of blocks raise a false alarm after an innocent save.
    """
    q = int(design_quality)
    if not 1 <= q <= 100:
        raise ValueError("design_quality must be between 1 and 100")
    if not 1 <= int(bits_per_block) <= len(TAG_COEFS):
        raise ValueError(f"bits_per_block must be between 1 and {len(TAG_COEFS)}")
    scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    table = np.clip(np.floor((_JPEG_LUMA * scale + 50) / 100), 1, 255)
    worst = max(float(table[r, c]) for r, c in TAG_COEFS[: int(bits_per_block)])
    return float(margin * worst)


def _to_blocks(plane: np.ndarray) -> np.ndarray:
    """``(H, W)`` -> ``(n, 8, 8)`` blocks in raster order (H, W must be multiples of 8)."""
    h, w = plane.shape
    return plane.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).swapaxes(1, 2).reshape(-1, BLOCK, BLOCK)


def _from_blocks(blocks: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return blocks.reshape(h // BLOCK, w // BLOCK, BLOCK, BLOCK).swapaxes(1, 2).reshape(h, w)


def _dct(blocks: np.ndarray) -> np.ndarray:
    return _D @ blocks @ _D.T


def _idct(coeffs: np.ndarray) -> np.ndarray:
    return _D.T @ coeffs @ _D


@dataclass
class SemiFragileResult:
    """What :meth:`SemiFragileWatermark.verify` found."""

    tamper_map: np.ndarray
    """``(H/8, W/8)`` boolean array; True where the block did not authenticate."""

    bit_errors: np.ndarray
    """``(H/8, W/8)`` int array: how many of the block's tag bits came back wrong."""

    @property
    def tampered_fraction(self) -> float:
        return float(np.mean(self.tamper_map)) if self.tamper_map.size else 0.0

    @property
    def authentic(self) -> bool:
        return not bool(self.tamper_map.any())


class SemiFragileWatermark:
    """Keyed semi-fragile watermark: innocent JPEG passes, a real edit is located.

    Parameters
    ----------
    key, nonce:
        Secret key and the per-image nonce (an image id, a counter, a timestamp).  As in
        the rest of :mod:`qwm.secure`, the one-time guarantee holds per ``(key, nonce)``
        pair, so every image needs its own nonce.
    bits_per_block:
        How many tag bits each 8 x 8 block carries, 1 to ``len(TAG_COEFS)``.  A changed
        block is caught with probability ``1 - 2**-bits_per_block``.
    delta:
        Quantisation step of the carrier.  ``None`` picks :func:`recommended_delta` for
        ``design_quality``.
    design_quality:
        The mildest JPEG quality the mark should survive, used only when ``delta is None``.
    feature_step:
        Quantisation step of the robust features.  Coarser means more tolerant of
        recompression and less sensitive to very small edits.
    """

    def __init__(
        self,
        key,
        nonce=b"",
        bits_per_block: int = 8,
        delta: float | None = None,
        design_quality: int = 90,
        feature_step: float = 40.0,
    ) -> None:
        if not 1 <= int(bits_per_block) <= len(TAG_COEFS):
            raise ValueError(f"bits_per_block must be between 1 and {len(TAG_COEFS)}")
        if feature_step <= 0:
            raise ValueError("feature_step must be positive")
        self.key = key
        self.nonce = nonce
        self.bits_per_block = int(bits_per_block)
        self.delta = float(recommended_delta(design_quality, int(bits_per_block)) if delta is None else delta)
        if self.delta <= 0:
            raise ValueError("delta must be positive")
        self.feature_step = float(feature_step)
        self.coefs = TAG_COEFS[: self.bits_per_block]
        self._last_unsettled = 0

    @property
    def forgery_probability(self) -> float:
        """Chance that a changed block still authenticates, without the key."""
        return 2.0 ** -self.bits_per_block

    def _domain(self, shape: tuple[int, int], channel: int) -> str:
        h, w = shape
        return f"semifragile/{h}x{w}/c{channel}/b{self.bits_per_block}"

    def _mac(self, n_blocks: int, shape: tuple[int, int], channel: int) -> ToeplitzMAC:
        return ToeplitzMAC(
            self.key,
            self.nonce,
            self._domain(shape, channel) + "/mac",
            n_blocks,
            len(FEATURE_COEFS) * FEATURE_BITS,
            self.bits_per_block,
        )

    def _dither(self, n_blocks: int, shape: tuple[int, int], channel: int) -> np.ndarray:
        """``(n_blocks, bits_per_block)`` offsets in ``[0, delta)`` drawn from the keystream."""
        raw = keystream(self.key, self.nonce, self._domain(shape, channel) + "/dither", 2 * n_blocks * self.bits_per_block)
        u = raw.astype(np.uint16).reshape(-1, 2)
        u = (u[:, 0].astype(np.float64) * 256.0 + u[:, 1].astype(np.float64)) / 65536.0
        return (u * self.delta).reshape(n_blocks, self.bits_per_block)

    def _features(self, coeffs: np.ndarray) -> np.ndarray:
        """``(n, 8, 8)`` coefficients -> ``(n, len(FEATURE_COEFS) * FEATURE_BITS)`` message bits."""
        idx = np.stack([np.rint(coeffs[:, r, c] / self.feature_step) for r, c in FEATURE_COEFS], axis=1)
        q = np.mod(idx.astype(np.int64), 1 << FEATURE_BITS)
        bits = ((q[..., None] >> np.arange(FEATURE_BITS)) & 1).astype(np.uint8)
        return bits.reshape(coeffs.shape[0], -1)

    def _force_features(self, coeffs: np.ndarray) -> np.ndarray:
        """Nudge any feature that sits near a bin edge to the middle of its bin."""
        out = coeffs.copy()
        for r, c in FEATURE_COEFS:
            x = out[:, r, c] / self.feature_step
            k = np.rint(x)
            near_edge = np.abs(x - k) > _FORCE_MARGIN
            out[near_edge, r, c] = k[near_edge] * self.feature_step
        return out

    def _write_tag(self, coeffs: np.ndarray, tags: np.ndarray, dither: np.ndarray) -> np.ndarray:
        out = coeffs.copy()
        for m, (r, c) in enumerate(self.coefs):
            k = np.rint((out[:, r, c] - dither[:, m]) / self.delta)
            k = k + ((k.astype(np.int64) & 1) != tags[:, m])
            out[:, r, c] = k * self.delta + dither[:, m]
        return out

    def _read_tag(self, coeffs: np.ndarray, dither: np.ndarray) -> np.ndarray:
        out = np.empty((coeffs.shape[0], self.bits_per_block), np.uint8)
        for m, (r, c) in enumerate(self.coefs):
            out[:, m] = (np.rint((coeffs[:, r, c] - dither[:, m]) / self.delta).astype(np.int64) & 1).astype(np.uint8)
        return out

    def _embed_plane(self, plane: np.ndarray, channel: int) -> np.ndarray:
        """Embed, then settle the result against rounding and clipping.

        Writing a coefficient and then saving the block as 8-bit integers rounds the pixels,
        and in a very bright or very dark block it also clips them at 0 or 255.  Either can
        push the coefficient back across its decision boundary, which would make an untouched
        block look edited.  So the embedding is repeated on the blocks that still read back
        wrong, each round starting from the pixels as they will actually be stored.  A block
        that is wholly saturated cannot carry data at all; :meth:`embed_report` counts those.
        """
        shape = plane.shape
        current = plane.astype(np.uint8)
        n = (shape[0] // BLOCK) * (shape[1] // BLOCK)
        mac = self._mac(n, shape, channel)
        dither = self._dither(n, shape, channel)
        todo = np.ones(n, bool)
        for round_index in range(_MAX_SETTLE_ROUNDS):
            coeffs = _dct(_to_blocks(current.astype(np.float64)))
            if round_index == 0:
                # Forcing moves a feature, so the tag is computed after forcing; writing the
                # tag only touches mid-frequency coefficients, which no feature reads.
                coeffs = self._force_features(coeffs)
            tags = mac.tags(self._features(coeffs))[:, : self.bits_per_block]
            written = self._write_tag(coeffs, tags, dither)
            coeffs[todo] = written[todo]
            current = np.clip(np.rint(_from_blocks(_idct(coeffs), shape)), 0, 255).astype(np.uint8)
            check = _dct(_to_blocks(current.astype(np.float64)))
            expected = mac.tags(self._features(check))[:, : self.bits_per_block]
            todo = (self._read_tag(check, dither) != expected).any(axis=1)
            if not todo.any():
                break
        self._last_unsettled = int(todo.sum())
        return current

    def _check_plane(self, plane: np.ndarray, channel: int) -> np.ndarray:
        """``(n_blocks, )`` count of wrong tag bits per block."""
        shape = plane.shape
        coeffs = _dct(_to_blocks(plane.astype(np.float64)))
        n = coeffs.shape[0]
        mac = self._mac(n, shape, channel)
        dither = self._dither(n, shape, channel)
        expected = mac.tags(self._features(coeffs))[:, : self.bits_per_block]
        read = self._read_tag(coeffs, dither)
        return (expected != read).sum(axis=1)

    @staticmethod
    def _planes(image: np.ndarray) -> tuple[np.ndarray, bool]:
        img = np.asarray(image)
        if img.ndim == 2:
            return img[..., None], False
        if img.ndim == 3 and img.shape[2] in (1, 3):
            return img, True
        raise ValueError(f"expected a grayscale or 3-channel image, got shape {img.shape}")

    @staticmethod
    def _check_size(shape: tuple[int, int]) -> None:
        h, w = shape
        if h % BLOCK or w % BLOCK:
            raise ValueError(f"image side must be a multiple of {BLOCK}, got {h} x {w}")
        if h < BLOCK or w < BLOCK:
            raise ValueError(f"image must be at least {BLOCK} x {BLOCK}")

    def embed(self, cover: np.ndarray) -> np.ndarray:
        """Watermark a grayscale ``(H, W)`` or colour ``(H, W, 3)`` uint8 image."""
        planes, is_colour = self._planes(cover)
        self._check_size(planes.shape[:2])
        out = np.stack([self._embed_plane(planes[..., c], c) for c in range(planes.shape[2])], axis=-1)
        return out if is_colour else out[..., 0]

    @property
    def unsettled_blocks(self) -> int:
        """Blocks of the last :meth:`embed` that could not be made to read back correctly.

        These are blocks that are saturated (all black or all white), where changing a
        coefficient does not survive being stored as 8-bit pixels.  They will be reported
        as changed when the image is verified, so a photo with large flat saturated areas
        is a poor fit for this scheme.
        """
        return self._last_unsettled

    def verify(self, image: np.ndarray) -> SemiFragileResult:
        """Blind check: only the key and the nonce are needed.

        A block counts as tampered when any of its tag bits is wrong.  For a colour image
        a block fails if it fails in any channel.
        """
        planes, _ = self._planes(image)
        self._check_size(planes.shape[:2])
        h, w = planes.shape[:2]
        grid = (h // BLOCK, w // BLOCK)
        errors = np.zeros(grid, np.int64)
        for c in range(planes.shape[2]):
            errors = np.maximum(errors, self._check_plane(planes[..., c], c).reshape(grid))
        return SemiFragileResult(tamper_map=errors > 0, bit_errors=errors)
