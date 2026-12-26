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

How it works, per 16 x 16 cell
------------------------------
A *cell* is a 2 x 2 group of 8 x 8 blocks.  The four blocks of a cell are authenticated
together by one tag, and each block carries a quarter of it, so eight carriers per block
make a 32-bit tag and a forgery bound of ``2 ** -32`` for the whole cell.  Changing any one
block breaks its cell's tag.  Tamper maps are reported per cell, which is coarser than the
fragile scheme's 2 x 2 blocks; that is the price of surviving compression at all.

1. **Robust features.**  Each block's low-frequency DCT coefficients are quantised with a
   coarse step (:data:`FEATURE_COEFS`, ``feature_step``).  They carry the block's coarse
   content and barely move under mild JPEG, so the feature survives recompression but
   changes as soon as the content is really edited.
2. **Keyed tag.**  The feature bits of the cell's four blocks are authenticated together
   with the project's existing :class:`~qwm.secure.keys.ToeplitzMAC` (SHAKE-256 keystream,
   a fresh Toeplitz matrix and mask per cell).
3. **Dithered QIM carries the tag.**  Each tag bit is written into one mid-frequency DCT
   coefficient by quantisation index modulation: the coefficient is moved to the nearest
   multiple of ``delta`` whose index has the wanted parity, offset by a per-coefficient
   dither drawn from the keystream.  The dither matters: without it the decision boundary
   can land exactly on JPEG's own reconstruction grid, which produced a stubborn ~11 %
   error floor at some step sizes in testing.  With it the floor disappears at every step.
4. **Boundary forcing and headroom.**  A feature sitting close to a quantisation boundary
   would flip under the smallest change, so it is pushed just inside its bin first.  A
   block that would clip at 0 or 255 is found by a trial embedding and given a few levels
   of room before anything is written.

Verification is blind: the receiver recomputes the features of the cell it was given,
recomputes the expected tag from the key, reads the carried tag out of the mid-frequency
coefficients and compares.  Nothing but the key and the nonce is needed.

Measured behaviour (``qwm robust-study``, six 256 x 256 photographs)
-------------------------------------------------------------------
======================  ==========  =================  ======  =====================
carrier bits per block  quality     innocent JPEG Q95  Q90     a spliced cell caught
======================  ==========  =================  ======  =====================
2 (tag ``2 ** -8``)     40.57 dB    0.00 %             0.00 %  100 %
4 (tag ``2 ** -16``)    38.95 dB    0.00 %             0.07 %  100 %
8 (tag ``2 ** -32``)    34.77 dB    0.20 %             0.59 %  100 %
======================  ==========  =================  ======  =====================

Written text is caught in 96 % of the cells it touches and an erased region in 100 %.
For comparison, the fragile keyed scheme loses 31.5 % of its blocks at JPEG quality 100 and
98.9 % at quality 95, so it cannot be checked at all after any lossy save.

Where it does not work
----------------------
A block that is saturated (a large area of pure black or pure white) cannot hold a
coefficient, because writing one and storing the result as 8-bit pixels clips it straight
back.  The trial embedding and the headroom above bring ``astronaut``, 13 % of whose pixels
are the pure black of space, down to the same zero false alarms as the other photographs.
:attr:`SemiFragileWatermark.unsettled_blocks` reports any block that still could not be
settled, and a picture that is mostly flat saturated area remains a poor fit.

What an attacker who does not have the key can still do
------------------------------------------------------
The verifier reads 18 of each block's 64 coefficients: the fourteen it authenticates and
the four that carry the tag.  Someone who knows the scheme but not the key can therefore
edit a block and then put those eighteen coefficients back, and the tag will still check
out; measured, only 3 % of the edited cells are reported.  What saves the picture is that
those eighteen are its low frequencies, so the forgery is pinned near what it was trying
to change: measured, 24.0 dB from the protected image, where a free splice reaches 12.8 dB.
The fragile schemes in :mod:`qwm.secure` do not have this opening, because they
authenticate every bit of every pixel; it is the price of tolerating recompression at all.
``tests/test_robust.py`` pins the 24 dB so it cannot quietly get worse.

``bits_per_block`` trades picture quality against the strength of the cell tag, and
``delta`` trades picture quality against how hard a JPEG save the mark survives.
:func:`recommended_delta` picks a step from the JPEG quantisation table for the carriers
that are actually used.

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

#: blocks per side of one authenticated cell; a cell is CELL * BLOCK pixels square
CELL = 2

#: JPEG's level shift, so the coefficients match what a JPEG encoder sees
_LEVEL = 128.0

def _zigzag() -> list[tuple[int, int]]:
    """The 8 x 8 positions in JPEG's zigzag order, lowest frequency first."""
    return sorted(
        ((u, v) for u in range(BLOCK) for v in range(BLOCK)),
        key=lambda p: (p[0] + p[1], p[0] if (p[0] + p[1]) % 2 else p[1]),
    )


#: how many coefficients of each block are authenticated.  More of them means a forger who
#: edits a block and then restores whatever the verifier reads is held closer to the original
#: (measured: 21.4 dB of head-room with four, 25.1 dB with fourteen), and it costs almost no
#: robustness, because these are all low-frequency coefficients that JPEG keeps.
FEATURE_COUNT = 14

#: mid-frequency coefficients that carry the tag bits, in order.
#: They run along the low diagonals, where JPEG still keeps enough precision; the order was
#: chosen by measurement, because carriers further out raised the false-alarm rate.
TAG_COEFS: tuple[tuple[int, int], ...] = (
    (0, 3), (1, 2), (2, 1), (3, 0), (4, 0), (3, 1), (2, 2), (1, 3),
    (0, 4), (2, 3), (3, 2), (4, 1),
)

#: low-frequency coefficients whose coarse value is the block's robust feature.  They are the
#: lowest coefficients that are not carriers, so a feature and a carrier never collide.
FEATURE_COEFS: tuple[tuple[int, int], ...] = tuple(c for c in _zigzag() if c not in TAG_COEFS)[:FEATURE_COUNT]

#: bits taken from the quantised DC and from each quantised low AC coefficient
DC_BITS = 6
AC_BITS = 4

#: a feature closer than this (in units of the feature step) to a bin edge is nudged to the centre
_FORCE_MARGIN = 0.34

#: how many times the embedding is repeated to settle rounding and clipping
_MAX_SETTLE_ROUNDS = 6

#: pixel range left free in a block that would otherwise clip, so the carrier has room
_HEADROOM = 4

#: how many JPEG steps a feature's own quantisation step must cover at the design quality
_FEATURE_MARGIN = 6.0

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


def _jpeg_table(design_quality: int) -> np.ndarray:
    q = int(design_quality)
    if not 1 <= q <= 100:
        raise ValueError("design_quality must be between 1 and 100")
    scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    return np.clip(np.floor((_JPEG_LUMA * scale + 50) / 100), 1, 255)


def recommended_delta(design_quality: int = 90, bits_per_block: int = 4, margin: float = 4.0) -> float:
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
    if not 1 <= int(bits_per_block) <= len(TAG_COEFS):
        raise ValueError(f"bits_per_block must be between 1 and {len(TAG_COEFS)}")
    table = _jpeg_table(q)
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
    return _D @ (blocks - _LEVEL) @ _D.T


def _idct(coeffs: np.ndarray) -> np.ndarray:
    return _D.T @ coeffs @ _D + _LEVEL


def _cell_index(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, int]:
    """Block index -> (cell it belongs to, its slot in that cell, number of cells)."""
    h, w = shape
    bh, bw = h // BLOCK, w // BLOCK
    by, bx = np.divmod(np.arange(bh * bw), bw)
    return (by // CELL) * (bw // CELL) + (bx // CELL), (by % CELL) * CELL + (bx % CELL), (bh // CELL) * (bw // CELL)


@dataclass
class SemiFragileResult:
    """What :meth:`SemiFragileWatermark.verify` found."""

    tamper_map: np.ndarray
    """``(H/16, W/16)`` boolean array; True where the cell did not authenticate."""

    bit_errors: np.ndarray
    """``(H/16, W/16)`` int array: how many of the cell's tag bits came back wrong."""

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
        bits_per_block: int = 4,
        delta: float | None = None,
        design_quality: int = 90,
        feature_step: float = 40.0,
        feature_step_ac: float | None = None,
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
        self.feature_step_ac = float(0.6 * feature_step if feature_step_ac is None else feature_step_ac)
        if self.feature_step_ac <= 0:
            raise ValueError("feature_step_ac must be positive")
        # A feature high up the zigzag is quantised hard by JPEG, so its own step has to be at
        # least as coarse as what JPEG will do to it at the design quality; otherwise an
        # innocent save flips the feature and the cell looks edited.
        table = _jpeg_table(design_quality)
        self.feature_steps = tuple(
            self.feature_step if i == 0 else max(self.feature_step_ac, _FEATURE_MARGIN * float(table[r, c]))
            for i, (r, c) in enumerate(FEATURE_COEFS)
        )
        self.coefs = TAG_COEFS[: self.bits_per_block]
        #: tag bits per cell: every block of the cell carries its own share
        self.tag_bits = CELL * CELL * self.bits_per_block
        self._last_unsettled = 0

    @property
    def forgery_probability(self) -> float:
        """Chance that a changed cell still authenticates, without the key.

        The four blocks of a cell share one tag, so the whole tag protects each of them:
        eight carriers per block give a 32-bit tag and a bound of ``2 ** -32``.
        """
        return 2.0**-self.tag_bits

    def _domain(self, shape: tuple[int, int], channel: int) -> str:
        h, w = shape
        return f"semifragile/{h}x{w}/c{channel}/b{self.bits_per_block}/cell{CELL}"

    def _mac(self, n_cells: int, shape: tuple[int, int], channel: int) -> ToeplitzMAC:
        """One tag per cell, over the feature bits of all the blocks in that cell."""
        return ToeplitzMAC(
            self.key,
            self.nonce,
            self._domain(shape, channel) + "/mac",
            n_cells,
            CELL * CELL * self.feature_bit_count,
            self.tag_bits,
        )

    def _cell_tags(self, coeffs, cells, slot, n_cells, mac) -> np.ndarray:
        """``(n_blocks, bits_per_block)`` tag bits, each block carrying its slice of its cell's tag."""
        fb = self._features(coeffs)
        k = fb.shape[1]
        message = np.zeros((n_cells, CELL * CELL * k), np.uint8)
        message[cells[:, None], slot[:, None] * k + np.arange(k)[None, :]] = fb
        tags = mac.tags(message)[:, : self.tag_bits]
        share = np.arange(self.bits_per_block)
        return tags[cells[:, None], slot[:, None] * self.bits_per_block + share[None, :]]

    def _dither(self, n_blocks: int, shape: tuple[int, int], channel: int) -> np.ndarray:
        """``(n_blocks, bits_per_block)`` offsets in ``[0, delta)`` drawn from the keystream."""
        raw = keystream(self.key, self.nonce, self._domain(shape, channel) + "/dither", 2 * n_blocks * self.bits_per_block)
        u = raw.astype(np.uint16).reshape(-1, 2)
        u = (u[:, 0].astype(np.float64) * 256.0 + u[:, 1].astype(np.float64)) / 65536.0
        return (u * self.delta).reshape(n_blocks, self.bits_per_block)

    def _features(self, coeffs: np.ndarray) -> np.ndarray:
        """``(n, 8, 8)`` coefficients -> ``(n, feature_bits)`` message bits for each block."""
        parts = []
        for i, (r, c) in enumerate(FEATURE_COEFS):
            step = self.feature_steps[i]
            nbits = DC_BITS if i == 0 else AC_BITS
            q = np.mod(np.rint(coeffs[:, r, c] / step).astype(np.int64), 1 << nbits)
            parts.append((q[:, None] >> np.arange(nbits)) & 1)
        return np.concatenate(parts, axis=1).astype(np.uint8)

    @property
    def feature_bit_count(self) -> int:
        return DC_BITS + AC_BITS * (len(FEATURE_COEFS) - 1)

    def _force_features(self, coeffs: np.ndarray) -> np.ndarray:
        """Push any feature that sits near a bin edge away from it, by ``_FORCE_MARGIN``.

        A feature sitting on a boundary would flip under the smallest change, which would
        make an untouched block look edited after a harmless save.  Moving it just inside
        its bin costs a little picture quality and buys that stability back.
        """
        out = coeffs.copy()
        for i, (r, c) in enumerate(FEATURE_COEFS):
            step = self.feature_steps[i]
            margin = _FORCE_MARGIN * step
            v = out[:, r, c]
            centre = np.rint(v / step) * step
            off = v - centre
            need = (step / 2.0 - np.abs(off)) < margin
            direction = np.where(off == 0, 1.0, np.sign(off))
            out[need, r, c] = (centre + direction * (step / 2.0 - margin))[need]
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
        n = (shape[0] // BLOCK) * (shape[1] // BLOCK)
        cells, slot, n_cells = _cell_index(shape)
        mac = self._mac(n_cells, shape, channel)
        dither = self._dither(n, shape, channel)
        current = self._make_headroom(plane.astype(np.uint8), cells, slot, n_cells, mac, dither)
        todo = np.ones(n, bool)
        for round_index in range(_MAX_SETTLE_ROUNDS):
            coeffs = _dct(_to_blocks(current.astype(np.float64)))
            if round_index == 0:
                # Forcing moves a feature, so the tag is computed after forcing; writing the
                # tag only touches mid-frequency coefficients, which no feature reads.
                coeffs = self._force_features(coeffs)
            written = self._write_tag(coeffs, self._cell_tags(coeffs, cells, slot, n_cells, mac), dither)
            coeffs[todo] = written[todo]
            current = np.clip(np.rint(_from_blocks(_idct(coeffs), shape)), 0, 255).astype(np.uint8)
            check = _dct(_to_blocks(current.astype(np.float64)))
            expected = self._cell_tags(check, cells, slot, n_cells, mac)
            todo = (self._read_tag(check, dither) != expected).any(axis=1)
            if not todo.any():
                break
        self._last_unsettled = int(todo.sum())
        return current

    def _make_headroom(self, plane, cells, slot, n_cells, mac, dither) -> np.ndarray:
        """Give the blocks that would clip a little room, before anything is written.

        A block of pure black or pure white has nowhere to put the carrier: the pixels run
        past 0 or 255 and are clipped straight back, so the tag never survives being stored.
        A trial embedding finds exactly those blocks, and only in them are the extreme
        pixels pulled a few levels inside the range.  Nothing else in the picture moves.
        """
        shape = plane.shape
        coeffs = self._force_features(_dct(_to_blocks(plane.astype(np.float64))))
        trial = _idct(self._write_tag(coeffs, self._cell_tags(coeffs, cells, slot, n_cells, mac), dither))
        clipping = (trial.min(axis=(1, 2)) < 0) | (trial.max(axis=(1, 2)) > 255)
        if not clipping.any():
            return plane
        mask = np.kron(clipping.reshape(shape[0] // BLOCK, shape[1] // BLOCK), np.ones((BLOCK, BLOCK), bool))
        out = plane.copy()
        out[mask & (out < _HEADROOM)] = _HEADROOM
        out[mask & (out > 255 - _HEADROOM)] = 255 - _HEADROOM
        return out

    def _check_plane(self, plane: np.ndarray, channel: int) -> np.ndarray:
        """``(n_cells, )`` count of wrong tag bits per cell."""
        shape = plane.shape
        coeffs = _dct(_to_blocks(plane.astype(np.float64)))
        n = coeffs.shape[0]
        cells, slot, n_cells = _cell_index(shape)
        mac = self._mac(n_cells, shape, channel)
        dither = self._dither(n, shape, channel)
        wrong = (self._cell_tags(coeffs, cells, slot, n_cells, mac) != self._read_tag(coeffs, dither)).sum(axis=1)
        return np.bincount(cells, weights=wrong, minlength=n_cells).astype(np.int64)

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
        side = BLOCK * CELL
        if h % side or w % side:
            raise ValueError(f"image side must be a multiple of {side}, got {h} x {w}")
        if h < side or w < side:
            raise ValueError(f"image must be at least {side} x {side}")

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
        grid = (h // (BLOCK * CELL), w // (BLOCK * CELL))
        errors = np.zeros(grid, np.int64)
        for c in range(planes.shape[2]):
            errors = np.maximum(errors, self._check_plane(planes[..., c], c).reshape(grid))
        return SemiFragileResult(tamper_map=errors > 0, bit_errors=errors)
