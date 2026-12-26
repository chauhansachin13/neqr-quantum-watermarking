"""
Key material for the keyed (secure) watermarking schemes.

Everything secret is derived from a user key and a per-image nonce with
SHAKE-256, an extendable-output function from the SHA-3 family, using
domain separation so that independent streams never overlap:

``keystream(key, nonce, domain, n)`` = SHAKE-256("qwm-v2" | domain | key | nonce)[:n]

Three primitives are built on top of it.

* :class:`ToeplitzMAC` - a one-time message authentication code
  ``tag = T_b . m  xor  c_b`` over GF(2), with a fresh random Toeplitz matrix
  ``T_b`` and mask ``c_b`` for every block ``b``.  Toeplitz matrices form an
  XOR-universal hash family (Krawczyk, CRYPTO 1994), so for any message
  ``m' != m`` an adversary who has seen ``(m, tag)`` but not the key forges a
  valid tag with probability exactly ``2**-tag_bits``.  The map is linear, so
  the quantum version is a network of CNOT gates (plus X gates for ``c_b``)
  with no ancilla qubits.
* :func:`keyed_derangement` - a permutation without fixed points, used to
  pick the partner block that stores another block's recovery data.  It is a
  Fisher-Yates shuffle driven directly by the keystream, so it does not depend
  on NumPy's random-number generators (whose streams may change between
  releases) and a watermark stays verifiable across library versions.

The one-time guarantee holds per (key, nonce) pair: watermarking two images
with the same key **and** nonce lets an attacker combine their blocks, so a
unique nonce (an image ID, a timestamp, a counter) should be used per image.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

__all__ = [
    "keystream",
    "keystream_bits",
    "ToeplitzMAC",
    "keyed_derangement",
    "keyed_spread_partners",
    "to_bytes",
]

_PREFIX = b"qwm-v2"


def to_bytes(value) -> bytes:
    """Encode a key or nonce given as ``str`` / ``bytes`` / ``int`` / ``None``."""
    if value is None:
        return b""
    if isinstance(value, bytes):
        return value
    if isinstance(value, bytearray | memoryview):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, int | np.integer):
        return str(int(value)).encode("ascii")
    raise TypeError(f"cannot use {type(value).__name__} as key material")


def _seed(key, nonce, domain: str) -> bytes:
    k, n, d = to_bytes(key), to_bytes(nonce), domain.encode("utf-8")
    if not k:
        raise ValueError("the secret key must not be empty")
    parts = [_PREFIX, d, k, n]
    return b"".join(len(p).to_bytes(4, "big") + p for p in parts)


def keystream(key, nonce, domain: str, n_bytes: int) -> np.ndarray:
    """``n_bytes`` pseudo-random bytes bound to ``(key, nonce, domain)``."""
    if n_bytes < 0:
        raise ValueError("n_bytes must be non-negative")
    return np.frombuffer(hashlib.shake_256(_seed(key, nonce, domain)).digest(int(n_bytes)), dtype=np.uint8).copy()


def keystream_bits(key, nonce, domain: str, shape) -> np.ndarray:
    """Pseudo-random bits (``uint8`` 0/1) of the given shape."""
    shape = (shape,) if isinstance(shape, int | np.integer) else tuple(shape)
    n_bits = int(np.prod(shape))
    raw = keystream(key, nonce, domain, (n_bits + 7) // 8)
    return np.unpackbits(raw, bitorder="little")[:n_bits].reshape(shape)


@dataclass
class ToeplitzMAC:
    """Per-block one-time MAC ``tag_b(m) = T_b m xor c_b`` over GF(2).

    Parameters
    ----------
    key, nonce:
        Secret key and per-image nonce.
    domain:
        Domain-separation label (scheme, image shape, channel).
    n_blocks:
        Number of blocks that each get an independent ``(T_b, c_b)``.
    msg_bits, tag_bits:
        Message length ``L`` and tag length ``t``.  ``T_b`` is a ``t x L``
        Toeplitz matrix defined by ``t + L - 1`` random bits.
    """

    key: object
    nonce: object
    domain: str
    n_blocks: int
    msg_bits: int
    tag_bits: int

    def __post_init__(self) -> None:
        if self.msg_bits < 1 or self.tag_bits < 1:
            raise ValueError("msg_bits and tag_bits must be positive")
        diag_len = self.tag_bits + self.msg_bits - 1
        bits = keystream_bits(self.key, self.nonce, f"mac|{self.domain}", (self.n_blocks, diag_len + self.tag_bits))
        self._diag = bits[:, :diag_len]
        self._mask = bits[:, diag_len:]
        i = np.arange(self.tag_bits)[:, None]
        j = np.arange(self.msg_bits)[None, :]
        self._index = i - j + self.msg_bits - 1  # T[i, j] = diag[i - j + L - 1]

    @property
    def forgery_probability(self) -> float:
        return 2.0 ** (-self.tag_bits)

    def matrix(self, block: int) -> np.ndarray:
        """The ``t x L`` Toeplitz matrix of one block."""
        return self._diag[block][self._index]

    def mask(self, block: int) -> np.ndarray:
        return self._mask[block].copy()

    def tags(self, messages: np.ndarray) -> np.ndarray:
        """Tags of all blocks at once: ``messages`` has shape ``(n_blocks, msg_bits)``."""
        m = np.asarray(messages, dtype=np.uint8)
        if m.shape != (self.n_blocks, self.msg_bits):
            raise ValueError(f"expected messages of shape {(self.n_blocks, self.msg_bits)}, got {m.shape}")
        out = np.empty((self.n_blocks, self.tag_bits), dtype=np.uint8)
        # process in chunks to bound memory for large images
        step = max(1, 4_000_000 // (self.tag_bits * self.msg_bits))
        for s in range(0, self.n_blocks, step):
            t = self._diag[s : s + step][:, self._index]  # (chunk, t, L)
            out[s : s + step] = (np.einsum("btl,bl->bt", t, m[s : s + step], dtype=np.int64) & 1).astype(np.uint8)
        return out ^ self._mask

    def tag(self, block: int, message) -> np.ndarray:
        m = np.asarray(message, dtype=np.int64)
        return ((self.matrix(block).astype(np.int64) @ m) & 1).astype(np.uint8) ^ self._mask[block]


def _keyed_permutation(words: np.ndarray, m: int) -> np.ndarray:
    """Fisher-Yates over ``range(m)`` driven by 64-bit keystream words."""
    perm = list(range(m))
    for i in range(m - 1, 0, -1):
        j = int(words[i] % (i + 1))
        perm[i], perm[j] = perm[j], perm[i]
    return np.asarray(perm, dtype=np.int64)


def keyed_spread_partners(key, nonce, domain: str, hb: int, wb: int) -> tuple[np.ndarray, np.ndarray]:
    """Two keyed partner maps that place a block's copies half a grid away.

    A uniform random derangement, which is what :func:`keyed_derangement` gives, puts a
    block's backup copy anywhere -- including right beside it.  Edits are not spread out
    like that: they are contiguous.  So for an edited region covering a fraction ``a`` of
    the image, the chance that a block *and both its partners* fall inside it is about
    ``a ** 2``, and those blocks have no surviving copy to repair from.  Measured on a
    32 x 32 block grid, that is 6.1 % of the edited blocks when the edit is a square half
    the image wide -- a quarter of its area -- against ``a ** 2`` = 6.25 %.

    This construction removes that term for contiguous edits instead of coding against it.
    The primary copy of block ``(r, c)`` goes to row ``r + hb // 2``, and the secondary to
    column ``c + wb // 2``, so a single edit must span half the grid in one direction
    before it can take a block and its primary copy, and half the other way for the
    secondary.  Which block in that far row or column is still chosen by the key.

    That hides the map from someone reading this description, not from someone holding the
    marked file: embedding leaves the top six bits of every pixel alone, so re-encoding the
    published image and matching the carried codes against each block's own code pins the
    primary partner exactly.  Treat placement as a robustness measure, not a secret.

    Edits that are *not* contiguous -- scattered single blocks -- are unaffected: nothing
    about where copies are placed can help when the edit is spread as thinly as the copies.

    **What this costs, including where it loses.** The offset is public, so an edit can be
    shaped around it.  Over 24 keys on a 32 x 32 grid, for edits all covering a quarter of
    the grid, the share of edited blocks left with no surviving copy is:

    ==========================================  ========  ==================
    edit shape, all a quarter of the area         spread   uniform partners
    ==========================================  ========  ==================
    one square                                     0.0 %              6.3 %
    one 8-row band                                 0.0 %              6.5 %
    two 4-row bands exactly 16 rows apart         23.9 %              5.9 %
    8 single rows, each paired with ``r + 16``    23.9 %              5.9 %
    ==========================================  ========  ==================

    Spreading wins outright against any ordinary edit and loses by a factor of four against
    one built around the offset, because every block of the first band keeps its primary
    copy in the second.  What it does not change is a targeted attacker's bill: since the
    map is readable from the published file, denying recovery of one *chosen* block costs
    three blocks -- the block and the two carriers it names -- under either layout.
    Detection is unaffected either way:
    :meth:`~qwm.secure.recovery.DualPartnerSelfRecoveringWatermark._check`
    recomputes a block's tag from its own bits and never consults this map, so every block
    touched is still reported as edited.  (The tag *value* does depend on the layout, which
    is why it is part of the MAC domain.)  Pass ``layout="random"`` to
    :class:`~qwm.secure.recovery.DualPartnerSelfRecoveringWatermark` to take the old
    trade instead.
    """
    n = hb * wb
    if n < 2:
        raise ValueError("a derangement needs at least two elements")
    if hb < 2 or wb < 2:
        # One row or one column of blocks leaves a single direction to spread in, so the
        # offset is forced and the key would control nothing about where that copy lives.
        # Keeping copies unpredictable matters more than spreading them, so fall back.
        return _make_disjoint(
            keyed_derangement(key, nonce, f"{domain}|p1", n),
            keyed_derangement(key, nonce, f"{domain}|p2", n),
            n,
        )

    # one independent block of words per source row for p1, per source column for p2
    words = keystream(key, nonce, f"spread|{domain}", 8 * (2 * n + 8)).view(">u8").astype(object)

    p1 = np.empty(n, dtype=np.int64)
    for r in range(hb):
        cols = _keyed_permutation(words[r * wb : (r + 1) * wb], wb)
        p1[r * wb + np.arange(wb)] = ((r + hb // 2) % hb) * wb + cols

    p2 = np.empty(n, dtype=np.int64)
    for c in range(wb):
        rows = _keyed_permutation(words[n + c * hb : n + (c + 1) * hb], hb)
        p2[np.arange(hb) * wb + c] = rows * wb + (c + wb // 2) % wb

    return _make_disjoint(p1, p2, n, hb, wb)


def _make_disjoint(
    p1: np.ndarray, p2: np.ndarray, n: int, hb: int = 0, wb: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure ``p2[i] != p1[i]`` while keeping ``p2`` a permutation with no fixed point.

    Repairing a clash by swapping two of ``p2``'s entries works for every size but three.
    At ``n == 3`` the only derangements are the two 3-cycles, so ``p1 == p2`` outright for
    about half of all keys, and *every* transposition of a 3-cycle creates a fixed point --
    there is no swap to make.  The other 3-cycle is the square of the first, so that is
    what is used instead.  Without this, a 1x3 or 3x1 block grid (an image 8 pixels tall or
    wide) stores both of a block's copies in one block, and the secondary layer is dead
    weight.

    When ``hb`` and ``wb`` are given, a swap prefers a candidate in ``i``'s own column --
    every entry of ``p2`` sits in its source block's far column, so swapping within a column
    keeps both entries where they belong -- and among those the one leaving ``p2[i]``
    furthest from block ``i``.  On a grid only two or three columns wide the nearest
    candidate otherwise sits in the host's own column, beside its primary copy, so a
    one-column stripe can take a block and both of its copies.

    Without a grid the first valid candidate is taken instead, because that path serves the
    uniform layout, whose map has to stay bit-identical to every released version.
    """
    if n < 3:
        return p1, p2

    def far(a: int, b: int) -> int:
        """How far apart two blocks are, as a tamper region would have to reach."""
        if hb and wb:
            return max(abs(a // wb - b // wb), abs(a % wb - b % wb))
        return min((a - b) % n, (b - a) % n)

    for i in range(n):
        if p2[i] != p1[i]:
            continue
        best, best_rank = -1, (-1, -1, -1)
        for step in range(1, n):
            j = (i + step) % n
            # the swap must not create a fixed point, a new clash, or undo this one
            if p2[j] == p1[i] or p2[i] == p1[j] or p2[j] == i or p2[i] == j:
                continue
            if not (hb and wb):
                # No grid: this is the uniform layout, whose map must stay bit-identical to
                # every released version, so take the first valid candidate as it always has.
                # Choosing a better one here silently moved two or three of p2's entries and
                # left pre-3.5.0 photos verifying clean and then repairing from the wrong
                # blocks -- the very failure signing the layout was meant to end.
                best = j
                break
            # Every entry of p2 sits in its source block's far column, so swapping two
            # entries of the same column keeps both in the right column and moves only the
            # row, which the key chose anyway.  Prefer those, then the candidate that leaves
            # p2[i] furthest from block i, which is what this is for; ``far(p2[i], j)`` only
            # breaks ties, since displacing the other entry matters less than placing this one.
            same_column = j % wb == i % wb
            rank = (same_column, far(int(p2[j]), i), far(int(p2[i]), j))
            if rank > best_rank:
                best, best_rank = j, rank
        if best >= 0:
            p2[i], p2[best] = p2[best], p2[i]

    clashes = np.flatnonzero(p1 == p2)
    if len(clashes):
        # no swap exists (n == 3): the square of a 3-cycle is the other 3-cycle
        squared = p2[p2]
        if not (squared == np.arange(n)).any() and not (squared == p1).any():
            p2 = squared
    return p1, p2


def keyed_derangement(key, nonce, domain: str, n: int) -> np.ndarray:
    """A keyed permutation of ``range(n)`` with no fixed points (``n >= 2``)."""
    if n < 2:
        raise ValueError("a derangement needs at least two elements")
    words = keystream(key, nonce, f"perm|{domain}", 8 * n).view(">u8").astype(object)
    perm = list(range(n))
    for i in range(n - 1, 0, -1):  # Fisher-Yates driven by 64-bit keystream words
        j = int(words[i] % (i + 1))
        perm[i], perm[j] = perm[j], perm[i]
    perm = np.asarray(perm, dtype=np.int64)
    fixed = np.flatnonzero(perm == np.arange(n))
    if len(fixed) >= 2:  # rotate the fixed points among themselves
        perm[fixed] = np.roll(fixed, -1)
    elif len(fixed) == 1:  # swap the single fixed point with a keyed partner
        f = int(fixed[0])
        j = int(words[0] % (n - 1))
        j = j + 1 if j >= f else j
        perm[f], perm[j] = perm[j], perm[f]
    return perm
