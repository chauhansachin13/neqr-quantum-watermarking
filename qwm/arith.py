"""
Integer reference of the reversible arithmetic modules (no Qiskit needed).

The Reverse Parallel Adder and Subtractor are quantum circuits
(:mod:`qwm.gates`), but what they compute on basis states is ordinary integer
arithmetic.  These three functions are that arithmetic.  The bit-exact
classical watermark code (:mod:`qwm.watermark`) and the gate classes both use
them, and the tests check the circuits against them on every input.

Keeping them here, outside :mod:`qwm.gates`, means that protecting and checking
a photo does not import Qiskit at all.
"""

from __future__ import annotations


def rpa_add(x: int, y: int, n: int | None = None) -> tuple[int, int]:
    """Reverse Parallel Adder on integers: ``(sum mod 2**n, carry_out)``."""
    if n is None:
        n = max(x.bit_length(), y.bit_length(), 1)
    s = x + y
    return s & ((1 << n) - 1), (s >> n) & 1


def rpa_carries(x: int, y: int, n: int) -> list[int]:
    """The adder's carry register ``z_0..z_{n-1}``."""
    out, c = [], 0
    for i in range(n):
        xi, yi = (x >> i) & 1, (y >> i) & 1
        c = (xi & yi) | ((xi ^ yi) & c)
        out.append(c)
    return out


def rps_subtract(x: int, y: int, n: int) -> tuple[int, int]:
    """Reverse Parallel Subtractor on integers: ``(x - y mod 2**n, borrow_out)``."""
    return (x - y) & ((1 << n) - 1), int(x < y)
