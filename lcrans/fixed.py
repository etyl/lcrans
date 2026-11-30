"""Portable fixed-point math on Python integers (``v`` stands for ``v / 2**Q``).

Integer arithmetic only, so results are bit-identical on every platform;
accurate to a few units of ``2**-Q``.
"""

from __future__ import annotations

import math
from fractions import Fraction

Q = 96
ONE = 1 << Q
_GUARD = 32
_QG = Q + _GUARD


def ratio(x) -> tuple[int, int]:
    """``(num, den)`` of an int, a Fraction or a finite float, exactly."""
    f = Fraction(x)
    return f.numerator, f.denominator


def _atanh_inv(d: int, q: int) -> int:
    total, k = 0, 0
    term = (1 << q) // d
    d2 = d * d
    while term:
        total += term // (2 * k + 1)
        term //= d2
        k += 1
    return total


LN2 = (2 * _atanh_inv(3, _QG)) >> _GUARD
_LN2_G = 2 * _atanh_inv(3, _QG)
def _atan_inv(d: int, q: int) -> int:
    total, k, sign = 0, 0, 1
    term = (1 << q) // d
    d2 = d * d
    while term:
        total += sign * (term // (2 * k + 1))
        term //= d2
        k += 1
        sign = -sign
    return total


_PI_G = 16 * _atan_inv(5, _QG) - 4 * _atan_inv(239, _QG)
SQRT2 = math.isqrt(2 << (2 * Q))
_INV_SQRT_PI_G = (1 << (2 * _QG)) // math.isqrt(_PI_G << _QG)


def exp_neg(x: int) -> int:
    """``exp(-x / ONE) * ONE`` for ``x >= 0``."""
    if x < 0:
        raise ValueError("exp_neg needs x >= 0")
    xg = x << _GUARD
    k, r = divmod(xg, _LN2_G)
    if k > Q + 1:
        return 0
    one = 1 << _QG
    total, term, n = one, one, 1
    while term:
        term = -((term * r) >> _QG) // n if term > 0 else ((-term * r) >> _QG) // n
        total += term
        n += 1
    return total >> (k + _GUARD)


def expm1_neg(x: int) -> int:
    """``(1 - exp(-x / ONE)) * ONE`` for ``x >= 0``, relatively precise for small ``x``."""
    if x < 0:
        raise ValueError("expm1_neg needs x >= 0")
    if x >= LN2:
        return ONE - exp_neg(x)
    xg = x << _GUARD
    total, term, n = 0, xg, 1
    while term:
        total += term
        n += 1
        term = -((term * xg) >> _QG) // n if term > 0 else ((-term * xg) >> _QG) // n
    return total >> _GUARD


_ERF_SERIES_MAX = 3 << Q


def erfc(u: int) -> int:
    """``erfc(u / ONE) * ONE`` for ``u >= 0``."""
    if u < 0:
        raise ValueError("erfc needs u >= 0")
    ug = u << _GUARD
    one = 1 << _QG
    if u < _ERF_SERIES_MAX:
        u2 = (ug * ug) >> _QG
        term, total, n = ug, 0, 0
        while term:
            total += term // (2 * n + 1) if term > 0 else -((-term) // (2 * n + 1))
            n += 1
            term = -((term * u2) >> _QG) // n if term > 0 else ((-term * u2) >> _QG) // n
        erf = (2 * total * _INV_SQRT_PI_G) >> _QG
        return max(0, one - erf) >> _GUARD
    # Continued fraction; its depth must depend on u only (deterministic).
    t = ug
    for n in range(20 + (700 << (2 * Q)) // (u * u), 0, -1):
        t = ug + ((n << (2 * _QG - 1)) // t)
    e = exp_neg((u * u) >> Q) << _GUARD
    return ((e * _INV_SQRT_PI_G) // t) >> _GUARD


def ln(num: int, den: int = 1) -> int:
    """``ln(num / den) * ONE`` for positive integers (may be < 0)."""
    if num <= 0 or den <= 0:
        raise ValueError("ln needs a positive argument")
    e = num.bit_length() - den.bit_length()
    a, b = (num, den << e) if e >= 0 else (num << -e, den)
    y = ((a - b) << _QG) // (a + b) if a >= b else -(((b - a) << _QG) // (a + b))
    y2 = (y * y) >> _QG
    total, term, k = 0, y, 0
    while term:
        total += term // (2 * k + 1) if term > 0 else -((-term) // (2 * k + 1))
        term = (term * y2) >> _QG if term > 0 else -((-term * y2) >> _QG)
        k += 1
    return (2 * total + e * _LN2_G) >> _GUARD


def exp(x: int) -> int:
    """``exp(x / ONE) * ONE`` for any integer ``x``."""
    if x <= 0:
        return exp_neg(-x)
    xg = x << _GUARD
    k, r = divmod(xg, _LN2_G)
    one = 1 << _QG
    total, term, n = one, one, 1
    while term:
        term = ((term * r) >> _QG) // n
        total += term
        n += 1
    return (total << k) >> _GUARD


def to_float(v: int, den: int = ONE) -> float:
    """``v / den`` as the nearest float."""
    return v / den
