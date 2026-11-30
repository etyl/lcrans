"""lcrans.fixed: integer fixed-point math for the model builders. Accurate to a
few units of 2**-Q, and integer-only, so its outputs are frozen bit for bit."""

import hashlib
import math
from fractions import Fraction

import numpy as np
import pytest

from lcrans import fixed as F
from lcrans import gaussian, laplace, scale_grid


def _fx(x) -> int:
    return int(Fraction(x) * F.ONE)


def test_constants():
    assert F.LN2 / F.ONE == math.log(2.0)
    assert F.SQRT2 / F.ONE == math.sqrt(2.0)
    assert F._PI_G / (1 << F._QG) == math.pi
    assert F.SQRT2**2 <= 2 << (2 * F.Q) < (F.SQRT2 + 1) ** 2


@pytest.mark.parametrize("x", [0, 1e-12, 1e-3, 0.3, 0.69, 0.7, 1.0, 2.5, 3.0, 3.01, 5.0, 9.0, 40.0])
def test_functions_match_libm(x):
    tol = 1e-15
    for got, ref in ((F.exp_neg(_fx(x)), math.exp(-x)), (F.expm1_neg(_fx(x)), -math.expm1(-x)),
                     (F.erfc(_fx(x)), math.erfc(x))):
        assert abs(got / F.ONE - ref) <= tol * ref + 2.0 ** -F.Q * 8
    if x > 0:
        assert abs(F.ln(_fx(x), F.ONE) / F.ONE - math.log(x)) <= tol * abs(math.log(x)) + 2.0 ** -F.Q * 8
    if x < 30:
        assert abs(F.exp(_fx(x)) / F.ONE - math.exp(x)) <= tol * math.exp(x)
    # small arguments keep their relative precision
    assert F.expm1_neg(_fx(1e-12)) / F.ONE == pytest.approx(-math.expm1(-1e-12), rel=1e-12)


def test_domain_errors():
    for f in (F.exp_neg, F.expm1_neg, F.erfc):
        with pytest.raises(ValueError):
            f(-1)
    with pytest.raises(ValueError):
        F.ln(0)


def test_outputs_frozen():
    """Integer arithmetic only: these bits are the same on every platform; a
    change to them changes every model built from scales."""
    h = hashlib.sha256()
    for x in (0, 1, 12345, F.ONE // 3, F.LN2, F.ONE, 3 * F.ONE, 7 * F.ONE // 2, 40 * F.ONE):
        for v in (F.exp_neg(x), F.expm1_neg(x), F.erfc(x), F.exp(x // 7), F.ln(x + 1, 3)):
            h.update(v.to_bytes(64, "little", signed=True))
    h.update(scale_grid().tobytes())
    h.update(laplace(scale_grid(0.05, 2000.0, 8), precision=20).cdf.tobytes())
    h.update(gaussian(scale_grid(0.05, 2000.0, 8), precision=20).cdf.tobytes())
    assert h.hexdigest()[:16] == _FROZEN


def test_scale_grid_endpoints_and_geometry():
    g = scale_grid(0.11, 256.0, 64)
    assert g[0] == 0.11 and g[-1] == 256.0
    assert np.allclose(g, np.geomspace(0.11, 256.0, 64), rtol=1e-15, atol=0)
    assert scale_grid(2.0, 1.0, 3)[1] == pytest.approx(math.sqrt(0.5) * 2, rel=1e-15)
    assert len(scale_grid(n=0)) == 0 and scale_grid(3.0, 5.0, 1).tolist() == [3.0]
    with pytest.raises(ValueError):
        scale_grid(0.0, 1.0)


_FROZEN = "cd4489b587e5daa6"
