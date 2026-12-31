"""Packed LSF widths stay positive where Doppler evaluates them past a chip.

The coefficients are fiber 274, chip a, of the joint-fit apLSF-53780015 in
apVisit coordinates (binsize 2, 4096 pixels): its wing sigma is 4.6-11.3 px
on the chip but negative ~800 px before it, inside Doppler's 25% model
padding, which made Doppler's chip-a model NaN.
"""

import numpy as np
import pytest

from apogee_drp.utils.lsf_parameters import (
    keep_widths_positive,
    pack_parameters,
    unpack_parameters,
)
from apogee_drp.utils.native_lsf import _doppler_safe

NPIX = 4096


# Free-wing joint fit of asLSF-49060033, fiber 255, chip a (native pixels).
LCO255 = dict(
    binsize=1.0, Xoffset=-3254.3454198716463, Horder=6, Porder=np.array([3, 0, 0, 3, 3, 3, 3]),
    GHcoefs=np.array([[0.98839517, -1.5483217e-05, 2.0204728e-08, -3.0373994e-12],
                      [0, 0, 0, 0],
                      [0, 0, 0, 0],
                      [0.10798941, 6.8697505e-05, -9.5229127e-09, -1.327812e-11],
                      [0.17967819, 2.2166663e-05, -2.5688537e-08, 7.5907902e-12],
                      [0.035427056, 2.641747e-05, -3.1698867e-09, -6.4262399e-12],
                      [0.08305557, -1.8521951e-05, -1.038546e-08, 7.208547e-12]]),
    Wproftype=1, nWpar=2, WPorder=np.array([3, 3]),
    Wcoefs=np.array([[0.08568122, 0.00010438022, 9.5926634e-09, -1.6059598e-11],
                     [1.6650835, -0.00083114721, 1.4630135e-06, 5.2953819e-10]]),
)


def fiber274(xoffset=-6444.8):
    return dict(
        binsize=2.0,
        Xoffset=xoffset,
        Horder=5,
        Porder=np.array([3, 0, 0, 3, 3, 3]),
        GHcoefs=np.array([
            [2.1884, -1.3054e-04, -1.3276e-09, 1.5809e-12],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [-7.8686e-02, 7.8442e-06, 1.3703e-09, -3.9904e-13],
            [9.7165e-02, -1.7136e-05, -1.4083e-09, 7.4705e-13],
            [4.1962e-02, 5.7190e-07, -2.0725e-09, 3.1957e-14],
        ]),
        Wproftype=1,
        nWpar=2,
        WPorder=np.array([3, 3]),
        Wcoefs=np.array([
            [5.0313e-02, 4.7185e-06, 1.6478e-09, -5.1148e-13],
            [7.1145, -1.8530e-03, 3.4051e-09, 5.4699e-11],
        ]),
    )


def widths(p, x):
    poly = np.polynomial.polynomial.polyval
    return poly(x + p["Xoffset"], p["GHcoefs"][0]), poly(x + p["Xoffset"], p["Wcoefs"][1])


def test_widths_already_positive_are_left_exactly_alone():
    p = fiber274(xoffset=-2059.0)  # the same polynomials on chip b
    q, change = keep_widths_positive(p, NPIX)
    assert q is p and change == 0.0


def test_negative_wing_width_off_the_chip_is_refitted():
    p = fiber274()
    x_out = np.arange(-0.3 * NPIX, 1.3 * NPIX)
    assert widths(p, x_out)[1].min() < 0
    q, change = keep_widths_positive(p, NPIX)
    core, wing = widths(q, x_out)
    assert core.min() > 0 and wing.min() > 0
    # On the chip the wing width follows the fit to about 1%.
    on = np.arange(NPIX, dtype=float)
    np.testing.assert_allclose(widths(q, on)[1], widths(p, on)[1], rtol=0.02)
    assert 0 < change < 0.02
    np.testing.assert_array_equal(q["GHcoefs"], p["GHcoefs"])
    np.testing.assert_array_equal(unpack_parameters(pack_parameters(q))["Wcoefs"][1][: q["WPorder"][1] + 1],
                                  q["Wcoefs"][1][: q["WPorder"][1] + 1])


def test_refit_changes_the_chip_as_little_as_possible():
    """LCO free wing: fiber 255, chip a, of asLSF-49060033 (1.39% profile change before)."""
    p = LCO255
    x_out = np.arange(-0.3 * 2048, 1.3 * 2048)
    assert widths(p, x_out)[1].min() < 0
    q, change = keep_widths_positive(p, 2048)
    core, wing = widths(q, x_out)
    on = np.arange(2048, dtype=float)
    floor = 0.25 * widths(p, on)[1].min()
    assert core.min() > 0 and wing.min() > floor
    assert wing.max() < 3 * widths(p, on)[1].max()
    np.testing.assert_allclose(widths(q, on)[1], widths(p, on)[1], rtol=0.02)
    _, error = _doppler_safe(pack_parameters(p), 0.0, 2048, np.arange(-16, 17))
    assert 0 < error < 0.005


def test_non_positive_width_on_the_chip_is_an_error():
    p = fiber274()
    p["Wcoefs"][1] = [-1.0, 0, 0, 0]
    with pytest.raises(ValueError, match="non-positive on the chip"):
        keep_widths_positive(p, NPIX)


def test_doppler_safe_bounds_the_profile_change():
    offsets = np.arange(-7, 8)
    good = pack_parameters(fiber274(xoffset=-2059.0))
    same, error = _doppler_safe(good, 0.001, NPIX, offsets)
    assert same is good and error == 0.001
    safe, error = _doppler_safe(pack_parameters(fiber274()), 0.0, NPIX, offsets)
    assert 0 < error < 0.01  # within the apLSF projection tolerance


@pytest.mark.parametrize("fixed", [False, True])
def test_doppler_kernel_past_the_chip(fixed):
    lsf = pytest.importorskip("doppler.lsf")
    packed = pack_parameters(fiber274())
    if fixed:
        packed, _ = _doppler_safe(packed, 0.0, NPIX, np.arange(-7, 8))
    wave = np.linspace(16955.0, 15800.0, NPIX)[:, None]
    model = lsf.GaussHermiteLsf(wave=wave, pars=packed[:, None], xtype="Pixels")
    kernel = np.asarray(model.anyarray(np.arange(-1300.0, 0.0, 10.0), order=0))
    # Unfixed, Doppler 1.0.x gives a NaN kernel in a band ~1200 px before
    # the chip; newer Doppler versions guard negative widths themselves.
    if not fixed and np.isfinite(kernel).all():
        pytest.skip("this Doppler already guards negative LSF widths")
    assert np.isfinite(kernel).all() == fixed
