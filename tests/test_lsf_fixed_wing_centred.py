"""Option-A (Gaussian-fit) centring and a fixed per-chip wing in the LSF fit."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from astropy.io import fits
from scipy.optimize import curve_fit

from apogee_drp.utils.apstar_lsf import evaluate_apogee_gh
from apogee_drp.utils.calibration_lsf import (
    CENTRE_H3,
    CENTRE_H5,
    LineWindows,
    centred_h1,
    edge_profile,
)
from apogee_drp.utils.joint_lsf import (
    adjusted_width_lsf,
    broadened_profile,
    fit_joint_native,
)
from apogee_drp.utils.lsf_parameters import unpack_parameters
from apogee_drp.utils.native_lsf import NativeLSFCalibration
from apogee_drp.utils.pixel_lsf import NativePixelLSF

from .test_joint_lsf import synthetic_files

WING = np.array([[0.05, 2.2], [0.03, 1.8], [0.08, 2.6]])


def model(centred=False, fixed_wing=None):
    co = np.zeros((6, 4))
    co[:, 0] = [1.2, 0.04, -0.01, 0.02, 0.04, 4.0]
    co[0, 1] = 0.08
    co[1, 2] = 0.003
    co[3, 1] = -0.004
    if fixed_wing is not None:
        co[-2:] = 0.0
    return NativePixelLSF(co, 0.0, 4000.0, 5, {}, np.array([-3200.0, -1000.0, 1200.0]),
                          2048, centred, fixed_wing)


def windows(m):
    native = np.array([500.2, 1000.4, 1500.1])
    c = native + m.chip_offsets
    x = np.broadcast_to(np.arange(-16, 17), (3, 33)).copy()
    lo = c[:, None] + x - 0.5
    return LineWindows(lo, lo + 1, np.ones_like(lo), np.ones_like(lo),
                       np.ones_like(lo, dtype=bool), c, np.array([0.2, 0.4, 0.0]),
                       np.array([0, 1, 2]), np.arange(3), np.ones(3, dtype=bool), x, {})


def gaussian_centre(h3, h5, centred):
    """Centre of a Gaussian fitted to a finely sampled core profile."""
    x = np.linspace(-12, 12, 4801)
    fields = np.array([[1.0], [h3], [0.0], [h5], [0.0], [2.0]])
    p = edge_profile(x[None, :-1], x[None, 1:], np.zeros(1), fields, 5, centred=centred)[0]
    mid = 0.5 * (x[1:] + x[:-1])
    g = lambda u, a, c, w: a * np.exp(-((u - c) ** 2) / (2 * w * w))
    return curve_fit(g, mid, p, p0=[p.max(), 0.0, 1.0])[0][1]


def test_constraint_is_the_unnormalised_one():
    # h1 - 1.5 h3 + 3.75 h5 = 0 for He_m; here the terms multiply He_m/sqrt(m!).
    assert CENTRE_H3 == pytest.approx(1.5 / np.sqrt(6))
    assert CENTRE_H5 == pytest.approx(-3.75 / np.sqrt(120))
    fields = np.array([[1.0], [0.1], [0.0], [0.05], [0.0], [2.0]])
    assert centred_h1(fields, 5)[0] == pytest.approx(CENTRE_H3 * 0.1 + CENTRE_H5 * 0.05)
    assert centred_h1(fields, 3)[0] == pytest.approx(CENTRE_H3 * 0.1)
    with pytest.raises(ValueError):
        centred_h1(fields, 2)


@pytest.mark.parametrize("horder", [3, 4, 5, 6, 7])
def test_centring_any_order_zero_centre_and_derivatives(horder):
    from apogee_drp.utils.calibration_lsf import centre_terms

    x = np.arange(-20, 21, dtype=float)
    lo, hi = (x - 0.5)[None, :], (x + 0.5)[None, :]
    odd = {3: 0.06, 5: -0.04, 7: 0.03}
    hs = [odd.get(m, 0.02) for m in range(3, horder + 1)]
    fields = np.array([[1.2]] + [[h] for h in hs] + [[0.0], [2.0]])
    g = lambda u, a, c, w: a * np.exp(-((u - c) ** 2) / (2 * w * w))
    cen = lambda f, c: curve_fit(g, x, edge_profile(lo, hi, np.zeros(1), f, horder, centred=c)[0],
                                 p0=[0.3, 0, 1.2])[0][1]
    assert abs(cen(fields, True)) < 0.1 * abs(cen(fields, False))  # first order
    value, local, dc = edge_profile(lo, hi, np.zeros(1), fields, horder, True, True)
    for k in range(len(fields) - 1):
        up = fields.copy()
        up[k] += 1e-6
        np.testing.assert_allclose(
            local[..., k], (edge_profile(lo, hi, np.zeros(1), up, horder, centred=True) - value) / 1e-6,
            atol=3e-6)
    assert [m for m, _ in centre_terms(horder)] == [m for m in (3, 5, 7) if m <= horder]


@pytest.mark.parametrize("h3,h5", [(0.05, 0.0), (0.0, 0.05), (0.04, -0.03)])
def test_centred_profile_has_zero_gaussian_centre(h3, h5):
    off = gaussian_centre(h3, h5, False)
    on = gaussian_centre(h3, h5, True)
    assert abs(off) > 0.01
    assert abs(on) < 0.02 * abs(off) + 2e-4


def test_centred_derivatives_match_finite_differences():
    m = model(centred=True)
    lines = windows(m)
    shift = np.array([0.01, -0.02, 0.03])
    value, jac, dc = m.profile(lines, shift, True)
    step = 1e-6
    for k in (0, 4, 5, 12, 13, 14):  # sigma, H3 and H5 coefficients
        old = m.coefficients.ravel()[k]
        m.coefficients.ravel()[k] = old + step
        up = m.profile(lines, shift)
        m.coefficients.ravel()[k] = old
        np.testing.assert_allclose(jac[..., k], (up - value) / step, atol=2e-6)
    up = m.profile(lines, shift + step)
    np.testing.assert_allclose(dc, (up - value) / step, atol=2e-6)


def test_voigt_branch_centred_matches_gaussian_limit():
    x = np.arange(-16, 17, dtype=float)
    lo, hi = (x - 0.5)[None, :], (x + 0.5)[None, :]
    fields = np.array([[1.1], [0.05], [-0.02], [0.03], [0.04], [3.0]])
    voigt = broadened_profile(lo, hi, np.array([0.2]), fields, 5, 1e-7, centred=True)
    plain = edge_profile(lo, hi, np.array([0.2]), fields, 5, centred=True)
    np.testing.assert_allclose(voigt, plain, atol=1e-7)
    with pytest.raises(ValueError):
        broadened_profile(lo, hi, np.array([0.2]), fields, 5, 0.1, kind="gaussian", centred=True)


@pytest.mark.parametrize("centred,fixed", [(True, None), (False, WING), (True, WING)])
def test_export_matches_the_model(centred, fixed):
    m = model(centred, fixed)
    lines = windows(m)
    shift = np.array([0.1, -0.03, 0.02])
    p = m.profile(lines, shift)
    for i, chip in enumerate(lines.chip):
        packed = m.parameters(int(chip))
        local = lines.centers[i] - m.chip_offsets[chip] + shift[i]
        outputs = lines.centers[i] - m.chip_offsets[chip] + lines.x[i]
        expected = 0
        for sign in (-0.5, 0.5):
            c = local + sign * lines.separation[i]
            expected = expected + 0.5 * evaluate_apogee_gh(outputs - c, [c], packed)
        np.testing.assert_allclose(p[i], expected, atol=2e-14)
        u = unpack_parameters(packed)
        assert np.any(u["GHcoefs"][1] != 0) == centred
        if fixed is not None:
            np.testing.assert_allclose(u["Wcoefs"][:, 0], fixed[chip])
            assert np.all(u["WPorder"] == 0)


def test_fixed_wing_fields_are_per_chip_constants():
    m = model(fixed_wing=WING)
    for chip, o in enumerate(m.chip_offsets):
        f = m.fields(np.linspace(o, o + 2047, 50))
        np.testing.assert_allclose(f[-2], WING[chip, 0])
        np.testing.assert_allclose(f[-1], WING[chip, 1])


def test_daily_width_update_keeps_the_fixed_wing():
    m = model(True, WING)
    new = adjusted_width_lsf(m, 1, [0.05])
    assert new.centred and np.array_equal(new.fixed_wing, WING)
    x = m.chip_offsets[1] + np.linspace(0, 2047, 9)
    np.testing.assert_allclose(new.fields(x)[0], m.fields(x)[0] + 0.05)
    np.testing.assert_allclose(new.fields(x)[-2:], m.fields(x)[-2:])


def test_global_file_round_trip():
    models = {22: model(True, WING), 23: model(True, WING)}
    cal = NativeLSFCalibration(models, {22: "OK", 23: "OK"}, {})
    hdu = cal.global_hdu()
    assert hdu.header["LSFCENT"] == "GAUSSIAN" and hdu.header["FIXWING"]
    back = NativeLSFCalibration.from_hdul(fits.HDUList([fits.PrimaryHDU(), hdu]))
    for f in (22, 23):
        assert back.model(f).centred
        np.testing.assert_allclose(back.model(f).fixed_wing, WING)
        np.testing.assert_allclose(back.model(f).parameters(0), models[f].parameters(0))
    # Plain models keep the old convention.
    plain = NativeLSFCalibration({22: model()}, {22: "OK"}, {}).global_hdu()
    assert plain.header["LSFCENT"] == "H1ZERO" and not plain.header["FIXWING"]


def test_npz_round_trip():
    m = model(True, WING)
    with TemporaryDirectory() as d:
        path = Path(d) / "m.npz"
        m.save(path)
        back = NativePixelLSF.read(path)
    assert back.centred
    np.testing.assert_allclose(back.fixed_wing, WING)
    np.testing.assert_allclose(back.parameters(2), m.parameters(2))


def test_joint_fit_with_fixed_wing_and_centring():
    with TemporaryDirectory() as directory:
        true, sky, fpi, sc, fc, peaks = synthetic_files(Path(directory))
        wing = np.tile([0.035, 3.8], (3, 1))  # the synthetic data's wing
        options = dict(fiber=22, line_catalog=sc, fpi_catalog=fc, fpi_peak_table=peaks,
                       degree=1, horder=5, max_fpi_lines_per_chip=12, max_nfev=160)
        fixed, _, _ = fit_joint_native(sky, fpi, fixed_wing=wing, **options)
        x = np.concatenate([np.linspace(o + 30, o + 480, 12) for o in true.chip_offsets])
        np.testing.assert_allclose(fixed.fields(x)[0], true.fields(x)[0], rtol=0.03)
        np.testing.assert_allclose(fixed.fields(x)[-2:], np.tile([[0.035], [3.8]], len(x)))
        assert "wing fixed" in fixed.diagnostics["condition"]
        centred, _, _ = fit_joint_native(sky, fpi, fixed_wing=wing, centred=True, **options)
        assert centred.centred
        assert unpack_parameters(centred.parameters(0))["GHcoefs"][1].any()
        np.testing.assert_allclose(centred.fields(x)[0], true.fields(x)[0], rtol=0.03)


def test_shared_wing_lookup_and_clean_list():
    from astropy.table import Table
    from apogee_drp.utils.native_lsf import default_line_catalog, shared_wing

    wing = shared_wing("apo", 61381)
    assert wing.shape == (3, 2) and np.all(wing[:, 1] > 0)
    assert shared_wing("lco", 60000).shape == (3, 2)
    with pytest.raises(ValueError):
        shared_wing("apo", 59000)  # before the measured era
    full = Table.read(default_line_catalog(), format="ascii.commented_header")
    clean = Table.read(default_line_catalog(clean=True), format="ascii.commented_header")
    assert len(full) == len(clean) and np.all(full["WAVE"] == clean["WAVE"])
    assert np.sum(clean["USELSF"] == 1) == np.sum(full["USELSF"] == 1) - 22


@pytest.mark.parametrize("ratio,kept", [(16.0, False), (0.1, True)])
def test_unused_catalog_neighbour_is_masked(ratio, kept):
    """A line left out of the fit (USELSF=0) still masks its neighbours'
    windows, out to a radius that grows with its brightness."""
    from apogee_drp.utils.calibration_lsf import load_calibration_windows

    with TemporaryDirectory() as d:
        centers = [55.13, 150.29, 163.79, 249.41, 350.17, 451.33]
        _, sky, _, cat, _, _ = synthetic_files(Path(d), sky_centers=centers)
        cat["EMISSION"] = 1.0
        neighbour = cat["ID"] == 2          # chip a, the line at 163.79
        cat["USELSF"][neighbour] = 0
        cat["EMISSION"][neighbour] = ratio
        lines = load_calibration_windows(sky, fiber=22, line_catalog=cat, min_lines_per_chip=0)
        assert 2 not in lines.ids
        assert (1 in lines.ids) == kept
        if kept:
            i = list(lines.ids).index(1)
            near = np.abs(np.arange(-16, 17) - (163.79 - 150.29)) <= 4
            assert not lines.valid[i][near].any()
