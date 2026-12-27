"""Lorentzian (packed Wproftype=2) LSF wing: the 1/x^2 grating-scatter wing.

The packed format already carries the wing profile type; type 1 (Gaussian)
files must evaluate exactly as before, and type 2 must agree between every
evaluator and fitter and round-trip through every file format.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.utils.apstar_lsf import ChipLSF, _field_profile, evaluate_apogee_gh
from apogee_drp.utils.calibration_lsf import edge_profile
from apogee_drp.utils.joint_lsf import adjusted_width_lsf, broadened_profile
from apogee_drp.utils.lsf_parameters import (
    LORENTZIAN_WING,
    check_wing_type,
    integrated_wing,
    pack_parameters,
    unpack_parameters,
    wing_cdf_pdf,
)
from apogee_drp.utils.native_lsf import NativeLSFCalibration
from apogee_drp.utils.pixel_lsf import NativePixelLSF

from .test_lsf_fixed_wing_centred import model as gaussian_model, windows

LWING = np.array([[0.10, 1.5], [0.08, 1.3], [0.07, 1.2]])
X = np.arange(-20, 21, dtype=float)
LO, HI = (X - 0.5)[None, :], (X + 0.5)[None, :]
FIELDS = np.array([[1.1], [0.05], [-0.02], [0.03], [0.1], [1.4]])


def lorentz_model(centred=True, fixed_wing=LWING):
    m = gaussian_model(centred, fixed_wing)
    m.wing_type = LORENTZIAN_WING
    return m


def test_wing_type_checks():
    assert check_wing_type(1) == 1 and check_wing_type(2.0) == 2
    for bad in (0, 3, 1.5):
        with pytest.raises(NotImplementedError):
            check_wing_type(bad)


def test_lorentzian_integrates_to_one_with_1_over_x2_tail():
    x = np.arange(-20000, 20001, dtype=float)
    w = integrated_wing(x, 1.3, 2)
    assert w.sum() == pytest.approx(1.0, abs=5e-5)
    # far wing: gamma / (pi x^2) per pixel
    far = np.array([30.0, 60.0, 120.0])
    np.testing.assert_allclose(integrated_wing(far, 1.3, 2), 1.3 / (np.pi * far**2), rtol=2e-3)
    # Gaussian branch is the old erf form
    z = np.linspace(-4, 4, 9)
    c, p = wing_cdf_pdf(z, 1)
    np.testing.assert_allclose(p, np.exp(-z * z / 2) / np.sqrt(2 * np.pi))


def test_edge_profile_lorentzian_derivatives():
    c = np.array([0.23])
    value, local, dc = edge_profile(LO, HI, c, FIELDS, 5, True, True, wing_type=2)
    step = 1e-6
    for k in range(FIELDS.shape[0]):
        f = FIELDS.copy()
        f[k] += step
        up = edge_profile(LO, HI, c, f, 5, centred=True, wing_type=2)
        np.testing.assert_allclose(local[..., k], (up - value) / step, atol=3e-6)
    up = edge_profile(LO, HI, c + step, FIELDS, 5, centred=True, wing_type=2)
    np.testing.assert_allclose(dc, (up - value) / step, atol=3e-6)
    # unchanged Gaussian default
    np.testing.assert_array_equal(
        edge_profile(LO, HI, c, FIELDS, 5), edge_profile(LO, HI, c, FIELDS, 5, wing_type=1)
    )


def test_lorentzian_wing_is_much_broader_than_gaussian():
    c = np.array([0.0])
    g = edge_profile(LO, HI, c, FIELDS, 5, wing_type=1)[0]
    lz = edge_profile(LO, HI, c, FIELDS, 5, wing_type=2)[0]
    far = np.abs(X) >= 10
    assert np.all(lz[far] > 100 * np.abs(g[far]))
    np.testing.assert_allclose(lz[far], 0.1 * 1.4 / (np.pi * X[far] ** 2), rtol=0.03)


@pytest.mark.parametrize("centred,fixed", [(True, LWING), (False, None)])
def test_pixel_model_export_and_derivatives(centred, fixed):
    m = lorentz_model(centred, fixed)
    lines = windows(m)
    shift = np.array([0.1, -0.03, 0.02])
    value, jac, dc = m.profile(lines, shift, True)
    for i, chip in enumerate(lines.chip):
        packed = m.parameters(int(chip))
        assert unpack_parameters(packed)["Wproftype"] == 2
        local = lines.centers[i] - m.chip_offsets[chip] + shift[i]
        outputs = lines.centers[i] - m.chip_offsets[chip] + lines.x[i]
        expected = 0
        for sign in (-0.5, 0.5):
            cc = local + sign * lines.separation[i]
            expected = expected + 0.5 * evaluate_apogee_gh(outputs - cc, [cc], packed)
        np.testing.assert_allclose(value[i], expected, atol=2e-14)
    step = 1e-6
    nfree = m.coefficients.size - (2 * m.coefficients.shape[1] if fixed is not None else 0)
    for k in range(0, nfree, 3):  # fixed-wing rows are not fitted
        old = m.coefficients.ravel()[k]
        m.coefficients.ravel()[k] = old + step
        up = m.profile(lines, shift)
        m.coefficients.ravel()[k] = old
        np.testing.assert_allclose(jac[..., k], (up - value) / step, atol=3e-6)
    np.testing.assert_allclose(dc, (m.profile(lines, shift + step) - value) / step, atol=3e-6)


def test_npz_global_and_update_round_trips():
    m = lorentz_model()
    with TemporaryDirectory() as d:
        path = Path(d) / "m.npz"
        m.save(path)
        back = NativePixelLSF.read(path)
    assert back.wing_type == 2
    np.testing.assert_allclose(back.parameters(1), m.parameters(1))
    cal = NativeLSFCalibration({22: m, 23: lorentz_model()}, {22: "OK", 23: "OK"}, {})
    hdu = cal.global_hdu()
    assert hdu.header["WINGTYPE"] == 2
    back = NativeLSFCalibration.from_hdul(fits.HDUList([fits.PrimaryHDU(), hdu]))
    assert back.model(22).wing_type == 2
    np.testing.assert_allclose(back.model(22).parameters(0), m.parameters(0))
    # Mixed wing types are refused; old files (no WINGTYPE) read as Gaussian.
    with pytest.raises(ValueError):
        NativeLSFCalibration({22: m, 23: gaussian_model(True, LWING)},
                             {22: "OK", 23: "OK"}, {}).global_hdu()
    old = NativeLSFCalibration({22: gaussian_model()}, {22: "OK"}, {}).global_hdu()
    del old.header["WINGTYPE"]
    assert NativeLSFCalibration.from_hdul(
        fits.HDUList([fits.PrimaryHDU(), old])).model(22).wing_type == 1
    # daily width update keeps the wing type
    new = adjusted_width_lsf(m, 1, [0.05])
    assert new.wing_type == 2 and unpack_parameters(new.parameters(1))["Wproftype"] == 2


def test_voigt_branch_lorentzian_wing():
    """Lorentzian wing (*) Lorentzian etalon: exact, with exact derivatives."""
    c = np.array([0.2])
    fwhm = np.array([0.3])
    v, local, dc, df = broadened_profile(LO, HI, c, FIELDS, 5, fwhm, derivatives=True,
                                         centred=True, wing_type=2)
    step = 1e-6
    for k in range(FIELDS.shape[0]):
        f = FIELDS.copy()
        f[k] += step
        up = broadened_profile(LO, HI, c, f, 5, fwhm, centred=True, wing_type=2)
        np.testing.assert_allclose(local[..., k], (up - v) / step, atol=5e-6)
    up = broadened_profile(LO, HI, c + step, FIELDS, 5, fwhm, centred=True, wing_type=2)
    np.testing.assert_allclose(dc, (up - v) / step, atol=5e-6)
    up = broadened_profile(LO, HI, c, FIELDS, 5, fwhm + step, centred=True, wing_type=2)
    np.testing.assert_allclose(df, (up - v) / step, atol=5e-6)
    # zero etalon width reduces to the plain edge profile
    zero = broadened_profile(LO, HI, c, FIELDS, 5, 1e-9, centred=True, wing_type=2)
    np.testing.assert_allclose(zero, edge_profile(LO, HI, c, FIELDS, 5, centred=True, wing_type=2),
                               atol=1e-8)
    with pytest.raises(NotImplementedError):
        broadened_profile(LO, HI, c, FIELDS, 5, fwhm, kind="gaussian", wing_type=2)


def test_apstar_output_lsf_lorentzian():
    fields = np.array([[1.2, 1.3], [0.02, 0.01], [0.03, 0.02], [0.0, 0.01], [0.1, 0.09], [1.4, 1.5]])
    offsets = np.broadcast_to(np.arange(-12, 13) - 0.3, (2, 25))
    value, d = _field_profile(fields, offsets, [1, 3, 4], True, 2)
    np.testing.assert_allclose(value.sum(axis=1), 1.0)
    step = 1e-6
    for k in range(fields.shape[0]):
        f = fields.copy()
        f[k] += step
        up = _field_profile(f, offsets, [1, 3, 4], wing_type=2)
        np.testing.assert_allclose(d[..., k], (up - value) / step, atol=3e-6)
    co = np.zeros((6, 2))
    co[:, 0] = [1.2, 0.02, 0.03, 0.0, 0.1, 1.4]
    chip = ChipLSF(-1, 4000.0, 3000.0, co, 4, (0.0, 8000.0), {}, 2)
    packed = chip.doppler_parameters()
    assert unpack_parameters(packed)["Wproftype"] == 2
    centers = np.array([3500.0])
    off = np.arange(-12, 13) - 0.0
    direct = chip.evaluate(centers, off)[0]
    raw = evaluate_apogee_gh(off, centers, packed)
    np.testing.assert_allclose(direct, raw / raw.sum(), atol=1e-12)


def test_visit_sky_and_airglow_profiles():
    from apogee_drp.apred.visit.airglow import lsf_gh
    from apogee_drp.apred.visit.skymodel import ChipLSF as SkyChipLSF

    p = dict(binsize=1.0, Xoffset=-1024.0, Horder=0, Porder=np.array([0]),
             GHcoefs=np.array([[1.2]]), Wproftype=2, nWpar=2, WPorder=np.array([0, 0]),
             Wcoefs=np.array([[0.1], [1.4]]))
    packed = pack_parameters(p)
    sky = SkyChipLSF(np.tile(packed[:, None], (1, 3)), halfwidth=10)
    start, values = sky.profiles(1, np.array([700.3, 900.0]))
    np.testing.assert_allclose(values.sum(axis=1), 1.0)
    pix = start[0] + np.arange(21)
    raw = evaluate_apogee_gh(pix - 700.3, [700.3], packed)
    np.testing.assert_allclose(values[0], raw / raw.sum(), atol=1e-12)
    # IDL-translated airglow profile: same Lorentzian, not renormalized
    x = np.arange(680, 721, dtype=float)
    np.testing.assert_allclose(lsf_gh(x, 700.3, packed),
                               evaluate_apogee_gh(x - 700.3, [700.3], packed), atol=1e-12)
