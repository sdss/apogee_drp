"""Tests for the fitted reference correction (``reference_correct(method="fitted")``)."""

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.apred import ap3d

ALPHA = np.array([[0.9, 0.35], [0.2, 0.55], [0.0, 0.6], [0.5, 0.3]])   # (hp, lp) per amp


def _ramp(nread=8, alpha=ALPHA, white=4.0, flux=50.0, seed=1):
    """Synthetic raw ramp: constant per-pixel flux, white read noise, and the
    reference-output noise coupled into each amp with ``alpha``."""
    rng = np.random.default_rng(seed)
    cube = np.empty((nread, 2048, 2560), np.float32)
    rate = rng.uniform(0, flux, (2048, 2048)).astype(np.float32)
    for i in range(nread):
        # reference-output noise: white plus a strong smooth (1/f-like) part
        w = rng.normal(0, 3.0, (2048, 512)).astype(np.float32)
        smooth = rng.normal(0, 20.0, (2048, 512)).astype(np.float32)
        smooth = ap3d.uniform_filter1d(smooth.ravel(), 64, mode="nearest").reshape(2048, 512) * 8
        ro = w + smooth
        sci = 5000 + rate * i + rng.normal(0, white, (2048, 2048)).astype(np.float32)
        for a in range(4):
            hp, lp = ap3d._ro_amp_components(ro - np.median(ro), a, 32)
            sci[:, a * 512:(a + 1) * 512] += alpha[a, 0] * hp + alpha[a, 1] * lp
        cube[i, :, :2048] = sci
        cube[i, :, 2048:] = 10000 + ro
    return cube


@pytest.fixture(scope="module")
def ramp():
    return _ramp()


def test_fit_recovers_coupling(ramp):
    coeff = ap3d.fit_reference_coupling(ramp, np.r_[True, np.zeros(ramp.shape[0] - 1, bool)])
    assert coeff.shape == (4, 2)
    np.testing.assert_allclose(coeff, ALPHA, atol=0.02)


def test_fitted_correction_removes_coupling(ramp):
    out, mask, read_mask, last = ap3d.reference_correct(ramp, fits.Header(), method="fitted")
    assert out.dtype == np.float32 and out.shape == (ramp.shape[0], 2048, 2048)
    assert read_mask[0] and not read_mask[1:].any()
    # CDS-like difference of two corrected reads: flux cancels in d2, leaving white noise only
    d = out[5] - 2 * out[4] + out[3]
    sl = d[8:-8, 8:-8]
    # pure white read noise gives sqrt(6) * 4 ~= 9.8; the side-column row term
    # (6 columns, 7-row median) adds ~2 in quadrature
    assert np.std(sl) < 11.0
    idl, *_ = ap3d.reference_correct(np.clip(ramp, 0, 65535).astype(np.uint16), fits.Header())
    di = (idl[5].astype(np.float64) - 2 * idl[4] + idl[3])[8:-8, 8:-8]
    assert np.std(sl) < 0.8 * np.std(di)


def test_given_coupling_and_header_provenance(ramp):
    hdr = fits.Header()
    out, *_ = ap3d.reference_correct(ramp, hdr, method="fitted", coupling=ALPHA)
    assert hdr["REFCMETH"] == "fitted"
    assert hdr["REFALP2"] == pytest.approx(0.55)
    assert hdr["REFAHP1"] == pytest.approx(0.9)


def test_too_few_reads_falls_back_to_no_reference_output():
    cube = _ramp(nread=3)
    assert ap3d.fit_reference_coupling(cube, np.array([True, False, False])) is None
    out, _, read_mask, _ = ap3d.reference_correct(cube, fits.Header(), method="fitted")
    assert np.all(np.isfinite(out[1:]))


def test_no_integer_truncation():
    cube = _ramp(nread=4, white=0.0, flux=0.25, alpha=np.zeros((4, 2)))
    out, *_ = ap3d.reference_correct(cube, fits.Header(), method="fitted", coupling=np.zeros((4, 2)),
                                     vertical=False, horizontal=False)
    # signal of 0.25 ADU/read survives in float; the IDL LONG path would truncate it to integers
    frac = np.abs(out[3] - np.round(out[3]))
    assert frac.mean() > 0.1


def test_default_method_is_idl_and_bad_method_rejected(ramp):
    raw = np.clip(ramp[:4], 0, 65535).astype(np.uint16)
    a, *_ = ap3d.reference_correct(raw, fits.Header())
    b, *_ = ap3d.reference_correct(raw, fits.Header(), method="idl")
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.int32
    with pytest.raises(ValueError, match="method"):
        ap3d.reference_correct(raw, fits.Header(), method="bogus")


def test_process_array_accepts_refcorr_method():
    import inspect
    assert inspect.signature(ap3d.process_array).parameters["refcorr_method"].default == "idl"


# --- fixed coupling table (joint reference output + side columns) -------------------

def _table(hp=0.8, mid=0.0, lo_ro=0.5, lo_left=0.0, lo_right=0.0):
    return {"hp": np.full(4, hp), "mid": np.full(4, mid), "lo_ro": np.full((4, 3), lo_ro),
            "lo_left": np.full((4, 3), lo_left), "lo_right": np.full((4, 3), lo_right),
            "band_edges_hz": np.array([1.0, 10.0]), "row_time_s": 0.0052, "width": 32,
            "source": "test"}


def _joint_ramp(nread=6, a_hp=0.8, a_row=0.5, white=4.0, seed=3):
    """Science = white noise + a_hp * (within-row high-pass of ro) + a_row * (row drift of ro)."""
    rng = np.random.default_rng(seed)
    cube = np.empty((nread, 2048, 2560), np.float32)
    for i in range(nread):
        fast = rng.normal(0, 8.0, (2048, 512)).astype(np.float32)
        drift = ap3d.uniform_filter1d(rng.normal(0, 30.0, 2048), 20, mode="nearest") * 4
        ro = fast + drift[:, None].astype(np.float32)
        sci = 5000 + rng.normal(0, white, (2048, 2048)).astype(np.float32)
        ro_w = fast - fast.mean(axis=1, keepdims=True)
        for a in range(4):
            roa = ro_w if a % 2 == 0 else ro_w[:, ::-1]
            low = ap3d.uniform_filter1d(roa, 32, axis=1, mode="nearest")
            low -= low.mean(axis=1, keepdims=True)
            sci[:, a * 512:(a + 1) * 512] += a_hp * (roa - low)
        sci += a_row * drift[:, None].astype(np.float32)
        cube[i, :, :2048] = sci
        cube[i, :, 2048:] = 10000 + ro
    return cube


def test_table_correction_removes_coupling_and_records_provenance():
    cube = _joint_ramp()
    hdr = fits.Header()
    out, *_ = ap3d.reference_correct(cube, hdr, method="fitted", coupling=_table())
    assert out.dtype == np.float32
    assert hdr["REFCMETH"] == "fitted-table" and hdr["REFCTAB"] == "test"
    assert hdr["REFAHP1"] == pytest.approx(0.8) and "REFQHP1" not in hdr   # QA fit is opt-in
    hq = fits.Header()
    ap3d.reference_correct(cube, hq, method="fitted", coupling=_table(), coupling_qa=True)
    assert hq["REFQHP1"] == pytest.approx(0.8, abs=0.05)
    zero, *_ = ap3d.reference_correct(cube, fits.Header(), method="fitted",
                                      coupling=_table(hp=0.0, lo_ro=0.0))
    d = (out[4] - out[3])[8:-8, 8:-8]
    dz = (zero[4] - zero[3])[8:-8, 8:-8]
    # white noise alone gives sqrt(2) * 4 ~= 5.7
    assert np.std(d) < 6.5
    assert np.std(d) < 0.6 * np.std(dz)


def test_load_reference_coupling(tmp_path):
    import yaml
    t = {"width": 32, "band_edges_hz": [1.0, 10.0], "row_time_s": 0.0052,
         "sites": {"apo": {"a": {"hp": [0.7] * 4, "mid": [0.3] * 4,
                                 "lo_ro": [[0.1, 0.4, 0.5]] * 4, "lo_side": [[0.6, 0.2, 0.0]] * 4}}}}
    p = tmp_path / "t.yml"
    p.write_text(yaml.safe_dump(t))
    for obs in ("apo", "apogee-n", "apR"):
        e = ap3d.load_reference_coupling(obs, "a", path=p)
        # old single-side format is split equally between left and right
        assert e["lo_left"].shape == (4, 3) and e["hp"][0] == pytest.approx(0.7)
        np.testing.assert_allclose(e["lo_left"][:, 0], 0.3)
        np.testing.assert_allclose(e["lo_right"], e["lo_left"])
    with pytest.raises(KeyError):
        ap3d.load_reference_coupling("apo", "b", path=p)
    with pytest.raises(ValueError):
        ap3d.load_reference_coupling("kpno", "a", path=p)


def test_packaged_table_loads_for_all_detectors():
    for obs in ("apo", "lco"):
        for chip in "abc":
            e = ap3d.load_reference_coupling(obs, chip)
            assert np.all(np.isfinite(e["hp"])) and e["lo_ro"].shape == (4, len(e["band_edges_hz"]) + 1)


def test_coupling_from_filename():
    with pytest.raises(ValueError):
        ap3d._coupling_from_filename("weird.apz")


def test_left_right_side_columns_used_per_amp():
    """A slow drift seen only by the left side columns and amp 1 is removed by a left weight."""
    rng = np.random.default_rng(5)
    nread = 4
    cube = np.empty((nread, 2048, 2560), np.float32)
    for i in range(nread):
        drift = ap3d.uniform_filter1d(rng.normal(0, 40.0, 2048), 200, mode="nearest") * 15
        sci = 5000 + rng.normal(0, 2.0, (2048, 2048)).astype(np.float32)
        sci[:, :512] += drift[:, None].astype(np.float32)        # amp 1 incl. its side columns 0-3
        cube[i, :, :2048] = sci
        cube[i, :, 2048:] = 10000 + rng.normal(0, 2.0, (2048, 512)).astype(np.float32)
    t = _table(hp=0.0, lo_ro=0.0)
    t["lo_left"][0] = 1.0
    out, *_ = ap3d.reference_correct(cube, fits.Header(), method="fitted", coupling=t)
    raw, *_ = ap3d.reference_correct(cube, fits.Header(), method="fitted", coupling=_table(hp=0.0, lo_ro=0.0))
    amp1 = lambda o: np.std((o[3] - o[2])[8:-8, 8:504].mean(axis=1))
    assert amp1(out) < 0.3 * amp1(raw)
