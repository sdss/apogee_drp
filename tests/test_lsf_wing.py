"""Per-era LSF wing measurement (apogee_drp.utils.lsf_wing)."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from apogee_drp.utils import lsf_wing as W

TABLE = np.array([[0.075, 1.30], [0.09, 1.67], [0.09, 1.07]])


def synthetic(n, snr, f, gamma, *, half, source, rng, sigma=1.2):
    """Windows drawn from the model itself (H6 core, Lorentzian wing)."""
    out = W.Windows()
    x = np.arange(-half, half + 1, dtype=float)
    for _ in range(n):
        dc = rng.uniform(-0.4, 0.4)
        core = [sigma * rng.uniform(0.95, 1.05), 0.02, -0.01, 0.0, 0.0]
        p = [1.0, dc, *core, 0.0, 0.0]
        y = W._line_model(p, x, 0.0, f, gamma)
        peak = y.max()
        y = y / peak
        s = snr * rng.uniform(0.9, 1.1)
        e = np.full_like(y, 1.0 / s)
        out.off.append(x)
        out.y.append(y + rng.normal(0, 1, len(y)) * e)
        out.e.append(e)
        out.v.append(np.ones(len(y), bool))
        out.sep.append(0.0)
        out.fiber.append(100)
        out.source.append(source)
    return out


@pytest.mark.parametrize("f_true", [0.0, 0.09])
def test_measure_wing_recovers_injected_wing(f_true):
    rng = np.random.default_rng(1)
    gamma_true = 1.4
    arc = synthetic(25, 250, f_true, gamma_true, half=60, source="arc", rng=rng)
    air = synthetic(25, 110, f_true, gamma_true, half=16, source="air", rng=rng)
    empty = W.Windows()
    result = W.measure_wing([arc, empty, empty], [air, empty, empty], TABLE,
                            min_arc_lines=20)
    assert result.source == ["measured", "table", "table"]
    assert abs(result.wing[0, 0] - f_true) < 0.02
    if f_true > 0:
        assert abs(result.wing[0, 1] - gamma_true) < 0.3
    else:
        assert result.wing[0, 1] == TABLE[0, 1]      # no wing: width from the table
        assert "no wing" in result.warnings[0]
    np.testing.assert_array_equal(result.wing[1:], TABLE[1:])
    bins = {(r["source"], r["snr_lo"]) for r in result.bins}
    assert bins == {("air", 75.0), ("arc", 150.0)}


def test_curve_error_is_one_sided_at_the_grid_edge():
    curve = 400.0 * W.F_GRID ** 2           # minimum at f = 0, Delta chi2 = 1 at 0.05
    assert W._curve_error(curve) == pytest.approx(0.05, abs=0.01)


def test_too_few_lines_falls_back_to_table():
    rng = np.random.default_rng(2)
    few = synthetic(5, 100, 0.09, 1.3, half=16, source="air", rng=rng)
    result = W.measure_wing([W.Windows()] * 3, [few] * 3, TABLE)
    assert result.source == ["table"] * 3
    np.testing.assert_array_equal(result.wing, TABLE)
    assert "arc lines" in result.warnings[0]


def test_f_at_snr_rules():
    row = dict(red_chi2=1.0, f_err=0.01)
    # straight line through S/N 100 and 300
    rows = [dict(row, med_snr=100.0, f=0.08), dict(row, med_snr=300.0, f=0.14)]
    f0, err, f1 = W.f_at_snr(rows)
    assert f0 == pytest.approx(0.08, abs=1e-6) and f1 > 0
    # bins with bad fits are ignored; nothing near S/N 100 -> None
    assert W.f_at_snr([dict(row, med_snr=300.0, f=0.14)]) is None
    assert W.f_at_snr([dict(row, med_snr=100.0, f=0.08, red_chi2=5.0)]) is None
    # one bin in range: its value
    assert W.f_at_snr([dict(row, med_snr=110.0, f=0.07)])[0] == pytest.approx(0.07)
    # faint bins (f = 0 whatever the wing) and badly fitting bins are left out
    rows = [dict(row, med_snr=36.0, f=0.0, f_err=0.001),
            dict(row, med_snr=110.0, f=0.0, f_err=0.001, red_chi2=5.5),
            dict(row, med_snr=120.0, f=0.08), dict(row, med_snr=280.0, f=0.12)]
    f0, err, f1 = W.f_at_snr(rows)
    assert f0 == pytest.approx(0.08 + 0.04 / np.log10(280 / 120) * np.log10(100 / 120))


def test_arc_windows_reject_bright_neighbours():
    npix = 600
    x = np.arange(npix, dtype=float)
    flux = np.full((300, npix), 100.0)
    lines = {150: 1e5, 400: 1e5, 440: 1e4}   # 400 has a 10% neighbour at +40 px
    for pos, amp in lines.items():
        flux += amp * np.exp(-0.5 * ((x - pos) / 1.2) ** 2)
    err = np.sqrt(flux)
    mask = np.zeros_like(flux, dtype=np.int16)
    win = W.arc_windows(flux, err, mask, rows=[0])
    centres = sorted(round(float(np.interp(0, -o[::-1], np.arange(len(o))[::-1])))
                     for o in win.off)
    assert len(win) == 1                     # only the line at 150
    assert win.fiber == [300]
    assert np.max(win.y[0]) == pytest.approx(1.0, abs=0.05)
    assert centres


def test_airglow_windows_select_clean_isolated_lines():
    npix = 400
    wave = np.tile(15000.0 + 0.25 * np.arange(npix), (300, 1))
    x = np.arange(npix, dtype=float)
    flux = np.full((300, npix), 50.0)
    for pos in (100.0, 250.0, 253.0):
        flux += 5000 * np.exp(-0.5 * ((x - pos) / 1.2) ** 2)
    err = np.sqrt(flux)
    mask = np.zeros(flux.shape, np.int16)
    cat = Table(dict(ID=[1, 2, 3], WAVE=15000.0 + 0.25 * np.array([100.0, 250.0, 253.0]),
                     DOUBLET=[0, 0, 0], DBL_WSEP=[0.0, 0.0, 0.0], USELSF=[1, 1, 1]))
    win = W.airglow_windows(flux, err, mask, wave, cat, cat, rows=[5, 6])
    assert len(win) == 2                     # line 1 in each row; 2 and 3 too close
    assert set(win.fiber) == {295, 294}
    assert all(s == "air" for s in win.source)
    assert win.count(15, 1e9) == 2


def test_science_exposures_filter_and_alternate():
    tabs = {
        1: [dict(num=11, exptype="OBJECT", nread=47, configid="100"),
            dict(num=12, exptype="ARCLAMP", nread=12, configid="100"),
            dict(num=13, exptype="OBJECT", nread=47, configid="101"),
            dict(num=14, exptype="OBJECT", nread=14, configid="101")],
        2: [dict(num=21, exptype="OBJECT", nread=47, configid="")],
        3: [dict(num=31, exptype="OBJECT", nread=47, configid="300")],
    }
    out = W.science_exposures("apo", [3, 1, 2], info=lambda obs, mjd: tabs[mjd])
    assert out == [(11, "100"), (31, "300"), (13, "101")]


def test_collect_airglow_stops_when_bins_are_full(monkeypatch):
    rng = np.random.default_rng(4)
    calls = []

    def fake_from_file(path, targets, neighbours, rows=None):
        return [synthetic(30, 100, 0.09, 1.3, half=16, source="air", rng=rng)
                for _ in range(3)]

    monkeypatch.setattr(W, "airglow_from_file", fake_from_file)

    def extract(num):
        calls.append(num)
        return f"ap1D-a-{num}.fits", "conf"

    win, used = W.collect_airglow(["sky"], [(1, "c"), (2, "c"), (3, "c"), (4, "c")],
                                  extract, None, None, target_lines=80,
                                  rows_of=lambda conf: np.arange(30), log=lambda m: None)
    # 30 from the sky frame + 30 per exposure: 80 reached after 2 exposures
    assert used == [1, 2] and calls == [1, 2]
    assert all(w.count() >= 80 for w in win)


def test_sky_rows_maps_fiber_ids():
    data = np.zeros(4, dtype=[("fiberId", int), ("objType", "U10"), ("spectrographId", int)])
    data["fiberId"] = [1, 2, 300, 5]
    data["objType"] = ["SKY", "OBJECT", "SKY", "SKY"]
    data["spectrographId"] = [2, 2, 2, 1]
    rows = W.sky_rows("conf", reader=lambda path: {"fiberdata": data})
    np.testing.assert_array_equal(rows, [0, 299])


def test_header_cards_and_extension_round_trip(tmp_path):
    result = W.WingResult(
        wing=TABLE.copy(), wing_err=np.full((3, 2), 0.01), source=["measured", "table", "measured"],
        table=TABLE, narc=[100, 0, 90], nair=[300, 20, 310], slope=[0.05, np.nan, 0.02],
        gamma_range=[(1.1, 1.5), (np.nan, np.nan), (0.9, 1.2)], warnings=["", "0 arc lines", ""],
        bins=[dict(chip="a", source="air", snr_lo=75.0, snr_hi=150.0, n=300, med_snr=102.0,
                   f=0.074, f_err=0.012, red_chi2=0.7, dchi2_f0=100.0)],
        science_exposures=[1, 2])
    cards = result.header_cards()
    assert all(len(k) <= 8 for k in cards)
    path = tmp_path / "x.fits"
    header = fits.Header()
    for k, v in cards.items():
        header[k] = v
    fits.HDUList([fits.PrimaryHDU(header=header), result.hdu()]).writeto(path)
    with fits.open(path) as h:
        assert h[0].header["WINGF_A"] == pytest.approx(0.075)
        assert h[0].header["WSRC_B"] == "table"
        assert h[0].header["WNSCI"] == 2
        assert h["WING"].data["F"][0] == pytest.approx(0.074)
    import json
    json.dumps(result.summary())


def test_arc_files_need_no_wavelengths(tmp_path):
    # Arc ap1Ds are extracted before the wavelength solution: 4 HDUs only.
    npix = 300
    x = np.arange(npix, dtype=float)
    flux = np.full((300, npix), 100.0) + 1e5 * np.exp(-0.5 * ((x - 150) / 1.2) ** 2)
    for c in "abc":
        fits.HDUList([fits.PrimaryHDU(header=fits.Header({"LAMPTHAR": True})),
                      fits.ImageHDU(flux), fits.ImageHDU(np.sqrt(flux)),
                      fits.ImageHDU(np.zeros(flux.shape, np.int16))]).writeto(
            tmp_path / f"ap1D-{c}-1.fits")
    fits.HDUList([fits.PrimaryHDU(header=fits.Header({"LAMPTHAR": False})),
                  fits.ImageHDU(flux)]).writeto(tmp_path / "ap1D-a-2.fits")
    win = W.arc_windows_from_files([tmp_path / "ap1D-a-1.fits", tmp_path / "ap1D-a-2.fits"])
    assert [len(w) for w in win] == [300, 300, 300]   # UNe frame 2 skipped


def test_airglow_windows_correct_a_wavelength_offset():
    npix = 400
    wave = np.tile(15000.0 + 0.25 * np.arange(npix), (300, 1))
    x = np.arange(npix, dtype=float)
    true = np.array([60.0, 140.0, 220.0, 300.0])
    flux = np.full((300, npix), 50.0)
    for pos in true:
        flux += 5000 * np.exp(-0.5 * ((x - pos - 4.3) / 1.2) ** 2)   # 4.3 px off
    err = np.sqrt(flux)
    cat = Table(dict(ID=[1, 2, 3, 4], WAVE=15000.0 + 0.25 * true, DOUBLET=[0] * 4,
                     DBL_WSEP=[0.0] * 4, USELSF=[1] * 4))
    assert W.line_shift(flux, err, wave, cat, rows=range(5)) == pytest.approx(4.3, abs=0.05)
    win = W.airglow_windows(flux, err, np.zeros(flux.shape, np.int16), wave, cat, cat,
                            rows=range(5))
    peaks = [o[np.argmax(y)] for o, y in zip(win.off, win.y)]
    assert len(win) == 20 and np.all(np.abs(peaks) < 0.6)
