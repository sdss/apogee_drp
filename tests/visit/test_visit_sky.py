"""Sky subtraction methods (``apred/visit/sky.py``, ``skyhybrid.py``) and
the ``skysub`` switch, on a synthetic exposure.

The exposure has 300 fibers, every ninth a sky fiber.  Every fiber sees
the same airglow lines and continuum, multiplied by its own throughput
(+-4%), drawn with its own LSF (core width rising along the slit) on its
own wavelengths (shifted by a fraction of a pixel from fiber to fiber).
Non-sky fibers also hold a star.  The true sky of each fiber is known.
"""

import numpy as np
import pytest

import apogee_drp
from apogee_drp.apred.visit import sky as skymod
from apogee_drp.apred.visit import skyhybrid
from apogee_drp.apred.visit import skymodel as sm
from apogee_drp.datamodel.frame import ChipFrame, Frame

NROW, NPIX = 300, 320
SKY_ROWS = np.arange(4, NROW, 9)
LINES = np.array([15530.0, 15541.3, 15556.7, 15571.2, 15589.9, 15603.4, 15618.8])
FLUXES = np.array([6000.0, 2500.0, 9000.0, 4000.0, 12000.0, 3000.0, 7000.0])


def lsf_vector(sigma):
    """Packed GH LSF with one Gaussian core of ``sigma`` pixels, no wing."""
    return np.array([1.0, 0.0, 0.0, 0.0, sigma, 1.0, 2.0, 0.0, 0.0, 0.0, 2.0])


def synthetic(seed=3, telescope="apo25m"):
    rng = np.random.default_rng(seed)
    rows = np.arange(NROW)
    sigma = 1.0 + 0.5 * rows / NROW                   # LSF width along the slit
    lsfcoef = np.array([lsf_vector(s) for s in sigma])
    lsf = sm.ChipLSF(lsfcoef.T)
    throughput = 1.0 + 0.04 * rng.standard_normal(NROW)
    x = np.arange(NPIX, dtype=float)
    chips, truth = [], []
    for c in range(3):
        wave = np.empty((NROW, NPIX))
        true_sky = np.empty((NROW, NPIX))
        for r in rows:
            wave[r] = 15520.0 + 15.0 * c + 0.33 * (x + 0.45 * np.sin(0.7 * r) + 0.002 * r)
            L = sm.line_matrix(lsf, int(r), wave[r], LINES + 15.0 * c, NPIX)
            true_sky[r] = throughput[r] * (L @ FLUXES + 40.0)
        star = np.zeros((NROW, NPIX))
        is_star = ~np.isin(rows, SKY_ROWS)
        absorb = 1 - 0.3 * np.exp(-0.5 * ((x - 150) / 2.0) ** 2)
        star[is_star] = 1500.0 * absorb
        clean = true_sky + star
        err = np.sqrt(np.clip(clean, 1, None) + 25.0)
        flux = clean + err * rng.standard_normal(clean.shape)
        chip = ChipFrame(flux.astype(np.float32), err.astype(np.float32),
                         np.zeros((NROW, NPIX), dtype=np.int16))
        chip.wavelength = wave
        chip.lsfcoef = lsfcoef.copy()
        chip.header["EXPTIME"] = 473.0
        chips.append(chip)
        truth.append(true_sky)
    frame = Frame(*chips)
    objtype = np.where(np.isin(rows, SKY_ROWS), "SKY", "STAR")
    fiberdata = {
        "fiberid": 300 - rows,
        "spectrographid": np.full(NROW, 2),
        "holetype": np.full(NROW, "OBJECT"),
        "objtype": objtype,
        "ra": 180.0 + rng.uniform(-1, 1, NROW),
        "dec": rng.uniform(-1, 1, NROW),
        "mag": np.full((NROW, 5), 15.0),
    }
    plugmap = {"mjd": 61000, "fiberdata": fiberdata}
    return frame, plugmap, np.array(truth)


def line_residual(out, truth, rows):
    """Median over ``rows`` of RMS(sky - true sky) at the line pixels, as a
    fraction of the RMS line signal (the test bed's ``line_frac``)."""
    values = []
    for c, chip in enumerate(out):
        for r in rows:
            t = truth[c, r]
            on = t > 40 * 1.2 + 200
            d = np.asarray(chip.sky, dtype=float)[r] - t
            values.append(np.sqrt(np.mean(d[on] ** 2)) / np.sqrt(np.mean((t[on] - 40) ** 2)))
    return float(np.median(values))


@pytest.fixture(scope="module")
def exposure():
    return synthetic()


@pytest.fixture(scope="module")
def results(exposure):
    frame, plugmap, truth = exposure
    out = {}
    for method in ("nearest", "rows", "hybrid"):
        out[method] = skymod.sky_subtract(frame, plugmap, method=method, return_metrics=True)
    return out


TARGETS = np.setdiff1d(np.arange(20, 280), np.r_[SKY_ROWS, 75, 225])


def test_nearest_is_the_default_and_matches_suboption_1(exposure, results):
    frame, plugmap, _ = exposure
    default = skymod.sky_subtract(frame, plugmap)
    for a, b in zip(default, results["nearest"][0]):
        np.testing.assert_array_equal(a.flux, b.flux)
        np.testing.assert_array_equal(a.sky, b.sky)
        assert "SKYMETH" not in a.header


def test_unknown_method_is_rejected(exposure):
    frame, plugmap, _ = exposure
    with pytest.raises(ValueError, match="method must be one of"):
        skymod.sky_subtract(frame, plugmap, method="best")


def test_hybrid_with_full_lsf_correction_everywhere(exposure, results):
    """The synthetic LSFs are exact, so the full correction wins in every chip."""
    frame, plugmap, truth = exposure
    full = skymod.sky_subtract(frame, plugmap, method="hybrid", correction="lsf")
    rows = line_residual(results["rows"][0], truth, TARGETS)
    assert line_residual(full, truth, TARGETS) < rows
    with pytest.raises(ValueError):
        skymod.sky_subtract(frame, plugmap, method="hybrid", correction=("lsf", "lsf"))


def test_row_methods_beat_production(exposure, results):
    _, _, truth = exposure
    prod = line_residual(results["nearest"][0], truth, TARGETS)
    rows = line_residual(results["rows"][0], truth, TARGETS)
    hyb = line_residual(results["hybrid"][0], truth, TARGETS)
    assert rows < prod
    assert hyb < rows                  # the LSF correction fixes the width trend
    assert hyb < 0.7 * prod


def test_hybrid_headers_and_scale(exposure, results):
    _, _, truth = exposure
    out, metrics = results["hybrid"]
    for chip, corr in zip(out, ("lsf", "lsf", "resample")):     # APO auto
        assert chip.header["SKYMETH"] == "hybrid"
        assert chip.header["SKYCORR"] == corr
        assert chip.header["SKYNSKY"] == SKY_ROWS.size
        assert abs(chip.header["SKYWSCL"] - 1.0) < 0.03
        assert "SKYNOTE" not in chip.header
    assert metrics.nskies == SKY_ROWS.size


def test_subtracted_flux_and_errors(exposure, results):
    frame, _, _ = exposure
    out = results["hybrid"][0]
    for src, chip in zip(frame, out):
        nosky = np.int16(skymod.BITS.getval("NOSKY"))
        for r in TARGETS[::25]:
            has = (chip.mask[r] & nosky) == 0
            assert has.mean() > 0.95
            np.testing.assert_allclose(chip.flux[r][has], src.flux[r][has] - chip.sky[r][has],
                                       rtol=1e-5, atol=1e-2)
            assert np.all(chip.err[r] >= src.err[r])
            assert np.all(chip.skyerr[r] > 0)
            # pixels without sky: zero flux, BADERR (as production)
            assert np.all(chip.flux[r][~has] == 0)
            assert np.all(chip.err[r][~has] == skymod.BADERR)


def test_fpi_rows_are_left_alone(exposure, results):
    frame, _, _ = exposure
    out = results["hybrid"][0]
    for src, chip in zip(frame, out):
        for r in (75, 225):
            np.testing.assert_array_equal(chip.flux[r], src.flux[r])
            assert not np.any(chip.sky[r])


def test_lco_uses_its_fpi_rows_and_resampling_correction(exposure):
    frame, plugmap, _ = exposure
    out = skymod.sky_subtract(frame, plugmap, method="hybrid", telescope="lco25m")
    for src, chip, corr in zip(frame, out, ("none", "resample", "resample")):
        assert chip.header["SKYCORR"] == corr
        for r in (87, 218):
            np.testing.assert_array_equal(chip.flux[r], src.flux[r])
        assert np.any(chip.sky[75])


def test_nearest_lco_skips_lco_fpi_rows(exposure):
    """Production at LCO skips rows 87/218, as IDL apskysub does."""
    frame, plugmap, _ = exposure
    out = skymod.sky_subtract(frame, plugmap, telescope="lco25m")
    chip = out.chipb
    assert not np.any(chip.sky[87]) and not np.any(chip.sky[218])
    assert np.any(chip.sky[75]) and np.any(chip.sky[225])


def test_sky_fibers_never_use_themselves(exposure, results):
    _, _, truth = exposure
    frame = exposure[0]
    res = skyhybrid.chip_sky(frame.chipb.wavelength, frame.chipb.flux, frame.chipb.err, frame.chipb.mask,
                             None, SKY_ROWS, SKY_ROWS, correction="none")
    for r, used in res.rows.items():
        assert r not in used and used.size == skyhybrid.NEAREST


def test_missing_lsf_falls_back_to_rows(exposure):
    frame, plugmap, truth = exposure
    import copy
    nolsf = copy.deepcopy(frame)
    for chip in nolsf:
        chip.lsfcoef = None
    out = skymod.sky_subtract(nolsf, plugmap, method="hybrid")
    rows = skymod.sky_subtract(frame, plugmap, method="rows")
    for a, b in zip(out, rows):
        assert a.header["SKYCORR"] == "none"
        assert "no LSF" in a.header["SKYNOTE"]
        np.testing.assert_allclose(a.sky, b.sky)


def test_bad_sky_pixels_are_not_used(exposure):
    frame, plugmap, truth = exposure
    import copy
    bad = copy.deepcopy(frame)
    row = int(SKY_ROWS[10])
    bad.chipb.flux[row, 100:110] = 1e6
    bad.chipb.mask[row, 100:110] = 1          # a BADMASK bit
    out = skymod.sky_subtract(bad, plugmap, method="rows")
    target = row + 1
    assert np.max(np.abs(out.chipb.sky[target, 95:115] - truth[1, target, 95:115])) < 300


def test_self_scale_recovers_throughput_despite_a_star():
    """20 sky lines, one of them on a deep stellar line."""
    rng = np.random.default_rng(1)
    x = np.arange(1000.0)
    centers = np.linspace(30, 970, 20)
    amps = rng.uniform(2000, 10000, centers.size)
    lines = sum(a * np.exp(-0.5 * ((x - c) / 1.3) ** 2) for a, c in zip(amps, centers))
    star = 2000 * (1 - 0.4 * np.exp(-0.5 * ((x - centers[7]) / 2.0) ** 2))
    err = np.sqrt(lines + star + 25)
    flux = 1.07 * lines + star + err * rng.standard_normal(x.size)
    k = skyhybrid.self_scale(flux, err, np.zeros(x.size, int), lines, lines)
    assert abs(k - 1.07) < 0.01


def test_nearest_rows():
    np.testing.assert_array_equal(skyhybrid.nearest_rows(np.array([0, 5, 10, 12, 30]), 10, 3),
                                  [12, 5, 0])


# ----------------------------------------------------------------------
# The switch
# ----------------------------------------------------------------------
def test_skysub_is_nearest_by_default(monkeypatch):
    monkeypatch.delenv("APOGEE_DRP_SKYSUB", raising=False)
    monkeypatch.setitem(apogee_drp.config, "skysub", "nearest")
    assert apogee_drp.skysub_method() == "nearest"


def test_skysub_config_environment_and_errors(monkeypatch):
    monkeypatch.delenv("APOGEE_DRP_SKYSUB", raising=False)
    monkeypatch.setitem(apogee_drp.config, "skysub", "Hybrid")
    assert apogee_drp.skysub_method() == "hybrid"
    monkeypatch.setenv("APOGEE_DRP_SKYSUB", "rows")     # the environment wins
    assert apogee_drp.skysub_method() == "rows"
    monkeypatch.setenv("APOGEE_DRP_SKYSUB", "magic")
    with pytest.raises(ValueError):
        apogee_drp.skysub_method()


def test_plan_keyword_overrides(monkeypatch):
    from apogee_drp.apred.visit.visit import _skysub
    monkeypatch.delenv("APOGEE_DRP_SKYSUB", raising=False)
    monkeypatch.setitem(apogee_drp.config, "skysub", "nearest")
    assert _skysub(None) == "nearest"
    assert _skysub("") == "nearest"
    assert _skysub(" HYBRID ") == "hybrid"
    with pytest.raises(ValueError):
        _skysub("magic")


def test_shipped_config_has_production_sky():
    from pathlib import Path
    import yaml
    path = Path(apogee_drp.__file__).parent / "etc" / "apogee_drp.yml"
    assert yaml.safe_load(path.read_text())["skysub"] == "nearest"


def test_few_sky_fibers_fall_back_to_nearest(exposure):
    frame, plugmap, _ = exposure
    import copy
    few = copy.deepcopy(plugmap)
    objtype = np.array(few["fiberdata"]["objtype"], dtype=object)
    keep = SKY_ROWS[:2]
    objtype[np.isin(np.arange(NROW), SKY_ROWS) & ~np.isin(np.arange(NROW), keep)] = "STAR"
    few["fiberdata"]["objtype"] = objtype.astype(str)
    out = skymod.sky_subtract(frame, few, method="hybrid")
    ref = skymod.sky_subtract(frame, few, method="nearest")
    for a, b in zip(out, ref):
        assert a.header["SKYMETH"] == "nearest"
        assert "used nearest" in a.header["SKYNOTE"]
        np.testing.assert_array_equal(a.sky, b.sky)


# ----------------------------------------------------------------------
# Which sky fibers the production method uses
# ----------------------------------------------------------------------
def positions(nfiber=60, seed=1):
    """Fiber table as in the FPS era: sky fibers have a placeholder ra/dec."""
    rng = np.random.default_rng(seed)
    table = np.zeros(nfiber, dtype=[("ra", float), ("dec", float), ("raobs", float), ("decobs", float)])
    table["raobs"], table["decobs"] = rng.uniform(100, 102, nfiber), rng.uniform(20, 22, nfiber)
    table["ra"], table["dec"] = table["raobs"], table["decobs"]
    skies = np.arange(0, nfiber, 3)
    table["ra"][skies] = table["dec"][skies] = 999999.9
    return table, skies


def true_nearest(table, skies, target, count=5):
    """Brute-force nearest sky fibers from unit vectors, without the target."""
    a, d = np.deg2rad(table["raobs"]), np.deg2rad(table["decobs"])
    xyz = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]).T
    others = [i for i in skies if i != target]
    return sorted(others, key=lambda i: np.sum((xyz[i] - xyz[target]) ** 2))[:count]


def test_nearest_skies_with_placeholder_positions():
    table, skies = positions()
    ra, dec = skymod._fiber_positions(table)
    for target in range(len(table)):              # stars and sky fibers
        chosen = skymod._nearest_skies(skies, target, ra, dec)
        assert list(chosen) == true_nearest(table, skies, target)
        assert target not in chosen


@pytest.mark.parametrize("bad", ["missing", "zero", "placeholder", "nan"])
def test_positions_fall_back_to_ra_dec(bad):
    """Old apPlateData files and 1-m plans have no observed positions."""
    table, skies = positions()
    table["ra"], table["dec"] = table["raobs"], table["decobs"]
    want = [true_nearest(table, skies, i) for i in range(len(table))]
    if bad == "missing":
        table = table[["ra", "dec"]]
    else:
        table["raobs"] = table["decobs"] = {"zero": 0.0, "placeholder": 999999.9, "nan": np.nan}[bad]
    ra, dec = skymod._fiber_positions(table)
    np.testing.assert_array_equal(ra, table["ra"])
    assert [list(skymod._nearest_skies(skies, i, ra, dec)) for i in range(len(table))] == want


def test_sky_fiber_without_any_position_is_last():
    table, skies = positions()
    table["raobs"][skies[2]] = table["decobs"][skies[2]] = 999999.9
    ra, dec = skymod._fiber_positions(table)
    assert np.isnan(ra[skies[2]])
    chosen = skymod._nearest_skies(skies, 1, ra, dec, count=len(skies))
    assert chosen[-1] == skies[2] and len(chosen) == len(skies)


def test_sky_subtract_uses_observed_positions(exposure):
    """Placeholder ra/dec of the sky fibers must not change the result."""
    frame, plugmap, _ = exposure
    fiberdata = dict(plugmap["fiberdata"])
    fiberdata["raobs"], fiberdata["decobs"] = fiberdata["ra"], fiberdata["dec"]
    want = skymod.sky_subtract(frame, plugmap)
    is_sky = fiberdata["objtype"] == "SKY"
    fiberdata["ra"] = np.where(is_sky, 999999.9, fiberdata["ra"])
    fiberdata["dec"] = np.where(is_sky, 999999.9, fiberdata["dec"])
    got = skymod.sky_subtract(frame, dict(plugmap, fiberdata=fiberdata))
    for a, b in zip(want, got):
        np.testing.assert_array_equal(a.flux, b.flux)
