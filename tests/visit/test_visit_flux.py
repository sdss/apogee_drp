import numpy as np

from apogee_drp.apred.visit.flux import (
    BADERR,
    H_ZEROPOINT_FLAMBDA,
    _select_standards,
    _standard_snr,
    flux_calibrate,
)
from apogee_drp.datamodel.frame import ChipFrame, Frame


def _frame(npix=240):
    wavelength_ranges = ((15100, 15800), (15850, 16400), (16450, 16950))
    chips = []
    for letter, limits in zip("abc", wavelength_ranges):
        wavelength = np.broadcast_to(
            np.linspace(*limits, npix), (300, npix)
        ).copy()
        flux = np.full((300, npix), 1000.0, dtype=np.float32)
        chips.append(ChipFrame(flux, np.full_like(flux, 10.0),
                     np.zeros_like(flux, dtype=np.int16), wavelength=wavelength,
                     sky=np.full_like(flux, 100.0), skyerr=np.full_like(flux, 2.0)))
    return Frame(*chips)


def _plugmap(fiberid, objtype, hmag):
    n = len(fiberid)
    mag = np.zeros((n, 3), dtype=float)
    mag[:, 1] = hmag
    return {
        "fiberdata": {
            "spectrographid": np.full(n, 2),
            "holetype": np.full(n, "OBJECT"),
            "objtype": np.asarray(objtype),
            "fiberid": np.asarray(fiberid),
            "mag": mag,
        }
    }


def test_absolute_normalization_and_sky_use_original_chip_b_counts():
    frame = _frame()
    # Physical fibers 1, 2, and 3 map to rows 299, 298, and 297.
    for chip in frame:
        chip.flux[299] = 1100
        chip.flux[298] = 2100
        chip.flux[297] = 100
        chip.err[299, 10] = BADERR
    plugmap = _plugmap([1, 2, 3], ["STAR", "STAR", "SKY"], [10, 0, 0])

    output = flux_calibrate(frame, plugmap)
    expected = 10 ** (-0.4 * 10) * H_ZEROPOINT_FLAMBDA / 1000
    assert np.isclose(output.metadata["fluxcorr"][299], expected)
    # Missing H magnitude and sky fibers receive the median valid norm.
    assert np.isclose(output.metadata["fluxcorr"][298], expected)
    assert np.isclose(output.metadata["fluxcorr"][297], expected)
    assert np.isclose(output.chipb.flux[299, 0], 1100 * expected)
    assert output.chipa.err[299, 10] == BADERR
    assert np.isclose(output.chipc.sky[297, 0], 100 * expected)
    assert frame.chipb.flux[299, 0] == 1100


def test_relative_response_recovers_fifth_order_model():
    frame = _frame(npix=260)
    coefficients = np.array([2e-17, -1e-14, 3e-11, -2e-8, 4e-5])
    offsets = (4.0, 4.25)
    fibers = (1, 2)
    for chip in frame:
        wavelength = chip.wavelength
        x = wavelength - 16000.0
        log_response = sum(
            coefficients[index] * x ** (5 - index) for index in range(5)
        )
        for fiber, offset in zip(fibers, offsets):
            chip.flux[300 - fiber] = 10 ** (log_response[300 - fiber] + offset)
    plugmap = _plugmap(fibers, ["HOT_STD", "HOT_STD"], [0, 0])

    output = flux_calibrate(frame, plugmap)
    fitted = np.array(
        [output.chipa.header[f"FLXPAR{i}"] for i in range(1, 6)]
    )
    np.testing.assert_allclose(fitted, coefficients, rtol=2e-3, atol=2e-20)
    assert output.chipa.header["FLUXNORM"] == 1.0
    assert len(output.chipa.header["HISTORY"]) == 5


def test_hot_standard_with_500_bad_pixels_is_excluded():
    frame = _frame(npix=600)
    frame.chipb.mask[299, :500] = 1
    plugmap = _plugmap([1], ["HOT_STD"], [0])
    output = flux_calibrate(frame, plugmap)
    assert "FLXPAR1" not in output.chipa.header
    assert output.metadata["fluxcorr"][299] == 1


def test_missing_required_field_is_rejected():
    frame = _frame()
    frame.chipc.skyerr = None
    try:
        flux_calibrate(frame, _plugmap([1], ["STAR"], [10]))
    except ValueError as error:
        assert "skyerr" in str(error)
    else:
        raise AssertionError("missing skyerr was accepted")


def _standards_frame(snr, npix=600, seed=3):
    """Frame whose first fibers are flat hot standards with noise.

    Parameters
    ----------
    snr : sequence of float
        S/N per pixel of fibers 1, 2, ...; 0 is a fiber without light.
    npix : int, optional
        Pixels per chip.
    seed : int, optional
        Seed of the random noise.

    Returns
    -------
    frame : Frame
        Spectra with error 10 per pixel.
    plugmap : dict
        Plugmap with the standards as HOT_STD.
    """
    rng = np.random.default_rng(seed)
    frame = _frame(npix=npix)
    for chip in frame:
        for index, value in enumerate(snr):
            # +1: a small sky residual, so a dark fiber passes the
            # "half the pixels are positive" check
            chip.flux[299 - index] = 10 * value + rng.normal(1, 10, npix)
    fibers = np.arange(1, len(snr) + 1)
    return frame, _plugmap(fibers, ["HOT_STD"] * len(snr), np.zeros(len(snr)))


def _coefficients(output):
    """The five response coefficients in the chip-a header."""
    return np.array([output.chipa.header[f"FLXPAR{i}"] for i in range(1, 6)])


def test_dark_hot_standard_does_not_change_the_response():
    frame, plugmap = _standards_frame([60, 50, 40, 70, 0])
    without = {
        "fiberdata": {k: v[:4] for k, v in plugmap["fiberdata"].items()}
    }
    output = flux_calibrate(frame, plugmap)
    np.testing.assert_array_equal(
        _coefficients(output), _coefficients(flux_calibrate(frame, without))
    )
    assert output.chipa.header["HISTORY"][-1] == "AP1DFLUXING: 1,2,3,4"


def test_all_standards_are_kept_when_too_few_are_bright():
    keep, weights = _select_standards(np.array([60.0, 50.0, 1.0, -0.2]))
    assert keep.all()
    assert np.all(np.isfinite(weights)) and weights[3] < 0.01 * weights[0]
    frame, plugmap = _standards_frame([3, 2])
    output = flux_calibrate(frame, plugmap)
    assert output.chipa.header["HISTORY"][-1] == "AP1DFLUXING: 1,2"
    assert np.all(np.isfinite(_coefficients(output)))


def test_standard_weights_follow_snr_and_level_off():
    keep, weights = _select_standards(np.array([4.9, 5.0, 10.0, 100.0, 200.0]))
    assert keep.tolist() == [False, True, True, True, True]
    assert np.isclose(weights[2] / weights[1], 1.84, atol=0.01)
    assert weights[4] / weights[3] < 1.02


def test_equally_bright_standards_match_the_unweighted_fit(monkeypatch):
    import apogee_drp.apred.visit.flux as fluxmod

    frame, plugmap = _standards_frame([50, 50, 50, 50])
    weighted = _coefficients(flux_calibrate(frame, plugmap))
    monkeypatch.setattr(
        fluxmod, "_select_standards",
        lambda snr: (np.ones(snr.size, bool), np.ones(snr.size)),
    )
    equal = _coefficients(flux_calibrate(frame, plugmap))
    x = np.linspace(-850, 950, 50)
    difference = np.polyval(np.append(weighted - equal, 0.0), x)
    assert np.max(np.abs(difference)) < 2e-4


def test_standard_snr_ignores_bad_pixels():
    frame = _frame()
    for chip in frame:
        chip.flux[299, :150] = 1e6
        chip.mask[299, :150] = 1
        chip.err[298] = BADERR
        chip.mask[297] = 1
    snr = _standard_snr(list(frame), np.array([299, 298, 297]), 16639)
    assert np.isclose(snr[0], 100)
    assert snr[1] < 0.1 and snr[2] == 0
