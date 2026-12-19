"""Focused unit tests for :mod:`apogee_drp.utils.apload`.

These tests deliberately mock ``sdss_access``.  They test ApLoad's routing
logic without requiring an SDSS tree installation, calibration files, or
network access.
"""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.utils import apload


@pytest.fixture
def load():
    """Return an ApLoad instance without running its environment-heavy init."""
    obj = object.__new__(apload.ApLoad)
    obj.apred = "daily"
    obj.apstar = "stars"
    obj.aspcap = "aspcap"
    obj.results = "results"
    obj.telescope = "apo25m"
    obj.instrument = "apogee-n"
    obj.observatory = "apo"
    obj.verbose = False
    obj.sdss_path = MagicMock()
    obj.sdss_path.full.side_effect = _fake_full
    obj.sdss_path.url.side_effect = (
        lambda root, **kwargs: "https://example.test/" + _fake_full(root, **kwargs)
    )
    # http_access is a read-only property backed by _http_access.
    obj._http_access = MagicMock()
    obj.cmjd = MagicMock(return_value="60000")
    return obj


@pytest.fixture
def frame_load(load, tmp_path, monkeypatch):
    """Create a lightweight loader backed by synthetic ap2D files."""
    def filename(kind, num=None, chip=None, **kwargs):
        assert kind == "2D"
        return str(tmp_path / f"ap2D-{chip}-{int(num):08d}.fits")

    monkeypatch.setattr(load, "filename", filename)
    for index, chip in enumerate("abc"):
        path = Path(filename("2D", num=123, chip=chip))
        fits.HDUList([
            fits.PrimaryHDU(header=fits.Header({"CHIP": chip})),
            fits.ImageHDU(np.full((2, 3), index + 1.0)),
            fits.ImageHDU(np.full((2, 3), index + 0.1)),
            fits.ImageHDU(np.full((2, 3), index, dtype=np.uint16)),
        ]).writeto(path)
    return load


@pytest.fixture
def spectrum_load(load, tmp_path, monkeypatch):
    """Create a lightweight loader backed by synthetic ap1D files."""
    def filename(kind, num=None, chip=None, **kwargs):
        assert kind == "1D"
        return str(tmp_path / f"ap1D-{chip}-{int(num):08d}.fits")

    monkeypatch.setattr(load, "filename", filename)
    for index, chip in enumerate("abc"):
        path = Path(filename("1D", num=123, chip=chip))
        fits.HDUList([
            fits.PrimaryHDU(
                header=fits.Header({"CHIP": chip, "EXPTYPE": "DOMEFLAT"})
            ),
            fits.ImageHDU(np.full((3, 4), index + 1.0)),
            fits.ImageHDU(np.full((3, 4), index + 0.1)),
            fits.ImageHDU(np.full((3, 4), index, dtype=np.uint16)),
        ]).writeto(path)
    path = Path(filename("1D", num=125, chip="a"))
    hdus = [fits.PrimaryHDU(), fits.ImageHDU(np.ones((2, 4))),
            fits.ImageHDU(np.ones((2, 4))), fits.ImageHDU(np.zeros((2, 4), dtype=np.int16))]
    for index, name in enumerate(("WAVELENGTH", "SKY FLUX", "SKY ERROR", "TELLURIC",
                                  "TELLURIC ERROR", "WAVE COEFFICIENTS", "LSF COEFFICIENTS"), 4):
        hdus.append(fits.ImageHDU(np.full((2, 4), index), name=name))
    fits.HDUList(hdus).writeto(path)
    return load


@pytest.fixture
def cframe_load(load, tmp_path, monkeypatch):
    """Create a lightweight loader backed by synthetic apCframe files."""
    def filename(kind, num=None, plate=None, mjd=None, field=None, chip=None, **kwargs):
        assert kind == "Cframe"
        return str(tmp_path / f"apCframe-{chip}-{int(num):08d}.fits")

    monkeypatch.setattr(load, "filename", filename)
    fields = (np.float32, np.float32, np.int16, np.float64, np.float32,
              np.float32, np.float32, np.float32, np.float64, np.float64)
    for offset, chip in enumerate("abc"):
        hdus = [fits.PrimaryHDU(header=fits.Header({"CHIP": chip}))]
        hdus.extend(fits.ImageHDU(np.full((2, 4), offset + 1, dtype=dtype))
                    for dtype in fields)
        hdus.extend([fits.BinTableHDU.from_columns([fits.Column(name="FIBERID", format="J", array=[1, 2])]),
                     fits.BinTableHDU.from_columns([fits.Column(name="NAME", format="8A", array=["test"])]),
                     fits.BinTableHDU.from_columns([fits.Column(name="FIBER", format="J", array=[1])]),
                     fits.BinTableHDU.from_columns([fits.Column(name="SHIFTFIT", format="2E", array=[[0, 0]])])])
        fits.HDUList(hdus).writeto(filename("Cframe", num=123, plate=1, mjd=60000,
                                            field="field", chip=chip))
    return load


@pytest.fixture
def wave_load(load, tmp_path, monkeypatch):
    """Create a lightweight loader backed by synthetic apWave files."""
    def filename(kind, num=None, chip=None, **kwargs):
        assert kind == "Wave"
        return str(tmp_path / f"apWave-{chip}-{int(num):08d}.fits")

    monkeypatch.setattr(load, "filename", filename)
    for index, chip in enumerate("abc"):
        path = Path(filename("Wave", num=456, chip=chip))
        wavelength = np.arange(12.0).reshape(3, 4) + 100.0 * index
        fits.HDUList([
            fits.PrimaryHDU(header=fits.Header({"CHIP": chip})),
            fits.ImageHDU(np.full((2, 2), index)),
            fits.ImageHDU(wavelength),
        ]).writeto(path)
    return load


def _fake_full(root, **kwargs):
    """Make a recognizable fake path from the arguments passed to Path.full."""
    if "chip" not in kwargs:
        raise KeyError("Missing required keyword argument: chip")
    chip = kwargs.get("chip")
    number = kwargs.get("num")
    chip_part = f"-{chip}" if chip is not None else ""
    number_part = f"-{number}" if number is not None else ""
    return f"/redux/{root}{chip_part}{number_part}.fits"


def test_filename_chipless(load):
    result = load.filename("Dark", num=123)

    assert result == "/redux/apDark-123.fits"
    # sdss_access requires a chip, so allfile() renders chip a and removes
    # the chip token from the resulting basename.
    assert load.sdss_path.full.call_args.kwargs["chip"] == "a"
    assert "-None-" not in result


@pytest.mark.parametrize(
    ("root", "expected"),
    [
        ("R", "/redux/apR-123.fits"),
        ("2D", "/redux/ap2D-123.fits"),
    ],
)
def test_filename_exposure_template_omits_none_chip(load, root, expected):
    result = load.filename(root, num=123)

    assert result == expected
    assert "-None-" not in Path(result).name


@pytest.mark.parametrize("chip", ["a", "b", "c"])
def test_filename_single_chip(load, chip):
    result = load.filename("Dark", num=123, chip=chip)

    assert result == f"/redux/apDark-{chip}-123.fits"
    assert load.sdss_path.full.call_args.kwargs["chip"] == chip


@pytest.mark.parametrize(
    "chips",
    [
        ["a", "b", "c"],
        ("a", "b", "c"),
        np.array(["a", "b", "c"]),
    ],
)
def test_filename_chip_sequence(load, chips):
    result = load.filename("Dark", num=123, chip=chips)

    assert result == {
        "a": "/redux/apDark-a-123.fits",
        "b": "/redux/apDark-b-123.fits",
        "c": "/redux/apDark-c-123.fits",
    }


def test_filename_chip_subset_preserves_order(load):
    result = load.filename("Dark", num=123, chip=["c", "a"])

    assert list(result) == ["c", "a"]
    assert list(result.values()) == [
        "/redux/apDark-c-123.fits",
        "/redux/apDark-a-123.fits",
    ]


def test_exists_without_chip_requires_all_three_files(load, tmp_path,
                                                       monkeypatch):
    filenames = {
        chip: tmp_path / f"apR-{chip}-00000123.apz"
        for chip in "abc"
    }

    def filename(root, num=None, chip=None, **kwargs):
        assert root == "R"
        assert chip in "abc"
        return str(filenames[chip])

    monkeypatch.setattr(load, "filename", filename)
    for path in filenames.values():
        path.write_bytes(b"complete")

    assert load.exists("R", num=123)

    filenames["b"].unlink()
    assert not load.exists("R", num=123)


def test_exists_with_chip_sequence_checks_dictionary_values(load, tmp_path,
                                                            monkeypatch):
    filenames = {
        chip: tmp_path / f"apR-{chip}-00000123.apz"
        for chip in "abc"
    }

    def filename(root, num=None, chip=None, **kwargs):
        assert root == "R"
        return {value: str(filenames[value]) for value in chip}

    monkeypatch.setattr(load, "filename", filename)
    for path in filenames.values():
        path.write_bytes(b"complete")

    assert load.exists("R", num=123, chip=["a", "b", "c"])

    filenames["c"].write_bytes(b"")
    assert not load.exists("R", num=123, chip=["a", "b", "c"])


def test_filename_empty_chip_sequence(load):
    with pytest.raises(ValueError, match="chip sequence cannot be empty"):
        load.filename("Dark", num=123, chip=[])
    

@pytest.mark.parametrize("chip", ["d", "A", "", 1])
def test_filename_rejects_invalid_scalar_chip(load, chip):
    with pytest.raises(ValueError, match="Invalid chip"):
        load.filename("Dark", num=123, chip=chip)

    load.sdss_path.full.assert_not_called()


def test_filename_forwards_public_arguments(load):
    load.filename(
        "Visit",
        location=42,
        obj="2M00000000+0000000",
        reduction="red-object",
        plate=1234,
        mjd=60000,
        num=5678,
        fiber=9,
        chip="b",
        field="test-field",
        configid=321,
        fps=True,
    )

    kwargs = load.sdss_path.full.call_args.kwargs
    assert kwargs["location"] == 42
    assert kwargs["obj"] == "2M00000000+0000000"
    assert kwargs["reduction"] == "red-object"
    assert kwargs["plate"] == 1234
    assert kwargs["mjd"] == 60000
    assert kwargs["num"] == 5678
    assert kwargs["fiber"] == 9
    assert kwargs["chip"] == "b"
    assert kwargs["field"] == "test-field"
    assert kwargs["configid"] == 321


def test_legacy_chip_reader_uses_chipless_template(load, monkeypatch):
    calls = []

    def allfile(root, num=None, mjd=None):
        calls.append((root, num, mjd))
        return f"/redux/ap{root}-{num}.fits"

    monkeypatch.setattr(load, "allfile", allfile)
    monkeypatch.setattr(
        load, "_readchip",
        lambda filename, root, **kwargs: (filename, root, kwargs),
    )

    result = load.ap1D(123)

    assert calls == [("1D", 123, "60000")]
    assert result[:2] == ("/redux/ap1D-123.fits", "1D")


@pytest.mark.parametrize(
    ("root", "expected_sdssroot"),
    [
        ("Dark", "apDark"),
        ("allStar", "allStar"),
        ("aspcapStar", "aspcapStar"),
        ("cannonStar", "cannonStar"),
        ("confSummary", "confSummary"),
    ],
)
def test_allfile_selects_sdss_root(load, root, expected_sdssroot):
    load.allfile(root, num=123, chip="a")

    assert load.sdss_path.full.call_args.args == (expected_sdssroot,)


def test_allfile_selects_southern_raw_root(load):
    load.instrument = "apogee-s"
    load.telescope = "lco25m"
    load.observatory = "lco"

    load.allfile("R", num=123, chip="a")

    assert load.sdss_path.full.call_args.args == ("asR",)
    assert load.sdss_path.full.call_args.kwargs["prefix"] == "as"
    load.cmjd.assert_called_once_with(123)


@pytest.mark.parametrize("root", ["R", "2D", "1D"])
def test_allfile_derives_mjd_for_exposure_products(load, root):
    load.allfile(root, num=123, chip="a")

    load.cmjd.assert_called_once_with(123)
    assert load.sdss_path.full.call_args.kwargs["mjd"] == "60000"


def test_allfile_keeps_explicit_mjd(load):
    load.allfile("R", num=123, mjd=59999, chip="a")

    load.cmjd.assert_not_called()
    assert load.sdss_path.full.call_args.kwargs["mjd"] == 59999


@pytest.mark.parametrize(
    "root",
    ["Plan", "PlateSum", "Visit", "VisitSum", "Tellstar", "Cframe", "Plate"],
)
def test_allfile_selects_apo1m_root(load, root):
    load.telescope = "apo1m"

    load.allfile(root, num=123)

    assert load.sdss_path.full.call_args.args == (f"ap{root}-1m",)


def test_allfile_infers_fps_and_field(load, monkeypatch):
    mock_apfield = MagicMock(return_value=("field-1234",))
    monkeypatch.setattr(apload, "apfield", mock_apfield)

    load.allfile("Visit", plate=1234, mjd=60000)

    mock_apfield.assert_called_once_with(1234, telescope="apo25m", fps=True)
    assert load.sdss_path.full.call_args.kwargs["field"] == "field-1234"


@pytest.mark.parametrize(
    ("mjd", "expected_fps"),
    [(59555, False), (59556, True), (60000, True)],
)
def test_allfile_fps_boundary(load, monkeypatch, mjd, expected_fps):
    mock_apfield = MagicMock(return_value=("field",))
    monkeypatch.setattr(apload, "apfield", mock_apfield)

    load.allfile("Visit", plate=1234, mjd=mjd)

    assert mock_apfield.call_args.kwargs["fps"] is expected_fps


def test_allfile_does_not_replace_explicit_field(load, monkeypatch):
    mock_apfield = MagicMock()
    monkeypatch.setattr(apload, "apfield", mock_apfield)

    load.allfile("Visit", plate=1234, mjd=60000, field="given-field")

    mock_apfield.assert_not_called()
    assert load.sdss_path.full.call_args.kwargs["field"] == "given-field"


def test_allfile_calculates_star_healpix(load, monkeypatch):
    mock_obj2healpix = MagicMock(return_value=12345)
    monkeypatch.setattr(apload, "obj2healpix", mock_obj2healpix)

    load.allfile("Star", obj="2M00000000+0000000")

    mock_obj2healpix.assert_called_once_with("2M00000000+0000000")
    assert load.sdss_path.full.call_args.kwargs["healpix"] == 12345


def test_allfile_keeps_explicit_star_healpix(load, monkeypatch):
    mock_obj2healpix = MagicMock()
    monkeypatch.setattr(apload, "obj2healpix", mock_obj2healpix)

    load.allfile("Star", obj="2M00000000+0000000", healpix=54321)

    mock_obj2healpix.assert_not_called()
    assert load.sdss_path.full.call_args.kwargs["healpix"] == 54321


def test_allfile_adds_fz_suffix(load):
    result = load.allfile("2Dmodel", num=123, chip="a", fz=True)

    assert result.endswith(".fits.fz")


def test_allfile_does_not_download_by_default(load, monkeypatch):
    monkeypatch.setattr(apload.os.path, "exists", MagicMock(return_value=False))

    load.allfile("Dark", num=123, chip="a")

    load.http_access.get.assert_not_called()
    load.sdss_path.url.assert_not_called()


def test_allfile_does_not_download_existing_file(load, monkeypatch):
    monkeypatch.setattr(apload.os.path, "exists", MagicMock(return_value=True))

    load.allfile("Dark", num=123, chip="a", download=True)

    load.http_access.get.assert_not_called()


def test_allfile_downloads_missing_file(load, monkeypatch):
    monkeypatch.setattr(apload.os.path, "exists", MagicMock(return_value=False))

    result = load.allfile("Dark", num=123, chip="b", download=True)

    assert result == "/redux/apDark-b-123.fits"
    load.http_access.get.assert_called_once()
    assert load.http_access.get.call_args.args == ("apDark",)
    assert load.http_access.get.call_args.kwargs["chip"] == "b"


def test_allfile_verbose_reports_download_path(
    load, monkeypatch, capsys
):
    load.verbose = True
    monkeypatch.setattr(apload.os.path, "exists", MagicMock(return_value=False))

    load.allfile("Dark", num=123, chip="a", download=True)

    output = capsys.readouterr().out
    assert "downloadPath:" in output
    load.sdss_path.url.assert_called_once()


def test_allfile_passes_same_arguments_to_path_and_download(load, monkeypatch):
    monkeypatch.setattr(apload.os.path, "exists", MagicMock(return_value=False))

    load.allfile("Dark", num=123, chip="c", download=True)

    full_kwargs = load.sdss_path.full.call_args.kwargs
    get_kwargs = load.http_access.get.call_args.kwargs
    assert get_kwargs == full_kwargs
class TestFrame:
    def test_loads_all_chips_by_default(self, frame_load):
        frames = frame_load.frame(123)

        assert set(frames) == {"a", "b", "c"}
        assert frames["b"]["header"]["CHIP"] == "b"
        np.testing.assert_array_equal(frames["c"]["flux"], 3)
        np.testing.assert_array_equal(frames["c"]["err"], 2.1)
        np.testing.assert_array_equal(frames["c"]["mask"], 2)

    def test_can_load_one_chip(self, frame_load):
        frame = frame_load.frame(123, chip="b")

        assert set(frame) == {"header", "flux", "err", "mask"}
        np.testing.assert_array_equal(frame["flux"], 2)

    def test_rejects_invalid_chip(self, frame_load):
        with pytest.raises(ValueError, match="chip"):
            frame_load.frame(123, chip="d")

    def test_arrays_remain_available_after_file_closes(self, frame_load):
        frame = frame_load.frame(123, chip="a")

        assert frame["flux"].flags.owndata
        np.testing.assert_array_equal(frame["flux"], 1)

    def test_requires_all_extensions(self, frame_load):
        filename = Path(
            frame_load.filename("2D", num=124, chip="a")
        )
        fits.PrimaryHDU().writeto(filename)

        with pytest.raises(ValueError, match="required extensions"):
            frame_load.frame(124, chip="a")



class TestSpectrum:
    def test_loads_all_chips_by_default(self, spectrum_load):
        spectra = spectrum_load.spectrum(123)

        assert set(spectra) == {"a", "b", "c"}
        assert spectra["b"]["header"]["CHIP"] == "b"
        assert spectra["b"]["header"]["EXPTYPE"] == "DOMEFLAT"
        np.testing.assert_array_equal(spectra["c"]["flux"], 3.0)
        np.testing.assert_array_equal(spectra["c"]["err"], 2.1)
        np.testing.assert_array_equal(spectra["c"]["mask"], 2)

    def test_can_load_one_chip(self, spectrum_load):
        spectrum = spectrum_load.spectrum(123, chip="b")

        assert set(spectrum) == {"header", "flux", "err", "mask"}
        np.testing.assert_array_equal(spectrum["flux"], 2.0)

    def test_preserves_fiber_pixel_orientation(self, spectrum_load):
        spectrum = spectrum_load.spectrum(123, chip="a")

        assert spectrum["flux"].shape == (3, 4)
        assert spectrum["err"].shape == (3, 4)
        assert spectrum["mask"].shape == (3, 4)

    def test_rejects_invalid_chip(self, spectrum_load):
        with pytest.raises(ValueError, match="chip"):
            spectrum_load.spectrum(123, chip="d")

    def test_arrays_remain_available_after_file_closes(self, spectrum_load):
        spectrum = spectrum_load.spectrum(123, chip="a")

        assert spectrum["flux"].flags.owndata
        assert spectrum["err"].flags.owndata
        assert spectrum["mask"].flags.owndata
        np.testing.assert_array_equal(spectrum["flux"], 1.0)

    def test_loads_optional_visit_extensions(self, spectrum_load):
        spectrum = spectrum_load.spectrum(125, chip="a")

        assert {"wavelength", "sky", "skyerr", "telluric", "telluricerr",
                "wcoef", "lsfcoef"} <= set(spectrum)
        np.testing.assert_array_equal(spectrum["lsfcoef"], 10)

    def test_requires_all_extensions(self, spectrum_load):
        filename = Path(
            spectrum_load.filename("1D", num=124, chip="a")
        )
        fits.PrimaryHDU().writeto(filename)

        with pytest.raises(ValueError, match="required extensions"):
            spectrum_load.spectrum(124, chip="a")


class TestCframe:
    def test_loads_all_chips_and_common_tables(self, cframe_load):
        frame = cframe_load.cframe(123, 1, 60000, field="field")

        assert {"a", "b", "c", "plugmap", "tellstar", "shift"} <= set(frame)
        assert frame["b"]["header"]["CHIP"] == "b"
        assert list(frame["plugmap"]["fiberdata"]["FIBERID"]) == [1, 2]
        np.testing.assert_array_equal(frame["c"]["flux"], 3)

    def test_can_load_one_chip(self, cframe_load):
        frame = cframe_load.cframe(123, 1, 60000, chip="b")

        assert frame["flux"].shape == (2, 4)
        assert frame["filename"].endswith("apCframe-b-00000123.fits")

    def test_rejects_invalid_chip(self, cframe_load):
        with pytest.raises(ValueError, match="chip"):
            cframe_load.cframe(123, 1, 60000, chip="d")

    def test_arrays_remain_available_after_file_closes(self, cframe_load):
        frame = cframe_load.cframe(123, 1, 60000, chip="a")

        assert frame["wavelength"].flags.owndata
        np.testing.assert_array_equal(frame["wavelength"], 1)

    def test_requires_all_extensions(self, cframe_load):
        filename = Path(cframe_load.filename("Cframe", num=124, plate=1, mjd=60000,
                                             field="field", chip="a"))
        fits.PrimaryHDU().writeto(filename)
        with pytest.raises(ValueError, match="required extensions"):
            cframe_load.cframe(124, 1, 60000, field="field", chip="a")


class TestWave:
    def test_loads_all_chips_by_default(self, wave_load):
        waves = wave_load.wave(456)

        assert set(waves) == {"a", "b", "c"}
        assert waves["b"]["header"]["CHIP"] == "b"
        np.testing.assert_array_equal(
            waves["c"]["wavelength"],
            np.arange(12.0).reshape(3, 4) + 200.0,
        )

    def test_can_load_one_chip(self, wave_load):
        wave = wave_load.wave(456, chip="b")

        assert set(wave) == {"header", "wavelength"}
        np.testing.assert_array_equal(
            wave["wavelength"],
            np.arange(12.0).reshape(3, 4) + 100.0,
        )

    def test_preserves_stored_orientation(self, wave_load):
        wave = wave_load.wave(456, chip="a")

        assert wave["wavelength"].shape == (3, 4)
        np.testing.assert_array_equal(
            wave["wavelength"],
            np.arange(12.0).reshape(3, 4),
        )

    def test_rejects_invalid_chip(self, wave_load):
        with pytest.raises(ValueError, match="chip"):
            wave_load.wave(456, chip="d")

    def test_array_remains_available_after_file_closes(self, wave_load):
        wave = wave_load.wave(456, chip="a")

        assert wave["wavelength"].flags.owndata
        np.testing.assert_array_equal(
            wave["wavelength"],
            np.arange(12.0).reshape(3, 4),
        )

    def test_requires_wavelength_extension(self, wave_load):
        filename = Path(
            wave_load.filename("Wave", num=457, chip="a")
        )
        fits.PrimaryHDU().writeto(filename)

        with pytest.raises(ValueError, match="extension 2"):
            wave_load.wave(457, chip="a")


# --- ApLoad.read (datamodel step 5) -------------------------------------------

def test_read_returns_a_frame_of_containers(frame_load):
    from apogee_drp import datamodel as dm
    frame = frame_load.read("2D", 123)
    assert isinstance(frame, dm.Frame)
    assert frame.chipb.flux.shape == (2, 3)
    assert np.all(frame.chipc.flux == 3.0)
    assert frame.chipa.header["CHIP"] == "a"


def test_read_one_chip_and_some_fields(frame_load):
    chip = frame_load.read("ap2D", 123, chip="b", fields=["flux"])
    assert np.all(chip.flux == 2.0)
    assert chip.err is None
    assert chip.io.partial


def test_read_rejects_a_chip_the_type_does_not_have(frame_load):
    with pytest.raises(ValueError, match="no chip"):
        frame_load.read("2D", 123, chip="d")


def test_read_calibration_chipset(load, tmp_path, monkeypatch):
    from apogee_drp import datamodel as dm

    def filename(kind, num=None, chip=None, **kwargs):
        assert kind == "Flux"
        return str(tmp_path / f"apFlux-{chip}-{int(num):08d}.fits")

    monkeypatch.setattr(load, "filename", filename)
    for index, chip in enumerate("abc"):
        dm.write_files(dm.FluxCal(relflux=np.ones((3, 5)), throughput=np.full(3, index),
                                  refspec=np.zeros(5), medrefspec=np.zeros(5)),
                       "Flux", filename("Flux", num=7, chip=chip))
    flux = load.read("Flux", 7)
    assert isinstance(flux, dm.ChipSet)
    assert np.all(flux.chipc.throughput == 2)


def test_read_download_uses_allfile(load, tmp_path, monkeypatch):
    calls = []

    def allfile(root, chip=None, download=False, **kwargs):
        calls.append((root, chip, download, kwargs.get("num")))
        path = tmp_path / f"ap2D-{chip}.fits"
        if not path.exists():
            fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.ones((2, 3))),
                          fits.ImageHDU(np.ones((2, 3))),
                          fits.ImageHDU(np.zeros((2, 3), np.uint16))]).writeto(path)
        return str(path)

    monkeypatch.setattr(load, "allfile", allfile)
    load.read("2D", 5, chip="a", download=True)
    assert calls == [("2D", "a", True, 5)]
    with pytest.raises(ValueError, match="download"):
        load.read("DailyWave", 61381, download=True)
