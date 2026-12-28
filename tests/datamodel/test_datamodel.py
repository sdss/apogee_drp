"""Unit tests of apogee_drp.datamodel on small synthetic files.

The round trip of real production files of every type is in
test_roundtrip_production.py (run where the production tree is mounted).
"""

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from apogee_drp import datamodel as dm
from apogee_drp.datamodel.fitsio import HDU, Layout

from fitscompare import compare_files


def _write(path, hdus):
    fits.HDUList(hdus).writeto(path)
    return str(path)


def test_layout_lookup():
    assert dm.layout("Cframe") is dm.layout("apCframe") is dm.layout("cframe")
    assert dm.layout("asWave").kind == "Wave"
    with pytest.raises(ValueError, match="unknown file type"):
        dm.layout("apNothing")


def test_every_layout_has_its_container_fields():
    for kind, lay in dm.LAYOUTS.items():
        obj = dm.fitsio.empty_container(lay.container)
        for spec in lay.hdus:
            if spec.field is None:
                continue
            known = spec.field in lay.container.__dataclass_fields__
            assert known or isinstance(getattr(obj, "extra", None), dict), (kind, spec.field)


def test_new_container_gets_layout_names_and_types(tmp_path):
    flux = dm.FluxCal(relflux=np.ones((3, 5)), throughput=np.arange(3.0),
                      refspec=np.zeros(5), medrefspec=np.zeros(5))
    out = dm.write_files(flux, "Flux", tmp_path / "f.fits")[0]
    with fits.open(out) as hdul:
        assert [h.header.get("EXTNAME") for h in hdul[1:]] == [
            "RELATIVE FLUX", "THROUGHPUT", "REFERENCE SPECTRUM", "MEDIAN REFERENCE SPECTRUM"]
        assert hdul[1].header["BUNIT"] == "Relative Flux"
        assert hdul[1].data.dtype == np.dtype(">f4")


def test_unnamed_idl_file_is_read_by_position(tmp_path):
    # IDL apFlux: no EXTNAMEs.
    f = _write(tmp_path / "idl.fits", [
        fits.PrimaryHDU(), fits.ImageHDU(np.ones((3, 5), "f4")),
        fits.ImageHDU(np.arange(3, dtype="f4")), fits.ImageHDU(np.zeros(5, "f4")),
        fits.ImageHDU(np.zeros(5, "f4"))])
    flux = dm.read_files("Flux", f)
    np.testing.assert_array_equal(flux.throughput, [0, 1, 2])
    out = dm.write_files(flux, "Flux", tmp_path / "out.fits")[0]
    assert compare_files(f, out) == []        # still unnamed: written as read


def test_primary_data_offset_old_lsf(tmp_path):
    # Old apLSF: LSFPARS in the primary HDU, LSF ARRAY in HDU 1.
    pars = np.arange(26 * 4, dtype="f4").reshape(26, 4)
    f = _write(tmp_path / "lsf.fits", [fits.PrimaryHDU(pars),
                                       fits.ImageHDU(np.ones((2, 4, 6), "f4"))])
    lsf = dm.read_files("LSF", f)
    assert lsf.io.primary_offset == -1
    assert lsf.lsfcoef.shape == (4, 26)               # (nfiber, npar) in memory
    out = dm.write_files(lsf, "LSF", tmp_path / "out.fits")[0]
    assert compare_files(f, out) == []


def test_exact_names_before_spaceless(tmp_path):
    # apWave has both WAVEPARS and WAVE PARS.
    f = _write(tmp_path / "wave.fits", [
        fits.PrimaryHDU(),
        fits.ImageHDU(np.full((7, 4), 3.0), name="WAVE PARS"),
        fits.ImageHDU(np.full((14, 4), 1.0), name="WAVEPARS"),
        fits.ImageHDU(np.ones((4, 6)), name="WAVELENGTH"),
        fits.ImageHDU(np.ones((4, 2)), name="MEDIAN RMS"),
        fits.ImageHDU(np.ones((4, 2)), name="MEDIAN SIG"),
        fits.ImageHDU(np.ones((9, 4)), name="WAVE ORIGINAL ALLPARS")])
    wave = dm.read_files("Wave", f)
    assert wave.wcoef.shape == (4, 14) and np.all(wave.wcoef == 1)
    assert wave.wavepars.shape == (4, 7) and np.all(wave.wavepars == 3)
    assert wave.groups is None                         # optional, absent


def test_same_name_image_and_table(tmp_path):
    spectra = [fits.ImageHDU(np.ones((2, 3), "f4"), name=n) for n in (
        "FLUX", "ERROR", "MASK", "WAVELENGTH", "SKY FLUX", "SKY ERROR",
        "TELLURIC", "TELLURIC ERROR")]
    coef = [fits.ImageHDU(np.ones((4, 2)), name="WAVE COEFFICIENTS"),
            fits.ImageHDU(np.ones((5, 2)), name="LSF COEFFICIENTS")]
    tables = [fits.BinTableHDU(Table({"FIBERID": [300, 299]}), name="PLUGMAP"),
              fits.BinTableHDU(Table({"PLATE": [1]}), name="PLUGMAP HEADER"),
              fits.BinTableHDU(Table({"SCALE": [2.0]}), name="TELLURIC"),
              fits.BinTableHDU(Table({"TYPE": ["xcorr"]}), name="SHIFT")]
    f = _write(tmp_path / "cf.fits", [fits.PrimaryHDU()] + spectra + coef + tables)
    chip = dm.read_files("Cframe", f)
    assert isinstance(chip.telluric, np.ndarray)
    assert chip.extra["tellstar"]["scale"][0] == 2.0   # lower-case columns
    assert chip.wcoef.shape == (2, 4)
    out = dm.write_files(chip, "Cframe", tmp_path / "out.fits")[0]
    assert compare_files(f, out) == []


def test_missing_optional_shifts_later_positions(tmp_path):
    # IDL apVisit: no FLUX CONVERSION; HDU 11 is the unnamed visit table.
    images = [fits.ImageHDU(np.ones((3, 4), "f4")) for _ in range(8)]
    images += [fits.ImageHDU(np.ones((3, 2))), fits.ImageHDU(np.ones((3, 2)))]
    f = _write(tmp_path / "v.fits", [fits.PrimaryHDU()] + images +
               [fits.BinTableHDU(Table({"APOGEE_ID": ["2M00"]}))])
    star = dm.read_files("Visit", f)
    assert star.extra.get("fluxcorr") is None
    assert star.visit["apogee_id"][0] == "2M00"
    out = dm.write_files(star, "Visit", tmp_path / "out.fits")[0]
    assert compare_files(f, out) == []


def test_repeat_tables_epsf(tmp_path):
    tabs = [fits.BinTableHDU(Table({"FIBER": [np.int16(i)], "LO": [np.int32(i)],
                                    "IMG": [np.ones((2 + i, 3), "f4")]})) for i in range(3)]
    f = _write(tmp_path / "e.fits", [fits.PrimaryHDU()] + tabs)
    epsf = dm.read_files("EPSF", f)
    assert len(epsf.fibers) == 3 and epsf.fibers[2]["img"].shape == (1, 4, 3)
    out = dm.write_files(epsf, "EPSF", tmp_path / "out.fits")[0]
    assert compare_files(f, out) == []


def test_unsigned_mask_and_unknown_hdus_kept(tmp_path):
    f = _write(tmp_path / "2d.fits", [
        fits.PrimaryHDU(), fits.ImageHDU(np.ones((4, 4), "f4"), name="FLUX"),
        fits.ImageHDU(np.ones((4, 4), "f4"), name="ERROR"),
        fits.ImageHDU(np.full((4, 4), 40000, "u2"), name="MASK"),
        fits.ImageHDU(np.zeros(3), name="SOMETHING NEW")])
    chip = dm.read_files("2D", f)
    assert chip.mask.dtype == np.uint16 and chip.mask[0, 0] == 40000
    assert len(chip.io.extra_hdus) == 1
    out = dm.write_files(chip, "2D", tmp_path / "out.fits")[0]
    assert compare_files(f, out) == []


def test_fill_nonfinite_for_new_ap2d(tmp_path):
    flux = np.ones((2, 2), "f4"); flux[0, 0] = np.nan
    err = np.ones((2, 2), "f4"); err[1, 1] = np.inf
    chip = dm.ChipFrame(flux=flux, err=err, mask=np.zeros((2, 2), "i2"))
    out = dm.write_files(chip, "2D", tmp_path / "2d.fits")[0]
    with fits.open(out) as hdul:
        assert hdul["FLUX"].data[0, 0] == 0 and hdul["ERROR"].data[1, 1] == 1e10


def test_required_hdu_missing(tmp_path):
    f = _write(tmp_path / "bad.fits", [fits.PrimaryHDU(), fits.ImageHDU(np.ones(3))])
    with pytest.raises(ValueError, match="no image HDU"):
        dm.read_files("Flux", f)
    with pytest.raises(FileNotFoundError):
        dm.read_files("Flux", tmp_path / "none.fits")


def test_three_chips_make_frame_or_chipset(tmp_path):
    files = []
    for c in "abc":
        flux = dm.FluxCal(relflux=np.ones((2, 3)), throughput=np.ones(2),
                          refspec=np.ones(3), medrefspec=np.ones(3))
        files += dm.write_files(flux, "Flux", tmp_path / f"apFlux-{c}-1.fits")
    cs = dm.read_files("Flux", files)
    assert isinstance(cs, dm.ChipSet) and cs.chip("b").filename == files[1]
    written = dm.write_files(cs, "Flux", [tmp_path / f"o{c}.fits" for c in "abc"])
    assert len(written) == 3
    chips = [dm.ChipFrame(flux=np.ones((2, 3)), err=np.ones((2, 3)),
                          mask=np.zeros((2, 3), "i2")) for _ in range(3)]
    frame_files = dm.write_files(dm.Frame(*chips), "2D",
                                 [tmp_path / f"2d{c}.fits" for c in "abc"])
    frame = dm.read_files("2D", frame_files)
    assert isinstance(frame, dm.Frame)
    frame.set_table("shift", Table({"a": [1]}))
    assert frame.table("shift") is frame.chipc.extra["shift"]


def test_filenames_use_apload():
    class FakeLoad:
        telescope = "apo25m"

        def filename(self, root, chip=None, **kw):
            return f"/x/ap{root}-{chip}-{kw['num']}.fits" if chip else f"/x/ap{root}-{kw['num']}.fits"

    assert dm.filenames("Flux", FakeLoad(), num=5) == [
        "/x/apFlux-a-5.fits", "/x/apFlux-b-5.fits", "/x/apFlux-c-5.fits"]
    assert dm.filenames("Littrow", FakeLoad(), num=5) == ["/x/apLittrow-b-5.fits"]
    assert dm.filenames("Sparse", FakeLoad(), num=5) == ["/x/apSparse-5.fits"]


def test_custom_layout_round_trip(tmp_path):
    from dataclasses import dataclass, field
    from apogee_drp.datamodel.fitsio import FileData

    @dataclass
    class Thing(FileData):
        image: object = None
        header: fits.Header = field(default_factory=fits.Header)
        filename: str = ""

    lay = Layout("Thing", Thing, (HDU(None), HDU("image", "IMG", dtype="i4")))
    out = dm.write_layout(Thing(image=np.arange(4)), tmp_path / "t.fits", lay)
    back = dm.read_layout(out, lay)
    assert back.image.dtype == np.dtype(">i4") and back.io.headers["image"]["EXTNAME"] == "IMG"


def test_idl_header_quirks_kept(tmp_path):
    # IDL: EXTEND = T in a single-HDU file; SIMPLE = T inside an extension.
    p = fits.PrimaryHDU(np.ones((2, 2), "i2"))
    p.header["EXTEND"] = True
    f1 = _write(tmp_path / "bpm.fits", [p])
    out1 = dm.write_files(dm.read_files("BPM", f1), "BPM", tmp_path / "o1.fits")[0]
    assert fits.getheader(out1).get("EXTEND") is True
    ext = fits.ImageHDU(np.ones((2, 3, 4), "f4"))
    ext.header.insert(1, ("SIMPLE", True))
    f2 = str(tmp_path / "lsf.fits")
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.ones((26, 3), "f4")), ext]).writeto(
        f2, output_verify="ignore")
    out2 = dm.write_files(dm.read_files("LSF", f2), "LSF", tmp_path / "o2.fits")[0]
    assert "SIMPLE" not in fits.getheader(out2, 2)    # invalid there: dropped
    assert compare_files(f2, out2) == []


def test_empty_hdu_placeholder_idl_plate(tmp_path):
    # Undithered IDL apPlate: an empty image where the PAIR table goes,
    # then FLUX CONVERSION.
    hdus = [fits.PrimaryHDU()] + [fits.ImageHDU(np.ones((2, 3), "f4")) for _ in range(8)]
    hdus += [fits.ImageHDU(np.ones((4, 2))), fits.ImageHDU(np.ones((5, 2)))]
    hdus += [fits.BinTableHDU(Table({"FIBERID": [1, 2]})), fits.BinTableHDU(Table({"PLATE": [1]})),
             fits.BinTableHDU(Table({"INDEX": [0]})), fits.ImageHDU(),
             fits.ImageHDU(np.ones(2, "f4"))]
    f = _write(tmp_path / "plate.fits", hdus)
    chip = dm.read_files("Plate", f)
    assert chip.extra["pair"] is None and chip.extra["fluxcorr"].shape == (2,)
    out = dm.write_files(chip, "Plate", tmp_path / "out.fits")[0]
    assert compare_files(f, out) == []


def test_partial_read_fields(tmp_path):
    dark = dm.layouts.LAYOUTS["Dark"].container()
    dark.dark = np.ones((3, 4, 4), np.float32)
    dark.chisq = np.zeros((3, 4, 4), np.float32)
    dark.mask = np.full((4, 4), 2, np.uint8)
    f = dm.write_files(dark, "Dark", tmp_path / "d.fits")[0]
    part = dm.read_files("Dark", f, fields=["mask"])
    assert part.dark is None and part.chisq is None
    np.testing.assert_array_equal(part.mask, dark.mask)
    assert part.io.partial
    with pytest.raises(ValueError, match="in part"):
        dm.write_files(part, "Dark", tmp_path / "x.fits")
    head = dm.read_files("Dark", f, fields=())
    assert head.mask is None and "SIMPLE" in head.header
    with pytest.raises(ValueError, match="no field"):
        dm.read_files("Dark", f, fields=["nope"])
    assert not dm.read_files("Dark", f).io.partial


def test_partial_read_repeat_items(tmp_path):
    grid = dm.layouts.LAYOUTS["Telluric"].container()
    grid.wavelength = np.ones((2, 5))
    grid.models = [np.full((3, 2, 5), k, float) for k in range(4)]
    f = dm.write_files(grid, "Telluric", tmp_path / "t.fits")[0]
    part = dm.read_files("Telluric", f, fields=["wavelength", "models[1]", "models[2]"])
    assert part.models[0] is None and part.models[3] is None
    assert part.models[1][0, 0, 0] == 1 and part.models[2][0, 0, 0] == 2
    assert len(part.io.headers["models"]) == 4
    with pytest.raises(ValueError, match="not a repeated"):
        dm.read_files("Telluric", f, fields=["wavelength[0]"])


def test_flux_idl_median_spectrum_name_is_still_read(tmp_path):
    path = tmp_path / "idl.fits"
    fits.HDUList([fits.PrimaryHDU(),
                  fits.ImageHDU(np.ones((3, 5), np.float32), name="RELATIVE FLUX"),
                  fits.ImageHDU(np.ones(3, np.float32), name="THROUGHPUT"),
                  fits.ImageHDU(np.ones(5, np.float32), name="REFERENCE SPECTRUM"),
                  fits.ImageHDU(np.full(5, 2, np.float32),
                                name="MEDIUM REFERENCE SPECTRUM")]).writeto(path)
    assert np.all(dm.read_files("Flux", path).medrefspec == 2)


def test_from_hdus_writes_the_hdus_a_writer_built(tmp_path):
    # apWave as wave.save_apWave builds it: EXTNAME set after the data
    # (no comment), an empty image where there is no data, a table.
    rng = np.random.default_rng(0)
    wcoef, wave, pars = rng.random((14, 4)), rng.random((4, 8)), rng.random((7, 4))
    rms = rng.random((4, 2)).astype(np.float32)
    groups = Table(dict(frame=np.array(["1", "2"]), group=[0, 1]))
    hdus = fits.HDUList([fits.PrimaryHDU()])
    hdus[0].header["NFRAMES"] = (2, "number of frames in fit")
    for data, name in [(wcoef, "WAVEPARS"), (wave, "WAVELENGTH"), (pars, "WAVE PARS"),
                       (rms, "MEDIAN RMS"), (None, "MEDIAN SIG"),
                       (None, "WAVE ORIGINAL ALLPARS")]:
        hdus.append(fits.ImageHDU(data))
        hdus[-1].header["EXTNAME"] = name
    hdus.append(fits.table_to_hdu(groups))
    hdus[-1].header["EXTNAME"] = "GROUPS TABLE"
    old, new = tmp_path / "old.fits", tmp_path / "new.fits"
    hdus.writeto(old)
    values = dict(wcoef=wcoef, wavelength=wave, wavepars=pars, medrms=rms,
                  medsig=None, allpars=None, groups=groups)
    cal = dm.from_hdus("Wave", hdus, values)
    assert cal.wcoef.shape == (4, 14)        # (nfiber, ncoef) in memory
    dm.write_files(cal, "Wave", new)
    assert old.read_bytes() == new.read_bytes()


def test_from_hdus_repeated_hdus_and_primary_data(tmp_path):
    wave = np.arange(6.0).reshape(2, 3)
    models = [np.full((2, 3), k, np.float32) for k in range(3)]   # f4, not the layout's f8
    primary = fits.PrimaryHDU(wave)
    primary.header["EXTNAME"] = "WAVELENGTH"
    hdus = [primary]
    for k, model in enumerate(models):
        hdus.append(fits.ImageHDU(model, name="TELLURIC"))
        hdus[-1].header["AIRMASS"] = 1.0 + k
    old, new = tmp_path / "old.fits", tmp_path / "new.fits"
    fits.HDUList(hdus).writeto(old)
    grid = dm.from_hdus("Telluric", hdus, dict(wavelength=wave, models=models))
    dm.write_files(grid, "Telluric", new)
    assert old.read_bytes() == new.read_bytes()
    assert [h["AIRMASS"] for h in grid.io.headers["models"]] == [1.0, 2.0, 3.0]


def test_from_hdus_lsf_parameters_in_primary_and_extra_tables(tmp_path, monkeypatch):
    # astropy writes the time (to the second) into the CHECKSUM and DATASUM
    # comments, so two checksummed writes differ when they straddle a second.
    # Pin that time so the byte comparison below stays exact.
    monkeypatch.setattr(fits.hdu.base._ValidHDU, "_get_timestamp",
                        lambda self: "2000-01-01T00:00:00")
    # apLSF as the native LSF writer builds it: LSFPARS (f8) in the primary
    # though the layout's primary is empty, then LSF ARRAY, then tables the
    # layout doesn't declare (GLOBAL_LSF, DAILY_LSF), with checksums.
    rng = np.random.default_rng(2)
    pars = rng.random((5, 4))                                  # (npar, nfiber) on disk
    cube = rng.random((3, 4, 6)).astype(np.float32)
    status = Table(dict(FIBER=np.arange(1, 5), OFFSET=rng.random((4, 3))))

    def build():
        primary = fits.PrimaryHDU(pars)
        primary.header["EXTNAME"] = "LSFPARS"
        primary.header["LSFMETHD"] = (3, "Global fit")
        image = fits.ImageHDU(cube, name="LSF ARRAY")
        image.header["CRVAL3"] = -1
        daily = fits.BinTableHDU(status, name="DAILY_LSF")
        daily.header["REFLSF"] = 40030031
        return [primary, image, fits.BinTableHDU(status, name="GLOBAL_LSF"), daily]

    old, new = tmp_path / "old.fits", tmp_path / "new.fits"
    fits.HDUList(build()).writeto(old, checksum=True)
    lsf = dm.from_hdus("LSF", build(), dict(lsfcoef=pars, lsfarray=cube))
    assert lsf.io.primary_offset == -1
    assert lsf.lsfcoef.shape == (4, 5)        # (nfiber, npar) in memory
    assert [h.name for h in lsf.io.extra_hdus] == ["GLOBAL_LSF", "DAILY_LSF"]
    dm.write_files(lsf, "LSF", new, checksum=True)
    assert old.read_bytes() == new.read_bytes()
    back = dm.read_files("LSF", new)
    assert back.io.primary_offset == -1
    assert np.array_equal(back.lsfcoef, pars.T) and back.lsfcoef.dtype.itemsize == 8
    assert np.array_equal(back.lsfarray, cube)


@pytest.mark.parametrize("kind", ["ETrace", "Fiber"])
def test_trace_with_etrace_name_reads_back(tmp_path, kind):
    # psfcal._write_trace writes apETrace/apFiber with EXTNAME = ETRACE;
    # IDL files have no EXTNAME.  Both must read (a plate-era sparse build
    # failed reading an apFiber the fiber builder had just written).
    from apogee_drp.datamodel.calibration import Trace
    trace = np.arange(6 * 2048, dtype="f4").reshape(6, 2048)
    hdr = fits.Header()
    hdr["EXTNAME"] = "ETRACE"
    f = dm.write_files(Trace(trace=trace, header=hdr), kind,
                       tmp_path / f"ap{kind}-a-1.fits")[0]
    assert fits.getheader(f)["EXTNAME"] == "ETRACE"
    np.testing.assert_array_equal(dm.read_files(kind, f).trace, trace)
    idl = _write(tmp_path / "idl.fits", [fits.PrimaryHDU(trace)])
    np.testing.assert_array_equal(dm.read_files(kind, idl).trace, trace)
