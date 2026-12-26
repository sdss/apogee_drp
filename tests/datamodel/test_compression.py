"""Tile-compressed files (.fits.fz), the ap1X layout and FLUXCAL (design M2).

What is tested:

1. A ``.fits.fz`` name gives compressed image HDUs (tables and the primary
   HDU stay plain), and reading it back gives the data bit for bit,
   NaN, inf and -0 included.
2. A compressed file read and written as ``.fits`` is identical to the
   uncompressed original.
3. The compressed images are recognized as images, never as tables (in
   astropy 5, as at Utah, CompImageHDU is a BinTableHDU subclass).
4. The ap1X layout and the ap1D FLUXCAL HDU.
5. ``ApLoad`` names: 1X is named like 1D; 1D and 1X are found as
   ``.fits.fz`` first, then ``.fits``; new 1X files are ``.fits.fz``.

The round trip of real production files, compressed, is in
test_roundtrip_production.py.
"""

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from apogee_drp import datamodel as dm
from apogee_drp.datamodel.fitsio import _is_table, compressed_hdu

from fitscompare import compare_files


def _awkward_floats(shape, dtype, seed=0):
    # Noise with NaN, +-inf and -0, as real FLUX/ERROR arrays have some.
    rng = np.random.default_rng(seed)
    a = rng.normal(1000.0, 30.0, shape).astype(dtype)
    a.flat[::97] = np.nan
    a.flat[5] = np.inf
    a.flat[6] = -np.inf
    a.flat[7] = -0.0
    return a


def _bits(a):
    a = np.asarray(a)
    return a.astype(a.dtype.newbyteorder("=")).view(f"u{a.itemsize}")


def _ap1d(nfiber=30, npix=64):
    """A small ap1D chip with every HDU, FPITABLE and FLUXCAL included."""
    chip = dm.ChipFrame(
        flux=_awkward_floats((nfiber, npix), "f4", 1),
        err=_awkward_floats((nfiber, npix), "f4", 2),
        mask=np.random.default_rng(3).integers(0, 2**14, (nfiber, npix)).astype("i2"),
        wavelength=np.linspace(15100.0, 15800.0, nfiber * npix).reshape(nfiber, npix),
        wcoef=np.random.default_rng(4).normal(size=(nfiber, 14)))
    chip.header["EXPTYPE"] = "OBJECT"
    chip.extra["fpitable"] = Table({"fiber": np.arange(3), "pixel": np.ones(3)})
    chip.extra["fluxcal"] = _awkward_floats((nfiber, npix), "f4", 5)
    return chip


# 1. and 2.: compressed round trip, and back to the uncompressed file

def test_fz_name_compresses_images_and_reads_back_bit_for_bit(tmp_path):
    chip = _ap1d()
    plain = dm.write_files(chip, "1D", tmp_path / "ap1D-a-1.fits")[0]
    packed = dm.write_files(chip, "1D", tmp_path / "ap1D-a-1.fits.fz")[0]
    with fits.open(packed) as hdul:
        kinds = [type(h).__name__ for h in hdul]
        names = [h.header.get("EXTNAME") for h in hdul[1:]]
    assert kinds == ["PrimaryHDU"] + ["CompImageHDU"] * 5 + ["BinTableHDU", "CompImageHDU"]
    assert names == ["FLUX", "ERROR", "MASK", "WAVELENGTH", "WAVECOEF", "FPITABLE", "FLUXCAL"]
    back = dm.read_files("1D", packed)
    for name in ("flux", "err", "mask", "wavelength", "wcoef"):
        np.testing.assert_array_equal(_bits(getattr(back, name)), _bits(getattr(chip, name)))
    np.testing.assert_array_equal(_bits(back.extra["fluxcal"]), _bits(chip.extra["fluxcal"]))
    assert list(back.extra["fpitable"]["fiber"]) == [0, 1, 2]
    assert compare_files(plain, packed, compressed=True) == []
    # 2. Uncompressed again: the same file as the plain one.
    again = dm.write_files(back, "1D", tmp_path / "again.fits")[0]
    assert compare_files(plain, again) == []


def test_compress_argument_overrides_the_name(tmp_path):
    chip = _ap1d()
    out = dm.write_files(chip, "1D", tmp_path / "x.fits", compress=True)[0]
    with fits.open(out) as hdul:
        assert isinstance(hdul[1], fits.CompImageHDU)
    out = dm.write_files(chip, "1D", tmp_path / "y.fits.fz", compress=False)[0]
    with fits.open(out) as hdul:
        assert not isinstance(hdul[1], fits.CompImageHDU)


def _zcmptype(data, tmp_path):
    # As written in the file (the attribute name differs between astropy
    # versions).
    f = tmp_path / "z.fits.fz"
    fits.HDUList([fits.PrimaryHDU(), compressed_hdu(data)]).writeto(f, overwrite=True)
    with fits.open(f, disable_image_compression=True) as hdul:
        return hdul[1].header["ZCMPTYPE"], hdul[1].header.get("ZQUANTIZ")


def test_compression_types(tmp_path):
    assert _zcmptype(np.zeros((4, 4), "f4"), tmp_path)[0] == "GZIP_2"
    assert _zcmptype(np.zeros((4, 4), "f8"), tmp_path)[0] == "GZIP_2"
    assert _zcmptype(np.zeros((4, 4), "i2"), tmp_path)[0] == "RICE_1"
    assert _zcmptype(np.zeros((4, 4), "i4"), tmp_path)[0] == "RICE_1"
    # 64-bit integers stay uncompressed.
    assert type(compressed_hdu(np.zeros((4, 4), "i8"))) is fits.ImageHDU


def test_large_2d_image_round_trip(tmp_path):
    # ap2D-sized tiles (one row per tile) with a uint mask read as uint.
    image = dm.ChipFrame(flux=_awkward_floats((256, 256), "f4"),
                         err=_awkward_floats((256, 256), "f4", 9),
                         mask=np.arange(256 * 256, dtype="u2").reshape(256, 256))
    packed = dm.write_files(image, "2D", tmp_path / "ap2D-a-1.fits.fz")[0]
    back = dm.read_files("2D", packed)
    # The 2D layout writes ERROR's non-finite values as 1e10, FLUX's as 0.
    plain = dm.write_files(image, "2D", tmp_path / "ap2D-a-1.fits")[0]
    assert compare_files(plain, packed, compressed=True) == []
    np.testing.assert_array_equal(back.mask, image.mask)


# 3. Compressed images are images

def test_compressed_image_is_not_a_table():
    assert not _is_table(fits.CompImageHDU(np.zeros((2, 2), "f4")))
    assert _is_table(fits.BinTableHDU.from_columns([fits.Column("a", "J", array=[1])]))


def test_unknown_compressed_hdu_is_kept(tmp_path):
    # An HDU the layout doesn't know, after FLUXCAL: kept, compressed or not.
    chip = _ap1d()
    f = dm.write_files(chip, "1D", tmp_path / "a.fits")[0]
    with fits.open(f, mode="append") as hdul:
        hdul.append(fits.ImageHDU(np.arange(6.0).reshape(2, 3), name="EXTRA"))
    back = dm.read_files("1D", f)
    packed = dm.write_files(back, "1D", tmp_path / "a.fits.fz")[0]
    assert compare_files(f, packed, compressed=True) == []
    again = dm.write_files(dm.read_files("1D", packed), "1D", tmp_path / "b.fits")[0]
    assert compare_files(f, again) == []


# 4. Layouts

def test_ap1x_layout(tmp_path):
    chip = dm.ChipFrame(flux=np.ones((3, 5), "f4"), err=np.ones((3, 5), "f4"),
                        mask=np.zeros((3, 5), "i2"))
    out = dm.write_files(chip, "1X", tmp_path / "ap1X-a-1.fits.fz")[0]
    with fits.open(out) as hdul:
        assert [h.header.get("EXTNAME") for h in hdul[1:]] == ["FLUX", "ERROR", "MASK"]
        assert hdul[1].header["BUNIT"] == "Flux (ADU)"
    assert dm.layout("ap1X").kind == "1X"


def test_ap1d_without_fluxcal_reads_as_before(tmp_path):
    chip = _ap1d()
    del chip.extra["fluxcal"]
    out = dm.write_files(chip, "1D", tmp_path / "ap1D-a-1.fits")[0]
    with fits.open(out) as hdul:
        assert len(hdul) == 7
    assert dm.read_files("1D", out).extra.get("fluxcal") is None


# 5. ApLoad names

@pytest.fixture
def load(tmp_path, monkeypatch):
    import scipy.signal
    if not hasattr(scipy.signal, "boxcar"):          # for apred.wave on new scipy
        import scipy.signal.windows
        monkeypatch.setattr(scipy.signal, "boxcar", scipy.signal.windows.boxcar,
                            raising=False)
    monkeypatch.setenv("APOGEE_REDUX", str(tmp_path))
    try:
        from apogee_drp.utils.apload import ApLoad
        return ApLoad(apred="t", telescope="apo25m")
    except Exception as exc:                         # no sdss tree here
        pytest.skip(f"ApLoad unavailable: {exc}")


def test_apload_1x_named_like_1d(load):
    one_d = load.filename("1D", num=58190020, chip="b")
    one_x = load.filename("1X", num=58190020, chip="b")
    assert one_d.endswith("/exposures/apogee-n/61381/ap1D-b-58190020.fits")
    assert one_x == one_d.replace("ap1D-b", "ap1X-b") + ".fz"
    assert load.filename("1X", num=58190020).endswith("/ap1X-58190020.fits.fz")
    assert load.filename("1X", num=58190020, chip="b", fz=False).endswith("ap1X-b-58190020.fits")


def test_apload_finds_fz_first_then_fits(load):
    name = load.filename("1D", num=58190020, chip="a", fz=False)
    import os
    os.makedirs(os.path.dirname(name))
    open(name, "w").close()
    assert load.filename("1D", num=58190020, chip="a") == name
    assert load.filename("1D", num=58190020) == name.replace("-a-", "-")
    open(name + ".fz", "w").close()
    assert load.filename("1D", num=58190020, chip="a") == name + ".fz"
    assert load.filename("1D", num=58190020, chip="a", fz=False) == name
    # Other roots are untouched.
    assert load.filename("2D", num=58190020, chip="a").endswith(".fits")


def test_dm_write_uses_fz_write(load):
    chip = dm.ChipFrame(flux=np.ones((3, 5), "f4"), err=np.ones((3, 5), "f4"),
                        mask=np.zeros((3, 5), "i2"))
    frame = dm.Frame(chip, chip, chip)
    written = dm.write(frame, "1X", load, num=58190020)
    assert all(f.endswith(".fits.fz") for f in written)
    with fits.open(written[0]) as hdul:
        assert isinstance(hdul[1], fits.CompImageHDU)
    written = dm.write(frame, "1D", load, num=58190020)   # 1D: not yet (M6)
    assert all(f.endswith(".fits") for f in written)
    assert dm.read("1X", load, num=58190020).chipb.flux.shape == (3, 5)
