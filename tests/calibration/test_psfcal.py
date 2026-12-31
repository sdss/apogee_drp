"""Tests for ModelPSF support in the numbered PSF calibration module."""

from pathlib import Path

import numpy as np
import pytest
from apogee_drp.apred.cal import extraction
from astropy.io import fits

from apogee_drp.apred import makecal
from apogee_drp.apred.cal import psfcal
from apogee_drp.apred.cal import utils as cal_utils

# np.trapezoid is the NumPy 2 name; production's older NumPy has np.trapz only
trapezoid = getattr(np, "trapezoid", None) or np.trapz


class FakeLoad:
    apred = "daily"
    telescope = "apo25m"

    def __init__(self, root):
        self.root = Path(root)

    def filename(self, kind, num=None, chip=None, **kwargs):
        infix = f"-{chip}" if chip is not None else ""
        return str(self.root / kind.lower() / f"ap{kind}{infix}-{num}.fits")

    def product_files(self, product, name):
        if product == "fiber":
            return [self.filename("Fiber", num=name, chip=chip)
                    for chip in psfcal.CHIPS]
        if product == "sparse":
            return [self.filename("Sparse", num=name)] + [
                self.filename("EPSF", num=name, chip=chip)
                for chip in psfcal.CHIPS]
        if product == "psf":
            return [
                self.filename(kind, num=name, chip=chip)
                for kind in ("PSF", "EPSF", "ETrace")
                for chip in psfcal.CHIPS
            ]
        if product == "modelpsf":
            return [self.filename("PSFModel", num=name, chip=chip)
                    for chip in psfcal.CHIPS]
        raise AssertionError(f"unexpected product {product}")

    def product_exists(self, product, name):
        return all(Path(filename).is_file() and Path(filename).stat().st_size > 0
                   for filename in self.product_files(product, name))

    def product_delete(self, product, name, **kwargs):
        for filename in self.product_files(product, name):
            path = Path(filename)
            if path.exists() or path.is_symlink():
                path.unlink()


def model_grid(nx=3, ny=4, noffset=31):
    offsets = np.linspace(-5, 5, noffset)
    profile = np.exp(-0.5 * (offsets / 1.2) ** 2)
    profiles = np.broadcast_to(profile, (nx, ny, noffset)).copy()
    x = np.broadcast_to(np.linspace(10, 2000, nx)[:, None], (nx, ny))
    y = np.broadcast_to(np.linspace(10, 2000, ny)[None, :], (nx, ny))
    return profiles, np.stack((x, y)), offsets


def test_registry_modelpsf_files_preserve_compound_name(tmp_path):
    files = FakeLoad(tmp_path).product_files("modelpsf", "12-34")
    assert [Path(filename).name for filename in files] == [
        "apPSFModel-a-12-34.fits", "apPSFModel-b-12-34.fits",
        "apPSFModel-c-12-34.fits"]


def test_obsolete_product_filename_helpers_are_removed():
    assert not hasattr(psfcal, "product_files")
    assert not hasattr(psfcal, "modelpsf_product_files")
    assert not hasattr(psfcal, "_chip_filename")
    assert not hasattr(psfcal, "_load_frame")
    assert not hasattr(psfcal, "_average_frames")
    assert not hasattr(psfcal, "_write_epsf")
    assert not hasattr(psfcal, "_load_epsf")
    assert not hasattr(psfcal, "_make_profile_grid")
    assert not hasattr(psfcal, "_reduce")


@pytest.mark.parametrize(
    "product,name,builder,args,kwargs",
    [
        ("fiber", 12, psfcal.build_fiber, (12,), {}),
        ("sparse", 12, psfcal.build_sparse, ([12],), {}),
        ("psf", 12, psfcal.build_psf, (12,), {"sparseid": 9}),
    ],
)
def test_existing_registered_products_skip_build(
        monkeypatch, tmp_path, product, name, builder, args, kwargs):
    load = FakeLoad(tmp_path)
    for filename in load.product_files(product, name):
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"existing")

    lock_calls = []
    monkeypatch.setattr(psfcal.apload, "ApLoad", lambda **options: load)
    monkeypatch.setattr(
        cal_utils.lock, "lock",
        lambda *call_args, **options:
        lock_calls.append((call_args, options)),
    )
    monkeypatch.setattr(
        psfcal.ap3d, "process_exposures",
        lambda *call_args, **options:
        pytest.fail("an existing product must not be rebuilt"),
    )

    assert builder(*args, **kwargs) is None
    assert lock_calls == []


@pytest.mark.parametrize(
    "builder,args,kwargs,expected_exposures,expected_options",
    [
        (
            psfcal.build_fiber,
            (12,),
            {"darkid": 1, "flatid": 2, "bpmid": 3,
             "clobber": True, "verbose": True},
            [12],
            {"darkid": 1, "flatid": 2, "bpmid": 3},
        ),
        (
            psfcal.build_sparse,
            ([12, 13],),
            {"darkid": 1, "flatid": 2, "bpmid": 3,
             "maxread": [4, 5, 6], "clobber": True,
             "verbose": True},
            [12, 13],
            {"darkid": 1, "flatid": 2, "bpmid": 3,
             "maxread": [4, 5, 6]},
        ),
        (
            psfcal.build_psf,
            (12,),
            {"darkid": 1, "flatid": 2, "bpmid": 3,
             "littrowid": 4, "sparseid": 9,
             "clobber": True, "verbose": True},
            [12],
            {"darkid": 1, "flatid": 2, "bpmid": 3,
             "littrowid": 4},
        ),
    ],
)
def test_builders_dispatch_ap3d_process_exposures(
    monkeypatch, tmp_path, builder, args, kwargs,
    expected_exposures, expected_options,
):
    load = FakeLoad(tmp_path)
    calls = []
    monkeypatch.setattr(psfcal.apload, "ApLoad", lambda **options: load)
    monkeypatch.setattr(cal_utils.lock, "lock", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        psfcal.ap3d,
        "process_exposures",
        lambda *args, **options: calls.append((args, options)),
    )
    load.frame = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("stop after ap3d dispatch")
    )
    # Fiber and sparse read their work directory's ap2D
    monkeypatch.setattr(extraction.BuilderSpectra, "frame",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            RuntimeError("stop after ap3d dispatch")))

    with pytest.raises(RuntimeError, match="stop after ap3d dispatch"):
        builder(*args, **kwargs)

    assert len(calls) == 1
    actual_args, actual_options = calls[0]
    assert list(actual_args[0]) == expected_exposures
    for key, value in expected_options.items():
        assert actual_options[key] == value
    assert actual_options["load"] is load
    assert actual_options["overwrite"] is True
    # Fiber and sparse: always afresh, in their work directories
    if builder is not psfcal.build_psf:
        assert Path(actual_options["outdir"]).parts[-3:-1] == (
            builder.__name__.split("_")[1], "work")
    else:
        assert "outdir" not in actual_options
    assert actual_options["verbose"] is True
    settings = actual_options["settings"].options()
    assert settings["detect_cosmic_rays"] is False
    assert settings["up_the_ramp"] is False
    assert settings["nfowler"] == 1
    assert settings["use_reference"] is False


def test_sparse_dispatches_dark_exposures_separately(
    monkeypatch, tmp_path
):
    load = FakeLoad(tmp_path)
    calls = []
    monkeypatch.setattr(psfcal.apload, "ApLoad", lambda **options: load)
    monkeypatch.setattr(cal_utils.lock, "lock", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        psfcal.ap3d,
        "process_exposures",
        lambda *args, **options: calls.append((args, options)),
    )
    load.frame = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("stop after ap3d dispatch")
    )
    # Fiber and sparse read their work directory's ap2D
    monkeypatch.setattr(extraction.BuilderSpectra, "frame",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            RuntimeError("stop after ap3d dispatch")))

    with pytest.raises(RuntimeError, match="stop after ap3d dispatch"):
        psfcal.build_sparse(
            [12], darkframes=[20, 0, 21], darkid=1, bpmid=2,
            maxread=5)

    assert [list(call[0][0]) for call in calls] == [[12], [20, 21]]
    dark_options = calls[1][1]
    assert dark_options["darkid"] == 1
    assert dark_options["bpmid"] == 2
    assert dark_options["maxread"] == 5
    assert "flatid" not in dark_options


def test_validate_model_grid_normalizes_profiles():
    profiles, labels, offsets = model_grid()
    normalized, actual_labels, actual_offsets = psfcal._validate_model_grid(
        profiles, labels, offsets)
    np.testing.assert_allclose(
        trapezoid(normalized, actual_offsets, axis=2), 1, rtol=2e-6)
    np.testing.assert_allclose(actual_labels, labels, rtol=1e-7)
    # The grid remains float64 so every Numba gridinterp branch has the same
    # return dtype; query labels are converted to float64 by PSF.gridinterp().
    assert normalized.dtype == np.float64


@pytest.mark.parametrize("mutation, message", [
    (lambda p, l, x: (p[:, :, :-1], l, x), "profile length"),
    (lambda p, l, x: (p, l[:, :-1], x), "incompatible"),
    (lambda p, l, x: (np.where(p > 0.9, np.nan, p), l, x), "nonfinite"),
    (lambda p, l, x: (-p, l, x), "negative"),
    (lambda p, l, x: (np.zeros_like(p), l, x), "empty profile"),
])
def test_validate_model_grid_rejects_invalid_data(mutation, message):
    values = mutation(*model_grid())
    with pytest.raises(ValueError, match=message):
        psfcal._validate_model_grid(*values)


def test_write_model_grid_data_model(tmp_path):
    filename = tmp_path / "model.fits"
    profiles, labels, offsets = model_grid()
    psfcal._write_model_grid(
        filename, profiles, labels, offsets, apred="daily",
        sparseid=12, psfid=34, nfbin=5, ncbin=200)
    with fits.open(filename) as hdus:
        assert len(hdus) == 3
        assert hdus[0].header["TYPE"] == "grid"
        assert hdus[0].header["LOG"] is False
        assert hdus[0].header["SPARSEID"] == "12"
        assert hdus[0].header["PSFID"] == "34"
        assert hdus[1].header["EXTNAME"] == "LABELS"
        assert hdus[1].data.shape == labels.shape
        assert hdus[2].header["EXTNAME"] == "X"


def test_written_grid_is_readable_by_psf_class(tmp_path):
    from apogee_drp.apred.psf import PSF
    filename = tmp_path / "model.fits"
    psfcal._write_model_grid(
        filename, *model_grid(), apred="daily", sparseid=12, psfid=34,
        nfbin=5, ncbin=200)
    model = PSF.read(str(filename))
    assert model.kind == "grid"
    assert model.npix == 31
    assert np.all(np.isfinite(model.model([1000, 1000])))


def model_halo():
    from apogee_drp.apred import psf
    knots = psf.SPARSE_WING_KNOTS
    return psf.halo_table([110.0, 1910.0], np.tile(3e-4*np.exp(-knots/20.0), (2, 1)))


def test_write_model_grid_with_halo(tmp_path):
    from apogee_drp.apred.psf import PSF
    from apogee_drp import datamodel as dm
    filename = tmp_path / "model.fits"
    halo = model_halo()
    psfcal._write_model_grid(
        filename, *model_grid(), apred="daily", sparseid=12, psfid=34,
        nfbin=5, ncbin=200, halo=halo, halo_sigma=9.0)
    with fits.open(filename) as hdus:
        assert [h.name for h in hdus] == ["DATA", "LABELS", "X", "HALO"]
        assert hdus[0].header["HALOSIG"] == 9.0
        assert hdus[0].header["HALOAMP"] == 1.0
    model = PSF.read(str(filename))
    np.testing.assert_allclose(model.halo["wing"], halo["wing"])
    assert model.halo_sigma == 9.0
    data = dm.read_files("PSFModel", str(filename))
    np.testing.assert_allclose(np.asarray(data.halo["wing"]), halo["wing"])
    bad = model_halo()
    bad["wing"][0, 0] = np.nan
    with pytest.raises(ValueError, match="halo table"):
        psfcal._write_model_grid(
            filename, *model_grid(), apred="daily", sparseid=12, psfid=34,
            nfbin=5, ncbin=200, halo=bad)


def test_model_grid_without_halo_reads(tmp_path):
    from apogee_drp import datamodel as dm
    filename = tmp_path / "model.fits"
    psfcal._write_model_grid(
        filename, *model_grid(), apred="daily", sparseid=12, psfid=34,
        nfbin=5, ncbin=200)
    assert dm.read_files("PSFModel", str(filename)).halo is None


def patch_builder(monkeypatch, tmp_path):
    load = FakeLoad(tmp_path)
    monkeypatch.setattr(psfcal.apload, "ApLoad", lambda **kwargs: load)
    locks, grid_calls = [], []
    monkeypatch.setattr(
        cal_utils.lock, "lock",
        lambda *args, **kwargs: locks.append((args, kwargs)))
    sparse = Path(load.filename("Sparse", num=12))
    sparse.parent.mkdir(parents=True)
    sparse.write_bytes(b"sparse")
    for chip in "abc":
        filename = Path(load.filename("EPSF", num=34, chip=chip))
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_bytes(b"epsf")

    def make_grid(epsf, sparse, **kwargs):
        grid_calls.append((epsf, sparse, kwargs))
        profiles, labels, offsets = model_grid()
        out = (None, labels[0], labels[1], profiles, offsets, None)
        if kwargs.get("return_halo"):
            out = out + (model_halo(),)
        return out

    monkeypatch.setattr(psfcal, "makeprofilegrid", make_grid)
    return load, locks, grid_calls


def test_build_modelpsf_writes_all_chips(monkeypatch, tmp_path, capsys):
    load, locks, grid_calls = patch_builder(monkeypatch, tmp_path)
    outputs = load.product_files("modelpsf", "12-34")
    assert psfcal.build_modelpsf(
        "12-34", sparseid=12, psfid=34, verbose=True) is None
    assert len(grid_calls) == 3
    assert [Path(call[0]).name for call in grid_calls] == [
        "apEPSF-a-34.fits", "apEPSF-b-34.fits", "apEPSF-c-34.fits"]
    assert all(Path(filename).stat().st_size > 0 for filename in outputs)
    assert "writing ModelPSF chip c" in capsys.readouterr().out
    assert locks[-1][1] == {"clear": True}
    assert all(call[2]["return_halo"] for call in grid_calls)
    with fits.open(outputs[0]) as hdus:
        assert "HALO" in [h.name for h in hdus]


def test_build_modelpsf_existing_short_circuit(monkeypatch, tmp_path, capsys):
    load, _, grid_calls = patch_builder(monkeypatch, tmp_path)
    outputs = load.product_files("modelpsf", "12-34")
    for filename in outputs:
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        Path(filename).write_bytes(b"existing")
    assert psfcal.build_modelpsf(
        "12-34", sparseid=12, psfid=34, verbose=True) is None
    assert not grid_calls
    assert "modelpsf product 12-34 already exists" in capsys.readouterr().out


def test_build_modelpsf_partial_product_rebuilds(monkeypatch, tmp_path):
    load, _, grid_calls = patch_builder(monkeypatch, tmp_path)
    outputs = load.product_files("modelpsf", "12-34")
    Path(outputs[0]).parent.mkdir(parents=True)
    Path(outputs[0]).write_bytes(b"partial")
    psfcal.build_modelpsf("12-34", sparseid=12, psfid=34)
    assert len(grid_calls) == 3
    assert all(Path(filename).stat().st_size > 0 for filename in outputs)


@pytest.mark.parametrize("kwargs, message", [
    ({"sparseid": None, "psfid": 34}, "sparseid"),
    ({"sparseid": 12, "psfid": None}, "psfid"),
    ({"sparseid": 12, "psfid": 34, "nfbin": 0}, "nfbin"),
])
def test_build_modelpsf_validates_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        psfcal.build_modelpsf("12-34", **kwargs)


def test_build_modelpsf_reports_missing_inputs(monkeypatch, tmp_path):
    load = FakeLoad(tmp_path)
    monkeypatch.setattr(psfcal.apload, "ApLoad", lambda **kwargs: load)
    monkeypatch.setattr(cal_utils.lock, "lock", lambda *args, **kwargs: None)
    with pytest.raises(FileNotFoundError, match="Missing ModelPSF inputs"):
        psfcal.build_modelpsf("12-34", sparseid=12, psfid=34)


def test_build_modelpsf_clears_lock_on_failure(monkeypatch, tmp_path):
    _, locks, _ = patch_builder(monkeypatch, tmp_path)
    monkeypatch.setattr(
        psfcal, "makeprofilegrid",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        psfcal.build_modelpsf("12-34", sparseid=12, psfid=34)
    assert locks[-1][1] == {"clear": True}


def test_makecal_modelpsf_dispatches_builder(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        "apogee_drp.apred.cal.psfcal.build_modelpsf",
        lambda *args, **kwargs: calls.append((args, kwargs)))
    context = makecal.CalibrationContext(
        load=FakeLoad(tmp_path), calfile="cal.par", allcaldict={},
        clobber=True, unlock=True, verbose=True)
    monkeypatch.setattr(
        context, "row",
        lambda *args, **kwargs: {"sparse": 12, "psf": 34})
    monkeypatch.setattr(context.load, "product_exists",
                        lambda product, name: True, raising=False)
    makecal.modelpsf("12-34", context)
    assert calls == [(('12-34',), {
        "sparseid": 12, "psfid": 34, "apred": "daily",
        "telescope": "apo25m", "clobber": True, "unlock": True,
        "verbose": True})]


def test_makecal_modelpsf_builds_missing_sparse_and_psf_first(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr("apogee_drp.apred.cal.psfcal.build_modelpsf",
                        lambda *args, **kwargs: order.append("modelpsf"))
    monkeypatch.setattr(makecal, "sparse",
                        lambda name, ctx: order.append(("sparse", name, ctx.clobber)))
    monkeypatch.setattr(makecal, "psf",
                        lambda name, ctx: order.append(("psf", name, ctx.clobber)))
    context = makecal.CalibrationContext(
        load=FakeLoad(tmp_path), calfile="cal.par", allcaldict={}, clobber=True)
    monkeypatch.setattr(context, "row",
                        lambda *args, **kwargs: {"sparse": 12, "psf": 34})
    monkeypatch.setattr(context.load, "product_exists",
                        lambda product, name: False, raising=False)
    makecal.modelpsf("12-34", context)
    assert order == [("sparse", 12, False), ("psf", 34, False), "modelpsf"]


def _idl_scan(centers, rows):
    """Reference: IDL apmkpsf_epsf row loop, one row at a time."""
    k2, out = 0, []
    for j in rows:
        while centers[k2] < j and k2 < len(centers) - 1:
            k2 += 1
        out.append(k2)
    return np.array(out)


def test_next_trace_index_sorted_matches_searchsorted():
    centers = np.array([10.2, 17.0, 23.9, 30.5])
    rows = np.arange(4, 40)
    np.testing.assert_array_equal(psfcal._next_trace_index(centers, rows),
                                  _idl_scan(centers, rows))


def test_next_trace_index_crossed_traces_follow_idl_scan():
    # Trace 2 is fitted just above trace 3 near the chip edge (DR17 flat
    # 13840034, chip a, columns 0-130): IDL keeps going instead of failing.
    centers = np.array([500.4, 507.6, 514.8, 513.3, 520.3])
    rows = np.arange(495, 530)
    k2 = psfcal._next_trace_index(centers, rows)
    np.testing.assert_array_equal(k2, _idl_scan(centers, rows))
    assert np.all(np.diff(k2) >= 0)


def _trace_frame(rows=(40.0, 47.0, 80.0), amplitudes=(300.0, 3000.0, 1000.0),
                 ny=120, nx=400, sigma=1.2):
    """Straight Gaussian traces on a flat-field-like chip."""
    y = np.arange(ny, dtype=float)[:, None]
    flux = np.zeros((ny, nx))
    for row, amplitude in zip(rows, amplitudes):
        flux += amplitude * np.exp(-0.5 * ((y - row) / sigma) ** 2)
    return flux, np.zeros((ny, nx), dtype=np.int64)


def test_find_traces_follows_straight_traces():
    flux, mask = _trace_frame()
    solution = psfcal.find_traces({"flux": flux, "mask": mask},
                                  [40.0, 47.0, 80.0], average=10)
    np.testing.assert_array_equal(solution.fibers, [0, 1, 2])
    np.testing.assert_allclose(solution.trace,
                               np.array([[40.0], [47.0], [80.0]]) + 0 * flux[:3],
                               atol=0.05)   # the bright neighbour's wing


def test_find_traces_masked_rows_do_not_pull_a_faint_trace_onto_its_neighbour():
    # LCO chip a fibers 0/1 and APO chip c fiber 164: a faint trace next
    # to a bright one, with bad pixels on its far side over many columns.
    # Skipping the bad pixels biased each centroid toward the bright
    # neighbour, and the trace walked onto it (0 px apart).  As in IDL, a
    # column whose window has a bad pixel must give no centroid instead.
    flux, mask = _trace_frame()
    mask[36:40, 20:180] = 1
    solution = psfcal.find_traces({"flux": flux, "mask": mask},
                                  [40.0, 47.0, 80.0], average=10,
                                  bad_pixel_bits=1)
    assert np.max(np.abs(solution.trace[0] - 40.0)) < 0.05
    assert np.min(np.diff(solution.trace, axis=0)) > 5.5


def test_follow_traces_keeps_position_across_fully_masked_columns():
    flux, mask = _trace_frame()
    flux[:, 120:150] = np.nan
    trace = psfcal._follow_traces(flux, mask, np.array([40.0, 47.0, 80.0]),
                                  average=10)
    # Columns within ``average`` of the edges are not followed
    assert np.all(np.isnan(trace[:, :10])) and np.all(np.isnan(trace[:, 390:]))
    good = np.isfinite(trace)
    np.testing.assert_allclose(trace[good],
                               np.broadcast_to([[40.0], [47.0], [80.0]],
                                               trace.shape)[good], atol=0.05)


def test_find_traces_cosmic_ray_on_a_dead_fiber_is_not_a_trace():
    # A dead fiber (reference row 62, no light) with a cosmic-ray remnant on
    # it in the middle columns.  The running median and the robust mean of
    # the profile (IDL zap and robust_mean) reject it; a boxcar mean and a
    # plain sum made it a trace.
    flux, mask = _trace_frame()
    flux[61:63, 195:198] = 1.0e6
    solution = psfcal.find_traces({"flux": flux, "mask": mask},
                                  [40.0, 47.0, 62.0, 80.0], average=10)
    np.testing.assert_array_equal(solution.fibers, [0, 1, 3])


def test_robust_mean_rows_rejects_outliers_and_ignores_nan():
    row = np.r_[np.full(50, 10.0), 1000.0, np.nan]
    rows = np.vstack([row, row + 1.0, np.full(52, np.nan)])
    rows[:, :50] += np.tile([-0.5, 0.5], 25)
    mean = psfcal._robust_mean_rows(rows)
    np.testing.assert_allclose(mean[:2], [10.0, 11.0])
    assert np.isnan(mean[2])


def test_idl_smooth_nan_uses_odd_width_and_keeps_edges():
    values = np.arange(10.0)
    values[5] = np.nan
    out = psfcal._idl_smooth_nan(values, 4)          # IDL uses width 5
    np.testing.assert_array_equal(out[[0, 1, 8, 9]], values[[0, 1, 8, 9]])
    np.testing.assert_allclose(out[2], 2.0)
    np.testing.assert_allclose(out[4], np.mean([2.0, 3, 4, 6]))


def test_findpeak_matches_idl():
    y = np.array([0.0, 5, 1, 2, 9, 9, 3, np.nan, 7, 1])
    # 9,9 is a plateau (not a peak); index 8 compares across the NaN to 6
    np.testing.assert_array_equal(psfcal._findpeak(y, 0.0), [1, 8])
    np.testing.assert_array_equal(psfcal._findpeak(y, 6.0), [8])


def test_match_peaks_resolves_duplicates_with_the_mean_offset():
    # Frame shifted by +3 px against the reference.  Fiber 2 also has a
    # stray peak 1.8 px below it; IDL's rule (closest after removing the
    # mean offset) keeps the shifted peak, not the stray one.
    reference = np.arange(10) * 6.5 + 20.0
    peaks = list(reference + 3.0)
    peaks.append(reference[2] - 1.8)
    peaks = np.array(peaks)
    # A 3 px shift is beyond the default 2 px tolerance, so widen it.
    # The old rule (smallest |offset|) kept the stray peak at 1.8 px.
    fibers, positions, _ = psfcal._match_peaks(peaks, reference, tolerance=3.5)
    assert list(fibers) == list(range(10))
    np.testing.assert_allclose(positions[2], reference[2] + 3.0)
