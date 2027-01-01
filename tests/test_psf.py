"""Unit and regression tests for :mod:`apogee_drp.apred.psf`.

The suite uses synthetic profiles and detector images, so it requires no
APOGEE calibration files, database connection, or reduction-tree setup.
"""

import gc

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.apred import psf


def test_epsf_roundtrip_preserves_header_centers_and_profiles(tmp_path):
    filename = tmp_path / "epsf.fits"
    profiles = [
        {
            "fiber": 17,
            "cent": np.array([10.5, 10.7]),
            "lo": 8,
            "hi": 11,
            "img": np.arange(8, dtype=float).reshape(2, 4),
        },
        {
            "fiber": 23,
            "lo": 20,
            "hi": 22,
            "img": np.ones((2, 3)),
        },
    ]

    psf.saveepsf(
        filename, profiles, header=fits.Header({"FRAME": 123}),
        compress=False)
    loaded = psf.loadepsf(filename)

    assert fits.getheader(filename)["FRAME"] == 123
    assert fits.getheader(filename)["NTRACE"] == 2
    assert loaded[0]["fiber"] == 17
    assert loaded[0]["lo"] == 8
    assert loaded[0]["hi"] == 11
    np.testing.assert_array_equal(loaded[0]["cent"], profiles[0]["cent"])
    np.testing.assert_array_equal(loaded[0]["img"], profiles[0]["img"])
    assert "cent" not in loaded[1]


def test_loadepsf_infers_trace_count_without_ntrace(tmp_path):
    filename = tmp_path / "epsf.fits"
    row = np.zeros(1, dtype=[
        ("fiber", np.int32), ("lo", np.int32), ("hi", np.int32),
        ("img", np.float64, (2, 3)),
    ])
    row["fiber"], row["lo"], row["hi"], row["img"] = 7, 4, 6, 1
    fits.HDUList([
        fits.PrimaryHDU(),
        fits.BinTableHDU(row),
    ]).writeto(filename)

    loaded = psf.loadepsf(filename)
    assert len(loaded) == 1
    assert loaded[0]["fiber"] == 7


def test_loadepsf_rejects_inconsistent_ntrace(tmp_path):
    filename = tmp_path / "epsf.fits"
    fits.PrimaryHDU(header=fits.Header({"NTRACE": 2})).writeto(filename)
    with pytest.raises(ValueError, match="NTRACE=2"):
        psf.loadepsf(filename)


def make_planar_grid(nx=3, ny=3, nprofile=7, logscale=False):
    """Create an irregular-grid-compatible profile linear in x and y."""
    xvalues = np.linspace(0.0, 2047.0, nx)
    yvalues = np.linspace(0.0, 2047.0, ny)
    xgrid, ygrid = np.meshgrid(xvalues, yvalues, indexing="ij")
    profile_dy = np.linspace(-3.0, 3.0, nprofile)

    grid = np.empty((nx, ny, nprofile), dtype=float)
    for i in range(nx):
        for j in range(ny):
            base = np.exp(-0.5 * (profile_dy / 1.1) ** 2)
            grid[i, j] = base + 1e-5 * xgrid[i, j] + 2e-5 * ygrid[i, j]

    if logscale:
        grid = np.log10(grid)

    labels = np.stack((xgrid, ygrid))
    return profile_dy, xgrid, ygrid, grid, labels


def make_two_trace_epsf(ncol=2048):
    """Create two overlapping, normalized synthetic fiber profiles."""
    epsf = []
    definitions = [(10, 4, 10, 7.1), (27, 9, 15, 11.9)]

    for fiber, lo, hi, center in definitions:
        rows = np.arange(lo, hi + 1, dtype=float)
        profile = np.exp(-0.5 * ((rows - center) / 1.05) ** 2)
        profile /= np.sum(profile)
        image = np.repeat(profile[:, None], ncol, axis=1)
        epsf.append(
            {
                "fiber": fiber,
                "lo": lo,
                "hi": hi,
                "img": image,
                "ycen": np.full(ncol, center),
            }
        )

    return epsf


def render_small_frame(epsf, spectra, nrow=20):
    """Render an EPSF list into a small detector image."""
    ncol = spectra.shape[0]
    image = np.zeros((nrow, ncol), dtype=float)

    for element in epsf:
        fiber = element["fiber"]
        image[element["lo"]:element["hi"] + 1] += (
            element["img"] * spectra[:, fiber][None, :]
        )

    return image


class TestElementaryFunctions:
    def test_leaky_relu(self):
        values = np.array([-3.0, -0.0, 0.0, 2.5])
        expected = np.array([-0.03, 0.0, 0.0, 2.5])
        np.testing.assert_allclose(psf.leaky_relu(values), expected)

    @pytest.mark.parametrize(
        "pars,expected",
        [
            (np.array([2.0, 3.0, -4.0]), np.array([2.0, 3.0, -4.0])),
            (np.array([2.0, 3.0, 5.0, -4.0]), np.array([2.0, 3.0, 5.0, -4.0])),
        ],
    )
    def test_func_poly2d_numba(self, pars, expected):
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([4.0, 5.0, 6.0])

        if len(pars) == 3:
            answer = expected[0] + expected[1] * x + expected[2] * y
        else:
            answer = (
                expected[0]
                + expected[1] * x
                + expected[2] * x * y
                + expected[3] * y
            )

        np.testing.assert_allclose(
            psf.func_poly2d_numba(x, y, pars), answer
        )

    def test_func_poly2d_numba_rejects_unsupported_parameter_count(self):
        x = np.array([1.0])
        y = np.array([2.0])
        with pytest.raises(Exception, match="Only 0, 3, and 4"):
            psf.func_poly2d_numba(x, y, np.ones(2))

    def test_python_and_numba_polynomial_functions_agree(self):
        x = np.array([0.0, 10.0, 100.0])
        y = np.array([20.0, 30.0, 40.0])
        pars = np.array([0.2, -1e-3, 2e-6, 3e-4])
        expected = psf.func_poly2d([x, y], *pars)
        actual = psf.func_poly2d_numba(x, y, pars)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)


class TestGridInterpolation:
    @pytest.mark.parametrize(
        "labels,index",
        [
            ((0.0, 0.0), (0, 0)),
            ((0.0, 2047.0), (0, -1)),
            ((2047.0, 0.0), (-1, 0)),
            ((2047.0, 2047.0), (-1, -1)),
        ],
    )
    def test_gridinterp_corners(self, labels, index):
        _, xgrid, ygrid, grid, _ = make_planar_grid()
        actual = psf.gridinterp(np.array(labels), xgrid, ygrid, grid)
        np.testing.assert_allclose(actual, grid[index[0], index[1]])

    @pytest.mark.parametrize(
        "labels",
        [
            (0.0, 700.0),
            (2047.0, 1300.0),
            (600.0, 0.0),
            (1500.0, 2047.0),
            (700.0, 1300.0),
        ],
    )
    def test_gridinterp_edges_and_interior_are_exact_for_planar_grid(self, labels):
        profile_dy, xgrid, ygrid, grid, _ = make_planar_grid()
        base = np.exp(-0.5 * (profile_dy / 1.1) ** 2)
        expected = base + 1e-5 * labels[0] + 2e-5 * labels[1]
        actual = psf.gridinterp(np.array(labels), xgrid, ygrid, grid)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    # X must be on the detector; Y may be up to 10 pixels off either edge.
    @pytest.mark.parametrize("labels", [(-1.0, 10.0), (10.0, -11.0), (2048.0, 10.0), (10.0, 2058.0)])
    def test_gridinterp_rejects_out_of_detector_coordinates(self, labels):
        _, xgrid, ygrid, grid, _ = make_planar_grid()
        with pytest.raises(ValueError, match="between -10 and 2057"):
            psf.gridinterp(np.array(labels), xgrid, ygrid, grid)


class TestFiberProfileConstruction:
    def test_build_fiber_epsf_shape_and_normalization(self):
        profile_dy, xgrid, ygrid, grid, _ = make_planar_grid()
        trace_y = np.array([100.2, 100.4, 100.6, 100.8])
        detector_y = np.arange(96, 106, dtype=float)
        result = psf.build_fiber_epsf(
            trace_y, detector_y, profile_dy, xgrid, ygrid, grid, False
        )

        assert result.shape == (detector_y.size, trace_y.size)
        assert np.all(result >= 0.0)
        np.testing.assert_allclose(np.sum(result, axis=0), 1.0, atol=1e-14)

    def test_log_and_linear_profile_grids_agree(self):
        profile_dy, xgrid, ygrid, linear_grid, _ = make_planar_grid()
        # Use a spatially invariant profile here. Interpolation in log space
        # is not generally identical to interpolation in linear space when
        # the grid itself varies spatially.
        linear_grid[:] = linear_grid[0, 0]
        log_grid = np.log10(linear_grid)
        trace_y = np.array([500.0, 500.0, 500.0])
        detector_y = 500.0 + profile_dy
        
        linear = psf.build_fiber_epsf(
            trace_y, detector_y, profile_dy, xgrid, ygrid,
            linear_grid, False
        )
        logarithmic = psf.build_fiber_epsf(
            trace_y, detector_y, profile_dy, xgrid, ygrid,
            log_grid, True
        )
        np.testing.assert_allclose(logarithmic, linear, rtol=2e-3, atol=2e-4)

    def test_nonpositive_profile_sum_is_rejected(self):
        profile_dy, xgrid, ygrid, grid, _ = make_planar_grid()
        grid[:] = 0.0
        with pytest.raises(ValueError, match="non-positive sum"):
            psf.build_fiber_epsf(
                np.array([100.0]), np.arange(97.0, 104.0), profile_dy,
                xgrid, ygrid, grid, False
            )

    def test_build_epsf_grid_subset_offsets_and_detector_clipping(self):
        profile_dy, xgrid, ygrid, grid, _ = make_planar_grid()
        ncol = 8
        trace_y = np.vstack(
            (
                np.linspace(5.0, 5.5, ncol),
                np.linspace(100.0, 101.0, ncol),
                np.linspace(2041.0, 2042.0, ncol),
            )
        )
        fibers = np.array([0, 2], dtype=np.int64)
        offset = np.array([0.25, 0.0, 0.0, 0.0])

        cube, centers, row_start, row_stop = psf.build_epsf_grid(
            trace_y[fibers], offset, profile_dy, xgrid, ygrid, grid, False
        )

        assert cube.shape == (2, 100, ncol)
        np.testing.assert_allclose(centers, trace_y[fibers] + 0.25)
        assert row_start[0] == 0
        assert row_stop[1] == 2047

        for i in range(2):
            height = row_stop[i] - row_start[i] + 1
            np.testing.assert_allclose(
                np.sum(cube[i, :height], axis=0), 1.0, atol=1e-14
            )

    def test_build_epsf_grid_rejects_profiles_taller_than_storage(self):
        profile_dy, xgrid, ygrid, grid, _ = make_planar_grid()
        trace_y = np.array([np.linspace(100.0, 300.0, 8)])
        with pytest.raises(ValueError, match="more than 100"):
            psf.build_epsf_grid(
                trace_y, np.zeros(4), profile_dy,
                xgrid, ygrid, grid, False
            )


class TestPSFProfile:
    @pytest.fixture
    def profile(self):
        x = np.linspace(-5.0, 5.0, 101)
        y = 2.0 + 0.3 * x + 0.05 * x**2
        return psf.PSFProfile(x, y)

    def test_quadratic_interpolation_is_exact(self, profile):
        requested = np.linspace(-4.95, 4.95, 73)
        expected = 2.0 + 0.3 * requested + 0.05 * requested**2
        np.testing.assert_allclose(profile(requested), expected, atol=1e-11)

    def test_values_outside_profile_are_zero(self, profile):
        np.testing.assert_array_equal(profile(np.array([-6.0, 6.0])), [0.0, 0.0])

    def test_copy_is_independent(self, profile):
        copied = profile.copy()
        copied.y[0] += 100.0
        assert copied.y[0] != profile.y[0]

    @pytest.mark.parametrize("operation,value", [("add", 3.0), ("sub", 3.0), ("mul", 2.0), ("div", 2.0)])
    def test_scalar_arithmetic(self, profile, operation, value):
        requested = np.linspace(-4.0, 4.0, 21)
        original = profile(requested)
        if operation == "add":
            result = profile + value
            expected = original + value
        elif operation == "sub":
            result = profile - value
            expected = original - value
        elif operation == "mul":
            result = profile * value
            expected = original * value
        else:
            result = profile / value
            expected = original / value
        np.testing.assert_allclose(result(requested), expected, atol=1e-11)

    def test_profile_addition(self, profile):
        result = profile + profile
        requested = np.linspace(-4.0, 4.0, 21)
        np.testing.assert_allclose(result(requested), 2.0 * profile(requested))

    def test_mismatched_profiles_are_rejected(self, profile):
        other = psf.PSFProfile(np.linspace(-4.0, 4.0, 101), np.ones(101))
        with pytest.raises(Exception, match="X arrays must be the same"):
            _ = profile + other


class TestPSFGridObject:
    @pytest.fixture
    def grid_psf(self):
        profile_dy, _, _, grid, labels = make_planar_grid()
        return psf.PSF((grid, labels, profile_dy), kind="grid", log=False)

    def test_grid_model_matches_low_level_interpolator(self, grid_psf):
        labels = np.array([700.0, 1300.0])
        expected = psf.gridinterp(
            labels, grid_psf._xgrid, grid_psf._ygrid, grid_psf._grid
        )
        np.testing.assert_allclose(grid_psf.model(labels), expected)

    def test_call_resamples_to_detector_rows(self, grid_psf):
        labels = np.array([700.0, 1000.25])
        detector_y = np.arange(996.0, 1006.0)
        output = grid_psf(labels, y=detector_y, ycen=labels[1])
        expected = np.interp(
            detector_y - labels[1], grid_psf.y, grid_psf.gridinterp(labels),
            left=grid_psf.gridinterp(labels)[0],
            right=grid_psf.gridinterp(labels)[-1],
        )
        np.testing.assert_allclose(output, expected)

    def test_buildepsf_supports_fiber_subset(self, grid_psf):
        ncol = 8
        traces = np.vstack(
            (
                np.linspace(100.0, 100.5, ncol),
                np.linspace(500.0, 500.5, ncol),
                np.linspace(900.0, 900.5, ncol),
            )
        )
        requested = np.array([0, 2], dtype=np.int64)
        output = grid_psf.buildepsf(
            traces[requested],
            requested,
            offcoef=np.zeros(4),
        )

        assert len(output) == 2
        np.testing.assert_array_equal(
            [element["fiber"] for element in output], requested
        )
        for element in output:
            np.testing.assert_allclose(
                np.sum(element["img"], axis=0), 1.0, atol=1e-14
            )

    def test_repr_contains_kind_and_profile_size(self, grid_psf):
        representation = repr(grid_psf)
        assert "grid" in representation
        assert "Npix=7" in representation

    def test_invalid_kind_is_rejected(self):
        with pytest.raises(ValueError, match="Only .*ann.*grid"):
            psf.PSF(None, kind="invalid")

    def test_out_of_detector_call_is_rejected(self, grid_psf):
        with pytest.raises(ValueError, match="between 0 and 2047"):
            grid_psf(np.array([-1.0, 100.0]))


class TestExtractionHelpers:
    def test_extract_pmul_matches_direct_overlap(self):
        ncol = 2048
        first = {
            "lo": 4,
            "hi": 8,
            "img": np.repeat(np.arange(1.0, 6.0)[:, None], ncol, axis=1),
        }
        second = {
            "lo": 6,
            "hi": 10,
            "img": np.repeat(np.arange(2.0, 7.0)[:, None], ncol, axis=1),
        }
        image = first["img"].T
        actual = psf.extract_pmul(first["lo"], first["hi"], image, second)
        expected_value = np.sum(np.array([3.0, 4.0, 5.0]) * np.array([2.0, 3.0, 4.0]))
        np.testing.assert_allclose(actual, expected_value)

    def test_extract_pmul_no_overlap_returns_zero(self):
        ncol = 2048
        image = np.ones((ncol, 3))
        second = {"lo": 10, "hi": 12, "img": np.ones((3, ncol))}
        actual = psf.extract_pmul(0, 2, image, second)
        np.testing.assert_array_equal(actual, np.zeros(ncol))

    def test_solvefibers_back_substitution(self):
        # Upper-triangular system after forward elimination.
        b = np.array([2.0, 3.0, 4.0])
        c = np.array([0.5, -0.25, 0.0])
        truth = np.array([1.5, -2.0, 3.0])
        v = np.array([
            b[0] * truth[0] + c[0] * truth[1],
            b[1] * truth[1] + c[1] * truth[2],
            b[2] * truth[2],
        ])
        x = np.zeros(3)
        x[-1] = truth[-1]
        xvar = np.zeros(3)
        xvar[-1] = 0.25
        vvar = np.array([1.0, 1.0, 4.0])
        result, result_var = psf.solvefibers(x, xvar, 3, v, b, c, vvar)
        np.testing.assert_allclose(result, truth)
        assert np.all(result_var >= 0.0)

    def test_epsfmodel_clips_nonpositive_spectra_and_honors_filters(self):
        epsf = make_two_trace_epsf()
        spectra = np.zeros((2048, 300))
        spectra[:, 10] = 5.0
        spectra[:, 27] = -3.0

        all_model = psf.epsfmodel(epsf, spectra)
        # These values are indices into the EPSF list, not fiber IDs.
        only_second = psf.epsfmodel(
            epsf, spectra, subonly=np.array([1])
        )
        skip_first = psf.epsfmodel(
            epsf, spectra, skip=np.array([0])
        )
        assert np.max(all_model) > 0.0
        np.testing.assert_array_equal(only_second, 0.0)
        np.testing.assert_array_equal(skip_first, 0.0)


class TestSolveAllColumns:
    def make_system(self, nsystem=3, ncol=12):
        tridiag = np.zeros((3, nsystem, ncol), dtype=float)
        beta = np.zeros((nsystem, ncol), dtype=float)
        betavar = np.ones((nsystem, ncol), dtype=float)
        psftot = np.ones((nsystem, ncol), dtype=float)
        warn = np.zeros((nsystem, ncol), dtype=np.int64)
        bad = np.zeros((nsystem, ncol), dtype=np.int64)
        return tridiag, beta, betavar, psftot, warn, bad

    def test_matches_dense_tridiagonal_solution(self):
        tridiag, beta, betavar, psftot, warn, bad = self.make_system()
        fibers = np.array([5, 2, 11], dtype=np.int64)
        truth = np.array([3.0, -1.5, 4.0])
        matrix = np.array([[2.5, 0.2, 0.0], [0.2, 3.0, -0.3], [0.0, -0.3, 2.0]])

        tridiag[1] = matrix.diagonal()[:, None]
        tridiag[0, 1:] = np.array([matrix[1, 0], matrix[2, 1]])[:, None]
        tridiag[2, :-1] = np.array([matrix[0, 1], matrix[1, 2]])[:, None]
        beta[:] = (matrix @ truth)[:, None]

        spec, err, mask, back = psf.solve_all_columns(
            tridiag, beta, betavar, psftot, fibers, warn, bad, nout=20
        )

        for column in range(4, 8):
            np.testing.assert_allclose(spec[column, fibers], truth, atol=1e-12)
            np.testing.assert_array_equal(mask[column, fibers], 0)
        np.testing.assert_array_equal(back, 0.0)

    def test_diagonal_system_uncertainties(self):
        tridiag, beta, betavar, psftot, warn, bad = self.make_system(nsystem=2)
        fibers = np.array([1, 7], dtype=np.int64)
        diagonal = np.array([2.0, 4.0])
        tridiag[1] = diagonal[:, None]
        beta[:] = np.array([6.0, 20.0])[:, None]
        betavar[:] = np.array([9.0, 16.0])[:, None]

        spec, err, _, _ = psf.solve_all_columns(
            tridiag, beta, betavar, psftot, fibers, warn, bad, nout=10
        )
        np.testing.assert_allclose(spec[4, fibers], [3.0, 5.0])
        np.testing.assert_allclose(err[4, fibers], [1.5, 1.0])

    def test_rejected_middle_trace_is_disconnected_and_masked(self):
        tridiag, beta, betavar, psftot, warn, bad = self.make_system()
        fibers = np.array([0, 1, 2], dtype=np.int64)
        tridiag[1] = 2.0
        tridiag[0, 1:] = 0.7
        tridiag[2, :-1] = 0.7
        beta[0] = 6.0
        beta[1] = 100.0
        beta[2] = 10.0
        psftot[1, 6] = 0.2
        bad[1, 6] = 4
        warn[0, 6] = 32

        spec, _, mask, _ = psf.solve_all_columns(
            tridiag, beta, betavar, psftot, fibers, warn, bad, nout=3
        )

        assert spec[6, 0] == pytest.approx(3.0)
        assert spec[6, 2] == pytest.approx(5.0)
        assert spec[6, 1] == 0.0
        assert mask[6, 0] == 32
        assert mask[6, 1] == (16384 | 4)

    def test_no_good_components_sets_bad_errors_and_masks(self):
        tridiag, beta, betavar, psftot, warn, bad = self.make_system(nsystem=2)
        fibers = np.array([3, 8], dtype=np.int64)
        tridiag[1] = 1.0
        psftot[:, 5] = 0.0
        bad[:, 5] = np.array([1, 4])

        spec, err, mask, _ = psf.solve_all_columns(
            tridiag, beta, betavar, psftot, fibers, warn, bad, nout=10
        )
        np.testing.assert_array_equal(spec[5], 0.0)
        np.testing.assert_array_equal(err[5], psf.BADERR)
        assert mask[5, 3] == (16384 | 1)
        assert mask[5, 8] == (16384 | 4)

    def test_background_component_is_returned_separately(self):
        tridiag, beta, betavar, psftot, warn, bad = self.make_system(nsystem=3)
        fibers = np.array([4, 9], dtype=np.int64)
        tridiag[1] = np.array([2.0, 4.0, 5.0])[:, None]
        beta[:] = np.array([6.0, 20.0, 35.0])[:, None]

        spec, _, _, back = psf.solve_all_columns(
            tridiag, beta, betavar, psftot, fibers, warn, bad,
            doback=True, nout=12
        )
        np.testing.assert_allclose(spec[4, fibers], [3.0, 5.0])
        assert back[4] == pytest.approx(7.0)

    def test_four_pixel_detector_edges_remain_unprocessed(self):
        tridiag, beta, betavar, psftot, warn, bad = self.make_system(nsystem=1)
        fibers = np.array([2], dtype=np.int64)
        tridiag[1] = 1.0
        beta[0] = 12.0

        spec, err, mask, _ = psf.solve_all_columns(
            tridiag, beta, betavar, psftot, fibers, warn, bad, nout=5
        )
        edge = np.array([0, 1, 2, 3, 8, 9, 10, 11])
        np.testing.assert_array_equal(spec[edge], 0.0)
        np.testing.assert_array_equal(err[edge], 999999.09)
        np.testing.assert_array_equal(mask[edge], 1)


class TestExtractionRegression:
    def test_extract2_matches_original_extract_on_synthetic_frame(self):
        ncol = 2048
        epsf = make_two_trace_epsf(ncol=ncol)
        truth = np.zeros((ncol, 300), dtype=float)
        phase = np.linspace(0.0, 2.0 * np.pi, ncol)
        truth[:, 10] = 800.0 + 50.0 * np.sin(phase)
        truth[:, 27] = 350.0 + 30.0 * np.cos(phase)
        image = render_small_frame(epsf, truth)
        frame = {
            "flux": image,
            "err": np.ones_like(image),
            "mask": np.zeros_like(image, dtype=np.int64),
            "header": {"TEST": True},
        }

        oldout, oldback, oldmodel = psf.extract(frame, epsf)
        newout, newback, newmodel = psf.extract2(frame, epsf)
        columns = slice(4, 2044)
        fibers = np.array([10, 27])

        np.testing.assert_allclose(
            newout["flux"][columns, fibers],
            oldout["flux"][columns, fibers],
            rtol=1e-11,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            newout["err"][columns, fibers],
            oldout["err"][columns, fibers],
            rtol=1e-11,
            atol=1e-10,
        )
        np.testing.assert_array_equal(newout["mask"], oldout["mask"])
        np.testing.assert_allclose(newback, oldback)
        np.testing.assert_allclose(newmodel, oldmodel, rtol=1e-12, atol=1e-12)

        # The noiseless synthetic extraction should also recover the truth.
        np.testing.assert_allclose(
            newout["flux"][columns, fibers],
            truth[columns, fibers],
            rtol=1e-11,
            atol=1e-9,
        )

        del oldmodel, newmodel, oldout, newout
        gc.collect()


def test_sparse_column_profile_fills_a_masked_row():
    # A plate-era BPM masks chip c row 1842 in the first column chunk; the
    # NaN row made makeprofilegrid find no sparse traces at all.
    rows = np.arange(2048, dtype=float)
    sim = np.tile(np.exp(-0.5 * ((rows - 1840) / 1.5) ** 2)[:, None], (1, 2048))
    sim[1842, 10:210] = np.nan
    prof = psf.sparse_column_profile(sim, 10, 200)
    assert np.isfinite(prof).all()
    assert prof[:4].sum() == 0 and prof[2044:].sum() == 0
    expected = 0.5 * (sim[1841, 0] + sim[1843, 0])
    assert prof[1842] == pytest.approx(expected)
    assert np.argmax(prof) == 1840
    # An unmasked chunk is unchanged
    np.testing.assert_array_equal(psf.sparse_column_profile(sim, 400, 200)[4:2044],
                                  sim[4:2044, 400])


def make_wing_psf(pedestal=0.0, sigma=0.9, logscale=False):
    """A 2x2 grid PSF: a Gaussian core plus a flat pedestal out to +-14.95 px,
    the shape of the apPSFModel far wing (0.1 px samples, as makeprofilegrid)."""
    profile_dy = np.arange(300) * 0.1 - 14.95
    xvalues = np.array([0.0, 2047.0])
    xgrid, ygrid = np.meshgrid(xvalues, xvalues, indexing="ij")
    prof = np.exp(-0.5 * (profile_dy / sigma) ** 2)
    prof /= np.sum(prof) * 0.1
    prof = prof + pedestal
    grid = np.broadcast_to(prof, (2, 2, profile_dy.size)).copy()
    if logscale:
        grid = np.log10(grid)
    return psf.PSF((grid, np.stack((xgrid, ygrid)), profile_dy), kind="grid", log=logscale)


class TestWingTaper:
    def test_taper_values(self):
        assert psf.wing_taper(0.0) == pytest.approx(1.0, abs=1e-3)
        assert psf.wing_taper(psf.WING_TAPER_RADIUS) == pytest.approx(0.5)
        assert psf.wing_taper(psf.WING_TAPER_RADIUS + 5.0) < 1e-4
        dy = np.linspace(-14, 14, 57)
        np.testing.assert_allclose(psf.wing_taper(dy), psf.wing_taper(-dy))

    def test_taper_wings_linear_and_log_agree(self):
        lin = make_wing_psf(pedestal=4e-4).taper_wings(4.5)
        log = make_wing_psf(pedestal=4e-4, logscale=True).taper_wings(4.5)
        np.testing.assert_allclose(10 ** log._grid, lin._grid, rtol=1e-10)
        expected = make_wing_psf(pedestal=4e-4)._grid * psf.wing_taper(lin.y, 4.5)
        np.testing.assert_allclose(lin._grid, expected, rtol=1e-12)
        e1 = lin.buildepsf(np.full((1, 2048), 1000.3), [0])[0]["img"]
        np.testing.assert_allclose(e1.sum(axis=0), 1.0)
        assert lin.wingtaper == (4.5, psf.WING_TAPER_WIDTH)

    def test_taper_wings_leaves_original_unchanged(self):
        p = make_wing_psf(pedestal=4e-4)
        before = p._grid.copy()
        p.taper_wings(4.5)
        np.testing.assert_array_equal(p._grid, before)

    def test_taper_removes_neighbour_crosstalk(self):
        """A model wing that the data do not have puts a negative copy of a
        bright fiber into its neighbours; the taper removes it.

        30 fibers 6.6 px apart (as APO), the true profile a Gaussian core,
        the model the same core plus a 4e-4 per pixel pedestal (as the
        apPSFModel files).  One bright fiber, the others faint.  Extracted
        as extractwing does it: two passes of psf.extract.
        """
        nfib, ncol = 30, 2048
        trace = 900.0 + 6.6 * np.arange(nfib)[:, None] + np.zeros((1, ncol))
        fibers = np.arange(nfib)
        truth_epsf = make_wing_psf(pedestal=0.0).buildepsf(trace, fibers)
        spec = np.full((ncol, 300), 50.0)
        bright = 15
        spec[:, bright] = 1e5 * (1 + 0.2 * np.sin(np.arange(ncol) / 7.0))
        image = np.zeros((2048, ncol))
        for e in truth_epsf:
            image[e["lo"]:e["hi"] + 1] += e["img"] * spec[:, e["fiber"]][None, :]
        frame = {"flux": image, "err": np.ones_like(image),
                 "mask": np.zeros(image.shape, dtype=np.int64), "header": fits.Header()}

        def leak(model):
            epsf = model.buildepsf(trace, fibers)
            out1, _, _ = psf.extract(frame, epsf)
            out, _, _ = psf.extract(frame, epsf, guess=out1["flux"])
            cols = slice(100, 1900)
            k = [np.polyfit(spec[cols, bright], out["flux"][cols, bright + d], 1)[0] for d in (-2, -1, 1, 2)]
            return np.array(k)

        model = make_wing_psf(pedestal=4e-4)
        k_old = leak(model)
        k_new = leak(model.taper_wings())
        assert np.all(k_old[[1, 2]] < -5e-4)        # +-1: over-subtracted
        assert np.all(np.abs(k_new) < 1e-4)


def test_extraction_key_includes_wing_taper():
    from apogee_drp.apred import ap2d
    # exttype 4 is unchanged; exttype 5 without a taper gives the old key
    import hashlib
    old5 = hashlib.sha1(b"psfid=50;modelpsf=40-50;exttype=5").hexdigest()[:16]
    assert ap2d.extraction_key(50, "40-50", 5, wingtaper=0) == old5
    assert ap2d.extraction_key(50, "40-50", 5) != old5
    assert ap2d.extraction_key(50, "40-50", 5) == ap2d.extraction_key(50, "40-50", 5, psf.WING_TAPER_RADIUS)
    assert ap2d.extraction_key(50, "40-50", 5, 4.5) != ap2d.extraction_key(50, "40-50", 5, 5.0)
    old4 = hashlib.sha1(b"psfid=50;modelpsf=;exttype=4").hexdigest()[:16]
    assert ap2d.extraction_key(50, None, 4) == old4


def test_wing_taper_switch_turns_off_everywhere(monkeypatch):
    # psf.WING_TAPER_RADIUS is the release switch: set to 0, the extraction
    # key is the pre-taper one and extractwing/ap2dproc (default None) use no taper
    import hashlib
    import inspect
    from apogee_drp.apred import ap2d
    old5 = hashlib.sha1(b"psfid=50;modelpsf=40-50;exttype=5").hexdigest()[:16]
    monkeypatch.setattr(psf, "WING_TAPER_RADIUS", 0)
    assert ap2d.extraction_key(50, "40-50", 5) == old5
    assert inspect.signature(psf.extractwing).parameters["wingtaper"].default is None
    assert inspect.signature(ap2d.ap2dproc).parameters["wingtaper"].default is None


def make_sparse_column(wing, ycen, bg=5.0, flux=1000.0):
    """A sparse row profile: Gaussian cores (sigma 1 px) and a wing beyond 3.5 px."""
    rows = np.arange(2048.)
    sflux = bg + 1e-3*rows
    for y in ycen:
        d = np.abs(rows-y)
        sflux = sflux + flux*np.where(d < 3.5, np.exp(-0.5*d**2)/np.sqrt(2*np.pi), wing(d))
    return sflux


class TestSparseDeblend:
    """makeprofilegrid's cuts with the neighbours' wings taken out."""

    wing = staticmethod(lambda d: 3e-4*np.exp(-d/8.))
    # lit fibers 26-41 px apart, as in the sparse pack
    ycen = np.cumsum(np.r_[40., np.tile([26., 34., 41.], 19)]) + 0.3

    def test_shared_wing_is_recovered(self):
        sflux = make_sparse_column(self.wing, self.ycen)
        wing, amp, bg = psf.sparse_wing_fit(sflux, self.ycen)
        knots = psf.SPARSE_WING_KNOTS
        near = knots <= 20
        np.testing.assert_allclose(wing[near], self.wing(knots[near]), rtol=0.03)
        np.testing.assert_allclose(amp, 1000.0, rtol=2e-3)
        np.testing.assert_allclose(bg[[0, 1024, 2047]], 5.0+1e-3*np.array([0, 1024, 2047]), atol=0.05)

    def test_cleaned_cut_is_the_fibers_own_profile(self):
        sflux = make_sparse_column(self.wing, self.ycen)
        wing, amp, bg = psf.sparse_wing_fit(sflux, self.ycen)
        k = 20
        rows = np.arange(int(round(self.ycen[k]))-15, int(round(self.ycen[k]))+16)
        d = np.abs(rows-self.ycen[k])
        own = 1000*np.where(d < 3.5, np.exp(-0.5*d**2)/np.sqrt(2*np.pi), self.wing(d))
        clean = sflux[rows] - bg[rows] - psf.sparse_neighbour_light(rows, self.ycen, amp, wing, k)
        np.testing.assert_allclose(clean, own, rtol=0.02)
        # without the deblend the wing at 10-15 px holds the neighbours' light
        raw = sflux[rows] - (5.0+1e-3*rows)
        far = d > 10
        assert np.all(raw[far]/own[far] > 1.1)

    def test_neighbour_light_handles_no_rows(self):
        out = psf.sparse_neighbour_light(np.array([]), self.ycen, np.ones(len(self.ycen)),
                                         np.ones(len(psf.SPARSE_WING_KNOTS)), 0)
        assert out.size == 0

    def test_deblend_switch(self):
        import inspect
        assert psf.SPARSE_DEBLEND is True
        assert inspect.signature(psf.makeprofilegrid).parameters["deblend"].default is None


def test_sparse_wing_fit_with_evenly_spaced_fibers():
    # LCO's sparse pack lights a fiber every 39.6 px: only W(d) + W(39.6-d) is
    # seen, and the non-negative, non-rising (beyond 12 px) wing settles it
    wing = lambda d: 4e-4*np.exp(-d/7.)
    ycen = 40.3 + 39.6*np.arange(50)
    sflux = make_sparse_column(wing, ycen)
    w, amp, bg = psf.sparse_wing_fit(sflux, ycen)
    knots = psf.SPARSE_WING_KNOTS
    assert np.all(w >= 0)
    near = knots <= 10
    np.testing.assert_allclose(w[near], wing(knots[near]), rtol=0.1, atol=2e-5)


def flat_halo(wing=lambda d: 4e-4*np.exp(-d/20.0), columns=(100.0, 1900.0)):
    """A halo table with the same wing in every column bin."""
    knots = psf.SPARSE_WING_KNOTS
    return psf.halo_table(columns, np.tile(wing(knots), (len(columns), 1)))


class TestHalo:
    """The smooth halo: table, image, model-PSF file and its subtraction."""

    def test_halo_table_checks_shape(self):
        tab = flat_halo()
        assert tab.colnames == ["column", "knots", "wing"]
        assert tab["wing"].shape == (2, psf.SPARSE_WING_KNOTS.size)
        with pytest.raises(ValueError, match="ncolumns, nknots"):
            psf.halo_table([100.0], np.ones((2, 3)))

    def test_wing_interpolated_between_column_bins(self):
        knots = psf.SPARSE_WING_KNOTS
        tab = psf.halo_table([500.0, 1500.0], np.vstack([np.full(knots.size, 1e-4), np.full(knots.size, 3e-4)]))
        k, w = psf.halo_wing_at_columns(tab)
        np.testing.assert_allclose(w[[0, 500, 1000, 1500, 2047], 3], [1e-4, 1e-4, 2e-4, 3e-4, 3e-4])

    def test_halo_image_profile_and_blur(self):
        # one fiber with a flat spectrum: the image across the slit is the wing beyond the core
        tab = flat_halo()
        trace = np.full((1, 2048), 1000.0)
        epsf = make_wing_psf().buildepsf(trace, [0])
        flux = np.full((2048, 300), np.nan)
        flux[:, 0] = 1000.0
        img = psf.halo_image(flux, epsf, tab, sigma=0, corehalf=None)
        d = np.abs(np.arange(2048) - 1000.0)
        expected = 1000.0*np.interp(d, psf.SPARSE_WING_KNOTS, 4e-4*np.exp(-psf.SPARSE_WING_KNOTS/20.0), right=0) \
            * (1 - psf.wing_taper(d))
        np.testing.assert_allclose(img[:, 1000], expected, rtol=1e-6, atol=1e-12)
        assert img[1000, 1000] < 1e-3*img[1010, 1000]          # nothing in the core
        assert np.all(img[1000 + 141:, 1000] == 0)              # nothing past the last knot
        # a spike in the spectrum is spread along the columns by sigma
        flux[:, 0] = 0.0
        flux[1000, 0] = 1000.0
        img = psf.halo_image(flux, epsf, tab, sigma=10.0)
        row = img[1010, :]
        assert np.argmax(row) == 1000
        width = np.sqrt(np.sum(row*(np.arange(2048) - 1000.0)**2)/np.sum(row))
        assert width == pytest.approx(10.0, rel=0.02)

    def test_model_psf_file_keeps_the_halo(self, tmp_path):
        p = make_wing_psf()
        fn = str(tmp_path / "apPSFModel-b-1.fits")
        p.write(fn)
        assert psf.PSF.read(fn).halo is None                      # files without a halo
        p.halo = flat_halo()
        p.halo_sigma, p.halo_amp = 8.0, 1.1
        p.write(fn)
        q = psf.PSF.read(fn)
        np.testing.assert_allclose(q.halo["wing"], p.halo["wing"])
        assert (q.halo_sigma, q.halo_amp) == (8.0, 1.1)
        t = q.taper_wings()
        assert t.halo is q.halo and t.halo_sigma == 8.0

    def test_halo_subtraction_removes_continuum_leak(self):
        """A bright fiber's smooth halo (blurred spectrum) leaks into its faint
        neighbours with the core-only extraction; subtracting the halo built from
        the extracted fluxes, then extracting again (extractwing step 5),
        takes it out and leaves no line pattern.
        """
        nfib, ncol = 30, 2048
        trace = 900.0 + 6.6*np.arange(nfib)[:, None] + np.zeros((1, ncol))
        fibers = np.arange(nfib)
        core = make_wing_psf().taper_wings()
        epsf = core.buildepsf(trace, fibers)
        tab = flat_halo()
        spec = np.full((ncol, 300), 50.0)
        bright = 15
        spec[:, bright] = 1e5*(1 + 0.3*np.sin(np.arange(ncol)/3.0))   # "lines" ~ 3 columns
        image = np.zeros((2048, ncol))
        for e in epsf:
            image[e["lo"]:e["hi"] + 1] += e["img"]*spec[:, e["fiber"]][None, :]
        image += psf.halo_image(spec, epsf, tab, sigma=10.0)
        frame = {"flux": image, "err": np.ones_like(image),
                 "mask": np.zeros(image.shape, dtype=np.int64), "header": fits.Header()}

        def extract2(fr):
            o1, _, _ = psf.extract(fr, epsf)
            o, _, _ = psf.extract(fr, epsf, guess=o1["flux"])
            return o["flux"]

        f0 = extract2(frame)
        himg = psf.halo_image(f0, epsf, tab, sigma=10.0)
        f1 = extract2(dict(frame, flux=image - himg))
        cols = slice(200, 1850)
        for d in (-2, -1, 1, 2):
            excess0 = f0[cols, bright + d] - 50.0
            excess1 = f1[cols, bright + d] - 50.0
            assert np.median(excess0) > 10.0                    # the leak, continuum
            assert abs(np.median(excess1)) < 0.03*np.median(excess0)
            assert np.std(excess1) < 0.5                          # no line pattern either

    def test_halo_switch_and_key(self, monkeypatch):
        import inspect
        from apogee_drp.apred import ap2d
        assert psf.HALO_SUBTRACT is False
        assert inspect.signature(psf.extractwing).parameters["halo"].default is None
        assert inspect.signature(ap2d.ap2dproc).parameters["halo"].default is None
        off = ap2d.extraction_key(50, "40-50", 5)
        assert ap2d.extraction_key(50, "40-50", 5, halo=False) == off
        on = ap2d.extraction_key(50, "40-50", 5, halo=True)
        assert on != off
        monkeypatch.setattr(psf, "HALO_SUBTRACT", True)
        assert ap2d.extraction_key(50, "40-50", 5) == on
        assert ap2d.extraction_key(50, "40-50", 5, wingtaper=0) == ap2d.extraction_key(50, "40-50", 5, 0, False)


class TestHaloSides:
    """Lopsided halos: separate wings below and above the trace."""

    def test_sparse_fit_finds_lopsided_wing(self):
        rows = np.arange(2048.)
        ycen = np.cumsum(np.r_[40., np.tile([26., 34., 41.], 19)])
        wdn = lambda d: 6e-4*np.exp(-d/8.)
        wup = lambda d: 3e-4*np.exp(-d/8.)
        sflux = np.full(2048, 5.)
        for y in ycen:
            d = np.abs(rows-y)
            sflux += 1000*np.where(d < 3.5, np.exp(-0.5*d**2)/2.5066, np.where(rows < y, wdn(d), wup(d)))
        w, amp, bg = psf.sparse_wing_fit(sflux, ycen, sides=True)
        assert w.shape == (2, psf.SPARSE_WING_KNOTS.size)
        k = list(psf.SPARSE_WING_KNOTS).index(10)
        assert w[0, k] == pytest.approx(wdn(10.), rel=0.05)
        assert w[1, k] == pytest.approx(wup(10.), rel=0.05)
        clean = psf.sparse_neighbour_light(rows[500:520], ycen, amp, w, 0)
        assert np.all(np.isfinite(clean))

    def test_halo_table_sides_checked(self):
        knots = psf.SPARSE_WING_KNOTS
        w = np.ones((2, knots.size))
        tab = psf.halo_table([1.0, 2.0], w, below=2*w, above=0.5*w)
        assert "wing_below" in tab.colnames and "wing_above" in tab.colnames
        _, b = psf.halo_wing_at_columns(tab, side="below")
        _, s = psf.halo_wing_at_columns(flat_halo(), side="below")   # no sides: symmetric
        assert b[0, 0] == 2.0 and s.shape == (2048, knots.size)
        with pytest.raises(ValueError, match="both"):
            psf.halo_table([1.0, 2.0], w, below=w)
        with pytest.raises(ValueError, match="wing_above"):
            psf.halo_table([1.0, 2.0], w, below=w, above=np.ones((3, knots.size)))

    def test_halo_image_uses_each_side(self):
        knots = psf.SPARSE_WING_KNOTS
        base = 4e-4*np.exp(-knots/20.0)
        tab = psf.halo_table([100.0, 1900.0], np.tile(base, (2, 1)),
                             below=np.tile(2*base, (2, 1)), above=np.tile(0.5*base, (2, 1)))
        epsf = make_wing_psf().buildepsf(np.full((1, 2048), 1000.0), [0])
        flux = np.full((2048, 1), 1000.0)
        img = psf.halo_image(flux, epsf, tab, sigma=0)
        assert img[990, 1000] == pytest.approx(4*img[1010, 1000], rel=1e-6)

    def test_halo_scaled_by_core_fraction(self):
        # the wing is per unit +-3-row core sum: the image scales with that fraction
        tab = flat_halo()
        epsf = make_wing_psf().taper_wings().buildepsf(np.full((1, 2048), 1000.0), [0])
        e = epsf[0]
        rows = e["lo"] + np.arange(e["img"].shape[0])
        frac = e["img"][np.abs(rows - 1000) <= 3, 1000].sum() / e["img"][:, 1000].sum()
        assert 0.5 < frac < 1.0
        flux = np.full((2048, 1), 1000.0)
        full = psf.halo_image(flux, epsf, tab, sigma=0, corehalf=None)
        core = psf.halo_image(flux, epsf, tab, sigma=0)
        assert core[1012, 1000] == pytest.approx(frac*full[1012, 1000], rel=1e-6)


class TestEvenSparse:
    """Evenly spaced sparse fibers (LCO): far wing from a template."""

    def make(self, faint=None):
        rows = np.arange(2048.)
        ycen = 40.0 + 39.6*np.arange(50)
        knots = psf.SPARSE_WING_KNOTS
        far = 2e-4*psf.SPARSE_FAR_TEMPLATE
        wdn = np.where(knots <= 10, 6e-4*np.exp(-(knots-3.5)/4.), 0) + far
        wup = np.where(knots <= 10, 12e-4*np.exp(-(knots-3.5)/4.), 0) + 1.5*far
        amps = np.full(50, 1000.0)
        if faint is not None:
            amps[faint] = 70.0
        sflux = np.full(2048, 5.)
        for y, a in zip(ycen, amps):
            d = np.abs(rows-y)
            w = np.where(rows < y, np.interp(d, knots, wdn, right=0), np.interp(d, knots, wup, right=0))
            sflux += a*np.where(d < 3.5, np.exp(-0.5*d**2)/2.5066, w)
        return sflux, ycen, wdn, wup

    def test_template_fit_recovers_near_and_far(self):
        sflux, ycen, wdn, wup = self.make()
        w, amp, bg = psf.sparse_wing_fit(sflux, ycen, sides=True, template=psf.SPARSE_FAR_TEMPLATE)
        k = list(psf.SPARSE_WING_KNOTS)
        for d in (5.5, 8.5, 20, 40):
            assert w[0, k.index(d)] == pytest.approx(wdn[k.index(d)], rel=0.05)
            assert w[1, k.index(d)] == pytest.approx(wup[k.index(d)], rel=0.05)
        ws, _, _ = psf.sparse_wing_fit(sflux, ycen, template=psf.SPARSE_FAR_TEMPLATE)
        assert ws.shape == (psf.SPARSE_WING_KNOTS.size,)
        assert ws[k.index(20)] == pytest.approx(0.5*(wdn[k.index(20)]+wup[k.index(20)]), rel=0.1)

    def test_faint_lit_fiber_is_found(self):
        sflux, ycen, _, _ = self.make(faint=20)
        found = psf.sparse_lit_fibers(sflux)
        assert len(found) == 50
        np.testing.assert_allclose(found, ycen, atol=0.05)


def test_halo_subtraction_keeps_bad_pixels_bad():
    """Masked pixels (flux 0, or NaN) are not changed by the halo subtraction, so
    extract() still treats them as bad."""
    fl = np.array([[0.0, 5.0], [np.nan, 7.0]])
    frame = {"flux": fl, "err": np.ones_like(fl), "mask": np.zeros(fl.shape, int), "header": fits.Header()}
    out = psf.halo_subtracted_frame(frame, np.ones_like(fl))
    assert out["flux"][0, 0] == 0 and np.isnan(out["flux"][1, 0])
    np.testing.assert_allclose(out["flux"][:, 1], [4.0, 6.0])
    assert frame["flux"][0, 1] == 5.0 and out["err"] is frame["err"]


class TestHaloBins:
    """Finer halo column bins at low columns, where chip a's halo changes fast."""

    @staticmethod
    def amp(c):
        """Wing amplitude against column: 3x at column 0, settling by ~600."""
        return 3e-4*(1 + 2*np.exp(-np.asarray(c, float)/150.))

    def sparse_image(self):
        """A sparse image: Gaussian cores and a wing exp(-d/8) scaled by amp(column)."""
        rows = np.arange(2048.)
        ycen = np.cumsum(np.r_[40., np.tile([26., 34., 41.], 19)]) + 0.3
        core = np.zeros(2048)
        shape = np.zeros(2048)
        for y in ycen:
            d = np.abs(rows-y)
            core += 1000*np.where(d < 3.5, np.exp(-0.5*d**2)/np.sqrt(2*np.pi), 0)
            shape += 1000*np.where(d < 3.5, 0, np.exp(-d/8.))
        return 5.0 + core[:, None] + shape[:, None]*self.amp(np.arange(2048))[None, :]

    def test_bins_layout(self):
        fine = psf.halo_bins(200)
        assert fine[0] == (10, psf.HALO_FINE_NCBIN)
        starts = [b[0] for b in fine]
        assert np.all(np.diff(starts) > 0)
        # the bins tile the columns without gaps or overlaps
        assert all(a[0] + a[1] == b[0] for a, b in zip(fine[:-1], fine[1:]))
        assert psf.halo_bins(200, fine_ncbin=0) == [(int(c), 200) for c in range(10, 2000, 200)]

    def test_fine_table_follows_a_column_dependent_wing(self):
        sim = self.sparse_image()
        k = list(psf.SPARSE_WING_KNOTS).index(10)
        fine = psf.sparse_halo_table(sim, 200)
        coarse = psf.sparse_halo_table(sim, 200, bins=psf.halo_bins(200, fine_ncbin=0))
        assert len(fine) == len(psf.halo_bins(200)) and len(coarse) == 10
        assert fine["column"][0] == pytest.approx(35.0)
        # the median over a bin's columns is the profile at its center (the
        # wing is monotonic in column), so each bin recovers amp(center)
        for tab in (fine, coarse):
            truth = self.amp(tab["column"])*np.exp(-10/8.)
            np.testing.assert_allclose(tab["wing"][:, k], truth, rtol=0.05)
            np.testing.assert_allclose(tab["wing_below"][:, k], truth, rtol=0.05)
        # at column 35 the coarse table (first center 110, held below it)
        # misses the rise that the fine one follows
        _, wf = psf.halo_wing_at_columns(fine)
        _, wc = psf.halo_wing_at_columns(coarse)
        truth35 = self.amp(35)*np.exp(-10/8.)
        assert wf[35, k] == pytest.approx(truth35, rel=0.05)
        assert wc[35, k] < 0.85*truth35
