"""Joint airglow/FPI native LSF fits, separating intrinsic etalon broadening.

The exported calibration is always the instrumental LSF. Intrinsic FPI FWHM
is a separate nuisance parameter, expressed in km/s at a reference wavelength.
Lorentzian resonance profiles are the default; a Gaussian comparison is offered.
"""
from dataclasses import dataclass
from pathlib import Path
from copy import deepcopy
import json
import math
from functools import lru_cache
import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.special import wofz
from scipy.signal import find_peaks
from scipy.optimize import least_squares
from scipy.special import ndtr
from astropy.io import fits
from astropy.table import Table
from .calibration_lsf import (
    centre_terms,
    LineWindows,
    BAD_BITS,
    centred_h1,
    edge_profile,
    fit_native_polynomial,
    evaluate_held_out,
    project_lines,
    load_calibration_windows,
)
from .pixel_lsf import NativePixelLSF, pixel_line_windows
from .lsf_parameters import GAUSSIAN_WING, check_wing_type, wing_cdf_pdf


def _same_shape_options(model, reference):
    """Give model the centring, fixed wing and wing type of reference; return model."""
    model.centred = bool(getattr(reference, "centred", False))
    model.wing_type = check_wing_type(getattr(reference, "wing_type", GAUSSIAN_WING))
    w = getattr(reference, "fixed_wing", None)
    model.fixed_wing = None if w is None else np.array(w, float)
    return model


class FPIDataUnavailable(ValueError):
    """Insufficient usable etalon pixels; airglow-only fitting may still work."""


CSPEED = 299792.458
_GX, _GW = np.polynomial.legendre.leggauss(12)
_FWHM_SIGMA = np.sqrt(8 * np.log(2))


@lru_cache(maxsize=32)
def _voigt_asymptotic_coefficients(n):
    """Fixed coefficients of the existing 12-term differentiated expansion."""
    coefficients = [1.0]
    for k in range(12):
        coefficients.append(
            coefficients[-1] * ((2 * k + n + 1) * (2 * k + n + 2)) / (4 * (k + 1))
        )
    result = np.asarray(coefficients)
    result.flags.writeable = False
    return result


def broadened_profile(
    lo, hi, center, fields, horder, fwhm, kind="lorentzian", derivatives=False,
    centred=False, wing_type=GAUSSIAN_WING,
):
    """Pixel-integrated instrumental GH profile convolved with an intrinsic line.

    Widths and edges are native pixels. A Lorentzian FWHM describes the local
    Airy-resonance approximation, not a Gaussian sigma. Gaussian convolution
    changes both the core width AND the Hermite amplitudes, and broadens wings.
    Returns value and derivatives with respect to instrument fields, center and
    intrinsic FWHM when requested. Pixel integration is performed exactly once.
    centred sets H1 from H3 and H5 as in
    :func:`~apogee_drp.utils.calibration_lsf.edge_profile`.
    wing_type 2 is a Lorentzian instrumental wing; convolved with the
    Lorentzian etalon it stays a Lorentzian whose half width is the sum of the
    two, integrated exactly over each pixel.
    """
    wing_type = check_wing_type(wing_type)
    fwhm = np.broadcast_to(np.asarray(fwhm, float), np.shape(center))
    if np.any(fwhm < 0):
        raise ValueError("Intrinsic FWHM must be nonnegative")
    if kind not in ("lorentzian", "gaussian"):
        raise ValueError("Unknown intrinsic profile")
    if kind == "gaussian":
        if centred:
            raise ValueError("Gaussian centring is implemented for the Lorentzian etalon only")
        if wing_type != GAUSSIAN_WING:
            raise NotImplementedError("The Gaussian etalon comparison supports only a Gaussian wing")
        s = fwhm / _FWHM_SIGMA
        effective = fields.copy()
        sigma = fields[0]
        wing = fields[-1]
        effective[0] = np.hypot(sigma, s)
        effective[-1] = np.hypot(wing, s)
        for j, m in enumerate(range(3, horder + 1), 1):
            effective[j] *= (sigma / effective[0]) ** m
        if not derivatives:
            return edge_profile(lo, hi, center, effective, horder)
        value, local, dc = edge_profile(lo, hi, center, effective, horder, True)
        physical = local.copy()
        physical[:, :, 0] = local[:, :, 0] * (sigma / effective[0])[:, None]
        df = local[:, :, 0] * (s / effective[0] / _FWHM_SIGMA)[:, None]
        for j, m in enumerate(range(3, horder + 1), 1):
            factor = (sigma / effective[0]) ** m
            physical[:, :, j] = local[:, :, j] * factor[:, None]
            physical[:, :, 0] += (
                local[:, :, j]
                * (effective[j] * m * (1 / sigma - sigma / effective[0] ** 2))[:, None]
            )
            df += (
                local[:, :, j]
                * (-effective[j] * m * s / effective[0] ** 2 / _FWHM_SIGMA)[:, None]
            )
        physical[:, :, -1] = local[:, :, -1] * (wing / effective[-1])[:, None]
        df += local[:, :, -1] * (s / effective[-1] / _FWHM_SIGMA)[:, None]
        return value, physical, dc, df
    # Convolution of Gaussian Hermite derivatives with a Lorentzian gives
    # derivatives of a Voigt profile. Integrate the density over each pixel.
    x = (
        (lo + hi)[:, :, None] / 2
        + (hi - lo)[:, :, None] * _GX / 2
        - center[:, None, None]
    )
    quadrature = (hi - lo)[:, :, None] * _GW / 2
    gamma = fwhm / 2

    def basis(sigma, order):
        z = (x + 1j * gamma[:, None, None]) / (np.sqrt(2) * sigma[:, None, None])
        w = [wofz(z)]
        w.append(-2 * z * w[0] + 2j / np.sqrt(np.pi))
        for n in range(1, order + 1):
            w.append(-2 * z * w[-1] - 2 * n * w[-2])
        # Recurrence cancels large terms in far-wing high derivatives. Use
        # the differentiated asymptotic expansion there instead.
        far = np.abs(z) > 12
        if far.any():
            inverse = 1 / z[far]
            inverse_squared = inverse * inverse
            inverse_power = inverse.copy()
            for n in range(order + 2):
                # Same expansion and cutoff as before, evaluated by Horner's
                # rule. Avoid repeated complex division and integer powers
                # for every term, pixel and optimizer evaluation.
                series = np.polynomial.polynomial.polyval(
                    inverse_squared, _voigt_asymptotic_coefficients(n)
                )
                w[n][far] = (
                    1j
                    / np.sqrt(np.pi)
                    * (-1) ** n
                    * math.factorial(n)
                    * inverse_power
                    * series
                )
                inverse_power *= inverse
        values = []
        ds = []
        dc = []
        dg = []
        for n in range(order + 1):
            constant = (-1) ** n / np.sqrt(2 * np.pi * 2**n * math.factorial(n))
            values.append(
                np.sum(
                    quadrature * (constant / sigma[:, None, None]) * w[n].real, axis=-1
                )
            )
            if derivatives:
                scale = constant / sigma[:, None, None] ** 2
                ds.append(
                    np.sum(quadrature * scale * (-w[n] - z * w[n + 1]).real, axis=-1)
                )
                dc.append(
                    np.sum(quadrature * (-scale / np.sqrt(2)) * w[n + 1].real, axis=-1)
                )
                dg.append(
                    np.sum(
                        quadrature * (scale / (2 * np.sqrt(2))) * (1j * w[n + 1]).real,
                        axis=-1,
                    )
                )
        return np.array(values), np.array(ds), np.array(dc), np.array(dg)

    b, bs, bc, bg = basis(fields[0], horder)
    if wing_type == GAUSSIAN_WING:
        w, ws, wc, wg = basis(fields[-1], 0)
    else:
        # Lorentzian (*) Lorentzian = Lorentzian with summed half widths.
        total = fields[-1] + gamma
        zl = (lo - center[:, None]) / total[:, None]
        zr = (hi - center[:, None]) / total[:, None]
        cl, pl = wing_cdf_pdf(zl, wing_type)
        cr, pr = wing_cdf_pdf(zr, wing_type)
        dwidth = (zl * pl - zr * pr) / total[:, None]
        w = [cr - cl]
        ws = [dwidth]
        wc = [(pl - pr) / total[:, None]]
        wg = [0.5 * dwidth]  # d/d fwhm, since gamma = fwhm / 2
    core = b[0].copy()
    core_s = bs[0].copy() if derivatives else None
    if derivatives:
        core_c = bc[0].copy()
        core_g = bg[0].copy()
    for j, m in enumerate(range(3, horder + 1), 1):
        core += fields[j, :, None] * b[m]
        if derivatives:
            core_s += fields[j, :, None] * bs[m]
            core_c += fields[j, :, None] * bc[m]
            core_g += fields[j, :, None] * bg[m]
    if centred:
        h1 = centred_h1(fields, horder)[:, None]
        core += h1 * b[1]
        if derivatives:
            core_s += h1 * bs[1]
            core_c += h1 * bc[1]
            core_g += h1 * bg[1]
    fraction = fields[-2, :, None]
    value = (1 - fraction) * core + fraction * w[0]
    if not derivatives:
        return value
    hermite = [(1 - fraction) * b[m] for m in range(3, horder + 1)]
    if centred:
        for m, c in centre_terms(horder):
            hermite[m - 3] = hermite[m - 3] + (1 - fraction) * c * b[1]
    local = [(1 - fraction) * core_s] + hermite + [w[0] - core, fraction * ws[0]]
    return (
        value,
        np.stack(local, axis=-1),
        (1 - fraction) * core_c + fraction * wc[0],
        (1 - fraction) * core_g + fraction * wg[0],
    )


@dataclass
class JointLines(LineWindows):
    """Measured windows with source tags and fixed local dispersion conversion.

    component_offsets/ratios include cataloged OH doublets or neighboring FPI
    peaks. Neighbor relative amplitudes and positions are initialized from the
    data and held fixed; the central amplitude, center and background stay free.
    FPI core windows are disjoint; joint sky windows are deduplicated too.
    """

    source: np.ndarray
    intrinsic_scale: np.ndarray
    component_offsets: np.ndarray
    component_ratios: np.ndarray

    def select(self, mask):
        names = list(LineWindows.__dataclass_fields__) + [
            "source",
            "intrinsic_scale",
            "component_offsets",
            "component_ratios",
        ]
        return JointLines(
            **{
                name: (
                    self.provenance
                    if name == "provenance"
                    else getattr(self, name)[mask]
                )
                for name in names
            }
        )


class JointProfile(NativePixelLSF):
    """Internal fit evaluator; export its instrumental coefficients only."""

    def __init__(self, *args, kind="lorentzian", **kwargs):
        super().__init__(*args, **kwargs)
        self.kind = kind
        self.extra = np.array([1.3])

    def profile(self, lines, shift, derivatives=False):
        n = len(lines.centers)
        ncoef = self.coefficients.size
        value = np.zeros_like(lines.flux)
        if derivatives:
            shared = np.zeros((*value.shape, ncoef + 1))
            dc = np.zeros_like(value)
        degree = self.coefficients.shape[1] - 1
        for component in range(lines.component_offsets.shape[1]):
            use = lines.component_ratios[:, component] != 0
            if not use.any():
                continue
            center = (
                lines.centers[use]
                + shift[use]
                + lines.component_offsets[use, component]
            )
            field = self.fields(center)
            ratio = lines.component_ratios[use, component, None]
            fwhm = self.extra[0] * lines.intrinsic_scale[use]
            args = (lines.lo[use], lines.hi[use], center, field, self.horder)
            if not derivatives:
                v = broadened_profile(*args, fwhm, self.kind, centred=self.centred,
                                      wing_type=self.wing_type)
                value[use] += ratio * v
                continue
            v, local, center_derivative, dwidth = broadened_profile(
                *args, fwhm, self.kind, True, self.centred, self.wing_type
            )
            value[use] += ratio * v
            design = cheb.chebvander((center - self.origin) / self.scale, degree)
            shared[use, :, :ncoef] += ratio[:, :, None] * np.einsum(
                "ijk,il->ijkl", local, design
            ).reshape(len(center), value.shape[1], ncoef)
            shared[use, :, -1] += ratio * dwidth * lines.intrinsic_scale[use, None]
            field_derivative = (
                cheb.chebval(
                    (center - self.origin) / self.scale,
                    cheb.chebder(self.coefficients.T),
                )
                / self.scale
            )
            dc[use] += ratio * (
                center_derivative
                + np.sum(local * field_derivative.T[:, None, :], axis=-1)
            )
        return (value, shared, dc) if derivatives else value


def default_fpi_catalog(observatory):
    """Locate the existing APO/LCO DRP fiducial wavelengths, never their widths."""
    import os

    key = str(observatory).lower()
    if key in ("apo", "apo25m", "apogee-n", "n"):
        tag = "n"
    elif key in ("lco", "lco25m", "apogee-s", "s"):
        tag = "s"
    else:
        raise ValueError("Specify APO or LCO for the FPI catalog")
    roots = [Path(__file__).resolve().parents[3]]
    if os.environ.get("APOGEE_DRP_DIR"):
        roots.insert(0, Path(os.environ["APOGEE_DRP_DIR"]))
    for root in roots:
        p = root / "data/arclines" / f"fpi_peaks-{tag}.fits"
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Cannot locate fpi_peaks-{tag}.fits; supply fpi_catalog explicitly"
    )


def load_fpi_windows(
    files,
    *,
    fiber,
    chip_offsets,
    catalog,
    halfwidth=16,
    min_snr=30.0,
    max_lines_per_chip=32,
    match_radius=3.0,
    reference_wavelength=16000.0,
    width_law="constant_frequency",
    peak_table=None,
    use_catalog_positions=False,
):
    """Detect FPI peaks from data or saved seeds and retain disjoint core windows.

    Uses the same binned-Gaussian initialization as DRP fpi.fitlines, implemented
    locally to avoid importing its full reduction/database dependencies. All
    accepted centers are then refitted with the joint GH/intrinsic model.
    Catalog SIGMA values are observed widths and are deliberately not used.
    Without a saved peak table, detection is data-driven by default; optional
    use_catalog_positions restricts the search to fiducial wavelength positions.
    Initial neighboring peak flux ratios model their tails; those ratios/relative
    centers are fixed, while each window has a free amplitude/center/background.
    Core-only FPI windows avoid using FPI tails as standalone LSF-wing measures.
    Airglow windows retain their full width and constrain those wings.
    """
    if not np.isfinite(reference_wavelength) or reference_wavelength <= 0:
        raise ValueError("Positive reference wavelength required")
    if len(files) != 3 or width_law not in ("constant_frequency", "constant_velocity"):
        raise ValueError("Supply three FPI ap1D files and a supported width law")
    if (
        not 1 <= int(fiber) <= 300
        or halfwidth < 8
        or int(halfwidth) != halfwidth
        or min_snr <= 0
        or match_radius <= 0
    ):
        raise ValueError(
            "Require a valid fiber, integer halfwidth >=8 and positive selection thresholds"
        )
    if max_lines_per_chip is not None and (
        int(max_lines_per_chip) != max_lines_per_chip or max_lines_per_chip < 4
    ):
        raise ValueError("Use at least four FPI lines per chip")
    table = Table.read(catalog) if isinstance(catalog, (str, Path)) else Table(catalog)
    names = {n.upper(): n for n in table.colnames}
    if not {"WAVE", "CHIP"} <= names.keys():
        raise ValueError("FPI catalog requires WAVE and CHIP")
    from .apstar_lsf import wave_to_pixel

    measurements = None
    if peak_table is None:
        first = Path(files[0])
        prefix = first.name.split("1D")[0]
        exposure = first.name.split("-")[-1].split(".")[0]
        inferred = first.parent / (prefix + "FPILines-" + exposure + ".fits")
        if inferred.is_file():
            peak_table = inferred
    if peak_table is not None:
        measurements = (
            Table.read(peak_table)
            if isinstance(peak_table, (str, Path))
            else Table(peak_table)
        )
        measurements.rename_columns(
            measurements.colnames, [n.lower() for n in measurements.colnames]
        )
        if not {"row", "chip", "success", "pars"} <= set(measurements.colnames):
            raise ValueError("FPI peak table requires row/chip/success/pars")
    records = []
    selection = []
    npix = None
    for chip, path in enumerate(files):
        with fits.open(path) as h:
            flux = np.asarray(h[1].data[300 - fiber], float)
            error = np.asarray(h[2].data[300 - fiber], float)
            mask = np.asarray(h[3].data[300 - fiber], np.uint32)
            wave = (
                np.asarray(h[4].data[300 - fiber], float)
                if len(h) > 4 and h[4].data is not None
                else None
            )
        if npix is None:
            npix = len(flux)
        chip_names = np.char.lower(np.asarray(table[names["CHIP"]]).astype(str))
        rows = table[(chip_names == "abc"[chip]) | (chip_names == str(chip))]
        if len(rows) == 0:
            raise FPIDataUnavailable(f"No FPI fiducials for chip {'abc'[chip]}")
        proxy = wave is None
        if proxy:
            if "X" not in names:
                raise ValueError(
                    "FPI files without wavelengths require catalog X and WAVE"
                )
            if len(rows) < 2:
                raise FPIDataUnavailable(
                    "At least two fiducials are needed for a dispersion proxy"
                )
            xx = np.asarray(rows[names["X"]], float)
            ww = np.asarray(rows[names["WAVE"]], float)
            order = np.argsort(xx)
            wave = np.interp(np.arange(npix), xx[order], ww[order])
            # Extrapolate end slopes, avoiding artificial zero dispersion.
            left = np.arange(npix) < xx[order][0]
            right = np.arange(npix) > xx[order][-1]
            wave[left] = ww[order][0] + (np.arange(npix)[left] - xx[order][0]) * (
                ww[order][1] - ww[order][0]
            ) / (xx[order][1] - xx[order][0])
            wave[right] = ww[order][-1] + (np.arange(npix)[right] - xx[order][-1]) * (
                ww[order][-1] - ww[order][-2]
            ) / (xx[order][-1] - xx[order][-2])
        if (
            len(flux) != npix
            or not np.isfinite(wave).all()
            or np.any(wave <= 0)
            or not (np.all(np.diff(wave) > 0) or np.all(np.diff(wave) < 0))
        ):
            raise ValueError(
                "FPI chips require compatible native arrays and valid monotonic wavelengths"
            )
        good = (
            np.isfinite(flux)
            & np.isfinite(error)
            & (error > 0)
            & (error < 1e5)
            & ((mask & BAD_BITS) == 0)
        )
        safe = np.where(good, flux, -np.inf)
        peaks, _ = find_peaks(safe, distance=3)
        chip_names = np.char.lower(np.asarray(table[names["CHIP"]]).astype(str))
        rows = table[(chip_names == "abc"[chip]) | (chip_names == str(chip))]
        wavelengths = np.asarray(rows[names["WAVE"]], float)
        predictions = wave_to_pixel(wavelengths, wave)
        if measurements is not None:
            use = (
                (np.asarray(measurements["row"]) == 300 - fiber)
                & (
                    np.char.lower(np.asarray(measurements["chip"]).astype(str))
                    == "abc"[chip]
                )
                & np.asarray(measurements["success"], bool)
            )
            pars = np.asarray(measurements["pars"][use], float)
            predictions = pars[:, 1]
            predictions = predictions[np.isfinite(predictions)]
            wavelengths = np.interp(predictions, np.arange(npix), wave)
            ids = np.arange(len(predictions))
        elif not use_catalog_positions:
            predictions = peaks.astype(float)
            wavelengths = np.interp(predictions, np.arange(npix), wave)
            ids = np.arange(len(predictions))
        else:
            ids = (
                np.asarray(rows[names["ID"]], int)
                if "ID" in names
                else np.arange(len(predictions))
            )
        candidates = []
        used = set()
        for index, (ww, predicted) in enumerate(zip(wavelengths, predictions)):
            if (
                not np.isfinite(predicted)
                or predicted < halfwidth + 2
                or predicted > npix - halfwidth - 3
            ):
                continue
            near = peaks[np.abs(peaks - predicted) <= match_radius]
            if not len(near):
                continue
            p = int(near[np.argmin(abs(near - predicted))])
            if p in used:
                continue
            pixels = np.arange(p - 4, p + 5)
            valid = good[pixels]
            if valid.sum() < 7 or not good[p - 1 : p + 2].all():
                continue
            background = float(np.median(flux[np.r_[p - 6 : p - 3, p + 4 : p + 7]]))
            height = flux[p] - background
            if height / max(float(np.median(error[pixels][valid])), 1.0) < min_snr:
                continue

            def predict(theta):
                area, center, sigma, bg = theta
                return (
                    area
                    * (
                        ndtr((pixels + 0.5 - center) / sigma)
                        - ndtr((pixels - 0.5 - center) / sigma)
                    )
                    + bg
                )

            seed = least_squares(
                lambda theta: (predict(theta)[valid] - flux[pixels][valid])
                / error[pixels][valid],
                [height * np.sqrt(2 * np.pi) * 1.1, float(p), 1.1, background],
                bounds=([0, p - 1.5, 0.3, -np.inf], [np.inf, p + 1.5, 4.0, np.inf]),
                max_nfev=100,
            )
            if not seed.success:
                continue
            area, center, sigma, bg = seed.x
            if sigma < 0.45 or sigma > 3.5:
                continue  # reject narrow artifacts and gross blends in native APOGEE pixels
            candidates.append(
                dict(
                    center=float(center),
                    area=float(area),
                    wave=float(ww),
                    id=int(ids[index]),
                )
            )
            used.add(p)
        candidates.sort(key=lambda x: x["center"])
        selected = np.arange(len(candidates))
        if max_lines_per_chip is not None and len(selected) > max_lines_per_chip:
            selected = np.unique(
                np.linspace(0, len(selected) - 1, max_lines_per_chip)
                .round()
                .astype(int)
            )
        count = 0
        for selected_index in selected:
            item = candidates[selected_index]
            center = item["center"]
            pixel = int(round(center)) + np.arange(-halfwidth, halfwidth + 1)
            distances = np.array([abs(c["center"] - center) for c in candidates])
            distances[selected_index] = np.inf
            neighbor_distance = float(distances.min()) if len(candidates) > 1 else 20.0
            core_radius = min(6.0, neighbor_distance / 2 - 0.6)
            if core_radius < 3.0:
                continue
            valid = good[pixel] & (np.abs(pixel - center) <= core_radius)
            if valid.sum() < 7:
                continue
            dv = CSPEED * abs(
                float(np.interp(center, np.arange(npix), np.gradient(np.log(wave))))
            )
            scale = (
                item["wave"] / reference_wavelength
                if width_law == "constant_frequency"
                else 1.0
            ) / dv
            offsets = np.zeros(5)
            ratios = np.zeros(5)
            ratios[0] = 1
            neighbors = np.argsort(distances)[:4]
            for j, index in enumerate(neighbors, 1):
                if np.isfinite(distances[index]):
                    offsets[j] = candidates[index]["center"] - center
                    ratios[j] = candidates[index]["area"] / item["area"]
            global_center = center + chip_offsets[chip]
            records.append(
                dict(
                    lo=pixel + chip_offsets[chip] - 0.5,
                    hi=pixel + chip_offsets[chip] + 0.5,
                    flux=np.where(good[pixel], flux[pixel], 0.0),
                    error=np.where(good[pixel], error[pixel], 1.0),
                    valid=valid,
                    centers=global_center,
                    separation=0.0,
                    chip=chip,
                    ids=item["id"],
                    train=count % 4 != 2,
                    x=pixel - center,
                    source=1,
                    intrinsic_scale=scale,
                    component_offsets=offsets,
                    component_ratios=ratios,
                )
            )
            count += 1
        selection.append(
            dict(
                path=str(path),
                chip=chip,
                detected_peaks=len(peaks),
                matched_peaks=len(candidates),
                selected_lines=count,
                wavelength_source="catalog median pixel proxy"
                if proxy
                else "extracted wavelength solution",
                peak_table=None if peak_table is None else str(peak_table),
            )
        )
    if any(x["selected_lines"] < 4 for x in selection):
        raise FPIDataUnavailable("Too few usable FPI peaks: " + str(selection))
    names = [n for n in JointLines.__dataclass_fields__ if n != "provenance"]
    result = JointLines(
        **{n: np.asarray([r[n] for r in records]) for n in names},
        provenance=dict(
            fiber=fiber,
            fpi_files=selection,
            catalog=str(catalog)
            if isinstance(catalog, (str, Path))
            else "supplied table",
            width_law=width_law,
            reference_wavelength=reference_wavelength,
            peak_initialization="saved Gaussian centers"
            if measurements is not None
            else (
                "fiducial positions" if use_catalog_positions else "data-driven peaks"
            ),
            neighbor_model="fixed Gaussian-seed area ratios and separations, four neighboring peaks",
            fpi_core_radius_max=6.0,
        ),
    )
    return result, npix


def _unique_sky_pixels(lines):
    """Assign overlapping sky samples once, prioritizing held-out windows."""
    owners = {}
    midpoint = (lines.lo + lines.hi) / 2
    for i in range(len(lines.centers)):
        for j in np.flatnonzero(lines.valid[i]):
            key = (int(lines.chip[i]), round(float(midpoint[i, j]), 7))
            priority = (int(lines.train[i]), abs(midpoint[i, j] - lines.centers[i]), i)
            if key not in owners or priority < owners[key]:
                owners[key] = priority
    valid = lines.valid.copy()
    for i in range(len(lines.centers)):
        for j in np.flatnonzero(valid[i]):
            key = (int(lines.chip[i]), round(float(midpoint[i, j]), 7))
            valid[i, j] = owners[key][-1] == i
    result = deepcopy(lines)
    result.valid = valid
    return result.select(np.sum(valid, axis=1) >= 7)


def _check_instrument_fields(
    physical, wing_fraction_tolerance=0.005, width_order_tolerance=0.01,
    fixed_wing=False,
):
    """Check sampled fields, permitting small soft-penalty fraction excursions.

    The tolerance is an absolute wing mixture fraction (0.005 = 0.5 percentage
    points), not a relative error. width_order_tolerance (pixels) likewise
    permits the wing width to fall slightly below the core width; at that
    point the wing is a copy of the core, so the profile is unaffected.
    Width positivity remains strict. With fixed_wing the wing is a measured
    per-chip constant, which may be narrower than the core; only its order is
    then not checked (callers pass it for a Lorentzian wing too, whose half
    width may be narrower than the core sigma).
    Returns an auditable warning for excursions outside [0, 0.4]; does not clip
    polynomial coefficients or change the fitted profiles.
    """
    if (
        not np.isfinite(wing_fraction_tolerance)
        or not 0 <= wing_fraction_tolerance <= 0.01
    ):
        raise ValueError("wing_fraction_tolerance must be between 0 and 0.01")
    fraction = physical[-2]
    problems = []
    if not np.isfinite(physical).all():
        problems.append("non-finite field")
    else:
        if np.any(physical[0] <= 0):
            problems.append(f"core width min {np.min(physical[0]):.4g} px <= 0")
        order = np.min(physical[-1] - physical[0])
        if order < -width_order_tolerance and not fixed_wing:
            problems.append(f"wing-core width min {order:.4g} px")
        if np.min(fraction) < -wing_fraction_tolerance:
            problems.append(f"wing fraction min {np.min(fraction):.4g}")
        if np.max(fraction) > 0.4 + wing_fraction_tolerance:
            problems.append(f"wing fraction max {np.max(fraction):.4g}")
    if problems:
        raise RuntimeError(
            "Joint LSF is outside physical field limits on the detector ("
            + "; ".join(problems)
            + ")"
        )
    return dict(
        wing_fraction_tolerance=float(wing_fraction_tolerance),
        wing_fraction_min=float(np.min(fraction)),
        wing_fraction_max=float(np.max(fraction)),
        width_order_min=float(np.min(physical[-1] - physical[0])),
        near_boundary=bool(
            np.any(fraction < 0)
            or np.any(fraction > 0.4)
            or (not fixed_wing and np.any(physical[-1] < physical[0] - 1e-4))
        ),
        profiles_clipped=False,
    )


def _native_chip_offsets(files, fiber):
    """Chip offsets and pixel count from an ap1D triplet's wavelength coefficients."""
    offsets = []
    npix = None
    for path in files:
        with fits.open(path) as h:
            n = h[1].data.shape[1]
            if npix is not None and n != npix:
                raise ValueError("Native chips must have equal pixel counts")
            npix = n
            if len(h) < 6 or h[5].data is None:
                raise ValueError(
                    "FPI-only fit without sky needs ap1D wavelength coefficients for chip offsets"
                )
            co = np.asarray(h[5].data)
            if co.shape == (14, 300):
                offsets.append(float(co[0, 300 - int(fiber)]))
            elif co.shape == (300, 14):
                offsets.append(float(co[300 - int(fiber), 0]))
            else:
                raise ValueError("Expected 14 wavelength coefficients per fiber")
    offsets = np.asarray(offsets, float)
    if offsets.shape != (3,) or not np.isfinite(offsets).all():
        raise ValueError("Require three finite native chip offsets")
    return offsets, npix


def _header_observatory(path):
    """APO or LCO from an ap1D primary header."""
    with fits.open(path) as h:
        site = " ".join(
            str(h[0].header.get(k, "")) for k in ["OBSERVAT", "TELESCOP", "INSTRUME"]
        ).lower()
    if any(k in site for k in ["lco", "du pont", "dupont", "apogee-s"]):
        return "lco"
    if any(k in site for k in ["apo", "sdss 2-5", "sdss 2.5"]):
        return "apo"
    raise ValueError("Cannot identify observatory; supply observatory or fpi_catalog")


def scaled_width_lsf(reference, scale_coefficients, scale_wing=True, kind=None):
    """The reference LSF with its width field(s) multiplied by a Chebyshev scale s(X).

    s(X) uses the reference's own polynomial coordinate (X - origin) / scale.
    The product is exact (Chebyshev multiplication), so the result is an
    ordinary NativePixelLSF of higher degree, or a JointProfile if kind is given.
    Hermite terms and the wing fraction are unchanged; the wing width is scaled
    too unless scale_wing is False.
    """
    c = np.asarray(scale_coefficients, float)
    rows = [0, -1] if scale_wing else [0]
    nfield, ncoef = reference.coefficients.shape
    coefficients = np.zeros((nfield, ncoef + len(c) - 1))
    coefficients[:, :ncoef] = reference.coefficients
    for row in rows:
        product = cheb.chebmul(reference.coefficients[row], c)
        coefficients[row] = 0.0
        coefficients[row, : len(product)] = product
    args = (
        coefficients,
        reference.origin,
        reference.scale,
        reference.horder,
        {},
    )
    if getattr(reference, "fixed_wing", None) is not None:
        coefficients[-1] = reference.coefficients[-1]  # the fixed wing is not scaled
    if kind is None:
        model = NativePixelLSF(*args, np.asarray(reference.chip_offsets, float), reference.npix)
    else:
        model = JointProfile(
            *args, chip_offsets=np.asarray(reference.chip_offsets, float), npix=reference.npix, kind=kind
        )
    return _same_shape_options(model, reference)


class ChipScaledLSF(NativePixelLSF):
    """A reference LSF whose widths are scaled by a separate polynomial per chip.

    Chip k uses scaled_width_lsf(reference, chip_coefficients[k]), so each chip
    is an ordinary NativePixelLSF and exports exactly to the standard per-chip
    APOGEE Gauss-Hermite parameters (parameters(chip)). The width may be
    discontinuous between chips, which a single smooth s(X) cannot represent.

    It is a NativePixelLSF whose own coefficients, origin, scale, chip offsets
    and npix are the reference's, so code that stores or checks those works
    unchanged; every evaluation (fields, profile, parameters, native_profiles,
    visit_response) uses the per-chip models.
    """

    def __init__(self, reference, chip_coefficients, scale_wing=True, kind=None, extra=None):
        self.reference = reference
        self.chip_coefficients = np.asarray(chip_coefficients, float)
        if self.chip_coefficients.ndim != 2 or len(self.chip_coefficients) != 3:
            raise ValueError("chip_coefficients must have shape (3, ncoef)")
        self.scale_wing = bool(scale_wing)
        self.kind = kind
        self.chips = [self._chip_model(k, c) for k, c in enumerate(self.chip_coefficients)]
        if extra is not None:
            for m in self.chips:
                m.extra = np.asarray(extra, float)
        self.coefficients = np.array(reference.coefficients, float, copy=True)
        self.origin, self.scale = reference.origin, reference.scale
        self.horder, self.npix = reference.horder, reference.npix
        self.chip_offsets = np.asarray(reference.chip_offsets, float)
        self.diagnostics = {}
        _same_shape_options(self, reference)

    update_kind = "scale"

    def _chip_model(self, chip, c):
        return scaled_width_lsf(self.reference, c, self.scale_wing, kind=self.kind)

    def chip_of(self, x):
        """Chip index (0..2) of native coordinate X: the nearest chip center."""
        centers = self.chip_offsets + (self.npix - 1) / 2
        return np.argmin(np.abs(np.asarray(x, float)[..., None] - centers), axis=-1)

    def fields(self, centers):
        centers = np.asarray(centers, float)
        k = self.chip_of(centers)
        out = None
        for chip in range(3):
            use = k == chip
            if not use.any():
                continue
            f = self.chips[chip].fields(centers[use])
            if out is None:
                out = np.zeros(f.shape[:-1] + centers.shape)
            out[..., use] = f
        return out

    def profile(self, lines, shift, derivatives=False):
        if derivatives:
            raise NotImplementedError("ChipScaledLSF is an evaluator without coefficient derivatives")
        value = np.zeros_like(lines.flux)
        for chip in range(3):
            use = lines.chip == chip
            if use.any():
                value[use] = self.chips[chip].profile(lines.select(use), np.asarray(shift)[use])
        return value

    def parameters(self, chip, pixel_scale=1.0, binsize=1.0):
        return self.chips[chip].parameters(chip, pixel_scale=pixel_scale, binsize=binsize)

    def native_profiles(self, centers, offsets, chip):
        return self.chips[chip].native_profiles(centers, offsets, chip)

    def visit_response(self, visit, star_wave, center, output_pixels, chip):
        return self.chips[chip].visit_response(visit, star_wave, center, output_pixels, chip)

    def save(self, filename, overwrite=False):
        """Save the reference fields plus the per-chip scale (no pickle)."""
        with open(filename, "wb" if overwrite else "xb") as stream:
            np.savez(
                stream,
                format_version=3,
                coordinate="native_pixel_chip_" + self.update_kind,
                coefficients=self.reference.coefficients,
                chip_update_coefficients=self.chip_coefficients,
                scale_wing=self.scale_wing,
                origin=self.origin,
                scale=self.scale,
                horder=self.horder,
                chip_offsets=self.chip_offsets,
                npix=self.npix,
                diagnostics=np.array(json.dumps(self.diagnostics)),
                centred=bool(self.centred),
                fixed_wing=np.zeros((0, 2)) if self.fixed_wing is None
                else np.asarray(self.fixed_wing, float),
                wing_type=int(self.wing_type),
            )

    @classmethod
    def read(cls, filename):
        """Load a per-chip update saved by save (either ChipScaledLSF or ChipAdjustedLSF)."""
        with np.load(filename, allow_pickle=False) as data:
            coordinate = str(data["coordinate"])
            kinds = {"native_pixel_chip_scale": ChipScaledLSF, "native_pixel_chip_additive": ChipAdjustedLSF}
            if int(data["format_version"]) != 3 or coordinate not in kinds:
                raise ValueError(f"Not a per-chip LSF update file: {filename}")
            reference = NativePixelLSF(
                data["coefficients"].copy(),
                float(data["origin"]),
                float(data["scale"]),
                int(data["horder"]),
                {},
                data["chip_offsets"].copy(),
                int(data["npix"]),
                bool(data["centred"]) if "centred" in data else False,
                data["fixed_wing"].copy()
                if "fixed_wing" in data and data["fixed_wing"].size
                else None,
                check_wing_type(int(data["wing_type"])) if "wing_type" in data
                else GAUSSIAN_WING,
            )
            out = kinds[coordinate](
                reference, data["chip_update_coefficients"].copy(), bool(data["scale_wing"])
            )
            out.diagnostics = json.loads(str(data["diagnostics"]))
        return out


def adjusted_width_lsf(reference, chip, coefficients, wing_follow=True, kind=None):
    """The reference LSF with an additive correction to sigma on one chip.

    sigma(X) becomes sigma_ref(X) + a + b * (u - u_k), with u = (X - origin) / scale
    the reference's polynomial coordinate and u_k the chip center, so sigma keeps
    its polynomial degree (and the exported Porder). coefficients is [a] or
    [a, b], in native pixels. If wing_follow, the wing sigma is multiplied by
    the core's fractional change at the chip center, 1 + a / sigma_ref(center),
    a constant that also keeps its degree. Hermite terms and wing fraction are
    unchanged. Returns a NativePixelLSF, or a JointProfile if kind is given.
    """
    c = np.asarray(coefficients, float)
    a = float(c[0])
    b = float(c[1]) if len(c) > 1 else 0.0
    uk = (reference.chip_offsets[chip] + (reference.npix - 1) / 2 - reference.origin) / reference.scale
    sigma_center = float(cheb.chebval(uk, reference.coefficients[0]))
    coefficients = np.array(reference.coefficients, float, copy=True)
    if coefficients.shape[1] < 2:
        coefficients = np.pad(coefficients, ((0, 0), (0, 1)))
    coefficients[0, 0] += a - b * uk
    coefficients[0, 1] += b
    if wing_follow and getattr(reference, "fixed_wing", None) is None:
        # A fixed (measured) wing stays as it is: only the core width changes.
        coefficients[-1] *= 1 + a / sigma_center
    args = (coefficients, reference.origin, reference.scale, reference.horder, {})
    if kind is None:
        model = NativePixelLSF(*args, np.asarray(reference.chip_offsets, float), reference.npix)
    else:
        model = JointProfile(
            *args, chip_offsets=np.asarray(reference.chip_offsets, float), npix=reference.npix, kind=kind
        )
    return _same_shape_options(model, reference)


class ChipAdjustedLSF(ChipScaledLSF):
    """A reference LSF with an additive sigma correction a_k + b_k (u - u_k) per chip.

    See adjusted_width_lsf. Unlike a multiplicative s(X), this keeps the
    polynomial degree of every field, so the exported Porder is unchanged.
    chip_coefficients[k] is [a_k] or [a_k, b_k] in native pixels.
    """

    update_kind = "additive"

    def _chip_model(self, chip, c):
        return adjusted_width_lsf(self.reference, chip, c, self.scale_wing, kind=self.kind)


def fit_width_scale(
    reference,
    lines,
    *,
    scale_degree=0,
    scale_mode="chip_additive",
    scale_wing=True,
    intrinsic_profile=None,
    intrinsic_fwhm_kms=0.0,
    max_nfev=60,
    wing_fraction_tolerance=0.005,
):
    """Fit a width update of a reference LSF to lines, keeping its shape.

    By default (scale_mode="chip_additive", scale_degree=0) each chip's sigma
    gets an additive constant a_k and its wing sigma the matching fractional
    change; see scale_mode below for the other forms. Hermite terms and wing
    fraction are kept. Each
    training line (lines.train) gets a free center (within 1.5 px), amplitude
    and linear background. lines may be plain LineWindows (airglow or arc lamp
    lines, with known doublet separations and no intrinsic width) or
    JointLines with intrinsic_profile/intrinsic_fwhm_kms (FPI peaks).

    scale_mode selects the form of the update:
      "global"        s(X) multiplies sigma (and wing sigma); one Chebyshev of
                      scale_degree (0..4) across all chips. Raises the fields'
                      polynomial degree by scale_degree.
      "chip"          a separate multiplicative s_k(X) per chip (degree 0..2),
                      returned as a ChipScaledLSF.
      "chip_additive" sigma + a_k + b_k (u - u_k) per chip (scale_degree 0 for
                      a_k only, 1 for a_k and b_k), wing sigma following the
                      core's fractional change; keeps every field's degree, so
                      the exported Porder is unchanged. Returns a ChipAdjustedLSF.

    Returns (updated LSF, info dict, evaluator for these lines).
    info['chip_scales'] is updated sigma / reference sigma at each chip center.
    """
    if isinstance(reference, ChipScaledLSF):
        raise TypeError("The reference must be a plain NativePixelLSF, not an updated LSF")
    if scale_mode not in ("global", "chip", "chip_additive"):
        raise ValueError("scale_mode must be 'global', 'chip' or 'chip_additive'")
    per_chip = scale_mode != "global"
    additive = scale_mode == "chip_additive"
    maxdeg = {"global": 4, "chip": 2, "chip_additive": 1}[scale_mode]
    if not 0 <= int(scale_degree) <= maxdeg:
        raise ValueError(f"scale_degree must be 0..{maxdeg} for scale_mode={scale_mode!r}")
    chip_class = ChipAdjustedLSF if additive else ChipScaledLSF
    if isinstance(lines, JointLines) != (intrinsic_profile is not None):
        raise TypeError(
            "JointLines (FPI) need an intrinsic profile; plain LineWindows take none"
        )
    train = lines.select(lines.train)
    if len(np.unique(train.chip)) < 3:
        raise ValueError("A width scale fit needs training lines on all three chips")
    offsets = np.asarray(reference.chip_offsets, float)
    npix = reference.npix
    nscale = int(scale_degree) + 1
    ngroup = 3 if per_chip else 1
    ntot = ngroup * nscale
    nline = len(train.centers)
    if nline < ntot + 2:
        raise ValueError("Too few training lines for the width scale")
    if per_chip and min(np.sum(train.chip == k) for k in range(3)) < nscale + 1:
        raise ValueError("Too few training lines on a chip for a per-chip width scale")
    extra = None if intrinsic_profile is None else np.array([float(intrinsic_fwhm_kms)])

    def model(c):
        if per_chip:
            return chip_class(
                reference, np.reshape(c, (3, nscale)), scale_wing, kind=intrinsic_profile, extra=extra
            )
        if intrinsic_profile is None:
            return scaled_width_lsf(reference, c, scale_wing)
        m = scaled_width_lsf(reference, c, scale_wing, kind=intrinsic_profile)
        m.extra = extra
        return m

    def residual(p):
        prof = model(p[:ntot]).profile(train, p[ntot:])
        return project_lines(prof, train)[0].ravel()

    nwin = train.flux.shape[1]
    sparsity = np.zeros((nline * nwin, ntot + nline), bool)
    for i in range(nline):
        g = int(train.chip[i]) if per_chip else 0
        sparsity[i * nwin : (i + 1) * nwin, g * nscale : (g + 1) * nscale] = True
        sparsity[i * nwin : (i + 1) * nwin, ntot + i] = True
    p0 = np.zeros(ntot + nline)
    lower = np.r_[np.full(ntot, -np.inf), np.full(nline, -1.5)]
    upper = np.r_[np.full(ntot, np.inf), np.full(nline, 1.5)]
    centers = offsets + (npix - 1) / 2
    sigma_centers = cheb.chebval((centers - reference.origin) / reference.scale, reference.coefficients[0])
    for g in range(ngroup):
        if additive:
            # a_k in native pixels: allow up to +-30% of sigma at the chip center.
            lower[g * nscale], upper[g * nscale] = -0.3 * sigma_centers[g], 0.3 * sigma_centers[g]
        else:
            p0[g * nscale] = 1.0
            lower[g * nscale], upper[g * nscale] = 0.5, 2.0
    result = least_squares(
        residual,
        p0,
        jac_sparsity=sparsity,
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=max_nfev,
    )
    if result.status <= 0:
        raise RuntimeError(f"Width scale fit did not converge: {result.message}")
    c = result.x[:ntot]
    if per_chip:
        cc = c.reshape(3, nscale)
        updated = chip_class(reference, cc, scale_wing)
        coverage = np.concatenate([np.linspace(o, o + npix - 1, 128) for o in offsets])
        # Effective scale: updated sigma over reference sigma (exact for both chip modes).
        if np.any(updated.fields(coverage)[0] <= 0):
            raise RuntimeError("Fitted sigma is not positive across the detector")
        s = updated.fields(coverage)[0] / reference.fields(coverage)[0]
        chip_scales = updated.fields(centers)[0] / sigma_centers
        coefficients_out = cc.tolist()
    else:
        updated = scaled_width_lsf(reference, c, scale_wing)
        coverage = np.concatenate([np.linspace(o, o + npix - 1, 128) for o in offsets])
        s = cheb.chebval((coverage - reference.origin) / reference.scale, c)
        chip_scales = cheb.chebval((centers - reference.origin) / reference.scale, c)
        coefficients_out = c.tolist()
    if np.any(s <= 0):
        raise RuntimeError("Fitted width scale is not positive across the detector")
    # A measured (fixed) or Lorentzian wing may be narrower than the core, as
    # in the reference fit (see _check_instrument_fields).
    field_check = _check_instrument_fields(
        updated.fields(coverage), wing_fraction_tolerance,
        fixed_wing=getattr(reference, "fixed_wing", None) is not None
        or int(getattr(reference, "wing_type", GAUSSIAN_WING)) != GAUSSIAN_WING,
    )
    dof = max(int(np.sum(train.valid)) - ntot - 4 * nline, 1)
    info = dict(
        scale_coefficients=coefficients_out,
        scale_degree=int(scale_degree),
        scale_mode=scale_mode,
        scale_wing=bool(scale_wing),
        scale_min=float(s.min()),
        scale_median=float(np.median(s)),
        scale_max=float(s.max()),
        chip_scales=chip_scales.tolist(),
        intrinsic_profile=intrinsic_profile,
        training_lines=nline,
        train_reduced_chisq=float(2 * result.cost / dof),
        nfev=int(result.nfev),
        field_check=field_check,
    )
    return updated, info, model(c)


def fit_fpi_width_update(
    reference,
    fpi_files,
    *,
    etalon_fwhm_kms,
    fiber,
    scale_degree=0,
    scale_mode="chip_additive",
    scale_wing=True,
    validation_sky_files=None,
    line_catalog=None,
    fpi_catalog=None,
    observatory=None,
    halfwidth=16,
    min_snr=15.0,
    fpi_min_snr=30.0,
    max_fpi_lines_per_chip=100,
    reference_wavelength=16000.0,
    width_law="constant_frequency",
    intrinsic_profile="lorentzian",
    fpi_peak_table=None,
    use_fpi_catalog_positions=False,
    max_nfev=60,
    wing_fraction_tolerance=0.005,
):
    """Update a reference LSF's width from one FPI exposure, keeping its shape.

    The reference (normally a joint airglow+FPI fit for this fiber) supplies
    the Hermite terms, wing fraction and, up to the common scale, the wing
    width: things FPI peaks, whose windows are cut off by their neighbors, do
    not constrain. Only a width update is fitted (by default an additive
    constant per chip on sigma; see :func:`fit_width_scale` for scale_mode and
    scale_degree), with each FPI peak's center, amplitude and background. The etalon (Lorentzian)
    FWHM is held at etalon_fwhm_kms; an error in it biases s by a nearly
    constant factor, which cancels in relative changes between updates made
    with the same value.

    validation_sky_files, if given, is a contemporaneous sky exposure: all of
    its airglow lines are scored against both the updated and the reference
    LSF (diagnostics['validation'] and ['validation_reference']).

    Returns the updated LSF (a ChipAdjustedLSF by default; a NativePixelLSF for
    scale_mode="global") and the FPI windows used.
    """
    if not 0 <= int(scale_degree) <= 4:
        raise ValueError("scale_degree must be 0..4")
    if not np.isfinite(etalon_fwhm_kms) or etalon_fwhm_kms < 0:
        raise ValueError("etalon_fwhm_kms must be finite and nonnegative")
    if not isinstance(reference, NativePixelLSF):
        raise TypeError("reference must be a NativePixelLSF")
    offsets = np.asarray(reference.chip_offsets, float)
    if fpi_catalog is None:
        fpi_catalog = default_fpi_catalog(
            observatory if observatory is not None else _header_observatory(fpi_files[0])
        )
    lines, npix = load_fpi_windows(
        fpi_files,
        fiber=fiber,
        chip_offsets=offsets,
        catalog=fpi_catalog,
        halfwidth=halfwidth,
        min_snr=fpi_min_snr,
        max_lines_per_chip=max_fpi_lines_per_chip,
        reference_wavelength=reference_wavelength,
        width_law=width_law,
        peak_table=fpi_peak_table,
        use_catalog_positions=use_fpi_catalog_positions,
    )
    if npix != reference.npix:
        raise ValueError("FPI exposure and reference LSF have different pixel counts")
    train = lines.select(lines.train)
    if len(np.unique(train.chip)) < 3:
        raise ValueError("A width update needs training FPI peaks on all three chips")
    updated, info, model = fit_width_scale(
        reference,
        lines,
        scale_degree=scale_degree,
        scale_mode=scale_mode,
        scale_wing=scale_wing,
        intrinsic_profile=intrinsic_profile,
        intrinsic_fwhm_kms=etalon_fwhm_kms,
        max_nfev=max_nfev,
        wing_fraction_tolerance=wing_fraction_tolerance,
    )
    fpi_validation, _, _ = evaluate_held_out(model, lines)
    info.update(
        etalon_fwhm_kms=float(etalon_fwhm_kms),
        training_fpi=info["training_lines"],
        reference_quality=reference.diagnostics.get("joint_fpi", {}).get("quality"),
        selection=lines.provenance,
    )
    diagnostics = dict(
        coordinate="native_pixel",
        chip_offsets=offsets.tolist(),
        npix=npix,
        fpi_validation=fpi_validation,
        fpi_width_update=info,
    )
    if validation_sky_files is not None:
        sky = load_calibration_windows(
            validation_sky_files,
            None,
            fiber=fiber,
            line_catalog=line_catalog,
            min_snr=min_snr,
            halfwidth=halfwidth,
            min_lines_per_chip=0,
        )
        sky, _, _ = pixel_line_windows(sky, validation_sky_files, fiber, chip_offsets=offsets)
        sky = _unique_sky_pixels(sky)
        sky.train = np.zeros_like(sky.train)
        diagnostics["validation"] = evaluate_held_out(updated, sky)[0]
        diagnostics["validation_reference"] = evaluate_held_out(reference, sky)[0]
    updated.diagnostics = diagnostics
    return updated, lines


def fit_fpi_native(
    fpi_files,
    *,
    etalon_fwhm_kms,
    validation_sky_files=None,
    **kwargs,
):
    """Fit one fiber's instrumental LSF from FPI pixels alone.

    The etalon (Lorentzian) FWHM at the reference wavelength is held fixed at
    etalon_fwhm_kms, which must come from an independent measurement such as a
    joint airglow+FPI fit; FPI lines alone cannot separate it from the
    instrumental wing. validation_sky_files, if given, are a contemporaneous
    sky exposure whose airglow lines are all held out and scored against the
    FPI-only LSF (diagnostics['validation']). Other keywords go to
    :func:`fit_joint_native`.
    """
    for key in ("fit_intrinsic", "intrinsic_fwhm_kms", "airglow_role", "intrinsic_prior"):
        if key in kwargs:
            raise TypeError(f"fit_fpi_native sets {key} itself")
    if not np.isfinite(etalon_fwhm_kms) or etalon_fwhm_kms < 0:
        raise ValueError("etalon_fwhm_kms must be finite and nonnegative")
    bounds = kwargs.pop("intrinsic_bounds", (0.0, max(5.0, float(etalon_fwhm_kms))))
    return fit_joint_native(
        validation_sky_files,
        fpi_files,
        fit_intrinsic=False,
        intrinsic_fwhm_kms=float(etalon_fwhm_kms),
        intrinsic_bounds=bounds,
        airglow_role="validate",
        **kwargs,
    )


def fit_joint_native(
    sky_files,
    fpi_files,
    *,
    fiber=22,
    line_catalog=None,
    saved_fit=None,
    fpi_catalog=None,
    observatory=None,
    degree=3,
    horder=6,
    halfwidth=16,
    min_snr=15.0,
    fpi_min_snr=30.0,
    max_fpi_lines_per_chip=32,
    intrinsic_profile="lorentzian",
    intrinsic_fwhm_kms=1.3,
    intrinsic_bounds=(0.0, 5.0),
    intrinsic_prior=None,
    fit_intrinsic=True,
    width_law="constant_frequency",
    reference_wavelength=16000.0,
    min_airglow_lines=6,
    max_nfev=300,
    fpi_peak_table=None,
    use_fpi_catalog_positions=False,
    max_time_separation_days=1.0,
    allow_time_mismatch=False,
    diagnostic_directory=None,
    wing_fraction_tolerance=0.005,
    airglow_role="train",
    fixed_wing=None,
    centred=False,
    wing_type=GAUSSIAN_WING,
):
    """Fit one fiber's shared instrumental LSF using sky and FPI pixels jointly.

    Fits one intrinsic FPI FWHM per fiber, at reference_wavelength (Angstrom).
    constant_frequency makes its velocity width proportional to wavelength;
    constant_velocity is a comparison option. The intrinsic profile choice is
    explicit: a local Lorentzian etalon resonance by default, not an assumption
    that a Gaussian width can simply be subtracted from every Hermite term.
    Airglow lines anchor the instrumental profile and break its width degeneracy
    with intrinsic FPI broadening. An optional (mean,sigma) prior is in km/s.
    fixed intrinsic widths require fit_intrinsic=False; unknown widths are fitted.

    fixed_wing, shape (3, 2), holds the wing at measured per-chip constants
    (fraction, sigma in native pixels) and fits only sigma and H3..Horder.
    centred makes the core's Gaussian-fit centre zero through H1 (option A,
    :func:`~apogee_drp.utils.calibration_lsf.centred_h1`). wing_type 2 makes the
    wing Lorentzian (fixed_wing then gives its fraction and half width).

    wing_fraction_tolerance permits small numerical excursions of the wing
    mixture fraction outside [0, 0.4], flagged FIELD_BOUND_TOLERANCE. It does
    not loosen width positivity/order or clip the fitted polynomial.

    airglow_role="validate" makes an FPI-only fit: every airglow line is held
    out and only scored against the fixed LSF, so the instrument is constrained
    by FPI pixels alone. The FPI and instrumental wing are degenerate, so this
    requires a fixed etalon width (fit_intrinsic=False). Quality gains FPI_ONLY.
    With sky_files=None no airglow is used at all; chip offsets then come from
    the FPI exposure's own wavelength coefficients. See :func:`fit_fpi_native`.

    Returns an unbroadened NativePixelLSF, the mixed windows, and an internal
    evaluator for source-specific validation. Only the first is exported.
    Nearby exposures with the same instrument state are required; this routine
    does not infer or compensate LSF changes between exposures.
    """
    if (
        not np.isfinite(wing_fraction_tolerance)
        or not 0 <= wing_fraction_tolerance <= 0.01
    ):
        raise ValueError("wing_fraction_tolerance must be between 0 and 0.01")
    if intrinsic_profile not in ("lorentzian", "gaussian"):
        raise ValueError("Unknown FPI intrinsic profile")
    if fit_intrinsic and intrinsic_profile == "gaussian" and intrinsic_fwhm_kms <= 0:
        raise ValueError(
            "Start a free Gaussian intrinsic width above zero to avoid a zero derivative"
        )
    if (
        not intrinsic_bounds[0] <= intrinsic_fwhm_kms <= intrinsic_bounds[1]
        or intrinsic_bounds[0] < 0
        or intrinsic_bounds[1] <= intrinsic_bounds[0]
    ):
        raise ValueError("Invalid intrinsic width bounds/initial value")
    if not np.isfinite(max_time_separation_days) or max_time_separation_days < 0:
        raise ValueError("Nonnegative time separation limit required")
    if not fit_intrinsic and intrinsic_prior is not None:
        raise ValueError("An intrinsic prior is only meaningful for a free width")
    if airglow_role not in ("train", "validate"):
        raise ValueError("airglow_role must be 'train' or 'validate'")
    fpi_only = airglow_role == "validate" or sky_files is None
    if fpi_only and fit_intrinsic:
        raise ValueError(
            "An FPI-only fit cannot separate the etalon width from the instrumental wing; fix it (fit_intrinsic=False)"
        )
    from astropy.time import Time

    dates = []
    for paths in [sky_files, fpi_files]:
        if paths is None:
            dates.append(None)
            continue
        with fits.open(paths[0]) as h:
            date = h[0].header.get("DATE-OBS")
        dates.append(Time(date) if date else None)
    separation_days = (
        abs(float((dates[1] - dates[0]).to_value("day")))
        if all(x is not None for x in dates)
        else None
    )
    if (
        separation_days is not None
        and separation_days > max_time_separation_days
        and not allow_time_mismatch
    ):
        raise ValueError(
            f"Sky/FPI dates differ by {separation_days:.1f} days; supply a contemporaneous pair or explicitly allow_time_mismatch for an experiment"
        )
    if sky_files is not None:
        sky = load_calibration_windows(
            sky_files,
            saved_fit,
            fiber=fiber,
            line_catalog=line_catalog,
            min_snr=min_snr,
            halfwidth=halfwidth,
            min_lines_per_chip=0,
        )
        sky, offsets, npix = pixel_line_windows(sky, sky_files, fiber)
        sky = _unique_sky_pixels(sky)
        if fpi_only:
            # Every airglow line becomes a held-out check of the FPI-only LSF.
            sky.train = np.zeros_like(sky.train)
            if len(sky.centers) < min_airglow_lines:
                raise ValueError("Insufficient airglow lines to validate the FPI-only fit")
        elif (
            np.sum(sky.train) < min_airglow_lines
            or len(np.unique(sky.chip[sky.train])) < 2
        ):
            raise ValueError(
                "Insufficient airglow anchors for a joint instrumental/intrinsic fit"
            )
    else:
        offsets, npix = _native_chip_offsets(fpi_files, fiber)
        sky = None
    if fpi_catalog is None:
        fpi_catalog = default_fpi_catalog(
            observatory if observatory is not None else _header_observatory(fpi_files[0])
        )
    fpi, fpix = load_fpi_windows(
        fpi_files,
        fiber=fiber,
        chip_offsets=offsets,
        catalog=fpi_catalog,
        halfwidth=halfwidth,
        min_snr=fpi_min_snr,
        max_lines_per_chip=max_fpi_lines_per_chip,
        reference_wavelength=reference_wavelength,
        width_law=width_law,
        peak_table=fpi_peak_table,
        use_catalog_positions=use_fpi_catalog_positions,
    )
    if fpix != npix:
        raise ValueError("Sky and FPI must have the same native detector sampling")
    if fpi_only and len(np.unique(fpi.chip[fpi.train])) < 3:
        raise ValueError("An FPI-only fit needs training FPI peaks on all three chips")
    if sky is None:
        sky = fpi.select(np.zeros(len(fpi.centers), bool))
        sky.provenance = dict(fiber=int(fiber), airglow="none")
    n = len(sky.centers)
    component_offsets = np.zeros((n, 5))
    component_ratios = np.zeros((n, 5))
    component_offsets[:, :2] = sky.separation[:, None] * np.array([-0.5, 0.5])
    component_ratios[:, :2] = 0.5
    sky = JointLines(
        **{name: getattr(sky, name) for name in LineWindows.__dataclass_fields__},
        source=np.zeros(n, int),
        intrinsic_scale=np.zeros(n),
        component_offsets=component_offsets,
        component_ratios=component_ratios,
    )
    metadata = dict(
        sky.provenance, **{k: v for k, v in fpi.provenance.items() if k != "fiber"}
    )
    lines = JointLines(
        **{
            name: (
                metadata
                if name == "provenance"
                else np.concatenate([getattr(sky, name), getattr(fpi, name)])
            )
            for name in JointLines.__dataclass_fields__
        }
    )
    # The soft field constraints of the fit and the final field check use
    # the same grid: each chip's full pixel range.
    coverage = np.concatenate([np.linspace(o, o + npix - 1, 128) for o in offsets])
    factory = lambda *args: JointProfile(
        *args, chip_offsets=offsets, npix=npix, kind=intrinsic_profile
    )
    fixed = None if fit_intrinsic else intrinsic_fwhm_kms
    if fixed is not None:

        class FixedProfile(JointProfile):
            def profile(self, lines, shift, derivatives=False):
                self.extra = np.array([fixed])
                result = super().profile(lines, shift, derivatives)
                return (
                    (result[0], result[1][:, :, :-1], result[2])
                    if derivatives
                    else result
                )

        factory = lambda *args: FixedProfile(
            *args, chip_offsets=offsets, npix=npix, kind=intrinsic_profile
        )
    evaluator = fit_native_polynomial(
        lines,
        degree,
        horder,
        max_nfev,
        model_factory=factory,
        extra_initial=[intrinsic_fwhm_kms] if fit_intrinsic else None,
        extra_bounds=([intrinsic_bounds[0]], [intrinsic_bounds[1]])
        if fit_intrinsic
        else None,
        extra_prior=intrinsic_prior if fit_intrinsic else None,
        check_points=coverage,
        fixed_wing=fixed_wing,
        centred=centred,
        wing_type=wing_type,
    )
    intrinsic = float(evaluator.extra[0])
    error = (
        evaluator.diagnostics.get("extra_parameter_errors", [None])[0]
        if fit_intrinsic
        else None
    )
    instrumental = NativePixelLSF(
        evaluator.coefficients.copy(),
        evaluator.origin,
        evaluator.scale,
        horder,
        deepcopy(evaluator.diagnostics),
        offsets,
        npix,
    )
    _same_shape_options(instrumental, evaluator)
    physical = instrumental.fields(coverage)
    field_check = _check_instrument_fields(
        physical, wing_fraction_tolerance,
        fixed_wing=fixed_wing is not None or instrumental.wing_type != GAUSSIAN_WING,
    )
    validation, _, held = evaluate_held_out(evaluator, lines)
    sky_validation = [v for v, s in zip(validation, held.source) if s == 0]
    fpi_validation = [v for v, s in zip(validation, held.source) if s == 1]
    status = ["FIELD_BOUND_TOLERANCE"] if field_check["near_boundary"] else []
    if fpi_only:
        status.insert(0, "FPI_ONLY")
    if sky_files is None:
        pass
    elif separation_days is None:
        status.append("DATES_UNKNOWN")
    elif separation_days > max_time_separation_days:
        status.append("EXPERIMENTAL_TIME_MISMATCH")
    width_margin = max(
        0.01 * (intrinsic_bounds[1] - intrinsic_bounds[0]),
        2 * error if error is not None else 0.0,
    )
    if (
        fit_intrinsic
        and min(intrinsic - intrinsic_bounds[0], intrinsic_bounds[1] - intrinsic)
        < width_margin
    ):
        status.append("WIDTH_NEAR_BOUND")
    if fit_intrinsic and (error is None or error >= max(intrinsic, 0.05)):
        status.append("WIDTH_POORLY_CONSTRAINED")
    instrumental.diagnostics.update(
        coordinate="native_pixel",
        chip_offsets=offsets.tolist(),
        npix=npix,
        validation=sky_validation,
        fpi_validation=fpi_validation,
        joint_fpi=dict(
            field_check=field_check,
            profile=intrinsic_profile,
            fwhm_kms_at_reference=intrinsic,
            fwhm_error_kms=error,
            fitted=bool(fit_intrinsic),
            bounds=[float(v) for v in intrinsic_bounds],
            prior=None
            if intrinsic_prior is None
            else [float(v) for v in intrinsic_prior],
            width_law=width_law,
            reference_wavelength=reference_wavelength,
            width_error_scope="linearized uncertainty conditional on intrinsic profile, dispersion map and common LSF; excludes source-shape/systematic errors",
            training_airglow=int(np.sum(lines.train & (lines.source == 0))),
            training_fpi=int(np.sum(lines.train & (lines.source == 1))),
            quality="OK" if not status else "+".join(status),
            selection=fpi.provenance,
            source_centers_free=True,
            catalog_widths_used=False,
            time_separation_days=separation_days,
            time_mismatch_overridden=bool(allow_time_mismatch),
            assumptions="same instrumental LSF in both exposures; local isolated-resonance intrinsic profile",
            airglow_role="none" if sky_files is None else airglow_role,
            validation_airglow=int(np.sum(~lines.train & (lines.source == 0))),
        ),
    )
    if diagnostic_directory is not None:
        plot_joint_fit(
            instrumental,
            lines,
            evaluator,
            Path(diagnostic_directory) / f"joint-lsf-fiber-{fiber:03d}.pdf",
        )
    return instrumental, lines, evaluator


def plot_joint_fit(instrument, lines, evaluator, path):
    """Write a per-fiber PDF of both line sources and the inferred instrument.

    Shows native sigma, held-out residuals and all measured peak overlays. FPI
    overlays include the fitted intrinsic profile and neighbor tails; sky
    overlays use the instrumental profile and catalog doublets. FPI intrinsic
    width is never mistaken for a component of the exported instrument model.
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_pdf import PdfPages
    from .calibration_lsf import evaluate_held_out

    all_lines = deepcopy(lines)
    all_lines.train[:] = False
    stats, prediction, _ = evaluate_held_out(evaluator, all_lines)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = instrument.diagnostics["joint_fpi"]
    fiber = instrument.diagnostics.get("fiber", "?")
    with PdfPages(path) as pdf:
        fig = Figure(figsize=(11, 9))
        axes = fig.subplots(2, 2)
        for chip, color in enumerate(["tab:red", "tab:green", "tab:blue"]):
            pixel = np.linspace(0, instrument.npix - 1, 128)
            axes[0, 0].plot(
                pixel,
                instrument.fields(pixel + instrument.chip_offsets[chip])[0],
                color=color,
                label="abc"[chip],
            )
        axes[0, 0].set(
            xlabel="Native detector pixel",
            ylabel="Instrument core sigma (pixels)",
            title="Exported LSF excludes intrinsic FPI width",
        )
        axes[0, 0].legend(title="Chip")
        for source, color, label in [
            (0, "tab:blue", "Airglow"),
            (1, "tab:orange", "FPI"),
        ]:
            use = lines.source == source
            x = lines.centers[use]
            axes[0, 1].scatter(
                x,
                [100 * s["rms_peak_relative"] for s, u in zip(stats, use) if u],
                s=12,
                color=color,
                label=label,
            )
            for chip in range(3):
                a = use & (lines.chip == chip)
                axes[1, 0].scatter(
                    lines.centers[a] - instrument.chip_offsets[chip],
                    np.full(a.sum(), chip + 0.12 * source),
                    s=10,
                    color=color,
                    label=label if chip == 0 else None,
                )
        axes[0, 1].set(
            xlabel="Common native pixel coordinate",
            ylabel="RMS / peak (%)",
            title="All usable peaks",
        )
        axes[0, 1].legend()
        axes[1, 0].set(
            xlabel="Native detector pixel",
            yticks=[0, 1, 2],
            yticklabels=["a", "b", "c"],
            title="Wavelength coverage by source",
        )
        axes[1, 0].legend()
        axes[1, 1].axis("off")
        error = info["fwhm_error_kms"]
        width = f"{info['fwhm_kms_at_reference']:.3f}" + (
            f" +/- {error:.3f}" if error is not None else " (uncertainty unavailable)"
        )
        date_gap = (
            "unknown"
            if info["time_separation_days"] is None
            else f"{info['time_separation_days']:.1f}"
        )
        axes[1, 1].text(
            0,
            1,
            f"Fiber {fiber}\nIntrinsic: {info['profile']}\nFWHM at {info['reference_wavelength']:.0f} A: {width} km/s\nWidth law: {info['width_law']}\nQuality: {info['quality']}\nTraining sky / FPI: {info['training_airglow']} / {info['training_fpi']}\nDates separated by: {date_gap} days\n\nUncertainty is conditional on the source model.\nFPI neighbors use Gaussian-seed relative positions/areas.\nEach measured central peak center is fitted freely.",
            va="top",
            fontsize=10,
            wrap=True,
        )
        fig.suptitle(
            "Joint airglow + FPI LSF calibration"
            + (
                "\nEXPERIMENTAL DATE MISMATCH: not a validated calibration"
                if "TIME_MISMATCH" in info["quality"]
                else ""
            )
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        pdf.savefig(fig)
        for start in range(0, len(lines.centers), 12):
            fig = Figure(figsize=(11, 10))
            axes = fig.subplots(4, 3).ravel()
            for ax, i in zip(axes, range(start, min(start + 12, len(lines.centers)))):
                use = lines.valid[i]
                x = lines.x[i]
                ax.errorbar(
                    x[use],
                    lines.flux[i, use],
                    yerr=lines.error[i, use],
                    fmt="k.",
                    ms=3,
                    lw=0.5,
                )
                ax.plot(
                    x[use],
                    prediction[i, use],
                    color="tab:orange" if lines.source[i] else "tab:blue",
                )
                ax.set_title(
                    f"{'FPI' if lines.source[i] else 'Sky'} {'abc'[lines.chip[i]]} {lines.centers[i]-instrument.chip_offsets[lines.chip[i]]:.1f}\n{'train' if lines.train[i] else 'held out'}; RMS {stats[i]['rms_peak_relative']:.1%}",
                    fontsize=9,
                )
                ax.set_xlabel("Native pixel offset")
                ax.set_ylabel("Flux")
            for ax in axes[min(12, len(lines.centers) - start) :]:
                ax.set_visible(False)
            fig.suptitle(
                f"Fiber {fiber}: {info['quality']}\nMeasured peaks with correct source broadening"
            )
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            pdf.savefig(fig)
    return path
