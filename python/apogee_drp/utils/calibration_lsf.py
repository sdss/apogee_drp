"""Fit shared polynomial LSFs directly to extracted calibration emission lines.

Coordinate units come from LineWindows. The native-pixel fitter joins detector
pixels using measured chip offsets; the retained wavelength-based alternative
uses a common logarithmic wavelength coordinate.
Native pixel edges, masks, uncertainties, OH doublets and independent line
centers/amplitudes/backgrounds are retained. This is an experimental calibration
comparison; it does not automatically replace existing survey calibrations.
"""

from dataclasses import dataclass
from pathlib import Path
import math, time, json
import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.interpolate import CubicSpline
from scipy.io import readsav
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import ndtr, eval_hermitenorm
from astropy.io import fits

from .lsf_parameters import GAUSSIAN_WING, check_wing_type, wing_cdf_pdf

LOGW0 = 4.179
DLOGW = 6e-6
BAD_BITS = sum(1 << i for i in [0, 1, 2, 3, 4, 5, 6, 7, 14, 15])

# Gaussian-fit centring ("option A"). The Hermite terms here multiply
# He_m(u) / sqrt(m!), so the condition h1 - 1.5 h3 + 3.75 h5 = 0 for unit-
# normalised He_m reads h1 = CENTRE_H3 * h3 + CENTRE_H5 * h5. To first order it
# makes the centre of a Gaussian fitted to the core zero, which matches the
# Gaussian line centres that define the wavelength scale.
CENTRE_H3 = 1.5 / math.sqrt(6.0)
CENTRE_H5 = -3.75 / math.sqrt(120.0)
CENTRE_H7 = 13.125 / math.sqrt(5040.0)
# Coefficient of each odd Hermite term in the centring H1, by order.
CENTRE = {3: CENTRE_H3, 5: CENTRE_H5, 7: CENTRE_H7}



# A neighbour's far wing is about 0.2 / d**2 of its own peak at distance d
# (pixels), from the measured APO arc-line wing (A/dl^2 ~ 0.01 A^2).  Masking
# it out to d = sqrt(NEIGHBOR_WING_PX2 * ratio) keeps a neighbour ``ratio``
# times brighter below ~1% of the line's peak.
NEIGHBOR_WING_PX2 = 20.0

def centre_terms(horder):
    """(order, coefficient) pairs of the odd terms H3..Horder in the centring H1."""
    if horder < 3 or horder > 8:
        raise ValueError("Gaussian centring supports Hermite orders 3 to 8")
    return [(m, CENTRE[m]) for m in (3, 5, 7) if m <= horder]


def check_fixed_wing(fixed_wing):
    """A validated (3, 2) array of per-chip (wing fraction, wing sigma)."""
    w = np.array(fixed_wing, float)
    if w.shape != (3, 2) or not np.isfinite(w).all():
        raise ValueError("fixed_wing must be three finite (fraction, sigma) pairs")
    if np.any(w[:, 0] < 0) or np.any(w[:, 0] >= 1) or np.any(w[:, 1] <= 0):
        raise ValueError("fixed_wing needs 0 <= fraction < 1 and sigma > 0")
    return w


def centred_h1(fields, horder):
    """H1 of a Gaussian-centred profile, from its fields (sigma, H3..)."""
    return sum(c * fields[m - 2] for m, c in centre_terms(horder))


def edge_profile(lo, hi, center, fields, horder, derivatives=False, centred=False,
                 wing_type=GAUSSIAN_WING):
    """Bin probabilities and analytic derivatives in the supplied coordinates.

    Bin edges, centers and widths must share units. The native-pixel fitter
    supplies pixels; the retained wavelength model supplies its log-wavelength
    coordinate. This routine performs no coordinate conversion.

    H1 and H2 are fixed to zero: independent line centers define the centroid,
    and sigma defines the core width. Remaining fields are sigma, H3..Horder,
    wing area and wing sigma. With centred, H1 is not zero but follows from H3
    and H5 (:func:`centred_h1`), so the core's Gaussian-fit centre is zero;
    derivatives are then with respect to the same free fields. No extra integration or profile normalization is
    applied after integration over the actual native pixel edges.

    wing_type selects the wing profile of the packed format: 1 Gaussian
    (wing width = sigma) or 2 Lorentzian (wing width = half width at half
    maximum), whose 1/x^2 tail is the measured grating-scatter wing.
    """

    def basis(width, order):
        """Pixel-integrated Gauss-Hermite basis functions up to ``order`` for
        the given widths.
        """
        l = (lo - center[:, None]) / width[:, None]
        r = (hi - center[:, None]) / width[:, None]
        pl = np.exp(-l * l / 2) / np.sqrt(2 * np.pi)
        pr = np.exp(-r * r / 2) / np.sqrt(2 * np.pi)
        b = [ndtr(r) - ndtr(l)]
        for m in range(1, order + 1):
            b.append(
                (pl * eval_hermitenorm(m - 1, l) - pr * eval_hermitenorm(m - 1, r))
                / np.sqrt(math.factorial(m))
            )
        if not derivatives:
            return np.stack(b, axis=-1), None, None
        dw = []
        dc = []
        for m in range(order + 1):
            left = pl * eval_hermitenorm(m, l)
            right = pr * eval_hermitenorm(m, r)
            dc.append((left - right) / (width[:, None] * np.sqrt(math.factorial(m))))
            dw.append(
                (l * left - r * right) / (width[:, None] * np.sqrt(math.factorial(m)))
            )
        return np.stack(b, axis=-1), np.stack(dw, axis=-1), np.stack(dc, axis=-1)

    sigma, fraction, wing_sigma = fields[0], fields[-2], fields[-1]
    b, dw, dc = basis(sigma, horder)
    wl = (lo - center[:, None]) / wing_sigma[:, None]
    wr = (hi - center[:, None]) / wing_sigma[:, None]
    cl, pl_w = wing_cdf_pdf(wl, wing_type)
    cr, pr_w = wing_cdf_pdf(wr, wing_type)
    w = (cr - cl)[..., None]
    if derivatives:
        ww = ((wl * pl_w - wr * pr_w) / wing_sigma[:, None])[..., None]
        wc = ((pl_w - pr_w) / wing_sigma[:, None])[..., None]
    core = b[..., 0].copy()
    if derivatives:
        corew = dw[..., 0].copy()
        corec = dc[..., 0].copy()
    for j, m in enumerate(range(3, horder + 1)):
        core += fields[1 + j, :, None] * b[..., m]
        if derivatives:
            corew += fields[1 + j, :, None] * dw[..., m]
            corec += fields[1 + j, :, None] * dc[..., m]
    if centred:
        h1 = centred_h1(fields, horder)[:, None]
        core += h1 * b[..., 1]
        if derivatives:
            corew += h1 * dw[..., 1]
            corec += h1 * dc[..., 1]
    value = (1 - fraction[:, None]) * core + fraction[:, None] * w[..., 0]
    if not derivatives:
        return value
    local = [(1 - fraction[:, None]) * corew]
    local += [(1 - fraction[:, None]) * b[..., m] for m in range(3, horder + 1)]
    if centred:
        for m, c in centre_terms(horder):
            local[m - 2] = local[m - 2] + (1 - fraction[:, None]) * c * b[..., 1]
    local += [w[..., 0] - core, fraction[:, None] * ww[..., 0]]
    return (
        value,
        np.stack(local, axis=-1),
        (1 - fraction[:, None]) * corec + fraction[:, None] * wc[..., 0],
    )


@dataclass
class LineWindows:
    """The lines used to fit one fiber's LSF, as pixel windows around each line.

    One row per line; per-pixel arrays have shape (nline, nwin) with
    nwin = 2 * halfwidth + 1.

    Attributes
    ----------
    lo, hi : ndarray, shape (nline, nwin)
        Edges of each pixel in the model coordinate.
    flux, error : ndarray, shape (nline, nwin)
        Data.
    valid : ndarray of bool, shape (nline, nwin)
        Pixels used (not masked, not near another line).
    centers : ndarray, shape (nline,)
        Line centers in the model coordinate.
    separation : ndarray, shape (nline,)
        Doublet separation (0 for single lines).
    chip : ndarray of int, shape (nline,)
        Chip 0-2.
    ids : ndarray of int, shape (nline,)
        Line IDs in the catalog.
    train : ndarray of bool, shape (nline,)
        Used in the fit (True) or held out for validation (every fourth
        line on each chip).
    x : ndarray, shape (nline,)
        Position of each line along the detector, for the polynomials.
    provenance : dict
        Input files, fiber and selection settings.
    """
    lo: np.ndarray
    hi: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    valid: np.ndarray
    centers: np.ndarray
    separation: np.ndarray
    chip: np.ndarray
    ids: np.ndarray
    train: np.ndarray
    x: np.ndarray
    provenance: dict

    def select(self, mask):
        """Return the lines selected by a mask.

        Parameters
        ----------
        mask : ndarray of bool, shape (nline,)

        Returns
        -------
        lines : LineWindows
        """
        values = {
            k: getattr(self, k)[mask]
            for k in [
                "lo",
                "hi",
                "flux",
                "error",
                "valid",
                "centers",
                "separation",
                "chip",
                "ids",
                "train",
                "x",
            ]
        }
        return LineWindows(**values, provenance=self.provenance)


def load_calibration_windows(files, saved_fit=None, fiber=22, halfwidth=16, min_snr=15.0,
                             line_catalog=None, min_lines_per_chip=6, wavelength_files=None):
    """Select clean, isolated line windows using the original saved line list.

    Uses paired flux/error/mask/wavelength arrays in each ap1D file. The saved
    apLSF *_res image is deliberately not treated as an uncertainty image.
    Masks exclude hard bad bits, not persistence warning bits. Catalog doublets
    retain their known separation and the equal-component ratio used by APLSF.
    Unresolved catalog neighbors are rejected; other nearby line cores are masked. Every fourth
    accepted line within each chip is held out of the LSF coefficient fit.
    min_lines_per_chip defaults to six for calibration fitting. Set it to zero
    to inspect fewer available lines when validating an adopted fixed model;
    all individual-line masking, isolation and S/N requirements remain intact.

    Parameters
    ----------
    files : sequence of str
        The three ap1D files of the LSF exposure (chips a, b, c), with
        wavelengths.
    saved_fit : array, optional
        IDL line-fit structure, instead of ``line_catalog``.
    fiber : int, optional
        Fiber ID, 1-300.  Default 22.
    halfwidth : int, optional
        Half width of the windows in pixels.  Default 16.
    min_snr : float, optional
        Minimum line S/N.  Default 15.
    line_catalog : Table, optional
        Line list (e.g. the airglow list).  Give this or ``saved_fit``.
    min_lines_per_chip : int, optional
        Fewest lines needed on each chip.  Default 6.
    wavelength_files : sequence of str, optional
        Three files whose wavelengths are used instead of those of ``files``,
        for exposures without them (arc lamps): ap1D files (HDU 4) or apWave
        files (the WAVELENGTH extension, e.g. the arc's own solution).
        Default: the wavelengths in ``files``.

    Returns
    -------
    lines : LineWindows

    Raises
    ------
    ValueError
        If the arguments are invalid, both or neither of ``saved_fit`` and
        ``line_catalog`` are given, or a chip has too few lines.
    """
    if int(min_lines_per_chip) != min_lines_per_chip or min_lines_per_chip < 0:
        raise ValueError("min_lines_per_chip must be a nonnegative integer")
    if not 1 <= int(fiber) <= 300:
        raise ValueError("fiber must be in 1..300")
    if saved_fit is not None and line_catalog is not None:
        raise ValueError("Supply saved_fit or line_catalog, not both")
    if saved_fit is None and line_catalog is None:
        raise ValueError("Supply a line_catalog or saved_fit")
    saved = (readsav(saved_fit, python_dict=True)["linestr"]
             if isinstance(saved_fit, (str, Path)) else saved_fit)
    if line_catalog is not None:
        from astropy.table import Table
        catalog = (Table.read(line_catalog, format="ascii.commented_header")
                   if isinstance(line_catalog, (str, Path)) else line_catalog)
        # Every catalogued line is a potential neighbour, used for the fit or not.
        full_catalog = catalog
        catalog = catalog[np.asarray(catalog["USELSF"]) == 1]
    row = 300 - int(fiber)
    all_values = []
    metadata = []
    if wavelength_files is not None and len(wavelength_files) != len(files):
        raise ValueError("Give one wavelength file per chip")
    for chip, path in enumerate(files):
        with fits.open(path) as h:
            f = np.array(h[1].data[row], float)
            e = np.array(h[2].data[row], float)
            mask = np.array(h[3].data[row], np.uint32)
            if wavelength_files is None:
                wave = np.array(h[4].data[row], float)
        if wavelength_files is not None:
            with fits.open(wavelength_files[chip]) as h:
                # An ap1D file (HDU 4) or an apWave file (WAVELENGTH extension).
                hdu = h["WAVELENGTH"] if "WAVELENGTH" in h else h[4]
                wave = np.array(hdu.data[row], float)
        if not np.isfinite(wave).all() or np.any(wave <= 0):
            raise ValueError(f"Invalid wavelength solution for chip {chip}, fiber {fiber}")
        logmap = CubicSpline(np.arange(len(wave)), np.log10(wave))
        if saved is not None:
            records = saved[(saved.FIBER == row) & (saved.CHIP == chip)]
        else:
            # Derive approximate line centers from the measured wavelength solution.
            # The nonlinear fit subsequently adjusts each center independently.
            from .apstar_lsf import wave_to_pixel
            use = (np.asarray(catalog["WAVE"]) >= wave.min()) & (np.asarray(catalog["WAVE"]) <= wave.max())
            tab = catalog[use]
            records = np.recarray(len(tab), dtype=[("X", float), ("MODEL_ID", int),
                ("MODEL_WAVE", float), ("MODEL_DOUBLET", int), ("MODEL_DBL_WSEP", float)])
            records.X = wave_to_pixel(np.asarray(tab["WAVE"]), wave)
            near = ((np.asarray(full_catalog["WAVE"]) >= wave.min())
                    & (np.asarray(full_catalog["WAVE"]) <= wave.max()))
            neighbor_pos = wave_to_pixel(np.asarray(full_catalog["WAVE"])[near], wave)
            neighbor_flux = (np.asarray(full_catalog["EMISSION"], float)[near]
                             if "EMISSION" in full_catalog.colnames else np.ones(near.sum()))
            target_flux = (np.asarray(tab["EMISSION"], float)
                           if "EMISSION" in tab.colnames else np.ones(len(tab)))
            for key, col in [("MODEL_ID", "ID"), ("MODEL_WAVE", "WAVE"),
                             ("MODEL_DOUBLET", "DOUBLET"), ("MODEL_DBL_WSEP", "DBL_WSEP")]:
                records[key] = tab[col]
        positions = np.array([r.X for r in records], float)
        if saved is not None:
            neighbor_pos, neighbor_flux = positions, np.ones(len(positions))
            target_flux = np.ones(len(positions))
        candidates = []
        for r, pos, tflux in zip(records, positions, target_flux):
            if pos < halfwidth + 2 or pos > len(wave) - halfwidth - 3:
                continue
            # Avoid overlapping line windows and independently tabulated blends,
            # counting every catalogued line (used for the fit or not).
            other = np.abs(neighbor_pos - pos)
            other[other < 1e-5] = np.inf
            if other.min() < 6:
                continue
            pixel = int(np.rint(pos)) + np.arange(-halfwidth, halfwidth + 1)
            valid = (
                np.isfinite(f[pixel])
                & np.isfinite(e[pixel])
                & (e[pixel] > 0)
                & (e[pixel] < 1e5)
                & ((mask[pixel] & BAD_BITS) == 0)
            )
            # Mask each neighbour out to where its 1/x^2 wing falls below ~1% of
            # this line's peak (at least its core, +-4 px).
            ratio = neighbor_flux / tflux if tflux > 0 else np.ones(len(other))
            radius = np.maximum(4.0, np.sqrt(NEIGHBOR_WING_PX2 * np.clip(ratio, 0, None)))
            for neighbor, rad in zip(neighbor_pos[other < halfwidth + radius],
                                     radius[other < halfwidth + radius]):
                valid &= np.abs(pixel - neighbor) > rad
            if valid.sum() < len(pixel) * 0.5 or not np.all(
                valid[halfwidth - 2 : halfwidth + 3]
            ):
                continue
            background = np.median(f[pixel][valid])
            peak = np.max(f[pixel[halfwidth - 3 : halfwidth + 4]]) - background
            if peak / max(float(np.median(e[pixel][valid])), 1.0) < min_snr:
                continue
            edges1 = (logmap(pixel - 0.5) - LOGW0) / DLOGW
            edges2 = (logmap(pixel + 0.5) - LOGW0) / DLOGW
            center = float((logmap(pos) - LOGW0) / DLOGW)
            sep = float(r.MODEL_DBL_WSEP) if r.MODEL_DOUBLET else 0.0
            separation = (
                np.log10(r.MODEL_WAVE + sep / 2) - np.log10(r.MODEL_WAVE - sep / 2)
            ) / DLOGW
            candidates.append(
                dict(
                    lo=np.minimum(edges1, edges2),
                    hi=np.maximum(edges1, edges2),
                    flux=f[pixel],
                    error=e[pixel],
                    valid=valid,
                    centers=center,
                    separation=separation,
                    chip=chip,
                    ids=int(r.MODEL_ID),
                    x=pixel - pos,
                )
            )
        candidates.sort(key=lambda r: r["centers"])
        for i, r in enumerate(candidates):
            r["train"] = i % 4 != 2
        # Prevent leakage of shared wing pixels from held-out lines into training.
        held = (
            np.concatenate([r["lo"][r["valid"]] for r in candidates if not r["train"]])
            if any(not r["train"] for r in candidates)
            else np.array([])
        )
        for r in candidates:
            if r["train"]:
                r["valid"] &= ~np.isin(np.round(r["lo"], 9), np.round(held, 9))
        candidates = [r for r in candidates if r["valid"].sum() >= 8]
        all_values.extend(candidates)
        metadata.append(
            dict(
                path=str(path),
                chip=chip,
                selected_lines=len(candidates),
                held_out=sum(not r["train"] for r in candidates),
                q_min=float((np.log10(wave.min())-LOGW0)/DLOGW),
                q_max=float((np.log10(wave.max())-LOGW0)/DLOGW),
            )
        )
    if any(r["selected_lines"] < min_lines_per_chip for r in metadata):
        raise ValueError("Too few isolated, unflagged lines per chip: " + str(metadata))
    if not all_values:
        raise ValueError("No usable calibration line windows")
    names = [
        "lo",
        "hi",
        "flux",
        "error",
        "valid",
        "centers",
        "separation",
        "chip",
        "ids",
        "train",
        "x",
    ]
    values = {k: np.array([r[k] for r in all_values]) for k in names}
    return LineWindows(
        **values,
        provenance=dict(
            fiber=fiber,
            halfwidth=halfwidth,
            minimum_snr=min_snr,
            files=metadata,
            saved_fit=str(saved_fit) if isinstance(saved_fit, (str, Path)) else None,
            line_catalog=str(line_catalog) if isinstance(line_catalog, (str, Path)) else "supplied table",
        )
    )


@dataclass
class NativePolynomialLSF:
    """LSF model of one fiber whose parameters vary smoothly along the detector.

    The profile is a Gauss-Hermite function plus a Gaussian wing.  Its
    fields (sigma, H3 to H``horder``, wing fraction and wing sigma; H1 and
    H2 are 0) are Chebyshev polynomials of position X, evaluated at
    (X - origin) / scale.  In this base class X is log wavelength (the
    older model); :class:`~apogee_drp.utils.pixel_lsf.NativePixelLSF`
    uses detector pixel.

    Attributes
    ----------
    coefficients : ndarray, shape (nfield, degree + 1)
        Chebyshev coefficients of each field.
    origin, scale : float
        Normalization of X.
    horder : int
        Highest Hermite order.
    diagnostics : dict
        Fit information, validation results, fill provenance.
    """
    coefficients: np.ndarray
    origin: float
    scale: float
    horder: int
    diagnostics: dict

    def save(self, filename, overwrite=False):
        """Save the native continuous-LSF polynomial and provenance, without pickle.

        This file describes the instrumental response before native pixel
        integration and apStar resampling. Use visit_response/derive_apstar_lsf
        to obtain an effective LSF for a resampled stellar spectrum.
        """
        with open(filename, "wb" if overwrite else "xb") as stream:
            np.savez(
                stream,
                coefficients=self.coefficients,
                origin=self.origin,
                scale=self.scale,
                horder=self.horder,
                format_version=1,
                logw0=LOGW0,
                dlogw=DLOGW,
                diagnostics=np.array(json.dumps(self.diagnostics)),
            )

    @classmethod
    def read(cls, filename):
        """Load a native polynomial saved by save, rejecting unknown conventions."""
        with np.load(filename, allow_pickle=False) as data:
            if (
                int(data["format_version"]) != 1
                or float(data["logw0"]) != LOGW0
                or float(data["dlogw"]) != DLOGW
            ):
                raise ValueError("Unknown native polynomial wavelength convention")
            return cls(
                data["coefficients"].copy(),
                float(data["origin"]),
                float(data["scale"]),
                int(data["horder"]),
                json.loads(str(data["diagnostics"])),
            )

    def fields(self, centers):
        """LSF fields (width and Hermite coefficients) at the given line
        centres.
        """
        return cheb.chebval((centers - self.origin) / self.scale, self.coefficients.T)

    def visit_response(self, visit, star_wave, center, output_pixels, chip):
        """Propagate this homogeneous measured-line fit through visit resampling.

        Polynomial fields are evaluated in observed-frame log wavelength, so
        the stellar Doppler shift changes their argument rather than being
        absorbed into an arbitrary native-pixel polynomial. Native integration
        and damped-sinc sampling are then applied explicitly.
        """
        from .apstar_lsf import sinc_weights, CSPEED

        logwave = np.log10(star_wave)
        observed_log = float(
            np.interp(center, np.arange(len(star_wave)), logwave)
        ) + np.log10(1 + visit.vrel / CSPEED)
        q0 = (observed_log - LOGW0) / DLOGW
        pixels = visit.pixel_at_wave(
            star_wave[output_pixels] * (1 + visit.vrel / CSPEED), chip
        )
        if not np.isfinite(pixels).all():
            raise ValueError("Response extends outside visit chip")
        index, weights = sinc_weights(pixels, visit.nres[chip], visit.wave.shape[1])
        if index.min() == 0 or index.max() == visit.wave.shape[1] - 1:
            raise ValueError("Truncated native interpolation stencil")
        unique, inverse = np.unique(index, return_inverse=True)
        cache = getattr(visit, "_calibration_forward", None)
        if cache is None:
            cache = {}
            visit._calibration_forward = cache
        if chip not in cache:
            cache[chip] = CubicSpline(
                np.arange(visit.wave.shape[1]), np.log10(visit.wave[chip])
            )
        forward = cache[chip]
        half = visit.pars[chip, 0] / visit.coordinate_scale[chip] / 2
        a = (forward(unique - half) - LOGW0) / DLOGW
        b = (forward(unique + half) - LOGW0) / DLOGW
        value = edge_profile(
            np.minimum(a, b)[None, :],
            np.maximum(a, b)[None, :],
            np.array([q0]),
            self.fields(np.array([q0])),
            self.horder,
            centred=getattr(self, "centred", False),
            wing_type=getattr(self, "wing_type", GAUSSIAN_WING),
        )[0]
        response = np.sum(weights * value[inverse.reshape(index.shape)], axis=1)
        return response / response.sum()

    def profile(self, lines, shift, derivatives=False):
        """Model profiles of the line windows for a common shift (and their
        derivatives if requested); doublets are the mean of two components.
        """
        center = lines.centers + shift
        fields = self.fields(center)
        first = center - lines.separation / 2
        second = center + lines.separation / 2
        centred = getattr(self, "centred", False)
        wt = getattr(self, "wing_type", GAUSSIAN_WING)
        if not derivatives:
            return 0.5 * (
                edge_profile(lines.lo, lines.hi, first, fields, self.horder, centred=centred, wing_type=wt)
                + edge_profile(lines.lo, lines.hi, second, fields, self.horder, centred=centred, wing_type=wt)
            )
        a, da, ca = edge_profile(lines.lo, lines.hi, first, fields, self.horder, True, centred, wt)
        b, db, cb = edge_profile(lines.lo, lines.hi, second, fields, self.horder, True, centred, wt)
        value = (a + b) / 2
        local = (da + db) / 2
        field_derivative = (
            cheb.chebval(
                (center - self.origin) / self.scale,
                cheb.chebder(self.coefficients.T),
                tensor=True,
            )
            / self.scale
        )
        # For degree zero, chebder returns a zero constant as desired.
        dc = (ca + cb) / 2 + np.sum(local * field_derivative.T[:, None, :], axis=-1)
        design = cheb.chebvander(
            (center - self.origin) / self.scale, self.coefficients.shape[1] - 1
        )
        shared = np.einsum("ijk,il->ijkl", local, design).reshape(
            value.shape[0], value.shape[1], -1
        )
        return value, shared, dc


def project_lines(profile, lines, derivatives=None):
    """Solve line amplitude and linear background exactly, optionally differentiate.

    Exact variable-projection derivatives include the fitted linear nuisance
    parameters. Thus the nonlinear optimizer only handles LSF fields and line
    centers; amplitudes/backgrounds do not increase its parameter dimension.
    """
    inv = np.zeros_like(lines.error, dtype=float)
    np.divide(1.0, lines.error, out=inv, where=lines.valid)
    x = lines.x / max(float(np.max(np.abs(lines.x))), 1.0)
    design = np.stack([profile, np.ones_like(profile), x], axis=-1) * inv[..., None]
    y = np.where(lines.valid, lines.flux, 0.0) * inv
    normal = np.einsum("ijk,ijl->ikl", design, design)
    inverse = np.linalg.inv(normal)
    coefficients = np.einsum("ijk,ik->ij", inverse, np.einsum("ijk,ij->ik", design, y))
    prediction = np.einsum("ijk,ik->ij", design, coefficients)
    residual = prediction - y
    if derivatives is None:
        return (
            residual,
            coefficients,
            (
                coefficients[:, 0, None] * profile
                + coefficients[:, 1, None]
                + coefficients[:, 2, None] * x
            ),
        )
    dp = derivatives * inv[..., None]
    u = coefficients[:, 0, None, None] * dp
    projected = u - np.einsum(
        "ijk,ikl,ilm->ijm", design, inverse, np.einsum("ijk,ijm->ikm", design, u)
    )
    left = np.einsum("ijk,ik->ij", design, inverse[:, :, 0])
    projected -= left[..., None] * np.einsum("ijk,ij->ik", dp, residual)[:, None, :]
    return residual, projected, coefficients


def fit_native_polynomial(
    lines,
    degree=2,
    horder=5,
    max_nfev=160,
    model_factory=None,
    extra_initial=None,
    extra_bounds=None,
    extra_prior=None,
    check_points=None,
    fixed_wing=None,
    centred=False,
    wing_type=GAUSSIAN_WING,
):
    """Fit measured line bins with one shared polynomial LSF and free centers.

    The coordinate units come from LineWindows. The default model is the
    retained wavelength-based NativePolynomialLSF; model_factory supplies the
    direct native-pixel model without changing the optimization machinery.
    Uses only lines marked train. Validation lines are assessed separately by
    fitting their own center/amplitude/background while keeping the LSF fixed.
    Native uncertainties are not rescaled to force chi-square to unity.
    extra_initial/extra_bounds optionally add shared source parameters after
    the instrument coefficients. The custom model's profile Jacobian must
    provide the matching extra columns, before the per-line center derivative.
    extra_prior is an optional (mean,sigma) constraint for one such parameter.
    check_points optionally replaces the grid on which the soft physical-field
    constraints are applied (default: 160 points from the first to the last
    line); pass the grid a later field check uses, so both agree.
    fixed_wing, shape (3, 2), holds the wing at a constant (fraction, sigma in
    native pixels) on each chip instead of fitting it; it needs a native-pixel
    model (:class:`~apogee_drp.utils.pixel_lsf.NativePixelLSF`). Only sigma and
    H3..Horder are then free. centred imposes Gaussian-fit centring through H1
    (:func:`centred_h1`). wing_type is the wing profile: 1 Gaussian (default)
    or 2 Lorentzian (width = half width at half maximum; the wing may then be
    narrower than the core, and is normally held fixed with fixed_wing).
    Its reported linearized error marginalizes over the fitted nuisance values
    within the adopted model; intrinsic-profile/systematic errors are excluded.

    Parameters
    ----------
    lines : LineWindows
        Lines to fit (:func:`load_calibration_windows`).
    degree : int, optional
        Chebyshev degree of each field.  Default 2.
    horder : int, optional
        Highest Hermite order.  Default 5.
    max_nfev : int, optional
        Most function evaluations of the least-squares fit.  Default 160.
    model_factory : callable, optional
        ``model_factory(coefficients, origin, scale, horder, diagnostics)``
        making the model; default :class:`NativePolynomialLSF`.

    Returns
    -------
    model : NativePolynomialLSF
        Fitted model; ``diagnostics`` has the fit statistics.

    Raises
    ------
    RuntimeError
        If the fit does not converge.
    """
    start = time.perf_counter()
    data = lines.select(lines.train)
    origin = float((lines.centers.min() + lines.centers.max()) / 2)
    scale = float(np.ptp(lines.centers) / 2)
    fields = horder + 1  # sigma, H3..Horder, wing fraction, wing sigma
    coefs = np.zeros((fields, degree + 1))
    coefs[0, 0] = 1.1
    coefs[-2, 0] = 0.04
    coefs[-1, 0] = 4.0
    factory = NativePolynomialLSF if model_factory is None else model_factory
    model = factory(coefs, origin, scale, horder, {})
    model.wing_type = check_wing_type(wing_type)
    free = np.ones(coefs.shape, bool)
    if fixed_wing is not None:
        if not hasattr(model, "chip_offsets"):
            raise ValueError("A fixed wing needs a native-pixel model")
        coefs[-2:] = 0.0
        free[-2:] = False
        model.fixed_wing = check_fixed_wing(fixed_wing)
    if centred:
        centred_h1(np.zeros((fields, 1)), horder)  # checks horder
    model.centred = bool(centred)
    full = coefs.copy()
    freeflat = free.ravel()
    ncoefs = int(free.sum())
    extra_initial = np.asarray([] if extra_initial is None else extra_initial, float)
    nextra = len(extra_initial)
    if nextra and extra_bounds is None:
        raise ValueError("Bounds required for extra source parameters")
    if extra_prior is not None:
        if (
            nextra != 1
            or len(extra_prior) != 2
            or not np.isfinite(extra_prior).all()
            or extra_prior[1] <= 0
        ):
            raise ValueError("Source prior must be a finite (mean,positive sigma) pair")
    nshared = ncoefs + nextra
    nline = len(data.centers)
    coverage = lines.provenance.get("files", [])
    qlo = min([lines.centers.min()] + [r["q_min"] for r in coverage if "q_min" in r])
    qhi = max([lines.centers.max()] + [r["q_max"] for r in coverage if "q_max" in r])
    # Constrain the model over complete detector coverage, including regions
    # between the outermost calibration lines and the detector boundaries.
    qcheck = (
        np.linspace(qlo, qhi, 160)
        if check_points is None
        else np.asarray(check_points, float)
    )
    vcheck = cheb.chebvander((qcheck - origin) / scale, degree)
    cache = {}

    def expand(parameters):
        """Full coefficient array from the free parameters."""
        c = full.copy()
        c[free] = parameters[:ncoefs]
        return c

    def evaluate(parameters):
        """Residuals and Jacobian for one parameter vector (cached), including
        the soft constraints that keep the width physical.
        """
        if "x" in cache and np.array_equal(cache["x"], parameters):
            return cache["r"], cache["j"]
        model.coefficients = expand(parameters)
        if nextra:
            model.extra = parameters[ncoefs:nshared]
        shift = parameters[nshared:]
        field = model.fields(qcheck)
        constraint = np.array(
            [field[0] - 0.2, field[-1] - field[0], field[-2], field[-2] - 0.4]
        )
        active = constraint < 0
        active[3] = constraint[3] > 0
        if fixed_wing is not None:
            # Only the core width is fitted; the wing may be narrower than it.
            active[1:] = False
        elif model.wing_type != GAUSSIAN_WING:
            # A Lorentzian's half width may be narrower than the core sigma.
            active[1] = False
        penalty = np.where(active, constraint, 0.0) * 300
        pj = np.zeros((4, len(qcheck), fields, degree + 1))
        pj[0, :, 0] = vcheck
        pj[1, :, 0] = -vcheck
        pj[1, :, -1] = vcheck
        pj[2, :, -2] = vcheck
        pj[3, :, -2] = vcheck
        pj *= active[:, :, None, None] * 300
        if np.any(field[0] <= 0) or np.any(field[-1] <= 0):
            residual = np.full(data.flux.size, 1e4)
            jac = np.zeros((data.flux.size, nshared + nline))
        else:
            profile, shared, center = model.profile(data, shift, True)
            derivative = np.concatenate([shared, center[..., None]], axis=-1)
            residual, derivative, linear = project_lines(profile, data, derivative)
            jac = np.zeros((data.flux.shape[0], data.flux.shape[1], nshared + nline))
            jac[:, :, :ncoefs] = derivative[:, :, : coefs.size][:, :, freeflat]
            jac[:, :, ncoefs:nshared] = derivative[:, :, coefs.size : coefs.size + nextra]
            for i in range(nline):
                jac[i, :, nshared + i] = derivative[i, :, -1]
            jac = jac.reshape(-1, nshared + nline)
            residual = residual.ravel()
        r = np.r_[residual, penalty.ravel()]
        j = np.vstack(
            [
                jac,
                np.column_stack(
                    [
                        pj.reshape(-1, coefs.size)[:, freeflat],
                        np.zeros((penalty.size, nextra + nline)),
                    ]
                ),
            ]
        )
        if extra_prior is not None:
            prior_row = np.zeros((1, nshared + nline))
            prior_row[0, ncoefs] = 1 / extra_prior[1]
            r = np.r_[r, (parameters[ncoefs] - extra_prior[0]) / extra_prior[1]]
            j = np.vstack([j, prior_row])
        cache.update(x=parameters.copy(), r=r, j=j)
        return r, j

    low = np.full_like(coefs, -0.7)
    high = np.full_like(coefs, 0.7)
    low[0], high[0] = -2, 2
    low[0, 0], high[0, 0] = 0.3, 4.0
    low[-1], high[-1] = -10, 10
    low[-1, 0], high[-1, 0] = 0.5, 15.0
    low[-2], high[-2] = -0.4, 0.4
    low, high = low[free], high[free]
    initial = np.r_[coefs[free], extra_initial, np.zeros(nline)]
    result = least_squares(
        lambda x: evaluate(x)[0],
        initial,
        jac=lambda x: evaluate(x)[1],
        bounds=(
            np.r_[low, extra_bounds[0] if nextra else [], np.full(nline, -0.8)],
            np.r_[high, extra_bounds[1] if nextra else [], np.full(nline, 0.8)],
        ),
        x_scale="jac",
        max_nfev=max_nfev,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-7,
    )
    if not result.success:
        raise RuntimeError(result.message)
    model.coefficients = expand(result.x)
    if nextra:
        model.extra = result.x[ncoefs:nshared]
    model.diagnostics = dict(
        nfev=result.nfev,
        seconds=time.perf_counter() - start,
        training_lines=nline,
        degree=degree,
        horder=horder,
        fiber=lines.provenance.get("fiber"),
        message=result.message,
        condition="centers free; "
        + ("H1 Gaussian-centred, H2=0" if centred else "H1=H2=0")
        + ("; wing fixed per chip" if fixed_wing is not None else "")
        + ("; Lorentzian wing" if model.wing_type != GAUSSIAN_WING else ""),
        wing_type=int(model.wing_type),
    )
    if fixed_wing is not None:
        model.diagnostics["fixed_wing"] = np.asarray(model.fixed_wing).tolist()
    if hasattr(data, "source"):
        model.diagnostics["training_centers"] = [
            dict(
                source="fpi" if data.source[i] else "airglow",
                chip=int(data.chip[i]),
                id=int(data.ids[i]),
                initial=float(data.centers[i]),
                shift_pixels=float(result.x[nshared + i]),
                fitted=float(data.centers[i] + result.x[nshared + i]),
            )
            for i in range(nline)
        ]
    if nextra:
        norms = np.linalg.norm(result.jac, axis=0)
        scaled_jac = result.jac / np.maximum(norms, 1e-30)
        singular = np.linalg.svd(scaled_jac, compute_uv=False)
        identifiable = bool(singular[-1] > 1e-8 * singular[0])
        if identifiable:
            covariance = (
                np.linalg.pinv(scaled_jac.T @ scaled_jac, rcond=1e-14)
                / norms[:, None]
                / norms[None, :]
            )
            errors = np.sqrt(
                np.maximum(np.diag(covariance)[ncoefs:nshared], 0)
            ).tolist()
        else:
            errors = [None] * nextra
        model.diagnostics.update(
            extra_parameter_errors=errors, extra_parameters_identifiable=identifiable
        )
    return model


def evaluate_held_out(model, lines):
    """Test an LSF model on the held-out lines.

    Each held-out line (``train`` False) is fit with the model fixed,
    leaving free only its shift (within +-0.8), amplitude and linear
    background.

    Parameters
    ----------
    model : NativePolynomialLSF
        The fitted model.
    lines : LineWindows
        Lines; only those with ``train`` False are used.

    Returns
    -------
    results : list of dict
        Per line: ``chip``, ``id``, ``q`` (center), ``reduced_chisq``,
        ``rms_peak_relative`` (RMS residual / peak), ``shift_pixels`` and
        ``pixels`` (number used).
    predictions : ndarray
        Model of each held-out line.
    data : LineWindows
        The held-out lines.
    """
    data = lines.select(~lines.train)
    results = []
    predictions = []
    for i in range(len(data.centers)):
        line = data.select(np.arange(len(data.centers)) == i)

        def objective(shift):
            r, _, _ = project_lines(model.profile(line, np.array([shift])), line)
            return float(np.sum(r * r))

        optimum = minimize_scalar(
            objective, bounds=(-0.8, 0.8), method="bounded", options={"xatol": 1e-7}
        )
        profile = model.profile(line, np.array([optimum.x]))
        residual, linear, pred = project_lines(profile, line)
        valid = line.valid[0]
        n = int(valid.sum())
        peak = max(float(linear[0, 0] * np.max(profile[0, valid])), 1.0)
        error = (pred[0] - line.flux[0])[valid]
        results.append(
            dict(
                chip=int(line.chip[0]),
                id=int(line.ids[0]),
                q=float(line.centers[0]),
                reduced_chisq=float(np.sum(residual * residual) / max(n - 4, 1)),
                rms_peak_relative=float(np.sqrt(np.mean(error**2)) / peak),
                shift_pixels=float(optimum.x),
                pixels=n,
            )
        )
        predictions.append(pred[0])
    return results, np.array(predictions), data
