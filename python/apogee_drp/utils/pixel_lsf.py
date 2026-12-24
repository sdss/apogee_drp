"""Joint native-pixel Gauss--Hermite calibration across three detectors.

The profile variable, widths and integration bins are native pixels. A chip's
measured wavelength-solution offset joins its pixel centers to the common
coordinate X = pixel + chip_offset, as in APLSF fitmethod=3. Exporting each
chip's standard packed vector only changes Xoffset; no wavelength projection
or refit is involved.
"""

from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from astropy.io import fits

from .calibration_lsf import (
    centre_terms,
    NativePolynomialLSF,
    LineWindows,
    LOGW0,
    DLOGW,
    edge_profile,
    fit_native_polynomial,
)
from .lsf_parameters import pack_parameters, GAUSSIAN_WING, check_wing_type
from .apstar_lsf import evaluate_apogee_gh


@dataclass
class NativePixelLSF(NativePolynomialLSF):
    """One shared pixel-based GH solution for one fiber.

    Parameters
    ----------
    coefficients : ndarray
        Chebyshev coefficients of sigma, H3..Horder, wing area and wing sigma.
        Widths are in native pixels; H1 and H2 are fixed at zero.
    origin, scale : float
        Conditioning of common native pixel X before evaluating polynomials.
    chip_offsets : ndarray, shape (3,)
        Measured offsets defining X = native pixel + offset for chips a/b/c.
        They affect polynomial variation only, not the local profile offset.
    npix : int
        Number of pixels in the native calibration detector arrays.
    centred : bool
        If true, H1 is not zero but set from H3 and H5 so that the core's
        Gaussian-fit centre is zero (see
        :func:`~apogee_drp.utils.calibration_lsf.centred_h1`).
    fixed_wing : ndarray, shape (3, 2), or None
        Per-chip constant (wing fraction, wing width in native pixels). When
        given, it replaces the wing rows of the coefficients, which are zero.
    wing_type : int
        Wing profile (packed ``Wproftype``): 1 Gaussian (width = sigma) or 2
        Lorentzian (width = half width at half maximum).
    """

    chip_offsets: np.ndarray = field(default_factory=lambda: np.zeros(3))
    npix: int = 2048
    centred: bool = False
    fixed_wing: object = None
    wing_type: int = GAUSSIAN_WING

    def chip_of(self, x):
        """Chip index (0-2) of common coordinates X: the chip whose pixel
        range is nearest.
        """
        x = np.asarray(x, float)
        offsets = np.asarray(self.chip_offsets, float)
        middle = offsets + (self.npix - 1) / 2
        return np.argmin(np.abs(x[..., None] - middle), axis=-1)

    def fields(self, centers):
        """LSF fields at the given line centres, with the fixed wing if any."""
        values = super().fields(centers)
        if self.fixed_wing is not None:
            w = np.asarray(self.fixed_wing, float)
            chip = self.chip_of(centers)
            values = np.array(values, float, copy=True)
            values[-2] = w[chip, 0]
            values[-1] = w[chip, 1]
        return values

    def parameters(self, chip, pixel_scale=1.0, binsize=1.0):
        """Export exact standard APOGEE GH coefficients for a detector chip.

        pixel_scale is target coordinate pixels per original native pixel.
        Sigma and wing sigma scale with this factor; the polynomial argument
        and Xoffset transform algebraically. binsize is in target pixels.
        """
        if not 0 <= int(chip) < 3 or pixel_scale <= 0 or binsize <= 0:
            raise ValueError("Require chip 0..2 and positive pixel_scale/binsize")
        power = np.zeros_like(self.coefficients)
        for i, row in enumerate(self.coefficients):
            converted = cheb.cheb2poly(row)
            power[i, : len(converted)] = converted
        power /= (self.scale * pixel_scale) ** np.arange(power.shape[1])[None, :]
        power[0] *= pixel_scale
        power[-1] *= pixel_scale
        gh = np.zeros((self.horder + 1, power.shape[1]))
        gh[0] = power[0]
        for m in range(3, self.horder + 1):
            gh[m] = power[m - 2]
        if self.centred:
            gh[1] = sum(c * power[m - 2] for m, c in centre_terms(self.horder))
        wings = power[-2:]
        if self.fixed_wing is not None:
            w = np.asarray(self.fixed_wing, float)[int(chip)]
            wings = np.zeros((2, 1))
            wings[0, 0] = w[0]
            wings[1, 0] = w[1] * pixel_scale
        order = lambda rows: np.array(
            [np.flatnonzero(r)[-1] if np.any(r) else 0 for r in rows]
        )
        return pack_parameters(
            dict(
                binsize=float(binsize),
                Xoffset=(float(self.chip_offsets[chip]) - self.origin) * pixel_scale,
                Horder=self.horder,
                Porder=order(gh),
                GHcoefs=gh,
                Wproftype=check_wing_type(self.wing_type),
                nWpar=2,
                WPorder=order(wings),
                Wcoefs=wings,
            )
        )

    def native_profiles(self, centers, offsets, chip):
        """Evaluate the unchanged standard pixel-coordinate GH profile."""
        return evaluate_apogee_gh(offsets, centers, self.parameters(chip))

    def profile(self, lines, shift, derivatives=False):
        """Integrate measured pixel bins, including known pixel-space doublets.

        Each component evaluates polynomial fields at its own center, matching
        separate calls to the standard GH evaluator. Fitted line centers are
        nuisance parameters in native pixels, independent of the LSF widths.
        """
        centers = lines.centers + shift
        pieces = []
        shared = []
        dc = []
        degree = self.coefficients.shape[1] - 1
        for component in (-0.5, 0.5):
            center = centers + component * lines.separation
            fields = self.fields(center)
            if not derivatives:
                pieces.append(
                    edge_profile(
                        lines.lo, lines.hi, center, fields, self.horder,
                        centred=self.centred, wing_type=self.wing_type,
                    )
                )
                continue
            value, local, center_derivative = edge_profile(
                lines.lo, lines.hi, center, fields, self.horder, True, self.centred,
                self.wing_type,
            )
            derivative = (
                cheb.chebval(
                    (center - self.origin) / self.scale,
                    cheb.chebder(self.coefficients.T),
                )
                / self.scale
            )
            design = cheb.chebvander((center - self.origin) / self.scale, degree)
            pieces.append(value)
            shared.append(
                np.einsum("ijk,il->ijkl", local, design).reshape(
                    value.shape[0], value.shape[1], -1
                )
            )
            dc.append(
                center_derivative + np.sum(local * derivative.T[:, None, :], axis=-1)
            )
        value = 0.5 * (pieces[0] + pieces[1])
        if not derivatives:
            return value
        return value, 0.5 * (shared[0] + shared[1]), 0.5 * (dc[0] + dc[1])

    def visit_response(self, visit, star_wave, center, output_pixels, chip):
        """Propagate standard native pixel GH coefficients through visit sinc.

        The existing visit convention supplies the native integration width.
        Dither-combined calibration coordinates are handled by exact parameter
        scaling, not by fitting profiles in a wavelength coordinate.
        """
        from copy import copy

        scale = visit.coordinate_scale[chip] * visit.wave.shape[1] / self.npix
        response_visit = copy(visit)
        # response() uses only this chip's vector; preserve the other rows.
        packed = self.parameters(chip, pixel_scale=scale, binsize=visit.pars[chip, 0])
        response_visit.pars = [np.asarray(p) for p in visit.pars]
        response_visit.pars[chip] = packed
        return response_visit.response(star_wave, center, output_pixels, chip)

    def save(self, filename, overwrite=False):
        """Save an explicitly identified native-pixel model without pickle."""
        with open(filename, "wb" if overwrite else "xb") as stream:
            np.savez(
                stream,
                format_version=2,
                coordinate="native_pixel",
                coefficients=self.coefficients,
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
        """Load pixel-native NPZ, rejecting wavelength-native files."""
        with np.load(filename, allow_pickle=False) as data:
            if (
                int(data["format_version"]) != 2
                or str(data["coordinate"]) != "native_pixel"
            ):
                raise ValueError("Not a native pixel LSF model")
            return cls(
                data["coefficients"].copy(),
                float(data["origin"]),
                float(data["scale"]),
                int(data["horder"]),
                json.loads(str(data["diagnostics"])),
                data["chip_offsets"].copy(),
                int(data["npix"]),
                bool(data["centred"]) if "centred" in data else False,
                data["fixed_wing"].copy()
                if "fixed_wing" in data and data["fixed_wing"].size
                else None,
                check_wing_type(int(data["wing_type"])) if "wing_type" in data
                else GAUSSIAN_WING,
            )


def pixel_line_windows(lines, files, fiber, chip_offsets=None):
    """Convert line windows from wavelength to detector pixel coordinates.

    Wavelength is used only for identifying catalog lines and their doublet
    separation. The fitted GH profile and coefficient variations use pixels.
    Measured chip offsets come from the first wavelength-solution coefficient,
    matching the historical APLSF global-pixel fit. Explicit offsets can be
    supplied for alternate input formats; offsets are never guessed from gaps.

    Parameters
    ----------
    lines : LineWindows
        From :func:`~apogee_drp.utils.calibration_lsf.load_calibration_windows`.
    files : sequence of str
        The three ap1D files.
    fiber : int
        Fiber ID.
    chip_offsets : array-like, shape (3,), optional
        Pixel offsets of chips a, b, c in the common coordinate
        X = pixel + offset.  Default: from the wavelength solutions.

    Returns
    -------
    pixel_lines : LineWindows
        Same lines in pixel coordinates.
    offsets : ndarray, shape (3,)
        Chip offsets used.
    npix : int
        Pixels per chip.
    """
    wave = []
    offsets = []
    for chip, path in enumerate(files):
        with fits.open(path) as h:
            # An ap1D file (HDU 4) or an apWave file (WAVELENGTH extension).
            hdu = h["WAVELENGTH"] if "WAVELENGTH" in h else h[4]
            w = np.array(hdu.data[300 - int(fiber)], float)
            wave.append(w)
            if chip_offsets is None:
                if len(h) < 6 or h[5].data is None:
                    raise ValueError(
                        "Native pixel global fit requires measured chip offsets or ap1D wavelength coefficients"
                    )
                co = np.asarray(h[5].data)
                if co.shape == (14, 300):
                    offsets.append(float(co[0, 300 - int(fiber)]))
                elif co.shape == (300, 14):
                    offsets.append(float(co[300 - int(fiber), 0]))
                else:
                    raise ValueError("Expected 14 wavelength coefficients per fiber")
    if chip_offsets is not None:
        offsets = list(np.asarray(chip_offsets, float))
    offsets = np.asarray(offsets, float)
    if offsets.shape != (3,) or not np.isfinite(offsets).all():
        raise ValueError("Require three finite native chip offsets")
    n = len(wave[0])
    if any(len(w) != n for w in wave):
        raise ValueError("Native chips must have equal pixel counts")
    centers = np.empty_like(lines.centers)
    sep = np.empty_like(lines.separation)
    for chip, w in enumerate(wave):
        forward = CubicSpline(np.arange(n), (np.log10(w) - LOGW0) / DLOGW)
        for i in np.flatnonzero(lines.chip == chip):
            inv = lambda q: brentq(
                lambda p: float(forward(p) - q), 0, n - 1, xtol=1e-11
            )
            p = inv(lines.centers[i])
            centers[i] = p + offsets[chip]
            sep[i] = abs(
                inv(lines.centers[i] + lines.separation[i] / 2)
                - inv(lines.centers[i] - lines.separation[i] / 2)
            )
    # x is the original observed integer sample minus its catalog center.
    # Recovering centers above inverts the same forward mapping to high precision.
    lo = centers[:, None] + lines.x - 0.5
    hi = lo + 1
    provenance = dict(
        lines.provenance,
        coordinate="native_pixel",
        chip_offsets=offsets.tolist(),
        npix=n,
        files=[
            dict(
                path=str(path), q_min=float(offsets[c]), q_max=float(offsets[c] + n - 1)
            )
            for c, path in enumerate(files)
        ],
    )
    result = LineWindows(
        lo,
        hi,
        lines.flux.copy(),
        lines.error.copy(),
        lines.valid.copy(),
        centers,
        sep,
        lines.chip.copy(),
        lines.ids.copy(),
        lines.train.copy(),
        lines.x.copy(),
        provenance,
    )
    return result, offsets, n


def fit_native_pixel(
    lines, files, fiber, degree=3, horder=5, chip_offsets=None, max_nfev=160,
    fixed_wing=None, centred=False, wing_type=GAUSSIAN_WING,
):
    """Fit the LSF of one fiber in pixel coordinates on all three chips at once.

    The fields of the Gauss-Hermite model are Chebyshev polynomials of
    X = pixel + chip offset, shared by the three chips (as IDL APLSF
    ``fitmethod=3``).

    Parameters
    ----------
    lines : LineWindows
        Lines in wavelength coordinates.
    files : sequence of str
        The three ap1D files.
    fiber : int
        Fiber ID.
    degree : int, optional
        Polynomial degree of each field.  Default 3.
    horder : int, optional
        Highest Hermite order.  Default 5.
    chip_offsets : array-like, shape (3,), optional
        Chip offsets; default from the wavelength solutions.
    max_nfev : int, optional
        Most function evaluations.  Default 160.
    fixed_wing : array, shape (3, 2), optional
        Per-chip constant (wing fraction, wing sigma); only the core is fitted.
    centred : bool, optional
        Gaussian-fit centring through H1.  Default False.
    wing_type : int, optional
        Wing profile: 1 Gaussian (default) or 2 Lorentzian.

    Returns
    -------
    model : NativePixelLSF
    pixel_lines : LineWindows
        The lines in pixel coordinates.

    Raises
    ------
    RuntimeError
        If the fit does not converge.
    """
    pixel, offsets, npix = pixel_line_windows(lines, files, fiber, chip_offsets)
    factory = lambda *args: NativePixelLSF(*args, chip_offsets=offsets, npix=npix)
    model = fit_native_polynomial(
        pixel, degree=degree, horder=horder, max_nfev=max_nfev, model_factory=factory,
        fixed_wing=fixed_wing, centred=centred, wing_type=wing_type,
    )
    model.diagnostics.update(
        coordinate="native_pixel", chip_offsets=offsets.tolist(), npix=npix
    )
    return model, pixel
