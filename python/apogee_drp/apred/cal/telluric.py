"""Build the APOGEE telluric model calibration (apTelluric).

Python version of IDL ``mktelluric.pro``/``aptelluric_convolve.pro``.  The
telluric correction of science spectra (in ap1dvisit) fits a combination
of CH4, CO2 and H2O absorption models, each on a grid of airmass and scale
(column amount).  The models are at high resolution, so this module puts
them on each fiber's wavelength grid and convolves them with the fiber's
LSF ahead of time.  An apTelluric is named ``<waveid>-<lsfid>``: one for
every wavelength solution (usually a night's DailyWave) and LSF pair.
``makecal --telluric <waveid>-<lsfid>`` calls :func:`build_telluric`.

What :func:`build_telluric` does
--------------------------------
1. Checks the wavelength solution and LSF exist, and reads the telluric
   model grids (:func:`load_telluric_models`).
2. For each chip, and each fiber:

   a. samples the fiber's wavelength solution on a finer grid,
      ``oversample`` (2) points per pixel, extended ``extend`` (20)
      pixels past each end (:func:`oversampled_wavelength`);
   b. convolves every model with the fiber's LSF on that grid: with the
      full Gauss-Hermite LSF, computed on a finer internal grid
      (``compute_oversample``, 10) for accuracy
      (:func:`convolve_gauss_hermite_models`), or with the LSF's Gaussian
      approximation (:func:`convolve_telluric_models`).

3. Writes apTelluric-<chip>-<waveid>-<lsfid> and the marker file
   apTelluric-<waveid>-<lsfid>.dat.

``compute_oversample=2`` reproduces IDL; the default of 10 is more
accurate (the IDL products carry a sampling error of up to a few percent
of the line depth).

Example
-------
>>> from apogee_drp.apred.cal.telluric import build_telluric
>>> build_telluric("61398-53780015", apred="daily",   # doctest: +SKIP
...                telescope="apo25m")
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.interpolate import CubicSpline, interp1d
from scipy.ndimage import gaussian_filter1d

from ... import datamodel as dm
from ...utils import apload
from ...datamodel.products import file_is_complete
from .utils import product_build_lock

CHIPS = ("a", "b", "c")
SPECIES = ("CH4", "CO2", "H2O")

__all__ = [
    "build_telluric", "convolve_gauss_hermite_models",
    "convolve_telluric_models", "load_telluric_models",
    "oversampled_wavelength", "parse_telluric_id",
]


def parse_telluric_id(tellid):
    """Split a telluric calibration ID into its wave and LSF IDs.

    Parameters
    ----------
    tellid : str or int
        Telluric ID of the form ``"<waveid>-<lsfid>"``, e.g.
        ``"61381-40030031"``.  The wave ID is an MJD (a daily wavelength
        solution) or an exposure number (a wave or multiwave solution).

    Returns
    -------
    waveid : int
        Wavelength calibration ID.
    lsfid : int
        LSF calibration ID.

    Raises
    ------
    ValueError
        If ``tellid`` is not two positive integers separated by ``-``.

    Examples
    --------
    >>> parse_telluric_id("61381-40030031")
    (61381, 40030031)
    """
    name = str(tellid).strip()
    parts = name.split("-")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(
            f"Telluric ID must be '<waveid>-<lsfid>', got {tellid!r}")
    waveid, lsfid = map(int, parts)
    if waveid <= 0 or lsfid <= 0:
        raise ValueError("waveid and lsfid must be positive")
    return waveid, lsfid


def _default_model_directory():
    """Directory of the telluric model grids: $APOGEE_DRP_DIR/data/telluric,
    else the copy next to the package.
    """
    environment = os.environ.get("APOGEE_DRP_DIR")
    if environment:
        candidate = Path(environment) / "data" / "telluric"
        if candidate.is_dir():
            return candidate
    return Path(__file__).resolve().parents[4] / "data" / "telluric"


def load_telluric_models(model_directory=None):
    """Read the high-resolution CH4, CO2 and H2O telluric model grids.

    Each species is a FITS file ``<species>.fits`` holding a 3-D grid,
    numpy shape (nscale, nair, nwave), with a linear wavelength axis
    (CRVAL1, CDELT1, in Angstroms), airmass axis (CRVAL2, CDELT2) and
    scale axis (CRVAL3, CDELT3).  All three must use the same grids.

    Parameters
    ----------
    model_directory : str or Path, optional
        Directory of the files.  Default ``$APOGEE_DRP_DIR/data/telluric``
        if it exists, otherwise ``data/telluric`` in the package checkout.

    Returns
    -------
    wavelength : ndarray, shape (nwave,)
        Model wavelengths in Angstroms.
    models : ndarray, shape (3, nair, nscale, nwave)
        Transmission of CH4, CO2 and H2O (in that order) at each airmass
        and scale.
    metadata : dict
        ``air0``, ``dair``, ``nair`` (airmass grid) and ``scale0``,
        ``dscale``, ``nscale`` (scale grid).

    Raises
    ------
    FileNotFoundError
        If a species file is missing.
    ValueError
        If a grid is not 3-D or the species use different grids.
    """
    directory = (_default_model_directory() if model_directory is None
                 else Path(model_directory))
    grids, wavelength, metadata = [], None, None
    for species in SPECIES:
        filename = directory / f"{species}.fits"
        if not filename.is_file():
            raise FileNotFoundError(f"Telluric model not found: {filename}")
        data, header = fits.getdata(filename, 0, header=True)
        data = np.asarray(data, dtype=float)
        if data.ndim != 3:
            raise ValueError(f"{filename} must contain a 3-D model grid")
        nscale, nair, nwave = data.shape
        wave = (float(header["CRVAL1"]) +
                np.arange(nwave, dtype=float) * float(header["CDELT1"]))
        if wavelength is not None and not np.array_equal(wave, wavelength):
            raise ValueError("telluric species use inconsistent wavelength grids")
        wavelength = wave
        current = {
            "air0": float(header.get("CRVAL2", 1.0)),
            "dair": float(header.get("CDELT2", 1.0)),
            "scale0": float(header.get("CRVAL3", 1.0)),
            "dscale": float(header.get("CDELT3", 1.0)),
            "nair": nair, "nscale": nscale,
        }
        if metadata is not None and current != metadata:
            raise ValueError("telluric species use inconsistent air/scale grids")
        metadata = current
        grids.append(data.transpose(1, 0, 2))
    return wavelength, np.asarray(grids), metadata


def oversampled_wavelength(pixel_wavelength, *, oversample=2, extend=20):
    """Sample a fiber's wavelength solution on a finer pixel grid.

    As in IDL ``aptelluric_convolve``, the telluric models are stored at
    ``oversample`` points per detector pixel, extended ``extend`` pixels
    past each end of the detector so that later shifts do not run off the
    edge.  Wavelengths are linearly interpolated between pixels and
    extrapolated past the ends.

    Parameters
    ----------
    pixel_wavelength : array-like, shape (npix,)
        Wavelength of each detector pixel of one fiber (finite).
    oversample : int, optional, keyword-only
        Samples per pixel.  Default 2.
    extend : int, optional, keyword-only
        Pixels added at each end.  Default 20.

    Returns
    -------
    fine_pixel : ndarray, shape (oversample*(npix+2*extend),)
        Pixel coordinate of each sample: -extend, -extend+1/oversample,
        ..., npix+extend-1/oversample.
    fine_wavelength : ndarray, same shape
        Wavelength at each sample.

    Raises
    ------
    ValueError
        If the input is not a finite 1-D array of at least 2 values, or
        ``oversample`` / ``extend`` are invalid.

    Examples
    --------
    >>> import numpy as np
    >>> pix, wave = oversampled_wavelength(np.array([15000.0, 15000.2, 15000.4]),
    ...                                    extend=1)
    >>> pix
    array([-1. , -0.5,  0. ,  0.5,  1. ,  1.5,  2. ,  2.5,  3. ,  3.5])
    """
    values = np.asarray(pixel_wavelength, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("pixel_wavelength must be a finite one-dimensional array")
    if int(oversample) != oversample or int(oversample) <= 0:
        raise ValueError("oversample must be a positive integer")
    if int(extend) != extend or int(extend) < 0:
        raise ValueError("extend must be a nonnegative integer")
    oversample, extend = int(oversample), int(extend)
    fine_pixel = np.arange(
        oversample * (values.size + 2 * extend), dtype=float) / oversample - extend
    interpolation = interp1d(
        np.arange(values.size, dtype=float), values, kind="linear",
        bounds_error=False, fill_value="extrapolate", assume_sorted=True)
    return fine_pixel, np.asarray(interpolation(fine_pixel), float)


def _lsf_sigmas(lsf_array):
    """Gaussian-equivalent sigma (pixels) of each fiber and pixel from an LSF
    array [offset, fiber, pixel].
    """
    array = np.asarray(lsf_array, dtype=float)
    if array.ndim != 3:
        raise ValueError("LSF array must have [offset,fiber,pixel] dimensions")
    weights = np.maximum(array, 0)
    total = weights.sum(axis=0)
    if np.any(total <= 0):
        raise ValueError("LSF array contains an unnormalized fiber/pixel")
    offsets = np.arange(array.shape[0], dtype=float) - array.shape[0] // 2
    variance = ((weights * offsets[:, None, None] ** 2).sum(axis=0) / total)
    sigma = np.sqrt(np.maximum(variance, 0))
    result = np.nanmedian(sigma, axis=1)
    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError("could not determine positive LSF widths")
    return result


def convolve_telluric_models(model_wave, models, target_wave, lsf_array,
                              *, oversample=2):
    """Convolve the telluric models with a Gaussian LSF for every fiber.

    The simple method, used by :func:`build_telluric` when the LSF is not
    a Gauss-Hermite LSF.  Each fiber's LSF is reduced to one Gaussian
    sigma: the median over pixels of the second moment of its LSF ARRAY.
    The models are interpolated onto the fiber's wavelengths and smoothed
    with that Gaussian.

    Parameters
    ----------
    model_wave : array-like, shape (nwave,)
        Model wavelengths (:func:`load_telluric_models`).
    models : array-like, shape (3, nair, nscale, nwave)
        Model grids (:func:`load_telluric_models`).
    target_wave : array-like, shape (nsample,) or (nfiber, nsample)
        Wavelengths to put the models on, e.g. from
        :func:`oversampled_wavelength`; one row per fiber, or one row
        shared by all fibers.
    lsf_array : array-like, shape (noffset, nfiber, npix)
        LSF ARRAY of an apLSF file.  Each fiber/pixel must have positive
        total.
    oversample : int, optional, keyword-only
        Samples per pixel in ``target_wave``, to convert the sigma from
        pixels to samples.  Default 2.

    Returns
    -------
    convolved : ndarray of float32, shape (nair, nscale, 3, nfiber, nsample)
        Convolved transmission of each species.

    Raises
    ------
    ValueError
        If the shapes are inconsistent or the LSF widths cannot be found.
    """
    model_wave = np.asarray(model_wave, float)
    models = np.asarray(models, float)
    target_wave = np.asarray(target_wave, float)
    if model_wave.ndim != 1 or target_wave.ndim not in (1, 2):
        raise ValueError(
            "model_wave must be one-dimensional and target_wave one- or "
            "two-dimensional")
    if models.ndim != 4 or models.shape[0] != 3 or models.shape[-1] != len(model_wave):
        raise ValueError("models must have [3,air,scale,wavelength] dimensions")
    sigmas = _lsf_sigmas(lsf_array) * float(oversample)
    if target_wave.ndim == 1:
        target_wave = np.broadcast_to(target_wave, (len(sigmas), target_wave.size))
    if target_wave.shape[0] != len(sigmas):
        raise ValueError("target_wave and LSF must contain the same fibers")
    output = np.empty((models.shape[1], models.shape[2], 3,
                       len(sigmas), target_wave.shape[1]), dtype=np.float32)
    for fiber, sigma in enumerate(sigmas):
        interpolated = _interpolate_models(
            model_wave, models, target_wave[fiber])
        for species in range(3):
            for air in range(models.shape[1]):
                for scale in range(models.shape[2]):
                    output[air, scale, species, fiber] = gaussian_filter1d(
                        interpolated[species, air, scale], sigma=sigma,
                        mode="nearest", truncate=7.0)
    return output


def _validate_model_grids(model_wave, models, target_wave):
    """Check the model grids [species, ..., wavelength] against the model and
    target wavelength vectors.
    """
    model_wave = np.asarray(model_wave, dtype=float)
    models = np.asarray(models, dtype=float)
    target_wave = np.asarray(target_wave, dtype=float)
    if model_wave.ndim != 1 or target_wave.ndim != 1:
        raise ValueError("model_wave and target_wave must be one-dimensional")
    if (models.ndim != 4 or models.shape[0] != len(SPECIES) or
            models.shape[-1] != model_wave.size):
        raise ValueError(
            "models must have [3,air,scale,wavelength] dimensions")
    if (model_wave.size < 2 or target_wave.size < 2 or
            not np.all(np.isfinite(model_wave)) or
            not np.all(np.isfinite(target_wave))):
        raise ValueError("wavelength grids must be finite and nonempty")
    return model_wave, models, target_wave


def _interpolate_models(model_wave, models, target_wave):
    """Interpolate every atmosphere model onto one detector wavelength grid."""
    model_wave, models, target_wave = _validate_model_grids(
        model_wave, models, target_wave)
    order = np.argsort(model_wave)
    source_wave = model_wave[order]
    flat = models.reshape(-1, model_wave.size)[:, order]
    # IDL aptelluric_convolve uses SPLINE() here; linear interpolation of the
    # 0.1 A model changes deep-line depths by ~1-2%.
    spline = CubicSpline(source_wave, flat, axis=1, bc_type="natural",
                         extrapolate=False)
    inside = np.clip(target_wave, source_wave[0], source_wave[-1])
    result = spline(inside)
    return result.reshape(models.shape[:-1] + (target_wave.size,))


def _normalize_lsf_parameters(parameters):
    """Return LSF parameters as ``[fiber,parameter]``."""
    array = np.asarray(parameters, dtype=float)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError("LSF parameters must be one- or two-dimensional")

    def valid_vector(vector):
        """True if a column looks like a valid Gauss-Hermite LSF parameter
        vector (orders and lengths consistent).
        """
        try:
            horder = int(vector[2])
            if horder < 0 or horder > 20 or vector[2] != horder:
                return False
            porder = vector[3:4 + horder].astype(int)
            if len(porder) != horder + 1 or np.any(porder < 0):
                return False
            wing = 4 + horder + int(np.sum(porder + 1))
            nwpar = int(vector[wing + 1])
            wporder = vector[wing + 2:wing + 2 + nwpar].astype(int)
            expected = wing + 2 + nwpar + int(np.sum(wporder + 1))
            return nwpar >= 0 and expected == len(vector)
        except (IndexError, TypeError, ValueError, OverflowError):
            return False

    row_valid = valid_vector(array[0])
    column_valid = valid_vector(array[:, 0])
    if column_valid and not row_valid:
        array = array.T
    elif not row_valid:
        raise ValueError("could not identify LSF parameter-vector orientation")
    if array.shape[1] < 10:
        raise ValueError("LSF parameter vectors are incomplete")
    if not np.all(np.isfinite(array)):
        raise ValueError("LSF parameters must be finite")
    return array


def _apply_position_dependent_lsf(spectra, profiles):
    """Convolve spectra with profiles varying at every output sample."""
    spectra = np.asarray(spectra, dtype=float)
    profiles = np.asarray(profiles, dtype=float)
    if spectra.ndim != 2:
        raise ValueError("spectra must have [model,wavelength] dimensions")
    if profiles.ndim != 2 or profiles.shape[0] != spectra.shape[1]:
        raise ValueError("profiles must have [wavelength,offset] dimensions")

    # Scatter each input sample k with its own LSF, as IDL aptelluric_convolve:
    #   out[k-half+j] += profile[k, j] * spectrum[k],  half <= k < n-half.
    # A gather (out[k] = sum_j profile[k, j] * spectrum[k-half+j]) applies the
    # LSF mirrored, which is wrong for the asymmetric Gauss-Hermite LSF.
    half = profiles.shape[1] // 2
    n = spectra.shape[1]
    if n <= 2 * half:
        raise ValueError("spectra are shorter than the LSF kernel")
    output = np.zeros_like(spectra)
    source = spectra[:, half:n - half]
    for index in range(profiles.shape[1]):
        output[:, index:index + n - 2 * half] += (
            source * profiles[half:n - half, index])
    return output


def convolve_gauss_hermite_models(
        model_wave, models, target_wave, fine_pixel, lsf_parameters, *,
        oversample=2, kernel_half_width=7, compute_oversample=10):
    """Convolve the telluric models with the full Gauss-Hermite LSF.

    Unlike :func:`convolve_telluric_models`, this keeps the Hermite terms,
    the wings and the change of the LSF along the detector.

    For each fiber, the models are interpolated onto a grid of
    ``compute_oversample`` samples per pixel, convolved with the LSF
    evaluated at each output sample (:func:`~.lsf.evaluate_gauss_hermite_lsf`,
    out to ``kernel_half_width`` pixels), and then sampled at the output
    grid (``oversample`` per pixel).

    IDL ``aptelluric_convolve`` computes on the 0.5-pixel output grid
    itself (``compute_oversample=oversample``).  That point-samples the
    0.1 A model every ~0.15 A and changes the depths of deep lines by ~1%
    (median) and 2.5% (99th percentile).  After convolution the spectrum
    is smooth (LSF FWHM ~2 pixels), so sampling it at 0.5 pixel loses
    nothing.

    Parameters
    ----------
    model_wave : array-like, shape (nwave,)
        Model wavelengths (:func:`load_telluric_models`).
    models : array-like, shape (3, nair, nscale, nwave)
        Model grids (:func:`load_telluric_models`).
    target_wave : array-like, shape (nsample,) or (nfiber, nsample)
        Output wavelengths, from :func:`oversampled_wavelength`.
    fine_pixel : array-like, same shape as ``target_wave`` or (nsample,)
        Detector pixel coordinate of each output sample, from
        :func:`oversampled_wavelength`.
    lsf_parameters : array-like, shape (nfiber, nparam) or (nparam, nfiber)
        ``LSF_GH`` parameter vectors of the fibers (LSFPARS of an apLSF
        file, either orientation).
    oversample : int, optional, keyword-only
        Output samples per pixel.  Default 2.
    kernel_half_width : int, optional, keyword-only
        Half-width of the LSF kernel in pixels.  Default 7.
    compute_oversample : int, optional, keyword-only
        Samples per pixel used for the convolution.  Must be a multiple
        of ``oversample``.  Default 10.

    Returns
    -------
    convolved : ndarray of float32, shape (nair, nscale, 3, nfiber, nsample)
        Convolved transmission of each species.

    Raises
    ------
    ValueError
        If the inputs are inconsistent or an option is invalid.
    """
    from .lsf import evaluate_gauss_hermite_lsf

    model_wave = np.asarray(model_wave, dtype=float)
    models = np.asarray(models, dtype=float)
    target_wave = np.asarray(target_wave, dtype=float)
    if target_wave.ndim == 1:
        target_wave = target_wave[None, :]
    if target_wave.ndim != 2:
        raise ValueError("target_wave must be one- or two-dimensional")
    _validate_model_grids(model_wave, models, target_wave[0])
    fine_pixel = np.asarray(fine_pixel, dtype=float)
    if fine_pixel.ndim == 1:
        fine_pixel = np.broadcast_to(fine_pixel, target_wave.shape)
    if (fine_pixel.shape != target_wave.shape or
            not np.all(np.isfinite(fine_pixel)) or
            not np.all(np.isfinite(target_wave))):
        raise ValueError("fine_pixel must match target_wave")
    if int(oversample) != oversample or int(oversample) <= 0:
        raise ValueError("oversample must be a positive integer")
    if int(kernel_half_width) != kernel_half_width or kernel_half_width <= 0:
        raise ValueError("kernel_half_width must be a positive integer")
    oversample = int(oversample)
    if (int(compute_oversample) != compute_oversample or
            compute_oversample < oversample or compute_oversample % oversample):
        raise ValueError("compute_oversample must be a multiple of oversample")
    factor = int(compute_oversample) // oversample
    parameters = _normalize_lsf_parameters(lsf_parameters)
    if target_wave.shape[0] == 1 and parameters.shape[0] > 1:
        target_wave = np.broadcast_to(
            target_wave, (parameters.shape[0], target_wave.shape[1]))
        fine_pixel = np.broadcast_to(fine_pixel, target_wave.shape)
    if target_wave.shape[0] != parameters.shape[0]:
        raise ValueError(
            "target_wave and LSF parameters must contain the same fibers")

    half = int(kernel_half_width) * oversample * factor
    sample_offsets = np.arange(-half, half + 1, dtype=float)
    detector_offsets = sample_offsets / (oversample * factor)
    nout = target_wave.shape[1]
    ncomp = (nout - 1) * factor + 1
    # output sample m is compute sample m*factor
    nearest = np.minimum(np.rint(np.arange(ncomp) / factor).astype(int), nout - 1)
    output = np.empty(
        models.shape[1:3] + (len(SPECIES), parameters.shape[0],
                             target_wave.shape[1]),
        dtype=np.float32)
    for fiber, vector in enumerate(parameters):
        outpix = fine_pixel[fiber]
        comppix = outpix[0] + np.arange(ncomp) * (
            (outpix[-1] - outpix[0]) / (ncomp - 1))
        # target_wave is piecewise linear between detector pixels, which lie on
        # the output grid, so linear interpolation onto the finer grid is exact.
        compwave = np.interp(comppix, outpix, target_wave[fiber])
        interpolated = _interpolate_models(model_wave, models, compwave)
        flat = interpolated.reshape(-1, ncomp)
        # The LSF changes negligibly over half a pixel: evaluate it at the
        # output samples and use the nearest one for each compute sample.
        profiles = evaluate_gauss_hermite_lsf(
            vector, outpix, detector_offsets,
            positive=True, normalize=True)[nearest]
        convolved = _apply_position_dependent_lsf(flat, profiles)[:, ::factor]
        shaped = convolved.reshape(
            len(SPECIES), models.shape[1], models.shape[2],
            target_wave.shape[1])
        output[:, :, :, fiber] = shaped.transpose(1, 2, 0, 3)
    return output


def _load_wave_grid(filename):
    """Read the wavelength image of an apWave file through the datamodel.

    Parameters
    ----------
    filename : str or Path

    Returns
    -------
    numpy.ndarray
        Wavelengths as [fiber, pixel]; a 1-D array becomes one row.

    Raises
    ------
    ValueError
        If the file has no wavelengths or they aren't 1-D or 2-D.
    """
    wavelength = dm.read_files("Wave", filename, fields=["wavelength"]).wavelength
    if wavelength is None:
        raise ValueError(f"Wave file has no wavelength extension: {filename}")
    wavelength = np.asarray(wavelength, float)
    if wavelength.ndim == 1:
        return wavelength[None, :]
    if wavelength.ndim != 2:
        raise ValueError(f"Wave grid must be 2-D: {filename}")
    return wavelength if wavelength.shape[0] <= wavelength.shape[1] else wavelength.T


def _load_lsf(filename):
    """Load an apLSF file's parameters, sampled array and profile type.

    Reads both forms through the datamodel: the Python LSF builders put
    LSFPARS in the primary HDU with an LSFMETH card; IDL (production) has
    an empty primary, LSFPARS in extension 1 and LSF ARRAY in extension 2,
    and is always Gauss-Hermite (its LSFMETHD card is the fitting strategy,
    not the profile form).

    Parameters
    ----------
    filename : str or Path

    Returns
    -------
    parameters : numpy.ndarray
        LSF parameters, (npar, nfiber), normalized for Gauss-Hermite.
    array : numpy.ndarray
        LSF sampled at each pixel, (nwidth, nfiber, npix).
    method : str
        Profile type, upper case.
    """
    from ... import datamodel as dm

    lsf = dm.read_files("LSF", str(filename))
    if lsf.io.primary_offset == -1:
        # Python LSF builder: LSFPARS in the primary, LSFMETH string.
        method = str(lsf.header.get("LSFMETH", "")).strip().upper()
    else:
        head = lsf.io.headers.get("lsfcoef") or lsf.header
        method = str(head.get("LSFMETH", "GAUSS-HERMITE")).strip().upper()
    array = None if lsf.lsfarray is None else np.asarray(lsf.lsfarray, dtype=float)
    raw_parameters = np.asarray(lsf.lsfcoef, dtype=float).T
    parameters = (_normalize_lsf_parameters(raw_parameters)
                  if method in {"GAUSS-HERMITE", "GAUSS_HERMITE", "GH"}
                  else raw_parameters)
    return parameters, array, method


def _write_telluric(filename, wavelength, convolved, metadata, *, apred,
                    waveid, lsfid, lsf_method):
    """Write an apTelluric file through the datamodel.

    The primary HDU holds the wavelengths and the grid parameters, then
    there is one TELLURIC image per airmass, (nscale, nspecies, nfiber,
    npix), with its AIRMASS card.

    Parameters
    ----------
    filename : str or Path
    wavelength : array_like
        (nfiber, npix), or (npix,) for all fibers.
    convolved : numpy.ndarray
        Convolved models, (nair, nscale, nspecies, nfiber, npix).
    metadata : dict
        ``air0``, ``dair``, ``nair``, ``scale0``, ``dscale``, ``nscale``
        and optionally ``convsamp``.
    apred : str, keyword-only
    waveid, lsfid : int or str, keyword-only
        Calibrations used.
    lsf_method : str, keyword-only
        LSF type (LSFMETH card).

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If ``wavelength`` doesn't match the fibers and pixels of
        ``convolved``.
    """
    nfiber = convolved.shape[3]
    wavelength = np.asarray(wavelength, dtype=float)
    if wavelength.ndim == 1:
        wavelength = np.broadcast_to(wavelength, (nfiber, wavelength.size))
    if wavelength.shape != (nfiber, convolved.shape[-1]):
        raise ValueError("wavelength must match convolved fiber/pixel dimensions")
    wave_image = wavelength.astype(np.float64)
    primary = fits.PrimaryHDU(wave_image)
    primary.header["EXTNAME"] = "WAVELENGTH"
    primary.header["AIR0"] = metadata["air0"]
    primary.header["DAIR"] = metadata["dair"]
    primary.header["NSPECIES"] = 3
    primary.header["NSCALE"] = metadata["nscale"]
    primary.header["APRED"] = str(apred)
    primary.header["WAVEID"] = str(waveid)
    primary.header["LSFID"] = str(lsfid)
    primary.header["LSFMETH"] = str(lsf_method)
    if "convsamp" in metadata:
        primary.header["CONVSAMP"] = (int(metadata["convsamp"]),
                                      "convolution samples per pixel")
    hdus = [primary]
    for air in range(metadata["nair"]):
        image = fits.ImageHDU(convolved[air], name="TELLURIC")
        image.header["AIRMASS"] = metadata["air0"] + air * metadata["dair"]
        image.header["SPECIES1"] = "CH4"
        image.header["SPECIES2"] = "CO2"
        image.header["SPECIES3"] = "H2O"
        image.header["CRVAL4"] = metadata["scale0"]
        image.header["CDELT4"] = metadata["dscale"]
        hdus.append(image)
    values = dict(wavelength=wave_image,
                  models=[convolved[air] for air in range(metadata["nair"])])
    dm.write_files(dm.from_hdus("Telluric", hdus, values), "Telluric", filename)


def build_telluric(tellid, *, apred="daily", telescope="apo25m",
                   model_directory=None, oversample=2, extend=20,
                   full=True, kernel_half_width=7, compute_oversample=10,
                   clobber=False, nowait=False, unlock=False, verbose=False):
    """Build the telluric model calibration (apTelluric) for a wave and LSF.

    Python version of IDL ``mktelluric.pro``.  ``makecal("telluric",
    "<waveid>-<lsfid>")`` and ``makecal --telluric <waveid>-<lsfid>``
    call it.  The telluric correction of the night's science exposures
    uses the result.

    1. Reads the telluric model grids (:func:`load_telluric_models`).
    2. For each chip, reads the wavelengths of every fiber from the wave
       calibration (a daily solution if ``waveid`` is an MJD, otherwise a
       wave or multiwave solution) and samples them at ``oversample``
       points per pixel, extended by ``extend`` pixels
       (:func:`oversampled_wavelength`).
    3. Convolves the models with each fiber's LSF.  If ``full`` and the
       LSF file's LSFMETH is GAUSS-HERMITE (or it is an IDL-format file),
       the full LSF is used (:func:`convolve_gauss_hermite_models`).
       Otherwise each fiber's LSF is approximated by one Gaussian
       (:func:`convolve_telluric_models`).  Note: the files from the
       default native LSF fit (:func:`~.lsf.build_lsf` with
       ``global_fit=True``) do not set LSFMETH, so they currently get the
       Gaussian approximation.
    4. Writes one file per chip and an empty marker file.

    Nothing is built if the product exists, unless ``clobber``.

    Parameters
    ----------
    tellid : str
        ``"<waveid>-<lsfid>"`` (see :func:`parse_telluric_id`).  The wave
        and LSF calibrations must already exist.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"`` or ``"lco25m"``.  Default ``"apo25m"``.
    model_directory : str or Path, optional, keyword-only
        Directory of the model grids.  Default: see
        :func:`load_telluric_models`.
    oversample : int, optional, keyword-only
        Output samples per pixel.  Default 2.
    extend : int, optional, keyword-only
        Pixels added past each end of the detector.  Default 20.
    full : bool, optional, keyword-only
        Use the full Gauss-Hermite LSF when the LSF file has one (step 3).
        Default True.
    kernel_half_width, compute_oversample : int, optional, keyword-only
        Full-LSF convolution settings; see
        :func:`convolve_gauss_hermite_models`.  Defaults 7 and 10.
    clobber : bool, optional, keyword-only
        Rebuild even if the files exist.  Default False.
    nowait : bool, optional, keyword-only
        Check the lock file continuously instead of every 10 seconds
        (``waittime=0``).  It still waits for another process's lock.
        Default False.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional, keyword-only
        Print the files written.  Default False.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``tellid`` is malformed, the wave and LSF fiber counts differ,
        or an LSF file has no LSF ARRAY when one is needed.
    FileNotFoundError
        If the wave, LSF or model files are missing.
    RuntimeError
        If not all chip files were written.

    Notes
    -----
    Writes ``<p>Telluric-<chip>-<waveid>-<lsfid>.fits`` for each chip and
    ``<p>Telluric-<waveid>-<lsfid>.dat`` in ``cal/<instrument>/
    telluric/``.  Primary HDU (EXTNAME = WAVELENGTH): wavelength of each
    sample of each fiber, shape (300, nsample), with AIR0, DAIR, NSPECIES,
    NSCALE, APRED, WAVEID, LSFID, LSFMETH (GAUSS-HERMITE or GAUSSIAN) and
    CONVSAMP.  Then one ``TELLURIC`` extension per airmass (AIRMASS card),
    shape (nscale, 3, 300, nsample), species CH4, CO2, H2O, with the scale
    grid in CRVAL4/CDELT4.

    Examples
    --------
    >>> from apogee_drp.apred.cal.telluric import build_telluric
    >>> build_telluric("61381-40030031", apred="daily", telescope="apo25m")   # doctest: +SKIP
    """
    waveid, lsfid = parse_telluric_id(tellid)
    name = f"{waveid}-{lsfid}"
    load = apload.ApLoad(apred=apred, telescope=telescope)
    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(
        load, "telluric", name, clobber=clobber, unlock=unlock,
        waittime=(0 if nowait else 10), verbose=verbose,
    ) as (build, outputs):
        if not build:
            return
        if len(outputs) != len(CHIPS):
            raise RuntimeError(
                f"Telluric product {name} resolved to {len(outputs)} files; "
                f"expected {len(CHIPS)}")
        # 1. The input files.  A 5-digit wave ID is a daily wavecal named by MJD (apWave-a-61381),
        # not an exposure number, so it needs the unpadded dailywave layout.
        waveproduct = "dailywave" if int(waveid) < 10_000_000 else "wave"
        wavefiles = load.product_files(waveproduct, waveid)
        # Only the three chip LSF files are read here; the LSF builder's
        # -diagnostics file is optional (older LSF products lack it).
        lsffiles = load.product_files("lsf", lsfid)[:len(CHIPS)]
        missing = [filename for filename in [*wavefiles, *lsffiles]
                   if not file_is_complete(filename)]
        if missing:
            raise FileNotFoundError(
                "Missing Telluric dependency files: " + ", ".join(missing))
        # The high-resolution model grids of the three molecules
        model_wave, models, metadata = load_telluric_models(model_directory)
        for chip, wavefile, lsffile, output in zip(
                CHIPS, wavefiles, lsffiles, outputs):
            # 2. This chip's wavelengths and LSF.  The full Gauss-Hermite
            #  convolution is used when the LSF is Gauss-Hermite
            wave_grid = _load_wave_grid(wavefile)
            lsf_parameters, lsf_array, lsf_method = _load_lsf(lsffile)
            use_full = bool(full) and lsf_method in {
                "GAUSS-HERMITE", "GAUSS_HERMITE", "GH"}
            nfiber = (lsf_parameters.shape[0] if use_full else
                      np.asarray(lsf_array).shape[1])
            if wave_grid.shape[0] != nfiber:
                raise ValueError(
                    f"Wave and LSF fiber counts differ for chip {chip}: "
                    f"{wave_grid.shape[0]} != {nfiber}")
            # a. Each fiber's wavelengths on the oversampled grid
            sampled = [oversampled_wavelength(
                wave_grid[fiber], oversample=oversample, extend=extend)
                for fiber in range(nfiber)]
            fine_pixel = np.asarray([item[0] for item in sampled])
            fine_wave = np.asarray([item[1] for item in sampled])
            # b. Convolve every model with each fiber's LSF
            if use_full:
                convolved = convolve_gauss_hermite_models(
                    model_wave, models, fine_wave, fine_pixel,
                    lsf_parameters, oversample=oversample,
                    kernel_half_width=kernel_half_width,
                    compute_oversample=compute_oversample)
                convolution_method = "GAUSS-HERMITE"
            else:
                if lsf_array is None:
                    raise ValueError(f"LSF file has no LSF ARRAY: {lsffile}")
                convolved = convolve_telluric_models(
                    model_wave, models, fine_wave, lsf_array,
                    oversample=oversample)
                convolution_method = "GAUSSIAN"
            # 3. Write apTelluric-<chip>-<waveid>-<lsfid>
            _write_telluric(
                output, fine_wave, convolved,
                {**metadata, "convsamp": (compute_oversample if use_full
                                          else oversample)}, apred=apred,
                waveid=waveid, lsfid=lsfid,
                lsf_method=convolution_method)
            if verbose:
                print(f" writing Telluric chip {chip}: {output}")
        if not load.product_exists("telluric", name):
            raise RuntimeError(f"Telluric {name} did not create all chip files")
        # The marker file IDL makecal checks for
        directory = Path(load.filename("Telluric", num=0, directory=True))
        prefix = getattr(
            load, "prefix", "ap" if "apo" in load.telescope else "as")
        (directory / f"{prefix}Telluric-{name}.dat").touch()
