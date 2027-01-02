"""APOGEE raw 3-D ramp to calibrated 2-D image processing.

This is a Python translation of the core algorithms in ``ap3dproc.pro`` and
``aprefcorr.pro``.  Arrays use the normal NumPy/FITS ordering
``(nread, ny, nx)``.  The returned 2-D arrays use ``(ny, nx)``.

The :func:`ap3d` plan-level wrapper interprets APOGEE plan files, constructs
survey filenames, optionally requests calibration creation, and dispatches
each exposure/chip to :func:`process_file`. Pipeline locking remains the
responsibility of the surrounding batch system.

The :func:`process_exposures` helper provides the reusable middle layer for
non-plan callers: it resolves chip-specific filenames and calibrations, skips
existing products, and dispatches one or more exposures to
:func:`process_file`.

The implementation keeps the original algorithmic choices:

* reference-output, vertical-ramp, and horizontal-ramp subtraction;
* bad-read rejection and interpolation;
* per-read linearity and dark correction;
* CR detection in differences of reads;
* saturated-read extrapolation;
* Fowler or up-the-ramp collapse;
* Poisson, read-noise, saturation, and CR error propagation;
* flat-fielding and APOGEE-compatible FLUX/ERROR/MASK FITS extensions.

The persistence *mask* is supported.  Persistence-model subtraction is exposed
as an input image because the IDL ``APPERSISTMODEL`` routine belongs to a
separate calibration subsystem.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
import getpass
import os
from pathlib import Path
import platform
import socket
import subprocess
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
from astropy.io import fits
from astropy.time import Time, TimeDelta
#from apogee_drp.utils import apzip
#from apogee_drp.utils.bitmask import PixelBitMask
from dlnpyutils import utils as dln
from scipy.ndimage import median_filter, uniform_filter1d
from .. import datamodel as dm
from ..datamodel.fitsio import new_header
from ..datamodel.frame import ChipFrame
from ..utils import apzip,numerics,utils
from ..utils.bitmask import PixelBitMask

try:
    from numba import njit
except ImportError:  # pragma: no cover - exercised in no-Numba environments
    njit = None

__all__ = [
    "NUMBA_AVAILABLE",
    "PIXMASK",
    "CosmicRay",
    "ProcessResult",
    "ExposureProcessRecord",
    "PlanProcessRecord",
    "reference_correct",
    "fit_reference_coupling",
    "load_reference_coupling",
    "detect_and_fix_cosmic_rays",
    "fowler_sampling",
    "up_the_ramp_sampling",
    "process_array",
    "process_cube",
    "read_ramp",
    "load_raw_ramp",
    "read_calibrations",
    "write_ap2d",
    "process_file",
    "process_exposures",
    "ap3d",
]

NUMBA_AVAILABLE = njit is not None
PIXMASK = PixelBitMask()
BAD_VARIANCE = np.float32(99_999_999.0)
NONFINITE_ERROR = np.float32(1.0e10)


def _log(message: str, started: float | None = None) -> None:
    """Print a UTC timestamped message with optional elapsed wall time."""

    timestamp = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")
    elapsed = (
        f" [{perf_counter() - started:.2f} s]" if started is not None else ""
    )
    print(f"{timestamp}{elapsed} {message}", flush=True)

    
@dataclass
class CosmicRay:
    """Description of a cosmic ray detected in one detector pixel.

    Attributes use zero-based NumPy coordinates and read numbers.  ``counts``
    is the excess signal in the affected read difference, while ``fix_error``
    is the additional variance contribution when the event was repaired.
    """

    x: int
    y: int = -1
    read: int = 0
    counts: float = 0.0
    nsigma: float = 0.0
    global_sigma: float = 0.0
    fixed: bool = False
    local_sigma: float = 0.0
    fix_error: float = 0.0
    neighbor_checked: bool = False


@dataclass
class ProcessResult:
    """Calibrated 2-D products and auxiliary reduction information.

    ``flux``, ``error``, and ``mask`` have shape ``(2048, 2048)``.  The
    optional fields describe detected events, saturation and read state.
    ``fixed_cube`` is retained only when :func:`process_array` is called with
    ``return_cube=True``.
    """

    flux: np.ndarray
    error: np.ndarray
    mask: np.ndarray
    header: fits.Header
    cosmic_rays: list[CosmicRay] = field(default_factory=list)
    saturation: np.ndarray | None = None
    fixed_cube: np.ndarray | None = None
    persistence_model: np.ndarray | None = None
    read_mask: np.ndarray | None = None
    global_variability: float = -1.0


@dataclass(frozen=True)
class PlanProcessRecord:
    """Outcome for one chip of one exposure processed by :func:`ap3d`.

    Keeping only filenames and status prevents the plan-level wrapper from
    retaining several full 2048-by-2048 result arrays in memory.
    """

    planfile: str
    exposure: int
    flavor: str
    chip: str
    input: str
    output: str
    status: str
    elapsed_seconds: float
    error: str | None = None


@dataclass(frozen=True)
class ExposureProcessRecord:
    """Outcome for one detector chip processed by :func:`process_exposures`."""

    exposure: int
    chip: str
    input: str
    output: str
    status: str
    elapsed_seconds: float
    error: str | None = None


def _expand_quadrants(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Expand four detector-output values into a full image."""

    values = np.asarray(values, dtype=np.float32).ravel()
    if values.size != 4:
        raise ValueError("Expected four detector-output values")
    ny, nx = shape
    if nx != 2048:
        raise ValueError("Four-output expansion requires nx=2048")
    out = np.empty(shape, dtype=np.float32)
    for q, value in enumerate(values):
        out[:, q * 512 : (q + 1) * 512] = value
    return out


def _reference_subtract_image(image: np.ndarray, ref: np.ndarray) -> None:
    """In-place equivalent of IDL ``aprefcorr_sub``."""

    image[:, 0:512] -= ref
    image[:, 512:1024] -= ref[:, ::-1]
    image[:, 1024:1536] -= ref
    image[:, 1536:2048] -= ref[:, ::-1]


def _idl_long_float(values: np.ndarray) -> np.ndarray:
    """IDL promotion of LONG in an expression with FLOAT: single precision."""
    return np.asarray(values).astype(np.float32, copy=False)


def _reference_subtract_image_long(
    image: np.ndarray, ref: np.ndarray
) -> None:
    """IDL ``APREFCORR_SUB`` with assignment back into a LONG image."""

    # IDL evaluates LONG - FLOAT in single precision before storing back
    # into the LONG image; NumPy would promote int32 - float32 to float64.
    f = _idl_long_float
    image[:, 0:512] = (f(image[:, 0:512]) - f(ref)).astype(np.int32)
    image[:, 512:1024] = (f(image[:, 512:1024]) - f(ref[:, ::-1])).astype(np.int32)
    image[:, 1024:1536] = (f(image[:, 1024:1536]) - f(ref)).astype(np.int32)
    image[:, 1536:2048] = (f(image[:, 1536:2048]) - f(ref[:, ::-1])).astype(np.int32)


REFCORR_METHODS = ("idl", "fitted")


def _ro_amp_components(ro: np.ndarray, amp: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Reference output in amplifier ``amp``'s readout order, split into a
    smooth part (boxcar of ``width`` pixels along the readout sequence,
    continuing across row ends) and the high-pass remainder."""

    roa = ro if amp % 2 == 0 else ro[..., ::-1]
    shape = roa.shape
    flat = roa.reshape(shape[:-2] + (-1,))
    low = uniform_filter1d(flat, width, axis=-1, mode="nearest").reshape(shape)
    return roa - low, low


def fit_reference_coupling(
    cube: np.ndarray,
    read_mask: np.ndarray | None = None,
    *,
    width: int = 32,
    saturation: float = 55_000.0,
    max_triples: int = 30,
) -> np.ndarray | None:
    """Fit how strongly the reference-output signal appears in each amplifier.

    The model for a science pixel of amplifier ``a`` is
    ``alpha_hp[a] * hp(ro) + alpha_lp[a] * lp(ro)``, where ``lp`` is the
    reference output boxcar-smoothed over ``width`` pixels along the readout
    sequence and ``hp`` the remainder.  Production (``indiv=3``) amounts to
    ``alpha = 1`` for both terms after a 3x3 median filter; measured values
    are 0.3-0.7 for the smooth part.

    The fit uses second read differences (``r[i+1] - 2 r[i] + r[i-1]``),
    which cancel any constant photon or dark signal, so it works on darks,
    flats and science frames alike.  Each triple's per-amplifier mean is
    removed (offsets are the reference rows' job).  Pixels within 5 sigma
    only, reference rows and columns excluded.

    Returns a ``(4, 2)`` array ``[[alpha_hp, alpha_lp], ...]``, or ``None``
    when fewer than three consecutive good reads exist.
    """

    data = np.asarray(cube)
    nread = data.shape[0]
    bad = np.zeros(nread, bool) if read_mask is None else np.asarray(read_mask, bool)
    centres = [i for i in range(1, nread - 1) if not (bad[i - 1] or bad[i] or bad[i + 1])]
    if not centres:
        return None
    if len(centres) > max_triples:
        centres = [centres[k] for k in np.linspace(0, len(centres) - 1, max_triples).round().astype(int)]
    normal = np.zeros((4, 3, 3))
    rhs = np.zeros((4, 3))
    sigma = [None] * 4
    for i in centres:
        tri = data[i - 1 : i + 2].astype(np.float32)
        sat = np.any(tri[:, :, :2048] >= saturation, axis=0)
        d2 = tri[2] - 2 * tri[1] + tri[0]
        sci, ro = d2[:, :2048], d2[:, 2048:2560]
        for a in range(4):
            hp, lp = _ro_amp_components(ro, a, width)
            y = sci[4:-4, a * 512 : (a + 1) * 512]
            hp, lp = hp[4:-4], lp[4:-4]
            good = ~sat[4:-4, a * 512 : (a + 1) * 512]
            if a == 0:
                good[:, :4] = False
            if a == 3:
                good[:, -4:] = False
            y0 = y - np.median(y[good])
            if sigma[a] is None:
                sigma[a] = 1.4826 * np.median(np.abs(y0[good])) + 1e-6
            good &= np.abs(y0) < 5 * sigma[a]
            X = np.vstack([hp[good], lp[good], np.ones(int(good.sum()), np.float32)]).astype(np.float64)
            yy = y0[good].astype(np.float64)
            normal[a] += X @ X.T
            rhs[a] += X @ yy
    coeff = np.empty((4, 2))
    for a in range(4):
        coeff[a] = np.linalg.solve(normal[a], rhs[a])[:2]
    return coeff


REFCORR_COUPLING_FILE = Path(__file__).resolve().parents[3] / "data" / "cal" / "refcorr_coupling.yml"
_OBSERVATORY_ALIASES = {"apo": "apo", "apogee-n": "apo", "apr": "apo", "ap": "apo",
                        "lco": "lco", "apogee-s": "lco", "asr": "lco", "as": "lco"}


def load_reference_coupling(observatory: str, chip: str, path: str | Path | None = None) -> dict:
    """Fixed reference-correction weights for one detector, from the coupling table.

    The table (``data/cal/refcorr_coupling.yml``, built from dark ramps) holds, per
    observatory, chip and amplifier:

    ``hp``
        weight of the reference output's within-row high-pass part (the
        remainder after a ``width``-pixel boxcar; above about 3 kHz);
    ``mid``
        weight of its within-row smooth part (row mean removed);
    ``lo_ro``, ``lo_left`` and ``lo_right``
        weights, per row-frequency band (edges ``band_edges_hz``), of the
        row-mean series of the reference output and of the left (1-3, read by
        amp 1) and right (2044-2046, amp 4) side reference columns, fitted
        jointly.  An older table with a single ``lo_side`` (weight of the
        mean of both sides) is accepted and split equally.

    ``observatory`` may be ``apo``/``lco``, ``apogee-n``/``apogee-s`` or a raw
    file prefix (``apR``/``asR``).  Returns a dict of numpy arrays plus
    ``band_edges_hz``, ``row_time_s``, ``width`` and ``source``.
    """

    import yaml

    key = _OBSERVATORY_ALIASES.get(str(observatory).lower())
    if key is None:
        raise ValueError(f"unknown observatory {observatory!r}")
    with open(path or REFCORR_COUPLING_FILE) as fh:
        table = yaml.safe_load(fh)
    try:
        entry = table["sites"][key][chip]
    except KeyError as exc:
        raise KeyError(f"no reference coupling for {key} chip {chip!r}") from exc
    out = {name: np.asarray(entry[name], dtype=np.float64) for name in ("hp", "mid", "lo_ro")}
    if "lo_left" in entry:
        out["lo_left"] = np.asarray(entry["lo_left"], dtype=np.float64)
        out["lo_right"] = np.asarray(entry["lo_right"], dtype=np.float64)
    else:
        out["lo_left"] = out["lo_right"] = 0.5 * np.asarray(entry["lo_side"], dtype=np.float64)
    nband = len(table["band_edges_hz"]) + 1
    if out["hp"].shape != (4,) or out["mid"].shape != (4,) or any(
            out[k].shape != (4, nband) for k in ("lo_ro", "lo_left", "lo_right")):
        raise ValueError(f"malformed coupling table entry for {key} chip {chip}")
    out.update(band_edges_hz=np.asarray(table["band_edges_hz"], dtype=np.float64),
               row_time_s=float(table["row_time_s"]), width=int(table["width"]),
               source=f"{Path(path or REFCORR_COUPLING_FILE).name}:{key}-{chip}")
    return out


def _coupling_from_filename(filename: str | Path) -> dict:
    """Coupling-table entry for a raw file named like ``apR-a-12345678.apz``."""

    name = Path(filename).name
    parts = name.split("-")
    if len(parts) < 3 or parts[1] not in ("a", "b", "c"):
        raise ValueError(f"cannot tell observatory/chip from {name!r}; pass refcorr_coupling explicitly")
    return load_reference_coupling(parts[0], parts[1])


def _is_coupling_table(coupling: Any) -> bool:
    return isinstance(coupling, Mapping) and ("lo_left" in coupling or "lo_side" in coupling)


def _row_band_filter(series: np.ndarray, weights: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Apply piecewise-constant weights per row-frequency band to a row series."""

    spec = np.fft.rfft(series)
    gain = weights[band]
    gain[0] = 0.0                      # constant level: the reference rows' job
    return np.fft.irfft(spec * gain, n=series.size)


def _reference_correct_fitted(
    data: np.ndarray,
    read_mask: np.ndarray,
    hdr: Any,
    *,
    cds: bool,
    vertical: bool,
    horizontal: bool,
    keep_reference: bool,
    saturation: float,
    coupling: Any,
    width: int,
    side_smooth: int,
    verbose: bool,
    coupling_qa: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Reference correction with a fitted reference-output coupling.

    Steps per read (all in float32, no integer truncation):
      1. CDS: subtract read index 1 (science and reference output).
      2. Subtract ``alpha_hp * hp(ro) + alpha_lp * lp(ro)`` per amplifier
         (see :func:`fit_reference_coupling`).
      3. Vertical: per amplifier and column parity, an offset linear in y
         between the means of reference rows 0-3 and 2044-2047.
      4. Horizontal: per row, the mean of side reference columns 1-3 and
         2044-2046 (not production's min of the two sides), smoothed with a
         ``side_smooth``-row running median, subtracted from the whole row.

    With a coupling table (:func:`load_reference_coupling`), steps 2 and 4
    are replaced by fixed weights: within each row, ``hp`` and ``mid`` on the
    high-pass and smooth parts of the row-demeaned reference output; between
    rows, band-wise weights on the row-mean series of the reference output and
    of the left and right side reference columns, fitted jointly from darks
    (stored in the apDetector file).  With ``coupling_qa`` the frame's own
    two-band fit is also written to the header (``REFQHPn``/``REFQLPn``).
    """

    nread = data.shape[0]
    table = coupling if _is_coupling_table(coupling) else None
    qa = None
    if table is not None:
        width = int(table.get("width", width))
        if coupling_qa:
            # this frame's own two-band fit, written to the header only
            qa = fit_reference_coupling(data, read_mask, width=width, saturation=saturation)
        coupling = np.column_stack([table["hp"], table["mid"]])
    elif coupling is None:
        coupling = fit_reference_coupling(data, read_mask, width=width, saturation=saturation)
    if coupling is None:
        if verbose:
            _log("Fitted reference correction: too few reads to fit the coupling; "
                 "reference output not subtracted")
        coupling = np.zeros((4, 2))
    coupling = np.asarray(coupling, dtype=np.float64).reshape(4, 2)
    if verbose:
        _log("Reference-output coupling (alpha_hp, alpha_lp) per amp: "
             + "; ".join(f"{h:.3f},{l:.3f}" for h, l in coupling))
    if hdr is not None and hasattr(hdr, "__setitem__"):
        try:
            if table is None:
                hdr["REFCMETH"] = ("fitted", "reference-correction method")
            else:
                hdr["REFCMETH"] = ("fitted-table", "reference-correction method")
                hdr["REFCTAB"] = (str(table.get("source", "user")), "reference coupling table entry")
            lab = "lp" if table is None else "mid"
            for a in range(4):
                hdr[f"REFAHP{a + 1}"] = (float(round(coupling[a, 0], 4)), f"ref-output hp coupling, amp {a + 1}")
                hdr[f"REFALP{a + 1}"] = (float(round(coupling[a, 1], 4)), f"ref-output {lab} coupling, amp {a + 1}")
                if qa is not None:
                    hdr[f"REFQHP{a + 1}"] = (float(round(qa[a, 0], 4)), f"QA: this frame's fitted hp coupling, amp {a + 1}")
                    hdr[f"REFQLP{a + 1}"] = (float(round(qa[a, 1], 4)), f"QA: this frame's fitted lp coupling, amp {a + 1}")
        except Exception:  # read-only or plain mapping: provenance is optional
            pass
    if table is not None:
        freqs = np.fft.rfftfreq(2048, float(table["row_time_s"]))
        band = np.searchsorted(np.asarray(table["band_edges_hz"]), freqs, side="right")
        lo_ro = np.asarray(table["lo_ro"], dtype=np.float64)
        if "lo_left" in table:
            lo_left = np.asarray(table["lo_left"], dtype=np.float64)
            lo_right = np.asarray(table["lo_right"], dtype=np.float64)
        else:
            lo_left = lo_right = 0.5 * np.asarray(table["lo_side"], dtype=np.float64)

    mask = np.zeros((2048, 2048), dtype=np.uint16)
    out = np.empty((nread, 2048, 2048), dtype=np.float32)
    refout = np.empty((nread, 2048, 512), dtype=np.float32) if keep_reference else None
    use_cds = cds and nread > 1
    cds_ref = data[1].astype(np.float32) if use_cds else None
    yfrac = (np.arange(2048, dtype=np.float32) / np.float32(2047.0))[:, None]
    last_good = nread - 1
    nsat0 = 0
    for i in range(nread):
        frame = data[i].astype(np.float32)
        red = frame[:, :2048]
        saturated = red > saturation
        nsat = int(saturated.sum())
        if i == 0:
            nsat0 = nsat
        if nsat > nsat0 + 2000 and last_good == nread - 1:
            last_good = i - 1
        mask[red == 0] |= PIXMASK.getval("BADPIX")
        mask[saturated] |= PIXMASK.getval("SATPIX")
        if read_mask[i]:
            out[i] = 0
            if refout is not None:
                refout[i] = 0
            continue
        if use_cds:
            frame = frame - cds_ref
        red = frame[:, :2048].copy()
        ro = frame[:, 2048:2560]
        ro = ro - np.median(ro)
        if table is not None:
            # within rows: hp and smooth parts of the row-demeaned reference
            # output; between rows: joint band-wise weights on the row means
            # of the reference output and of the side reference columns
            rom = ro.mean(axis=1, dtype=np.float64)
            left = red[:, 1:4].mean(axis=1, dtype=np.float64)
            right = red[:, 2044:2047].mean(axis=1, dtype=np.float64)
            row_ro = rom - rom.mean()
            row_left = left - left.mean()
            row_right = right - right.mean()
            ro_w = ro - rom[:, None].astype(np.float32)
            for a in range(4):
                roa = ro_w if a % 2 == 0 else ro_w[:, ::-1]
                low = uniform_filter1d(roa, width, axis=1, mode="nearest")
                low -= low.mean(axis=1, keepdims=True)
                hp = roa - low
                between = (_row_band_filter(row_ro, lo_ro[a], band)
                           + _row_band_filter(row_left, lo_left[a], band)
                           + _row_band_filter(row_right, lo_right[a], band)).astype(np.float32)
                red[:, a * 512 : (a + 1) * 512] -= (np.float32(coupling[a, 0]) * hp
                                                    + np.float32(coupling[a, 1]) * low
                                                    + between[:, None])
        else:
            for a in range(4):
                if not np.any(coupling[a]):
                    continue
                hp, lp = _ro_amp_components(ro, a, width)
                red[:, a * 512 : (a + 1) * 512] -= (np.float32(coupling[a, 0]) * hp
                                                    + np.float32(coupling[a, 1]) * lp)
        if vertical:
            for a in range(4):
                for par in (0, 1):
                    sl = slice(a * 512 + par, (a + 1) * 512, 2)
                    lo = np.float32(np.median(red[0:4, sl]))
                    hi = np.float32(np.median(red[2044:2048, sl]))
                    red[:, sl] -= lo * (np.float32(1.0) - yfrac) + hi * yfrac
        if horizontal and table is None:
            side = np.concatenate([red[:, 1:4], red[:, 2044:2047]], axis=1).mean(axis=1)
            if side_smooth > 1:
                # running median, as aprefcorr: a window of about one fiber
                # spacing (~6.8 rows) suppresses the small trace-shaped signal
                # that bright frames leak into the side reference columns
                side = numerics.idl_medfilt1d(side.astype(np.float32), side_smooth,
                                              edge_copy=1, dtype=np.float32)
            red -= side[:, None]
        red[saturated] = 65_535
        out[i] = red
        if refout is not None:
            refout[i] = ro
    mask[:4, :] |= PIXMASK.getval("BADPIX")
    mask[-4:, :] |= PIXMASK.getval("BADPIX")
    mask[:, :4] |= PIXMASK.getval("BADPIX")
    mask[:, -4:] |= PIXMASK.getval("BADPIX")
    if refout is not None:
        out = np.concatenate((out, refout), axis=2)
    return out, mask, last_good


def reference_correct(
    cube: np.ndarray,
    header: Mapping[str, Any] | None = None,
    *,
    indiv: int = 3,
    cds: bool = True,
    vertical: bool = True,
    horizontal: bool = True,
    noflip: bool = False,
    q3fix: bool = False,
    keep_reference: bool = False,
    interpolate_rejected=False,
    saturation: float = 55_000.0,
    float_cube: bool = False,
    method: str = "idl",
    coupling: Any = None,
    coupling_width: int = 32,
    side_smooth: int = 7,
    coupling_qa: bool = False,
    verbose: bool = False,
    debug: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Apply the APOGEE reference-output and reference-pixel correction.

    ``method="idl"`` (default) reproduces IDL ``aprefcorr`` exactly.
    ``method="fitted"`` subtracts the reference output scaled by a coupling
    fitted per amplifier from the frame itself (or given as ``coupling``,
    shape ``(4, 2)``: high-pass and smooth terms), uses all four reference
    rows per column parity, adds a smoothed side-column row correction and
    returns float32 without integer truncation.  ``coupling`` may instead be
    a coupling-table entry from :func:`load_reference_coupling`: fixed
    weights for the reference output within rows and, jointly with the side
    reference columns, between rows (recommended; see the mastercal report).
    ``indiv``, ``noflip``,
    ``q3fix`` and ``float_cube`` apply to the IDL method only; the
    bad-read test is the same for both.

    ``float_cube`` selects IDL's behaviour for a FLOAT raw cube
    (``aploadraw,/real``, as IDL ``process()`` / mkdark read it): with CDS,
    ``red -= cdsref`` turns the LONG working image into FLOAT, so the later
    corrections are not truncated and only the final LONG output is.  The
    default (False) is the UINT cube that ``ap3dproc`` reads, for which every
    correction is truncated back to LONG.

    Parameters
    ----------
    cube
        Raw ramp with shape ``(nread, 2048, 2560)``.  The first 2048 columns
        are science pixels and the final 512 are the reference output.
    indiv
        Positive: subtract each reference output, median-filtered with this
        width when greater than one.  Negative: subtract the mean reference
        pattern.  Zero: do not subtract the reference output.

    Returns
    -------
    corrected, mask, read_mask, last_good
        ``corrected`` has 2048 columns unless ``keep_reference`` is true, in
        which case the corrected 512-column reference output is appended.
    """

    data = np.asarray(cube)
    if data.ndim != 3 or data.shape[1:] != (2048, 2560):
        raise ValueError("reference_correct expects (nread, 2048, 2560)")
    if method not in REFCORR_METHODS:
        raise ValueError(f"method must be one of {REFCORR_METHODS}")
    nread = data.shape[0]
    hdr = header or {}
    mask = np.zeros((2048, 2048), dtype=np.uint16)
    read_mask = np.zeros(nread, dtype=bool)

    mean_ref = np.zeros((2048, 512), dtype=np.float64)
    nref = np.zeros((2048, 512), dtype=np.int32)
    for i in range(nread):
        ref = data[i, :, 2048:2560].astype(np.float64)
        core = ref[128:-128, 128:-128]
        mean, std = np.mean(core), np.std(core)
        high = np.max(ref[128 : 2048 - 256, 128:-128])
        ref[ref >= saturation] = np.nan
        iread = int(hdr.get(f"SLICE{i:03d}", i + 1))
        good_read = iread > 1 and std > 0 and mean / std > 10
        if indiv <= 0:
            good_read &= high < 65_530
        if debug:
            snr = mean / std if std > 0 else np.inf
            _log(
                f"  reference read {i + 1:3d}: SLICE={iread:3d}, "
                f"mean={mean:10.3f}, std={std:9.3f}, "
                f"mean/std={snr:8.2f}, max={high:9.1f}, "
                f"{'accepted' if good_read else 'REJECTED'}"
            )
        if good_read:
            good = np.isfinite(ref)
            mean_ref[good] += ref[good] - mean
            nref[good] += 1
        else:
            read_mask[i] = True
    if verbose:
        rejected = np.flatnonzero(read_mask) + 1
        _log(
            "Reference-pattern reads rejected: "
            + (", ".join(map(str, rejected)) if rejected.size else "none")
        )
    np.divide(mean_ref, nref, out=mean_ref, where=nref > 0)

    if method == "fitted":
        out, mask, last_good = _reference_correct_fitted(
            data, read_mask, header, cds=cds, vertical=vertical,
            horizontal=horizontal, keep_reference=keep_reference,
            saturation=saturation, coupling=coupling, width=coupling_width,
            side_smooth=side_smooth, verbose=verbose, coupling_qa=coupling_qa)
        if interpolate_rejected and np.any(read_mask):
            out = _interpolate_bad_reads(out, read_mask)
        return out, mask, read_mask, last_good

    # APREFCORR explicitly uses LONARR output.  Its science working image is
    # also LONG, so every in-place floating correction is converted back to
    # int32.  Preserving those conversions is required for IDL-level numerical
    # agreement in the collapsed image.
    out = np.empty((nread, 2048, 2048), dtype=np.int32)
    refout = (
        np.empty((nread, 2048, 512), dtype=np.int32)
        if keep_reference
        else None
    )
    cds_ref = data[1, :, :2048].astype(np.int32) if cds and nread > 1 else 0
    # IDL type of the working image after "red -= cdsref" (see docstring).
    working_float = bool(float_cube and cds and nread > 1)
    if working_float:
        cds_ref = data[1, :, :2048].astype(np.float32)
    work = np.float32 if working_float else np.int32
    yfrac = np.arange(2048, dtype=np.float32) / np.float32(2048.0)
    xfrac = np.arange(2048, dtype=np.float32) / np.float32(2048.0)
    last_good = nread - 1
    nsat0 = 0

    for i in range(nread):
        red = data[i, :, :2048].astype(np.int32)
        saturated = red > saturation
        nsat = int(saturated.sum())
        if i == 0:
            nsat0 = nsat
        if nsat > nsat0 + 2000 and last_good == nread - 1:
            last_good = i - 1
        mask[red == 0] |= PIXMASK.getval("BADPIX")
        mask[saturated] |= PIXMASK.getval("SATPIX")
        red[saturated] = 65_535

        if read_mask[i]:
            # This placeholder is overwritten by rejected-read interpolation
            # in process_array.  IDL assigns NaN to a LONG array here.
            out[i] = 0
            if refout is not None:
                refout[i] = 0
            continue

        if cds:
            red = (red - cds_ref).astype(work)
        ref = data[i, :, 2048:2560].astype(np.float32)
        if indiv == 1:
            correction = ref
        elif indiv > 1:
            correction = numerics.idl_median_filter_2d(ref, indiv)
        elif indiv < 0:
            correction = mean_ref
        else:
            correction = None
        if correction is not None:
            if working_float:
                _reference_subtract_image(red, correction.astype(np.float32))
            else:
                _reference_subtract_image_long(red, correction)
            ref = (ref - correction).astype(np.int32)

        if vertical:
            for q in range(4):
                sl = slice(q * 512, (q + 1) * 512)
                rlo = numerics.idl_mean_float(red[2:4, sl],ignore_nonfinite=True)
                rhi = numerics.idl_mean_float(red[2045:2047, sl],ignore_nonfinite=True)
                # float32 arithmetic as IDL LONG -= FLOAT (see _idl_long_float)
                red[:,sl] = (_idl_long_float(red[:,sl]) - np.float32(rlo) * (np.float32(1.0) - yfrac[:,None])).astype(work)
                red[:,sl] = (_idl_long_float(red[:,sl]) - np.float32(rhi) * yfrac[:,None]).astype(work)

        if horizontal:
            clo = numerics.idl_mean_float(red[:, 1:4],axis=1,ignore_nonfinite=True,)
            chi = numerics.idl_mean_float(red[:, 2044:2047],axis=1,ignore_nonfinite=True)
            # aprefcorr: medfilt1d(clo,7,/edge) on 2048 values
            slo = numerics.idl_medfilt1d(clo, 7, edge_copy=1, dtype=np.float32)
            shi = numerics.idl_medfilt1d(chi, 7, edge_copy=1, dtype=np.float32)
            if noflip:
                red = (red- (slo[:, None]* (np.float32(1.0) - xfrac[None, :])
                        + shi[:, None] * xfrac[None, :])).astype(work)
            else:
                bias = np.minimum(slo, shi)[:, None] * np.ones(
                    (1, 2048), dtype=np.float32)
                bias[:, 512:1024] = bias[:, 512:1024][:, ::-1]
                bias[:, 1536:2048] = bias[:, 1536:2048][:, ::-1]
                red = (_idl_long_float(red) - bias).astype(work)

        if q3fix:
            offset = 0.5 * (np.median(red[:, 923:1024], axis=1)
                            - np.median(red[:, 1024:1125], axis=1)
                            + np.median(red[:, 1536:1637], axis=1)
                            - np.median(red[:, 1435:1536], axis=1))
            offset = numerics.idl_medfilt1d(offset, 7, edge_copy=1,
                                            dtype=np.result_type(offset, np.float32))
            red[:, 1024:1536] = (_idl_long_float(red[:, 1024:1536]) + np.float32(offset)[:, None]).astype(work)

        red[saturated] = 65_535
        out[i] = red          # LONG output: float truncates toward zero
        if refout is not None:
            refout[i] = ref

    mask[:4, :] |= PIXMASK.getval("BADPIX")
    mask[-4:, :] |= PIXMASK.getval("BADPIX")
    mask[:, :4] |= PIXMASK.getval("BADPIX")
    mask[:, -4:] |= PIXMASK.getval("BADPIX")
    if refout is not None:
        out = np.concatenate((out, refout), axis=2)

    if interpolate_rejected and np.any(read_mask):
        out = _interpolate_bad_reads(out, read_mask)
        
    return out, mask, read_mask, last_good


def _detect_bad_reads(
    cube: np.ndarray, *, debug: bool = False
) -> np.ndarray:
    """Reproduce the IDL reference-pixel/reference-output RMS test."""

    nread, ny, nx = cube.shape
    first = cube[: min(4, nread)]
    edge0 = np.concatenate(
        (np.median(first[:, :4, :2048], axis=0).ravel(),
         np.median(first[:, :, :4], axis=0).ravel(),
         np.median(first[:, :, 2044:2048], axis=0).ravel(),
         np.median(first[:, -4:, :2048], axis=0).ravel()))
    edge_rms = np.empty(nread)
    ref_rms = np.empty(nread) if nx == 2560 else None
    if nx == 2560:
        ref0 = np.median(first[:, :, 2048:], axis=0)
    for i in range(nread):
        edge = np.concatenate(
            (cube[i, :4, :2048].ravel(),
             cube[i, :, :4].ravel(),
             cube[i, :, 2044:2048].ravel(),
             cube[i, -4:, :2048].ravel()))
        edge_rms[i] = np.sqrt(np.mean((edge.astype(float) - edge0) ** 2))
        if ref_rms is not None:
            diff = cube[i, :, 2048:].astype(float) - ref0
            ref_rms[i] = np.sqrt(np.mean(diff[100:1950] ** 2))
    series = ref_rms if ref_rms is not None else edge_rms
    if nread > 2:
        local = median_filter(series, size=min(11, nread), mode="nearest")
    else:
        local = np.full(nread, np.median(series))
    sigma = max(float(dln.mad(series)), 1.0)
    rejected = series - local > 10.0 * sigma
    if debug:
        source = "reference-output RMS" if ref_rms is not None else "reference-pixel RMS"
        _log(f"Initial bad-read diagnostic ({source}; sigma={sigma:.3f}):")
        for i, (value, baseline, bad) in enumerate(zip(series, local, rejected)):
            _log(
                f"  read {i + 1:3d}: RMS={value:10.3f}, "
                f"local={baseline:10.3f}, delta={value - baseline:9.3f}, "
                f"{'REJECTED' if bad else 'accepted'}"
            )
    return rejected


def _interpolate_bad_reads(cube: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Replace rejected reads by linear interpolation along the read axis.

    End-point rejections are replaced by the nearest good read.  The input is
    copied so callers retain the unmodified ramp.
    """

    result = cube.astype(np.float32, copy=True)
    good = np.flatnonzero(~bad)
    if good.size < 2:
        raise ValueError("At least two good reads are required")
    for index in np.flatnonzero(bad):
        below = good[good < index]
        above = good[good > index]
        if below.size == 0:
            lo, hi = above[:2]
        elif above.size == 0:
            lo, hi = below[-2:]
        else:
            lo, hi = below[-1], above[0]
        interpolated = result[lo] + (index - lo) * (result[hi] - result[lo]) / (hi - lo)
        # AP3DPROC stores ROUND(im0) back into its LONG cube.
        result[index] = np.rint(interpolated)
    return result


def _apply_linearity(
    cube: np.ndarray,
    coefficients: np.ndarray,
    *,
    mode: str = "idl",
) -> np.ndarray:
    """Apply the APOGEE detector linearity response correction.

    Parameters
    ----------
    cube
        Observed ramp with shape ``(nread, ny, nx)``.
    coefficients
        Polynomial coefficients ordered from constant to highest power.
        Supported shapes are ``(ny, nx, ncoef)``, ``(4, ncoef)``, and
        ``(ncoef, 4)``.  The latter two forms provide one polynomial per
        512-column detector output.
    mode
        ``"idl"`` reproduces ``aplincorr.pro`` exactly, including its
        first-read-only indexing bug. ``"all"`` applies the intended
        correction to every read. ``"none"`` returns an unchanged copy.

    Returns
    -------
    numpy.ndarray
        A floating-point copy of the ramp.  Corrected samples are divided by
        the response polynomial, as in the IDL routine.

    Notes
    -----
    For read indices two and above, the polynomial argument is
    ``(read[j] - read[1]) * (j + 1) / (j - 1)``.  Reads zero and one use the
    read-two argument.  This unusual convention is intentionally retained for
    compatibility with the operational IDL implementation.
    """

    selected_mode = str(mode).lower()
    allowed_modes = {"idl", "all", "none"}
    if selected_mode not in allowed_modes:
        raise ValueError(
            "linearity mode must be 'idl', 'all', or 'none'; "
            f"received {mode!r}"
        )

    result = np.asarray(cube, dtype=np.float32).copy()
    if selected_mode == "none":
        return result
    if result.ndim != 3:
        raise ValueError("cube must have shape (nread, ny, nx)")

    c = np.asarray(coefficients, dtype=np.float32)
    per_pixel = c.ndim == 3 and c.shape[:2] == result.shape[1:]
    if c.ndim == 2 and c.shape[0] != 4 and c.shape[1] == 4:
        c = c.T
    per_output = c.ndim == 2 and c.shape[0] == 4
    if not per_pixel and not per_output:
        raise ValueError(
            "Linearity coefficients must be (ny,nx,ncoef), (4,ncoef), "
            f"or (ncoef,4); received {c.shape}"
        )
    if per_output and result.shape[2] != 2048:
        raise ValueError(
            "Four-output linearity coefficients require 2048 detector columns"
        )
    if result.shape[0] < 3:
        raise ValueError(
            "APOGEE linearity correction requires at least three reads"
        )

    count_level = result.copy()
    for read_index in range(2, result.shape[0]):
        count_level[read_index] = ((result[read_index] - result[1])
                                   * (read_index + 1.0) / (read_index - 1.0))
    count_level[~np.isfinite(count_level)] = 0.0
    count_level[0] = count_level[2]
    count_level[1] = count_level[2]

    factor = np.zeros_like(result)
    if per_pixel:
        for coefficient in np.moveaxis(c, -1, 0)[::-1]:
            factor = factor * count_level + coefficient[None, :, :]
    else:
        for output_index in range(4):
            columns = slice(output_index * 512, (output_index + 1) * 512)
            output_factor = np.zeros_like(result[:, :, columns])
            for coefficient in c[output_index, ::-1]:
                output_factor = (output_factor * count_level[:, :, columns] +
                                 coefficient)
            factor[:, :, columns] = output_factor

    with np.errstate(divide="ignore", invalid="ignore"):
        if selected_mode == "all":
            result /= factor
        else:
            # This reproduces IDL's slice_out[0:2047] assignment: with IDL's
            # one-dimensional indexing of a 2-D slice, only read zero changes.
            result[0] /= factor[0]
    return result


def detect_and_fix_cosmic_rays(
    dcounts: np.ndarray,
    saturation: np.ndarray,
    *,
    noise: float = 17.0,
    sigma_threshold: float = 10.0,
    fix: bool = True,
    only_read: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[CosmicRay]]:
    """Detect CRs in ``(npixel, ndifference)`` read differences."""

    dc = np.asarray(dcounts, dtype=np.float32)
    fixed = dc.copy()
    median = np.nanmedian(dc, axis=1)
    median[~np.isfinite(median)] = 0
    ngood = np.isfinite(dc).sum(axis=1)
    two = np.flatnonzero(ngood == 2)
    for p in two:
        lo, hi = np.nanmin(dc[p]), np.nanmax(dc[p])
        if (hi - lo) / max(lo, 1e-4) > 0.3:
            median[p] = max(lo, 1e-4)
    model = np.broadcast_to(median[:, None], dc.shape).copy()
    width = min(11, dc.shape[1])
    if dc.shape[1] > width:
        # MEDFILT2D(dCounts, 11, dim=2, /edge_copy, /even) in ap3dproc.pro
        model = numerics.idl_medfilt2d(dc, width, edge_copy=True, even=True)
        bad = ~np.isfinite(model)
        model[bad] = np.broadcast_to(median[:, None], dc.shape)[bad]
    variability = dln.mad(dc - median[:, None], axis=1, zero=True) / np.maximum(median, 0.001)
    variability[~np.isfinite(variability)] = 0
    variability[two] = 0.5
    sigma = np.maximum(dln.mad(dc - model, axis=1, zero=True), noise)
    sigma[~np.isfinite(sigma)] = noise
    sigma[two] = np.maximum(0.3 * median[two], noise)
    nsigma = (dc - model) / sigma[:, None]
    candidates = np.argwhere((nsigma > max(sigma_threshold, 3.0))
                             & (dc > noise * max(sigma_threshold, 3.0)))
    events: list[CosmicRay] = []
    for pixel, diff_index in candidates:
        read = int(diff_index + 1)
        if only_read is not None and abs(read - only_read) > 1:
            continue
        local_med = float(median[pixel])
        local_sigma = float(sigma[pixel])
        fix_error = local_sigma / np.sqrt(max(width - 1, 1))
        if fix:
            fixed[pixel, diff_index] = local_med
        events.append(
            CosmicRay(x=int(pixel),read=read,
                counts=float(dc[pixel, diff_index] - model[pixel, diff_index]),
                nsigma=float(nsigma[pixel, diff_index]),
                global_sigma=float(sigma[pixel]),fixed=fix,
                local_sigma=local_sigma,
                fix_error=fix_error if fix else 0.0))
    return fixed, median, variability, events


def fowler_sampling(
    cube: np.ndarray,
    good_reads: np.ndarray,
    readnoise: np.ndarray | float,
    *,
    nfowler: int = 10,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Collapse a corrected ramp using Fowler sampling.

    The mean of the first ``nfowler`` good reads is subtracted from the mean
    of the last ``nfowler`` good reads.  If fewer reads are available,
    ``nfowler`` is reduced to half the number of good reads, matching the IDL
    implementation.

    Parameters
    ----------
    cube
        Corrected ramp with read number on axis zero.
    good_reads
        One-dimensional integer indices of usable reads, in time order.
    readnoise
        Per-pixel read noise in ADU, or a scalar broadcastable to the output
        image.
    nfowler
        Requested number of reads in each of the beginning and ending samples.

    Returns
    -------
    image, sample_noise, nfowler_used
        Fowler-difference image, sampled read noise in ADU, and the number of
        reads actually used for each sample.
    """

    data = np.asarray(cube)
    reads = np.asarray(good_reads, dtype=int).ravel()
    if data.ndim != 3:
        raise ValueError("cube must have shape (nread, ny, nx)")
    if reads.size < 2:
        raise ValueError("Fowler sampling requires at least two good reads")
    if np.any(reads < 0) or np.any(reads >= data.shape[0]):
        raise ValueError("good_reads contains an index outside the ramp")
    requested = int(nfowler)
    if requested < 1:
        raise ValueError("nfowler must be at least one")

    nfowler_used = min(requested, reads.size // 2)
    if nfowler_used < 1:
        raise ValueError("No valid Fowler samples")
    beginning = reads[:nfowler_used]
    ending = reads[-nfowler_used:]
    image = data[ending].mean(axis=0) - data[beginning].mean(axis=0)
    sample_noise = np.asarray(readnoise, dtype=np.float32) * np.sqrt( 2.0 / nfowler_used)
    return image, sample_noise, nfowler_used


def up_the_ramp_sampling(
    cube: np.ndarray,
    good_reads: np.ndarray,
    readnoise: np.ndarray | float,
    gain: np.ndarray | float,
    *,
    science_nx: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse a corrected ramp with the IDL sequential linear fit.

    A slope is fitted against the original read indices and multiplied by one
    less than the number of good reads to produce integrated counts.  The
    sampled-noise expression follows Equation 1 of Rauscher et al. (2007) with
    ``m=1`` and therefore already includes the source Poisson contribution.

    Parameters
    ----------
    cube
        Corrected ramp with shape ``(nread, ny, nx)``.
    good_reads
        One-dimensional integer indices of usable reads, in time order.
    readnoise
        Scalar or ``(ny, science_nx)`` read-noise array in ADU.
    gain
        Scalar or ``(ny, science_nx)`` gain in electron/ADU.
    science_nx
        Number of leading columns containing science pixels.  Extra reference
        columns may remain in ``cube`` but are excluded from ``sample_noise``.

    Returns
    -------
    image, sample_noise
        Integrated image (including any reference columns) and the
        ``(ny, science_nx)`` sampled noise in ADU.
    """

    data = np.asarray(cube)
    reads = np.asarray(good_reads, dtype=int).ravel()
    if data.ndim != 3:
        raise ValueError("cube must have shape (nread, ny, nx)")
    if reads.size < 2:
        raise ValueError("Up-the-ramp sampling requires at least two good reads")
    if np.any(reads < 0) or np.any(reads >= data.shape[0]):
        raise ValueError("good_reads contains an index outside the ramp")
    if science_nx < 1 or science_nx > data.shape[2]:
        raise ValueError("science_nx must select columns present in cube")

    # These accumulator types and their update order intentionally follow
    # ap3dproc.pro. Algebraically equivalent centered/vectorized fits do not
    # reproduce IDL's FLTARR rounding at the bit level.
    shape = data.shape[1:]
    sumts = np.zeros(shape, dtype=np.float32)
    sums = np.zeros(shape, dtype=np.float32)
    count = np.zeros(shape, dtype=np.int16)
    sumt = np.zeros(shape, dtype=np.float32)
    sumt2 = np.zeros(shape, dtype=np.float32)
    for read in reads:
        sample = np.asarray(data[read], dtype=np.float32)
        good = np.isfinite(sample)
        tread = np.float32(read)
        sumts[good] += tread * sample[good]
        sums[good] += sample[good]
        count[good] += 1
        sumt[good] += tread
        sumt2[good] += np.float32(read * read)

    count_float = count.astype(np.float32)
    numerator = count_float * sumts - sumt * sums
    denominator = count_float * sumt2 - sumt**2
    if not np.any(denominator > 0):
        raise ValueError("Good reads do not span more than one read index")
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = numerator / denominator
    image = slope * np.float32(reads.size - 1)

    n_good = np.float32(reads.size)
    n_total = np.float32(data.shape[0])
    gain_image = np.asarray(gain, dtype=np.float32)
    noise_image = np.asarray(readnoise, dtype=np.float32)
    signal = image[:, :science_nx]
    sample_noise = np.sqrt(np.float32(12.0) * (n_good - np.float32(1.0))
                           / (n_total * (n_good + np.float32(1.0)))
                           * noise_image**2 + np.float32(6.0)
                           * (n_good**2 + np.float32(1.0))
                           / ( np.float32(5.0) * n_good * (n_good + np.float32(1.0)))
                           * signal * gain_image ) / gain_image
    return image, sample_noise


def process_array(
    raw_cube: np.ndarray,
    header: fits.Header | None = None,
    *,
    gain: np.ndarray | float | None = None,
    readnoise: np.ndarray | float | None = None,
    linearity: np.ndarray | None = None,
    linearity_mode: str = "idl",
    bpm: np.ndarray | None = None,
    dark: np.ndarray | None = None,
    flat: np.ndarray | None = None,
    littrow: np.ndarray | None = None,
    persistence_mask: np.ndarray | None = None,
    persistence_model: np.ndarray | None = None,
    persistence_trap: tuple | None = None,
    saturation_level: float = 65_000.0,
    fix_cosmic_rays: bool = True,
    detect_cosmic_rays: bool = True,
    fix_saturation: bool = True,
    fix_three_read_saturation: bool = False,
    iterative_cosmic_rays: bool = False,
    nfowler: int = 10,
    up_the_ramp: bool = False,
    output_electrons: bool = False,
    # IDL ap3dproc default (usereference unset). Only the plan-driven ap3d()
    # turns it on (IDL ap3d.pro: planstr.usereference, default 1); the
    # calibration paths (approcess, mkflat, apmkfluxcal) leave it off.
    use_reference: bool = False,
    q3fix: bool = False,
    refcorr_method: str = "idl",
    refcorr_coupling: Any = None,
    return_cube: bool = False,
    verbose: bool = False,
    debug: bool = False,
) -> ProcessResult:
    """Reduce an already-loaded APOGEE ramp array to calibrated 2-D images.

    Arrays use ``(nread, ny, nx)`` ordering. Most callers should use
    :func:`process_cube` with a decompressed FITS file or :func:`process_file`
    with a FITS or APZ file. ``linearity_mode="idl"`` reproduces the legacy
    IDL first-read-only behavior; use ``"all"`` for the intended correction
    of every read or ``"none"`` to disable it.
    ``refcorr_method`` selects the reference correction: ``"idl"`` (default,
    identical to IDL ``aprefcorr``) or ``"fitted"`` (reference output scaled
    by a per-amplifier coupling fitted from the frame; see
    :func:`reference_correct`).  ``refcorr_coupling`` passes a fixed coupling
    to the fitted method: a ``(4, 2)`` array or a
    :func:`load_reference_coupling` table entry (:func:`process_file` also
    accepts ``"table"`` and looks the entry up from the raw file name).

    The reduction includes bad-read handling, reference correction, detector
    calibrations, cosmic-ray and saturation treatment, ramp sampling,
    persistence subtraction, and flat-fielding. With ``verbose=True``, major
    stages are timestamped. The returned FITS header records the UTC processing
    start in ``AP3DTIME`` and elapsed seconds in ``AP3DSEC``.

    Persistence can be removed two ways.  ``persistence_trap`` = (TrapModel,
    amplitudes), from the exposure's apPersistModel and apTrapState (see
    :func:`read_persistence_trap`), subtracts the trap model's charge from
    every read after the dark, before the ramp fit.  ``persistence_model``
    is a 2-D image subtracted after the fit (the older interface).  The
    total removed is written to the ap2D's persistence HDU either way.
    """

    processing_started = perf_counter()
    processing_timestamp = datetime.now(timezone.utc)
    raw = np.asarray(raw_cube)
    if raw.ndim != 3 or raw.shape[1] != 2048 or raw.shape[2] not in (2048, 2560):
        raise ValueError("raw_cube must have shape (nread, 2048, 2048|2560)")
    nread = raw.shape[0]
    if nread < 2:
        raise ValueError("At least two reads are required")
    hdr = fits.Header() if header is None else header.copy()
    if verbose:
        _log(
            f"Processing ramp: shape={raw.shape}, "
            f"chip={hdr.get('CHIP', 'unknown')}, nread={nread}"
        )

    pre_bad = _detect_bad_reads(raw, debug=debug)
    if verbose:
        rejected = np.flatnonzero(pre_bad) + 1
        _log(
            "Initial reference RMS reads rejected: "
            + (", ".join(map(str, rejected)) if rejected.size else "none")
        )
    if raw.shape[2] == 2560:
        if verbose:
            _log("Applying reference-output and reference-pixel correction")
        cube, mask, ref_bad, _ = reference_correct(raw,hdr,keep_reference=use_reference,
                                                   q3fix=q3fix,method=refcorr_method,
                                                   coupling=refcorr_coupling,
                                                   verbose=verbose,debug=debug)
        bad_reads = pre_bad | ref_bad
    else:
        cube = raw.astype(np.float32)
        mask = np.zeros((2048, 2048), dtype=np.uint16)
        ref_bad = np.zeros(nread, dtype=bool)
        bad_reads = pre_bad
    if verbose:
        rejected = np.flatnonzero(bad_reads) + 1
        _log(
            "Combined reads rejected: "
            + (", ".join(map(str, rejected)) if rejected.size else "none")
        )
    if (~bad_reads).sum() < 2:
        raise ValueError(
            "Not enough good reads after reference checks: "
            f"{(~bad_reads).sum()} of {nread} remain; "
            f"initial RMS rejected reads "
            f"{(np.flatnonzero(pre_bad) + 1).tolist()}, "
            f"reference-pattern check rejected reads "
            f"{(np.flatnonzero(ref_bad) + 1).tolist()}. "
            "Run with verbose=True, debug=True for per-read statistics."
        )
    cube = _interpolate_bad_reads(cube, bad_reads)
    good_reads = np.flatnonzero(~bad_reads)
    if verbose and bad_reads.any():
        _log(f"Interpolated {bad_reads.sum()} rejected read(s)")

    science_nx = 2048
    if bpm is not None:
        b = np.asarray(bpm)
        bad = b > 0
        mask[bad] |= b[bad].astype(mask.dtype)
        bad_y, bad_x = np.nonzero(bad)
        # The working cube can still contain the 512-column reference output.
        # BPM coordinates apply only to the first 2048 science columns.
        cube[:, bad_y, bad_x] = 0
    if littrow is not None:
        mask[np.asarray(littrow) == 1] |= PIXMASK.getval("LITTROW_GHOST")
    if persistence_mask is not None:
        p = np.asarray(persistence_mask)
        mask[(p & 1) != 0] |= PIXMASK.getval("PERSIST_HIGH")
        mask[(p & 2) != 0] |= PIXMASK.getval("PERSIST_MED")
        mask[(p & 4) != 0] |= PIXMASK.getval("PERSIST_LOW")

    linearity_mode = str(linearity_mode).lower()
    if linearity_mode not in {"idl", "all", "none"}:
        raise ValueError("linearity_mode must be 'idl', 'all', or 'none'")
    if linearity is not None and linearity_mode != "none":
        if verbose:
            _log(
                "Applying detector linearity correction "
                f"(mode={linearity_mode})"
            )
        science = _apply_linearity(cube[:, :, :science_nx],
                                   linearity,mode=linearity_mode,)
        cube[:, :, :science_nx] = science
    elif linearity is not None and verbose:
        _log("Skipping detector linearity correction (mode=none)")
    if dark is not None:
        if verbose:
            _log("Subtracting dark ramp")
        dark_cube = np.asarray(dark, dtype=np.float32)
        if dark_cube.shape[0] < nread or dark_cube.shape[1:] != (2048, 2048):
            raise ValueError("dark must have shape (>=nread, 2048, 2048)")
        cube[:, :, :science_nx] -= dark_cube[:nread]
    else:
        dark_cube = None
    # Persistence from the trap model (apTrapState + apPersistModel): the
    # charge the traps release by each read, subtracted read by read before
    # the ramp fit (it decays during the exposure, so it is not a constant
    # rate).  Its total over the exposure is kept for the output HDU and
    # the Poisson variance.
    persist_total = None
    if persistence_trap is not None:
        from .cal import persisttrap
        trap_model, amplitudes = persistence_trap
        if verbose:
            _log(f"Subtracting trap-model persistence ({trap_model.npix} pixels)")
        charge = persisttrap.read_model(amplitudes, trap_model, nread,
                                        persisttrap.READTIME)
        cube[:, trap_model.yy, trap_model.xx] -= charge
        persist_total = np.zeros((2048, 2048), np.float32)
        persist_total[trap_model.yy, trap_model.xx] = charge[-1]

    ny, nx = cube.shape[1:]
    sat_info = np.zeros((ny, nx, 3), dtype=np.int32)
    variability = np.zeros((ny, nx), dtype=np.float32)
    sat_error = np.zeros((ny, nx), dtype=np.float32)
    median_dcounts = np.zeros((ny, nx), dtype=np.float32)
    cosmic_rays: list[CosmicRay] = []
    if verbose:
        _log("Scanning detector rows for saturation and cosmic rays")

    for y in range(ny):
        if verbose and (y == 0 or (y + 1) % 256 == 0 or y == ny - 1):
            _log(f"  row {y + 1:4d}/{ny}")
        ramp = cube[:, y, :].T.astype(np.float32)
        saturated = ramp > saturation_level
        sat_pixels = np.flatnonzero(saturated.any(axis=1))
        for x in sat_pixels:
            first = int(np.flatnonzero(saturated[x])[0])
            ramp[x, first:] = np.nan
            sat_info[y, x] = (1, first, nread - first)
            if x < science_nx:
                mask[y, x] |= PIXMASK.getval("SATPIX")

        dcounts = np.diff(ramp, axis=1)
        if detect_cosmic_rays and nread > 2:
            dcounts, med, row_var, events = detect_and_fix_cosmic_rays(
                dcounts,sat_info[y],
                noise=float(np.nanmedian(readnoise) if readnoise is not None else 12.0)
                * np.sqrt(2.0),fix=fix_cosmic_rays)
            variability[y] = row_var
            for event in events:
                event.y = y
                cosmic_rays.append(event)
                if event.x < science_nx:
                    mask[y, event.x] |= PIXMASK.getval("CRPIX")
        else:
            med = np.nanmedian(dcounts, axis=1)

        ngood = np.isfinite(dcounts).sum(axis=1)
        threshold = 1 if fix_three_read_saturation and nread == 3 else 2
        unfixable = (sat_info[y, :, 0] == 1) & (ngood < threshold)
        dcounts[unfixable] = 0.0
        unfixable_science = np.flatnonzero(unfixable)
        unfixable_science = unfixable_science[unfixable_science < science_nx]
        mask[y, unfixable_science] |= PIXMASK.getval("UNFIXABLE")
        for x in np.flatnonzero((sat_info[y, :, 0] == 1) & ~unfixable):
            start = max(sat_info[y, x, 1] - 1, 0)
            if fix_saturation:
                dcounts[x, start:] = med[x]
                # IDL: variability_im * (med_dCounts > 0.0001) * satmask[..,2],
                # all single precision (a Python float would promote to float64).
                sigma = np.float32(variability[y, x]) * np.fmax(np.float32(med[x]), np.float32(1e-4))
                sat_error[y, x] = sigma * np.float32(sat_info[y, x, 2])
            else:
                dcounts[x, start:] = 0.0

        first = np.nan_to_num(ramp[:, 0], nan=0.0)
        science_first = first[:science_nx]
        science_first[(mask[y] & PIXMASK.getval("UNFIXABLE")) != 0] = 0
        fixed = np.empty_like(ramp)
        fixed[:, 0] = first
        fixed[:, 1:] = first[:, None] + np.cumsum(dcounts, axis=1)
        # AP3DPROC stores ROUND(slice_fixed) back into its LONG cube before
        # fitting the ramp. This affects every pixel, not only CR/saturation.
        cube[:, y, :] = np.rint(fixed.T)
        median_dcounts[y] = np.nanmedian(dcounts, axis=1)

    # The IDL neighbor iteration contains a likely diagonal-only condition
    # ``j ne ix and k ne iy``.  Do not silently reproduce that ambiguity.
    if iterative_cosmic_rays:
        raise NotImplementedError(
            "Iterative neighboring-pixel CR detection should be ported only "
            "after deciding whether IDL's diagonal-only neighbor test is intended"
        )

    gain_image = (
        np.ones((ny, science_nx), dtype=np.float32)
        if gain is None
        else _expand_quadrants(gain, (ny, science_nx))
        if np.asarray(gain).size == 4
        else np.broadcast_to(gain, (ny, science_nx)).astype(np.float32)
    )
    noise_image = (
        np.full((ny, science_nx), 12.0, dtype=np.float32)
        if readnoise is None
        else _expand_quadrants(readnoise, (ny, science_nx))
        if np.asarray(readnoise).size == 4
        else np.broadcast_to(readnoise, (ny, science_nx)).astype(np.float32)
    )

    if not up_the_ramp:
        image, sample_noise, nf = fowler_sampling(cube,good_reads,
                                                  noise_image,nfowler=nfowler)
        if verbose:
            _log(f"Collapsing ramp with Fowler sampling (Nfowler={nf})")
    else:
        if verbose:
            _log(
                f"Collapsing ramp with up-the-ramp sampling "
                f"({good_reads.size} good reads)"
            )
        image, sample_noise = up_the_ramp_sampling(cube,good_reads,noise_image,
                                                gain_image,science_nx=science_nx)

    if use_reference and image.shape[1] == 2560:
        ref = image[:, 2048:].copy()
        # IDL uses MEDIAN(ref, DIM=1) without /EVEN. Because the reference
        # output has 512 columns, it selects the upper middle value rather
        # than averaging the central pair as np.median would.
        ref_profile = numerics.median(ref, axis=1).astype(np.float32)
        smooth_profile = numerics.idl_medfilt1d(ref_profile, 7,
                                                dtype=np.float32)
        ref -= smooth_profile[:, None]
        science = image[:, :2048].copy()
        _reference_subtract_image(science, ref)
        image = science
    else:
        image = image[:, :science_nx]

    pmodel = None if persistence_model is None else np.asarray(
        persistence_model, dtype=np.float32
    )
    if pmodel is not None:
        if verbose:
            _log("Subtracting supplied persistence model")
        if pmodel.shape != image.shape:
            raise ValueError("persistence_model must match the 2-D science image")
        image -= pmodel
    if persist_total is not None:
        # Already subtracted read by read: only recorded and used in the
        # variance below.
        pmodel = persist_total if pmodel is None else pmodel + persist_total

    # ap3dproc.pro: "x > 0" floors and "varim*(1-m) + m*99999999." masking.
    # Both keep IDL's NaN behaviour: NaN > 0 is 0 (np.fmax), and a NaN
    # variance stays NaN under the mask arithmetic (its error becomes 1).
    def flag_bad(values, selected):
        """Set the selected variances to BAD_VARIANCE in float32, as IDL's
        arithmetic does.
        """
        flag = np.asarray(selected).astype(np.float32)
        return values * (np.float32(1.0) - flag) + flag * BAD_VARIANCE

    variance = np.zeros_like(image, dtype=np.float32)
    if not up_the_ramp:
        variance += np.fmax((image + (pmodel if pmodel is not None else 0)) / gain_image, np.float32(0.0))
    if dark_cube is not None:
        variance += np.fmax(dark_cube[nread - 1] / gain_image, np.float32(0.0))
    variance += sample_noise**2
    if fix_saturation:
        # sat_error is a sigma over the cube's full width (2560 with the
        # reference output); add its square for the science columns only.
        variance += sat_error[:, :science_nx] ** 2
    else:
        variance = flag_bad(variance, sat_info[:, :science_nx, 0] != 0)
    variance = flag_bad(variance, (mask & PIXMASK.getval("UNFIXABLE")) != 0)
    if fix_cosmic_rays:
        for event in cosmic_rays:
            if event.x < science_nx:
                variance[event.y, event.x] += np.float32(event.fix_error) ** 2  # a sigma
    else:
        variance = flag_bad(variance, (mask & PIXMASK.getval("CRPIX")) != 0)
    variance = flag_bad(variance, (mask & PIXMASK.getval("BADPIX")) != 0)

    if flat is not None:
        if verbose:
            _log("Applying flat-field correction")
        flat_image = np.asarray(flat, dtype=np.float32)
        if flat_image.shape != image.shape:
            raise ValueError("flat must match the 2-D science image")
        image /= flat_image
        variance /= flat_image**2
    if output_electrons:
        image *= gain_image
        variance *= gain_image**2

    finite_var = variability[:, :science_nx][(sat_info[:, :science_nx, 0] == 0)
                                             & ((mask & PIXMASK.getval("CRPIX")) == 0)
                                             & (median_dcounts[:, :science_nx] > 40)]
    if finite_var.size == 0:
        finite_var = variability[:, :science_nx][(sat_info[:, :science_nx, 0] == 0)
                                                 & (median_dcounts[:, :science_nx] > 20)]
    global_variability = float(np.median(finite_var)) if finite_var.size else -1.0
    # IDL "sqrt(varim) > 1": a NaN (e.g. negative up-the-ramp variance)
    # becomes 1, which np.fmax reproduces; np.maximum would keep the NaN.
    error = np.fmax(np.sqrt(variance), np.float32(1.0))
    _update_header(hdr,nread=nread,gain=float(np.median(gain_image)),
        # AP3DPROC uses MEDIAN([sample_noise]) without /EVEN. The helper also
        # ignores the minority of non-finite per-pixel noise estimates.
        readnoise=float(numerics.median(sample_noise[np.isfinite(sample_noise)])),
        up_the_ramp=up_the_ramp,
        nfowler=None if up_the_ramp else nf,
        global_variability=global_variability,
        output_electrons=output_electrons)
    if verbose:
        nsat = int(np.count_nonzero(mask & PIXMASK.getval("SATPIX")))
        nunfix = int(np.count_nonzero(mask & PIXMASK.getval("UNFIXABLE")))
        nbad = int(np.count_nonzero(mask & PIXMASK.getval("BADPIX")))
        _log(
            f"Reduction summary: bad={nbad}, CR={len(cosmic_rays)}, "
            f"saturated={nsat}, unfixable={nunfix}, "
            f"global variability={global_variability:.4f}"
        )
    processing_seconds = perf_counter() - processing_started
    hdr["AP3DTIME"] = (
        processing_timestamp.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "UTC start of Python AP3D processing")
    hdr["AP3DSEC"] = (processing_seconds,
                      "Python AP3D array processing time (seconds)")
    if verbose:
        _log(f"Completed array processing in {processing_seconds:.2f} s",
            processing_started)
    return ProcessResult(flux=image.astype(np.float32),error=error.astype(np.float32),
                         mask=mask,header=hdr,cosmic_rays=cosmic_rays,
                         saturation=sat_info[:, :science_nx],
                         fixed_cube=cube if return_cube else None,
                         persistence_model=pmodel,read_mask=bad_reads,
                         global_variability=global_variability)


def _update_header(
    header: fits.Header,
    *,
    nread: int,
    gain: float,
    readnoise: float,
    up_the_ramp: bool,
    nfowler: int | None,
    global_variability: float,
    output_electrons: bool,
) -> None:
    """Record sampling, noise, timing, and output-unit metadata in-place."""

    header["GAIN"] = (gain, "Median gain in electron/ADU")
    header["RDNOISE"] = (readnoise, "Median sampled read noise")
    header.add_history("AP3D Python 3-D to 2-D processing")
    header.add_history("Up-the-ramp sampling" if up_the_ramp
                       else f"Fowler sampling, Nfowler={nfowler}")
    header.add_history(
        f"AP3D: Global fractional variability = {global_variability:.3f}"
    )
    if header.get("NFRAMES") != nread:
        header["EXPTIME"] = nread * 10.647
    if "DATE-OBS" in header and "EXPTIME" in header:
        mid = Time(header["DATE-OBS"], format="isot", scale="utc") + TimeDelta(
            0.5 * float(header["EXPTIME"]), format="sec"
        )
        header["UT-MID"] = (mid.isot, "Date at midpoint of exposure")
        header["JD-MID"] = (mid.jd, "JD at midpoint of exposure")
    header["BUNIT"] = "electron" if output_electrons else "ADU"
    for key in ("CHECKSUM", "DATASUM"):
        if key in header:
            del header[key]


def read_ramp(
    filename: str | Path,
    max_read: int | None = None,
    *,
    verbose: bool = False,
) -> tuple[np.ndarray, fits.Header]:
    """Read a decompressed APOGEE 3-D FITS ramp."""

    filename = Path(filename)
    if filename.suffix.lower() == ".apz":
        raise ValueError(
            "read_ramp() requires a decompressed FITS file; "
            "use process_file() for APZ inputs"
        )

    # Raw APOGEE reads use FITS BZERO/BSCALE to represent unsigned integers.
    # Astropy cannot apply that scaling with strict memory mapping enabled.
    with fits.open(filename, memmap=False, uint=True) as hdul:
        header = hdul[0].header.copy()
        if hdul[0].data is not None and hdul[0].data.ndim == 3:
            cube = np.asarray(hdul[0].data)
        else:
            image_hdus = [hdu for hdu in hdul[1:] if hdu.data is not None]
            images = [hdu.data for hdu in image_hdus]
            if max_read is not None:
                images = images[:max_read]
            if len(images) < 2:
                raise ValueError("Ramp file contains fewer than two image reads")
            cube = np.stack(images)
            # APZ primary headers can omit detector metadata that is retained
            # in the compressed-image extensions.
            if image_hdus:
                header.extend(image_hdus[0].header, update=True)
    if max_read is not None:
        cube = cube[:max_read]
    return cube, header


def load_raw_ramp(
    filename,
    *,
    max_read=None,
    temporary_directory=None,
    keep_temporary=False,
    unlock=False,
    verbose=False,
):
    """Load an APOGEE raw ramp, decompressing APZ input when necessary.

    Parameters
    ----------
    filename : str or Path
        Raw FITS or APZ ramp.
    max_read : int, optional
        Maximum number of reads to load.
    temporary_directory : str or Path, optional
        Directory used for APZ decompression.
    keep_temporary : bool, optional
        Keep the unpacked fits file. Default is False.
    unlock : bool, optional
        Clear an existing decompression lock.
    verbose : bool, optional
        Print decompression information.

    Returns
    -------
    cube : ndarray
        Raw ramp with shape ``(nread, ny, nx)``.
    header : fits.Header
        Raw ramp header.
    """
    input_file = Path(filename)
    temporary_file = None
    created_temporary = False

    try:
        if input_file.suffix.lower() == ".apz":
            if temporary_directory is None:
                temporary_directory = Path(utils.localdir()) / "ap3d"
            else:
                temporary_directory = Path(temporary_directory)

            temporary_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            temporary_file = (
                temporary_directory
                / f"{input_file.stem}.fits"
            )

            if not temporary_file.exists():
                created_temporary = True
                apzip.unzip(
                    str(input_file),
                    fitsdir=str(temporary_directory),
                    unlock=unlock,
                    silent=not verbose,
                )

            if not temporary_file.exists():
                raise RuntimeError(
                    "APZ decompression did not create "
                    f"{temporary_file}"
                )

            ramp_file = temporary_file

        else:
            ramp_file = input_file

        return read_ramp(
            ramp_file,
            max_read=max_read,
            verbose=verbose,
        )

    finally:
        if (created_temporary and temporary_file is not None
            and temporary_file.exists() and not keep_temporary):
            temporary_file.unlink()

            
def read_persistence_trap(trap_state, persist_model):
    """(TrapModel, amplitudes) for ``process_array(persistence_trap=...)``.

    ``trap_state`` is the exposure's apTrapState file and
    ``persist_model`` the apPersistModel it was made with (checked against
    the state's PMODEL card when the model file has its ID in its name).
    """
    from .. import datamodel as dm
    from .cal import persisttrap
    state = dm.read_files("TrapState", str(trap_state))
    model = persisttrap.model_from_file(dm.read_files("PersistModel", str(persist_model)))
    amplitudes = np.asarray(state.amplitudes, np.float32)
    if amplitudes.shape != (len(model.taus), model.npix):
        raise ValueError(f"{trap_state}: amplitudes {amplitudes.shape} do not match "
                         f"{persist_model} ({len(model.taus)} families, {model.npix} pixels)")
    pmid = state.header.get("PMODEL")
    if pmid is not None and f"-{int(pmid)}." not in Path(str(persist_model)).name:
        raise ValueError(f"{trap_state} was made with apPersistModel {pmid}, "
                         f"not {persist_model}")
    return model, amplitudes


def process_cube(
    filename: str | Path,
    *,
    max_read: int | None = None,
    verbose: bool = False,
    debug: bool = False,
    **options: Any,
) -> ProcessResult:
    """Process one decompressed APOGEE 3-D FITS ramp.

    APZ decompression intentionally belongs to :func:`process_file`, the
    orchestration layer. Calibration arrays and reduction settings are passed
    through ``options`` to :func:`process_array`. With ``verbose=True``, ramp
    loading and total elapsed time are reported with UTC timestamps.
    """

    started = perf_counter()
    filename = Path(filename)
    if filename.suffix.lower() == ".apz":
        raise ValueError("process_cube() requires a decompressed FITS file; "
                         "use process_file() for APZ inputs")
    if verbose:
        _log(f"Reading decompressed ramp: {filename}", started)
    cube, header = read_ramp(filename, max_read=max_read, verbose=verbose)
    if verbose:
        _log(f"Loaded ramp with shape {cube.shape} and dtype {cube.dtype}",
            started)
    result = process_array(cube,header,verbose=verbose,debug=debug,**options)
    if verbose:
        _log("Finished decompressed-ramp processing", started)
    return result


def read_calibrations(
    *,
    detector: str | Path | None = None,
    bpm: str | Path | None = None,
    dark: str | Path | None = None,
    flat: str | Path | None = None,
    littrow: str | Path | None = None,
    persistence_mask: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Read the calibration HDUs consumed by :func:`process_cube`."""

    result: dict[str, np.ndarray] = {}
    if detector is not None:
        with fits.open(detector, memmap=True) as hdul:
            result["readnoise"] = np.asarray(hdul[1].data)
            result["gain"] = np.asarray(hdul[2].data)
            linearity = np.asarray(hdul[3].data)
            # FITS reverses the IDL (x,y,coefficient) axis order.
            if linearity.ndim == 3 and linearity.shape[0] == 3:
                linearity = np.moveaxis(linearity, 0, -1)
            # Per-output files are IDL (output, coefficient), which Astropy
            # reads as (coefficient, output).
            elif (
                linearity.ndim == 2
                and linearity.shape[0] != 4
                and linearity.shape[1] == 4
            ):
                linearity = linearity.T
            result["linearity"] = linearity
            names = [h.name.upper() for h in hdul]
            if "REFCOUPLING" in names:
                from .cal.refcoupling import table_to_coupling
                result["refcorr_coupling"] = table_to_coupling(
                    hdul[names.index("REFCOUPLING")].data, source=Path(detector).name)
    for name, filename in (
        ("bpm", bpm),
        ("flat", flat),
        ("littrow", littrow),
        ("persistence_mask", persistence_mask),
    ):
        if filename is not None:
            result[name] = fits.getdata(filename)
    if dark is not None:
        with fits.open(dark, memmap=True) as hdul:
            # Normal apDark products store the complete dark ramp as a
            # 3-D image (often in extension 1) and can have additional HDUs
            # with unrelated dimensions.  Use the first 3-D image rather
            # than attempting to stack every nonempty extension.
            dark_cube = next((np.asarray(hdu.data)
                              for hdu in hdul
                              if hdu.data is not None and hdu.data.ndim == 3),None)
            if dark_cube is None:
                # Older products can store one 2-D read per extension.
                reads = [
                    np.asarray(hdu.data)
                    for hdu in hdul[1:]
                    if hdu.data is not None and hdu.data.ndim == 2
                ]
                if len(reads) < 2:
                    raise ValueError(
                        f"Dark calibration {dark} contains neither a 3-D "
                        "ramp nor at least two 2-D read images"
                    )
                shape = reads[0].shape
                matching_reads = [read for read in reads if read.shape == shape]
                if len(matching_reads) != len(reads):
                    raise ValueError(
                        f"Dark calibration {dark} has 2-D image extensions "
                        "with inconsistent shapes"
                    )
                dark_cube = np.stack(matching_reads)
            result["dark"] = dark_cube
    return result


def _add_provenance_header(
    result: ProcessResult,
    *,
    output: str | Path,
    detector: str | Path | None,
    bpm: str | Path | None,
    dark: str | Path | None,
    flat: str | Path | None,
    littrow: str | Path | None,
    persistence_mask: str | Path | None,
    up_the_ramp: bool,
    nfowler: int,
    fix_cosmic_rays: bool,
    fix_saturation: bool,
) -> None:
    """Add IDL-compatible software, calibration, and processing provenance."""

    header = result.header
    reduction_version = utils.reduction_version()
    header["V_APRED"] = (utils.software_version(), "apogee software version")
    header["APRED"] = (reduction_version, "apogee reduction version")
    header["LONGSTRN"] = ("OGIP 1.0",
                          "The OGIP long string convention may be used.")

    calibrations = (("BPMFILE", bpm, "bpm file", "BAD PIXEL MASK"),
                    ("DETFILE", detector, "det file", "DETECTOR"),
                    ("DARKFILE", dark, "dark file", "Dark Current Correction"),
                    ("FLATFILE", flat, "flat file", "Flat Field Correction"),
                    ("LITTROW", littrow, "littrow file", "Littrow ghost mask"),
                    ("PERSIST",persistence_mask,"persist mask file",
                     "Persistence mask"))
    for keyword, filename, comment, label in calibrations:
        if filename is not None:
            value = str(filename)
            header[keyword] = (value, comment)
            header.add_history(f'AP3D: {label} file="{value}"')

    unit = "electrons" if header.get("BUNIT") == "electron" else "ADU"
    header.add_history("AP3D: "
                       + datetime.now().astimezone().strftime("%a %b %d %H:%M:%S %Y"))
    header.add_history(f"AP3D: {getpass.getuser()} on {socket.gethostname()}")
    header.add_history(f"AP3D: Python {platform.python_version()} "
                       f"{platform.system().lower()} {platform.machine()}")
    header.add_history(
        f"AP3D: APOGEE Reduction Pipeline Version: {reduction_version}")
    header.add_history(f"AP3D: Output File: {output}")
    header.add_history(f"AP3D: HDU1 - image ({unit})")
    header.add_history(f"AP3D: HDU2 - error ({unit})")
    header.add_history("AP3D: HDU3 - flag mask")
    header.add_history("AP3D:        1 - bad pixels")
    header.add_history("AP3D:        2 - cosmic ray")
    header.add_history("AP3D:        4 - saturated")
    header.add_history("AP3D:        8 - unfixable")
    if result.persistence_model is not None:
        header.add_history("AP3D: HDU4 - persistence correction (ADU)")

    nbad = int(np.count_nonzero(result.mask & PIXMASK.getval("BADPIX")))
    ncr = int(np.count_nonzero(result.mask & PIXMASK.getval("CRPIX")))
    nsat = int(np.count_nonzero(result.mask & PIXMASK.getval("SATPIX")))
    nunfixable = int(np.count_nonzero(result.mask & PIXMASK.getval("UNFIXABLE")))
    nfixed_saturation = nsat - nunfixable if fix_saturation else 0
    header.add_history(f"AP3D: {nbad} pixels are bad")
    header.add_history(f"AP3D: {ncr} pixels have cosmic rays")
    if fix_cosmic_rays:
        header.add_history("AP3D: Cosmic Rays FIXED")
    header.add_history(f"AP3D: {nsat} pixels are saturated")
    if fix_saturation:
        header.add_history(f"AP3D: {nfixed_saturation} saturated pixels FIXED")
    header.add_history(f"AP3D: {nunfixable} pixels are unfixable")
    if up_the_ramp:
        header.add_history("AP3D: UP-THE-RAMP Sampling")
    else:
        header.add_history(f"AP3D: Fowler Sampling, Nfowler={nfowler}")


def write_ap2d(
    filename: str | Path,
    result: ProcessResult,
    *,
    overwrite: bool = False,
    integer_output: bool = False,
) -> None:
    """Write an APOGEE-style ap2D product.

    Nonfinite flux values are written as zero to match the operational IDL
    product convention. Their validity remains encoded in the pixel mask.
    Nonfinite uncertainties are written as ``1e10`` to reproduce the IDL
    ``errout`` convention. This differs from an ordinary flagged pixel, whose
    finite variance is ``BAD_VARIANCE`` and whose error is therefore about
    ``1e4``.

    The HDUs are the ``"2D"`` layout of :mod:`apogee_drp.datamodel.layouts`.
    """

    flux = np.nan_to_num(result.flux,nan=0.0,posinf=0.0,neginf=0.0,)
    error = np.nan_to_num(result.error,nan=NONFINITE_ERROR,
                          posinf=NONFINITE_ERROR,neginf=NONFINITE_ERROR)
    if integer_output:
        flux = np.rint(flux).astype(np.int32)
        error = np.rint(error).astype(np.int32)
    chip = ChipFrame(flux=flux, err=error, mask=result.mask.astype(np.uint16),
                     header=result.header)
    if result.persistence_model is not None:
        chip.extra["persist"] = result.persistence_model
    layout = dm.layout("2D")
    unit = result.header.get("BUNIT", "ADU")
    if unit != "ADU":
        # The layout's flux/error BUNIT is ADU; keep the frame's own unit.
        for name in ("flux", "err"):
            header = new_header(layout.spec(name))
            header["BUNIT"] = (unit, header.comments["BUNIT"])
            chip.io.headers[name] = header
    if integer_output:
        chip.io.dtypes.update(flux=np.dtype(np.int32), err=np.dtype(np.int32))
    dm.write_files(chip, "2D", str(filename), overwrite=overwrite, checksum=True)


def process_file(
    filename: str | Path,
    output: str | Path,
    *,
    detector: str | Path | None = None,
    bpm: str | Path | None = None,
    dark: str | Path | None = None,
    flat: str | Path | None = None,
    littrow: str | Path | None = None,
    persistence_mask: str | Path | None = None,
    trap_state: str | Path | None = None,
    persist_model: str | Path | None = None,
    overwrite: bool = False,
    max_read: int | None = None,
    verbose: bool = False,
    debug: bool = False,
    header_cards: Callable[[ProcessResult], Mapping[str, Any]] | None = None,
    **options: Any,
) -> ProcessResult:
    """Reduce a raw APOGEE ramp and write an ``ap2D`` FITS product.

    ``trap_state`` (the exposure's apTrapState) and ``persist_model`` (its
    apPersistModel), given together, turn on the trap-model persistence
    correction (see :func:`process_array`).

    This orchestration entry point loads calibrations, decompresses APZ input
    with :mod:`apogee_drp.utils.apzip`, reduces the resulting 3-D FITS ramp,
    writes the multi-extension product, and removes the temporary FITS file.
    Extra reduction settings, including ``linearity_mode``, are forwarded to
    :func:`process_array` through ``options``.

    With ``verbose=True``, messages contain UTC timestamps and cumulative
    elapsed times. The final time includes calibration I/O, APZ decompression,
    numerical processing, and output writing.

    ``header_cards``, if given, is called with the reduced result before it
    is written; the cards it returns (keyword -> value or (value, comment))
    are added to the primary header. The nightly ``ap3d`` uses it to write
    the exposure QA check (``QAMASK``, ``QAFLUX``) into the chip-b header.
    """

    started = perf_counter()
    input_file = Path(filename)
    # The settings for the header cards, taken before "table" becomes an array
    # (a coupling passed as an array or table entry is recorded as "given")
    coupling = options.get("refcorr_coupling")
    settings3d = Settings3D.from_options(dict(
        options, refcorr_coupling=(coupling if coupling is None or isinstance(coupling, str)
                                   else "given")))
    if options.get("refcorr_coupling", "") is None:
        # None is the default: no explicit coupling (the detector file's is used)
        options.pop("refcorr_coupling")
    if isinstance(options.get("refcorr_coupling"), str):
        if options["refcorr_coupling"] != "table":
            raise ValueError("refcorr_coupling must be 'table', an array or a table entry")
        options["refcorr_coupling"] = _coupling_from_filename(input_file)
    if verbose:
        _log(f"Input raw ramp: {input_file}", started)
        for label, value in (
            ("detector", detector),
            ("BPM", bpm),
            ("dark", dark),
            ("flat", flat),
            ("Littrow", littrow),
            ("persistence mask", persistence_mask),
            ("trap state", trap_state),
            ("persistence trap model", persist_model),
        ):
            if value is not None:
                _log(f"Using {label}: {value}", started)
    calibrations = read_calibrations(detector=detector,bpm=bpm,
                                     dark=dark,flat=flat,littrow=littrow,
                                     persistence_mask=persistence_mask)
    if (trap_state is None) != (persist_model is None):
        raise ValueError("trap_state and persist_model must be given together")
    if trap_state is not None:
        calibrations["persistence_trap"] = read_persistence_trap(trap_state, persist_model)
    if "refcorr_coupling" in options:
        # an explicit coupling overrides the detector file's
        calibrations.pop("refcorr_coupling", None)
    if verbose:
        shapes = ", ".join(
            f"{name}={np.shape(value)}" for name, value in calibrations.items()
        )
        _log(f"Calibration shapes: {shapes}", started)

    temporary_file = None
    try:
        cube_file = input_file
        if input_file.suffix.lower() == ".apz":
            if verbose:
                _log("Starting APZ decompression", started)

            temporary_directory = Path(utils.localdir())
            temporary_directory.mkdir(parents=True, exist_ok=True)
            cube_file = temporary_directory / f"{input_file.stem}.fits"
            temporary_file = cube_file

            apzip.unzip(str(input_file), clobber=True, delete=False, silent=not verbose,
                        fitsdir=str(temporary_directory))

            if not cube_file.exists():
                raise RuntimeError(f"APZ decompression did not create expected file {cube_file}")

            if verbose:
                _log("Finished APZ decompression", started)

        result = process_cube(cube_file, max_read=max_read, **calibrations,
                              verbose=verbose, debug=debug, **options)

    finally:
        if temporary_file is not None and temporary_file.exists():
            temporary_file.unlink()

    _add_provenance_header(result,output=output,detector=detector,bpm=bpm,
                           dark=dark,flat=flat,littrow=littrow,
                           persistence_mask=persistence_mask,
                           up_the_ramp=bool(options.get("up_the_ramp", False)),
                           nfowler=int(options.get("nfowler", 10)),
                           fix_cosmic_rays=bool(options.get("fix_cosmic_rays", True)),
                           fix_saturation=bool(options.get("fix_saturation", True)))
    if trap_state is not None:
        result.header["TRAPFILE"] = (os.path.basename(str(trap_state)), "apTrapState file")
        result.header["PMODFILE"] = (os.path.basename(str(persist_model)),
                                     "apPersistModel file")
        result.header.add_history("AP3D: persistence removed read by read (trap model)")
    # The settings used (no comment: the card is near 80 characters)
    result.header["AP3DSET"] = settings3d.as_card()
    result.header["AP3DREF"] = (settings3d.reference_card(),
                                "ap3d reference correction method[/coupling]")
    if header_cards is not None:
        for keyword, value in header_cards(result).items():
            result.header[keyword] = value
    if verbose:
        _log(f"Writing ap2D product: {output}", started)
    write_ap2d(output, result, overwrite=overwrite)
    if verbose:
        _log(f"Finished processing {input_file.name}", started)
    return result


def _per_chip_values(
    value: Any,
    chips: Sequence[str],
    *,
    label: str,
) -> dict[str, Any]:
    """Normalize a scalar, mapping, or chip-length sequence."""
    if isinstance(value, Mapping):
        missing = [chip for chip in chips if chip not in value]
        if missing:
            raise ValueError(
                f"{label} is missing chip(s): {', '.join(missing)}"
            )
        return {chip: value[chip] for chip in chips}
    if value is None or np.ndim(value) == 0:
        return {chip: value for chip in chips}
    values = list(value)
    if len(values) != len(chips):
        raise ValueError(
            f"{label} must be scalar or contain one value per chip"
        )
    return dict(zip(chips, values))


def _trap_files(load, persistmodelid, number, chip, mjd=None):
    """apTrapState and apPersistModel files for one exposure and chip.

    Returns ({}, None) when there is no trap model for this chip (no ID,
    no apPersistModel file for the chip -- only chips with persistence have
    one -- or an old IDL-format file without PMODEL = 'TRAP').  Otherwise ({"trap_state": ..., "persist_model": ...}, missing),
    where ``missing`` is the apTrapState file if the nightly history step
    (makehist) has not made it, else None.
    """
    if persistmodelid is None or int(persistmodelid) <= 0:
        return {}, None
    model = load.filename("PersistModel", mjd=int(persistmodelid), chip=chip)
    if not Path(model).exists():
        return {}, None
    if str(fits.getheader(model).get("PMODEL", "")).strip().upper() != "TRAP":
        return {}, None  # an old IDL-format apPersistModel: not used
    state = load.filename("TrapState", num=int(number), mjd=mjd, chip=chip)
    files = {"trap_state": state, "persist_model": model}
    return files, (None if Path(state).exists() else state)


def process_exposures(
    exposures: int | Sequence[int] | np.ndarray,
    *,
    load: Any,
    detectorid: int | None = None,
    darkid: int | None = None,
    flatid: int | None = None,
    bpmid: int | None = None,
    littrowid: int | None = None,
    persistid: int | None = None,
    persistmodelid: int | None = None,
    chips: Sequence[str] = ("a", "b", "c"),
    maxread: int | Sequence[int] | Mapping[str, int] | None = None,
    overwrite: bool = False,
    verbose: bool = False,
    continue_on_error: bool = False,
    outdir: str | Path | None = None,
    settings: Settings3D | None = None,
    mjd: int | str | None = None,
    **process_options: Any,
) -> list[ExposureProcessRecord]:
    """Process one or more APOGEE exposures across detector chips.

    This is the reusable orchestration layer between process_file() and the
    plan-driven ap3d(). Calibration identifiers are resolved through the
    supplied ApLoad instance. Existing ap2D files are skipped unless
    overwrite is true. With ``outdir`` the ap2D files are written there
    (same names) instead of the exposures directory, e.g. a builder's
    work directory.

    ``settings`` (:class:`Settings3D`) says how the ramps are processed; it
    defaults to ``Settings3D()`` (:func:`process_array`'s defaults). Loose
    ``process_options`` (``detect_cosmic_rays=False``, ...) are applied on
    top of it, as before. ``mjd`` is the night of the raw files when it is
    not the one ApLoad computes from the exposure number.
    With ``persistmodelid``, chips that have that apPersistModel get the
    trap-model persistence correction, which needs each exposure's
    apTrapState (from makehist).
    """
    numbers = [int(value) for value in np.atleast_1d(exposures)]
    if not numbers:
        raise ValueError("exposures must contain at least one exposure")

    chips = tuple(chips)
    if not chips:
        raise ValueError("chips must contain at least one detector chip")
    invalid = [chip for chip in chips if chip not in ("a", "b", "c")]
    if invalid:
        raise ValueError("chips must contain only 'a', 'b', and 'c'")
    if len(set(chips)) != len(chips):
        raise ValueError("chips cannot contain duplicates")

    maxreads = _per_chip_values(maxread, chips, label="maxread")
    process_options = dict((settings or Settings3D()).options(), **process_options)
    calibration_ids = {
        "detector": ("Detector", detectorid),
        "dark": ("Dark", darkid),
        "flat": ("Flat", flatid),
        "bpm": ("BPM", bpmid),
        "littrow": ("Littrow", littrowid),
        "persistence_mask": ("Persist", persistid),
    }

    calibration_files = {}
    for chip in chips:
        chip_files = {}
        for keyword, (root, calibration_id) in calibration_ids.items():
            if (
                calibration_id is None
                or int(calibration_id) <= 0
                or (keyword == "littrow" and chip != "b")
            ):
                chip_files[keyword] = None
            else:
                chip_files[keyword] = load.filename(
                    root, num=int(calibration_id), chip=chip
                )
        calibration_files[chip] = chip_files

    records = []
    for number in numbers:
        for chip in chips:
            started = perf_counter()
            night = {} if mjd is None else {"mjd": str(mjd)}
            raw_file = str(load.filename("R", num=number, chip=chip, **night))
            output_file = str(load.filename("2D", num=number, chip=chip, **night))
            if outdir is not None:
                output_file = str(Path(outdir) / Path(output_file).name)

            if Path(output_file).exists() and not overwrite:
                records.append(ExposureProcessRecord(
                    number, chip, raw_file, output_file, "skipped",
                    perf_counter() - started,
                ))
                continue

            Path(output_file).parent.mkdir(parents=True, exist_ok=True)
            try:
                trap_files, missing = _trap_files(
                    load, persistmodelid, number, chip,
                    mjd=None if mjd is None else int(mjd))
                if missing is not None:
                    raise FileNotFoundError(
                        f"{missing} is missing: run makehist for this night first")
                process_file(
                    raw_file,
                    output_file,
                    overwrite=overwrite,
                    max_read=maxreads[chip],
                    verbose=verbose,
                    **calibration_files[chip],
                    **trap_files,
                    **process_options,
                )
            except Exception as exc:
                elapsed = perf_counter() - started
                if not continue_on_error:
                    raise
                records.append(ExposureProcessRecord(
                    number, chip, raw_file, output_file, "failed",
                    elapsed, str(exc),
                ))
            else:
                records.append(ExposureProcessRecord(
                    number, chip, raw_file, output_file, "processed",
                    perf_counter() - started,
                ))

    return records


def _plan_scalar(value: Any, default: Any = None) -> Any:
    """Return a scalar plan value, decoding NumPy byte strings when needed."""

    if value is None:
        return default
    array = np.asarray(value)
    if array.size == 0:
        return default
    scalar = array.reshape(-1)[0]
    if isinstance(scalar, bytes):
        scalar = scalar.decode().strip()
    return scalar


def _record_value(record: Any, name: str, default: Any = None) -> Any:
    """Read a field from either a mapping or a NumPy structured record."""

    if isinstance(record, Mapping):
        return record.get(name, default)
    names = getattr(getattr(record, "dtype", None), "names", None)
    if names and name in names:
        return record[name]
    return getattr(record, name, default)


def _calibration_id(plan_data: Mapping[str, Any], name: str) -> Any | None:
    """Normalize a plan calibration ID, returning ``None`` when disabled."""

    value = _plan_scalar(plan_data.get(name))
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in ("", "none", "null", "0"):
            return None
    try:
        if int(value) == 0:
            return None
    except (TypeError, ValueError):
        pass
    return value


def _plan_bool(value: Any, default: bool = False) -> bool:
    """Interpret plan booleans stored as numbers, strings, or NumPy scalars."""

    scalar = _plan_scalar(value, default)
    if isinstance(scalar, str):
        normalized = scalar.strip().lower()
        if normalized in ("", "0", "false", "f", "no", "n", "off", "none"):
            return False
        if normalized in ("1", "true", "t", "yes", "y", "on"):
            return True
    return bool(scalar)


def _chip_filename(base: str | Path, root: str, chip: str) -> str:
    """Insert an APOGEE chip tag into a filename returned by ``ApLoad``."""

    path = Path(base)
    marker = f"{root}-"
    if marker not in path.name:
        raise ValueError(
            f"Cannot insert chip {chip!r}: {path.name!r} lacks {marker!r}"
        )
    return str(path.with_name(path.name.replace(marker, f"{root}-{chip}-", 1)))


@dataclass(frozen=True)
class Settings3D:
    """How a raw ramp is turned into an ap2D: the one place for the 3D settings.

    The field defaults are :func:`process_array`'s. :func:`default_settings`
    gives the settings of the nightly ``3d`` step for each exposure type;
    builders start from those and state what they change with
    :meth:`replace`. The calibration files (detector, dark, flat, ...) and
    ``max_read`` are not settings: they are passed with the exposures.
    ``as_card()`` is written to the ap2D header as ``AP3DSET`` and
    ``reference_card()`` (the reference correction) as ``AP3DREF``.
    """

    detect_cosmic_rays: bool = True
    fix_cosmic_rays: bool = True
    up_the_ramp: bool = False
    nfowler: int = 10
    use_reference: bool = False
    linearity_mode: str = "idl"
    fix_saturation: bool = True
    fix_three_read_saturation: bool = False
    iterative_cosmic_rays: bool = False
    q3fix: bool = False
    refcorr_method: str = "idl"
    refcorr_coupling: Optional[str] = None

    # Short names for the header card, in field order
    _CARD = {"detect_cosmic_rays": "crd", "fix_cosmic_rays": "crf",
             "up_the_ramp": "utr", "nfowler": "nfs", "use_reference": "ref",
             "linearity_mode": "lin", "fix_saturation": "sat",
             "fix_three_read_saturation": "sat3",
             "iterative_cosmic_rays": "criter", "q3fix": "q3fix"}
    # Written to their own card (AP3DREF), so AP3DSET keeps its old text
    _REF_CARD = ("refcorr_method", "refcorr_coupling")

    def replace(self, **changes: Any) -> "Settings3D":
        """A copy with ``changes`` applied (unknown names raise TypeError)."""
        return replace(self, **changes)

    def options(self) -> dict[str, Any]:
        """The settings as keyword arguments of :func:`process_file`."""
        return asdict(self)

    @classmethod
    def from_options(cls, options: Mapping[str, Any]) -> "Settings3D":
        """The settings named in ``options``; the rest at their defaults."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in options.items() if k in names})

    def as_card(self) -> str:
        """Compact text for the ``AP3DSET`` header card."""
        def text(value):
            return str(int(value)) if isinstance(value, bool) else str(value)
        return " ".join(f"{self._CARD[f.name]}={text(getattr(self, f.name))}"
                        for f in fields(self) if f.name in self._CARD)

    def reference_card(self) -> str:
        """Text for the ``AP3DREF`` header card: the reference correction.

        ``method[/coupling]``, e.g. ``"idl"``, ``"fitted"`` (coupling fitted
        from the frame) or ``"fitted/table"``.
        """
        if self.refcorr_coupling in (None, ""):
            return str(self.refcorr_method)
        return f"{self.refcorr_method}/{self.refcorr_coupling}"


def default_settings(exptype: str, *, single_plate: bool = False,
                     use_reference: bool = True) -> Settings3D:
    """The nightly ``3d`` step's settings for an exposure type.

    These are IDL ``ap3d.pro``'s per-flavor choices (:func:`_flavor_options`)
    with its reference-output subtraction (``usereference``, plan default 1)
    and the IDL linearity. ``exptype`` is the plan flavor: psf, lamp, wave,
    object or flux. The nightly ``3d`` step uses only 'object' and 'psf'
    (:func:`nightly_flavor`: dome flats are 'psf', everything else 'object');
    the other flavors are those of full plan files (IDL ``ap3d.pro``).

    The linearity mode and the reference correction are the pipeline
    instance's settings (:func:`apogee_drp.setting`): ``linearity_mode``
    (default ``"idl"``), ``refcorr_method`` (default ``"idl"``, or
    ``"fitted"``) and ``refcorr_coupling`` (default none: the fitted method
    fits the coupling from each frame; ``"table"`` uses
    ``data/cal/refcorr_coupling.yml``).
    """
    from .. import setting
    settings = Settings3D(**_flavor_options(exptype, single_plate=single_plate))
    coupling = setting("refcorr_coupling", None)
    coupling = None if coupling in (None, "", "none", "None") else str(coupling)
    return settings.replace(use_reference=bool(use_reference),
                            linearity_mode=str(setting("linearity_mode", "idl")),
                            refcorr_method=str(setting("refcorr_method", "idl")),
                            refcorr_coupling=coupling)


def nightly_flavor(exptype: str) -> str:
    """The plan flavor the nightly ``3d`` step gives an exposure type.

    ``ap3d --num`` writes a one-exposure plan (``mkplan(ap3d=True)``,
    ``mkplan.py:808``) whose flavor is 'object' for every exposure except
    dome flats ('psf'). So nightly, arcs, quartz flats and FPIs are
    up-the-ramp with cosmic rays, and only dome flats are CDS (Fowler 1).
    """
    return "psf" if str(exptype).strip().lower() == "domeflat" else "object"


def _flavor_options(flavor: str, *, single_plate: bool = False) -> dict[str, Any]:
    """Return the legacy ``ap3d.pro`` processing choices for an exposure."""

    flavor = str(flavor).strip().lower()
    common = {"fix_saturation": True,
              "fix_three_read_saturation": False,
              "iterative_cosmic_rays": False}
    if flavor == "psf":
        return dict(common, **{
            "detect_cosmic_rays": False,
            "fix_cosmic_rays": False,
            "up_the_ramp": False,
            "nfowler": 1,
        })
    if flavor in ("lamp", "wave"):
        return dict(common, **{
            "detect_cosmic_rays": True,
            "fix_cosmic_rays": True,
            "up_the_ramp": False,
            "nfowler": 1,
        })
    if flavor == "object":
        return dict(common, **{
            "detect_cosmic_rays": not single_plate,
            "fix_cosmic_rays": True,
            "up_the_ramp": True,
            "nfowler": 0,
        })
    if flavor == "flux":
        return dict(common, **{
            "detect_cosmic_rays": False,
            "fix_cosmic_rays": False,
            "up_the_ramp": False,
            "nfowler": 1,
        })
    if flavor == "dark":
        raise ValueError("Dark ramps must be processed by the dark-calibration code")
    raise ValueError(f"Unsupported AP3D exposure flavor {flavor!r}")


def _qa_header_hook(
    number: int,
    apred: str,
    telescope: str,
    verbose: bool = False,
) -> Callable[[ProcessResult], dict[str, Any]]:
    """Return a ``header_cards`` hook that runs the exposure QA check.

    The check (:func:`apogee_drp.plan.check.check_exposure`) uses the chip-b
    flux image as it is written (float32, non-finite values set to zero), so
    the result equals the check run later on the file. A failure is logged
    and writes no cards; the 3d driver's gather then runs the check on the
    file.
    """

    def hook(result: ProcessResult) -> dict[str, Any]:
        try:
            from apogee_drp.plan import check

            image = np.nan_to_num(result.flux, nan=0.0, posinf=0.0,
                                  neginf=0.0).astype(np.float32)
            out = check.check_exposure(number, apred, telescope, im=image,
                                       head=result.header)
            if out["mask"] is None:
                if verbose:
                    _log(f"QA check: exposure type {out['exptype']!r} not known")
                return {}
            if verbose:
                _log(f"QA check: QAMASK={out['mask']} QAFLUX={out['flux']}")
            return check.qa_header_cards(out["mask"], out["flux"])
        except Exception as exc:  # the QA check must not fail ap3d
            _log(f"QA check failed for {number:08d}: {exc}")
            return {}

    return hook


def ap3d(
    planfiles: str | Path | Sequence[str | Path],
    *,
    verbose: bool = False,
    debug: bool = False,
    clobber: bool = False,
    continue_on_error: bool = False,
    plan_loader: Callable[..., Mapping[str, Any]] | None = None,
    load_factory: Callable[..., Any] | None = None,
    qa: bool = True,
    **process_options: Any,
) -> list[PlanProcessRecord]:
    """Process all exposures and detector chips in APOGEE plan files.

    This is the Python orchestration counterpart of the IDL ``ap3d.pro``.
    It loads each plan, constructs APOGEE filenames with
    :class:`~apogee_drp.utils.apload.ApLoad`, selects the legacy reduction
    options for each exposure flavor, applies chip-specific calibrations, and
    calls :func:`process_file`.

    The calibrations must exist: they are built by the ``cal`` step
    (master calibrations, ``mkmastercals``), not here. The injectable
    loader/factory arguments support unit tests and alternate orchestration
    environments.

    Parameters
    ----------
    planfiles
        One plan filename or a sequence of ``.par``/``.yaml`` plan files.
    clobber
        Replace existing ap2D products.
    continue_on_error
        Record failed chips and continue. By default, the first failure is
        raised immediately.
    qa
        Run the exposure QA check on chip b and write ``QAMASK``/``QAFLUX``
        into its ap2D header (default True).
    process_options
        Explicit numerical options forwarded to :func:`process_file`; these
        override the flavor defaults and plan settings.

    Returns
    -------
    records
        One lightweight :class:`PlanProcessRecord` per processed, skipped, or
        failed chip.
    """

    if isinstance(planfiles, (str, Path)):
        plan_paths = [Path(planfiles)]
    else:
        plan_paths = [Path(item) for item in planfiles]
    if not plan_paths:
        raise ValueError("At least one plan file is required")

    if plan_loader is None or load_factory is None:
        from apogee_drp.utils import apload as _apload
        from apogee_drp.utils import plan as _plan

        if plan_loader is None:
            plan_loader = _plan.load
        if load_factory is None:
            load_factory = _apload.ApLoad
    records: list[PlanProcessRecord] = []
    overall_started = perf_counter()
    if verbose:
        _log(f"Running AP3D wrapper for {len(plan_paths)} plan file(s)")

    for plan_index, plan_path in enumerate(plan_paths):
        plan_started = perf_counter()
        if verbose:
            _log(
                f"Plan {plan_index + 1}/{len(plan_paths)}: {plan_path}",
                overall_started,
            )
        plan_data = plan_loader(str(plan_path), np=True, verbose=verbose)
        if plan_data is None:
            raise RuntimeError(f"Plan loader returned no data for {plan_path}")
        apred = str(_plan_scalar(plan_data.get("apred_vers"), "daily"))
        telescope = str(_plan_scalar(plan_data.get("telescope"), "apo25m"))
        load = load_factory(apred=apred, telescope=telescope)
        exposures = plan_data.get("APEXP")
        if exposures is None or len(exposures) == 0:
            if verbose:
                _log(f"No exposures in {plan_path}", plan_started)
            continue

        cal_ids = {
            "detector": _calibration_id(plan_data, "detid"),
            "bpm": _calibration_id(plan_data, "bpmid"),
            "dark": _calibration_id(plan_data, "darkid"),
            "flat": _calibration_id(plan_data, "flatid"),
            "littrow": _calibration_id(plan_data, "littrowid"),
            "persistence_mask": _calibration_id(plan_data, "persistid"),
        }
        cal_roots = {"detector": "Detector","bpm": "BPM","dark": "Dark",
                     "flat": "Flat","littrow": "Littrow",
                     "persistence_mask": "Persist"}
        cal_bases = {
            name: (
                None
                if cal_id is None
                else load.filename(root, num=cal_id)
            )
            for (name, cal_id), root in zip(cal_ids.items(), cal_roots.values())
        }

        plan_plate_type = str(_plan_scalar(plan_data.get("platetype"), "")).strip().lower()
        mjd = int(_plan_scalar(plan_data.get("mjd"), 0))
        plan_reference = _plan_bool(plan_data.get("usereference"), True)
        plan_max_read = _plan_scalar(plan_data.get("maxread"))
        plan_q3fix = _plan_bool(plan_data.get("q3fix"), False)

        # Loop over exposures for this plan file
        for exposure_index, exposure in enumerate(exposures):
            exposure_started = perf_counter()
            number = int(_plan_scalar(_record_value(exposure, "name")))
            flavor = str(
                _plan_scalar(_record_value(exposure, "flavor"), "")
            ).strip().lower()
            settings = default_settings(flavor, single_plate=plan_plate_type == "single",
                                        use_reference=plan_reference).options()
            if plan_max_read is not None:
                settings["max_read"] = int(plan_max_read)
            settings.update(process_options)

            raw_base = load.filename("R", num=number, mjd=mjd)
            output_base = load.filename("2D", num=number, mjd=mjd)
            if verbose:
                _log(f"Exposure {exposure_index + 1}/{len(exposures)}: "
                    f"{number:08d} ({flavor})",plan_started)

            # Loop over the three chips
            for chip in ("a", "b", "c"):
                raw_file = _chip_filename(raw_base, "R", chip)
                output_file = _chip_filename(output_base, "2D", chip)
                chip_started = perf_counter()
                # skipping chip
                if Path(output_file).exists() and not clobber:
                    chip_elapsed = perf_counter() - chip_started
                    records.append(PlanProcessRecord(str(plan_path), number, flavor,
                                                     chip,raw_file, output_file,
                                                     "skipped", chip_elapsed))
                    if verbose:
                        _log(f"Skipped chip {chip} in {chip_elapsed:.1f} s")
                    continue
                calibration_files = {}
                for name, base in cal_bases.items():
                    if base is None or (name == "littrow" and chip != "b"):
                        calibration_files[name] = None
                    else:
                        calibration_files[name] = _chip_filename(
                            base, cal_roots[name], chip
                        )
                missing = [
                    path
                    for path in calibration_files.values()
                    if path is not None and not Path(path).exists()
                ]
                # Trap-model persistence: only chips with an apPersistModel;
                # their apTrapState comes from makehist, run before ap3d.
                trap_files, trap_missing = _trap_files(
                    load, _calibration_id(plan_data, "persistmodelid"), number, chip, mjd=mjd)
                if trap_missing is not None:
                    missing.append(trap_missing)
                if not Path(raw_file).exists():
                    missing.insert(0, raw_file)
                if missing:
                    error = "Required input file(s) missing: " + ", ".join(missing)
                    chip_elapsed = perf_counter() - chip_started
                    if verbose:
                        _log(f"Failed chip {chip} after {chip_elapsed:.1f} s")
                    if not continue_on_error:
                        raise FileNotFoundError(error)
                    records.append(PlanProcessRecord(str(plan_path), number, flavor,
                                                     chip,raw_file, output_file,
                                                     "failed", chip_elapsed, error))
                    continue

                Path(output_file).parent.mkdir(parents=True, exist_ok=True)
                chip_settings = settings.copy()
                chip_settings["q3fix"] = bool(
                    chip == "c"
                    and (plan_q3fix or 56_930 < mjd < 57_600)
                )
                max_read = chip_settings.pop("max_read", None)
                hook = (_qa_header_hook(number, apred, telescope, verbose)
                        if qa and chip == "b" else None)
                try:
                    process_file(raw_file,output_file,overwrite=clobber,
                                 max_read=max_read,verbose=verbose,
                                 debug=debug,header_cards=hook,
                                 **calibration_files,**trap_files,**chip_settings)
                    if verbose:
                        _log(" ")
                except Exception as exc:
                    chip_elapsed = perf_counter() - chip_started
                    if verbose:
                        _log(f"Failed chip {chip} after {chip_elapsed:.1f} s")
                    if not continue_on_error:
                        raise
                    records.append(PlanProcessRecord(str(plan_path), number, flavor,
                                                     chip, raw_file, output_file,
                                                     "failed", chip_elapsed, str(exc)))
                else:
                    chip_elapsed = perf_counter() - chip_started
                    records.append(PlanProcessRecord(str(plan_path), number, flavor,
                                                     chip, raw_file, output_file,
                                                     "processed", chip_elapsed))
                    if verbose:
                        _log(f"Finished chip {chip} in {chip_elapsed:.1f} s")
                        
            # exposure elapsed time
            exposure_elapsed = perf_counter() - exposure_started
            if verbose:
                _log(f"Finished exposure {number:08d} in {exposure_elapsed:.1f} s")
                
        # plan file elapsed time
        if verbose:
            plan_elapsed = perf_counter() - plan_started
            _log(f"Finished plan {plan_path} in {plan_elapsed:.1f} s")

    if verbose:
        nprocessed = sum(item.status == "processed" for item in records)
        nskipped = sum(item.status == "skipped" for item in records)
        nfailed = sum(item.status == "failed" for item in records)
        _log(f"AP3D wrapper finished: processed={nprocessed}, "
             f"skipped={nskipped}, failed={nfailed}",overall_started)
    return records
