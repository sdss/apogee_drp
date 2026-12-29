"""Reference-correction coupling and read noise measured from dark ramps.

The fitted reference correction (``ap3d.reference_correct(method="fitted")``
with a coupling table) subtracts, per amplifier, the reference output and the
side reference columns with fixed weights.  This module measures those
weights from a set of dark ramps and the read noise that remains after the
correction; :func:`apogee_drp.apred.cal.detector.build_detector` stores both
in the apDetector file (``REFCOUPLING`` and ``READNOISE`` extensions).

Measurement (per chip and amplifier), on first read differences of each dark
(reads 1..; each pixel's mean difference removed, bad pixels and >6 sigma
outliers zeroed), everything in readout-time order:

* within rows: FFT of each 512-pixel row; least squares of the science row on
  ``(1 - H) X`` and ``H X``, where ``X`` is the row-demeaned reference output
  and ``H`` the response of a ``width``-pixel boxcar -> ``hp`` and ``mid``;
* between rows: FFT of the row-mean series (one sample per row); joint least
  squares of the science row means on the reference-output, left side-column
  (1-3) and right side-column (2044-2046) row means, summed over each
  row-frequency band -> ``lo_ro``, ``lo_left``, ``lo_right``.

The coupling is a property of the readout electronics: it was stable to
0.01-0.03 between APO nights two months apart.  Use darks taken at least
~30 minutes after the detector was illuminated (persistence adds signal that
the median difference does not fully remove).
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

__all__ = ["CouplingSums", "coupling_sums", "solve_coupling", "coupling_table",
           "table_to_coupling", "measure_read_noise", "BAND_EDGES_HZ", "ROW_TIME_S"]

#: Row-frequency band edges (Hz) for the between-row weights.
BAND_EDGES_HZ = (1.0, 10.0)
#: Time per detector row (s): 10.649 s per read / 2048 rows.
ROW_TIME_S = 638.92 / 60 / 2048
WIDTH = 32
_ROWS = slice(4, 2044)


def _boxcar_response(n: int = 512, width: int = WIDTH) -> np.ndarray:
    m = np.arange(n // 2 + 1)
    h = np.ones(m.size)
    k = m > 0
    h[k] = np.sin(np.pi * m[k] * width / n) / (width * np.sin(np.pi * m[k] / n))
    return h


def _cstd(x: np.ndarray, n: int = 4) -> float:
    x = x[np.isfinite(x)].astype(np.float64)
    m, s = np.median(x), 1.4826 * np.median(np.abs(x - np.median(x)))
    for _ in range(n):
        keep = np.abs(x - m) < 5 * s
        m, s = x[keep].mean(), x[keep].std()
    return float(s)


class CouplingSums:
    """Least-squares sums for one chip, additive over dark ramps."""

    def __init__(self, nband: int = len(BAND_EDGES_HZ) + 1):
        self.within_a = np.zeros((4, 2, 2))
        self.within_b = np.zeros((4, 2))
        self.between_a = np.zeros((4, nband, 3, 3))
        self.between_b = np.zeros((4, nband, 3))
        self.nramp = 0

    def __iadd__(self, other: "CouplingSums") -> "CouplingSums":
        for name in ("within_a", "within_b", "between_a", "between_b"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.nramp += other.nramp
        return self


def _read_differences(cube: np.ndarray, good: np.ndarray | None) -> np.ndarray:
    """First read differences from read 1 on, per-pixel mean removed (a
    linear operation, so the coupling is not biased as a median would bias
    it for short ramps), bad pixels and outliers set to zero (reference
    pixels never masked)."""
    diff = np.diff(np.asarray(cube, dtype=np.float32)[1:], axis=0)
    diff -= diff.mean(axis=0)[None]
    sci = diff[:, :, :2048]
    if good is not None:
        g = np.asarray(good, bool).copy()
        g[:4] = g[-4:] = True
        g[:, :4] = g[:, -4:] = True
        sci[:, ~g] = 0
    for a in range(4):
        block = sci[:, :, a * 512:(a + 1) * 512]
        s = _cstd(block[:, ::8, ::8])
        block[np.abs(block) > 6 * s] = 0
    ro = diff[:, :, 2048:]
    s = _cstd(ro[:, ::8, ::8])
    ro[np.abs(ro) > 6 * s] = 0
    return diff


def coupling_sums(cube: np.ndarray, good: np.ndarray | None = None, *,
                  width: int = WIDTH, row_time: float = ROW_TIME_S,
                  band_edges: Sequence[float] = BAND_EDGES_HZ) -> CouplingSums:
    """Accumulate the coupling least-squares sums from one raw dark ramp.

    ``cube`` is the raw ramp, shape ``(nread, 2048, 2560)`` (at least 4
    reads); ``good`` an optional (2048, 2048) good-pixel mask (BPM == 0).
    """
    data = np.asarray(cube)
    if data.ndim != 3 or data.shape[1:] != (2048, 2560) or data.shape[0] < 4:
        raise ValueError("coupling_sums expects a raw ramp (nread>=4, 2048, 2560)")
    diff = _read_differences(data, good)
    sums = CouplingSums(len(band_edges) + 1)
    sums.nramp = 1
    h = _boxcar_response(512, width)
    feat = np.stack([1.0 - h, h])[:, 1:]                       # (2, 256)

    ro = diff[:, _ROWS, 2048:].astype(np.float64)
    ro_rowmean = ro.mean(-1)
    ro_f = np.fft.rfft(ro - ro_rowmean[..., None], axis=-1)[..., 1:]
    sxx = (np.abs(ro_f) ** 2).sum((0, 1))

    def rowspec(series):
        return np.fft.rfft(series - series.mean(-1, keepdims=True), axis=-1)

    regressors = np.stack([rowspec(ro_rowmean),
                           rowspec(diff[:, _ROWS, 1:4].mean(-1).astype(np.float64)),
                           rowspec(diff[:, _ROWS, 2044:2047].mean(-1).astype(np.float64))], -1)
    freqs = np.fft.rfftfreq(ro_rowmean.shape[-1], row_time)
    band = np.searchsorted(np.asarray(band_edges), freqs, side="right")
    band[0] = -1                                               # constant level excluded

    for a in range(4):
        sci = diff[:, _ROWS, a * 512:(a + 1) * 512]
        if a % 2:
            sci = sci[..., ::-1]                               # readout-time order
        sci = sci.astype(np.float64)
        sci_rowmean = sci.mean(-1)
        sci_f = np.fft.rfft(sci - sci_rowmean[..., None], axis=-1)[..., 1:]
        sxy = (sci_f * ro_f.conj()).sum((0, 1)).real
        sums.within_a[a] += np.einsum("ik,jk,k->ij", feat, feat, sxx)
        sums.within_b[a] += feat @ sxy
        y = rowspec(sci_rowmean)
        a_full = np.einsum("dfi,dfj->fij", regressors.conj(), regressors).real
        b_full = np.einsum("dfi,df->fi", regressors.conj(), y).real
        for k in range(len(band_edges) + 1):
            sel = band == k
            sums.between_a[a, k] += a_full[sel].sum(0)
            sums.between_b[a, k] += b_full[sel].sum(0)
    return sums


def solve_coupling(sums: CouplingSums) -> dict:
    """Weights from accumulated sums, in the ``ap3d.load_reference_coupling``
    format (arrays per amplifier)."""
    within = np.array([np.linalg.lstsq(sums.within_a[a], sums.within_b[a], rcond=1e-12)[0]
                       for a in range(4)])
    between = np.array([[np.linalg.lstsq(sums.between_a[a, k], sums.between_b[a, k], rcond=1e-12)[0]
                         for k in range(sums.between_a.shape[1])] for a in range(4)])
    return {"hp": within[:, 0], "mid": within[:, 1],
            "lo_ro": between[:, :, 0], "lo_left": between[:, :, 1], "lo_right": between[:, :, 2],
            "band_edges_hz": np.asarray(BAND_EDGES_HZ, float), "row_time_s": float(ROW_TIME_S),
            "width": WIDTH}


def coupling_table(coupling: dict):
    """The coupling as a 4-row astropy Table (one row per amplifier) for the
    apDetector ``REFCOUPLING`` extension."""
    from astropy.table import Table

    nband = np.asarray(coupling["lo_ro"]).shape[1]
    return Table({
        "amp": np.arange(1, 5, dtype=np.int16),
        "hp": np.asarray(coupling["hp"], np.float32),
        "mid": np.asarray(coupling["mid"], np.float32),
        "lo_ro": np.asarray(coupling["lo_ro"], np.float32),
        "lo_left": np.asarray(coupling["lo_left"], np.float32),
        "lo_right": np.asarray(coupling["lo_right"], np.float32),
        "band_edges_hz": np.tile(np.asarray(coupling["band_edges_hz"], np.float32), (4, 1)).reshape(4, nband - 1),
        "row_time_s": np.full(4, coupling["row_time_s"], np.float64),
        "width": np.full(4, int(coupling["width"]), np.int16),
    })


def table_to_coupling(table, source: str = "apDetector") -> dict:
    """Inverse of :func:`coupling_table` (accepts an astropy Table or FITS rec)."""
    col = {name.lower(): name for name in (table.colnames if hasattr(table, "colnames")
                                           else table.dtype.names)}

    def get(name):
        return np.asarray(table[col[name]], dtype=np.float64)

    order = np.argsort(get("amp"))
    out = {name: get(name)[order] for name in ("hp", "mid", "lo_ro", "lo_left", "lo_right")}
    out["band_edges_hz"] = np.atleast_1d(get("band_edges_hz")[0])
    out["row_time_s"] = float(get("row_time_s")[0])
    out["width"] = int(get("width")[0])
    out["source"] = source
    return out


def measure_read_noise(corrected: Iterable[np.ndarray], good: np.ndarray | None = None,
                       *, nslope: int = 45) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-amplifier read noise (DN per read) from reference-corrected dark ramps.

    ``corrected`` yields corrected science cubes ``(nread, 2048, 2048)`` of
    consecutive darks; differences of consecutive pairs cancel dark current
    and fixed patterns.  Returns ``(rn_utr, rn_cds, n)``:

    ``rn_utr``
        the per-read noise that gives the measured up-the-ramp slope noise
        over ``n`` reads (``n = min(nslope, nread - 2)``), i.e. it includes
        the correlated (1/f) part as it affects a science ramp of that length;
    ``rn_cds``
        the single-read noise from read differences (white part).
    """
    g = np.ones((2048, 2048), bool) if good is None else np.asarray(good, bool).copy()
    g[:4] = g[-4:] = False
    g[:, :4] = g[:, -4:] = False
    amps = []
    for a in range(4):
        ga = g.copy()
        ga[:, :a * 512] = False
        ga[:, (a + 1) * 512:] = False
        amps.append(ga)
    prev = None
    n = None
    utr, cds = [], []
    for cube in corrected:
        c = np.asarray(cube, dtype=np.float32)
        if n is None:
            n = min(nslope, c.shape[0] - 2)
        if c.shape[0] < n + 1:
            raise ValueError("darks used for read noise must have at least as many reads as the first")
        t = np.arange(n, dtype=np.float32)
        t -= t.mean()
        cur = (c[3] - c[2], np.tensordot(t, c[1:1 + n], axes=(0, 0)) / np.sum(t * t))
        if prev is not None:
            dc, ds = cur[0] - prev[0], cur[1] - prev[1]
            cds.append([_cstd(dc[ga]) / 2 for ga in amps])
            utr.append([_cstd(ds[ga]) / np.sqrt(2) / np.sqrt(12.0 / (n ** 3 - n)) for ga in amps])
        prev = cur
    if not utr:
        raise ValueError("measure_read_noise needs at least two dark ramps")
    return np.median(utr, axis=0), np.median(cds, axis=0), int(n)
