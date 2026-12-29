"""Trap model of APOGEE detector persistence: simulate and predict.

Persistence is charge that a bright exposure leaves in "traps" in the
detector, which leaks out over the following minutes to hours and shows
up as extra signal in later exposures.  This module is the physics core
of the persistence correction.  It does no file I/O: the nightly history
step (``history.py``) runs it through a night to make the per-exposure
``apTrapState`` snapshots, ap3d uses it to turn a snapshot into a
per-read persistence model, and the ``apPersistModel`` builder uses it
when fitting the trap amounts.  The design and the measurements behind
it are in ``docs/design/persistence.md`` (sections 5 and 7.2).

The model
---------
Each pixel has trap *families* k with release times tau_k (30 s to
3x10^4 s).  Each family has trap *populations* p, which differ in how
easily they fill.  For population p the fraction of traps of family k
that are full, f_pk, evolves as:

* **While lit** (each read of a flat, arc, dome flat or science frame),
  the fluence S builds up by the pixel's rate each read, and the
  population tries to fill to g_p(S) = 1 - exp(-(S/S0_p)^pow_p).  It
  moves toward g_p only if it is below it, with capture time tau_c_p:
  f += (g - f) (1 - exp(-dt/tau_c)).  A capture time of ~300 s (rather
  than instant capture) is what makes one lone flat fill fewer traps than
  three in a row (design doc, section 7.2 item 8).
* **Always** (lit or not), each family empties with its release time:
  f *= exp(-dt/tau_k) per read.
* **While idle** between exposures (detector not being read), the
  families empty more slowly, at ``idle_rate`` times the rate during
  reads (~0.1 for APO chip b; design doc, section 7.2 item 12).

The charge released by family k of population p between two times is
N_pk (f_pk(t1) - f_pk(t2)), where N_pk is the number of traps (ADU) in
that pixel, fitted per pixel by the apPersistModel builder.  So once
the state f is known at the start of an exposure, the persistence it
adds to read j (counting from read 1, the first read, which the ramp
fit uses as its zero point) is

    P_j = sum_k A_k q_k (1 - q_k^(j-1)),   A_k = sum_p N_pk f_pk,
    q_k = exp(-readtime/tau_k).

Read 1 comes one read time after the start of the exposure (the reset),
so the charge released before it (the factor q_k) never reaches the
ramp.  The prototype fits of N used this same timing.

The A_k ("emission amplitudes") are what ``apTrapState`` stores.

Contents
--------
1. ``TrapModel``: the calibration (release times, populations, trap
   amounts per covered pixel, idle rate).
2. ``TrapState``: the fill fractions of every population and family in
   the covered pixels, and the time they refer to.
3. Advancing a state: ``idle`` (between exposures), ``read_dark``
   (an exposure with no light), ``read_lit`` (an exposure with light).
4. Predicting persistence: ``emission_amplitudes`` and ``read_model``.
5. Converting to and from the apPersistModel file container
   (``model_from_file``, ``model_to_file``).

Example
-------
>>> model = TrapModel(taus=[100., 1000.], pops=[(200., 2., 300.)],
...                   N=np.full((1, 2, 1), 50.), yy=[10], xx=[20])
>>> st = TrapState.empty(model, t=0.0)
>>> st = read_lit(st, model, rate=np.array([5000.]), nread=10, readtime=10.6)
>>> st = idle(st, model, 60.0)
>>> P = read_model(emission_amplitudes(st, model), model, nread=30,
...                readtime=10.6)        # (30, 1) ADU per read
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["TrapModel", "TrapState", "idle", "read_dark", "read_lit",
           "emission_amplitudes", "read_model", "model_from_file",
           "model_to_file", "LIT_TYPES"]

# Seconds per read (APOGEE detectors, all eras).
READTIME = 10.6

# Pixels per block in read_lit (float32 arrays of this size fit in the CPU cache).
_BLOCK = 16384

# Exposure types (IMAGETYP) that put light on the detector.
LIT_TYPES = ("INTERNALFLAT", "QUARTZFLAT", "DOMEFLAT", "ARCLAMP", "OBJECT")


# ---------------------------------------------------------------------------
# 1. The calibration
# ---------------------------------------------------------------------------
@dataclass
class TrapModel:
    """Trap calibration of one chip (the contents of apPersistModel).

    Parameters
    ----------
    taus : (K,) array
        Release times of the trap families (s).
    pops : sequence of (S0, pow, tau_c)
        One tuple per population: fill scale (ADU), fill power, and
        capture time (s).  tau_c = 1 s is effectively instant capture.
    N : (P, K, npix) array
        Trap amounts (ADU) per population, family and covered pixel.
    yy, xx : (npix,) int arrays
        Detector row and column of each covered pixel.  Pixels outside
        this list have no persistence model (their correction is zero).
    idle_rate : float
        Release rate while the detector is idle, relative to the rate
        during reads (1 = no slowdown).
    """

    taus: np.ndarray
    pops: list
    N: np.ndarray
    yy: np.ndarray
    xx: np.ndarray
    idle_rate: float = 1.0
    meta: dict = field(default_factory=dict)  # header cards to carry along

    def __post_init__(self):
        self.taus = np.asarray(self.taus, np.float64)
        self.pops = [tuple(float(v) for v in p) for p in self.pops]
        self.N = np.asarray(self.N, np.float32)
        self.yy = np.asarray(self.yy, np.int32)
        self.xx = np.asarray(self.xx, np.int32)
        P, K, npix = self.N.shape
        if P != len(self.pops) or K != len(self.taus) or npix != len(self.yy) \
                or len(self.xx) != npix:
            raise ValueError(f"N has shape {self.N.shape} but there are "
                             f"{len(self.pops)} populations, {len(self.taus)} "
                             f"families and {len(self.yy)} pixels")

    @property
    def npix(self):
        return len(self.yy)

    def take(self, image):
        """Values of a full (2048, 2048) image at the covered pixels."""
        return np.asarray(image)[self.yy, self.xx]


# ---------------------------------------------------------------------------
# 2. The state
# ---------------------------------------------------------------------------
@dataclass
class TrapState:
    """Fill fractions f (P, K, npix) of the covered pixels at time ``t``.

    ``t`` is in seconds (any fixed origin, e.g. Unix time); it is the end
    of the last exposure the state has been advanced through.
    """

    f: np.ndarray
    t: float

    @classmethod
    def empty(cls, model, t):
        """All traps empty: the state after a long rest (e.g. a day)."""
        P, K, npix = model.N.shape
        return cls(np.zeros((P, K, npix), np.float32), float(t))

    def copy(self):
        return TrapState(self.f.copy(), self.t)


# ---------------------------------------------------------------------------
# 3. Advancing the state
# ---------------------------------------------------------------------------
def _q(model, dt):
    """Per-family survival factor over dt seconds of reading, (1, K, 1)."""
    return np.exp(-dt / model.taus).astype(np.float32)[None, :, None]


def idle(state, model, gap):
    """Advance the state through ``gap`` seconds with the detector idle.

    The traps drain at ``model.idle_rate`` times their rate during reads.
    A negative gap (overlapping times in the headers) is treated as zero.
    """
    gap = max(float(gap), 0.0)
    f = state.f * _q(model, model.idle_rate * gap)
    return TrapState(f, state.t + gap)


def read_dark(state, model, nread, readtime):
    """Advance the state through an exposure with no light (a dark).

    The traps only drain, nread reads of ``readtime`` seconds each.
    """
    f = state.f * _q(model, nread * readtime)
    return TrapState(f, state.t + nread * readtime)


def read_lit(state, model, rate, nread, readtime, fluence_max=None):
    """Advance the state through an exposure with light.

    Parameters
    ----------
    rate : (npix,) array
        Count rate of each covered pixel, ADU per read (negative values
        are taken as zero).  For a saturated pixel, the rate measured
        before it saturated.
    nread, readtime : int, float
        Number of reads and seconds per read.
    fluence_max : (npix,) array or None
        Optional cap on the fluence (e.g. the saturation level): the
        charge in a full well stops growing, and so does trap filling.
        None leaves the fluence uncapped, as in the prototype fits.

    Read by read: the fluence builds up, each population moves toward
    its fill level g(S) at its capture rate (only if below it), and every
    family drains for one read time.
    """
    P, K, npix = state.f.shape
    nread = int(nread)
    rate = np.maximum(np.nan_to_num(np.asarray(rate, np.float32)), 0.0)
    q = np.exp(-readtime / model.taus).astype(np.float32)
    f = state.f.copy()
    # The fluence after read j is j * rate, so (S/S0)^pow is x * j^pow with
    # x = (rate/S0)^pow: the slow power is needed only once per pixel.
    # Working through the pixels in blocks that fit in the CPU cache makes
    # the read loop several times faster; the pixels are independent.
    for lo in range(0, npix, _BLOCK):
        sl = slice(lo, min(lo + _BLOCK, npix))
        for p, (S0, pw, tau_c) in enumerate(model.pops):
            # Half the part of the gap g - f that is closed per read.
            halfcap = np.float32(0.5 * (1.0 - np.exp(-readtime / tau_c)))
            with np.errstate(over="ignore"):
                x = np.power(rate[sl] / np.float32(S0), np.float32(pw))
                xmax = None if fluence_max is None else \
                    np.power(np.asarray(fluence_max, np.float32)[sl] / np.float32(S0), np.float32(pw))
            fp = [f[p, k, sl].copy() for k in range(K)]
            gap, absgap = np.empty_like(x), np.empty_like(x)
            for j in range(1, nread + 1):
                with np.errstate(over="ignore"):
                    y = x * np.float32(float(j) ** pw)
                if xmax is not None:
                    y = np.minimum(y, xmax)
                g = 1.0 - np.exp(-y)
                for k in range(K):
                    # f += max(g - f, 0) * cap, then drain for one read.
                    # max(d, 0) = (d + |d|) / 2, which numpy does faster.
                    np.subtract(g, fp[k], out=gap)
                    np.abs(gap, out=absgap)
                    gap += absgap
                    gap *= halfcap
                    fp[k] += gap
                    fp[k] *= q[k]
            for k in range(K):
                f[p, k, sl] = fp[k]
    return TrapState(f, state.t + nread * readtime)


# ---------------------------------------------------------------------------
# 4. Predicting persistence
# ---------------------------------------------------------------------------
def emission_amplitudes(state, model):
    """A_k = sum_p N_pk f_pk: charge (ADU) each family has left to give.

    Returns a (K, npix) float32 array.  This is what apTrapState stores.
    """
    return np.einsum("pkn,pkn->kn", model.N, state.f).astype(np.float32)


def read_model(A, model, nread, readtime):
    """Persistence charge (ADU) accumulated by each read of an exposure.

    Parameters
    ----------
    A : (K, npix) array
        Emission amplitudes at the start of the exposure.
    nread, readtime : int, float

    Returns
    -------
    (nread, npix) float32 array, zero for read 1 (the ramp's zero point):
    P_j = sum_k A_k q_k (1 - q_k^(j-1)); read 1 is one read time after
    the start of the exposure.  Subtract it from the reads of the
    covered pixels before the ramp fit.
    """
    j = np.arange(int(nread), dtype=np.float64)  # j - 1 for reads 1..nread
    qk = np.exp(-readtime / model.taus)          # (K,)
    frac = qk[None, :] * (1.0 - qk[None, :] ** j[:, None])  # (nread, K)
    return (frac.astype(np.float32) @ np.asarray(A, np.float32))


# ---------------------------------------------------------------------------
# 5. The apPersistModel file
# ---------------------------------------------------------------------------
def model_from_file(pm):
    """TrapModel from an apPersistModel container (datamodel.PersistModel)."""
    pops = [(r["s0"], r["pow"], r["tau_c"]) for r in pm.pops]
    meta = {k: pm.header[k] for k in ("CHIP", "MJDSTART", "MJDEND") if k in pm.header}
    return TrapModel(taus=pm.taus, pops=pops, N=pm.N, yy=pm.pixels["y"],
                     xx=pm.pixels["x"], idle_rate=float(pm.header.get("IDLERATE", 1.0)),
                     meta=meta)


def model_to_file(model):
    """apPersistModel container (datamodel.PersistModel) from a TrapModel."""
    from astropy.table import Table
    from ...datamodel import PersistModel
    pops = Table(dict(S0=[p[0] for p in model.pops], POW=[p[1] for p in model.pops],
                      TAU_C=[p[2] for p in model.pops]))
    pixels = Table(dict(Y=model.yy.astype(np.int16), X=model.xx.astype(np.int16)))
    pm = PersistModel(taus=model.taus, pops=pops, pixels=pixels, N=model.N)
    pm.header["PMODEL"] = ("TRAP", "persistence model type")
    pm.header["IDLERATE"] = (model.idle_rate, "release rate while idle / during reads")
    pm.header["NPOP"] = (len(model.pops), "number of trap populations")
    pm.header["NFAM"] = (len(model.taus), "number of trap families")
    pm.header["NPIX"] = (model.npix, "number of covered pixels")
    for k, v in model.meta.items():
        pm.header[k] = v
    return pm

