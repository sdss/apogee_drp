"""The dependency rules list every calibration each makecal builder uses.

Each builder in apogee_drp.apred.makecal is run with its build_* functions
replaced by recorders, against a small master calibration file.  Every
calibration ID it passes on (darkid=, psfid=, ...) must be a direct
dependency of the product in CalibrationDependencyResolver; and so must
the BPM for builders that reduce exposures with process(), which reads
apBPM-<darkid>.  So the rules cannot silently drift from the builders.
"""

import numpy as np
import pytest

from apogee_drp.apred import makecal
from apogee_drp.apred.cal.dependencies import CalibrationDependencyResolver


def table(dtype, rows):
    return np.array(rows, dtype=np.dtype(dtype))


COMMON = [("mjd1", int), ("mjd2", int), ("name", "U20")]
CALDICT = {
    "det": table(COMMON + [("linid", int)], [(10, 99, "10001", 10001)]),
    "dark": table(COMMON + [("frames", "U40")], [(10, 99, "12001", "12001-12003")]),
    "flat": table(COMMON + [("frames", "U40"), ("nrep", int), ("dithered", int)],
                  [(10, 99, "13001", "13001-13003", 1, 0)]),
    "bpm": table(COMMON + [("darkid", int), ("flatid", int)],
                 [(10, 99, "14001", 12001, 13001)]),
    "fiber": table(COMMON + [("yshift", "U20")], [(10, 99, "15001", "")]),
    "sparse": table(COMMON + [("frames", "U40"), ("darkframes", "U40"),
                              ("dmax", int), ("maxread", "U20")],
                    [(10, 99, "16001", "16001-16003", "0", 7, "30,30,30")]),
    "littrow": table(COMMON + [("psfid", int)], [(10, 99, "17001", 17001)]),
    "modelpsf": table(COMMON + [("sparse", "U20"), ("psf", "U20")],
                      [(10, 99, "18001", "16001", "18002")]),
    "persist": table(COMMON + [("darkid", int), ("flatid", int), ("thresh", float)],
                     [(10, 99, "19101", 19101, 19100, 0.03)]),
    "wave": table(COMMON + [("frames", "U40"), ("psfid", int)],
                  [(10, 99, "19001", "19001-19002", 0)]),
    "multiwave": table(COMMON + [("frames", "U40")],
                       [(10, 99, "19501", "19001,19002,21001,21002")]),
    "lsf": table(COMMON + [("frames", "U40"), ("psfid", int), ("fpiid", int)],
                 [(10, 99, "19601", "19601-19602", 18002, 0)]),
    "response": table(COMMON + [("fluxid", int), ("psfid", int), ("temp", float)],
                      [(10, 99, "19801", 19801, 18002, 3000.0)]),
}

# Calibration-ID keywords of the build_* functions, and their types
KEYWORDS = {"darkid": "dark", "flatid": "flat", "bpmid": "bpm",
            "sparseid": "sparse", "fiberid": "fiber", "littrowid": "littrow",
            "persistid": "persist", "waveid": "wave", "psfid": "psf",
            "modelpsf": "modelpsf"}
# Passed by the builder but not used by the build function (it deletes them)
UNUSED = {"wave": {"fiberid"}, "multiwave": {"fiberid"}, "fpi": {"fiberid"},
          "lsf": {"fiberid"},
          "persist": {"sparseid", "fiberid"},
          "dailywave": {"darkid", "flatid", "psfid", "modelpsf", "fiberid"}}
# Builders that reduce exposures with process(), which reads apBPM-<darkid>
PROCESS = {"wave", "multiwave", "fpi", "flux", "lsf", "persist"}

PRODUCTS = [("dark", "12001"), ("flat", "13001"), ("bpm", "14001"),
            ("fiber", "15001"), ("sparse", "16001"), ("littrow", "17001"),
            ("psf", "18002"), ("modelpsf", "18001"), ("persist", "19101"),
            ("wave", "19001"), ("wave", "20005"), ("multiwave", "19501"),
            ("lsf", "19601"), ("fpi", "12500"), ("flux", "12600"),
            ("response", "19801"), ("dailywave", "12"),
            ("telluric", "12-19601"), ("dailylsf", "12")]


class FakeLoad:
    apred, telescope, instrument, prefix = "test", "apo25m", "apogee-n", "ap"

    def __init__(self, building):
        self.building = building

    def cmjd(self, exposure):
        return int(exposure) // 1000

    def product_exists(self, product, name):
        # Everything exists except the product being built, so builders
        #  that make missing inputs themselves do not recurse
        return product != self.building

    def filename(self, root, num=0, **kwargs):
        return f"/nonexistent/ap{root}-{num}.fits"


def resolver():
    return CalibrationDependencyResolver(CALDICT, FakeLoad(None))


def fake_calibrations(self, mjd):
    """CalibrationContext.calibrations from CALDICT instead of a file."""
    out = {}
    for caltype in CALDICT:
        node = resolver()._valid(caltype, int(mjd))
        value = None if node is None else int(node.name)
        out[caltype] = out[caltype + "id"] = value
    return out


@pytest.mark.parametrize("caltype,name", PRODUCTS)
def test_rule_covers_what_the_builder_uses(monkeypatch, caltype, name):
    calls = []

    def recorder(function):
        def record(*args, **kwargs):
            calls.append((function, args, kwargs))
        return record

    for module, functions in {
            "detector": ["build_detector"], "dark": ["build_dark"],
            "flat": ["build_flat"], "bpm": ["build_bpm"],
            "psfcal": ["build_fiber", "build_sparse", "build_psf", "build_modelpsf"],
            "littrow": ["build_littrow"], "persistence": ["build_persist"],
            "wavecal": ["build_wave", "build_multiwave", "build_dailywave"],
            "fpi": ["build_fpi"], "fluxcal": ["build_flux", "build_response"],
            "lsf": ["build_lsf"], "telluric": ["build_telluric"],
            "dailylsf": ["build_dailylsf"]}.items():
        for function in functions:
            monkeypatch.setattr(f"apogee_drp.apred.cal.{module}.{function}",
                                recorder(function))
    monkeypatch.setattr(makecal.CalibrationContext, "calibrations", fake_calibrations)
    context = makecal.CalibrationContext(load=FakeLoad(caltype), calfile="unused.par",
                                         allcaldict=CALDICT)
    makecal.BUILDERS[caltype].function(name, context)
    assert calls, f"{caltype} builder called no build function"

    rule = resolver().direct_dependencies(resolver().node(caltype, name))
    used = set()
    for function, args, kwargs in calls:
        for keyword, value in kwargs.items():
            if (keyword in KEYWORDS and keyword not in UNUSED.get(caltype, ())
                    and value not in (None, 0, "0", "")):
                kind = KEYWORDS[keyword]
                if caltype in ("lsf", "multiwave") and keyword == "waveid":
                    kind = "multiwave"
                used.add(resolver().node(kind, value))
        if function == "build_lsf":
            used.add(resolver().node("multiwave", args[1]))
        if function == "build_bpm":
            used |= {resolver().node("dark", kwargs["darkid"]),
                     resolver().node("flat", kwargs["flatid"])}
    if caltype in PROCESS:
        first_frame = {"multiwave": 19001, "lsf": 19601}.get(caltype, name)
        used.add(resolver()._valid("bpm", context.mjd(first_frame)))
    missing = used - rule
    assert not missing, f"{caltype} {name}: rule lacks {sorted(map(str, missing))}"
