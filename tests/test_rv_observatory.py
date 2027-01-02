"""The barycentric correction must use the visit's own site (LCO visits are
named apVisit-*-lco25m-* in SDSS-V, which doppler.read() takes for APO)."""
import types

import pytest

rv = pytest.importorskip("apogee_drp.apred.rv")


@pytest.mark.parametrize("telescope,site", [("lco25m", "lco"), (" lco25m ", "lco"),
                                            ("apo25m", "apo"), ("apo1m", "apo")])
def test_set_observatory_from_telescope(telescope, site):
    spec = types.SimpleNamespace(observatory="apo", bc=16.2)
    rv.set_observatory(spec, telescope)
    assert spec.observatory == site
    assert not hasattr(spec, "bc")


def test_lco_barycorr_uses_lco_site():
    doppler = pytest.importorskip("doppler")
    from astropy.io import fits
    import numpy as np
    head = fits.Header({"RA": 340.4682, "DEC": -25.1057,
                        "DATE-OBS": "2025-07-20T07:00:00.000", "EXPTIME": 0.0})
    spec = doppler.Spec1D(np.ones(10), err=np.ones(10), wave=np.linspace(15100, 15200, 10),
                          lsfpars=np.array([0]), instrument="APOGEE")
    spec.head = head
    spec.observatory = "apo"
    bc_apo = spec.barycorr()
    rv.set_observatory(spec, "lco25m")
    bc_lco = spec.barycorr()
    assert abs(bc_lco - bc_apo) > 0.05
