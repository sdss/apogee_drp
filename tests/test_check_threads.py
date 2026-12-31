"""check.check_exposure must give the same answers in threads as one at a time.

check_ap3d runs it in a thread pool for ap2D files without QAMASK.  Creating an
ApLoad changes os.environ for a moment (sdss_access replants the sdss tree), so
a filename built in another thread at that time was wrong, and a good exposure
got mask 1 (no 3D file) or mask None (no raw file).
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from astropy.io import fits

from apogee_drp.plan import check

NUMS = list(range(101, 125))


@pytest.fixture
def exposures(tmp_path, monkeypatch):
    """
    Good OBJECT exposures on disk, with an ApLoad that acts like the real one.

    The stand-in ApLoad needs no sdss tree.  Creating one points APOGEE_REDUX to
    an empty directory for a few ms and then restores it, as
    ``Path(preserve_envvars=True)`` does, so the race happens on every run.

    Returns
    -------
    nums : list of int
       The exposure numbers.
    """
    redux = str(tmp_path / "redux")
    os.mkdir(redux)
    monkeypatch.setenv("APOGEE_REDUX", redux)

    class Load:
        """Stand-in for apload.ApLoad."""

        def __init__(self, **kw):
            os.environ["APOGEE_REDUX"] = str(tmp_path / "treedefault")
            time.sleep(0.002)
            os.environ["APOGEE_REDUX"] = redux
            time.sleep(0.001)

        def cmjd(self, num):
            return "61381"

        def filename(self, root, num=None, mjd=None, chip=None):
            chip = "" if chip is None else chip + "-"
            return os.path.expandvars(f"$APOGEE_REDUX/ap{root}-{chip}{num:08d}.fits")

    def expinfo(observatory=None, expnum=None):
        """Stand-in for info.expinfo: blank exptype if the raw file isn't found."""
        tab = np.zeros(1, dtype=[("num", int), ("nread", int), ("exptype", "U20"),
                                 ("gangstate", "U20"), ("shutter", "U20"),
                                 ("calshutter", "U20")])
        if os.path.exists(Load().filename("R", num=expnum, chip="c")):
            tab["num"], tab["nread"], tab["exptype"] = expnum, 10, "OBJECT"
        return tab

    monkeypatch.setattr(check.apload, "ApLoad", Load)
    monkeypatch.setattr(check.info, "expinfo", expinfo)
    # Constant images well above the OBJECT flux threshold, one level per exposure
    for num in NUMS:
        for name in (f"apR-b-{num:08d}.fits", f"apR-c-{num:08d}.fits"):
            open(os.path.join(redux, name), "w").close()
        image = np.full((8, 2048), 1000.0 + num, dtype=np.float32)
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(image)]).writeto(
            os.path.join(redux, f"ap2D-b-{num:08d}.fits"))
    # The flux metric itself needs a full 2048x2048 image; it isn't tested here.
    monkeypatch.setattr(check, "flux_metric",
                        lambda exptype, im, head=None: (float(np.median(im)), 1, False))
    return NUMS


def test_threads_match_serial(exposures):
    def run(num):
        return check.check_exposure(num, "daily", "apo25m")

    serial = [run(num) for num in exposures]
    assert [out["mask"] for out in serial] == [0] * len(exposures)
    assert [out["flux"] for out in serial] == [(1000.0 + n) / 10 for n in exposures]
    with ThreadPoolExecutor(max_workers=12) as pool:
        threaded = list(pool.map(run, exposures))
    assert threaded == serial


def test_lock_is_released_after_an_error(exposures, monkeypatch):
    def boom(**kw):
        raise OSError("bad raw file")

    monkeypatch.setattr(check.info, "expinfo", boom)
    with pytest.raises(OSError):
        check.getinfo(101, "daily", "apo25m")
    assert not check._GETINFO_LOCK.locked()
