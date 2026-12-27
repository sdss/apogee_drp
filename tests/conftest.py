# encoding: utf-8
#
# conftest.py

"""
Here you can add fixtures that will be used for all the tests in this
directory. You can also add conftest.py files in underlying subdirectories.
Those conftest.py will only be applies to the tests in that subdirectory and
underlying directories. See https://docs.pytest.org/en/2.7.3/plugins.html for
more information.
"""

import numpy as np

import collections
import collections.abc

# thecannon 1.0.0 (imported by doppler, and so by apred/rv.py) does
# "from numpy import RankWarning" (removed in numpy 2) and
# "from collections import Iterable" (removed in Python 3.10). Restore the
# aliases so the rv tests can be collected on the "latest" stack. Utah runs
# Python 3.8 and numpy 1.19, where both exist.
if not hasattr(np, "RankWarning"):
    np.RankWarning = np.exceptions.RankWarning
if not hasattr(collections, "Iterable"):
    collections.Iterable = collections.abc.Iterable


import pytest


@pytest.fixture
def tmp_load(tmp_path, monkeypatch):
    """An ApLoad (apred 't', apo25m) whose files are all under tmp_path.

    sdss_access expands $APOGEE_REDUX in its path templates when it is
    imported, so setting the variable here is not enough: the ApLoad's
    sdss_access paths are rewritten to start at tmp_path as well.  Without
    this, files would be written under the real $APOGEE_REDUX.
    """
    import scipy.signal
    if not hasattr(scipy.signal, "boxcar"):          # for apred.wave on new scipy
        import scipy.signal.windows
        monkeypatch.setattr(scipy.signal, "boxcar", scipy.signal.windows.boxcar,
                            raising=False)
    monkeypatch.setenv("APOGEE_REDUX", str(tmp_path))
    try:
        from apogee_drp.utils.apload import ApLoad
        load = ApLoad(apred="t", telescope="apo25m")
    except Exception as exc:                         # no sdss tree here
        pytest.skip(f"ApLoad unavailable: {exc}")
    full = load.sdss_path.full
    marker = "/spectro/redux/"

    def tmp_full(*args, **kwargs):
        name = full(*args, **kwargs)
        i = name.find(marker)
        if i >= 0:
            name = str(tmp_path) + "/" + name[i + len(marker):]
        return name

    load.sdss_path.full = tmp_full
    return load
