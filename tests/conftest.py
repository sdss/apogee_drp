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
