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

# thecannon 1.0.0 (imported by doppler, and so by apred/rv.py) does
# "from numpy import RankWarning", which numpy 2 removed. Restore the alias so
# the rv tests can be collected on the "latest" stack. Utah runs numpy 1.19.
if not hasattr(np, "RankWarning"):
    np.RankWarning = np.exceptions.RankWarning
