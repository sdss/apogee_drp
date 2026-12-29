"""Checks on the master calibration files, data/cal/apogee-{n,s}.par.

Every night, from the first night with a model PSF in production at each site
on, must have exactly one valid model PSF row, and earlier nights none (99999 is
not a night: rows with start 99999 are never valid, kept only to be named).
Every model PSF row must name a sparse row that exists.
"""

from pathlib import Path

import numpy as np
import pytest

from apogee_drp.apred.cal.index import readcal

CALDIR = Path(__file__).resolve().parents[2] / "data" / "cal"

# First night with a model PSF installed in production at each site.  Once the
# plate-era model PSFs are installed and their rows switched on, these go back
# to the first night of data: 55539 (apogee-n) and 57799 (apogee-s).
FIRST_NIGHT = {"apogee-n": 59549, "apogee-s": 59810}


@pytest.mark.parametrize("instrument", sorted(FIRST_NIGHT))
def test_every_night_has_exactly_one_model_psf(instrument):
    rows = readcal(str(CALDIR / f"{instrument}.par"))["modelpsf"]
    mjd = np.arange(55000, 99999)
    expected = (mjd >= FIRST_NIGHT[instrument]).astype(int)
    count = np.zeros(len(mjd), int)
    for row in rows:
        count += (mjd >= row["mjd1"]) & (mjd <= row["mjd2"])
    assert np.array_equal(count, expected), (
        f"nights with no model PSF: {mjd[count < expected][:5]}...; "
        f"with too many: {mjd[count > expected][:5]}...")


@pytest.mark.parametrize("instrument", sorted(FIRST_NIGHT))
def test_model_psf_rows_name_existing_sparse_rows(instrument):
    caldict = readcal(str(CALDIR / f"{instrument}.par"))
    sparse = {str(name).strip() for name in caldict["sparse"]["name"]}
    for row in caldict["modelpsf"]:
        assert str(row["sparse"]).strip() in sparse, row["name"]
        assert str(row["name"]).strip() == (
            f"{str(row['sparse']).strip()}-{str(row['psf']).strip()}")
