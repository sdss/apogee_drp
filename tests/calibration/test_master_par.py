"""Checks on the master calibration file data/cal/apogee-s.par (sdss5 branch).

On the sdss5 branch only the LCO dark/bpm check from main (PR #47) is kept;
main's model-PSF checks depend on calibration rows this branch does not have.
"""

from pathlib import Path

from apogee_drp.apred.cal.index import readcal

CALDIR = Path(__file__).resolve().parents[2] / "data" / "cal"


def test_lco_dark_and_bpm_change_together():
    """Builders pass the dark's id as the bpm's (bpmid=darkid), so on every
    LCO night exactly one row of each is valid and they share a name.  (Some
    plate-era APO nights have never met this.)"""
    caldict = readcal(str(CALDIR / "apogee-s.par"))

    def valid(caltype, mjd):
        return [str(row["name"]).strip() for row in caldict[caltype]
                if row["mjd1"] <= mjd <= row["mjd2"]]

    edges = {int(row[key]) + step for caltype in ("dark", "bpm")
             for row in caldict[caltype] for key in ("mjd1", "mjd2") for step in (-1, 0, 1)}
    start = max(min(row["mjd1"] for row in caldict[caltype]) for caltype in ("dark", "bpm"))
    for mjd in sorted(m for m in edges if start <= m < 99999):
        assert len(valid("bpm", mjd)) == 1, mjd
        assert valid("bpm", mjd) == valid("dark", mjd), mjd
