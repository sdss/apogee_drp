"""Round trip of real production files of every type.

Reads the newest file of each type from ``$APOGEE_REDUX/daily`` (read
only), writes it to a temporary directory with apogee_drp.datamodel and
requires the same file back (see fitscompare.compare_files).

Runs only when ``APOGEE_DATAMODEL_ROUNDTRIP=1`` (it needs the production
tree and reads a few GB), e.g. at Utah::

    APOGEE_DATAMODEL_ROUNDTRIP=1 pytest -o addopts="" tests/datamodel
"""

import os
import re
from pathlib import Path

import pytest

from apogee_drp import datamodel as dm

from fitscompare import compare_files

pytestmark = pytest.mark.skipif(
    os.environ.get("APOGEE_DATAMODEL_ROUNDTRIP") != "1",
    reason="set APOGEE_DATAMODEL_ROUNDTRIP=1 to read production files")

# (file type, directory under daily/, file-name pattern)
CASES = [
    ("2D", "exposures/apogee-n/*", r"^ap2D-a-\d+\.fits$"),
    ("1D", "exposures/apogee-n/*", r"^ap1D-a-\d+\.fits$"),
    ("Cframe", "visit/apo25m/*/*/*", r"^apCframe-a-\d+\.fits$"),
    ("Plate", "visit/apo25m/*/*/*", r"^apPlate-a-.*\.fits$"),
    ("Visit", "visit/apo25m/*/*/*", r"^apVisit-.*\.fits$"),
    ("BPM", "cal/apogee-n/bpm", r"^apBPM-a-\d+\.fits$"),
    ("Dark", "cal/apogee-n/dark", r"^apDark-a-\d+\.fits$"),
    ("DarkRate", "cal/apogee-n/dark", r"^apDarkRate-a-\d+\.fits$"),
    ("Detector", "cal/apogee-n/detector", r"^apDetector-a-\d+\.fits$"),
    ("Flat", "cal/apogee-n/flat", r"^apFlat-a-\d+\.fits$"),
    ("Flux", "cal/apogee-n/flux", r"^apFlux-a-\d+\.fits$"),
    ("FPILines", "cal/apogee-n/fpi", r"^apFPILines-\d+\.fits$"),
    ("Littrow", "cal/apogee-n/littrow", r"^apLittrow-b-\d+\.fits$"),
    ("LSF", "cal/apogee-n/lsf", r"^apLSF-a-\d+\.fits$"),
    ("Persist", "cal/apogee-n/persist", r"^apPersist-a-\d+\.fits$"),
    ("PSF", "cal/apogee-n/psf", r"^apPSF-a-\d+\.fits$"),
    ("EPSF", "cal/apogee-n/psf", r"^apEPSF-a-\d+\.fits$"),
    ("PSFModel", "cal/apogee-n/psf", r"^apPSFModel-a-\d+\.fits$"),
    ("Sparse", "cal/apogee-n/psf", r"^apSparse-\d+\.fits$"),
    ("ETrace", "cal/apogee-n/trace", r"^apETrace-a-\d+\.fits$"),
    ("Fiber", "cal/apogee-n/trace", r"^apFiber-a-\d+\.fits$"),
    ("Telluric", "cal/apogee-n/telluric", r"^apTelluric-a-\d+-\d+\.fits$"),
    ("Wave", "cal/apogee-n/wave", r"^apWave-a-\d{8}\.fits$"),
    ("DailyWave", "cal/apogee-n/wave", r"^apWave-a-\d{5}\.fits$"),
    ("WaveFPI", "cal/apogee-n/wave", r"^apWaveFPI-a-\d+-\d+\.fits$"),
    ("Lines", "cal/apogee-n/wave", r"^apLines-\d+\.fits$"),
]


def _newest(directory_glob, pattern):
    root = Path(os.path.realpath(os.path.join(os.environ["APOGEE_REDUX"], "daily")))
    dirs = sorted(p for p in root.glob(directory_glob) if p.is_dir())
    for d in reversed(dirs[-20:]):              # recent directories first
        names = sorted(e.name for e in os.scandir(d) if re.match(pattern, e.name))
        if names:
            return d / names[-1]
    pytest.skip(f"no {pattern} under {directory_glob}")


@pytest.mark.parametrize("kind,directory,pattern", CASES, ids=[c[0] for c in CASES])
def test_production_round_trip(kind, directory, pattern, tmp_path):
    source = _newest(directory, pattern)
    data = dm.read_files(kind, source)
    written = dm.write_files(data, kind, tmp_path / source.name)[0]
    assert compare_files(source, written) == []


# The exposure spectra that are written compressed (.fits.fz, design
# M2/M6), and the other large files that could be.
COMPRESSED = ["2D", "1D", "Cframe", "Plate", "Visit", "Flux", "Wave", "LSF"]


@pytest.mark.parametrize("kind", COMPRESSED)
def test_production_compressed_round_trip(kind, tmp_path):
    """Written compressed (.fits.fz) and read back: the same file, the
    images bit for bit; and written uncompressed again from the compressed
    file: identical to the original."""
    _, directory, pattern = next(c for c in CASES if c[0] == kind)
    source = _newest(directory, pattern)
    data = dm.read_files(kind, source)
    packed = dm.write_files(data, kind, tmp_path / (source.name + ".fz"))[0]
    assert compare_files(source, packed, compressed=True) == []
    again = dm.write_files(dm.read_files(kind, packed), kind,
                           tmp_path / source.name)[0]
    assert compare_files(source, again) == []
    print(f"{source.name}: {source.stat().st_size / Path(packed).stat().st_size:.2f}x")
