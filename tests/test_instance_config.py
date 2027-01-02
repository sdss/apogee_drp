"""Tests of the pipeline-instance configuration (apogee_drp/__init__.py).

Each pipeline instance (SDSS-5 daily, SDSS-6 daily, ...) reads the package
defaults merged with the file named by APOGEE_DRP_CONFIG, and an environment
variable APOGEE_DRP_<NAME> overrides one setting for one run.  These tests
check that order, the database name, and the switches that read it.
"""

import os

import pytest

import apogee_drp
from apogee_drp.apred import ap3d, psffile
from apogee_drp.database import apogeedb


@pytest.fixture
def config(monkeypatch):
    """A private copy of the loaded configuration, restored afterwards, with
    no instance overrides in the environment."""
    monkeypatch.setattr(apogee_drp, "config", dict(apogee_drp.config))
    for name in list(os.environ):
        if name.startswith("APOGEE_DRP_") or name == "APOGEE_PSF_MERGED":
            monkeypatch.delenv(name)
    return apogee_drp.config


# ---------------------------------------------------------------------------
# 1. Which instance file is read
# ---------------------------------------------------------------------------

def test_instance_file_from_environment(tmp_path, monkeypatch):
    path = tmp_path / "sdss6.yml"
    path.write_text("database: sdss6db\nskysub: airglow\n")
    monkeypatch.setenv("APOGEE_DRP_CONFIG", str(path))
    config, filename = apogee_drp.load_config()
    assert filename == str(path)
    assert config["database"] == "sdss6db"
    assert config["skysub"] == "airglow"
    # Values the instance file does not give come from the package defaults
    assert config["dailylsf"] is False
    assert config["fpiwave"] == {"apo": "lines", "lco": "lines"}


def test_missing_instance_file_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("APOGEE_DRP_CONFIG", str(tmp_path / "nope.yml"))
    with pytest.raises(FileNotFoundError):
        apogee_drp.load_config()


def test_per_account_file_when_no_instance_file(tmp_path, monkeypatch):
    home = tmp_path / "account.yml"
    home.write_text("database: testdb\n")
    monkeypatch.delenv("APOGEE_DRP_CONFIG", raising=False)
    monkeypatch.setattr(apogee_drp, "custom_config_fn", str(home))
    config, filename = apogee_drp.load_config()
    assert filename == str(home) and config["database"] == "testdb"
    home.unlink()
    config, filename = apogee_drp.load_config()
    assert filename is None and config["database"] == "sdss5db"


def test_sdss6_instance_file_parses(monkeypatch):
    path = os.path.join(os.path.dirname(apogee_drp.__file__), "etc", "instances",
                        "sdss6_daily.yml")
    monkeypatch.setenv("APOGEE_DRP_CONFIG", path)
    config, _ = apogee_drp.load_config()
    assert config["database"] == "sdss6db"


# ---------------------------------------------------------------------------
# 2. setting(): environment over configuration over default
# ---------------------------------------------------------------------------

def test_setting_order_and_types(config, monkeypatch):
    assert apogee_drp.setting("not_a_setting", 7) == 7
    config["wing_taper_radius"] = 3.0
    assert apogee_drp.setting("wing_taper_radius", 4.5) == 3.0
    monkeypatch.setenv("APOGEE_DRP_WING_TAPER_RADIUS", "0")
    assert apogee_drp.setting("wing_taper_radius", 4.5) == 0.0
    monkeypatch.setenv("APOGEE_DRP_HALO_SUBTRACT", "yes")
    assert apogee_drp.setting("halo_subtract", False) is True
    monkeypatch.setenv("APOGEE_DRP_HALO_SUBTRACT", "maybe")
    with pytest.raises(ValueError):
        apogee_drp.setting("halo_subtract", False)


def test_package_defaults_are_sdss5_daily(config):
    """The defaults keep what the pipeline did before instance files."""
    assert apogee_drp.database_name() == "sdss5db"
    assert config["psf_merged"] is False
    assert config["wing_taper_radius"] == 4.5
    assert config["halo_subtract"] is False
    assert config["refcorr_method"] == "idl"
    assert config["refcorr_coupling"] is None
    assert config["linearity_mode"] == "idl"
    assert config["littrow_window"] is True


# ---------------------------------------------------------------------------
# 3. The database
# ---------------------------------------------------------------------------

def _connect_args(monkeypatch):
    calls = []
    monkeypatch.setattr(apogeedb.pg, "connect", lambda **kw: calls.append(kw) or object())
    return calls


def test_dbsession_uses_instance_database(config, monkeypatch):
    calls = _connect_args(monkeypatch)
    assert apogeedb.DBSession().database == "sdss5db"
    config["database"] = "sdss6db"
    session = apogeedb.DBSession()
    assert session.database == "sdss6db" and calls[-1]["database"] == "sdss6db"
    assert calls[-1]["host"] == "pipelines.sdss.org"
    assert apogeedb.DBSession(host="operations").database == "sdss6db"
    monkeypatch.setenv("APOGEE_DRP_DATABASE", "otherdb")
    assert apogeedb.DBSession().database == "otherdb"
    # An explicit name, and the as5 host, are unaffected
    assert apogeedb.DBSession(database="x").database == "x"
    assert apogeedb.DBSession(host="as5").database == "as5db"


# ---------------------------------------------------------------------------
# 4. Switches that read the settings
# ---------------------------------------------------------------------------

def test_psf_merged_switch(config, monkeypatch):
    assert psffile.merged_enabled() is False
    config["psf_merged"] = True
    assert psffile.merged_enabled() is True
    # The older environment variable still wins, either way
    monkeypatch.setenv("APOGEE_PSF_MERGED", "0")
    assert psffile.merged_enabled() is False
    config["psf_merged"] = False
    monkeypatch.setenv("APOGEE_PSF_MERGED", "1")
    assert psffile.merged_enabled() is True


def test_ap3d_nightly_settings_follow_the_instance(config, monkeypatch):
    default = ap3d.default_settings("object")
    assert (default.linearity_mode, default.refcorr_method, default.refcorr_coupling) == \
        ("idl", "idl", None)
    assert default.reference_card() == "idl"
    # The AP3DSET card is unchanged by the new reference-correction fields
    assert default.as_card() == "crd=1 crf=1 utr=1 nfs=0 ref=1 lin=idl sat=1 sat3=0 criter=0 q3fix=0"
    config["refcorr_method"] = "fitted"
    config["refcorr_coupling"] = "table"
    monkeypatch.setenv("APOGEE_DRP_LINEARITY_MODE", "none")
    settings = ap3d.default_settings("psf")
    assert settings.refcorr_method == "fitted" and settings.refcorr_coupling == "table"
    assert settings.linearity_mode == "none"
    assert settings.reference_card() == "fitted/table"
    assert settings.options()["refcorr_method"] == "fitted"


def _run_process_file(monkeypatch, tmp_path, **options):
    """process_file with the calibrations and the cube reduction faked.

    Returns the keywords process_cube received and the written header."""
    from astropy.io import fits
    seen = {}

    def fake_process_cube(cube_file, **kw):
        seen.update(kw)
        class Result:
            header = fits.Header()
        return Result()

    monkeypatch.setattr(ap3d, "read_calibrations",
                        lambda **kw: {"refcorr_coupling": "from-detector"})
    monkeypatch.setattr(ap3d, "process_cube", fake_process_cube)
    monkeypatch.setattr(ap3d, "_add_provenance_header", lambda *a, **k: None)
    written = {}
    monkeypatch.setattr(ap3d, "write_ap2d", lambda out, result, **k: written.update(result.header))
    ap3d.process_file(tmp_path / "apR-a-00000001.fits", tmp_path / "out.fits", **options)
    return seen, written


def test_process_file_keeps_detector_coupling_when_none(monkeypatch, tmp_path):
    """refcorr_coupling=None (the default setting) must not discard the
    coupling stored in the detector file."""
    seen, header = _run_process_file(monkeypatch, tmp_path, refcorr_method="fitted",
                                     refcorr_coupling=None)
    assert seen["refcorr_coupling"] == "from-detector"
    assert seen["refcorr_method"] == "fitted"
    assert header["AP3DREF"] == "fitted"


def test_process_file_records_table_coupling_by_name(monkeypatch, tmp_path):
    monkeypatch.setattr(ap3d, "_coupling_from_filename", lambda f: "the-table-entry")
    seen, header = _run_process_file(monkeypatch, tmp_path, refcorr_method="fitted",
                                     refcorr_coupling="table")
    assert seen["refcorr_coupling"] == "the-table-entry"
    assert header["AP3DREF"] == "fitted/table"
