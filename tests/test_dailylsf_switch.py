"""The DailyLSF switch (``apogee_drp.dailylsf_enabled``)."""

import apogee_drp


def test_dailylsf_is_off_by_default(monkeypatch):
    monkeypatch.delenv("APOGEE_DRP_DAILYLSF", raising=False)
    monkeypatch.setitem(apogee_drp.config, "dailylsf", False)
    assert apogee_drp.dailylsf_enabled() is False


def test_dailylsf_config_and_environment(monkeypatch):
    monkeypatch.delenv("APOGEE_DRP_DAILYLSF", raising=False)
    monkeypatch.setitem(apogee_drp.config, "dailylsf", True)
    assert apogee_drp.dailylsf_enabled() is True
    monkeypatch.setenv("APOGEE_DRP_DAILYLSF", "0")      # the environment wins
    assert apogee_drp.dailylsf_enabled() is False
    monkeypatch.setitem(apogee_drp.config, "dailylsf", False)
    for value in ("1", "true", "Yes"):
        monkeypatch.setenv("APOGEE_DRP_DAILYLSF", value)
        assert apogee_drp.dailylsf_enabled() is True


def test_shipped_config_has_dailylsf_off():
    from pathlib import Path
    import yaml
    path = Path(apogee_drp.__file__).parent / "etc" / "apogee_drp.yml"
    assert yaml.safe_load(path.read_text())["dailylsf"] is False
