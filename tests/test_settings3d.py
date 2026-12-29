"""The 3D settings object (M5c): defaults per exposure type and the builders'.

The values are today's: IDL ``ap3d.pro``'s per-flavor choices for the
nightly ``3d`` step, and each builder's own options before M5c. A change to
any of them changes products, so it is a deliberate edit of this table.
"""

import pytest

from apogee_drp.apred import ap3d
from apogee_drp.apred.cal import extraction

FIELDS = ("detect_cosmic_rays", "fix_cosmic_rays", "up_the_ramp", "nfowler",
          "use_reference", "linearity_mode")

# IDL ap3d.pro (pro/apogeereduce/ap3d.pro:270-380, usereference default 1)
NIGHTLY = {
    "psf":    (False, False, False, 1, True, "idl"),
    "lamp":   (True,  True,  False, 1, True, "idl"),
    "wave":   (True,  True,  False, 1, True, "idl"),
    "object": (True,  True,  True,  0, True, "idl"),
    "flux":   (False, False, False, 1, True, "idl"),
}


def values(settings):
    options = settings.options()
    return tuple(options[name] for name in FIELDS)


@pytest.mark.parametrize("exptype", sorted(NIGHTLY))
def test_nightly_defaults_per_exposure_type(exptype):
    assert values(ap3d.default_settings(exptype)) == NIGHTLY[exptype]
    # The same as the plan-driven ap3d() used before M5c
    legacy = dict(ap3d._flavor_options(exptype), linearity_mode="idl", use_reference=True)
    assert ap3d.default_settings(exptype).options() == dict(ap3d.Settings3D().options(), **legacy)


def test_single_plate_objects_skip_cosmic_ray_detection():
    assert ap3d.default_settings("object", single_plate=True).detect_cosmic_rays is False


def test_darks_have_no_nightly_default():
    with pytest.raises(ValueError):
        ap3d.default_settings("dark")


def test_builder_settings_are_todays():
    # Flats, fiber, sparse and dense PSFs: detect_cosmic_rays=False,
    # up_the_ramp=False, nfowler=1 on process_array's defaults
    assert extraction.LAMP_3D == ap3d.Settings3D(detect_cosmic_rays=False,
                                                 up_the_ramp=False, nfowler=1)
    # Sparse-PSF darks: up-the-ramp, no cosmic-ray detection
    assert extraction.DARK_UTR_3D == ap3d.Settings3D(detect_cosmic_rays=False,
                                                     up_the_ramp=True)


def test_defaults_are_process_arrays():
    import inspect
    parameters = inspect.signature(ap3d.process_array).parameters
    for name, value in ap3d.Settings3D().options().items():
        assert parameters[name].default == value, name


def test_card_round_trip_and_length():
    settings = ap3d.default_settings("object")
    card = settings.as_card()
    assert card == "crd=1 crf=1 utr=1 nfs=0 ref=1 lin=idl sat=1 sat3=0 criter=0 q3fix=0"
    assert len(card) <= 68   # fits an 80-character card as a string value
    assert ap3d.Settings3D.from_options({**settings.options(), "max_read": 5}) == settings


def test_process_exposures_applies_settings_then_loose_options(monkeypatch, tmp_path):
    calls = []

    class Load:
        def filename(self, root, num=None, chip=None, **kw):
            return str(tmp_path / f"ap{root}-{chip}-{num:08d}.fits")

    monkeypatch.setattr(ap3d, "process_file", lambda *a, **kw: calls.append(kw))
    ap3d.process_exposures([1], load=Load(), chips=("a",),
                           settings=extraction.LAMP_3D, nfowler=2)
    options = calls[0]
    assert options["detect_cosmic_rays"] is False
    assert options["use_reference"] is False
    assert options["nfowler"] == 2


@pytest.mark.parametrize("exptype,flavor", [("DOMEFLAT", "psf"), ("QUARTZFLAT", "object"),
                                            ("ARCLAMP", "object"), ("OBJECT", "object"),
                                            ("DARK", "object")])
def test_nightly_flavor_follows_the_one_exposure_plan(exptype, flavor):
    # mkplan(ap3d=True): 'object' unless the EXPTYPE is domeflat
    assert ap3d.nightly_flavor(exptype) == flavor
