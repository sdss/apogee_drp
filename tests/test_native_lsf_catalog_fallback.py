import pytest

from apogee_drp.utils.native_lsf import _windows_with_fallback


def _load(catalog):
    if catalog == "clean":
        raise ValueError("Too few isolated, unflagged lines per chip: []")
    return "windows-" + catalog


def test_clean_list_used_when_it_has_enough_lines():
    s = dict(line_catalog="full", fallback_catalog="other")
    assert _windows_with_fallback(s, _load) == ("windows-full", False)


def test_falls_back_to_the_full_list_when_too_few_lines():
    s = dict(line_catalog="clean", fallback_catalog="full")
    assert _windows_with_fallback(s, _load) == ("windows-full", True)


def test_no_fallback_list_reraises():
    with pytest.raises(ValueError, match="Too few isolated"):
        _windows_with_fallback(dict(line_catalog="clean"), _load)


def test_other_errors_are_not_retried():
    def bad(catalog):
        raise ValueError("Invalid wavelength solution")
    with pytest.raises(ValueError, match="Invalid wavelength"):
        _windows_with_fallback(dict(line_catalog="clean", fallback_catalog="full"), bad)
