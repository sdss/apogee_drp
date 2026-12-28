"""Tests for calibration selection and command wrappers."""

from types import SimpleNamespace

import pytest

from apogee_drp.apred.legacy.makehist import makehist


def test_makehist_constructs_standard_command():
    calls = []
    makehist(60123, apred="daily", runner=lambda *a, **k: calls.append((a, k)))
    assert calls == [(
        (["makehist", "60123", "--apred", "daily"],),
        {"check": True},
    )]


def test_makehist_adds_dark_and_clobber():
    calls = []
    makehist(
        60123, apred="1.4", dark=12345678, clobber=True,
        runner=lambda *a, **k: calls.append((a, k)),
    )
    command = calls[0][0][0]
    assert command[-3:] == ["--darkid", "12345678", "--clobber"]
    assert ["--darkid", "12345678"] == command[4:6]
