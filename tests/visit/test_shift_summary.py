"""The visit's wavelength-shift summary (design section 4.7): which shifts
the exposures used, and the MIXSHIFT flag for a visit that mixes FPI and
sky shifts with a large or unmeasured FPI - sky difference."""

import numpy as np
from astropy.io import fits

from apogee_drp.apred import ap1dvisit
from apogee_drp.datamodel.frame import ChipFrame, Frame


def h(**kw):
    return fits.Header(kw)


def test_all_fpi_is_not_mixed():
    s = ap1dvisit.shift_summary([h(WSHIFT="fpi", FPISKY=0.3), h(WSHIFT="fpi", FPISKY=-0.4)])
    assert (s["nfpi"], s["nsky"], s["nnone"]) == (2, 0, 0)
    assert s["fpiskymax"] == 0.4 and not s["mixed"] and not s["flagged"]


def test_mixed_flagged_only_above_threshold_or_unmeasured():
    small = [h(WSHIFT="fpi", FPISKY=0.01), h(WSHIFT="sky")]
    assert ap1dvisit.shift_summary(small, threshold=0.05)["mixed"]
    assert not ap1dvisit.shift_summary(small, threshold=0.05)["flagged"]
    large = [h(WSHIFT="fpi", FPISKY=-0.2), h(WSHIFT="sky"), h(WSHIFT="none")]
    s = ap1dvisit.shift_summary(large, threshold=0.05)
    assert s["flagged"] and s["nnone"] == 1
    unmeasured = [h(WSHIFT="fpi"), h(WSHIFT="sky")]
    s = ap1dvisit.shift_summary(unmeasured)
    assert s["fpiskymax"] is None and s["flagged"]


def test_cards_on_every_chip():
    chips = [ChipFrame(flux=np.zeros((2, 3)), err=np.ones((2, 3)), mask=np.zeros((2, 3), np.int16),
                       header=fits.Header()) for _ in range(3)]
    frame = Frame(*chips)
    s = ap1dvisit.shift_summary([h(WSHIFT="fpi", FPISKY=0.2), h(WSHIFT="sky")], threshold=0.1)
    ap1dvisit.add_shift_cards(frame, s)
    for c in frame:
        assert c.header["NSHFTFPI"] == 1 and c.header["NSHFTSKY"] == 1
        assert c.header["FPISKYMX"] == 0.2 and c.header["MIXSHIFT"] is True
