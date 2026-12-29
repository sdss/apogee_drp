"""Tests for plan/recipe.py: grouping, rules, resolver, build list."""

import copy
import io
import contextlib
import os
import random

import numpy as np
import pytest
from astropy.table import Table

from apogee_drp.plan import recipe


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def table(rows):
    """rows: (num, nread, exptype, plateid, designid, fieldid, gangstate)."""
    out = Table(rows=[(r[0], r[1], r[2], r[3], r[3], r[4], r[5], r[6]) for r in rows],
                names=['num','nread','exptype','plateid','configid','designid','fieldid','gangstate'],
                dtype=[int,int,'U20','U20','U20','U20','U20','U20'])
    return out


class SetProducts:
    """Products that exist, from sets."""
    def __init__(self, psf=(), flux=(), wavefpi=(), dailywave=(), dailylsf=(),
                 nightpsf=(), nightflux=()):
        self._psf, self._flux = set(psf), set(flux)
        self._wavefpi, self._dw, self._dl = set(wavefpi), set(dailywave), set(dailylsf)
        self._nightpsf, self._nightflux = list(nightpsf), list(nightflux)
    def psf(self, num): return int(num) in self._psf
    def flux(self, num): return int(num) in self._flux
    def wavefpi(self, mjd, num): return int(num) in self._wavefpi
    def dailywave(self, mjd): return int(mjd) in self._dw
    def dailylsf(self, mjd): return int(mjd) in self._dl
    def night_psfs(self, num): return list(self._nightpsf)
    def night_fluxes(self, num): return list(self._nightflux)


# --------------------------------------------------------------------------
# grouping
# --------------------------------------------------------------------------

class TestPlugGroups:
    # Inherited from mkplan: an FPS -> Podium change does not update the
    #   current state, so the group number goes up at most once a night
    #   (only when the night starts at the Podium).
    def test_fps_then_podium_then_fps(self):
        g = recipe.pluggroups(['FPS','FPS','Podium','Podium','FPS','FPS'])
        assert list(g) == [0,0,-1,-1,0,0]

    def test_starting_podium(self):
        g = recipe.pluggroups(['Podium','FPS','Podium','FPS'])
        assert list(g) == [-1,1,-1,1]

    def test_empty(self):
        assert len(recipe.pluggroups([])) == 0

    def test_unknown_gangstate(self):
        # LCO: gang state not known, everything stays -1 (as mkplan)
        assert list(recipe.pluggroups(['','',''])) == [-1,-1,-1]


class TestClassify:
    def test_categories(self):
        ex = table([
            (1, 47, 'OBJECT', '1', '5', '100', 'FPS'),
            (2, 47, 'OBJECT', '1', '5', '100', 'FPS'),
            (3, 12, 'OBJECT', '1', '5', '100', 'FPS'),   # plate era: sky
            (4, 47, 'SKYFLAT', '1', '5', '100', 'FPS'),
            (5, 47, 'OBJECT', '1', '-999', '100', 'FPS'),  # design -999: sky
            (6, 3, 'DOMEFLAT', '1', '-999', '100', 'FPS'),  # cal type: not sky
            (7, 3, 'FPI', '1', '5', '100', 'FPS'),
            (8, 3, 'QUARTZFLAT', '1', '5', '100', 'FPS'),
            (9, 3, 'ARCLAMP', '1', '5', '100', 'FPS'),
            (10, 3, 'DARK', '1', '5', '100', 'FPS'),
            (11, 3, 'INTERNALFLAT', '1', '5', '100', 'FPS'),
            (12, 5, 'OBJECT', '1', '5', '100', 'FPS'),   # short object: extra
            (13, 47, 'BLAH', '1', '5', '100', 'FPS'),
            (14, 47, 'OBJECT', '1', '5', '100', 'FPS'),  # QA bad
        ])
        okay = np.ones(len(ex), bool); okay[-1] = False
        cat = recipe.classify(ex, okay, fps=False)
        assert list(cat) == ['object','object','sky','sky','sky','dome','fpi','cal','cal',
                             'dark','dark','extra','extra','bad']

    def test_fps_short_object_is_extra_or_object(self):
        ex = table([(1, 12, 'OBJECT', '1', '5', '100', 'FPS'),
                    (2, 14, 'OBJECT', '1', '5', '100', 'FPS')])
        cat = recipe.classify(ex, np.ones(2, bool), fps=True)
        assert list(cat) == ['extra', 'object']


class TestGroupVisits:
    def ex(self):
        return table([
            (1, 47, 'OBJECT', '1', '5', '100', 'FPS'),
            (2, 47, 'OBJECT', '1', '5', '100', 'FPS'),
            (3, 47, 'SKYFLAT', '2', '5', '100', 'Podium'),
            (4, 47, 'OBJECT', '2', '6', '101', 'FPS'),
            (5, 47, 'OBJECT', '3', '7', '102', 'FPS'),
        ])

    def test_plate_change_ends_visits(self):
        ex = self.ex()
        cat = recipe.classify(ex, np.ones(5, bool), True)
        g = recipe.pluggroups(ex['gangstate'])
        visits, extra, unplanned = recipe.group_visits(ex, cat, g, True, ndome=0)
        assert [v.ims for v in visits] == [[1,2],[4],[5]]
        assert [v.sky for v in visits] == [[],[3],[]]
        assert [v.plate for v in visits] == [1,2,3]
        assert extra == [] and unplanned == []

    def test_plate_era_without_dome_carries_over(self):
        # Plate era with no good dome flat: no visit ends, all objects -> extra
        ex = self.ex()
        cat = recipe.classify(ex, np.ones(5, bool), False)
        g = recipe.pluggroups(ex['gangstate'])
        visits, extra, unplanned = recipe.group_visits(ex, cat, g, False, ndome=0)
        assert visits == []
        assert extra == [1,2,4,5]
        assert unplanned == [3]

    def test_empty_plateid_carries_over(self):
        ex = table([(1, 47, 'OBJECT', '', '5', '100', 'FPS'),
                    (2, 47, 'OBJECT', '2', '5', '100', 'FPS')])
        cat = recipe.classify(ex, np.ones(2, bool), True)
        visits, extra, _ = recipe.group_visits(ex, cat, recipe.pluggroups(ex['gangstate']), True, 0)
        assert [v.ims for v in visits] == [[1,2]] and visits[0].plate == 2

    def test_pluggroup_of_first_object_is_reused(self):
        # mkplan never resets its plug-group list: every visit uses the
        # first object's group; the visit's own group is kept as well
        ex = table([(1, 47, 'OBJECT', '1', '5', '100', 'Podium'),
                    (2, 3, 'DOMEFLAT', '1', '5', '100', 'FPS'),
                    (3, 47, 'OBJECT', '2', '5', '100', 'FPS')])
        cat = recipe.classify(ex, np.ones(3, bool), True)
        g = recipe.pluggroups(ex['gangstate'])
        assert list(g) == [-1, 1, 1]
        visits, _, _ = recipe.group_visits(ex, cat, g, True, 1)
        assert [v.pluggroup for v in visits] == [-1, -1]
        assert [v.ownpluggroup for v in visits] == [-1, 1]

    def test_unplanned_sky_at_end(self):
        ex = table([(1, 47, 'OBJECT', '1', '5', '100', 'FPS'),
                    (2, 47, 'SKYFLAT', '1', '5', '100', 'FPS'),
                    (3, 47, 'SKYFLAT', '2', '5', '100', 'FPS')])
        cat = recipe.classify(ex, np.ones(3, bool), True)
        visits, extra, unplanned = recipe.group_visits(ex, cat, recipe.pluggroups(ex['gangstate']), True, 0)
        assert [v.sky for v in visits] == [[2]]
        assert unplanned == [3]


# --------------------------------------------------------------------------
# rules
# --------------------------------------------------------------------------

class TestRules:
    def test_nearest_first_stable(self):
        assert recipe.nearest_first([10, 14, 6, 12], 10) == [10, 12, 14, 6] or \
            recipe.nearest_first([10, 14, 6, 12], 10) == [10, 12, 6, 14]
        # ties keep the input order
        assert recipe.nearest_first([8, 12], 10) == [8, 12]
        assert recipe.nearest_first([12, 8], 10) == [12, 8]

    def test_psf_existing_quartz_first(self):
        p = SetProducts(psf={20, 5})
        c = recipe.choose_psf(10, quartz=[20, 30], dome=[5, 11], products=p)
        assert c.value == 20 and 'quartz' in c.rule

    def test_psf_existing_dome_when_no_quartz_psf(self):
        p = SetProducts(psf={5})
        c = recipe.choose_psf(10, quartz=[20, 30], dome=[5, 11], products=p)
        assert c.value == 5 and 'dome' in c.rule

    def test_psf_not_built_nearest_quartz(self):
        c = recipe.choose_psf(10, quartz=[20, 30], dome=[11], products=SetProducts())
        assert c.value == 20 and 'not built' in c.rule

    def test_psf_night_fallback(self):
        p = SetProducts(nightpsf=[3, 9, 40])
        assert recipe.choose_psf(10, [], [], p).value == 9
        assert recipe.choose_psf(10, [], [], p, fallback_nightpsf=False).value is None
        c = recipe.plan_psf(recipe.Choice(None, 'none'), 39, p)
        assert c.value == 40

    def test_flux_same_group_first(self):
        p = SetProducts(flux={1, 50})
        c = recipe.choose_flux(48, group=1, dome=[1, 50], domegroups=[1, 0], products=p)
        assert c.value == 1 and 'same plugging group' in c.rule
        assert c.candidates == [1, 50]

    def test_flux_other_group(self):
        p = SetProducts(flux={50})
        c = recipe.choose_flux(48, group=1, dome=[1, 50], domegroups=[1, 0], products=p)
        assert c.value == 50 and 'other plugging group' in c.rule

    def test_flux_not_built(self):
        c = recipe.choose_flux(48, group=0, dome=[1, 50], domegroups=[1, 0], products=SetProducts())
        assert c.value == 50 and 'not built' in c.rule

    def test_flux_none(self):
        c = recipe.choose_flux(48, 0, [], [], SetProducts())
        assert c.value is None
        assert recipe.plan_flux(c, 48, SetProducts(nightflux=[40, 47])).value == 47

    def test_fpi(self):
        p = SetProducts(wavefpi={5, 30})
        assert recipe.choose_fpi([10, 12], 59610, [5, 11, 30], p, fps=True).value == 5
        assert recipe.choose_fpi([28, 30], 59610, [5, 11, 30], p, fps=True).value == 30
        # before 59604, or plates: no FPI
        assert recipe.choose_fpi([10], 59600, [5], p, fps=True).value is None
        assert recipe.choose_fpi([10], 59610, [5], p, fps=False).value is None
        # no apWaveFPI: sky
        assert recipe.choose_fpi([10], 59610, [11], p, fps=True).value is None

    def test_wave(self):
        assert recipe.choose_wave(61381, SetProducts(dailywave={61381, 61380})).value == 61381
        # no DailyWave this night: the nearest night's, earlier first on a tie
        c = recipe.choose_wave(61381, SetProducts(dailywave={61379, 61383}))
        assert c.value == 61379 and 'nearest night' in c.rule
        assert recipe.choose_wave(61381, SetProducts(dailywave={61384, 61379})).value == 61379
        assert recipe.choose_wave(61381, SetProducts(dailywave={61382, 61379})).value == 61382
        assert recipe.choose_wave(61381, SetProducts(dailywave={61381 + 31})).value is None
        assert recipe.wave_candidates(100, 2) == [100, 99, 101, 98, 102]

    def test_lsf(self):
        p = SetProducts(dailylsf={61381})
        assert recipe.choose_lsf(61381, {'lsf': '1234'}, p, True).value == 61381
        assert recipe.choose_lsf(61381, {'lsf': '1234'}, p, False).value == 1234
        assert recipe.choose_lsf(61381, {'lsf': None}, SetProducts(), True).value == 0

    def test_builder_psf(self):
        assert recipe.builder_psf(10, 'x-99', SetProducts(nightpsf=[4, 12])).value == 12
        assert recipe.builder_psf(10, 'apogee-n-99', SetProducts()).value == 99
        assert recipe.builder_psf(10, None, SetProducts()).value is None

    def test_first_built(self):
        assert recipe.first_built([3, 4, 5], lambda x: x > 3) == 4
        assert recipe.first_built([3], lambda x: False) is None


# --------------------------------------------------------------------------
# resolver
# --------------------------------------------------------------------------

def fps_night():
    return table([
        (100, 3, 'DOMEFLAT', '9', '5', '100', 'FPS'),
        (101, 3, 'QUARTZFLAT', '9', '5', '100', 'FPS'),
        (102, 3, 'ARCLAMP', '9', '5', '100', 'FPS'),
        (103, 3, 'FPI', '9', '5', '100', 'FPS'),
        (104, 47, 'OBJECT', '10', '5', '100', 'FPS'),
        (105, 47, 'OBJECT', '10', '5', '100', 'FPS'),
        (106, 47, 'SKYFLAT', '11', '-999', '100', 'FPS'),
        (107, 47, 'OBJECT', '11', '6', '101', 'FPS'),
        (108, 3, 'DARK', '11', '6', '101', 'FPS'),
        (109, 5, 'OBJECT', '11', '6', '101', 'FPS'),
        (110, 47, 'OBJECT', '11', '6', '101', 'FPS'),
    ])


class TestResolveNight:
    def resolve(self, okay=None, products=None, mjd=61381):
        ex = fps_night()
        if okay is None:
            okay = np.ones(len(ex), bool)
        if products is None:
            products = SetProducts(psf={101}, flux={100}, wavefpi={103}, dailywave={mjd})
        return recipe.resolve_night(ex, okay, mjd, 'apo25m', 'daily', products,
                                    {'modelpsf': 'apogee-n-59549', 'lsf': '30000'},
                                    dailylsf_on=False)

    def test_visits_and_values(self):
        recs, visits = self.resolve()
        byn = {r.num: r for r in recs}
        assert [v.ims for v in visits] == [[104, 105], [107, 110]]
        assert visits[1].sky == [106]
        for n in (104, 105, 107, 110):
            r = byn[n]
            assert r.plan == 'visit' and r.psfid == 101 and r.fluxid == 100
            assert r.fpiid == 103 and r.shift_method == 'fpi'
            assert r.modelpsf == 'apogee-n-59549' and r.exttype == 5
            assert r.waveid == 61381 and r.lsfid == 30000
            assert r.plugmap == 'confSummary'
        assert byn[106].plan == 'sky' and byn[106].shift_method == 'sky' and byn[106].fpiid is None
        assert byn[106].skyfibers == 'all'

    def test_all_fpis_take_the_fpi_builders_psf(self):
        # build_fpi extracts every FPI of the night, bad ones too, with the
        #   one PSF nearest the first FPI; a late FPI must not get its own
        ex = table(list(fps_night()) + [(111, 3, 'FPI', '11', '6', '101', 'FPS'),
                                        (112, 3, 'FPI', '11', '6', '101', 'FPS')])
        okay = np.ones(len(ex), bool)
        okay[-1] = False
        products = SetProducts(psf={101, 110}, flux={100}, wavefpi={103},
                               dailywave={61381}, nightpsf=[101, 110])
        recs, _ = recipe.resolve_night(ex, okay, 61381, 'apo25m', 'daily', products,
                                       {'modelpsf': 'apogee-n-59549', 'lsf': '30000'},
                                       dailylsf_on=False)
        byn = {r.num: r for r in recs}
        assert byn[103].psfid == 101 and byn[111].psfid == 101
        assert 'first FPI' in byn[111].rule['psfid']
        # arcs keep their own nearest PSF
        assert byn[102].psfid == 101

    def test_other_types(self):
        recs, _ = self.resolve()
        byn = {r.num: r for r in recs}
        assert byn[108].extract is False and byn[108].plan == ''
        # no cal or extra plans: the visit rule from the exposure itself
        assert byn[109].category == 'extra' and byn[109].plan == ''
        assert byn[109].psfid == 101 and byn[109].fluxid == 100
        assert byn[101].plan == '' and byn[101].psfid == 101
        assert byn[102].psfid == 59549   # arc: builder rule, model PSF's dense PSF
        assert byn[102].fluxid == 100
        assert byn[100].category == 'dome' and byn[100].fluxid == 100
        assert byn[103].category == 'fpi' and byn[103].fluxid == 100

    def test_quartz_uses_its_own_psf(self):
        # Two quartz flats: each takes its own apPSF (today's cal plan gave
        #   both the last one)
        ex = table([(1, 3, 'DOMEFLAT', '9', '5', '100', 'FPS'),
                    (2, 3, 'QUARTZFLAT', '9', '5', '100', 'FPS'),
                    (3, 47, 'OBJECT', '10', '5', '100', 'FPS'),
                    (4, 3, 'QUARTZFLAT', '10', '5', '100', 'FPS')])
        recs, _ = recipe.resolve_night(ex, np.ones(4, bool), 61381, 'apo25m', 'daily',
                                       SetProducts(psf={2, 4}, flux={1}), {'modelpsf': None, 'lsf': None})
        byn = {r.num: r for r in recs}
        assert byn[2].psfid == 2 and byn[4].psfid == 4
        assert byn[2].fluxid == 1 and byn[4].fluxid == 1

    def test_extra_nearest_psf(self):
        ex = table([(1, 3, 'QUARTZFLAT', '9', '5', '100', 'FPS'),
                    (2, 47, 'BLAH', '9', '5', '100', 'FPS'),
                    (9, 3, 'QUARTZFLAT', '9', '5', '100', 'FPS'),
                    (10, 47, 'BLAH', '9', '5', '100', 'FPS')])
        recs, _ = recipe.resolve_night(ex, np.ones(4, bool), 61381, 'apo25m', 'daily',
                                       SetProducts(psf={1, 9}), {'modelpsf': None, 'lsf': None})
        byn = {r.num: r for r in recs}
        assert byn[2].psfid == 1 and byn[10].psfid == 9

    def test_plate_era_own_dome(self):
        # Plate era: each plate's own dome flat, for the apFlux and the PSF,
        #   even when a quartz apPSF exists and another dome is nearer
        ex = table([(10, 47, 'OBJECT', '7001', '5', '100', ''),
                    (11, 47, 'OBJECT', '7001', '5', '100', ''),
                    (12, 3, 'DOMEFLAT', '7001', '5', '100', ''),
                    (13, 47, 'OBJECT', '7002', '6', '101', ''),
                    (14, 47, 'OBJECT', '7002', '6', '101', ''),
                    (15, 3, 'DOMEFLAT', '7002', '6', '101', ''),
                    (16, 47, 'OBJECT', '7003', '7', '102', ''),
                    (20, 3, 'QUARTZFLAT', '7003', '7', '102', '')])
        recs, visits = recipe.resolve_night(ex, np.ones(len(ex), bool), 58000, 'apo25m', 'daily',
                                            SetProducts(psf={12, 15, 20}, flux={12, 15}),
                                            {'modelpsf': None, 'lsf': None})
        byn = {r.num: r for r in recs}
        assert [v.ims for v in visits] == [[10, 11], [13, 14], [16]]
        assert byn[10].psfid == 12 and byn[10].fluxid == 12
        assert byn[13].psfid == 15 and byn[13].fluxid == 15   # not 12, which is nearer
        assert 'own dome' in byn[13].rule['fluxid']
        # two dome flats for a plate: the nearest one that has its product
        recs2, _ = recipe.resolve_night(ex, np.ones(len(ex), bool), 58000, 'apo25m', 'daily',
                                        SetProducts(psf={12, 15, 20}, flux={15}),
                                        {'modelpsf': None, 'lsf': None})
        assert {r.num: r for r in recs2}[10].fluxid == 12   # 12 not built: still its own
        assert 'not built' in {r.num: r for r in recs2}[10].rule['fluxid']
        # a plate without its own dome flat: today's rule, with the reason
        assert byn[16].psfid == 20 and byn[16].fluxid == 15
        assert 'no good dome flat' in byn[16].reason

    def test_plate_era_two_domes_first_built(self):
        ex = table([(10, 47, 'OBJECT', '7001', '5', '100', ''),
                    (12, 3, 'DOMEFLAT', '7001', '5', '100', ''),
                    (20, 3, 'DOMEFLAT', '7001', '5', '100', '')])
        recs, _ = recipe.resolve_night(ex, np.ones(3, bool), 58000, 'apo25m', 'daily',
                                       SetProducts(psf={12, 20}, flux={20}), {'modelpsf': None, 'lsf': None})
        r = recs[0]
        assert r.psfid == 12 and r.fluxid == 20

    def test_no_fpi_before_59604(self):
        recs, _ = self.resolve(mjd=59600,
                               products=SetProducts(psf={101}, flux={100}, wavefpi={103}))
        r = [r for r in recs if r.num == 104][0]
        assert r.fpiid is None and r.shift_method == 'sky'

    def test_qa_bad(self):
        okay = np.ones(11, bool); okay[0] = False    # the dome flat
        recs, _ = self.resolve(okay=okay, products=SetProducts(psf={101}))
        byn = {r.num: r for r in recs}
        assert byn[100].extract is False and 'QA' in byn[100].reason
        assert byn[104].fluxid is None

    def test_no_quartz(self):
        okay = np.ones(11, bool); okay[1] = False    # the quartz flat
        recs, _ = self.resolve(okay=okay, products=SetProducts(psf={100}, flux={100}))
        byn = {r.num: r for r in recs}
        assert byn[109].psfid == 100   # extra: the dome apPSF
        assert byn[101].extract is False

    def test_unsorted_input(self):
        ex = fps_night()[::-1]
        recs, _ = recipe.resolve_night(ex, np.ones(len(ex), bool), 61381, 'apo25m', 'daily',
                                       SetProducts(psf={101}, flux={100}), {'modelpsf': None, 'lsf': None})
        assert [r.num for r in recs] == sorted(ex['num'])
        assert all(r.exttype == 4 for r in recs)

    def test_todict(self):
        recs, _ = self.resolve()
        d = recs[0].todict()
        assert d['num'] == 100 and 'rule' in d


# --------------------------------------------------------------------------
# build list
# --------------------------------------------------------------------------

class TestBuildList:
    def test_fps(self):
        ex = fps_night()
        okay = np.ones(len(ex), bool)
        out = recipe.build_list(ex, okay, 61381, SetProducts(dailywave={61381}),
                                {'lsf': '30000'}, dailylsf_on=True,
                                dailywave_frames=[102], dithergroup={102: 1, 103: 1})
        assert out['psf'] == [101]
        assert out['flux'] == [100]
        assert out['arcs'] == [102]
        assert out['dailywave'] == [61381]
        assert out['fpi'] == [103]
        assert out['dailylsf'] == [61381]
        assert out['telluric'] == ['61381-30000']

    def test_plates_and_missing(self):
        ex = fps_night()
        okay = np.ones(len(ex), bool); okay[2] = False   # the arc
        out = recipe.build_list(ex, okay, 57000, SetProducts(), {'lsf': None},
                                dailywave_frames=[102], dithergroup={102: 1, 103: 2})
        assert out['psf'] == [100, 101]
        assert out['arcs'] == [] and out['dailywave'] == []
        assert out['fpi'] == []
        assert out['dailylsf'] == [] and out['telluric'] == []

    def test_telluric_uses_dailylsf(self):
        ex = fps_night()
        out = recipe.build_list(ex, np.ones(len(ex), bool), 61381,
                                SetProducts(dailywave={61381}, dailylsf={61381}), {'lsf': '30000'})
        assert out['telluric'] == ['61381-61381']


# --------------------------------------------------------------------------
# mkplan uses the same grouping: random nights, resolver vs make_mjd5_yaml
# --------------------------------------------------------------------------

class FakeLoad:
    prefix = 'ap'
    telescope = 'apo25m'
    root = None

    def __init__(self, apred=None, telescope=None):
        pass

    def product_exists(self, product, name, mjd=None):
        if product == 'psf':
            return all(os.path.exists(f'{self.root}/cal/apPSF-{c}-{int(name):08d}.fits') for c in 'abc')
        return False

    def filename(self, code, num=0, mjd=None, plate=None, field=None, chip=None):
        root = self.root
        if code in ('Plan', 'CalPlan', 'DarkPlan', 'ExtraPlan'):
            return f'{root}/plans/{code}-{plate}-{field}-{mjd}.yaml'
        if code == 'Flux' and num == 0 and chip == 'b':
            return f'{root}/cal/apFlux-b-00000000.fits'
        if code == 'Wave' and num == 0:
            return f'{root}/cal/apWave-00000000.fits'
        if isinstance(num, str) and not num.isdigit():
            return f'{root}/cal/ap{code}-{num}.fits'
        return f'{root}/cal/ap{code}-{int(num):08d}.fits'


def random_night(rng):
    n = rng.randint(1, 30)
    nums = sorted(rng.sample(range(10000, 10100), n))
    types = ['OBJECT'] * 6 + ['DARK', 'ARCLAMP', 'DOMEFLAT', 'DOMEFLAT', 'QUARTZFLAT', 'FPI', 'SKYFLAT']
    rows, plate, gang = [], '1', 'FPS'
    for x in nums:
        if rng.random() < 0.25:
            plate = rng.choice(['', '1', '2', '3'])
        if rng.random() < 0.15:
            gang = rng.choice(['FPS', 'Podium'])
        rows.append((x, rng.choice([5, 12, 14, 47]), rng.choice(types), plate,
                     rng.choice(['-999', '5']), rng.choice(['100', '101']), gang))
    ex = table(rows)
    okay = np.array([rng.random() > 0.15 for _ in range(n)])
    return ex, okay


def test_resolver_matches_make_mjd5_yaml(tmp_path, monkeypatch):
    from apogee_drp.plan import mkplan
    FakeLoad.root = str(tmp_path)
    monkeypatch.setenv('APOGEEREDUCEPLAN_DIR', str(tmp_path))
    monkeypatch.setenv('APOGEE_DATA_N', str(tmp_path))
    monkeypatch.setattr(mkplan.apload, 'ApLoad', FakeLoad)
    rng = random.Random(3)
    nchecked = 0
    for t in range(150):
        mjd = rng.choice([57000, 59610])
        ex, okay = random_night(rng)
        # every quartz flat good, so mkplan's extra plan does not hit its
        #   calfluxid bug (UnboundLocalError without a cal plan)
        okay[np.asarray(ex['exptype']) == 'QUARTZFLAT'] = True
        if not np.any((np.asarray(ex['exptype']) == 'QUARTZFLAT')):
            continue
        cal = tmp_path / 'cal'
        if cal.exists():
            for f in cal.iterdir():
                f.unlink()
        cal.mkdir(exist_ok=True)
        for x in ex['num']:
            for code in ('PSF', 'Flux'):
                if rng.random() < 0.4:
                    for ch in 'abc':
                        (cal / f'ap{code}-{ch}-{int(x):08d}.fits').touch()
            if rng.random() < 0.4:
                for ch in 'abc':
                    (cal / f'apWaveFPI-{ch}-{mjd}-{int(x):08d}.fits').touch()
        if rng.random() < 0.5:
            for ch in 'abc':
                (cal / f'apWave-{ch}-{mjd}.fits').touch()
        monkeypatch.setattr(mkplan.info, 'expinfo', lambda observatory=None, mjd5=None: copy.deepcopy(ex))
        monkeypatch.setattr(mkplan.masterqa, 'stored_check',
                            lambda load, nums, exptypes=None, logger=None: {'okay': okay, 'mask': np.where(okay, 0, 8)})
        with contextlib.redirect_stdout(io.StringIO()):
            out, _ = mkplan.make_mjd5_yaml(mjd, 'daily', 'apo25m', clobber=True)
        prods = recipe.DiskProducts(FakeLoad())
        recs, _ = recipe.resolve_night(ex, okay, mjd, 'apo25m', 'daily', prods,
                                       {'modelpsf': None, 'lsf': None})
        byn = {r.num: r for r in recs}
        for p in out:
            kind = ('sky' if p.get('sky') else 'cal' if p.get('cal') else 'extra' if p.get('extra')
                    else 'dark' if p.get('dark') else 'visit')
            if kind == 'dark':
                assert all(byn[n].extract is False for n in p['ims'])
                continue
            if kind in ('cal', 'extra'):
                # no cal or extra plans in the new rules; only the membership
                assert all(byn[n].plan == '' and byn[n].category in ('cal', 'extra', 'object')
                           for n in p['ims'])
                continue
            for num in p['ims']:
                r = byn[num]
                nchecked += 1
                assert r.plan == kind
                if kind in ('visit', 'sky') and mjd >= recipe.FPS_MJD:
                    # make_mjd5_yaml leaves None for mkplan.mkplan's own
                    #   fallbacks, which the resolver applies.  Plate era:
                    #   the plate's own dome flat instead (tested above)
                    if p['psfid'] is not None:
                        assert r.psfid == p['psfid']
                    if p['fluxid'] is not None:
                        assert r.fluxid == p['fluxid']
                if kind == 'visit':
                    assert r.fpiid == (int(p['fpi']) if 'fpi' in p else None)
                if 'waveid' in p:   # make_mjd5_yaml: the night's DailyWave
                    assert r.waveid == int(p['waveid'])
    assert nchecked > 150
