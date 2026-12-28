"""
Exposure recipes: which calibrations each exposure of a night is extracted
and calibrated with, and why.

One rule table in code, used by the drivers (design: docs/design/ap2d-stage.md,
section 4.2):

* ``2d`` resolves the extraction part (psfid, modelpsf, exttype),
* ``cal`` the night's build list (:func:`build_list`),
* ``calib1d`` the calibration part (fluxid, waveid, fpiid, lsfid, shift).

The first version reproduces today's choices, those of
``mkplan.make_mjd5_yaml`` / ``mkplan.mkplan`` for the visit and sky plans
and of ``rundailycals`` and ``makecal`` for the calibration builders.  There
are no cal, extra or dark plans (design decision 19): quartz flats and extra
exposures take the visit rule, measured from the exposure itself, and arcs,
dome flats and FPIs the PSF their builders use.  Every later change to a
rule is reviewed on its own.

The visit grouping (:func:`pluggroups`, :func:`classify`,
:func:`group_visits`) is the code ``make_mjd5_yaml`` uses, so the plans and
the recipes cannot disagree on which exposures form a visit.

Choices that depend on which products were built are kept as ordered
candidate lists (best first); :func:`first_built` picks the first one that
exists, so a driver can choose among the products that actually finished.

Nothing in this module reads images.  The products on disk are looked up
through a small interface (:class:`DiskProducts`), which tests replace.
"""

import os
from dataclasses import dataclass, field, asdict
from glob import glob
from typing import Any, Optional

import numpy as np

# Exposure types that are calibrations (mkplan.make_mjd5_yaml)
CALTYPES = ['DARK','ARCLAMP','DOMEFLAT','QUARTZFLAT','FPI','INTERNALFLAT']
# First FPS MJD (mkplan.make_mjd5_yaml)
FPS_MJD = 59556
# Two-FPI fibers used routinely from this MJD on (mkplan.make_mjd5_yaml)
FPI_MJD = 59604
CHIPS = ['a','b','c']

# Exposure categories (classify)
BAD = 'bad'          # failed the QA check: not used
DARK = 'dark'        # DARK, INTERNALFLAT: reduced to 2D only
CAL = 'cal'          # QUARTZFLAT, ARCLAMP (today's cal plan)
SKY = 'sky'          # sky frames: the visit's sky plan
OBJECT = 'object'    # science exposures: the visit plan
DOME = 'dome'        # DOMEFLAT: apFlux builder
FPI = 'fpi'          # FPI: apWaveFPI builder
EXTRA = 'extra'      # anything else (today's extra plan)


# --------------------------------------------------------------------------
# Visit grouping (shared with mkplan.make_mjd5_yaml)
# --------------------------------------------------------------------------

def pluggroups(gangstate):
    """
    Gang-connector plugging groups: time periods of constant gang state.

    Exposures taken with the gang connector at the FPS get the number of
    their plugging; Podium exposures get -1.  A Podium -> FPS change starts
    a new group.  This does NOT work for LCO, where the gang state is not
    known (as in mkplan).

    Inherited from mkplan: an FPS -> Podium change does not update the
    current state, so a later return to the FPS is not a new group.  The
    group number goes up at most once a night, when the night starts at
    the Podium.

    Parameters
    ----------
    gangstate : array of str
       Gang state of each exposure, in exposure order.

    Returns
    -------
    groups : numpy int array
       Plugging group of each exposure.
    """
    gangstate = np.asarray(gangstate)
    groups = np.full(len(gangstate),-1,int)
    if len(gangstate)==0:
        return groups
    current = gangstate[0]
    group = 0
    for e in range(len(gangstate)):
        if gangstate[e] == current:
            if gangstate[e]=='FPS':
                groups[e] = group
        else:
            # Podium -> FPS, new plugging group
            if current=='Podium':
                group += 1
                current = gangstate[e]
                groups[e] = group
            # FPS -> Podium
            else:
                groups[e] = -1
    return groups


def classify(expinfo,okay,fps):
    """
    Category of each exposure, as the mkplan scan sorts them into plans.

    Parameters
    ----------
    expinfo : table
       The night's exposures in exposure order (exptype, nread, designid).
    okay : array of bool
       QA result of each exposure.
    fps : bool
       FPS era (MJD >= 59556).

    Returns
    -------
    category : numpy str array
       One of BAD, DARK, CAL, SKY, OBJECT, DOME, FPI, EXTRA.
    """
    n = len(expinfo['num'])
    cat = np.zeros(n,dtype=(str,10))
    for i in range(n):
        exptype = expinfo['exptype'][i]
        nread = expinfo['nread'][i]
        if okay[i]==False:
            cat[i] = BAD
        elif exptype in ('DARK','INTERNALFLAT'):
            cat[i] = DARK
        elif exptype in ('QUARTZFLAT','ARCLAMP'):
            cat[i] = CAL
        # Sky frame
        elif ((exptype=='SKYFLAT') or (expinfo['designid'][i]=='-999')) and (exptype not in CALTYPES):
            cat[i] = SKY
        # Plate era (as DR17 apmkplan.pro): short OBJECT exposures with
        #   10<nread<15 are sky frames
        elif (not fps) and (exptype=='OBJECT') and (nread>10) and (nread<15):
            cat[i] = SKY
        # Object exposure, used to be >15
        elif (exptype=='OBJECT') and (nread>13):
            cat[i] = OBJECT
        elif exptype=='DOMEFLAT':
            cat[i] = DOME
        elif exptype=='FPI':
            cat[i] = FPI
        else:
            cat[i] = EXTRA
    return cat


@dataclass
class Visit:
    """ One visit (object plan) and its sky exposures, as mkplan forms them."""
    index: int                 # row of the visit's last exposure in expinfo
    plate: int                 # plate ID, or the configuration ID for FPS
    plateid: str
    configid: str
    designid: str
    fieldid: str
    ims: list                  # object exposures
    sky: list                  # sky exposures (the visit's sky plan)
    pluggroup: int             # the plugging group mkplan uses for the apFlux
    ownpluggroup: int          # the plugging group of the visit's first exposure


def group_visits(expinfo,category,pluggroup,fps,ndome):
    """
    Group the night's object and sky exposures into visits, as mkplan does.

    A visit ends where the plate/configuration changes or at the last
    exposure, if it has object exposures, a plate ID and (plate era) the
    night has good dome flats.  Otherwise its exposures carry over to the
    next visit.  Sky exposures go to the next visit that ends.  Object
    exposures left at the end go to the extra plan; sky exposures left at
    the end are in no plan (as today).

    Two inherited behaviours are reproduced and recorded on the Visit:
    ``pluggroup`` is the group of the night's first object exposure for
    every visit (mkplan never resets its list), while ``ownpluggroup`` is
    the group of the visit's own first exposure.

    Parameters
    ----------
    expinfo : table
       The night's exposures in exposure order (num, plateid, configid,
       designid, fieldid).  For FPS, plateid holds the configid.
    category : array of str
       From classify().
    pluggroup : array of int
       From pluggroups().
    fps : bool
       FPS era.
    ndome : int
       Number of good dome flats this night.

    Returns
    -------
    visits : list of Visit
    extra : list of int
       Exposures for the extra plan: EXTRA exposures and leftover objects.
    unplanned : list of int
       Sky exposures that are in no plan.
    """
    n = len(expinfo['num'])
    visits, extra = [], []
    exp, exppluggroup, sky = [], [], []
    ownpg = -1
    for i in range(n):
        num = int(expinfo['num'][i])
        if category[i]==SKY:
            sky.append(num)
        elif category[i]==OBJECT:
            exp.append(num)
            exppluggroup.append(int(pluggroup[i]))
            if len(exp)==1:
                ownpg = int(pluggroup[i])
        elif category[i]==EXTRA:
            extra.append(num)
        # End of this plate block: if plateid changed or last exposure.
        #   FPS needs no dome flat with each visit (domeflat lookup table).
        platechange = expinfo['plateid'][i] != expinfo['plateid'][np.minimum(i+1,n-1)]
        if (platechange or i==n-1) and expinfo['plateid'][i]!='' and len(exp)>0 and (ndome>0 or fps):
            if fps:
                try:
                    plate = int(expinfo['configid'][i])
                except:
                    plate = 0
            else:
                plate = int(expinfo['plateid'][i])
            visits.append(Visit(index=i,plate=plate,plateid=str(expinfo['plateid'][i]),
                                configid=str(expinfo['configid'][i]),
                                designid=str(expinfo['designid'][i]),
                                fieldid=str(expinfo['fieldid'][i]),
                                ims=exp,sky=sky,pluggroup=exppluggroup[0],ownpluggroup=ownpg))
            exp = []
            sky = []
    # Some object exposures not used in visit plan files
    extra += exp
    return visits, extra, sky


# --------------------------------------------------------------------------
# Products that exist
# --------------------------------------------------------------------------

class DiskProducts:
    """
    Which calibration products exist, by the same checks mkplan uses.

    Each method answers for one product; the results are cached.  Tests
    replace this class with one that answers from a set.
    """

    def __init__(self,load):
        self.load = load
        self._cache = {}

    def _all3(self,filename,code):
        prefix = self.load.prefix
        files = [filename.replace(prefix+code+'-',prefix+code+'-'+ch+'-') for ch in CHIPS]
        return all(os.path.exists(f) for f in files)

    def _cached(self,key,func):
        if key not in self._cache:
            self._cache[key] = func()
        return self._cache[key]

    def psf(self,num):
        """ apPSF of exposure num exists (all three chips)."""
        return self._cached(('psf',int(num)),
            lambda: self._all3(self.load.filename('PSF',num=int(num)),'PSF'))

    def flux(self,num):
        """ apFlux of dome flat num exists (all three chips)."""
        return self._cached(('flux',int(num)),
            lambda: self._all3(self.load.filename('Flux',num=int(num)),'Flux'))

    def wavefpi(self,mjd,num):
        """ apWaveFPI of FPI exposure num exists (all three chips)."""
        def f():
            load = self.load
            name = os.path.dirname(load.filename('Wave',num=0))+'/'+load.prefix+'WaveFPI-%s-%8d.fits' % (str(mjd),int(num))
            return self._all3(name,'WaveFPI')
        return self._cached(('wavefpi',int(mjd),int(num)),f)

    def dailywave(self,mjd):
        """ The night's DailyWave (apWave-[abc]-MJD) exists."""
        def f():
            name = self.load.filename('Wave',num=0)[0:-13]+str(int(mjd))+'.fits'
            return self._all3(name,'Wave')
        return self._cached(('dailywave',int(mjd)),f)

    def dailylsf(self,mjd):
        """ The night's DailyLSF exists."""
        return self._cached(('dailylsf',int(mjd)),
            lambda: bool(self.load.product_exists('dailylsf',int(mjd))))

    def night_fluxes(self,num):
        """ apFlux files (chip b) whose number has num's first four digits (mkplan.mkplan)."""
        def f():
            load = self.load
            base = ('%08d' % int(num))[:4]
            fluxfile = load.filename('Flux',num=0,mjd=None,chip='b')
            files = glob(fluxfile.replace('-00000000','-'+base+'????'))
            return sorted(int(os.path.basename(x)[len(load.prefix)+7:len(load.prefix)+15]) for x in files)
        return self._cached(('nightfluxes',('%08d' % int(num))[:4]),f)

    def night_psfs(self,num):
        """ Complete apPSFs whose number has num's first four digits (same day)."""
        def f():
            load = self.load
            base = ('%08d' % int(num))[:4]
            directory = os.path.dirname(str(load.filename('PSF',num=int(num),chip='b')))
            out = []
            for filename in glob(os.path.join(directory,load.prefix+'PSF-b-'+base+'????.fits')):
                stem = os.path.basename(filename)[len(load.prefix)+6:len(load.prefix)+14]
                if stem.isdigit() and load.product_exists('psf',int(stem)):
                    out.append(int(stem))
            return sorted(out)
        return self._cached(('nightpsfs',('%08d' % int(num))[:4]),f)


def first_built(candidates,exists):
    """ First candidate for which exists(candidate) is True, or None."""
    for c in candidates:
        if exists(c):
            return c
    return None


def nearest_first(values,target):
    """ values sorted by distance to target; ties keep the input order."""
    values = [int(v) for v in values]
    order = np.argsort(np.abs(np.array(values,float)-float(target)),kind='stable')
    return [values[k] for k in order]


# --------------------------------------------------------------------------
# The rules
# --------------------------------------------------------------------------

@dataclass
class Choice:
    """ A resolved value with the rule that chose it and its fallbacks."""
    value: Any
    rule: str
    candidates: list = field(default_factory=list)
    reason: str = ''


def choose_psf(num,quartz,dome,products,fallback_nightpsf=True):
    """
    Trace PSF of a visit (mkplan.make_mjd5_yaml): the nearest quartz flat
    whose apPSF exists, else the nearest dome flat whose apPSF exists; if
    none exists, the nearest quartz, else the nearest dome (to be built);
    with neither, the nearest complete apPSF of the same day (mkplan.mkplan).
    Distances are from the visit's first exposure.
    """
    q = nearest_first(quartz,num)
    d = nearest_first(dome,num)
    cands = q+d
    for k,c in enumerate(cands):
        if products.psf(c):
            kind = 'quartz' if k<len(q) else 'dome'
            return Choice(c,'nearest existing '+kind+' apPSF',cands)
    if len(cands)>0:
        kind = 'quartz' if len(q)>0 else 'dome'
        return Choice(cands[0],'nearest '+kind+' flat (apPSF not built)',cands,'no apPSF exists yet')
    if fallback_nightpsf:
        night = nearest_first(products.night_psfs(num),num)
        if len(night)>0:
            return Choice(night[0],'nearest apPSF of the day',night)
    return Choice(None,'none',[], 'no quartz or dome flat, no apPSF of the day')


def plan_psf(choice,im1,products):
    """
    mkplan.mkplan's fallback when a plan has no psfid: the nearest complete
    apPSF of the day to the plan's first exposure.
    """
    if choice.value is not None:
        return choice
    night = nearest_first(products.night_psfs(im1),im1)
    if len(night)>0:
        return Choice(night[0],'nearest apPSF of the day',night)
    return Choice(None,'none',[],'no quartz or dome flat, no apPSF of the day')


def plan_flux(choice,im1,products):
    """
    mkplan.mkplan's fallback when a plan has no fluxid: the nearest apFlux
    of the day to the plan's first exposure.
    """
    if choice.value is not None:
        return choice
    night = nearest_first(products.night_fluxes(im1),im1)
    if len(night)>0:
        return Choice(night[0],'nearest apFlux of the day',night)
    return Choice(None,'none',[],'no good dome flat, no apFlux of the day')


def builder_psf(num,modelpsf,products):
    """
    Trace PSF the calibration builders use (process._nearest_night_psf):
    the nearest complete apPSF of the same day, else the model PSF's dense
    PSF.
    """
    night = nearest_first(products.night_psfs(num),num)
    if len(night)>0:
        return Choice(night[0],'builder: nearest apPSF of the day',night)
    if modelpsf not in (None,0,''):
        try:
            return Choice(int(str(modelpsf).rsplit('-',1)[-1]),'builder: model PSF dense PSF',[])
        except ValueError:
            pass
    return Choice(None,'none',[],'no apPSF of the day and no model PSF')


def flux_candidates(num,group,dome,domegroups):
    """
    apFlux candidates in fallback order (mkplan.make_mjd5_yaml): the dome
    flats of the same plugging group, nearest first, then the others,
    nearest first.  Distances are from num.
    """
    dome = [int(d) for d in dome]
    domegroups = list(domegroups)
    same = [d for d,g in zip(dome,domegroups) if g==group]
    other = [d for d,g in zip(dome,domegroups) if g!=group]
    return nearest_first(same,num)+nearest_first(other,num), len(same)


def plate_dome(num,plateid,dome,domeplates):
    """
    Plate era: the plate's own dome flats, nearest to num first.

    Each plugging of a plate changes the fiber throughput, so the apFlux must
    come from a dome flat of the same plate; the traces drift during the
    night, so the PSF comes from the same flat.  Returns [] when the plate
    has no good dome flat.
    """
    own = [int(d) for d,p in zip(dome,domeplates) if str(p)==str(plateid) and str(p)!='']
    return nearest_first(own,num)


def choose_flux(num,group,dome,domegroups,products):
    """
    apFlux of a visit: the first candidate whose apFlux exists; if none
    exists, the first candidate (to be built).  This equals mkplan's choice.
    """
    cands,nsame = flux_candidates(num,group,dome,domegroups)
    for k,c in enumerate(cands):
        if products.flux(c):
            rule = 'nearest existing apFlux, same plugging group' if k<nsame else 'nearest existing apFlux, other plugging group'
            return Choice(c,rule,cands)
    if len(cands)>0:
        rule = 'nearest dome flat, same plugging group' if nsame>0 else 'nearest dome flat, other plugging group'
        return Choice(cands[0],rule+' (apFlux not built)',cands,'no apFlux exists yet')
    return Choice(None,'none',[],'no good dome flat this night')


def choose_fpi(ims,mjd,fpi,products,fps):
    """
    FPI exposure for a visit's wavelength shift (mkplan.make_mjd5_yaml):
    FPS and MJD >= 59604 only; among the night's good FPI exposures whose
    apWaveFPI exists, the nearest to the visit's mean exposure number.
    """
    if not fps or int(mjd)<FPI_MJD:
        return Choice(None,'no FPI before MJD %d / plate era' % FPI_MJD,[])
    cands = nearest_first(fpi,np.mean(np.array(ims,float)))
    built = [c for c in cands if products.wavefpi(mjd,c)]
    if len(built)>0:
        return Choice(built[0],'nearest FPI with apWaveFPI',built)
    return Choice(None,'no apWaveFPI this night',cands,'sky lines instead')


# How far choose_wave looks for another night's DailyWave
WAVE_SEARCH_NIGHTS = 30


def wave_candidates(mjd,nights=WAVE_SEARCH_NIGHTS):
    """ DailyWave candidates: the night, then the nearest nights (earlier first on a tie)."""
    mjd = int(mjd)
    out = [mjd]
    for d in range(1,nights+1):
        out += [mjd-d, mjd+d]
    return out


def choose_wave(mjd,products,nights=WAVE_SEARCH_NIGHTS):
    """
    Wavelength solution: the night's DailyWave, else the nearest night's
    DailyWave within ``nights`` nights (design decision 21: DailyWave for
    all data, plate era included).  Today's mkplan falls back to the first
    apWave a directory listing returns, which is arbitrary; that is gone.
    """
    cands = wave_candidates(mjd,nights)
    for m in cands:
        if products.dailywave(m):
            if m==int(mjd):
                return Choice(m,'DailyWave of the night',cands)
            return Choice(m,'DailyWave of the nearest night',cands,'no DailyWave this night')
    return Choice(None,'none',cands,'no DailyWave within %d nights' % nights)


def choose_lsf(mjd,caldata,products,dailylsf_on):
    """ LSF: the night's DailyLSF if enabled and built, else the master cal LSF."""
    if dailylsf_on and products.dailylsf(mjd):
        return Choice(int(mjd),'DailyLSF of the night',[int(mjd)])
    val = caldata.get('lsf') if caldata is not None else None
    return Choice(_calint(val),'master cal LSF',[])


def _calint(val):
    """ Master-cal value as mkplan stores it: None -> 0, digits -> int."""
    if val is None:
        return 0
    if str(val).isdigit():
        return int(val)
    return val


# --------------------------------------------------------------------------
# The resolver
# --------------------------------------------------------------------------

@dataclass
class Recipe:
    """ What one exposure is extracted and calibrated with, and why."""
    num: int
    mjd: int
    telescope: str
    apred_vers: str
    exptype: str
    category: str
    extract: bool
    plan: str = ''              # 'visit' or 'sky' (the visit's sky plan); '' otherwise
    plate: int = 0
    configid: str = ''
    designid: str = ''
    fieldid: str = ''
    psfid: Any = None
    modelpsf: Any = None
    exttype: int = 4
    fluxid: Any = None
    waveid: Any = None
    fpiid: Any = None
    lsfid: Any = None
    shift_method: str = 'none'  # 'fpi', 'sky', 'none'
    plugmap: str = ''           # 'confSummary', 'plPlugMap', ''
    skyfibers: str = ''         # 'plugmap', 'all', ''
    fluxid_candidates: list = field(default_factory=list)
    fpiid_candidates: list = field(default_factory=list)
    rule: dict = field(default_factory=dict)
    reason: str = ''

    def todict(self):
        return asdict(self)


def resolve_night(expinfo,okay,mjd,telescope,apred,products,caldata,
                  dailylsf_on=True,fps=None):
    """
    Resolve the recipe of every exposure of a night.

    Parameters
    ----------
    expinfo : table
       The night's exposures (as info.expinfo gives them): num, exptype,
       nread, plateid, configid, designid, fieldid, gangstate.
    okay : array of bool
       QA result of each exposure (from the DB, or check.check).
    mjd : int
       MJD of the night.
    telescope, apred : str
       Telescope and reduction version.
    products : DiskProducts or equivalent
       Which calibration products exist.
    caldata : dict
       The master calibration entries for the night (cal.index.getcal).
    dailylsf_on : bool, optional
       DailyLSF enabled (apogee_drp.dailylsf_enabled()).  Default True.
    fps : bool, optional
       FPS era.  Default MJD >= 59556.

    Returns
    -------
    recipes : list of Recipe
       One per exposure, in exposure order.
    visits : list of Visit
       The visits, as mkplan groups them.
    """
    mjd = int(mjd)
    if fps is None:
        fps = mjd>=FPS_MJD
    order = np.argsort(np.asarray(expinfo['num']),kind='stable')
    expinfo = expinfo[order]
    okay = np.asarray(okay)[order]
    n = len(expinfo)
    plateid = np.array([str(p) for p in (expinfo['configid'] if fps else expinfo['plateid'])])
    ex = {'num':np.asarray(expinfo['num']),'exptype':np.asarray(expinfo['exptype']),
          'nread':np.asarray(expinfo['nread']),'plateid':plateid,
          'configid':np.array([str(c) for c in expinfo['configid']]),
          'designid':np.array([str(c) for c in expinfo['designid']]),
          'fieldid':np.array([str(c) for c in expinfo['fieldid']])}
    category = classify(ex,okay,fps)
    groups = pluggroups(np.asarray(expinfo['gangstate']))

    nums = [int(x) for x in ex['num']]
    isdome = (ex['exptype']=='DOMEFLAT') & okay
    isquartz = (ex['exptype']=='QUARTZFLAT') & okay
    isfpi = (ex['exptype']=='FPI') & okay
    dome = [nums[k] for k in np.where(isdome)[0]]
    domeplates = [str(ex['plateid'][k]) for k in np.where(isdome)[0]]
    domegroups = [int(groups[k]) for k in np.where(isdome)[0]]
    quartz = [nums[k] for k in np.where(isquartz)[0]]
    fpi = [nums[k] for k in np.where(isfpi)[0]]
    # The FPI builder (cal/fpi.build_fpi) extracts all the night's FPI
    #   exposures, bad ones included, with the one PSF nearest the first
    allfpi = sorted(nums[k] for k in np.where(ex['exptype']=='FPI')[0])

    modelpsf = caldata.get('modelpsf') if caldata is not None else None
    modelpsf = str(modelpsf) if modelpsf not in (None,'') else None
    exttype = 5 if modelpsf is not None else 4
    wave = choose_wave(mjd,products)
    lsf = choose_lsf(mjd,caldata,products,dailylsf_on)

    visits,extra,unplanned = group_visits(ex,category,groups,fps,len(dome))

    recipes = []
    for k in range(n):
        r = Recipe(num=nums[k],mjd=mjd,telescope=telescope,apred_vers=apred,
                   exptype=str(ex['exptype'][k]),category=str(category[k]),extract=True,
                   configid=ex['configid'][k],designid=ex['designid'][k],fieldid=ex['fieldid'][k],
                   modelpsf=modelpsf,exttype=exttype,waveid=wave.value,lsfid=lsf.value)
        r.rule = {'modelpsf':'master cal' if modelpsf else 'none (trace PSF only)',
                  'waveid':wave.rule,'lsfid':lsf.rule}
        recipes.append(r)
    byn = {r.num:r for r in recipes}

    # Visits and their sky exposures
    for v in visits:
        psf0 = choose_psf(v.ims[0],quartz,dome,products,fallback_nightpsf=False)
        flux0 = choose_flux(v.ims[0],v.pluggroup,dome,domegroups,products)
        platereason = ''
        if not fps:
            # Plate era: the plate's own dome flat for the apFlux and the PSF
            own = plate_dome(v.ims[0],v.plateid,dome,domeplates)
            if len(own)>0:
                # the nearest of the plate's dome flats whose product exists,
                #   else the nearest (to be built)
                p1 = first_built(own,products.psf)
                f1 = first_built(own,products.flux)
                psf0 = Choice(own[0] if p1 is None else p1,'plate\'s own dome flat'+(' (apPSF not built)' if p1 is None else ''),own)
                flux0 = Choice(own[0] if f1 is None else f1,'plate\'s own dome flat'+(' (apFlux not built)' if f1 is None else ''),own)
            else:
                platereason = 'plate has no good dome flat: '+flux0.rule
        psf = plan_psf(psf0,v.ims[0],products)
        flux = plan_flux(flux0,v.ims[0],products)
        fpic = choose_fpi(v.ims,mjd,fpi,products,fps)
        for num in v.ims:
            r = byn[num]
            r.plan = 'visit'
            r.psfid, r.fluxid, r.fpiid = psf.value, flux.value, fpic.value
            r.fluxid_candidates, r.fpiid_candidates = flux.candidates, fpic.candidates
            r.shift_method = 'fpi' if fpic.value is not None else 'sky'
            r.plugmap = 'confSummary' if fps else 'plPlugMap'
            r.skyfibers = 'plugmap'
            r.rule.update({'psfid':psf.rule,'fluxid':flux.rule,'fpiid':fpic.rule})
            r.plate = v.plate
            if platereason:
                r.reason = _join(r.reason,platereason)
            if fps and v.pluggroup!=v.ownpluggroup:
                r.reason = _join(r.reason,'apFlux from the plugging group of the night\'s first visit (%d, not %d), as mkplan' % (v.pluggroup,v.ownpluggroup))
        if len(v.sky)>0:
            skypsf = plan_psf(psf0,v.sky[0],products)
            skyflux = plan_flux(flux0,v.sky[0],products)
        for num in v.sky:
            r = byn[num]
            r.plan = 'sky'
            r.psfid, r.fluxid, r.fpiid = skypsf.value, skyflux.value, None
            r.fluxid_candidates = skyflux.candidates
            r.shift_method = 'sky'
            r.plugmap = 'confSummary' if fps else ''
            r.skyfibers = 'all'
            r.rule.update({'psfid':'as its visit: '+skypsf.rule,'fluxid':'as its visit: '+skyflux.rule,'fpiid':'none for sky'})
            r.plate = v.plate

    # Every other exposure with light (quartz flats, extras, and the flux
    #   calibration of arcs and FPIs): the visit rule, measured from the
    #   exposure itself and with its own plugging group.  There are no cal or
    #   extra plans (design decision 19).
    def own(num):
        g = int(groups[nums.index(num)])
        psf = plan_psf(choose_psf(num,quartz,dome,products,fallback_nightpsf=False),num,products)
        flux = plan_flux(choose_flux(num,g,dome,domegroups,products),num,products)
        return psf, flux

    for r in recipes:
        if r.category==BAD:
            r.extract = False
            r.reason = _join(r.reason,'failed the QA check')
        elif r.category==DARK:
            r.extract = False
            r.reason = _join(r.reason,'reduced to 2D only')
        elif r.category==SKY and r.plan=='':
            r.extract = False
            r.reason = _join(r.reason,'sky exposure with no later visit: in no plan')
        elif r.category==EXTRA or (r.category==OBJECT and r.plan==''):
            psf, flux = own(r.num)
            r.psfid, r.fluxid, r.fluxid_candidates = psf.value, flux.value, flux.candidates
            r.shift_method = 'sky'
            r.plugmap = 'confSummary' if fps else ''
            r.skyfibers = 'plugmap'
            r.rule.update({'psfid':psf.rule,'fluxid':flux.rule,'shift':'sky if the plugmap has sky fibers'})
            if r.category==OBJECT:
                r.reason = _join(r.reason,'object exposure in no visit')
        elif r.exptype=='QUARTZFLAT':
            psf, flux = own(r.num)
            r.psfid, r.fluxid, r.fluxid_candidates = psf.value, flux.value, flux.candidates
            r.rule.update({'psfid':psf.rule,'fluxid':flux.rule})
        elif r.category in (CAL,FPI):   # ARCLAMP, FPI: PSF as their builders (makecal --wave/--fpi)
            if r.category==FPI:
                c = builder_psf(allfpi[0],modelpsf,products)
                c.rule = c.rule.replace('builder:','FPI builder (first FPI of the night):')
            else:
                c = builder_psf(r.num,modelpsf,products)
            psf, flux = own(r.num)
            r.psfid, r.fluxid, r.fluxid_candidates = c.value, flux.value, flux.candidates
            r.rule.update({'psfid':c.rule,'fluxid':flux.rule})
        elif r.category==DOME:
            c = builder_psf(r.num,modelpsf,products)
            f = choose_flux(r.num,int(groups[nums.index(r.num)]),dome,domegroups,products)
            r.psfid, r.fluxid, r.fluxid_candidates = c.value, f.value, f.candidates
            r.rule.update({'psfid':c.rule,'fluxid':'own plugging group: '+f.rule})
    return recipes, visits


def _join(a,b):
    return b if a=='' else a+'; '+b


# --------------------------------------------------------------------------
# The cal driver's build list (rundailycals)
# --------------------------------------------------------------------------

def build_list(expinfo,okay,mjd,products,caldata,dailylsf_on=True,
               dailywave_frames=None,dithergroup=None,fps=None):
    """
    The night's calibration build list, as rundailycals selects it.

    Parameters
    ----------
    expinfo : table
       The night's exposures (num, exptype).
    okay : array of bool
       QA result of each exposure.
    mjd : int
       MJD of the night.
    products : DiskProducts or equivalent
       Which products exist (dailywave, dailylsf).
    caldata : dict
       The master calibration entries for the night.
    dailylsf_on : bool, optional
       DailyLSF enabled.
    dailywave_frames : list of int, optional
       The arc frames of the night's DailyWave (its HDU 7 'frame' column);
       needed for the FPI choice.
    dithergroup : dict, optional
       Dither group of each exposure number (info.getdithergroups).
    fps : bool, optional
       FPS era.  Default MJD >= 59556.

    Returns
    -------
    builds : dict
       Lists of names for psf, flux, arcs, dailywave, fpi, dailylsf, telluric.
    """
    mjd = int(mjd)
    if fps is None:
        fps = mjd>=FPS_MJD
    nums = np.asarray(expinfo['num']).astype(int)
    exptype = np.asarray(expinfo['exptype'])
    okay = np.asarray(okay)
    def sel(types):
        return [int(n) for n,t,o in zip(nums,exptype,okay) if o and t in types]
    out = {}
    out['psf'] = sel(['QUARTZFLAT']) if fps else sel(['DOMEFLAT','QUARTZFLAT'])
    out['flux'] = sel(['DOMEFLAT'])
    out['arcs'] = sel(['ARCLAMP'])
    out['dailywave'] = [mjd] if len(out['arcs'])>0 else []
    # FPI: the first good FPI exposure in the dither group of one of the
    #   DailyWave's arc frames
    out['fpi'] = []
    if dailywave_frames is not None and dithergroup is not None:
        wgroups = {dithergroup.get(int(f),-1) for f in dailywave_frames}
        for f in sel(['FPI']):
            if dithergroup.get(f,-2) in wgroups:
                out['fpi'] = [f]
                break
    lsf = caldata.get('lsf') if caldata is not None else None
    hasdw = products.dailywave(mjd)
    out['dailylsf'] = [mjd] if (lsf is not None and hasdw and dailylsf_on) else []
    if lsf is not None and hasdw:
        lsfid = mjd if (dailylsf_on and products.dailylsf(mjd)) else lsf
        out['telluric'] = [str(mjd)+'-'+str(lsfid)]
    else:
        out['telluric'] = []
    return out
