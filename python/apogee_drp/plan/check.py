import copy
import numpy as np
import os
import shutil
from glob import glob
import pdb
import subprocess
import threading
import yaml
try:
    from yaml import CLoader as Loader, CDumper as Dumper
except ImportError:
    from yaml import Loader, Dumper

from dlnpyutils import utils as dln
from apogee_drp.utils import spectra,yanny,apload,platedata,utils
from sdss_access.path import path
from astropy.io import fits
from collections import OrderedDict
from scipy.signal import medfilt2d
from ..utils import info

# This checks APOGEE exposures to make sure that they are okay

# bitmask
# 0 - 3D does not exist
# 1 - less than 3 reads
# 2 - wrong gangstate
# 3 - wrong shutterstate
# 4 - Wrong flux

def bitmask(mask):
    """ Return values set in mask, both integers and string values"""

    # bitmask values
    # 0 - 3D does not exist
    # 1 - less than 3 reads
    # 2 - wrong gangstate
    # 3 - wrong shutterstate
    # 4 - Wrong flux
    bitnames = ['apR files do not exist','Too few reads','Wrong gangstate','Wrong shutter state','Wrong flux']
    bits = []
    bset = []
    for i in range(5):
        if mask & 2**i > 0:
            bits.append(i)
            bset.append(bitnames[i])
    return bits,bset


# Creating an ApLoad is not thread-safe.  Its sdss_access Path "replants" the
# sdss tree, which overwrites os.environ (APOGEE_REDUX, APOGEE_DATA_N, ...) with
# the tree's default directories and then puts the original values back.  A
# filename built in another thread in between points to the wrong directory, and
# the exposure looks as if its files were missing.  getinfo() holds this lock
# while it creates ApLoads and builds filenames.
_GETINFO_LOCK = threading.Lock()


def getinfo(num,apred,telescope):
    """
    Get the info needed to check various things.

    This can be called from several threads: the calls run one at a time
    (see _GETINFO_LOCK).

    Parameters
    ----------
    num : int
       APOGEE 8-digit exposure number.
    apred : str
       APOGEE reduction version, e.g. 'daily'.
    telescope : str
       Telescope name: 'apo25m' or 'lco25m'.

    Returns
    -------
    expinfo : dict
       Dictionary with information about an exposure.

    Usage
    -----
    
    expinfo = getinfo(40300010,'daily','apo25m')

    """

    with _GETINFO_LOCK:
        return _getinfo(num,apred,telescope)


def _getinfo(num,apred,telescope):
    """
    Do the work of getinfo(), without the lock.  Call getinfo() instead.

    Parameters
    ----------
    num : int
       APOGEE 8-digit exposure number.
    apred : str
       APOGEE reduction version, e.g. 'daily'.
    telescope : str
       Telescope name: 'apo25m' or 'lco25m'.

    Returns
    -------
    expinfo : dict
       Dictionary with information about an exposure.

    """

    observatory = telescope[0:3]
    expinfo = info.expinfo(observatory=observatory,expnum=num)
    # convert to dictionary
    expinfo = dict((key, expinfo[key][0]) for key in expinfo.dtype.names) # all CAPS
    # add some more fields
    expinfo.update({'filename3d':'', 'exists3d':False,'filename2d':'', 'exists2d':False})

    load = apload.ApLoad(apred=apred,telescope=telescope)

    # Does 3D file exist
    filename3d = load.filename('R',num=num).replace('R-','R-b-')
    expinfo['filename3d'] = filename3d
    if os.path.exists(filename3d)==False:
        expinfo['exists3d'] = False
        return expinfo
    else:
        expinfo['exists3d'] = True
    # Does 2D file exist
    mjd = int(load.cmjd(num))
    filename2d = load.filename('2D',num=num,mjd=mjd).replace('2D-','2D-b-')
    expinfo['filename2d'] = filename2d
    if os.path.exists(filename2d)==False:
        expinfo['exists2d'] = False
    else:
        expinfo['exists2d'] = True

    return expinfo


# The QA rules for each exposure type
#------------------------------------
# gang:       'podium_bad' (Podium is wrong), 'notpodium_bad' (anything but
#             Podium is wrong) or None (not checked)
# shutter:    the APOGEE shutter state that is wrong
# calshutter: whether the calibration shutter is checked
# flux:       how bit 4 is measured; the metric divided by NREAD is
#             compared with the threshold (see flux_metric())
QA_RULES = {
    'dark':         {'gang':None,            'shutter':'Open',   'calshutter':False},
    'object':       {'gang':'podium_bad',    'shutter':'Closed', 'calshutter':False},
    'domeflat':     {'gang':'podium_bad',    'shutter':'Closed', 'calshutter':False},
    'quartzflat':   {'gang':'notpodium_bad', 'shutter':'Closed', 'calshutter':True},
    'arclamp':      {'gang':'notpodium_bad', 'shutter':'Closed', 'calshutter':True},
    'fpi':          {'gang':'notpodium_bad', 'shutter':'Closed', 'calshutter':True},
    'internalflat': {'gang':'notpodium_bad', 'shutter':'Closed', 'calshutter':False},
    'skyflat':      {'gang':'podium_bad',    'shutter':'Closed', 'calshutter':False},
}


def _peakflux(sub):
    """ Mean over fibers of the peak of a line feature (smoothed, rebinned)."""
    smsub = medfilt2d(sub,(1,7))  # smooth in spectral axis
    resmsub = dln.rebin(smsub,(2048//8,200),tot=True) # rebin in spatial axis
    peakflux = np.nanmax(resmsub,axis=1)  # peak flux feature in spectral dim.
    return np.nanmean(peakflux)


def flux_metric(exptype,im,head=None):
    """
    Measure the flux used for the bit-4 (wrong flux) check.

    Parameters
    ----------
    exptype : str
       Exposure type (dark, object, domeflat, quartzflat, arclamp, fpi,
         internalflat, skyflat).
    im : numpy array
       Chip-b ap2D flux image (as written: float32, non-finite set to 0).
    head : fits header, optional
       Chip-b ap2D primary header.  Needed for arclamp (lamp type).

    Returns
    -------
    flux : float
       The flux metric (not yet divided by NREAD).
    thresh : float
       The threshold for flux/NREAD.
    toohigh : bool
       True if flux/NREAD above the threshold is bad (darks), False if
         below the threshold is bad.

    """
    exptype = exptype.lower()
    if exptype=='dark':
        return np.median(im[:,900:1100]),100,True
    elif exptype in ['object','skyflat']:
        # There's a bright sky line around X=1117
        thresh = 100 if exptype=='object' else 200  # DLN 08/22/2022, object changed from 200->100
        return _peakflux(im[:,1117-100:1117+100]),thresh,False
    elif exptype in ['domeflat','quartzflat']:
        medim = np.nanmedian(im[:,900:1100],axis=1)
        remedim = dln.rebin(medim,2048//8,tot=True) # rebin in spatial axis
        return np.nanmean(remedim),500,False
    elif exptype=='arclamp':
        if head is None:
            head = {}
        # UNE, bright line at X=1452
        if head.get('LAMPUNE')==True:
            sub,thresh = im[:,1452-100:1452+100],40
        # THARNE, bright line at X=1566
        elif head.get('LAMPTHAR')==True:
            sub,thresh = im[:,1566-100:1566+100],1000
        else:
            sub,thresh = im[:,900:1100],10
        return _peakflux(sub),thresh,False
    elif exptype=='fpi':
        return _peakflux(im[:,900:1100]),70,False
    elif exptype=='internalflat':
        return np.nanmedian(im),300,False
    raise ValueError('exptype '+str(exptype)+' not known')


def qa_check(exptype,expinfo,telescope,im=None,head=None):
    """
    Run the QA checks for one exposure.

    Parameters
    ----------
    exptype : str
       Exposure type whose rules are applied (see QA_RULES).
    expinfo : dict
       Exposure information, from getinfo(): exists3d, nread, gangstate,
         shutter, calshutter.
    telescope : str
       Telescope name: 'apo25m' or 'lco25m'.
    im : numpy array, optional
       Chip-b ap2D flux image.  Without it, the flux (bit 4) is not checked.
    head : fits header, optional
       Chip-b ap2D primary header (used for arclamp).

    Returns
    -------
    mask : int
       Bitmask of "bad" QA values (see bitmask()).  A "good" exposure
         has mask=0.
    fluxnread : float or None
       The flux metric divided by NREAD, if it was measured.

    """
    rules = QA_RULES[exptype.lower()]
    mask = 0
    # 0 - 3D file does not exist 
    if expinfo['exists3d']==False:
        mask |= 2**0
        return mask,None
    # 1 - Less than 3 reads
    if expinfo['nread'] is None or expinfo['nread']<3:
        mask |= 2**1
        return mask,None
    # 2 - Wrong gang state
    #  gang state not working for LCO FPS commissioning
    if rules['gang'] is not None and expinfo['gangstate'] != '' and telescope != 'lco25m':
        if rules['gang']=='podium_bad' and expinfo['gangstate']=='Podium':
            mask |= 2**2
        elif rules['gang']=='notpodium_bad' and expinfo['gangstate']!='Podium':
            mask |= 2**2
    # 3 - Wrong APOGEE shutter state
    if expinfo['shutter'] != '' and telescope != 'lco25m':
        if expinfo['shutter']==rules['shutter']:
            mask |= 2**3
    # cal shutter state, must be open
    if rules['calshutter'] and expinfo['calshutter'] != '':
        if expinfo['calshutter']==False:
            mask |= 2**3
    # 4 - Wrong flux
    fluxnread = None
    if im is not None:
        flux,thresh,toohigh = flux_metric(exptype,im,head)
        fluxnread = flux/expinfo['nread']
        if toohigh and fluxnread>thresh:
            mask |= 2**4
        elif toohigh==False and fluxnread<thresh:
            mask |= 2**4
    return mask,fluxnread


def check_exposure(num,apred,telescope,exptype=None,im=None,head=None,expinfo=None):
    """
    Run the QA checks for one exposure.

    The flux check uses the image given, or else the chip-b ap2D file if
    it exists (as before).

    Parameters
    ----------
    num : int
       APOGEE 8-digit exposure number.
    apred : str
       APOGEE reduction version, e.g. 'daily'.
    telescope : str
       Telescope name: 'apo25m' or 'lco25m'.
    exptype : str, optional
       The rules to apply.  The default is the exposure's own type.
    im : numpy array, optional
       Chip-b ap2D flux image (e.g. in memory at the end of ap3d).
    head : fits header, optional
       Chip-b ap2D primary header, with im.
    expinfo : dict, optional
       Output of getinfo(), if already known.

    Returns
    -------
    out : dict
       num, exptype, mask (None if the type is not known), flux
         (flux metric / NREAD, or None) and okay.

    """
    if expinfo is None:
        expinfo = getinfo(num,apred,telescope)
    if exptype is None:
        exptype = str(expinfo['exptype'])
    out = {'num':num,'exptype':str(expinfo['exptype']),'mask':None,'flux':None,'okay':False}
    if exptype.lower() not in QA_RULES:
        return out
    if im is None and expinfo['exists3d'] and expinfo['exists2d']:
        im = fits.getdata(expinfo['filename2d'],1)
        if exptype.lower()=='arclamp':
            head = fits.getheader(expinfo['filename2d'])
    mask,flux = qa_check(exptype,expinfo,telescope,im=im,head=head)
    out['mask'] = mask
    out['flux'] = flux
    out['okay'] = (mask==0)
    return out


def check_dark(num,apred,telescope):
    """ Perform quality checks on a DARK exposure.  Returns the QA bitmask (see bitmask())."""
    return check_exposure(num,apred,telescope,exptype='dark')['mask']

def check_object(num,apred,telescope):
    """ Perform quality checks on a OBJECT exposure.  Returns the QA bitmask (see bitmask())."""
    return check_exposure(num,apred,telescope,exptype='object')['mask']

def check_domeflat(num,apred,telescope):
    """ Perform quality checks on a DOMEFLAT exposure.  Returns the QA bitmask (see bitmask())."""
    return check_exposure(num,apred,telescope,exptype='domeflat')['mask']

def check_quartzflat(num,apred,telescope):
    """ Perform quality checks on a QUARTZFLAT exposure.  Returns the QA bitmask (see bitmask())."""
    return check_exposure(num,apred,telescope,exptype='quartzflat')['mask']

def check_arclamp(num,apred,telescope):
    """ Perform quality checks on a ARCLAMP exposure.  Returns the QA bitmask (see bitmask())."""
    return check_exposure(num,apred,telescope,exptype='arclamp')['mask']

def check_fpi(num,apred,telescope):
    """ Perform quality checks on a FPI exposure.  Returns the QA bitmask (see bitmask())."""
    return check_exposure(num,apred,telescope,exptype='fpi')['mask']

def check_internalflat(num,apred,telescope):
    """ Perform quality checks on a INTERNALFLAT exposure.  Returns the QA bitmask (see bitmask())."""
    return check_exposure(num,apred,telescope,exptype='internalflat')['mask']

def check_skyflat(num,apred,telescope):
    """ Perform quality checks on a SKYFLAT exposure.  Returns the QA bitmask (see bitmask())."""
    return check_exposure(num,apred,telescope,exptype='skyflat')['mask']


def qa_header_cards(mask,flux):
    """
    The QA FITS header cards for an ap2D header.

    Parameters
    ----------
    mask : int
       QA bitmask (see bitmask()).
    flux : float or None
       The flux metric divided by NREAD, or None if not measured.

    Returns
    -------
    cards : dict
       Keyword -> (value, comment).

    """
    cards = {'QAMASK': (int(mask),'Exposure QA bitmask (plan/check.py), 0=good')}
    if flux is not None and np.isfinite(flux):
        cards['QAFLUX'] = (float(flux),'QA flux metric per read (bit 4)')
    return cards


def qa_from_header(head):
    """
    Read the QA values from an ap2D header.

    Returns
    -------
    mask : int or None
       QAMASK, or None if the header has no QA cards.
    flux : float or None
       QAFLUX, or None.

    """
    if head is None or 'QAMASK' not in head:
        return None,None
    flux = head.get('QAFLUX')
    return int(head['QAMASK']),(float(flux) if flux is not None else None)


def check(nums,apred,telescope,verbose=True,logger=None):
    """
    Perform quality checks on a list of exposures.

    Parameters
    ----------
    nums : list
       List of APOGEE 8-digit exposure numbers.
    apred : str
       APOGEE reduction version, e.g. 'daily'.
    telescope : str
       Telescope name: 'apo25m' or 'lco25m'.
    verbose : bool, optional
       Verbose output to the screen.  Default is True.
    logger : logger, optional
       Logging object.

    Returns
    -------
    out : numpy structured array
       num, exptype, mask and okay for each exposure.  A "good" exposure
        has mask=0 (see bitmask() for what the bits mean).

    Usage
    -----
    
    out = check([40300010,40300011,40300012],'daily','apo25m')

    """

    # Convert to list
    if hasattr(nums,'__iter__')==False or type(nums)==str:
        nums = [nums]
    if hasattr(nums,'__iter__')==True and type(nums) != str:
        nums = list(nums)
    nexp = len(nums)

    if logger is None:
        logger = dln.basiclogger()

    dt = np.dtype([('num',int),('exptype',(str,50)),('mask',int),('okay',bool)])
    out = np.zeros(nexp,dtype=dt)
    out['mask'] = -1
    out['okay'] = False
    if verbose:
        logger.info('NUM           EXPTYPE      MASK   OKAY')
    for i in range(nexp):
        num = nums[i]
        expinfo = getinfo(num,apred,telescope) 
        out['num'][i] = num
        out['exptype'][i] = expinfo['exptype']
        # Exposure types
        mask = check_exposure(num,apred,telescope,expinfo=expinfo)['mask']
        if mask is None:
            logger.info('exptype: '+str(expinfo['exptype'])+' not known')
        if mask is not None:
            out['mask'][i] = mask
            if mask == 0:
                out['okay'][i] = True
        else:
            out['mask'][i] = 1
            out['okay'][i] = False
        if verbose:
            if mask is not None:
                bits,bset = bitmask(mask)
                sbset = ', '.join(bset)
                lensbset = len(sbset)
            else:
                sbset = ''
                lensbset = 0
            fmt = '%8d  %13s  %5d  %6s  %-'+str(lensbset+2)+'s'
            logger.info(fmt % (out['num'][i],out['exptype'][i],out['mask'][i],out['okay'][i],sbset))
            
    return out
