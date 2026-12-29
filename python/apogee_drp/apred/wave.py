# encoding: utf-8
#
# @Author: Jon Holtzman, some routines based off of IDL routines of David Nidever
# @Date: October 2018
# @Filename: wave.py
# @License: BSD 3-Clause
# @Copyright: Jon Holtzman

# routines for APOGEE wavelength calibration

from __future__ import division
from __future__ import print_function
from __future__ import absolute_import
from __future__ import unicode_literals

import copy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import matplotlib
import os
import glob
import pdb
from functools import wraps
from astropy.io import ascii, fits
from scipy import signal, interpolate
from scipy.optimize import curve_fit, least_squares
from scipy.special import erf, erfc
from scipy.signal import medfilt, convolve
from scipy.signal.windows import boxcar
from ..database import apogeedb
from ..utils import apload, yanny, plan, info
from ..plan import check
from holtztools import plots, html
from astropy.table import Table
#from pyvista import tv
# pyvista.tv is only used by compare() but not used by anything
#from RobustPolyfit import robust_polyfit 
from dlnpyutils import utils as dln,robust,ladfit
import time
import traceback
import contextlib
try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None

chips = ['a','b','c']
colors = ['r','g','b','c','m','y']
xlim = [[16400,17000],[15900,16500],[15100,15800]]

DEBUG = False


def _single_thread_blas(func):
    """ Run func with BLAS/LAPACK limited to one thread.

    The wavecal row fits are many small least-squares problems.  On a
    many-core node a multithreaded BLAS makes their SVDs slower, not faster
    (58770 apo25m dailywave: 17.8 min with the node's MKL threads, 7.6 min
    with one).  Forked row-fit workers inherit the limit.
    """
    @wraps(func)
    def wrapper(*args,**kwargs):
        if threadpool_limits is None:
            limit = contextlib.nullcontext()
        else:
            limit = threadpool_limits(limits=1,user_api='blas')
        with limit:
            return func(*args,**kwargs)
    return wrapper

def getarcpairs(frameinfo,linestr):
    """
    Simple routine to keep only arclamp exposure pairs.

    Parameters
    ----------
    frameinfo : table
       Table of arclamp exposures.
    linestr : table
       Table of all lines in the arclamp exposures

    Returns
    -------
    frameinfo : table
       Table of arclamp exposures, but with unused exposures removed.
    linestr : table
       Table of all lines for the arclamp exposures in frameinfo.

    Example
    -------

    frameinfo,linestr = getarcpairs(frameinfo,linestr)

    """
    
    # We need two exposures per group
    # They need to be consecutive in exposure number, at the
    # same dither position and one UNE and one THARNE.
    
    framegroupindex = dln.create_index(frameinfo['group'])
    badgroup, = np.where(framegroupindex['num'] !=2 )
    nbadgroup = len(badgroup)
    if nbadgroup>0:
        print(str(nbadgroup)+' groups do not have two exposure.  Fixing them.')
    toremframe = np.array([],int)
    toremlinestr = np.array([],int)
    for k in range(nbadgroup):
        ik = badgroup[k]
        frind = framegroupindex['index'][framegroupindex['lo'][ik]:framegroupindex['hi'][ik]+1]
        # Only one exposure for this group, remove it
        if len(frind)==1:
            frind = frind[0]  # should be one exposures
        # More than 2 exposures
        else:
            print('More than 2 exposures for this group.  This should never happen!')
            continue
        toremframe = np.append(toremframe,frind)
        # Get lines to remove
        lind, = np.where(linestr['frameid']==frameinfo['num'][frind])
        if len(lind)>0:
            toremlinestr = np.append(toremlinestr,lind)

    # Removing exposures and lines
    if len(toremframe)>0:
        print('Removing '+str(len(toremframe))+' exposures: '+','.join(np.char.array(frameinfo['num'][toremframe]).astype(str)))
        frameinfo = np.delete(frameinfo,toremframe)
    if len(toremlinestr)>0:
        print('Removing '+str(len(toremlinestr))+' linestr from these exposures')
        linestr = np.delete(linestr,toremlinestr)

    if len(frameinfo) == 0:
        return frameinfo, linestr[:0]
        
    # Groups must start with 0 and have no gaps,
    # reassign group names
    oldgroup = np.unique(frameinfo['group'])
    newgroup = np.arange(len(oldgroup))
    old2newgroup = np.zeros(np.max(oldgroup)+1,int)
    old2newgroup[oldgroup] = newgroup
    frameinfo['group'] = old2newgroup[frameinfo['group']]
    linestr['group'] = old2newgroup[linestr['group']]

    return frameinfo,linestr


def dailywave(mjd,observatory='apo',apred='daily',npoly=4,init=False,clobber=False,
              verbose=False,dependencies=False,nproc=1):
    """
    Function to run daily that generates a wavelength solution using a week's worth of
    arclamp data simultaneously fit with "apmultiwavecal".

    Parameters
    ----------
    mjd : int
       The MJD number for the night to make the daily wavelength solution.
    observatory : str, optional
       The observatory name 'apo' or 'lco'.  Default is 'apo'.
    apred : str, optional
       The APOGEE reduction version.  Default is 'daily'.
    npoly : int, optional
       Polynomial fit order.  Default is 4.
    init : boolean, optional
       Use initial quadratic guess.  Default is False.
    clobber : boolean, optional
       Overwrite any existing files.
    verbose : boolean, optional
       Verbose output to the screen.
    dependencies : boolean, optional
       Find and save missing single-exposure line measurements.  The default
       is False, which requires them to exist before fitting the daily
       solution.
    nproc : int, optional
       Number of processes for the row fits.  Default is 1 (serial).

    Returns
    -------
    The Wavelength solution is written to the file apWave-[abc]-MJD.fits

    Example
    -------

    dailywave(59626,'apo','daily')

    """

    t0 = time.time()

    print('Getting daily wavelength solution for MJD='+str(mjd))
    
    reduxdir = os.environ['APOGEE_REDUX']+'/'+apred+'/'
    datadir = {'apo':os.environ['APOGEE_DATA_N'],'lco':os.environ['APOGEE_DATA_S']}[observatory]
    instrument = {'apo':'apogee-n','lco':'apogee-s'}[observatory]
    telescope = observatory+'25m'
    load = apload.ApLoad(apred=apred,telescope=telescope)
    
    # Step 1: Find the arclamp frames for the last week
    #--------------------------------------------------
    print(' ')
    print('Step 1: Find the arclamp frames to use')
    print('--------------------------------------')

    # Get nights in range MJD+/-7 days
    mjdlist = os.listdir(datadir)
    mjds = [m for m in mjdlist if m.isdigit() and int(m) >= (int(mjd)-10) and int(m)<=(int(mjd)+10)]
    # Trim it down to 7 days
    mjds = np.array(mjds).astype(int)
    diff = np.abs(mjds-mjd)
    si = np.argsort(diff)
    mjds = mjds[si[0:7]]
    mjds = list(mjds[np.argsort(mjds)])
    print('Using MJDs ('+str(len(mjds))+'): '+','.join(np.char.array(mjds).astype(str)))
    expinfo = None
    # Get exposure information
    for i,m in enumerate(mjds):
        expinfo1 = info.expinfo(observatory=observatory,mjd5=m,fieldinfo=False)
        nexp = len(expinfo1)
        if nexp>0:
            if expinfo is None:
                expinfo = expinfo1
            else:
                expinfo = np.hstack((expinfo,expinfo1))
    if len(expinfo)==0:
        print('No exposures for these nights')
        return
    # Sort them
    si = np.argsort(expinfo['num'])
    expinfo = expinfo[si]

    # Get arclamp exposures
    arc, = np.where((expinfo['exptype']=='ARCLAMP') & ((expinfo['arctype']=='UNE') | (expinfo['arctype']=='THAR')))
    narc = len(arc)
    if narc==0:
        print('No arclamp exposures for these nights')
        return
    arcframes = expinfo['num'][arc]
    print(str(len(arcframes))+' arclamp exposures for these nights')

    # Step 2: Fit wavelength solutions simultaneously
    #------------------------------------------------
    print(' ')
    print('Step 2: Fit wavelength solutions simultaneously')
    print('------------------------------------------------')
    # This is what apmultiwavecal does
    if verbose:
        print('Solving wavelength solutions simultaneously using all arclamp exposures')
    wfile = reduxdir+'cal/'+instrument+'/wave/'+load.prefix+'Wave-%s.fits' % str(mjd)
    if os.path.exists(wfile.replace(load.prefix+'Wave-',load.prefix+'Wave-b-'))==False or clobber:
        # The previously measured lines in the apLines files will be reused if they exist
        pars,arclinestr,frameinfo = wavecal(arcframes,rows=np.arange(300),name=str(mjd),init=init,
                                            npoly=npoly,inst=instrument,verbose=verbose,vers=apred,
                                            dependencies=dependencies,nproc=nproc)
        # npoly=4 gives lower RMS values
        # Check that it's there
        if os.path.exists(wfile.replace(load.prefix+'Wave-',load.prefix+'Wave-b-')) is False:
            raise Exception(wfile+' not found')
    else:
        print(wfile+' wavelength calibration file already exists')


# Header cards of the arc kept in its apLines file (wavecal reads them when
#  the arc's extraction is not on disk, as for a builder's private extraction)
LINES_HEADER_CARDS = ('LAMPUNE', 'LAMPTHAR', 'DITHPIX', 'EXPTYPE', 'MJD-OBS', 'DATE-OBS', 'NREAD')


def write_lines(linesfile, linestr, header=None):
    """Write an apLines file: the measured lines in HDU 1 and, in HDU 0,
    the arc's LINES_HEADER_CARDS (from ``header``)."""
    h0 = fits.Header()
    if header is not None:
        for k in LINES_HEADER_CARDS:
            if k in header:
                h0[k] = header[k]
    fits.HDUList([fits.PrimaryHDU(header=h0),
                  fits.BinTableHDU(Table(linestr).as_array())]).writeto(linesfile, overwrite=True)


def lines_header_frame(linesfile):
    """A stand-in frame (as ``ApLoad.ap1D`` gives, chip a only) holding the
    apLines file's header cards, or 0 if the file does not have them."""
    h0 = fits.getheader(linesfile, 0)
    if 'DITHPIX' not in h0 or ('LAMPUNE' not in h0 and 'LAMPTHAR' not in h0):
        return 0
    return {'a': fits.HDUList([fits.PrimaryHDU(header=h0)])}


@_single_thread_blas
def wavecal(nums=[2420038],name=None,vers='daily',inst='apogee-n',rows=[150],npoly=4,reject=3,
            plot=False,hard=True,verbose=False,clobber=False,init=False,nofit=False,test=False,
            nosave=False,dependencies=False,nproc=1,rowplots=False,spectra=None,
            twod=None):
    """ 
    APOGEE wavelength calibration

    Solves for wavelength calibration given input frameid(s) allowing for a single polynomial
    wavelength solution with offsets for each chip and each group of wavecals

    Parameters
    ----------
    nums : list of ints
        List of input frame ids
    name : int
       Name for output ID (default = first frame from list of nums).
    vers : str
       apred version (defaut='daily').
    inst : str
       Instrument (default='apogee-n').
    rows : list of ints
       List of rows to get solutions at.  Default is [150].
    npoly : int, optional
       Order of polynomial fit (default=4).
    reject : float, optional
       Factor for line rejection.  Default is 3.
    plot verbose (bool)  plot fits (default=False)
    verbose : boolean, optional
       Plot fits (default=False)
    clobber : boolean, optional
       Forces remeasuring lines. 
    init : boolean, optional
       If true, use simple quadratic estimate for first guess (default=False)
    nofit : boolean, optional
       Only find lines, skip fit (default=False)
    test : boolean, optional
       If True, use polynomial from first set, only let centers shift for all other sets
    nosave : boolean, optional
       Do not save the results to a file, only return them.  Useful when doing multi-frame fits
         and using wavecal() on the first group to get an initial guess.  Default is False.
    dependencies : boolean, optional
       For a combined solution, find and save missing single-exposure line
       measurements.  Default is False.  This does not affect a normal
       single solution, which always measures its own lines when necessary.
    nproc : int, optional
       Number of processes for fitting the rows with more than one group
       (these do not depend on each other).  Default is 1 (serial).
       BLAS is limited to one thread during wavecal.
    rowplots : boolean, optional
       Save a residual plot (wave_resid_<num>_fiber<row>.png, in the current
       directory) for each row with more than one group.  Default is False;
       they are also saved when plot and hard are both set.
    spectra : dict, optional
       Exposure number -> its a, b, c spectrum files (a builder's ap1X
       files).  Exposures not in it are read from their ap1X, else their
       ap1D (nights reduced before the ap1X existed).
    twod : dict, optional
       Exposure number -> its chip-b ap2D file for the arc check (a
       builder's work directory).  Default: the exposures directory's.

    Returns
    -------
    pars : numpy array
       Array of best-fit parameter values.
    linestr : table
       Final table of lines used.
    frameinfo : table
       Information about the frames used.

    Example
    -------

    pars,linestr,frameinfo = wavecal([2420038])

    """

    start = time.time()

    telescope = {'apogee-n':'apo25m','apogee-s':'lco25m'}[inst]
    load = apload.ApLoad(apred=vers,instrument=inst,telescope=telescope)

    nums = np.array(nums)
    if name is None : name = nums[0]
    if test : name = int(name/10000)*10000+9999

    # A normal single solution can contain a UNe/ThAr exposure pair, so the
    # number of input frames alone does not identify a combined solution.  A
    # daily/multi solution has an output name (typically an MJD) that is not
    # one of its input exposure IDs.
    try:
        combined_solution = int(name) not in nums.astype(int)
    except (TypeError, ValueError):
        combined_solution = str(name) not in np.asarray(nums).astype(str)
    
    mjd = (nums[0]-nums[0]%10000)/10000 + 55562
    # Initial guess for wavelengths, used to find lines
    coef0 = {}
    x = np.arange(2048)
    if inst == 'apogee-n' :
        # Post 2025 instrument servicing, new dither mechanism installed,
        #  lines shifted by 21.5 pixels to the right (~6.8A)
        if mjd>60925:
            coef0['a'] = np.flip([ 16954.2135, -0.212595995, -1.11194045e-05])
            coef0['b'] = np.flip([ 16434.9602, -0.261225750, -1.03236691e-05])
            coef0['c'] = np.flip([ 15809.7079, -0.306576063, -9.52410390e-06])
            pars0 = [ 1.20850165e-10, -1.03228960e-05, -2.82447118e-01,  1.61566129e+04,
                      -1.43905053e+02,  8.01213589e-33,  1.54448763e+02]
            #coef0['a'] = np.flip([ 16954.0566, -0.212438210, -1.12082642e-05])
            #coef0['b'] = np.flip([ 16434.8054, -0.261226456, -1.03481564e-05])
            #coef0['c'] = np.flip([ 15809.3525, -0.306507553, -9.58355060e-06])
            #coef0['a'] = np.flip([ 16955.7084, -0.215688125, -9.90968892e-06])
            #coef0['a'] = np.flip([ 16955.75703, -0.2128979266, -1.117692409e-05])
            #coef0['b'] = np.flip([ 16434.50508, -0.2613874376, -1.035568130e-05])
            #coef0['c'] = np.flip([ 15809.99238, -0.3065520823, -9.610030247e-06])
            #pars0 = [1.21731882e-10,-1.03255143e-05,-2.82490455e-01,1.61565904e+04,
            #         -1.43743785e+02,9.94999990e-08,1.54573628e+02]
        
        # Post 2021 instrument servicing, lines shifted by 22.5 pixels to the right (~3.167A to the blue)
        elif mjd>59440:
            # -6.8A shift
            coef0['a'] = np.flip([ 16949.379512, -0.2131436935, -1.1102160154e-05])
            coef0['b'] = np.flip([ 16428.954947, -0.2617184583, -1.0314603715e-05])
            coef0['c'] = np.flip([ 15802.760549, -0.3069534319, -9.5256464166e-06])
            pars0 = [1.19112154e-10,-1.03229705e-05,-2.82422124e-01,16150.139648,
                     -1.44043125e+02,0.00000000e+00,1.54456264e+02]
        else:
            coef0['a'] = np.flip([ 16955.45703, -0.2128979266, -1.117692409e-05])
            coef0['b'] = np.flip([ 16434.20508, -0.2613874376, -1.035568130e-05])
            coef0['c'] = np.flip([ 15809.69238, -0.3065520823, -9.610030247e-06])
            pars0 = [1.19112154e-10,-1.03229705e-05,-2.82422124e-01,1.61568801e+04,
                     -1.44043125e+02,0.00000000e+00,1.54456264e+02]
    else :
        coef0['a'] = np.flip([  16957.7252,  -2.14859462e-01,  -1.09959211e-05])
        coef0['b'] = np.flip([  16432.4720,  -2.63317139e-01,  -1.03074667e-05])
        coef0['c'] = np.flip([  15802.3346,  -3.08933509e-01,  -9.45618858e-06])
        pars0 = [ 1.19138048e-10,-1.03101159e-05,-2.84129914e-01,1.61531282e+04,
                 -1.49566344e+02,-9.99666738e-11, 1.58164526e+02]

    # Find lines
    print('Finding lines with initial wavelength guess: ',coef0)
    waves = {}
    pixels = np.arange(2048)
    for chip in chips : waves[chip] = np.tile(np.polyval(coef0[chip],pixels),(300,1))
    maxgroup = 1
    frames = []
    framesgroup = []
    framesdithpix = []
    fcnt = 0     # count for "good" exposures
    nexpforthisgroup = 0
    linestr = None
    # table of information on "good" exposures
    fdt = [('num',int),('okay',bool),('nlines',int),('lamptype',str,20),('group',int),('dithpix',float)]
    frameinfo = np.zeros(len(nums),dtype=np.dtype(fdt))
    frameinfo['group'] = -1
    for inum,num in enumerate(nums) :
        print(str(inum+1)+'/'+str(len(nums))+' '+str(num))
        out = load.filename('Wave',num=num)
        linesfile = out.replace('Wave','Lines')
        if (combined_solution and not dependencies and
                not os.path.exists(linesfile)):
            if verbose:
                print('Skipping exposure with missing Lines file: '+linesfile)
            continue
        # The unfluxed extraction: the given files, else the ap1X, else the ap1D
        from .cal.extraction import uncalibrated_frame
        frame = uncalibrated_frame(load,num,None if spectra is None else spectra.get(int(num)))
        if frame==0 and os.path.exists(linesfile) and not clobber:
            # A builder's private extraction is gone, but its apLines file
            #  keeps the header cards needed here (lamp type, dither)
            frame = lines_header_frame(linesfile)
        if frame==0:
            print(load.filename('1D',num=num)+' NOT FOUND')
            continue
        # We have a decent frame to use
        if frame is not None and frame != 0:
            # Get correct arclines list
            if frame['a'][0].header['LAMPUNE']:
                lampfile = 'UNe.vac.apogee'
                lamptype = 'UNE'
            elif frame['a'][0].header['LAMPTHAR']:
                lampfile = 'tharne.lines.vac.apogee'
                lamptype = 'THARNE'
            else:
                raise ValueError('This is NOT a UNE or THARNE exposure')
            arclines = ascii.read(os.environ['APOGEE_DRP_DIR']+'/data/arclines/'+lampfile)
            # Find lines or use previously found lines
            linesfile = out.replace('Wave','Lines')
            if os.path.exists(linesfile) and not clobber :
                print('Reading existing Lines data',num)
                flinestr = fits.open(linesfile)[1].data
            else:
                # Check that the data is okay
                #  (the QAMASK ap3d stored in the ap2D header; the check is
                #   run only for an ap2D without one)
                if twod is not None and int(num) in twod:
                    # The builder's own ap2D (work directory)
                    with fits.open(twod[int(num)]) as hdus:
                        mask,_ = check.qa_from_header(hdus[0].header)
                        if mask is None:
                            mask = check.check_exposure(num,vers,telescope,exptype='arclamp',
                                                        im=hdus[1].data,head=hdus[0].header)['mask']
                else:
                    twodfile = load.filename('2D',num=int(num),chip='b')
                    mask = None
                    if os.path.exists(twodfile):
                        mask,_ = check.qa_from_header(fits.getheader(twodfile))
                    if mask is None:
                        mask = check.check_arclamp(num,vers,telescope)
                if mask != 0:
                    print(num,' has problems')
                    continue
                print('Finding lines: {:08d}'.format(num))
                try:
                    flinestr = findlines(frame,rows,waves,arclines,verbose=verbose,estsig=1,plot=plot)
                    write_lines(linesfile,flinestr,frame['a'][0].header)
                except KeyboardInterrupt: 
                    raise
                except:
                    traceback.print_exc()
                    flinestr = []
                
            # Add information for this exposure to the frameinfo table
            frameinfo['num'][fcnt] = num
            frameinfo['okay'][fcnt] = True                
            frameinfo['nlines'][fcnt] = len(flinestr)
            frameinfo['lamptype'][fcnt] = lamptype
            frameinfo['dithpix'][fcnt] = frame['a'][0].header['DITHPIX']
            
            # GROUPS: Frames must be consecutive and at the same dither position to be considered a group
            #  and have one UNE and one THARNE exposure
            #  only 2 exposure per pair (even if they are consecutive)
            # group number must start at 0 for func_multi_poly indexing            
            if inum > 0 and fcnt > 0:
                # Increment group number
                if ((abs(num-frameinfo['num'][fcnt-1]) > 1) or                              # must be consecutive
                    (abs(frameinfo['dithpix'][fcnt]-frameinfo['dithpix'][fcnt-1])>0.1) or   # must be at same dither position
                    (lamptype == frameinfo['lamptype'][fcnt-1]) or                          # must be different lamp types
                    (nexpforthisgroup==2)):                                                 # only 2 exposure per group
                    maxgroup += 1           # increment group
                    nexpforthisgroup = 1    # reset number of exposures for this group
                else:
                    nexpforthisgroup += 1   # increment counter for this group
            else:
                nexpforthisgroup += 1  # increment counter for this group
                
            # Add information to the linelist
            if len(flinestr)==0:
                print('no lines. skipping',num)
                continue
            flinestr = Table(flinestr)  # convert temporarily to astropy Table to easily add a column
            flinestr['group'] = -1
            flinestr['lamptype'] = '      '  # initalize with enough spaces for UNE and THARNE
            flinestr['lamptype'] = lamptype
            flinestr['bad'] = -1
            flinestr = np.array(flinestr)
            flinestr['group'] = maxgroup-1
            # Prune lines that are WAY off
            fibchid = flinestr['row']+flinestr['chip']*1000
            fchindex = dln.create_index(fibchid)
            gdind = np.array([],int)
            for i,fibch in enumerate(fchindex['value']):
                ind1 = fchindex['index'][fchindex['lo'][i]:fchindex['hi'][i]+1]
                flinestr1 = flinestr[ind1]
                gdlines, = np.where((flinestr1['failed']==0) & (flinestr1['pixelerr']<1))
                if len(gdlines)>0:
                    coef1,absdev = ladfit.ladfit(flinestr1['pixel'][gdlines],flinestr1['dpixel'][gdlines])
                    yfit = np.poly1d(np.flip(coef1))(flinestr1['pixel'])
                    res1 = flinestr1['dpixel']-yfit
                    sig1 = dln.mad(res1[gdlines])
                    thresh = np.maximum(5*sig1,0.5)
                    gd1, = np.where((np.abs(res1) < thresh) & (flinestr1['failed']==0))
                    if len(gd1)>0:
                        gdind = np.append(gdind,ind1[gd1])
                else:
                    # all lines failed
                    gdind = np.array([],int)                    
            if len(gdind)<len(flinestr):
                print('Setting BAD=1 for ',len(flinestr)-len(gdind),' of ',len(flinestr),' outlier lines')
                flinestr['bad'] = 1         # all bad to start
                flinestr['bad'][gdind] = 0  # good lines
            frameinfo['group'][fcnt] = maxgroup-1
            # Add to the full linelist
            if linestr is None: linestr = flinestr
            else: linestr = np.append(linestr,flinestr)
            print(' Frame: {:08d}  Nlines: {:d}  Group: {:d}'.format(num,len(flinestr),maxgroup-1))
            fcnt += 1   # increment good frame counter
        else:
            print('Error reading frame: ', num)

    if nofit: return

    if linestr is None or len(linestr)==0:
        print('No good lines found')
        return
    
    # Trim out extra rows in frameinfo because of "bad" exposures
    bdframe, = np.where(frameinfo['okay']==False)
    if len(bdframe)==len(frameinfo):
        print('All frames are bad')
        return
    if len(bdframe)>0:
        print(str(len(bdframe))+' frames were bad')
        gdframe, = np.where(frameinfo['okay']==True)        
        frameinfo = frameinfo[gdframe]

    # Combined solutions require complete UNe/ThAr pairs. Missing members are
    # allowed; remove the incomplete group and continue with the other pairs.
    if combined_solution or len(np.unique(frameinfo['group'])) > 1:
        frameinfo,linestr = getarcpairs(frameinfo,linestr)
        if len(frameinfo) == 0:
            raise ValueError(
                'No complete UNe/ThAr exposure pairs remain for the '
                'combined wavelength solution'
            )
        maxgroup = len(np.unique(frameinfo['group']))
    
    # Do the wavecal fit
    # initial parameter guess for first row, subsequent rows will use guess from previous row
    npars = npoly+3*maxgroup
    pars = np.zeros(npars)

    # Initial quadratic relation from chip b and initial chip offsets or better guess if we have it
    if init :pars[npoly-3:npoly] = coef0['b']
    else : 
        pars[npoly-4:npoly] = pars0[0:4]
        for igroup in range(maxgroup): pars[npoly+igroup*3:npoly+(igroup+1)*3] = pars0[4:7]
    initpars=copy.copy(pars)
 
    # Set up output arrays for all 300 fibers
    allpars = np.zeros([npars,300])
    chipa = np.zeros([300,maxgroup])
    chipb = np.zeros([300,maxgroup])
    chipc = np.zeros([300,maxgroup])
    rms = np.zeros([300,maxgroup])
    sig = np.zeros([300,maxgroup])
    if plot : 
        fig,ax = plots.multi(1,3,hspace=0.001,wspace=0.001)
        fig2,ax2 = plots.multi(1,3,hspace=0.001,wspace=0.001)

    # Get improved initial guesses and prune out bad lines
    print(' ')
    print('Getting improved initial estimates and pruning out bad lines using all fibers')
    # Check each set of frameid-chip lines
    # only check the GOOD lines
    gdlines, = np.where(linestr['bad']==0)
    linestr_all = linestr.copy()
    linestr = linestr[gdlines]
    # index
    fchid = linestr['frameid']+linestr['chip']*100000000
    fchindex = dln.create_index(fchid)
    nbad = 0
    for i,fibch in enumerate(fchindex['value']):
        ind = fchindex['index'][fchindex['lo'][i]:fchindex['hi'][i]+1]
        linestr1 = linestr[ind]
        x = np.float64(linestr1['pixel'])
        y = np.float64(linestr1['wave'])
        # Robust polynomial fit
        rob_coefs1 = robust.polyfit(x,y,3)
        rob_preds1 = np.poly1d(rob_coefs1)(x)
        # outlier rejection
        res1 = linestr1['wave']-rob_preds1
        sig1 = dln.mad(res1)
        gd1, = np.where(np.abs(res1) < 3*sig1)
        # refit
        rob_coefs2 = robust.polyfit(x[gd1],y[gd1],3)
        rob_preds2 = np.poly1d(rob_coefs2)(x)
        res2 = linestr1['wave']-rob_preds2
        # Remove fiber-specific offsets
        #  only for the good lines
        res3 = res2.copy()
        fibid = linestr1['row']
        fibindex = dln.create_index(fibid)
        fibmed = np.zeros(len(fibindex['value']),float)
        fibsig = np.zeros(len(fibindex['value']),float)
        allsig = res3.copy()*0
        for j in range(len(fibindex['value'])):
            ind1 = fibindex['index'][fibindex['lo'][j]:fibindex['hi'][j]+1]
            if len(ind1)>0:
                res3[ind1] -= np.median(res2[ind1])
                fibmed[j] = np.median(res2[ind1])
                fibsig[j] = dln.mad(res3[ind1])
                allsig[ind1] = fibsig[j]
        # Deal with outlier fibers
        medfibmed = np.median(fibmed)
        sigfibmed = dln.mad(fibmed)
        bdfib, = np.where(np.abs(fibmed-np.median(fibmed)) > 3.5*dln.mad(fibmed))
        for j in range(len(bdfib)):
            bdfib1 = bdfib[j]
            ind1 = fibindex['index'][fibindex['lo'][bdfib1]:fibindex['hi'][bdfib1]+1]
            # Robust fibmed and fibsig values of neighboring fibers
            med1 = np.median(fibmed[max(0,bdfib1-5):min(bdfib1+5,len(fibmed))])
            sig1 = np.median(fibsig[max(0,bdfib1-5):min(bdfib1+5,len(fibsig))])            
            res3[ind1] = res2[ind1] - med1  # fix the residuals
            fibmed[bdfib1] = med1
            fibsig[bdfib1] = sig1
            allsig[ind1] = sig1
        # One final fit to the residuals
        sig2 = dln.mad(res3)
        gd2, = np.where(np.abs(res3)<3*sig2)
        res_coefs = robust.polyfit(x[gd2],res3[gd2],3)
        res4 = res3 - np.poly1d(res_coefs)(x)
        # Final selection of good points
        sig3 = dln.mad(res4)
        bd3, = np.where((np.abs(res4)>4*allsig) | (linestr1['pixel']<0) | (linestr1['pixel']>2047))
        nbad += len(bd3)
        print('chip-frameid: %d  %d  %d  %5.4f' % (fibch,len(ind),len(bd3),sig3))
        if len(bd3)>0:
            linestr1['bad'][bd3] = 2
        linestr[ind] = linestr1
        
    # Stuff back in to the full list
    linestr_all[gdlines] = linestr
    linestr = linestr_all
    del linestr_all
        
    # Outlier lines
    print(str(nbad)+' of '+str(len(linestr))+' lines marked as BAD=2')

    # Now do a global fit to all chips and chipgaps
    gdlines, = np.where(linestr['bad']==0)
    x = np.zeros([3,len(gdlines)])
    x[0,:] = linestr['pixel'][gdlines]
    x[1,:] = linestr['chip'][gdlines]
    y = linestr['wave'][gdlines]
    bounds = ( np.zeros(len(pars0))-np.inf, np.zeros(len(pars0))+np.inf)
    bounds[0][-2] = -1e-7
    bounds[1][-2] = 1e-7
    model = _MultiPolyModel(x,len(pars0))
    popt,pcov = curve_fit(model.func,x,y,p0=pars0,bounds=bounds,jac=model.jac)
    #pars0 = popt
    yfit = func_multi_poly(x,*popt)
    offset = np.array([popt[-3], 0.0, popt[-1]])
    xglobal = x[0,:] - 1023.5 + (x[1,:]-2)*2048 + offset[np.round(x[1,:]).astype(int)-1]

    # Add some columns to the table
    linestr = Table(linestr)   # convert temporarily to astropy Table to easily add a column
    linestr['used'] = 0
    linestr['res'] = 999999.
    linestr['xglobal'] = 999999.
    linestr = np.array(linestr)

    # Initial guess for a single group.  Rows with several groups start from
    # a fit to the first group alone, which starts from this guess (the same
    # guess a separate wavecal() call on the first group's exposures uses).
    initpars1 = np.zeros(npoly+3)
    if init : initpars1[npoly-3:npoly] = coef0['b']
    else :
        initpars1[npoly-4:npoly] = pars0[0:4]
        initpars1[npoly:npoly+3] = pars0[4:7]

    # Rows with more than one group do not depend on the other rows, so they
    # can be fit in parallel.  Rows with one group start from the previous
    # row's solution and are always fit below, in order.
    rowfits = {}
    if nproc > 1 and len(rows) > 1:
        rowfits = _fit_rows_parallel(linestr,rows,frameinfo,npoly,reject,test,
                                     verbose,initpars1,nproc)

    # Loop over requested rows
    print(' ')
    print('Looping over '+str(len(rows))+' rows')
    for irow,row in enumerate(rows) :
        print('--- Row',str(irow+1)+'/'+str(len(rows)),'row='+str(row),'---')
        if row in rowfits:
            rowfit = rowfits.pop(row)
        else:
            rowfit = _fit_row(linestr,row,frameinfo,npoly,reject,test,verbose,
                              initpars,initpars1)
        # if we don't have any groups, skip this row
        if rowfit is None: continue
        thisrow = rowfit['thisrow']
        x = rowfit['x']
        y = rowfit['y']
        groups = rowfit['groups']
        ngroup = rowfit['ngroup']
        pars = rowfit['pars']
        popt = rowfit['popt']
        res = rowfit['res']
        gd = rowfit['gd']
        xglobal = rowfit['xglobal']
        linestr['used'][thisrow] = 0    # initialize to not used

        if ngroup>1 and hard and (rowplots or plot):
            figfile = 'wave_resid_'+str(nums[0])+'_fiber'+str(row)+'.png'
            matplotlib.use('Agg')
            fig,ax = plt.subplots()
            figsize = 10.0
            fig.set_figheight(figsize*0.8)
            fig.set_figwidth(figsize)
            if ngroup==1:
                plt.scatter(xglobal[gd],res[gd],s=1)
            else:
                plt.scatter(xglobal[gd],res[gd],c=x[2,gd],s=1)
                plt.colorbar(label='Group ID')
            yr = dln.minmax(res[gd])
            yr = [yr[0]-0.1*dln.valrange(yr),yr[1]+0.1*dln.valrange(yr)]
            xr = dln.minmax(xglobal[gd])
            xr = [xr[0]-0.1*dln.valrange(xr),xr[1]+0.1*dln.valrange(xr)]
            plt.ylim(yr)
            plt.xlim(xr)
            plt.xlabel('Xglobal (pix)')
            plt.ylabel('Residuals (A)')
            plt.title('Wavelength residuals - Fiber='+str(row))
            ax.annotate('RMS = %.4f' % res[gd].std(), xy=(xr[0]+dln.valrange(xr)*0.05, yr[1]-dln.valrange(yr)*0.05),ha='left')
            plt.savefig(figfile,bbox_inches='tight')
            plt.close(fig)
            print('Saving figure to ',figfile)

        # Plot individual line residuals if requested (final iteration)
        if plot :
            for ichip in range(3) :
                gdplt = np.where(x[1,gd] == ichip+1)[0]
                z=np.zeros(len(y))+row
                zr=[0,300]
                plots.plotc(ax[ichip],x[0,gd[gdplt]],res[gd[gdplt]],z[gd[gdplt]],zr=zr,
                            xt='Pixel',yt='obs-fit wavelength',size=10)
                plt.show()
            if not hard :
                import pdb; pdb.set_trace()

        # Final fit values
        print('Final values:')
        print('res: ',np.median(res),res[gd].std())
        print('pars: ',pars)

        # Save quality information
        if len(gd)>0:
            linestr['used'][thisrow[gd]] = 1
        linestr['res'][thisrow] = res
        linestr['xglobal'][thisrow] = xglobal
        
        allrms = res[gd].std()
        # Throw out bad solutions
        #if allrms > 0.1: popt = pars*0.
        if allrms < 0.1: initpars = copy.copy(pars)
        if verbose: print(row,pars)
        allpars[0:npoly,row] = popt[0:npoly]
        ref = allpars[npoly+1,row]
        # Save final fits in allpars. For chip locations, transform to chip offsets
        for jgroup in range(ngroup) :
            igroup=groups[jgroup]
            for ichip in range(3): allpars[npoly+igroup*3+ichip,row] = popt[npoly+jgroup*3+ichip]
            # x[2] holds the consecutive group id (jgroup) of this row, not igroup
            j = np.where(x[2,gd] == jgroup)[0]
            rms[row,igroup] = res[gd[j]].std()
            sig[row,igroup] = np.median(np.abs(res[gd[j]]))


        newwaves = np.zeros((3,2048),float)
        x = np.zeros([3,2048])
        for ichip,chip in enumerate(chips): 
            x[0,:] = np.arange(2048)
            x[1,:] = ichip+1
            x[2,:] = 0
            newwaves[ichip,:] = func_multi_poly(x,*allpars[:,row],npoly=npoly)

        #if ngroup>1 and row==269:
        #    import pdb; pdb.set_trace()

            
    # Now refine the solution by averaging zeropoint across all groups and
    # by fitting across different rows to require a smooth solution
    #  Use maxgroup (all groups), not ngroup, which is left over from the last row
    #  processed (0 if the last rows have no lines, e.g. dead fibers 1 and 2).
    if maxgroup > 1:
        print('Refining the solution')
        newpars,newwaves = refine(allpars)
    else:
        newpars = allpars

    # Fill in values for "missing/bad" fibers
    if maxgroup>1:
        wmed = np.median(newpars,axis=1)
        wsig = dln.mad(newpars-wmed.reshape(-1,1),axis=1)
        bad10sig = np.abs(newpars-wmed.reshape(-1,1)) > 10*wsig.reshape(-1,1)
        # Check wavelength zeropoint and chip gap values
        badwave = (np.sum(bad10sig[[3,4,6],:],axis=0) > 0)
        missing, = np.where((newpars[3,:]==0) | badwave)
        notmissing, = np.where((newpars[3,:] != 0) & (badwave==False))
        if len(missing)>0 and len(notmissing)>100:
            print('Filling in values for '+str(len(missing))+' missing/bad fibers: '+','.join(np.char.array(rows[missing]).astype(str)))
            for m in missing:
                ind = notmissing[np.argsort(np.abs(notmissing-m))][:2]
                newpars1 = (newpars[:,ind[0]]+newpars[:,ind[1]])*0.5
                newpars[:,m] = newpars1
                # Calculate wavelength arrays from refined solution
                if maxgroup > 1:
                    x = np.zeros([3,2048])
                    for ichip,chip in enumerate(chips): 
                        x[0,:] = np.arange(2048)
                        x[1,:] = ichip+1
                        x[2,:] = 0
                        newwaves[chip][m,:] = func_multi_poly(x,*newpars1,npoly=npoly)
    
    # Save results in apWave files
    if nosave==False:
        out = load.filename('Wave',num=name)   #.replace('Wave','PWave')
        if str(name).isnumeric()==False or len(str(name))<6:  # non-ID input
            out = os.path.dirname(out)+'/'+load.prefix+'Wave-'+str(name)+'.fits'
        print('Saving to ',out)
        save_apWave(newpars,out=out,apred=vers,npoly=npoly,rows=rows,frameinfo=frameinfo,
                    rms=rms,sig=sig,allpars=allpars,linestr=linestr)

    if plot and nosave==False: 
        plot_apWave([name],apred=vers,inst=inst,hard=hard)
        # individual lines from last row
        #if hard :
        #    try : os.mkdir(os.path.dirname(root))
        #    except : pass
        #    fig.savefig(root+'.png')

    print("elapsed: %0.1f sec." % (time.time()-start))

    return pars,linestr,frameinfo

def _row_lines(linestr,row):
    """ Lines of one row used in the wavecal fit: indices, (pixel,chip,group) array,
        wavelengths, and the (original) group ids present.
    """
    # Set up independent variable array with pixel, chip, groupid, and dependent variable (wavelength)
    thisrow = np.where((linestr['row'] == row) & (linestr['peak'] > 100) & (linestr['pixel']>=0) &
                       (linestr['pixel']<=2047) & (linestr['bad']==0))[0]
    x = np.zeros([3,len(thisrow)])
    x[0,:] = linestr['pixel'][thisrow]
    x[1,:] = linestr['chip'][thisrow]
    # we may have missing groups for this row
    groupid,groups = getgroup(linestr['group'][thisrow])
    x[2,:] = groupid
    y = np.float64(linestr['wave'][thisrow])
    return thisrow,x,y,groups


def _iterate_row_fit(x,y,pars,npoly,reject,test=False,verbose=False,row=None,pars0=None):
    """ Fit one row's lines with func_multi_poly, iterating with outlier rejection.

    Parameters
    ----------
    x : numpy array
       [3,nlines] array of (pixel,chip,consecutive group id).
    y : numpy array
       Line wavelengths.
    pars : numpy array
       Initial parameters [npoly coefficients, 3 offsets per group].
    pars0 : numpy array
       First-group solution, used for the fallback chip gaps of multi-group fits.

    Returns
    -------
    pars : numpy array
       Final parameters (last successful fit, with bad chip gaps replaced).
    popt : numpy array
       Same as pars, or zeros if the last fit failed.
    res : numpy array
       Residuals of all lines for pars.
    gd : numpy array
       Indices of the lines used in the last fit.
    """
    ngroup = len(pars[npoly:])//3
    pars = copy.copy(pars)
    popt = pars*0.
    # Initial residuals
    model = _MultiPolyModel(x,len(pars))
    res = y-model.func(x,*pars)

    # Iterate to allow outlier rejection
    maxiter = 7
    for niter in range(maxiter) :
        # Initialize bounds (to no bounds)
        bounds = ( np.zeros(len(pars))-np.inf, np.zeros(len(pars))+np.inf)
        # Lock the middle chip position if we have one group, else the central wavelength
        if ngroup==1 :
            bounds[0][npoly+1] = -1.e-7
            bounds[1][npoly+1] = 1.e-7
        else:
            # Lock the wavelength for mulitple groups
            bounds[0][npoly-1] = pars[npoly-1]-1.e-7*abs(pars[npoly-1])
            bounds[1][npoly-1] = pars[npoly-1]+1.e-7*abs(pars[npoly-1])
            # If we have multiple groups, only fit for chip locations during first iterations and every 3rd thereafter
            if test or niter<3 or niter%3 == 1 :
                for i in range(npoly) :
                    if pars[i]!=0.0:
                        bounds[0][i] = pars[i]-1.e-7*abs(pars[i])
                        bounds[1][i] = pars[i]+1.e-7*abs(pars[i])
                    else:
                        bounds[0][i] = -1.e-7
                        bounds[1][i] = +1.e-7

        ## Reject lines with bad residuals
        # sometimes the initial guess from the first group is quite off for other groups
        #  allow one fitting before pruning
        if niter>0:
            medres = np.median(res)
            gd = np.where(abs(res-medres) < reject*dln.mad(res))[0]
        else:
            gd = np.arange(len(res))

        # Make sure we have lines in all groups
        for igroup in range(ngroup) :
            j=np.where(x[2,gd] == igroup)[0]
            if len(j) <= 0 :
                # if any group is missing, things will fail in func_multi_poly to determine correct npoly
                print('missing lines from group: '+str(igroup))

        # Use curve_fit to optimize parameters
        try :
            if verbose:
                print('Niter: ', niter, 'row: ', row, 'ngroup: ', ngroup, 'nlines: ', len(y), 'gd: ', len(gd))
                print(pars)
            estimates = copy.copy(pars)
            # Vectorised model with an analytic Jacobian for this set of lines
            gmodel = _MultiPolyModel(x[:,gd],len(pars))
            popt,pcov = curve_fit(gmodel.func,x[:,gd],y[gd],p0=estimates,bounds=bounds,
                                  jac=gmodel.jac)
            pars = copy.copy(popt)
            # Sometimes the chip gaps are horrible off for some groups
            #  replace these with "average" values, so we can better remove the outlier points
            #  Offsets normally agree to <1 pixel across groups, so flag anything >5 pixels
            #  from the median of the plausible (|offset|<1000) values.
            if ngroup>1:
                for ich,p0ind,lab in [(0,4,'a'),(2,6,'c')]:
                    gaps = pars[npoly+ich::3]
                    okgap = np.abs(gaps) < 1000
                    medgap = np.median(gaps[okgap]) if np.sum(okgap)>0 else pars0[p0ind]
                    bdchip, = np.where(np.abs(gaps-medgap) > 5)
                    if len(bdchip)>0:
                        print(str(len(bdchip))+' chip'+lab+' gaps are bad',bdchip)
                        pars[npoly+ich+3*bdchip] = medgap
            # Save the corrected values (not the raw fit) so they end up in allpars
            popt = copy.copy(pars)
            # Now calculate the residuals
            res = y-model.func(x,*pars)
            if verbose:
                print('res: ',len(gd),np.median(res),np.median(np.abs(res)),res[gd].std())
                print(pars)
        except KeyboardInterrupt:
            raise
        except:
            print('Solution failed for row: ', row)
            popt = pars*0.

    return pars,popt,res,gd


def _fit_row(linestr,row,frameinfo,npoly,reject,test,verbose,initpars,initpars1):
    """ Wavelength solution for one row of a (multi-group) wavecal.

    Rows with several groups start from a fit to the lines of the first group
    alone (to help avoid local minima), which starts from initpars1.  Rows with
    one group start from initpars (the previous good row's solution).

    Returns None if the row has no lines, else a dict with the row's lines
    (thisrow, x, y, groups, ngroup) and fit (pars, popt, res, gd, xglobal).
    """
    thisrow,x,y,groups = _row_lines(linestr,row)
    ngroup = len(groups)
    if ngroup <= 0:
        return None
    pars0 = None
    # if we have more than one group, get starting polynomial guess from first group, to help
    #   to avoid local minima
    if ngroup > 1 :
        if abs(frameinfo['num'][1]-frameinfo['num'][0]) > 1 :
            raise Exception('for multiple groups, first two frames must be from same group!')
        # Fit the lines of the first group only.  These are the lines (after the
        #  same per-exposure pruning) that a wavecal() of the first group's
        #  exposures would fit for this row, so this gives the same solution
        #  without re-reading and re-pruning those exposures for every row.
        group0, = np.where(np.array(frameinfo['group'])==np.min(groups))
        num0 = frameinfo['num'][group0]
        print('Fitting first group only: ',num0,ngroup,' row: ',row)
        ind0, = np.where(linestr['group'][thisrow]==np.min(groups))
        x0 = x[:,ind0].copy()
        x0[2,:] = 0
        pars0,popt0,res0,gd0 = _iterate_row_fit(x0,y[ind0],initpars1,npoly,reject,test=False,
                                                verbose=verbose,row=row)
        npars = npoly+3*ngroup
        pars = np.zeros(npars)
        pars[:npoly] = pars0[:npoly]
        for igroup in range(ngroup): pars[npoly+igroup*3:npoly+(igroup+1)*3] = pars0[npoly:npoly+3]
    elif initpars is not None and len(initpars) == npoly+3 :
        # previous good single-group solution
        pars = copy.copy(initpars)
    else :
        # A row with lines from only one group in a multi-group fit: initpars
        #  holds npoly+3*maxgroup (or another row's multi-group) parameters,
        #  which func_multi_poly would misread as a polynomial of the wrong
        #  order.  Start from the single-group guess instead.
        pars = copy.copy(initpars1)

    pars,popt,res,gd = _iterate_row_fit(x,y,pars,npoly,reject,test=test,verbose=verbose,
                                        row=row,pars0=pars0)

    # Calculate Xglobal for all chip/group combinations
    xglobal = np.zeros(len(thisrow))
    model = _MultiPolyModel(x,len(pars))
    xglobal[model.ind] = model.xglobal(pars)

    return {'thisrow':thisrow,'x':x,'y':y,'groups':groups,'ngroup':ngroup,
            'pars':pars,'popt':popt,'res':res,'gd':gd,'xglobal':xglobal}


# Lines table shared with forked worker processes by _fit_rows_parallel
_PARALLEL_LINESTR = None

def _fit_multigroup_row(args):
    """ Worker for _fit_rows_parallel: fit one row if it has more than one group."""
    row,frameinfo,npoly,reject,test,verbose,initpars1 = args
    linestr = _PARALLEL_LINESTR
    thisrow,x,y,groups = _row_lines(linestr,row)
    if len(groups) <= 1:
        return row,None
    return row,_fit_row(linestr,row,frameinfo,npoly,reject,test,verbose,None,initpars1)


def _fit_rows_parallel(linestr,rows,frameinfo,npoly,reject,test,verbose,initpars1,nproc):
    """ Fit the multi-group rows in parallel (they do not depend on other rows).

    Returns a dict row -> _fit_row result for the rows with more than one group.
    Rows with one or no groups are left to the serial loop.
    """
    import multiprocessing
    global _PARALLEL_LINESTR
    try:
        ctx = multiprocessing.get_context('fork')
    except ValueError:
        print('fork not available, fitting rows serially')
        return {}
    print('Fitting multi-group rows with '+str(nproc)+' processes')
    _PARALLEL_LINESTR = linestr
    try:
        args = [(row,frameinfo,npoly,reject,test,verbose,initpars1) for row in rows]
        with ctx.Pool(nproc) as pool:
            out = pool.map(_fit_multigroup_row,args,chunksize=1)
    finally:
        _PARALLEL_LINESTR = None
    return {row:rowfit for row,rowfit in out if rowfit is not None}


def plot_apWave(nums,apred='current',inst='apogee-n',out=None,hard=False) :

  """ Diagnostic plots of wavecal
  """
  mjd=[]
  wfit=[]
  grid=[]
  yt=[]
  telescope = {'apogee-n':'apo25m','apogee-s':'lco25m'}[inst]
  for num in nums :
    load=apload.ApLoad(apred=apred,telescope=telescope,instrument=inst)
    wave=load.apWave(num)
    outname=load.filename('Wave',num=num)
    allpars=wave['a'][6].data
    rms=wave['a'][4].data
    sig=wave['a'][5].data
    ngroup=int(wave['a'][0].header['NGROUP'])
    npoly=wave['a'][0].header['NPOLY']

    name=os.path.basename(outname)
    fig2,ax2=plots.multi(1,3,hspace=0.001,wspace=0.001)
    # diagnostic plots
    # for plots, transform absolute chip location to relative to middle chip
    for jgroup in range(ngroup) :
        #igroup=groups[jgroup]
        igroup=jgroup
        for ichip in [0,2] : 
          for row in np.arange(300) : 
              allpars[npoly+igroup*3+ichip,row] -= allpars[npoly+igroup*3+1,row]
    for ichip in range(3) : 
        for igroup in range(ngroup) :
            y=allpars[npoly+igroup*3+ichip,:]
            gdlim=np.where(np.abs(y) > 0.0001)[0] 
            plots.plotc(ax2[ichip],np.arange(300),y,np.zeros(300)+igroup,yr=[np.median(y[gdlim])-5,np.median(y[gdlim])+5],
                        zr=[0,ngroup], size=10,yt='chip location')
    fig2.suptitle(name)
    xtit=['Individual lines','chip locations','chip locations','rms  and sig']
    root = os.path.dirname(outname)+'/plots/'+os.path.basename(outname).replace('.fits','')
    rootname = os.path.basename(root)
    if hard :
        try : os.mkdir(os.path.dirname(root))
        except : pass
        fig2.savefig(root+'_chiploc.png')
        plt.close()

    # summary figure of chip locations
    fig,ax=plots.multi(1,4,hspace=0.001)
    cb_ax=fig.add_axes((0.9,0.72,0.03,0.15))
    cb_ax2=fig.add_axes((0.9,0.15,0.03,0.4))
    # get chip positions relative to median postion across all groups
    chipa=allpars[4:200:3,:]-np.median(allpars[4:200:3,:],axis=0)
    chipc=allpars[6:200:3,:]-np.median(allpars[6:200:3,:],axis=0)
    chipb=allpars[5:200:3,:]-np.median(allpars[5:200:3,:],axis=0)
    # image of chip b shifts
    aximage=ax[0].imshow(chipb,vmin=-2,vmax=2,cmap='viridis',interpolation='nearest',aspect='auto')
    ax[0].set_ylabel('chip loc')
    fig.colorbar(aximage,cax=cb_ax,orientation='vertical')

    # get chip b shift relative to median across all rows
    chipb=(chipb.T-np.median(chipb,axis=1)).T
    vmin=-0.07
    vmax=0.07
    ax[1].imshow(chipb,vmin=vmin,vmax=vmax,cmap='viridis',interpolation='nearest',aspect='auto')
    ax[1].set_ylabel('rel chip loc')
    # chip gaps 
    ax[2].imshow(chipa,vmin=vmin,vmax=vmax,cmap='viridis',interpolation='nearest',aspect='auto')
    ax[2].set_ylabel('g-r gap')
    aximage=ax[3].imshow(chipc,vmin=vmin,vmax=vmax,cmap='viridis',interpolation='nearest',aspect='auto')
    ax[3].set_xlabel('Row')
    ax[3].set_ylabel('b-g gap')
    fig.suptitle(rootname)
    fig.colorbar(aximage,cax=cb_ax2,orientation='vertical')
    if hard: 
        fig.savefig(root+'_sum.png')
        plt.close()

    if rms is not None :
        fig,ax=plots.multi(1,2,hspace=0.5)
        cb_ax=fig.add_axes((0.9,0.6,0.03,0.3))
        cb_ax2=fig.add_axes((0.9,0.1,0.03,0.3))
        aximage=ax[0].imshow(rms,vmin=0.,vmax=0.1,cmap='viridis',interpolation='nearest',aspect='auto')
        fig.colorbar(aximage,cax=cb_ax,orientation='vertical')
        aximage=ax[1].imshow(sig,vmin=0.,vmax=0.05,cmap='viridis',interpolation='nearest',aspect='auto')
        fig.colorbar(aximage,cax=cb_ax2,orientation='vertical')
        if hard : 
            fig.savefig(root+'_rms.png')
            plt.close()

    wgroup=[]
    for group in range(1,ngroup ) :
        for ichip in [0,2] : 
            allpars[npoly+group*3+ichip,:] += allpars[npoly+group*3+1,:]
        frame=wave['a'][0].header['FRAME{:d}'.format(group*2)]
        # solve for 4 parameter fit to dpixel, with linear trend with row, plus 2 chip offsets
        design=np.zeros([900,4])
        y=np.zeros(900)
        # offset of each chip
        for ichip in range(3) :
            # global slope with rows
            design[ichip*300+np.arange(300),0] = np.arange(300)
            design[ichip*300+np.arange(300),ichip+1] = 1.
            y[ichip*300+np.arange(300)] = allpars[npoly+group*3+ichip,:]-allpars[npoly+ichip,:]
        mjd.append(frame//10000+55562)
        # reject bad fibers
        gd = np.where(abs(y) > 1.e-5)[0]
        design = design[gd,:]
        y = y[gd]
        # solve
        try : 
            w = np.linalg.solve(np.dot(design.T,design), np.dot(design.T, y))
            wgroup.append(w)
        except :
            traceback.print_exc()
            print('fit failed ....')
            return
            #import pdb; pdb.set_trace()
        print('fit parameters: ', w)
    # subtract median parameter value for this wavecal, so we can compare across different wavecals
    wgroup=np.array(wgroup)
    for i in range(4) : wgroup[:,i]-=np.median(wgroup[:,i])
    wfit.extend(wgroup)

    grid.append(['../plots/'+rootname+'.png','../plots/'+rootname+'_chiploc.png','../plots/'+rootname+'_sum.png','../plots/'+rootname+'_rms.png'])
    yt.append('{:08d}'.format(num))

  mjd = np.array(mjd)
  wfit = np.array(wfit)
  fig,ax = plots.multi(1,4,hspace=0.001)
  plots.plotp(ax[0],mjd,wfit[:,0],yr=[-1.e-3,1.e-3],yt='slope')
  plots.plotp(ax[1],mjd,wfit[:,2],yr=[-5,5],yt='g')
  plots.plotp(ax[2],mjd,wfit[:,1],yr=[-0.2,0.2],yt='r-g')
  plots.plotp(ax[3],mjd,wfit[:,3],yr=[-0.2,0.2],yt='b-g')
  if hard :
      plt.close()
      if out is None : root = os.path.dirname(outname)+'/plots/'+os.path.basename(outname).replace('.fits','')
      else : root = os.path.dirname(outname)+'/plots/'+out
      fig.savefig(root+'_history.png')
      if out is None : root = os.path.dirname(outname)+'/html/'+os.path.basename(outname).replace('.fits','')
      else : root = os.path.dirname(outname)+'/html/'+out
      try : os.mkdir(os.path.dirname(root))
      except : pass
      header=('<TABLE BORDER=2> <TR><TD> Parameters from wavecals <TD>Parameters from exposures (relative to wavecal)'
              '<TR><TD><IMG SRC=../plots/'+os.path.basename(root)+'_history.png>'+
              '<TD><IMG SRC=../plots/'+os.path.basename(root)+'_exposures.png></TABLE>')
      html.htmltab(grid,file=root+'.html',xtitle=xtit,ytitle=yt,header=header)
  else: 
      import pdb; pdb.set_trace()
      for i in range(4) : plt.close()


def _write_wave(filename, hdu, arrays):
    """Write one apWave chip file through the datamodel.

    Parameters
    ----------
    filename : str
    hdu : astropy.io.fits.HDUList
        The HDUs :func:`save_apWave` built for the chip; their headers are
        written as they are.
    arrays : dict
        Data of each WaveCal field (``wcoef``, ``wavelength``, ``wavepars``,
        ``medrms``, ``medsig``, ``allpars``, ``groups``) as given to the
        HDUs; None where the HDU is empty.

    Returns
    -------
    None
    """
    from .. import datamodel as dm
    dm.write_files(dm.from_hdus("Wave", hdu, arrays), "Wave", filename)


def save_apWave(pars,out=None,apred='daily',group=0,rows=np.arange(300),npoly=4,frameinfo=[],
                rms=None,sig=None,allpars=None,linestr=None):
    """Write the apWave files of a wavelength solution, one per chip.

    Parameters
    ----------
    pars : numpy.ndarray
        Fit parameters, (npoly+3, 300): the polynomial, then the offset of
        each chip.
    out : str, optional
        Output name; the chip is put after "Wave" in it.  None: nothing is
        written, the HDUs are only returned.
    apred : str, optional
        Reduction version (APRED card).  Default "daily".
    group : int, optional
        Group whose offsets the wavelengths use.  Default 0.
    rows : array_like, optional
        Fiber rows to fill.  Default all 300.
    npoly : int, optional
        Polynomial order.  Default 4.
    frameinfo : table, optional
        Frames of the fit (``num``, ``group``, ``dithpix``), written as the
        GROUPS TABLE.
    rms, sig : numpy.ndarray, optional
        Fit RMS and sigma, (300, ngroup).
    allpars : numpy.ndarray, optional
        Parameters of every group, (npoly+3*ngroup, 300).
    linestr : table, optional
        Measured lines, written to ``out`` with ``_lines.fits``.

    Returns
    -------
    list of astropy.io.fits.HDUList
        The HDUs of chips a, b, c (``skycal`` reuses them).
    """
    x = np.zeros([3,2048])
    allhdu=[]
    for ichip,chip in enumerate(chips) :
        hdu=fits.HDUList()
        x[0,:] = np.arange(2048)
        x[1,:] = ichip+1
        x[2,:] = group
        chippars=np.zeros([14,300])
        chipwaves=np.zeros([300,2048])
        for row in rows :
            pow=npoly-1-np.arange(npoly)
            polypars=pars[0:npoly,row]*3000**pow
            chippars[:,row] = np.append([ -1023.5+(ichip-1)*2048 + pars[npoly+ichip,row],0., 0., 1., 0., 0.], 
                              np.flip( np.append(np.zeros(8-npoly),polypars)))
            chipwaves[row,:] = func_multi_poly(x,*pars[:,row],npoly=npoly)
        hdu.append(fits.PrimaryHDU())
        hdu[0].header['NFRAMES']=(len(frameinfo),'number of frames in fit')
        for i in range(len(frameinfo)) : hdu[0].header['FRAME{:d}'.format(i)] = frameinfo['num'][i]
        hdu[0].header['NPOLY']=(npoly,'polynomial order of fit')
        if allpars is not None : 
            ngroup = int(round((allpars.shape[0]-npoly)/3))
            hdu[0].header['NGROUP']=(ngroup,'number of groups in fit')
        hdu[0].header['COMMENT']='HDU#1 : wavelength calibration parameters [14,300]'
        hdu[0].header['COMMENT']='HDU#2 : wavelength calibration array [300,2048]'
        hdu[0].header['COMMENT']='HDU#3 : wavecal fit parameter array [npoly+3*ngroup,300]'
        hdu[0].header['COMMENT']='HDU#4 : rms from fit [300,ngroup]'
        hdu[0].header['COMMENT']='HDU#5 : sig from fit [300,ngroup]'
        hdu[0].header['COMMENT']='HDU#6 : wavecal fit parameter array [npoly+3*ngroup,300]'
        hdu[0].header['COMMENT']='HDU#7 : table with frames/group information'
        hdu[0].header.add_comment('APOGEE_DRP_VER:'+str(os.environ.get('APOGEE_DRP_VER')))
        hdu[0].header['V_APRED'] = (plan.getgitvers(), 'APOGEE software version')
        hdu[0].header['APRED'] = (apred, 'APOGEE reduction version')
        hdu.append(fits.ImageHDU(chippars))
        hdu[1].header['EXTNAME'] = 'WAVEPARS'
        hdu.append(fits.ImageHDU(chipwaves))
        hdu[2].header['EXTNAME'] = 'WAVELENGTH' 
        hdu.append(fits.ImageHDU(pars))
        hdu[3].header['EXTNAME'] = 'WAVE PARS'
        if rms is not None :
            hdu[0].header['MEDRMS']=(np.nanmedian(rms),'median rms')
            hdu.append(fits.ImageHDU(rms))
        else:
            hdu.append(fits.ImageHDU(None))
        hdu[4].header['EXTNAME'] = 'MEDIAN RMS'              
        if sig is not None :
            hdu[0].header['MEDSIG']=(np.nanmedian(sig),'median sig')
            hdu.append(fits.ImageHDU(sig))
        else:
            hdu.append(fits.ImageHDU(None))
        hdu[5].header['EXTNAME'] = 'MEDIAN SIG'              
        if allpars is not None :
            hdu.append(fits.ImageHDU(allpars))
        else:
            hdu.append(fits.ImageHDU(None))
        hdu[6].header['EXTNAME'] = 'WAVE ORIGINAL ALLPARS' 
        if len(frameinfo)>0:
            ftable = np.zeros(len(frameinfo),dtype=np.dtype([('frame',str,8),('group',int),('dithpix',float)]))
            ftable['frame'] = frameinfo['num']
            ftable['group'] = frameinfo['group']
            ftable['dithpix'] = frameinfo['dithpix']
            hdu.append(fits.table_to_hdu(Table(ftable)))
        else:
            hdu.append(fits.ImageHDU(None))
        hdu[7].header['EXTNAME'] = 'GROUPS TABLE'
        if out is not None:
            groups = Table(ftable) if len(frameinfo)>0 else None
            _write_wave(out.replace('Wave','Wave-'+chip), hdu,
                        dict(wcoef=chippars, wavelength=chipwaves, wavepars=pars,
                             medrms=rms, medsig=sig, allpars=allpars, groups=groups))
        allhdu.append(hdu)
    # Save table of line measurements
    if linestr is not None:
        Table(linestr).write(out.replace('.fits','_lines.fits'),overwrite=True)
    # Generate empty .dat file
    if out is not None: open(out.replace('.fits','.dat'),'a').close()
    
    return allhdu

def findlines(frame,rows,waves,lines,out=None,verbose=False,estsig=2,plot=False):
    """ Determine positions of lines from input file in input frame for specified rows

    Args:
        frame (dict) : dictionary with ['a','b','c'] keys for each chip containing HDULists with flux, error, and mask
        rows (list) : list of rows to look for lines in
        waves (list)  : list of wavelength arrays to be used to get initial pixel guess for input lines
                          this should have the wavelengths for all three detectors and all 300 fibers
        lines :  table with desired lines, must have at least CHIPNUM and WAVE tags
        out= (str) : optional name of output ASCII file for lines (default=None)

    Returns :
        structure with identified lines, with tags chip, row, wave, peak, pixrel, dpixel, frameid
    """
    t0 = time.time()
    
    num = int(os.path.basename(frame['a'][0].header['FILENAME']).split('-')[1])
    nlines = len(lines)
    nrows = len(rows)
    linestr = np.zeros(nlines*(nrows+1),dtype=[
                       ('chip','i4'), ('row','i4'),('id',str,5),('wave',float), ('peak','f4'), ('xpix0','f4'),('pixel','f4'),
                       ('pixelerr','f4'),('sigma','f4'),('yoffset','f4'),('dpixel','f4'), ('wave_found',float),
                       ('frameid','i4'),('failed','i4'),('dummy','i4')])
    # Chip loop
    nline = 0
    for ichip,chip in enumerate(['a','b','c']):
        # Use median offset of previous row for starting guess
        # Add a dummy first row to get starting guess offset for the first row
        dpixel_median = 0.
        # Row/fiber loop
        for irow,row in enumerate(np.append([rows[0]],rows)) :
            # Subtract off median-filtered spectrum to remove background
            medspec = frame[chip][1].data[row,:]-medfilt(frame[chip][1].data[row,:],101)
            if np.max(medspec)-np.min(medspec)==0:
                print('row ',irow,' Bad spectrum. skipping')
                continue
            chlineallind, = np.where(lines['CHIPNUM'] == ichip+1)
            chlineind, = np.where((lines['CHIPNUM'] == ichip+1) & (lines['USEWAVE']==1))
            dpixel = np.zeros(len(chlineind),float)+np.nan
            rowind = np.zeros(len(chlineind),int)
            # For dummy row, open up the search window by a factor of two
            if irow == 0 : estsig0=2*estsig
            else : estsig0=estsig
            for ll,iline in enumerate(chlineind):
                wave = lines['WAVE'][iline]
                linestr['chip'][nline] = ichip+1
                linestr['row'][nline] = row
                linestr['id'][nline] = str(lines['ID'][iline])
                linestr['xpix0'][nline] = lines['XPIX'][iline]
                linestr['wave'][nline] = wave
                linestr['frameid'][nline] = num
                linestr['failed'][nline] = 1  # everything's bad until proven good

                # Check if the spectrum is saturated
                
                # Run peakfit on this line
                try:
                    pix0 = wave2pix(wave,waves[chip][row,:])+dpixel_median
                    # find peak in median-filtered subtracted spectrum
                    pars,perror = peakfit(medspec,pix0,estsig=estsig0,plot=plot,
                                          sigma=frame[chip][2].data[row,:],mask=frame[chip][3].data[row,:])
                    if lines['USEWAVE'][iline] == 1 : dpixel[ll] = pars[1]-pix0
                    if irow > 0:    # irow==0 is the "test" row, it gets repeated
                        rowind[ll] = nline
                        linestr['peak'][nline] = pars[0]
                        linestr['pixel'][nline] = pars[1]
                        linestr['pixelerr'][nline] = perror[1]
                        linestr['sigma'][nline] = pars[2]
                        linestr['yoffset'][nline] = pars[3]
                        linestr['dpixel'][nline] = pars[1]-pix0
                        linestr['wave_found'][nline] = pix2wave(pars[1],waves[chip][row,:])
                        linestr['failed'][nline] = 0
                    if out is not None :
                        out.write('{:5d}{:5d}{:12.3f}{:12.3f}{:12.3f}{:12.3f}{:12d}\n'.format(
                                  ichip+1,row,wave,pars[0],pars[1],pars[1]-pix0,num))
                    elif verbose :
                        print('{:5d}{:5d}{:12.3f}{:12.3f}{:12.3f}{:12.3f}{:12d}'.format(
                              ichip+1,row,wave,pars[0],pars[1],pars[1]-pix0,num))
                except KeyboardInterrupt: 
                    raise
                # Peakfit failed
                except:
                    if verbose : print('failed: ',num,row,chip,wave)
                    if DEBUG:
                        traceback.print_exc()
                        import pdb; pdb.set_trace()
                    if irow > 0:
                        rowind[ll] = nline
                        linestr['pixel'][nline] = 999999.
                        linestr['pixelerr'][nline] = 999999.
                        linestr['peak'][nline] = 999999.
                        linestr['sigma'][nline] = 999999.
                        linestr['yoffset'][nline] = 999999.
                        linestr['dpixel'][nline] = 999999.
                        linestr['wave_found'][nline] = 999999.
                        linestr['failed'][nline] = 1
                        dpixel[ll] = np.nan
                    
                if irow==0: linestr['dummy'][nline]=1  # dummy row
                nline += 1  # increment counter

            # Refitting failed lines and fitting groups
            doextra = False
            if irow>0:
                # Fit robust line to the offsets, and try to refit the outliers with better guess
                rowind = np.array(rowind)
                gdind, = np.where(linestr['failed'][rowind]==0)
                if len(gdind)>0:
                    coef1,absdev = ladfit.ladfit(linestr['xpix0'][rowind[gdind]],linestr['pixel'][rowind[gdind]])
                    yfit = np.poly1d(np.flip(coef1))(linestr['xpix0'][rowind])
                    res1 = linestr['pixel'][rowind]-yfit
                    sig1 = dln.mad(res1)
                    gd1, = np.where((np.abs(res1) <= 3.5*sig1) & (linestr['failed'][rowind]==0))
                    bd1, = np.where((np.abs(res1) > 3.5*sig1) | (linestr['failed'][rowind]==1))                    
                else:
                    res1 = linestr['pixel'][rowind]*0.0
                    sig1 = 999999.
                    coef1 = [np.nan,np.nan]
                    gd1 = []
                    bd1 = []
                # Refit outliers with better guesses
                if len(bd1)>0:
                    if verbose: print('Refitting ',len(bd1),'outliers with better initial guesses')
                    # robust linear fit to sigma
                    sigcoef1,sigabsdev = ladfit.ladfit(linestr['xpix0'][rowind[gdind]],linestr['sigma'][rowind[gdind]])
                    for k in range(len(bd1)):
                        nline1 = rowind[bd1[k]]
                        pix0 = np.poly1d(np.flip(coef1))(linestr['xpix0'][nline1])
                        sig0 = np.poly1d(np.flip(sigcoef1))(linestr['xpix0'][nline1])
                        if ~np.isfinite(pix0) or ~np.isfinite(sig0) or round(pix0)<0 or round(pix0)>2047:
                            print('problems with pix0/sig0')
                            #import pdb; pdb.set_trace()
                            continue
                        initpars = [np.maximum(medspec[int(round(pix0))],50),pix0,sig0,0.0]
                        try:
                            pars,perror = peakfit(medspec,pix0,estsig=estsig0,sigma=frame[chip][2].data[row,:],
                                                  mask=frame[chip][3].data[row,:],initpars=initpars,plot=plot)
                            linestr['peak'][nline1] = pars[0]
                            linestr['pixel'][nline1] = pars[1]
                            linestr['sigma'][nline1] = pars[2]
                            linestr['yoffset'][nline1] = pars[3]
                            linestr['pixelerr'][nline1] = perror[1]
                            linestr['dpixel'][nline1] = pars[1]-pix0  # note this pix0 was determined differently from above
                            linestr['wave_found'][nline1] = pix2wave(pars[1],waves[chip][row,:])
                            linestr['failed'][nline1] = 0
                            if lines['USEWAVE'][iline] == 1 : dpixel[-1] = pars[1]-pix0                            
                            if verbose:
                                print('{:5d}{:5d}{:12.3f}{:12.3f}{:12.3f}{:12.3f}{:12d}'.format(
                                    ichip+1,row,linestr['wave'][nline1],pars[0],pars[1],pars[1]-pix0,num))
                        except KeyboardInterrupt: 
                            raise
                        except:
                            if lines['USEWAVE'][iline] == 1: dpixel[-1] = np.nan
                            if verbose : print('failed: ',num,row,chip,wave)
                            if DEBUG:
                                traceback.print_exc()
                                import pdb; pdb.set_trace()
                # No outliers
                else:
                    # robust linear fit to sigma
                    sigcoef1,sigabsdev = ladfit.ladfit(linestr['xpix0'][rowind],linestr['sigma'][rowind])                    
                # Refit lines that are in groups
                if 'WAVEGROUP' in lines.dtype.names:
                    grplineind, = np.where((lines['CHIPNUM'] == ichip+1) & (lines['USEWAVE']==1) & (lines['WAVEGROUP']>-1))
                else: grplineind=[]
                if len(grplineind)>0 and np.isfinite(coef1[0]):
                    if verbose: print('Refitting ',len(grplineind),' lines that are in groups with peakfit_multi()')
                    for k in range(len(grplineind)):
                        iline = grplineind[k]
                        nline1 = rowind[np.where(linestr['id'][rowind]==str(lines['ID'][iline]))[0]][0]
                        wavegroup = lines['WAVEGROUP'][iline]
                        grpind, = np.where((lines['CHIPNUM'] == ichip+1) & (lines['WAVEGROUP']==wavegroup) & (lines['ID']!=lines['ID'][iline]))
                        nnei = len(grpind)
                        # Always use linear fit to pixel offset and sigma for initial
                        #  because initial fits to lines in groups can sometimes be way off
                        pars0 = [10.0, np.poly1d(np.flip(coef1))(lines['XPIX'][iline]),
                                 np.poly1d(np.flip(sigcoef1))(lines['XPIX'][iline]), 0.0]
                        pars0[0] = np.maximum(medspec[np.clip(int(round(pars0[1])),0,len(medspec)-1)],50)
                        pars0 = np.array(pars0)
                        # Neighbor parameters
                        neipars = np.zeros(4*nnei,float)
                        for l in range(len(grpind)):
                            x0 = np.poly1d(np.flip(coef1))(lines['XPIX'][grpind[l]])
                            xlo = int(np.maximum(x0-10,0))
                            xhi = int(np.minimum(x0+10,2048))
                            neipars[l*4] = np.maximum(medspec[int(round(x0))],50)
                            neipars[l*4+1] = x0
                            neipars[l*4+2] = np.poly1d(np.flip(sigcoef1))(lines['XPIX'][grpind[l]])
                            neipars[l*4+3] = np.median(medspec[xlo:xhi])

                        # Run peakfit_multi
                        try:
                            pars,perror = peakfit_multi(medspec,pars0,neipars, sigma=frame[chip][2].data[row,:],
                                                        mask=frame[chip][3].data[row,:],plot=plot)
                            # update parameters
                            pix0 = wave2pix(linestr['wave'][nline1],waves[chip][row,:])+dpixel_median
                            linestr['peak'][nline1] = pars[0]
                            linestr['pixel'][nline1] = pars[1]
                            linestr['pixelerr'][nline1] = perror[1]
                            linestr['sigma'][nline1] = pars[2]
                            linestr['yoffset'][nline1] = pars[3]
                            linestr['dpixel'][nline1] = pars[1]-pix0
                            linestr['wave_found'][nline1] = pix2wave(pars[1],waves[chip][row,:])
                            linestr['failed'][nline1] = 0
                            if verbose:
                                print('{:5d}{:5d}{:12.3f}{:12.3f}{:12.3f}{:12.3f}{:12d}'.format(
                                    ichip+1,row,linestr['wave'][nline1],pars[0],pars[1],pars[1]-pix0,num))
                        except KeyboardInterrupt: 
                            raise
                        except:
                            if verbose : print('peakfit_multi failed: ',iline)
                            if DEBUG:
                                traceback.print_exc()
                                import pdb; pdb.set_trace()
                            # The initial values for lines in groups can often be way off.
                            # If it failed in peakfit_multi() then it failed (even if previously successful).
                            linestr['peak'][nline1] = 999999.                            
                            linestr['pixel'][nline1] = 999999.
                            linestr['pixelerr'][nline1] = 999999.
                            linestr['sigma'][nline1] = 999999.
                            linestr['yoffset'][nline1] = 999999.
                            linestr['dpixel'][nline1] = 999999.
                            linestr['wave_found'][nline1] = 999999.
                            linestr['failed'][nline1] = 1
                            

            if len(dpixel) > 10 : dpixel_median = np.nanmedian(dpixel)
            if verbose: print('median offset: ',row,chip,dpixel_median)

    # Trim out extra rows at the end
    linestr = linestr[0:nline]  # trim out extra lines
    # Trim out dummy rows
    good, = np.where(linestr['dummy']==0)
    linestr = linestr[good]
    # remove "dummy" column
    linestr = Table(linestr)
    linestr.remove_column('dummy')
    linestr = np.array(linestr)
    # Leave in failed lines so we can keep track of issues with lines
    #  they should be ignored in other parts of the wavelength solution programs

    # Reprocess rows that have lots of scatter in dpixel
    #---------------------------------------------------
    if len(rows)>100:
        print('Checking for bad rows')
        badrows = []
        # Check each chip separately
        for ichip,chip in enumerate(chips):
            sig = np.zeros(len(rows),float)+999999.
            med = np.zeros(len(rows),float)+999999.
            for irow,row in enumerate(rows):
                g1, = np.where((linestr['chip']==ichip+1) & (linestr['row']==row) & (linestr['failed']==0))
                if len(g1)>0:
                    med[irow] = np.nanmedian(linestr['dpixel'][g1])
                    sig[irow] = dln.mad(linestr['dpixel'][g1])
            # Look at median and sigmal in "sig"
            medsig = np.nanmedian(sig)
            sigsig = dln.mad(sig)
            bd, = np.where(np.abs(sig-medsig) > 3*sigsig)
            if len(badrows)==0:
                badrows = rows[bd]
            else:
                badrows = np.hstack((badrows,rows[bd]))
        # Some bad rows to reprocess
        if len(badrows)>0:
            # Get unique bad rows
            badrows = np.unique(badrows)
            print(str(len(badrows))+' to reprocess: '+','.join(np.char.array(badrows).astype(str)))
            # Get new robust wavelength solution
            coef1 = {}
            for ichip,chip in enumerate(chips):
                gg1, = np.where((linestr['chip']==ichip+1) & (linestr['failed']==0))
                cf1 = robust.polyfit(linestr['pixel'][gg1],linestr['wave'][gg1],2)
                ww = np.polyval(cf1,linestr['pixel'])
                diff = np.abs(linestr['wave']-ww)
                med = np.median(diff)
                sig = dln.mad(diff)
                gg, = np.where((linestr['chip']==ichip+1) & (linestr['failed']==0) & (np.abs(diff)-med < 3.5*sig))
                cf = robust.polyfit(linestr['pixel'][gg],linestr['wave'][gg],2)    
                coef1[chip] = cf
            # Get new wavelengths
            waves1 = {}
            pixels = np.arange(2048)
            for chip in chips: waves1[chip] = np.tile(np.polyval(coef1[chip],pixels),(300,1))
            # Rerun each bad row separately
            for ibad,badrow in enumerate(badrows):
                try:
                    newlinestr = findlines(frame,[badrow],waves1,lines,verbose=False,estsig=1,plot=False)
                    ind, = np.where(linestr['row']==badrow)
                    linestr[ind] = newlinestr   # number of lines should be identical
                except KeyboardInterrupt: 
                    raise
                except:
                    traceback.print_exc()
                    print('problems in refitting bad rows')
                    import pdb; pdb.set_trace()

    
    print('dt = ',time.time()-t0,' seconds')
    
    return linestr

def gaussbin(x,*args):
    """ Evaluate integrated Gaussian function 
    """
    # bin width
    xbin = 1.
    ngauss = len(args)//4
    y = np.zeros(x.shape,float)
    for i in range(ngauss):
        a,x0,sig,yoff = args[i*4:(i+1)*4]
        t1 = (x-x0-xbin/2.)/np.sqrt(2.)/sig
        t2 = (x-x0+xbin/2.)/np.sqrt(2.)/sig
        # Jon's way: normalized Gaussian, so "a" is the area of the Gaussian not the amplitude        
        #y += a * (myerf(t2)-myerf(t1))/xbin + yoff
        # Back to the original way as in the IDL code, "a" is the amplitude/peak value
        y += a * (np.sqrt(2.0)*sig * np.sqrt(np.pi)/2.0) * (erf(t2)-erf(t1)) + yoff
    return y

def gaussbin_jac(x, *args):
    """
    Analytic Jacobian for gaussbin().

    Parameters are repeated groups of:

        amplitude, center, sigma, background

    Returns
    -------
    jac : ndarray, shape (len(x), len(args))
        Derivative of the model with respect to each parameter.
    """
    x = np.asarray(x, dtype=float)
    ngauss = len(args) // 4
    jac = np.empty((x.size, len(args)), dtype=float)

    sqrt2 = np.sqrt(2.0)
    sqrtpi = np.sqrt(np.pi)
    norm = np.sqrt(np.pi / 2.0)

    for i in range(ngauss):
        amplitude, center, sigma, background = (
            args[4*i:4*i+4]
        )

        t1 = (x - center - 0.5) / (sqrt2 * sigma)
        t2 = (x - center + 0.5) / (sqrt2 * sigma)

        e1 = np.exp(-t1*t1)
        e2 = np.exp(-t2*t2)
        delta_erf = erf(t2) - erf(t1)

        # d(model)/d(amplitude)
        jac[:, 4*i] = norm * sigma * delta_erf

        # d(model)/d(center)
        jac[:, 4*i+1] = amplitude * (e1 - e2)

        # d(model)/d(sigma)
        jac[:, 4*i+2] = amplitude * norm * (
            delta_erf
            + 2.0/sqrtpi * (t1*e1 - t2*e2)
        )

        # d(model)/d(background)
        jac[:, 4*i+3] = 1.0

    return jac


def _gaussbin_profile(x,center,width):
    """Evaluate a unit-amplitude, pixel-integrated Gaussian profile."""
    t1 = (x-center-0.5)/(np.sqrt(2.0)*width)
    t2 = (x-center+0.5)/(np.sqrt(2.0)*width)
    return np.sqrt(np.pi/2.0)*width*(erf(t2)-erf(t1))


def _peakfit_linear_data(y,yerr):
    """Precompute fixed terms for the peakfit variable-projection fit."""
    weight = 1.0/(yerr*yerr)
    return y,yerr,weight,np.sum(weight),np.sum(weight*y)


def _peakfit_linear_pars(x,center,width,data):
    """Solve analytically for Gaussian amplitude and constant background."""
    y,yerr,weight,s11,s1y = data
    profile = _gaussbin_profile(x,center,width)
    spp = np.sum(weight*profile*profile)
    sp1 = np.sum(weight*profile)
    spy = np.sum(weight*profile*y)
    determinant = spp*s11-sp1*sp1
    if not np.isfinite(determinant) or np.abs(determinant) < 1e-30:
        return np.nan,np.nan,profile
    amplitude = (spy*s11-s1y*sp1)/determinant
    background = (spp*s1y-sp1*spy)/determinant
    return amplitude,background,profile


def _peakfit_residual(pars,x,data):
    """Weighted residuals for center and log(width)."""
    center,logwidth = pars
    width = np.exp(logwidth)
    amplitude,background,profile = _peakfit_linear_pars(x,center,width,data)
    if not np.isfinite(amplitude+background):
        return np.zeros(len(x),float)+1e20
    y,yerr,weight,s11,s1y = data
    return (amplitude*profile+background-y)/yerr


def _peakfit_fast(x,y,yerr,pars0,xwid):
    """Fit center and width nonlinearly, eliminating amplitude/background."""
    data = _peakfit_linear_data(y,yerr)
    result = least_squares(_peakfit_residual,
                           [pars0[1],np.log(np.clip(pars0[2],0.5,5.0))],
                           args=(x,data),method='lm',
                           ftol=1e-4,xtol=1e-4,gtol=1e-4,max_nfev=12)
    center = result.x[0]
    width = np.exp(result.x[1])
    amplitude,background,profile = _peakfit_linear_pars(x,center,width,data)
    pars = np.array([amplitude,center,width,background])
    valid = (np.all(np.isfinite(pars)) and amplitude > 0.0 and
             0.5 <= width <= 5.0 and x[0] <= center <= x[-1] and
             np.abs(center-pars0[1]) <= xwid)
    if not valid:
        raise RuntimeError('Invalid fast peak fit')

    # Only the center uncertainty is currently used by findlines().  The
    # reduced fit has two nonlinear and two eliminated linear parameters.
    perror = np.zeros(4,float)+np.nan
    dof = max(1,len(y)-4)
    try:
        covariance = np.linalg.pinv(result.jac.T @ result.jac)
        covariance *= 2.0*result.cost/dof
        perror[1] = np.sqrt(np.maximum(covariance[0,0],0.0))
        perror[2] = width*np.sqrt(np.maximum(covariance[1,1],0.0))
    except KeyboardInterrupt: 
        raise
    except Exception:
        pass
    return pars,perror


def peakfit(spec,pix0,estsig=5,sigma=None,mask=None,plot=False,func=gaussbin,initpars=None) :
    """ Return integrated-Gaussian centers near input pixel center
    
    Args:
        spec (float) : data spectrum array
        pix0 (float) : initial pixel guess
        estsig (float ) : initial guess for window width=5*estsig (default=5)
        sigma (float)  : uncertainty array (default=None)
        mask (float)  : mask array (default=None), NOT CURRENTLY IMPLEMENT
        plot (bool) : plot spectrum and fit in current plot window (default=False)
        func (function) : user-supplied function to use to fit (default=gaussbin)
    """
    x = np.arange(len(spec))
    cen = int(round(pix0))
    sig = estsig
    back = 0.
    for niter in range(11) :
    #for niter in range(2):
        # window width to search
        xwid = int(round(5*sig))
        if xwid < 3 : xwid=3
        xlo = np.maximum(cen-xwid,0)
        xhi = np.minimum(cen+xwid,len(spec)-1)
        y = spec[xlo:xhi+1]
        yerr = sigma[xlo:xhi+1]
        x0 = y.argmax()+xlo
        peak = y.max()
        sig = np.sqrt(y.sum()**2/peak**2/(2*np.pi))
        sig = np.maximum(sig,0.51)
        if niter==0:
            if initpars is not None:
                pars0 = initpars
            else:
                pars0 = [peak/sig/np.sqrt(2*np.pi),x0,sig,0.0]
        else:
            pars0 = pars
        bounds = ( np.zeros(len(pars0))-np.inf, np.zeros(len(pars0))+np.inf)
        bounds[0][0] = 0.0     # height must be >=0
        bounds[0][1] = pars0[1]-xwid   # center
        bounds[1][1] = pars0[1]+xwid
        bounds[0][2] = 0.5     # sigma
        bounds[1][2] = np.maximum(5,2*sig)
        bounds[0][3] = np.minimum(np.min(y),pars0[3])-10   # yoffset
        bounds[1][3] = np.maximum(np.max(y),pars0[3])+10
        xfit = x[xlo:xhi+1]
        
        # The common single-Gaussian case uses a two-parameter nonlinear fit.
        # Retain the original bounded fit as a fallback and for custom models.
        if func is gaussbin:
            try:
                pars,perror = _peakfit_fast(xfit,y,yerr,pars0,xwid)
            except KeyboardInterrupt: 
                raise
            except Exception:
                #pars,pcov = curve_fit(func,xfit,y,p0=pars0,sigma=yerr,bounds=bounds)
                pars,pcov = curve_fit(func,xfit,y,p0=pars0,sigma=yerr,
                                      bounds=bounds,jac=gaussbin_jac)
                perror = np.sqrt(np.diag(pcov))
        else:
            pars,pcov = curve_fit(func,xfit,y,p0=pars0,sigma=yerr,bounds=bounds)
            perror = np.sqrt(np.diag(pcov))
        # iterate unless new array range is the same
        if int(round(5*pars[2])) == xwid and int(round(pars[1])) == cen : break
        cen = int(round(pars[1]))
        sig = pars[2]
    if plot:
        plt.clf()
        plt.plot(x,spec)
        plt.plot(x[xlo:xhi+1],y)
        plt.plot(x,func(x,*pars),linewidth=2,alpha=0.8,linestyle='dashed')
        plt.xlim((pars[1]-50,pars[1]+50))
        yr = dln.minmax(np.append(y,func(x,*pars)))
        plt.ylim([yr[0]-0.2*dln.valrange(yr),yr[1]+0.2*dln.valrange(yr)])
        plt.xlabel('X (pixels)')
        plt.ylabel('Flux')
        plt.draw()
        import pdb; pdb.set_trace()

    return pars,perror


def peakfit_multi(spec,pars0,neipars0,sigma=None,mask=None,func=gaussbin,plot=False):
    """
    Multi-component Gaussian fit for blended lines
    
    Args:
        spec (float) : data spectrum array
        pars0 (float) : initial parameter guesses for main line
        neipars0 (float) : initial guesses for neighbors
        sigma (float)  : uncertainty array (default=None)
        mask (float)  : mask array (default=None), NOT CURRENTLY IMPLEMENT
        func (function) : user-supplied function to use to fit (default=gaussbin)
    """
    x = np.arange(len(spec))

    initpars = np.append(pars0,neipars0)
    nnei = len(neipars0)//4
    
    # First pass, only fit heights and yoffset, allow centers and sigma to vary slightly
    initpars1 = initpars.copy()
    initpars1[7::4] = 0.0     # force all yoffset except first to zero
    bounds1 = ( np.zeros(len(initpars1))-np.inf, np.zeros(len(initpars1))+np.inf)
    bounds1[0][:] = initpars1-1e-7
    bounds1[1][:] = initpars1+1e-7
    bounds1[0][0::4] = 0.0    # height must be >=0
    bounds1[1][0::4] = np.inf
    bounds1[0][1::4] = initpars1[1::4]-0.6   # center
    bounds1[1][1::4] = initpars1[1::4]+0.6
    bounds1[0][2::4] = initpars1[2::4]*0.7   # sigma
    bounds1[1][2::4] = initpars1[2::4]*1.3
    bounds1[0][3] = -np.inf   # only let first yoffset float
    bounds1[1][3] = np.inf
    bounds1[0][7::4] = -1e-7   # hold all yoffsets except first one fixed
    bounds1[1][7::4] = 1e-7
    xlo = int(np.maximum(np.min(initpars1[1::4])-5,0))
    xhi = int(np.minimum(np.max(initpars1[1::4])+5,2048))
    pars1,pcov1 = curve_fit(gaussbin,x[xlo:xhi],spec[xlo:xhi],p0=initpars1,
                            sigma=sigma[xlo:xhi],bounds=bounds1,jac=gaussbin_jac)
    perror1 = np.sqrt(np.diag(pcov1))
    
    
    # Second pass, allow amplitudes, centers and sigmas to vary slightly
    initpars2 = pars1.copy()
    initpars2[7::4] = 0.0     # force all yoffset except first to zero    
    bounds2 = ( np.zeros(len(initpars2))-np.inf, np.zeros(len(initpars2))+np.inf)
    bounds2[0][:] = initpars2-1e-7
    bounds2[1][:] = initpars2+1e-7
    bounds2[0][0::4] = initpars2[0::4]*0.4    # height must be >=0
    bounds2[1][0::4] = initpars2[0::4]*1.6
    bounds2[0][1::4] = initpars2[1::4]-1.1    # center
    bounds2[1][1::4] = initpars2[1::4]+1.1
    bounds2[0][2::4] = initpars2[2::4]*0.5    # sigma
    bounds2[1][2::4] = initpars2[2::4]*1.5
    bounds2[0][3] = initpars2[3]-np.maximum(50,0.1*initpars2[0])    # yoffset
    bounds2[1][3] = initpars2[3]+np.maximum(50,0.1*initpars2[0])
    bounds2[0][7::4] = -1e-7   # hold all yoffsets except first one fixed
    bounds2[1][7::4] = 1e-7    
    xlo = int(np.maximum(np.min(initpars2[1::4])-5,0))
    xhi = int(np.minimum(np.max(initpars2[1::4])+5,2048))
    x = np.arange(len(spec))
    pars2,pcov2 = curve_fit(gaussbin,x[xlo:xhi],spec[xlo:xhi],p0=initpars2,
                            sigma=sigma[xlo:xhi],bounds=bounds2,jac=gaussbin_jac)
    perror2 = np.sqrt(np.diag(pcov2))

    # Final pass, fix neighbors and let main line completely float
    initpars3 = pars2.copy()
    initpars3[7::4] = 0.0     # force all yoffset except first to zero    
    bounds3 = ( np.zeros(len(initpars3))-np.inf, np.zeros(len(initpars3))+np.inf)
    bounds3[0][:] = initpars3-1e-7
    bounds3[1][:] = initpars3+1e-7
    bounds3[0][0:4] = -np.inf   # main line can completely float
    bounds3[1][0:4] = np.inf
    xlo = int(np.maximum(np.min(initpars3[1::4])-5,0))
    xhi = int(np.minimum(np.max(initpars3[1::4])+5,2048))
    x = np.arange(len(spec))
    pars3,pcov3 = curve_fit(gaussbin,x[xlo:xhi],spec[xlo:xhi],p0=initpars3,
                            sigma=sigma[xlo:xhi],bounds=bounds3,jac=gaussbin_jac)
    perror3 = np.sqrt(np.diag(pcov3))

    # Final parameters
    pars = pars3
    perror = perror3

    if plot:
        plt.clf()
        plt.plot(x,spec)
        plt.plot(x[xlo:xhi],spec[xlo:xhi])
        plt.plot(x,gaussbin(x,*pars),linewidth=2,alpha=0.8,linestyle='dashed')
        plt.xlim((xlo-10,xhi+10))
        yr = dln.minmax(np.append(spec[xlo:xhi],gaussbin(x,*pars)))
        plt.ylim([yr[0]-0.2*dln.valrange(yr),yr[1]+0.2*dln.valrange(yr)])
        plt.xlabel('X (pixels)')
        plt.ylabel('Flux')
        plt.draw()
        #import pdb; pdb.set_trace()
    
    return pars,perror


def test() :
    """ test routine for peakfity
    """
    spec = np.zeros([200])
    specbin = np.zeros([200])
    spec[50:151] = gauss(np.arange(50,151),100.,99.5,0.78)
    specbin[50:151] = gaussbin(np.arange(50,151),100.,99.5,0.78)
    plt.plot(spec)
    plt.plot(specbin)
    plt.show()
    plt.draw()
    pdb.set_trace()
    peakfit(spec,[95,99,102,107])

def func_multi_poly(x,*pars, **kwargs) :
    """ Convert pixel to wavelength using wavecal parameters
          w = poly(x + offset(group,chip))
          pars = [npoly coefficients, ngroup*3 chip offsets]
        Args:  
            x (float) : [3,npts] array of (pixel,chip,group)
         pars (float) : input parameter array

        Returns :
         wave (float) : wavelength array for input pixel(s), parameters
    """
    model = _MultiPolyModel(x,len(pars),npoly=kwargs.get('npoly',None))
    return model.func(x,*pars)

def func_multi_poly_jac(x,*pars, **kwargs) :
    """ Analytic Jacobian of func_multi_poly with respect to pars.

        d wave / d coef[k]           = xglobal**(npoly-1-k)
        d wave / d offset(group,chip) = poly'(xglobal) for the points of that
                                        group and chip, 0 elsewhere

        Args:
            x (float) : [3,npts] array of (pixel,chip,group)
         pars (float) : input parameter array

        Returns :
          jac (float) : [npts,npars] derivative array
    """
    model = _MultiPolyModel(x,len(pars),npoly=kwargs.get('npoly',None))
    return model.jac(x,*pars)

class _MultiPolyModel(object):
    """ Vectorised func_multi_poly and its analytic Jacobian for a fixed x.

    The chip/group bookkeeping (which offset parameter each point uses) is
    computed once, so repeated evaluations inside curve_fit cost one
    polynomial evaluation.  func() and jac() ignore their x argument and
    use the x given to the constructor; they have the curve_fit signature.
    """

    nchip = 3

    def __init__(self,x,npars,npoly=None):
        x = np.asarray(x)
        npts = x.shape[1]
        self.npars = npars
        if npts==0:
            ngroup = 1
        else:
            ngroup = int(round(x[2,:].max()))+1
        if npoly is None : npoly = npars-ngroup*self.nchip
        self.npoly = npoly
        chip = x[1,:]
        group = np.round(x[2,:]).astype(int)
        # Same selection as the original loop over chip/group combinations
        #  (points with any other chip/group values are left at zero)
        valid = (((chip==1) | (chip==2) | (chip==3)) &
                 (group>=0) & (group<ngroup))
        self.ind = np.where(valid)[0]
        ichip = np.round(chip[self.ind]).astype(int)-1
        self.offind = npoly+group[self.ind]*self.nchip+ichip
        # x[0] - 1023.5 + (ichip-1)*2048, offset is added per evaluation
        self.xbase = x[0,self.ind] - 1023.5 + (ichip-1)*2048
        self.npts = npts

    def xglobal(self,pars):
        pars = np.asarray(pars,float)
        return self.xbase + pars[self.offind]

    def func(self,x,*pars):
        wave = np.zeros(self.npts)
        coef = np.asarray(pars[0:self.npoly],float)
        wave[self.ind] = np.polyval(coef,self.xglobal(pars))
        return wave

    def jac(self,x,*pars):
        jac = np.zeros((self.npts,len(pars)))
        coef = np.asarray(pars[0:self.npoly],float)
        xg = self.xglobal(pars)
        # polynomial coefficients, highest power first (np.polyval order)
        jac[self.ind,0:self.npoly] = np.vander(xg,self.npoly)
        # chip/group offsets
        dcoef = np.polyder(coef) if self.npoly>1 else np.zeros(1)
        jac[self.ind,self.offind] = np.polyval(dcoef,xg)
        return jac

def getgroup(groups) :
    """ Given input list of group ids that may not be consecutive, return consecutive list
    """
    group = sorted(set(groups))
    out = np.zeros(len(groups))
    for i in range(len(group)) :
        j = np.where(groups == group[i])[0]
        out[j] = i
    return out,group


# The FPI version of this calibration program is in the fpi.py module
    
def sky_rows(p,load,fps=None,nosky=False,inst=None):
    """ Rows of the sky fibers (300 - fiberid) of a plan.

    Parameters
    ----------
    p : dict
       The plan (as plan.load gives it): platetype, telescope, plateid
       (the configid for FPS), plugmap (plates), mjd, fixfiberid and
       APEXP (apo1m).
    load : ApLoad
       For the confSummary file name (FPS).
    fps : bool, optional
       FPS era.  Default: mjd > 59556.
    nosky : bool, optional
       Passed through; set True if an FPS configuration has no sky fibers.
    inst : str, optional
       Instrument.  Default p['instrument'] or apogee-n.

    Returns
    -------
    skyrows : ndarray
       Sorted rows of the sky fibers (all 300 for a sky plan).
    nosky : bool
    """
    if inst is None : inst = p['instrument'].strip("'") if p.get('instrument') else 'apogee-n'
    if fps is None : fps = int(p['mjd'])>59556
    skyrows = None
    if p['platetype'].strip("'") == 'sky' : 
        skyrows = np.arange(300)
    elif p['platetype'].strip("'") == 'single' : 
        if p['telescope'].strip("'") == 'apo1m' : 
            if int(p['fixfiberid']) == 1 :
                fiberid = np.array([218,220,222,223,226,227,228,229,230,231])
            else :
                fiberid = np.array([218,219,221,223,226,228,230])
            skyfibers = fiberid[np.where(fiberid != int(p['APEXP']['single'][0]))[0]]
            skyrows = np.sort(300-skyfibers)
            print(skyrows)
    else :
        # SDSS-V FPS
        if fps:
            configid = p['plateid']
            #configgrp = '{:0>4d}XX'.format(int(configid) // 100)
            #plugdir = os.environ['SDSSCORE_DIR']+'/'+observatory+'/summary_files/'+configgrp+'/'
            #plugmapfile = plugdir+'confSummary-'+str(configid)+'.par'
            plugmapfile = load.filename('confSummary',configid=int(configid))
            plugmap = yanny.yanny(plugmapfile)
            skyind = np.where(((np.char.array(plugmap['FIBERMAP']['category']).upper() == 'SKY_APOGEE') | 
                               (np.char.array(plugmap['FIBERMAP']['category']).upper() == 'SKY_BOSS')) & 
                              (np.array(plugmap['FIBERMAP']['spectrographId']) == 2) &
                              (np.array(plugmap['FIBERMAP']['fiberId']) > 0))[0]
            skyfibers = np.array(plugmap['FIBERMAP']['fiberId'])[skyind]
            skyrows = np.sort(300-skyfibers)
            if len(skyind)==0:
                print('No sky fibers found. Not using sky lines.')
                nosky = True
        # SDSS plates
        else:
            plugmjd = p['plugmap'].split('-')[1]
            if inst == 'apogee-s':
                mapper_dir = os.environ['MAPPER_DATA_S']
                datadir = os.environ['APOGEE_DATA_S']
            else:
                mapper_dir = os.environ['MAPPER_DATA_N']
                datadir = os.environ['APOGEE_DATA_N']
            plugfile = mapper_dir+'/'+plugmjd+'/plPlugMapM-'+p['plugmap'].strip("'")+'.par'
            if os.path.exists(plugfile)==False:
                if os.path.exists(datadir+'/'+str(p['mjd'])+'/plPlugMapA-'+p['plugmap']+'.par')==True:
                    print('Cannot find plPlugMapM file in mapper directory.  Using plPlugMapA file in data directory instead.')
                    plugfile = datadir+'/'+str(p['mjd'])+'/plPlugMapA-'+p['plugmap']+'.par'
            plugmap = yanny.yanny(plugfile)
            skyind = np.where((np.array(plugmap['PLUGMAPOBJ']['objType']) == 'SKY') & 
                              (np.array(plugmap['PLUGMAPOBJ']['holeType']) == 'OBJECT') &
                              (np.array(plugmap['PLUGMAPOBJ']['spectrographId']) == 2) )[0]
            skyfibers = np.array(plugmap['PLUGMAPOBJ']['fiberId'])[skyind]
            skyrows = np.sort(300-skyfibers)
    return skyrows, nosky


def load_wave_solution(waveid,load,vers):
    """ Read the wavelength solution of waveid (a DailyWave MJD if < 100000,
    else an apWave).

    Returns
    -------
    waveframe : dict
       The three chip HDULists.
    npoly : int
    allpars : ndarray
       Solution parameters (refined when the file has 6 HDUs).
    waves : dict
       Wavelength array (300, 2048) of each chip.
    reduxdir : str or None
       $APOGEE_REDUX/vers/ for a DailyWave, else None.
    """
    reduxdir = None
    #use wavelength solution from specified wavecal
    print('loading waveid: ', waveid)
    if int(waveid) < 100000:
        reduxdir = os.environ['APOGEE_REDUX']+'/'+vers+'/'
        wavefile = reduxdir+'cal/'+load.instrument+'/wave/'+load.prefix+'Wave-%5d.fits' % waveid
        waveframe = load._readchip(wavefile,load.prefix+'Wave')
    else:
        waveframe = load.apWave(waveid)
    npoly = waveframe['a'][0].header['NPOLY']
    allpars = waveframe['a'][3].data
    if len(waveframe['a']) == 6 : allpars,waves=refine(waveframe['a'][3].data)
    else : 
        waves={}
        for chip in chips : waves[chip]=waveframe[chip][2].data
    return waveframe, npoly, allpars, waves, reduxdir


def group_waves(allpars,group):
    """ Wavelength arrays of each chip for one dither group of a
    multi-group solution (npoly=4)."""
    waves = {}
    x = np.zeros([3,2048])
    for ichip,chip in enumerate(chips) :
        x[0,:] = np.arange(2048)
        x[1,:] = ichip+1
        x[2,:] = group
        waves[chip] = np.zeros([300,2048])
        for row in np.arange(300) :
            waves[chip][row,:] = func_multi_poly(x,*allpars[:,row],npoly=4)
    return waves


def skyshift(frame,skyrows,waves,skylines,out=None,telescope='apo25m',mjd=None,
             instrument='apogee-n'):
    """ Fit the sky-line pixel shift of one exposure.

    The fit is dpixel = w[0]*row + w[1+chip]: a global slope with row and
    one offset per chip, from the airglow lines with USEWAVE=1 found in
    the sky fibers.  The line search is widened (estsig x1.15, up to 5
    tries) until 90% of the lines are found in more than 5 fibers.

    Parameters
    ----------
    frame : dict
       The three chip HDULists of the ap1D (flux in HDU 1), as
       ApLoad.ap1D gives them.
    skyrows : ndarray
       Rows of the sky fibers (sky_rows).
    waves : dict
       Wavelength array (300, 2048) of each chip of the base solution.
    skylines : Table
       The sky line list (data/skylines/airglow.txt).
    out : file, optional
       Line data are written to it.
    telescope : str
       apo1m: no slope is fitted.
    mjd : int
       Before 56860 (apogee-n), fibers on rows > 200 of chip c are not
       used (persistence).
    instrument : str

    Returns
    -------
    dict
       ok : bool
          False when too few lines were found; w is then None.
       w : ndarray (4) or None
          The fit, or None when it failed.
       linestr : ndarray
          The lines found (findlines).
       use : ndarray
          Indices of linestr used, before outlier rejection.
       nuse, nlines : int
          Lines found in more than 5 fibers, and lines with USEWAVE=1.
    """
    # Only use USEWAVE=1 lines for fit (can output others to derive wavelengths)
    gd = np.where(skylines['USEWAVE'] == 1)[0]
    nuse = 0
    fact = 1.
    niter = 0
    while (nuse < 0.9*len(gd)) & (niter < 5) :
        linestr = findlines(frame,skyrows,waves,skylines,out=out,estsig=1.*fact)
        use = []
        nuse = 0
        for line in skylines['WAVE'][gd] :
            j = np.where((linestr['wave'] == line) & (linestr['peak'] > 500.) )[0]
            print(line,len(j),linestr['wave_found'][j].mean(),linestr['wave_found'][j].std())
            use.extend(j)
            # If we found this line in more than 5 fibers, count it
            if len(j) > 5: nuse+=1
        use = np.array(use)
        print('fact : {:f} nuse: {:d}  ngd: {:d}'.format(fact,nuse,len(gd)))
        fact *= 1.15
        niter += 1
        
    # Not enough lines to use
    nlines = len(gd)
    if nuse < 0.9*len(gd):
        return {'ok':False,'w':None,'linestr':linestr,'use':use,'nuse':nuse,'nlines':nlines}

    # Remove persistence affected fibers
    if mjd is not None and int(mjd) < 56860 and instrument == 'apogee-n' :
        mask = np.ones(len(use), dtype=bool) # all elements included/True.
        bd = np.where((linestr['row'][use] > 200) & (linestr['chip'][use] == 3) )[0]
        mask[bd] = False              # Set unwanted elements to False
        use = use[mask]

    # Solve for 4 parameter fit to dpixel, with linear trend with row, plus 2 chip offsets
    design = np.zeros([len(use),4])
    # Global slope with rows
    design[:,0] = linestr['row'][use]
    # Offset of each chip
    for ichip in range(3) :
        gd = np.where(linestr['chip'][use] == ichip+1)[0]
        design[gd,ichip+1] = 1.
    y = linestr['dpixel'][use]
    # Reject outliers
    med = np.median(y)
    gd = np.where(np.abs(y-med) < 2.5)[0]
    gd = np.where(np.abs(y-med) < 0.5)[0]
    design = design[gd,:]
    y = y[gd]
    # If 1m, don't solve for a slope, not enough information
    if telescope == 'apo1m' : design = design[:,1:4]
    # Solve
    w = None
    try : w = np.linalg.solve(np.dot(design.T,design), np.dot(design.T, y))
    except :
        traceback.print_exc()
        print('fit failed ....')
        #pdb.set_trace()
    if telescope == 'apo1m' and w is not None : w=np.append([0.],w)
    return {'ok':True,'w':w,'linestr':linestr,'use':use,'nuse':nuse,'nlines':nlines}


def shift_wave_pars(allpars,w,npoly=4):
    """ Wavelength-solution parameters shifted by a sky-line fit w
    (skyshift): each chip's pixel offset decreases by w[0]*row + w[1+chip]."""
    newpars = copy.copy(allpars)
    for ichip in range(3) :
        newpars[npoly+ichip,:] -= (w[0]*np.arange(300) + w[ichip+1])
    return newpars


class SkyShiftPlots:
    """ The sky-line QA plots of a plan's frames, as skycal makes them.

    For each frame, frame() makes plots/skypixshift-NUM-SKYFILE.png (pixel
    shift of each line against row, with the fit) and its _wave.png, and
    plots/skydithershift-NUM.png (the shift of each line relative to the
    first frame).  finish() writes html/skywavecal.html.  Frames are
    passed in plan order; the first one passed is the reference.

    Parameters
    ----------
    dirname : str
       The plan's directory; plots/ and html/ are made in it.
    """
    def __init__(self,dirname):
        self.dirname = dirname
        self.grid = []
        self.ytit = []
        self.linestr0 = None

    def frame(self,iframe,name,linestr,use,w,waveid,plot):
        """ Plots of one frame.

        Parameters
        ----------
        iframe : int
           Index of the frame in the plan.
        name : str
           Frame number.
        linestr, use : ndarray
           Lines found and the ones used (skyshift).  linestr['pixel'] is
           changed in place to the shift relative to the reference frame.
        w : ndarray
           The fit applied.
        waveid : int
           Base wavelength solution (for the label; <=0: delta from ap1dwavecal).
        plot : str or None
           Base name of the pixel-shift plots; None for no plots.
        """
        dirname = self.dirname
        if plot is not None:
            try: os.mkdir(dirname+'/plots')
            except: pass
            # plot the pixel shift for each chip derived from the airglow lines
            fig,ax = plots.multi(1,1)
            wfig,wax = plots.multi(1,3)
            for ichip in range(3) :
                gd=np.where(linestr['chip'][use] == ichip+1)[0]
                med=np.median(linestr['dpixel'][use[gd]])
                x = linestr['row'][use[gd]]
                y = linestr['dpixel'][use[gd]]
                plots.plotp(ax,x,y,color=colors[ichip],xr=[0,300],yr=[med-0.2,med+0.2],
                            size=12,xt='Row',yt='Pixel shift')
                plots.plotc(wax[ichip],linestr['wave'][use[gd]],y,linestr['row'][use[gd]],zr=[0,300],yr=[med-0.5,med+0.5],
                            xr=xlim[ichip],size=12,xt='Wavelength',yt='Pixel shift')
                gdfit = np.where(np.abs(y-med) < 0.5)[0]
                xx = np.arange(300)
                yy = w[0]*xx
                yy += w[ichip+1]
                plots.plotl(ax,xx,yy,color=colors[ichip])
                if waveid > 0 : label = 'Frame: {:s}  Waveid: {:8d}'.format(name,waveid)
                else : label = 'Frame: {:s}  Delta from ap1dwavecal'.format(name)
                ax.text(0.1,0.9,label,transform=ax.transAxes)
            if type(plot) is str: 
                wfig.tight_layout()
                wfig.savefig(plot+'_wave.png')
                fig.savefig(plot+'.png')
                self.grid.append(['../plots/'+os.path.basename(plot)+'.png','../plots/'+os.path.basename(plot)+'_wave.png'])
                self.ytit.append(name)
            else: 
                plt.show()
                plt.draw()
                pdb.set_trace()
            plt.close('all')

        # Get shifts relative to first frame for each line/fiber
        if linestr is not None:
            if self.linestr0 is None:
                self.linestr0 = copy.copy(linestr)
                self.use0 = copy.copy(use)
                self.refnum = int(name)
            linestr0, use0 = self.linestr0, self.use0
            print(iframe,len(linestr0),len(linestr))
            for line in range(len(use)):
                ref = np.where((linestr0['chip'][use0] == linestr['chip'][use[line]]) & 
                               (linestr0['row'][use0] == linestr['row'][use[line]]) &
                               (linestr0['wave'][use0] == linestr['wave'][use[line]]))[0]
                if len(ref) > 0:
                    linestr['pixel'][use[line]] -= linestr0['pixel'][use0[ref]].mean()
                else : linestr['pixel'][use[line]] = -999
            med = np.median(linestr['pixel'][use])

        # plot shifts relative to first frame, i.e. dithershift via sky lines
        if plot is not None:
            fig,ax=plots.multi(1,1)
            for ichip in range(3) :
                gd = np.where(linestr['chip'][use] == ichip+1)[0]   
                x = linestr['row'][use[gd]]
                y = linestr['pixel'][use[gd]]
                plots.plotp(ax,x,y, size=12,xr=[0,300],yr=[med-0.1,med+0.1],
                            xt='Row',yt='Pixel Shift',color=colors[ichip])
                gdfit=np.where(np.abs(y-med) < 0.5)[0]
                if len(gdfit) > 1 :
                    pfit=np.polyfit(x[gdfit],y[gdfit],1)
                    xx=np.arange(300)
                    plots.plotl(ax,xx,pfit[0]*xx+pfit[1],color=colors[ichip])
                label = 'Frame: {:8d}  Waveid: {:8d}'.format(int(name),self.refnum)
                ax.text(0.1,0.9,label,transform=ax.transAxes)
            fig.savefig(dirname+'/plots/skydithershift-'+name+'.png')
            plt.close()

    def finish(self,plot):
        """ Write html/skywavecal.html (when plot is not None)."""
        if plot is not None : 
            try: os.mkdir(self.dirname+'/html')
            except: pass
            html.htmltab(self.grid,file=self.dirname+'/html/skywavecal.html',ytitle=self.ytit)


def skycal(planfile,out=None,inst=None,waveid=None,fpiid=None,group=-1,skyfile='airglow',vers=None,nosky=False,plot=None,
           indir=None):
    """ Determine positions of skylines for all frames in input planfile

    indir : str, optional
       Read and rewrite the ap1D files in this directory instead of the
       exposures directory (a builder's work directory).
    """
    def _onedfile(name):
        f = load.filename('1D',num=int(name),mjd=load.cmjd(int(name)))
        return f if indir is None else os.path.join(indir,os.path.basename(f))
    # read planfile
    if type(planfile) is dict :
        p = planfile
        dirname = '.'
    else :
        p = plan.load(planfile,np=True)
        dirname = os.path.dirname(planfile)
    if dirname == '' : dirname = '.'
    if inst is None : inst = p['instrument'].strip("'") if p.get('instrument') else 'apogee-n'
    if vers is None : vers = p['apred_vers'].strip("'") if p.get('apred_vers') else 'current'
    if waveid is None : waveid = int(str(p['waveid']).strip("'")) if p.get('waveid') else None
    if int(p['mjd'])>59556:
        fps = True
    else:
        fps = False
    telescope = {'apogee-n':'apo25m','apogee-s':'lco25m'}[inst]
    observatory = telescope[0:3]

    # set up file reader
    load = apload.ApLoad(apred=vers,telescope=telescope,instrument=inst,verbose=False)

    # open output line data?
    if out is not None : f=open(out,'a') 
    else : f=None

    # get the plugmap to get the sky fibers
    skyrows, nosky = sky_rows(p,load,fps=fps,nosky=nosky,inst=inst)
    if not nosky :
        skylines = ascii.read(os.environ['APOGEE_DRP_DIR']+'/data/skylines/'+skyfile+'.txt')

    # if we have a wavecal, get the wavelength array
    if waveid > 0 :
        waveframe, npoly, allpars, waves, reduxdir = load_wave_solution(waveid,load,vers)
    
    # loop over all frames in the planfile and assess skylines in each
    plots_ = SkyShiftPlots(dirname)
    for iframe,name in enumerate(p['APEXP']['name']) :
        name = str(name)  # make sure it's a string
        print('frame: ', name)
        if indir is None:
            frame = load.ap1D(int(name))
        else:
            frame = load._readchip(_onedfile(name),'1D')
        if waveid > 0 :
            if not nosky : plot = dirname+'/plots/skypixshift-'+name+'-'+skyfile
            if group >= 0 :
                allpars = waveframe['a'][3].data
                waves = group_waves(allpars,group)
        else :
            # Use existing wavelength solution from ap1D file after ap1dwavecal has been run
            for chip in chips : waves[chip] = frame[chip][4].data
            if not nosky : plot = dirname+'/plots/skydeltapixshift-'+name+'-'+skyfile

        if nosky :
            w = np.zeros(4)
            linestr = None
        else :

            res = skyshift(frame,skyrows,waves,skylines,out=f,
                           telescope=p['telescope'].strip("'"),mjd=int(p['mjd']),instrument=inst)
            linestr, use = res['linestr'], res['use']
            # Not enough lines to use
            if not res['ok']:
                print('Not enough lines to use for frame ',name)
                continue
            # A failed fit keeps the previous frame's parameters (as before)
            if res['w'] is not None:
                w = res['w']
            print('fit parameters: ', w)

        if waveid > 0 :
            # Adjust wavelength solution based on skyline fit
            allhdu = save_apWave(shift_wave_pars(allpars,w,npoly=npoly),npoly=npoly)

            # Rewrite out 1D file with adjusted wavelength information
            outname = _onedfile(name)
            for ichip,chip in enumerate(chips) :
                if int(waveid) < 100000:
                    chipwavefile = reduxdir+'cal/'+load.instrument+'/wave/'+load.prefix+'Wave-%s-%5d.fits' % (chip,waveid)
                else:
                    chipwavefile = load.allfile('Wave',num=waveid)
                hdu = fits.HDUList()
                frame[chip][0].header['HISTORY'] = 'Added wavelengths from SKYCAL, waveid: {:08d}'.format(waveid)
                frame[chip][0].header['HISTORY'] = 'Wavelength shift parameters {:12.5e} {:8.3f} {:8.3f} {:8.3f}'.format(w[0],w[1],w[2],w[3])
                frame[chip][0].header['WAVEFILE'] = chipwavefile
                frame[chip][0].header['WAVEHDU'] = 5

                hdu.append(frame[chip][0])    # 0-header only
                hdu[0].header['V_APRED'] = (plan.getgitvers(), 'APOGEE software version')
                hdu[0].header['APRED'] = (load.apred, 'APOGEE reduction version')
                hdu.append(frame[chip][1])    # 1-flux
                hdu[1].header['EXTNAME'] = 'FLUX'
                hdu.append(frame[chip][2])    # 2-error
                hdu[2].header['EXTNAME'] = 'ERROR'
                hdu.append(frame[chip][3])    # 3-mask
                hdu[3].header['EXTNAME'] = 'MASK'
                hdu.append(allhdu[ichip][2])  # 4-chipwave [300,2048]
                hdu[4].header['EXTNAME'] = 'WAVELENGTH'
                hdu.append(allhdu[ichip][1])  # 5-chippars [14,300]
                hdu[5].header['EXTNAME'] = 'WAVEPARS'
                print('Updating ',outname.replace('1D-','1D-'+chip+'-'))
                hdu.writeto(outname.replace('1D-','1D-'+chip+'-'),overwrite=True)

        # Plots
        plots_.frame(iframe,name,linestr,use,w,waveid,plot)
    plots_.finish(plot)

    return linestr

def getskywave(frame,waveid,group=-1,fpiid=None,vers='test',telescope='apo25m',plugmap=None,indir=None) :
    """ Given input frame and waveid/group for frame taken without dither move to waveid,
        return skyline wavelengths

    indir : the directory of the ap1D (default: the exposures directory)
    """
    p={}
    p['APEXP']={}
    p['APEXP']['name']=[str(frame)]
    p['mjd'] = frame // 10000  + 55562
    p['waveid'] = str(waveid)
    if plugmap is None :
        p['platetype'] = 'sky'
    else :
        p['platetype'] = 'object'
        p['plugmap'] = plugmap
    p['telescope'] = telescope
    if telescope == 'lco25m' : inst = 'apogee-s'
    else : inst = 'apogee-n'
    p['apred_vers'] = vers
    p['instrument'] = inst
    return skycal(p,group=group,fpiid=fpiid,indir=indir)
    
def skywaves() :
    """ get skyline wavelengths from some particular frames, 16390029 and 22430033
    """
    linestr1 = getskywave(16930029,16680000,group=0,plugmap='8615-57255-02')
    pdb.set_trace()
    linestr2 = getskywave(22430033,20380000,group=18,plugmap='9050-57804-01')
    linestr=np.append(linestr1,linestr2)
    # derived wavelengths for sky lines (for adjusting airglow file initially)
    for line in set(linestr['wave']) :
        j=np.where(linestr['wave'] == line)[0]
        print(line,len(j),linestr['wave_found'][j].mean(),linestr['wave_found'][j].std())

def plotskywave(apred='r11',inst='apogee-n') :

    os.chdir(os.environ['APOGEE_REDUX']+'/'+apred+'/exposures/') 
    files = glob.glob(inst+'/*/a?1D-a*.fits')
    wfit=[]
    mjd=[]
    for file in files :
        print(file)
        a=fits.open(file)[0].header
        hist=a['HISTORY']
        for line in hist :
            if line.split()[0] == 'Wavelength' :
                wfit.append(line.split()[3:])
                mjd.append(a['JD-MID']-2400000.5)
    mjd=np.array(mjd)
    wfit=np.array(wfit).astype(float)
    fig,ax=plots.multi(1,4,hspace=0.001)
    plots.plotp(ax[0],mjd,wfit[:,0],yr=[-1.e-3,1.e-3],yt='slope')
    plots.plotp(ax[1],mjd,wfit[:,2],yr=[-5,5],yt='g')
    plots.plotp(ax[2],mjd,wfit[:,1]-wfit[:,2],yr=[-0.2,0.2],yt='r-g')
    plots.plotp(ax[3],mjd,wfit[:,3]-wfit[:,2],yr=[-0.2,0.2],yt='b-g')
    fig.savefig(inst+'.png')
        
def scalarDecorator(func):
    """Decorator to return scalar outputs for wave2pix and pix2wave
    """
    @wraps(func)
    def scalar_wrapper(*args,**kwargs):
        if np.array(args[0]).shape == ():
            scalarOut= True
            newargs= (np.array([args[0]]),)
            for ii in range(1,len(args)):
                newargs= newargs+(args[ii],)
            args= newargs
        else:
            scalarOut= False
        result= func(*args,**kwargs)
        if scalarOut:
            return result[0]
        else:
            return result
    return scalar_wrapper

#@scalarDecorator
#def wave2pix(wave,wave0) :
#    """ convert wavelength to pixel given wavelength array
#    Args :
#       wave(s) : wavelength(s) (\AA) to get pixel of
#       wave0 : array with wavelength as a function of pixel number 
#    Returns :
#       pixel(s) in the chip
#    """
#    pix0= np.arange(len(wave0))
#    # Need to sort into ascending order
#    sindx= np.argsort(wave0)
#    wave0= wave0[sindx]
#    pix0= pix0[sindx]
#    # Start from a linear baseline
#    baseline= np.polynomial.Polynomial.fit(wave0,pix0,1)
#    ip= interpolate.InterpolatedUnivariateSpline(wave0,pix0/baseline(wave0),k=3)
#    out= baseline(wave)*ip(wave)
#    # NaN for out of bounds
#    out[wave > wave0[-1]]= np.nan
#    out[wave < wave0[0]]= np.nan
#    return out
    
#@scalarDecorator
#def pix2wave(pix,wave0) :
#    """ convert pixel(s) to wavelength(s)
#    Args :
#       pix : pixel(s) to get wavelength at
#       wave0 : array with wavelength as a function of pixel number 
#    Returns :
#       wavelength(s) in \AA
#    """
#    pix0= np.arange(len(wave0))
#    # Need to sort into ascending order
#    sindx= np.argsort(pix0)
#    wave0= wave0[sindx]
#    pix0= pix0[sindx]
#    # Start from a linear baseline
#    baseline= np.polynomial.Polynomial.fit(pix0,wave0,1)
#    ip= interpolate.InterpolatedUnivariateSpline(pix0,wave0/baseline(pix0), k=3)
#    out= baseline(pix)*ip(pix)
#    # NaN for out of bounds
#    out[pix < 0]= np.nan
#    out[pix > 2047]= np.nan
#    return out


@scalarDecorator
def wave2pix(wave,wave0):
    pix0 = np.arange(len(wave0))
    # Ascending order
    if wave0[1] > wave0[0]:
        out = np.interp(wave, wave0, pix0, left=np.nan, right=np.nan)
    # Descending order
    else:
        out = np.interp(wave, wave0[::-1], pix0[::-1], left=np.nan, right=np.nan)
    return out

@scalarDecorator
def pix2wave(pix,wave0):
    pix0 = np.arange(len(wave0))
    # Ascending order
    if pix0[1] > pix0[0]:
        out = np.interp(pix, pix0, wave0, left=np.nan, right=np.nan)
    # Descending order
    else:
        out = np.interp(pix, pix0[::-1], wave0[::-1], pix0[::-1], left=np.nan, right=np.nan)
    return out


def compare(npoly=4,lco=False) :

    if lco :
        files=glob.glob('asWave-b-*.fits')
        out='apogee-s'
        root='lco'
    else :
        files=glob.glob('apWave-b-*0000.fits')
        out='apogee-n'
        root='apo'
    files.sort()
    dates=[]
    for file in files :
        dates.append(int(file.split('-')[2].replace('.fits',''))/10000)
    dates=np.array(dates)
    files=np.array(files)

    # wavelengths to compare solutions at
    w=np.arange(15160.,16900.)
    rows=np.arange(300.)
    x=np.arange(-1024-2048-150,1024+2048+150,25)
    x=np.arange(-1024-2048-150,1024+2048+150)
    grid=[]
    ytit=[]
    for year in range(-1,7) :
      if year == -1 :
          i1=55757-55562
          i2=99999
      else :
          i1 = 55757+year*365-55562
          i2 = i1+365
      j = np.where((dates >=i1) & (dates<=i2) & ((dates<2430) | (dates>2450)) )[0]
      print('year: ', year,i1,i2,len(j))
      maxgroup=20
      if len(j) > 0 :
        wave=np.zeros([len(x),len(j)])
        # in pix, store the global pixel corresponding to the range of wavelengths
        # this is better than looking at the wavelength comparison of different solutions, 
        # because if the chips have moved (shifted dither position), this is a constant
        # global pixel offset, but not a constant wavelength offset (because dispersion varies)
        pix=np.zeros([len(w[::50]),len(j)])
        pixraw=np.zeros([len(w[::50]),len(j)])
        chipa=np.zeros([300,len(j)*maxgroup])
        chipc=np.zeros([300,len(j)*maxgroup])
        chipafit=np.zeros([300,len(j)*maxgroup])
        chipcfit=np.zeros([300,len(j)*maxgroup])
        fig,ax=plots.multi(1,3)
        nfile=0
        noffset=0
        gdfiles=[]
        for ifile,file in enumerate(files[j]) :
            print(file)
            try :
              a=fits.open(file)[3].data
              wave[:,ifile]=np.polyval(a[0:npoly,150],x)
              pix[:,ifile]=wave2pix(w,wave[:,ifile])[::50]
              ngroup=fits.open(file)[0].header['NGROUP']
              for igroup in range(ngroup) :
                  chipa[:,noffset]=a[npoly+igroup*3]
                  # fit a lit to the chip offsets as a function of row, ignoring bad fits
                  gd = np.where(np.abs(a[npoly+igroup*3]) > 1)[0]
                  p=np.polyfit(rows[gd],a[npoly+igroup*3,gd],1)
                  chipafit[:,noffset]=p[0]*rows+p[1]
                  chipc[:,noffset]=a[npoly+2+igroup*3]
                  p=np.polyfit(rows[gd],a[npoly+2+igroup*3,gd],1)
                  chipcfit[:,noffset]=p[0]*rows+p[1]
                  noffset+=1
              nfile +=1
              gdfiles.append(file.split('.')[0].split('-')[2])
            except:
              pass
        # exclude bad/missing columns
        chipa=chipa[:,0:noffset]
        chipc=chipc[:,0:noffset]
        chipafit=chipafit[:,0:noffset]
        chipcfit=chipcfit[:,0:noffset]
        wave=wave[:,0:nfile]
        pix=pix[:,0:nfile]
        pixraw=pixraw[:,0:nfile]

        wmed = np.median(wave,axis=1)
        pmed = np.nanmedian(pix,axis=1)
        chipamed = np.median(chipafit,axis=1)
        chipcmed = np.median(chipcfit,axis=1)
        for ifile in range(nfile) :
            pix[:,ifile]-=pmed
            wave[:,ifile]-=wmed
            wave[:,ifile]-=np.median(wave[:,ifile])
            pixraw[:,ifile]=pix[:,ifile]
            pix[:,ifile]-=np.median(pix[:,ifile])
            plots.plotl(ax[0],x,wave[:,ifile],yr=[-0.5,0.5],xt='global pixel',yt=r'$\lambda-\lambda_{med}$')
        for ifile in range(noffset) :
            # to account for dither shifts, subtract median pixel for this solution
            # for chip gaps, get shift relative to median across all solutions
            chipa[:,ifile]-=chipamed
            chipc[:,ifile]-=chipcmed
            chipafit[:,ifile]-=chipamed
            chipcfit[:,ifile]-=chipcmed
            plots.plotl(ax[1],np.arange(300),chipa[:,ifile],yr=[-0.5,0.5],xt='Fiber',yt='chipa-chipamed')
            plots.plotl(ax[2],np.arange(300),chipc[:,ifile],yr=[-0.5,0.5],xt='Fiber',yt='chipc-chipcmed')
        if year < 0 : tit='All years'
        else : tit='Year: {:d}'.format(year)
        ytit.append(tit)
        name=root+'year{:1d}'.format(year)
        fig.savefig(name+'.png'.format(year))
        plt.close()
        t=tv.TV(aspect='auto')
        t.cmap='viridis'
        row=[name+'.png']
        names=['pixraw','pix','chipa','chipc','chipafit','chipcfit']
        for i,im in enumerate([pixraw,pix,chipa,chipc,chipafit,chipcfit]) :
            t.ax.cla()
            t.tv(im,min=-0.05,max=0.05)
            if i < 2 :
                for ifile,f in enumerate(gdfiles) :
                    t.ax.text(ifile+0.5,-1.,str(f),ha='right',rotation=90,fontsize=8)
            t.fig.suptitle(tit)
            t.fig.savefig(root+name+names[i]+'.png'.format(year))
            row.append(root+name+names[i]+'.png')
        plt.close()
        grid.append(row)
    html.htmltab(grid,file=out+'.html',ytitle=ytit)

def allplots() :
    """ Routine to put together master web page for summary plots from all years
    """ 

    # summary plots should be made in wavecal!
    fig,ax=plots.multi(1,4,hspace=0.001)
    cb_ax=fig.add_axes((0.9,0.72,0.03,0.15))
    cb_ax2=fig.add_axes((0.9,0.15,0.03,0.4))
    grid=[]
    ytit=[]
    for ical,cal in enumerate([2380000,5680000,9500000,13140000,16680000,20380000,24040000,22670000,24040000]) :
        if ical<7 :
            root='apWave-{:08d}'.format(cal)
        else :
            root='asWave-{:08d}'.format(cal)

        # read the fit parameters
        a = fits.open(root.replace('-','-b-')+'.fits'.format(cal))[3].data
        # get chip positions relative to median postion across all groups
        chipa=a[4:200:3,:]-np.median(a[4:200:3,:],axis=0)
        chipc=a[6:200:3,:]-np.median(a[6:200:3,:],axis=0)
        chipb=a[5:200:3,:]-np.median(a[5:200:3,:],axis=0)
        # image of chip b shifts
        aximage=ax[0].imshow(chipb,vmin=-2,vmax=2,cmap='viridis',interpolation='nearest',aspect='auto')
        ax[0].set_ylabel('chip loc')
        fig.colorbar(aximage,cax=cb_ax,orientation='vertical')

        # get chip b shift relative to median across all rows
        chipb=(chipb.T-np.median(chipb,axis=1)).T
        ax[1].imshow(chipb,vmin=-0.03,vmax=0.03,cmap='viridis',interpolation='nearest',aspect='auto')
        ax[1].set_ylabel('rel chip loc')
        # chip gaps 
        ax[2].imshow(chipa,vmin=-0.03,vmax=0.03,cmap='viridis',interpolation='nearest',aspect='auto')
        ax[2].set_ylabel('g-r gap')
        aximage=ax[3].imshow(chipc,vmin=-0.03,vmax=0.03,cmap='viridis',interpolation='nearest',aspect='auto')
        ax[3].set_xlabel('Row')
        ax[3].set_ylabel('b-g gap')
        fig.suptitle('{:08d}'.format(cal))
        fig.colorbar(aximage,cax=cb_ax2,orientation='vertical')
        fig.savefig('plots/'+root+'_sum.png'.format(cal))
        grid.append([root+'.png',root+'_chiploc.png',root+'_sum.png'])
        ytit.append(root)
        pdb.set_trace()
    html.htmltab(grid,file='plots/all.html',ytitle=ytit)

def gauss(x,a,x0,sig) :
    """ Evaluate Gaussian function 
    """
    return a/np.sqrt(2*np.pi)/sig*np.exp(-(x-x0)**2/2./sig**2)

def myerf(t) :
    """ Evaluate function that integrates Gaussian from -inf to t
    """
    neg = np.where(t<0.)[0]
    pos = np.where(t>=0.)[0]
    out = t*0.
    out[neg] = erfc(abs(t[neg]))/2.
    out[pos] = 0.5+erf(abs(t[pos]))/2.
    return out


def ditherplots(planfile,vers=None,inst=None) :
    """ Make HTML file for dither plots for a visit
    """
    p=yanny.yanny(planfile)
    dirname=os.path.dirname(planfile)

    if dirname == '' : dirname = '.'
    if inst is None : inst = p['instrument'].strip("'") if p.get('instrument') else 'apogee-n'
    if vers is None : vers = p['apred_vers'].strip("'") if p.get('apred_vers') else 'current'

    # set up file reader
    telescope = {'apogee-n':'apo25m','apogee-s':'lco25m'}[inst]
    observatory = telescope[0:3]
    load = apload.ApLoad(apred=vers,telescope=telescope,instrument=inst,verbose=False)

    grid = []
    for frame in p['APEXP']['name'] :
        grid.append(['../plots/skypixshift-'+frame+'-airglow.png',
                     '../plots/skypixshift-'+frame+'-airglow_wave.png',
                     '../plots/skydithershift-'+frame+'.png',
                     '../plots/dithershift-'+frame+'.gif'])
    html.htmltab(grid,file=dirname+'/html/shift.html')

def shape(w,title=None,out=None,figax=None) :
   
    if figax is None : fig,ax=plots.multi(1,3,hspace=0.001)
    else : fig,ax = figax
    x=np.arange(300)
    for ichip,chip in enumerate(chips) :
        for col in [50,55,1995,2000] :
            y=w[chip][2].data[:,col]-w[chip][2].data[:,1000]
            plots.plotl(ax[ichip],x,y-np.median(y),yr=[-0.2,0.2])
            plots.plotl(ax[ichip],x,y-np.median(y),yr=[-0.2,0.2])
    if title is not None: fig.suptitle(title)
    if out is not None :
        fig.savefig(out)
        plt.close()
    return fig,ax

def allshape() :
    grid=[]
    r11 = apload.ApLoad(apred='r11')
    for waveid in [2380000,5680000,9500000,13140000,16680000,20380000,24040000] :
        w=r11.apWave(waveid)
        out='plots/shape_{:08d}.png'.format(waveid)
        shape(w,title='{:08d}'.format(waveid),out=out)
        grid.append(['../'+out])
    r11.settelescope('lco25m')
    for waveid in [22670000,24040000] :
        w=r11.apWave(waveid)
        out='plots/shape_{:08d}.png'.format(waveid)
        shape(w,title='{:08d}'.format(waveid),out=out)
        grid.append(['../'+out])
    r8 = apload.ApLoad(apred='r8')
    for waveid in [2420038] :
        w=r8.apWave(waveid)
        out='plots/shape_{:08d}.png'.format(waveid)
        shape(w,title='{:08d}'.format(waveid),out=out)
        grid.append(['../'+out])
    html.htmltab(grid,file='html/shape.html')

def refine(oldpars,npoly=4,verbose=False):
    ''' Refine wavelength solution by averaging over groups, and smoothing over rows
    '''
    # Copy parameters so as not to replace
    allpars = copy.copy(oldpars)

    # Average the offsets for all of the groups. To do so, we first need to remove
    # the trends from the dither shifts, i.e. with a four-parameter fit of slope and chip offsets
    # Do this relative to first group
    nframes = (allpars.shape[0]-npoly)//3
    for iframe in range(1,nframes):
        design = np.zeros([900,4])
        y = np.zeros(900)
        # Offset of each chip relative to first frame
        for ichip in range(3):
            # Global slope with rows
            design[ichip*300+np.arange(300),0] = np.arange(300)
            design[ichip*300+np.arange(300),ichip+1] = 1.
            gd, = np.where(allpars[npoly+iframe*3+ichip,:] != 0.)
            y[ichip*300+np.arange(300)[gd]] = allpars[npoly+iframe*3+ichip,gd]-allpars[npoly+ichip,gd]
        # Reject bad fibers
        gd1, = np.where((np.abs(y) > 1.e-5) & (np.abs(y) < 200.))
        medy = np.median(y[gd1])
        sigy = dln.mad(y[gd1])
        gd, = np.where((np.abs(y) > 1.e-5) & (np.abs(y) < 200.) & (np.abs(y-medy) < 4*sigy)) 
        design = design[gd,:]
        y = y[gd]
        if verbose:
            print('Frame '+str(iframe)+': '+str(len(y)-len(gd))+'/'+str(len(y))+' are bad')
        # Solve and replace offsets with offsets adjusted to first group dither position
        try: 
            w = np.linalg.solve(np.dot(design.T,design), np.dot(design.T, y))
            for ichip in range(3) : 
                gd, = np.where(allpars[npoly+iframe*3+ichip,:] != 0.)
                allpars[npoly+iframe*3+ichip,gd] -= (w[0]*np.arange(300)[gd] + w[ichip+1])
        except:
            print('fit failed ....frame:',iframe)
            continue
            #pdb.set_trace()
    # Replace chip offsets of first group with average chip offsets
    # Then calculate wavelength array for all chips and rows/fibers with this fit
    # Also calculate smoothed wavelength array (across rows/fibers at each column). We will use this for a new fit
    waves = {}
    swaves = {}
    newwaves = {}
    x = np.zeros([3,2048])
    for ichip,chip in enumerate(chips): 
        # Loop over rows/fibers so we can do outlier-rejected mean
        x[0,:] = np.arange(2048)
        x[1,:] = ichip+1
        x[2,:] = 0
        waves[chip] = np.zeros([300,2048])
        swaves[chip] = np.zeros([300,2048])
        newwaves[chip] = np.zeros([300,2048])
        for row in range(300):
            y = allpars[4+ichip::3,row]
            # Skip missing groups
            y = y[np.where(y != 0.)[0]]
            # Reject outliers
            gd, = np.where(np.abs(y-np.median(y)) < 0.1)
            if len(gd) > 0: allpars[4+ichip,row] = np.mean(y[gd])
            waves[chip][row,:] = func_multi_poly(x,*allpars[:,row],npoly=npoly)
        # To reduce noise further, fit relative wavelengths across rows/fibers and use the fit values for smoothed array
        rows = np.arange(300)
        for col in range(2048):
            try:
                # Don't include bad rows! i.e. from missing fibers
                dwaves = waves[chip][:,col]-waves[chip][:,1024]
                gd1, = np.where( np.isfinite(dwaves) & (waves[chip][:,col] > 0.) )
                meddw = np.median(dwaves[gd1])
                sigdw = dln.mad(dwaves[gd1])
                # outlier rejection
                #  skip it when there is no scatter (e.g. the reference column 1024, where
                #  dwaves is identically 0), otherwise every row is rejected and the fit fails
                if sigdw > 0:
                    gd, = np.where( np.isfinite(dwaves) & (waves[chip][:,col] > 0.)  & (np.abs(dwaves-meddw) < 4*sigdw))
                else:
                    gd = gd1
                pfit = np.polyfit(rows[gd],waves[chip][gd,col]-waves[chip][gd,1024],3)
                swaves[chip][gd,col] = np.polyval(pfit,rows[gd]) + waves[chip][gd,1024]
            except:
                print('fit across rows failed, col: ',col)
                continue
                #pdb.set_trace()

    # Now refit the full wavelength solutions using swaves as input
    newpars = []
    for row in range(300):
        if allpars[4,row] == 0.: 
            # If this was a bad row before, keep it bad
            popt = pars*0.
            newpars.append(popt)
            continue

        x = np.zeros([3,2048*3])
        y = np.zeros([2048*3])
        for ichip,chip in enumerate(chips): 
            x[0,ichip*2048:(ichip+1)*2048] = np.arange(2048)
            x[1,ichip*2048:(ichip+1)*2048] = ichip+1
            x[2,ichip*2048:(ichip+1)*2048] = 0
            y[ichip*2048:(ichip+1)*2048] = swaves[chip][row,:]
        # We will fix the central chip position at 0, and allow wavelength to float
        pars = allpars[0:npoly+3,row]
        pars[npoly+1] = 0.
        bounds = ( np.zeros(len(pars))-np.inf, np.zeros(len(pars))+np.inf)
        bounds[0][npoly+1] = -1.e-7
        bounds[1][npoly+1] = 1.e-7
        gd, = np.where((y>1.5e4) & (y<1.8e4))
        if len(gd)>0:
            try:
                popt,pcov = curve_fit(func_multi_poly,x[:,gd],y[gd],p0=pars,bounds=bounds)
            except:
                print('Solution failed for row: ', row)
                #pdb.set_trace()
                popt = pars*0.
        else:
            print('no good lines for row: ',row)
            popt = pars*0.
        newpars.append(popt)
        # Calculate wavelength arrays from refined solution
        x = np.zeros([3,2048])
        for ichip,chip in enumerate(chips): 
            x[0,:] = np.arange(2048)
            x[1,:] = ichip+1
            x[2,:] = 0
            newwaves[chip][row,:] = func_multi_poly(x,*popt,npoly=npoly)
    # Return new parameters and wavelength array
    return np.array(newpars).T,newwaves
    
