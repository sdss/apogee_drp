#!/usr/bin/env python

"""CAL.PY - APOGEE Calibration Software

Legacy: nothing in the pipeline imports this module.  It is an
earlier port kept for reference; use :func:`apogee_drp.apred.cal.makecal.makecal` (and :mod:`apogee_drp.apred.cal.index` for ``readcal``/``getcal``/``getnums``)
instead.
"""

from __future__ import print_function

__authors__ = 'David Nidever <dnidever@montana.edu>'
__version__ = '20200918'  # yyyymmdd                                                                                                                           

import os
import numpy as np
#import warnings
#from astropy.io import fits
from astropy.table import Table
from dlnpyutils import utils as dln
from collections import OrderedDict


def loadcaltype(lines,caltype,dt):
   """ A small helper function for readcal(). """
   # Add a space at the end to make sure we are getting the right calibration type
   # e.g., "persist" and not "persistmodel"
   gd,ngd = dln.where(lines.find(caltype+' ') == 0)
   cat = None
   if ngd>0:
      cat = np.zeros(ngd,dtype=dt)
      for i in range(ngd):
         dum = lines[gd[i]].split()
         for j,n in enumerate(cat.dtype.names):
            cat[n][i] = dum[j+1]
   return cat

def getnums(numlist):
   """
   parses a string with file names into array of file numbers
       aaa-bbb      parses to list of numbers bewteen aaa and bbb (e.g., for consecutive frames)
       aaa,bbb,ccc  parses to list of aaa bbb ccc (e.g. for non-consecutive frames)
       aaa          parses to aaa (e.g., for single frames)
   """

   if numlist is None:
      return numlist

   if type(numlist) is not str:
      if np.array(numlist).ndim==1:
         numlist = numlist[0]

   nums = []
   if numlist.find(',')>-1:
      names = numlist.split(',')
   else:
      names = [numlist]
   # Loop over comma-separated list
   for i in range(len(names)):
      if names[i].find('-')>-1:
         els = names[i].split('-')
         ims = np.arange(int(els[0]),int(els[1])+1).tolist()
      else:
         ims = [int(names[i])]
      nums += ims

   return nums


def readcal(calfile):
    """
    This reads all of the information from a master calibration index and returns
    it in a dictionary where each calibration type has a structured arrays that
    can be accessed by the calibration name (e.g. 'dark').
    """

    if os.path.exists(calfile) == False:
        raise ValueError(calfile+' NOT FOUND')
    lines = dln.readlines(calfile)
    lines = np.char.array(lines)
    # Get rid of comment and blank lines
    gd,ngd = dln.where(( lines.find('#') != 0) & (lines=='')==False )
    if ngd==0:
        raise ValueError('No good calibration lines')
    lines = lines[gd]

    # Initialize calibration dictionary
    caldict = OrderedDict()
    dtdict = OrderedDict()

    # -- Sparsegrid MJD list ---
    # 1  59715 60233  59715,60111,60233
    dtdict['sparsegrid'] = np.dtype([('id','U30'),('mjd1',int),('mjd2',int),('mjds','U1000')])
    
    # -- Darks --
    #  mjd1, mjd2, name, frames
    #  dark       55600 56860 12910009 12910009-12910037
    #  dark       56861 99999 15640003 15640003-15640021
    dtdict['dark'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('frames','U100')])

    # -- Flats --
    #  mjd1, mjd2, name, frames, nrep, dithered
    #  flat       99999 55761 01380106 1380106-1380134 1 1
    #  flat       99999 99999 02410013 2410013-2410022 1 0
    dtdict['flat'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('frames','U100'),
                               ('nrep',int),('dithered',int)])
    # -- Sparse --
    #  mjd1, mjd2, name, frames, darkframes, dmax, maxread
    #  sparse     55600 55761 01590015 1590015-1590024  0                   21  30,30,20
    #  sparse     55797 99999 02410059 2410059-2410068  2410058,2410069     21  30,30,20
    dtdict['sparse'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('frames','U100'),
                                 ('darkframes','U100'),('dmax',int),('maxread','U100')])
    # -- ModelPSF --
    # modelpsf start end   name      sparse    psf
    # modelpsf   59549 99999 39870034  39870034  39870034
    dtdict['modelpsf'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('sparse','U100'),
                                   ('psf','U100')])
    # -- Fiber --
    #  mjd1, mjd2, name
    #  fiber      55600 55761 01970078
    #  fiber      55797 56860 02410024
    dtdict['fiber'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50')])

    # -- Badfiber --
    #  mjd1, mjd2, frames
    #  badfiber   55600 57008   0
    #  badfiber   57009 57177   195
    dtdict['badfiber'] = np.dtype([('mjd1',int),('mjd2',int),('name','U100')])

    # -- Fixfiber --
    #  mjd1, mjd2, name
    #  fixfiber   56764 56773   1
    #  fixfiber   58038 58046   2
    dtdict['fixfiber'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50')])

    # -- q3fix --
    #  mjd1, mjd2, name
    #  q3fix      56930 57600   1
    #  q3fix      59146 99999   1
    dtdict['q3fix'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50')])

    # -- Wave --
    #  mjd1, mjd2, name, frames, psfid
    #  wave       55699 55699 01370096 1370096,1370099  1370098
    #  wave       55700 55700 01380079 1380079          1380081
    dtdict['wave'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('frames','U100'),
                               ('psfid',int)])
    # -- Multiwave --
    #  mjd1, mjd2, name, frames
    #  multiwave 55800 56130 2380000  02390007,02390008,02500007
    #  multiwave 56130 56512 5680000  05870007,05870008,05870018,05870019
    dtdict['multiwave'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('frames','U1000')])
    
    # -- LSF --
    #  mjd1, mjd2, name, frames, psfid
    #  lsf 55800 56130 03430016 03430016 03430020
    #  lsf 56130 56512 07510018 07510018 07510022
    dtdict['lsf'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('frames','U100'),
                               ('psfid',int)])
    # -- Det --
    #  mjd1, mjd2, name, linid
    #  det        99999 99999 55640     0
    #  det        55600 56860 11870003 11870003
    dtdict['det'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('linid',int)])
    # -- BPM --
    #  mjd1, mjd2, name, darkid, flatid
    #  bpm        99999 99999 05560001 5560001  4750009
    #  bpm        55600 56860 12910009 12910009 4750009
    dtdict['bpm'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('darkid',int),
                              ('flatid',int)])
    # -- Littrow --
    #  mjd1, mjd2, name, psfid
    #  littrow    55600 56860 06670109 6670109
    #  littrow    56861 99999 13400052 13400052
    dtdict['littrow'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('psfid',int)])
    # -- Persist --
    #  mjd1, mjd2, name, darkid, flatid, thresh
    #  persist    55600 56860 04680019 4680019 4680018 0.03
    #  persist    56861 99999 13400061 13400061 13400060 0.03
    dtdict['persist'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('darkid',int),
                                  ('flatid',int),('thresh',float)])
    # -- Persistmodel --
    #  mjd1, mjd2, name
    #  persistmodel    55600 56860 57184
    #  persistmodel    56861 99999 0
    dtdict['persistmodel'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50')])
    # -- Response --
    #  mjd1, mjd2, name, fluxid, psfid, temp
    #  response   55600 99999  0  0   0 0
    dtdict['response'] = np.dtype([('mjd1',int),('mjd2',int),('name','U50'),('fluxid',int),
                                   ('psfid',int),('temp',float)])
    # Readnoise
    #  frame1, frame2
    #  rn 1380094 1380095
    #  rn 1380102 1380103
    #dtdict['rn'] = np.dtype([('frame1',int),('frame2',int)])
    # Gain
    #  frame1, frame2
    #dtdict['gain'] = np.dtype([('frame1',int),('frame2',int)])
    # READNOISE and GAIN lines are NOT used

    # Load the data
    for caltype in dtdict.keys():
       cat = loadcaltype(lines,caltype,dtdict[caltype])
       caldict[caltype.strip()] = cat

    return caldict


def parsecaldict(caldict,mjd,verbose=True):
    """ Small helper function for getcal() to select the entry in a calibration
    dictionary that is valid for a MJD."""
    gd,ngd = dln.where( (mjd >= caldict['mjd1']) & (mjd <= caldict['mjd2']) )
    if ngd>0:
       if ngd>1:
          gd = gd[-1]
          if verbose:
             print('Multiple cal products found for mjd '+str(mjd)+' will use last: '+caldict['name'][gd])
       return caldict['name'][gd]
    else:
       return None


def getcal(calfile,mjd,verbose=True):
    """ Return the needed calibration products for a given night."""

    #caldir = os.environ['APOGEE_DRP_DIR']+'/data/cal/'
    #calfile = caldir+'apogee-n.par'

    # Read in the master calibration index
    allcaldict = readcal(calfile)
    
    # Loop over the calibration types and get the ones we need
    caldict = OrderedDict()
    for caltype in allcaldict.keys():
       if allcaldict[caltype] is not None and caltype != 'sparsegrid':
          val = parsecaldict(allcaldict[caltype],mjd,verbose=verbose)
          if (caltype=='fixfiber') or (caltype=='badfiber'):
             val = getnums(val)  # expand list
          if type(val) is np.ndarray:
             if len(val)==1: val=val[0]
          if type(val) is list:
             if len(val)==1: val=val[0]
          caldict[caltype] = val
       else:
          caldict[caltype] = None
          
    return caldict


def mkcal():
    """ This makes a particular calibration file."""

def mkdet():
   #ret = subprocess.call(["idl","-e","mkdet,"])
   """Placeholder for the IDL MKDET wrapper (not implemented)."""
   pass

def mkbpm():
   """Placeholder for the IDL MKBPM wrapper (not implemented)."""
   pass

def mkdark():
   """Placeholder for the IDL MKDARK wrapper (not implemented)."""
   pass

def mkflat():
   """Placeholder for the IDL MKFLAT wrapper (not implemented)."""
   pass

def mkwave():
   """Placeholder for the IDL MKWAVE wrapper (not implemented)."""
   pass

def mkmultiwave():
   """Placeholder for the IDL MKMULTIWAVE wrapper (not implemented)."""
   pass

def mklittrow():
   """Placeholder for the IDL MKLITTROW wrapper (not implemented)."""
   pass

def mklinearity():
   """Placeholder for the IDL MKLINEARITY wrapper (not implemented)."""
   pass

def mklsf():
   """Placeholder for the IDL MKLSF wrapper (not implemented)."""
   pass

def mkpersist():
   """Placeholder for the IDL MKPERSIST wrapper (not implemented)."""
   pass

def mkflux():
   """Placeholder for the IDL MKFLUX wrapper (not implemented)."""
   pass
