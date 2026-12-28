"""Read the master calibration file and pick a night's calibrations.

The master calibration files, ``$APOGEE_DRP_DIR/data/cal/apogee-n.par``
(APO) and ``apogee-s.par`` (LCO), list every master calibration (darks,
flats, sparse PSFs, LSFs, BPMs, ...) with the range of MJDs it is used for.
This module is the Python version of the IDL ``readcal``, ``getcal`` and
``readcalstr`` routines:

1. :func:`readcal` reads the whole file into one table per calibration
   type.
2. :func:`getcal` picks, for each type, the calibration valid on one MJD
   (the last matching line wins).
3. :func:`readcalstr` does the same pick on one table already read.
4. :func:`getnums` expands the frame lists of the file
   (``"1000-1003,1010"``) into frame numbers.

The planning code (``plan/``), :mod:`apogee_drp.apred.makecal` and
:mod:`apogee_drp.apred.cal.dependencies` all use it.  It imports nothing
from the calibration builders, so it is quick to import.
"""

from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np
from dlnpyutils import utils as dln

__all__ = ["getcal", "getnums", "readcal", "readcalstr"]


# ----------------------------------------------------------------------
# 1) Read the file
# ----------------------------------------------------------------------

def loadcaltype(lines,caltype,dt):
   """Rows of one calibration type (helper for readcal)."""
   # Add a space at the end to make sure we are getting the right calibration type
   # e.g., "persist" and not "persistmodel"
   gd,ngd = dln.where(lines.find(caltype+' ') == 0)
   cat = None
   if ngd>0:
      cat = np.zeros(ngd,dtype=dt)
      for i in range(ngd):
         dum = lines[gd[i]].split()
         for j,n in enumerate(cat.dtype.names):
            if j+1 < len(dum):   # optional trailing columns (e.g. fiber yshift)
               cat[n][i] = dum[j+1]
   return cat


def readcal(calfile):
    """Read a master calibration file into one table per calibration type.

    The master calibration file (e.g. ``$APOGEE_DRP_DIR/data/cal/
    apogee-n.par`` for APO, ``apogee-s.par`` for LCO) lists every master
    calibration and the MJD range it applies to, one per line, e.g.::

        dark   56861 99999 15640003 15640003-15640021
        flat   99999 99999 02410013 2410013-2410022 1 0
        bpm    55600 56860 12910009 12910009 4750009

    The first word is the calibration type, followed by the first and last
    MJD it is valid for (``mjd1``, ``mjd2``), its name/ID and type-specific
    columns.  Lines starting with ``#`` and blank lines are skipped.  This
    reads the file with :func:`readcal`.

    Parameters
    ----------
    calfile : str
        Path of the master calibration file.

    Returns
    -------
    caldict : OrderedDict of str to numpy structured array or None
        One entry per calibration type: ``sparsegrid``, ``dark``,
        ``flat``, ``sparse``, ``modelpsf``, ``fiber``, ``badfiber``,
        ``fixfiber``, ``q3fix``, ``wave``, ``multiwave``, ``lsf``,
        ``det``, ``bpm``, ``littrow``, ``persist``, ``persistmodel`` and
        ``response``.  Every table has ``mjd1``, ``mjd2`` and (except
        ``sparsegrid``) ``name`` fields, plus the type's own columns, e.g.
        ``frames`` (a frame list string for :func:`getnums`) for darks and
        flats, ``darkid``/``flatid`` for bpm and persist, ``psfid`` for
        wave, lsf and littrow, ``yshift`` for fiber.  A type with no lines
        in the file is None.

    Raises
    ------
    ValueError
        If the file does not exist or has no calibration lines.

    See Also
    --------
    getcal : Pick the calibrations valid for one MJD.

    Examples
    --------
    >>> import os
    >>> from apogee_drp.apred.cal.index import readcal
    >>> cal = readcal(os.path.expandvars("$APOGEE_DRP_DIR/data/cal/apogee-n.par"))
    >>> cal["dark"]["name"][-1], cal["dark"]["frames"][-1]
    ('53540002', '53540002-53540016,53550002-53550016')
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
    dtdict['sparsegrid'] = np.dtype([('id',str,30),('mjd1',int),('mjd2',int),('mjds',str,1000)])
    
    # -- Darks --
    #  mjd1, mjd2, name, frames
    #  dark       55600 56860 12910009 12910009-12910037
    #  dark       56861 99999 15640003 15640003-15640021
    dtdict['dark'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('frames',str,100)])

    # -- Flats --
    #  mjd1, mjd2, name, frames, nrep, dithered
    #  flat       99999 55761 01380106 1380106-1380134 1 1
    #  flat       99999 99999 02410013 2410013-2410022 1 0
    dtdict['flat'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('frames',str,100),
                               ('nrep',int),('dithered',int)])
    # -- Sparse --
    #  mjd1, mjd2, name, frames, darkframes, dmax, maxread
    #  sparse     55600 55761 01590015 1590015-1590024  0                   21  30,30,20
    #  sparse     55797 99999 02410059 2410059-2410068  2410058,2410069     21  30,30,20
    dtdict['sparse'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('frames',str,100),
                                 ('darkframes',str,100),('dmax',int),('maxread',str,100)])
    # -- ModelPSF --
    # modelpsf start end   name      sparse    psf
    # modelpsf   59549 99999 39870034  39870034  39870034
    dtdict['modelpsf'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('sparse',str,100),
                                   ('psf',str,100)])
    # -- Fiber --
    #  mjd1, mjd2, name, yshift (optional; scalar or [a,b,c] per chip)
    #  fiber      55600 55761 01970078 0.0
    #  fiber      60900 99999 53920003 [1.6,2.4,2.4]
    dtdict['fiber'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('yshift',str,50)])

    # -- Badfiber --
    #  mjd1, mjd2, frames
    #  badfiber   55600 57008   0
    #  badfiber   57009 57177   195
    dtdict['badfiber'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,100)])

    # -- Fixfiber --
    #  mjd1, mjd2, name
    #  fixfiber   56764 56773   1
    #  fixfiber   58038 58046   2
    dtdict['fixfiber'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50)])

    # -- q3fix --
    #  mjd1, mjd2, name
    #  q3fix      56930 57600   1
    #  q3fix      59146 99999   1
    dtdict['q3fix'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50)])

    # -- Wave --
    #  mjd1, mjd2, name, frames, psfid
    #  wave       55699 55699 01370096 1370096,1370099  1370098
    #  wave       55700 55700 01380079 1380079          1380081
    dtdict['wave'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('frames',str,100),
                               ('psfid',int)])
    # -- Multiwave --
    #  mjd1, mjd2, name, frames
    #  multiwave 55800 56130 2380000  02390007,02390008,02500007
    #  multiwave 56130 56512 5680000  05870007,05870008,05870018,05870019
    dtdict['multiwave'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('frames',str,1000)])
    
    # -- LSF --
    #  mjd1, mjd2, name, frames, psfid[, fpiid]
    #  lsf 55800 56130 03430016 03430016 03430020
    #  lsf 56130 56512 07510018 07510018 07510022
    #  lsf 60916 99999 53780015 53780015 53780002 53780008
    #  fpiid (optional): FPI exposure for the joint airglow+FPI fit; 0 or
    #  missing means airglow lines only.
    dtdict['lsf'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('frames',str,100),
                               ('psfid',int),('fpiid',int)])
    # -- Det --
    #  mjd1, mjd2, name, linid
    #  det        99999 99999 55640     0
    #  det        55600 56860 11870003 11870003
    dtdict['det'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('linid',int)])
    # -- BPM --
    #  mjd1, mjd2, name, darkid, flatid
    #  bpm        99999 99999 05560001 5560001  4750009
    #  bpm        55600 56860 12910009 12910009 4750009
    dtdict['bpm'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('darkid',int),
                              ('flatid',int)])
    # -- Littrow --
    #  mjd1, mjd2, name, psfid
    #  littrow    55600 56860 06670109 6670109
    #  littrow    56861 99999 13400052 13400052
    dtdict['littrow'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('psfid',int)])
    # -- Persist --
    #  mjd1, mjd2, name, darkid, flatid, thresh
    #  persist    55600 56860 04680019 4680019 4680018 0.03
    #  persist    56861 99999 13400061 13400061 13400060 0.03
    dtdict['persist'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('darkid',int),
                                  ('flatid',int),('thresh',float)])
    # -- Persistmodel --
    #  mjd1, mjd2, name
    #  persistmodel    55600 56860 57184
    #  persistmodel    56861 99999 0
    dtdict['persistmodel'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50)])
    # -- Response --
    #  mjd1, mjd2, name, fluxid, psfid, temp
    #  response   55600 99999  0  0   0 0
    dtdict['response'] = np.dtype([('mjd1',int),('mjd2',int),('name',str,50),('fluxid',int),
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


# ----------------------------------------------------------------------
# 2) Pick the calibrations valid on one MJD
# ----------------------------------------------------------------------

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
    """Return the ID of each calibration type to use for one night.

    For every calibration type in the master calibration file, select the
    row(s) whose MJD range ``mjd1 <= mjd <= mjd2`` contains ``mjd``.  If
    several rows match, the last one in the file wins (printing a note if
    ``verbose``).  This is how the pipeline decides, for example, which
    dark, flat, BPM, sparse PSF and LSF to use for the exposures of a night.

    Parameters
    ----------
    calfile : str
        Path of the master calibration file (see :func:`readcal`).  The
        file is read again on every call.
    mjd : int
        The MJD (SJD at APO/LCO) of the night.
    verbose : bool, optional
        Print a note when more than one row matches.  Default True.

    Returns
    -------
    caldict : OrderedDict of str to str, list or None
        Calibration type to the ``name`` of the matching row, as a string
        (e.g. ``{"dark": "15640003", "flat": "02410013", ...}``).  None if
        no row matches.  ``badfiber`` and ``fixfiber`` are expanded with
        :func:`getnums` into fiber numbers.  ``sparsegrid`` is always None.

    See Also
    --------
    readcal : Read all rows of the file.
    readcalstr : The same selection on one table, returning an int.

    Examples
    --------
    >>> import os
    >>> from apogee_drp.apred.cal.index import getcal
    >>> calfile = os.path.expandvars("$APOGEE_DRP_DIR/data/cal/apogee-n.par")
    >>> cals = getcal(calfile, 61377)
    Multiple cal products found for mjd 61377 will use last: 53550048
    >>> cals["dark"], cals["bpm"], cals["lsf"]
    ('53540002', '53540002', '53780015')
    """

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


def readcalstr(records, mjd, *, verbose=True):
    """Return the name of the calibration valid at ``mjd`` from one table.

    Python version of IDL ``readcalstr``.  Same selection as
    :func:`getcal` but on a single table: the last row with
    ``mjd1 <= mjd <= mjd2`` wins, and the name is converted to an int when
    possible.

    Parameters
    ----------
    records : numpy structured array or None
        One calibration table from :func:`readcal`, e.g.
        ``readcal(calfile)["dark"]``.  Must have ``mjd1``, ``mjd2`` and
        ``name`` fields.
    mjd : int
        MJD to look up.
    verbose : bool, optional, keyword-only
        Print a note when more than one row matches.  Default True.

    Returns
    -------
    name : int, str or 0
        The ``name`` of the selected row, with surrounding spaces removed:
        an int if it is all digits, otherwise a str.  0 if ``records`` is
        empty or no row covers ``mjd`` (the IDL convention for "none").

    Raises
    ------
    ValueError
        If ``records`` is missing the ``mjd1``, ``mjd2`` or ``name`` field.

    Examples
    --------
    >>> import numpy as np
    >>> rows = np.array([(55600, 56860, "12910009"), (56861, 99999, "15640003")],
    ...                 dtype=[("mjd1", int), ("mjd2", int), ("name", "U20")])
    >>> readcalstr(rows, 61377)
    15640003
    >>> readcalstr(rows, 50000)
    0
    """
    if records is None or len(records) == 0:
        return 0
    names = records.dtype.names
    if names is None or not {"mjd1", "mjd2", "name"}.issubset(names):
        raise ValueError("records must have mjd1, mjd2, and name fields")
    selected = np.flatnonzero(
        (mjd >= records["mjd1"]) & (mjd <= records["mjd2"])
    )
    if selected.size == 0:
        return 0
    index = int(selected[-1])
    value = records["name"][index]
    if selected.size > 1 and verbose:
        print(
            f"Multiple cal products found for mjd {mjd}; "
            f"will use last: {value}"
        )
    if isinstance(value, bytes):
        value = value.decode().strip()
    if isinstance(value, str):
        value = value.strip()
        try:
            return int(value)
        except ValueError:
            return value
    return value.item() if isinstance(value, np.generic) else value


# ----------------------------------------------------------------------
# 3) Frame lists
# ----------------------------------------------------------------------

def getnums(numlist):
   """Expand a frame list string such as ``"1000-1003,1010"`` into numbers.

   This is the format of the ``frames`` columns in the master calibration
   file.  Comma-separated items are kept in order, and an item
   ``aaa-bbb`` becomes every integer from aaa to bbb inclusive.

   Parameters
   ----------
   numlist : str, sequence of str, or None
       The frame list.  If a 1-element list or array is given, its first
       element is used.  No spaces are allowed around the separators.

   Returns
   -------
   nums : list of int or None
       The frame numbers, or None if ``numlist`` is None.

   Raises
   ------
   ValueError
       If an item is not an integer or an ``int-int`` range.

   Examples
   --------
   >>> getnums("15640003-15640006,15640010")
   [15640003, 15640004, 15640005, 15640006, 15640010]
   >>> getnums("2410058")
   [2410058]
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
