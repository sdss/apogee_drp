"""
Get catalogdb and targetdb information for sources.

The queries work on both the SDSS-5 (sdss5db) and SDSS-6 (sdss6db) database
layouts, which differ in two ways:

1. targetdb: in SDSS-5, ``targetdb.target`` has a ``pk`` and
   ``carton_to_target`` points at it with ``target_pk``.  In SDSS-6,
   ``target`` has no ``pk`` and ``carton_to_target`` carries the
   ``catalogid`` itself.
2. catalogdb: SDSS-5 has ``catalogdb.sdss_id_stacked`` (one row per sdss_id,
   with its v21/v25/v31 catalogids and a q3c index on its position).
   SDSS-6 has only ``catalogdb.sdss_id_flat`` (one row per catalogid), and
   its position index is on ``catalogdb.catalog``.

:func:`dblayout` finds out which layout the connected database has, once per
database, and the queries below pick their SQL from it.
"""
import numpy as np
from dlnpyutils import utils as dln
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.table import Table,vstack,hstack
from astropy.time import Time
from sdss_semaphore.targeting import TargetingFlags
import traceback
import apogee_drp
from . import apogeedb
from ..utils import apload

# Layouts already looked up, keyed by database name
_LAYOUTS = {}


def dblayout(db=None):
    """
    Find out which targetdb/catalogdb layout the pipeline's database has.

    The answer is looked up once per database name and cached.

    Parameters
    ----------
    db : DBSession, optional
        An open session to use.  If None, a session is opened (and closed)
        just for this lookup.

    Returns
    -------
    layout : dict
        ``target_pk`` : bool
            True if ``targetdb.target`` has a ``pk`` column and
            ``carton_to_target`` joins to it with ``target_pk`` (SDSS-5);
            False if ``carton_to_target`` joins on ``catalogid`` (SDSS-6).
        ``sdss_id_stacked`` : bool
            True if ``catalogdb.sdss_id_stacked`` exists (SDSS-5).

    Examples
    --------
    >>> dblayout()                                 # doctest: +SKIP
    {'target_pk': False, 'sdss_id_stacked': False}  # sdss6db
    """
    name = apogee_drp.database_name()
    if name in _LAYOUTS:
        return _LAYOUTS[name]
    session = db if db is not None else apogeedb.DBSession()
    sql = ("select "
           "exists(select 1 from information_schema.columns where table_schema='targetdb' "
           "and table_name='target' and column_name='pk') as target_pk, "
           "exists(select 1 from information_schema.tables where table_schema='catalogdb' "
           "and table_name='sdss_id_stacked') as sdss_id_stacked")
    res = session.query(sql=sql, fmt='list')
    if db is None:
        session.close()
    # fmt='list' gives the column names first, then the one row
    row = res[-1]
    layout = {'target_pk': bool(row[0]), 'sdss_id_stacked': bool(row[1])}
    _LAYOUTS[name] = layout
    return layout


def target_join(target='t', c2t='ct', db=None):
    """
    The join condition between targetdb.target and targetdb.carton_to_target.

    Parameters
    ----------
    target : str, optional
        Alias of ``targetdb.target`` in the query.  Default 't'.
    c2t : str, optional
        Alias of ``targetdb.carton_to_target`` in the query.  Default 'ct'.
    db : DBSession, optional
        An open session for :func:`dblayout`.

    Returns
    -------
    condition : str
        ``"t.pk = ct.target_pk"`` for the SDSS-5 layout, or
        ``"t.catalogid = ct.catalogid"`` for the SDSS-6 layout.
    """
    if dblayout(db)['target_pk']:
        return target+'.pk = '+c2t+'.target_pk'
    return target+'.catalogid = '+c2t+'.catalogid'


def getxmatchids(sdssid):
    """
    Get all of the crossmatched IDs from catalogdb.sdss_id_to_catalog.
    This follows all the paths to the main catalogs.
    """
    # This returns 2MASS, Gaia DR2, Gaia DR3 and Tycho_v8 IDs
    
    db = apogeedb.DBSession()
    if dln.size(sdssid)==1:
        tomatch = "="+str(np.atleast_1d(sdssid)[0])
    else:
        tomatch = " in ("+','.join(np.char.array(sdssid).astype(str))+")"
    #sql = "select sdss_id,"+\
    #      "STRING_AGG(distinct catalogid::text,',') as catalogids,"+\
    #      "STRING_AGG(distinct version_id::text,',') as version_ids,"+\
    #      "STRING_AGG(distinct lead::text,',') as leads,"+\
    #      "STRING_AGG(distinct gaia_dr3_source__source_id::text,',') as gaia_dr3_source_id,"+\
    #      "STRING_AGG(distinct gaia_dr2_source__source_id::text,',') as gaia_dr2_source_id,"+\
    #      "STRING_AGG(distinct tic_v8__id::text,',') as tic_v8_id,"+\
    #      "STRING_AGG(distinct twomass_psc__pts_key::text,',') as twomass_psc_pts_key "+\
    #      "from catalogdb.sdss_id_to_catalog "+\
    #      "where sdss_id"+tomatch+" "+\
    #      "group by sdss_id"
    sql = "select sdss_id,"+\
          "catalogid::text,version_id::text,lead,"+\
          "gaia_dr3_source__source_id::text as gaia_dr3_source_id,"+\
          "gaia_dr2_source__source_id::text as gaia_dr2_source_id,"+\
          "tic_v8__id::text as tic_v8_id,"+\
          "twomass_psc__pts_key::text as twomass_psc_pts_key "+\
          "from catalogdb.sdss_id_to_catalog "+\
          "where sdss_id"+tomatch

    res = db.query(sql=sql,fmt='table')
    db.close()
    
    # The results from the query will be out of order and
    # might be missing some rows
    # and have duplicates
    data = Table(np.zeros(len(sdssid),dtype=res.dtype))
    data['lead'] = np.zeros(len(data),(str,50))  # extend "lead" column
    index = dln.create_index(res['sdss_id'])
    _,ind1,ind2 = np.intersect1d(sdssid,index['value'],return_indices=True) 
    # No results, return empty table
    if len(ind1)==0:
        return data

    # Get unique results for each sdss_id
    for i in range(len(ind1)):
        dind = ind1[i]   # index in data
        iind = ind2[i]   # index in "index"
        ind = index['index'][index['lo'][iind]:index['hi'][iind]+1]
        nind = len(ind)
        res1 = res[ind]
        # Reverse sort by version_id
        if nind>1:
            si = np.argsort(res1['version_id'])[::-1]
            res1 = res1[si]
        # Use the latest version
        for c in res.colnames:
            data[c][dind] = res1[c][0]        
        # No 2MASS information yet, use first non-zero value
        if data['twomass_psc_pts_key'][dind]=='':
            tind, = np.where(res1['twomass_psc_pts_key'] != '')
            if len(tind)>0:
                data['twomass_psc_pts_key'][dind] = res1['twomass_psc_pts_key'][tind[0]]
                data['lead'][dind] = ','.join([data['lead'][dind],res1['lead'][tind[0]]])
    
    return data

def getcatalog(catalogid):
    """ Get information from catalogdb.catalog."""

    catid = np.atleast_1d(catalogid).tolist()    
    db = apogeedb.DBSession()
    sql = 'select * from catalogdb.catalog where catalogid in ('
    sql += ','.join(np.char.array(catid).astype(str))+')'
    res = db.query(sql=sql,fmt='table')
    db.close()

    if len(res)==0:
        return []
    
    data = Table(np.zeros(len(catid),dtype=res.dtype))
    data['catalogid'] = catid
    _,ind1,ind2 = np.intersect1d(catid,res['catalogid'],
                                 return_indices=True)
    if len(ind1)==0:
        return data
    for c in res.colnames:
        data[c][ind1] = res[c][ind2]

    return data

def getsdssid(catalogid):
    """
    Get the sdss_id (and its coordinates) of catalogids.

    Parameters
    ----------
    catalogid : int or list of int
        catalogids, of any catalog version.

    Returns
    -------
    data : astropy Table or list
        One row per input catalogid, in the input order (zeros where a
        catalogid has no sdss_id), with ``sdss_id``, ``ra_sdss_id``,
        ``dec_sdss_id``, ``catalogid`` and ``version_id``.  With the SDSS-5
        layout it also has the ``sdss_id_stacked`` columns (``catalogid21``,
        ``catalogid25``, ``catalogid31``, ``last_updated``).  An empty list
        if none of them has an sdss_id.
    """
    db = apogeedb.DBSession()

    # Only returns unique catalogid values
    # i.e. if there are duplicates in catalogid, then the number of elements
    # in the returned results will not match the number in catalogid
    #tp = SDSS_ID_flat.select(SDSS_ID_flat.catalogid, SDSS_ID_flat.sdss_id)\
    #                 .where(SDSS_ID_flat.catalogid.in_(catalogid)).dicts()

    if dblayout(db)['sdss_id_stacked']:
        # SDSS-5: sdss_id_stacked adds the v21/v25/v31 catalogids
        sql = 'select s.*,f.catalogid,f.version_id from catalogdb.sdss_id_flat as f'
        sql += ' join catalogdb.sdss_id_stacked as s on f.sdss_id=s.sdss_id where f.catalogid'
    else:
        # SDSS-6: sdss_id_flat alone has the sdss_id and its coordinates
        sql = 'select f.sdss_id,f.ra_sdss_id,f.dec_sdss_id,f.catalogid,f.version_id'
        sql += ' from catalogdb.sdss_id_flat as f where f.catalogid'
    catalogid = np.atleast_1d(catalogid).tolist()
    # Multiple IDs
    if dln.size(catalogid)>1:
        ids = ','.join(np.array(catalogid).astype(str))
        sql += " in ("+ids+")"
    # Single ID
    else:
        if type(catalogid)==np.ndarray or type(catalogid)==list:
            ids = str(catalogid[0])
        else:
            ids = str(catalogid)
        sql += "="+ids

    res = db.query(sql=sql,fmt="table")    
    db.close()
    
    if len(res)==0:
        return []
    else:
        _,ind1,ind2 = np.intersect1d(catalogid,res['catalogid'],return_indices=True)
        data = Table(np.zeros(dln.size(catalogid),dtype=res.dtype))
        if len(ind1)>0:
            for c in res.dtype.names:
                data[c][ind1] = res[c][ind2]
        if len(ind1) != dln.size(catalogid):
            print(len(catalogid)-len(ind1),' rows missing SDSS_IDs')
    
    return data

def gethealpix(ra,dec):
    """ Get healpix with coordinates, should use ra_sdss_id/dec_sdss_id. """
    rr = np.atleast_1d(ra)
    dd = np.atleast_1d(dec)
    hpix = np.zeros(len(rr),int)-1
    for i in range(len(rr)):
        if rr[i] < 0 or dd[i]<-100:
            continue
        hpix[i] = apload.coords2healpix(rr[i],dd[i])
    return hpix
        
def gettargeting(sdssid):
    """
    Get targeting information (targets, cartons, targeting flags) of sdss_ids.

    Parameters
    ----------
    sdssid : int or list of int
        sdss_ids.

    Returns
    -------
    data : astropy Table
        One row per input sdss_id, in the input order, with
        ``sdss5_target_pks``, ``sdss5_target_carton_pks``,
        ``sdss5_target_cartons``, ``sdss5_target_catalogids`` (comma-separated)
        and ``sdss5_target_flagshex``.  The column names keep their SDSS-5
        names, as in the apogee_drp tables and summary files.

    Notes
    -----
    With the SDSS-6 layout, ``targetdb.target`` has no ``pk``, so
    ``sdss5_target_pks`` holds the ``carton_to_target`` pks instead.  The
    targeting flags come from sdss_semaphore, whose carton bits are SDSS-5's;
    they are left empty for SDSS-6 databases until semaphore has SDSS-6
    cartons, rather than set from the wrong cartons.
    """

    db = apogeedb.DBSession()
    layout = dblayout(db)
    if dln.size(sdssid)==1:
        tomatch = "="+str(np.atleast_1d(sdssid)[0])
    else:
        tomatch = " in ("+','.join(np.char.array(sdssid).astype(str))+")"
    # SDSS-5 targets have a pk; SDSS-6 targets don't, so use carton_to_target's
    targetpk = 't.pk' if layout['target_pk'] else 'ct.pk'
    sql = "select s.sdss_id,"+\
          "STRING_AGG(DISTINCT "+targetpk+"::text,',') as sdss5_target_pks,"+\
          "STRING_AGG(ct.carton_pk::text,',') as sdss5_target_carton_pks,"+\
          "STRING_AGG(DISTINCT c.carton::text,',') as sdss5_target_cartons,"+\
          "STRING_AGG(DISTINCT t.catalogid::text,',') as sdss5_target_catalogids "+\
          "from targetdb.target as t "+\
          "join targetdb.carton_to_target as ct on "+target_join('t','ct',db)+" "+\
          "join targetdb.carton as c on c.pk = ct.carton_pk "+\
          "join catalogdb.sdss_id_flat as s on s.catalogid = t.catalogid "+\
          "where s.sdss_id"+tomatch+" "+\
          "group by s.sdss_id"
    res = db.query(sql=sql,fmt='table')
    db.close()

    # The results from the query will be out of order and
    # might be missing some rows
    data = Table(np.zeros(len(sdssid),dtype=res.dtype))
    _,ind1,ind2 = np.intersect1d(sdssid,res['sdss_id'],return_indices=True)
    if len(ind1)==0:
        return data
    for c in data.colnames:
        data[c][ind1] = res[c][ind2]
        
    # Use semaphore to create the targeting bitmasks
    data['sdss5_target_flagshex'] = np.zeros(len(data),(str,150))
    # semaphore's carton bits are SDSS-5's: SDSS-6 carton pks would set wrong bits
    if not layout['target_pk']:
        return data
    flags = TargetingFlags()
    all_carton_pks = [ attrs["carton_pk"] for bit, attrs in flags.mapping.items() ]
    for i in range(len(data)):
        if data['sdss_id'][i] == 0:
            continue
        if data['sdss5_target_carton_pks'][i] != '':
            # Remove dangling comma, not sure why this happens
            if data['sdss5_target_carton_pks'][i][-1]==',':
                 data['sdss5_target_carton_pks'][i] =  data['sdss5_target_carton_pks'][i][:-1]
            carton_pks = np.array(data['sdss5_target_carton_pks'][i].split(',')).astype(int)
            flags = TargetingFlags()
            for k in carton_pks:
                if k in all_carton_pks:
                    flags.set_bit_by_carton_pk(0,k)
            # the array is zero-padded at the end
            #data['sdss5_target_flags'][i,:flags.array.shape[1]] = flags.array[0,:]        
            # convert to hex string for easy storage in database
            flags_array = flags.array[0,:]
            flags_array_hex = ''.join('{:02x}'.format(x) for x in flags_array)
            data['sdss5_target_flagshex'][i] = flags_array_hex
        else:
            print('no sdss5_target_carton_pks for this star')
            
    return data
    
def getdesign(designid):
    """
    Get the APOGEE targets assigned in a design.

    Parameters
    ----------
    designid : int
        The design_id.

    Returns
    -------
    data : astropy Table
        One row per APOGEE assignment: ``catalogid``, ``version_id``, ``ra``,
        ``dec``, ``carton`` and ``program``.
    """

    db = apogeedb.DBSession()
    sql = "select t.catalogid,cat.version_id,t.ra,t.dec,c.carton,c.program "+\
          "from targetdb.carton_to_target as ct "+\
          "join targetdb.assignment as a on a.carton_to_target_pk=ct.pk "+\
          "join targetdb.instrument as i on i.pk=a.instrument_pk "+\
          "join targetdb.magnitude as m on m.carton_to_target_pk=a.carton_to_target_pk "+\
          "join targetdb.target as t on "+target_join('t','ct',db)+" "+\
          "join targetdb.carton as c on c.pk=ct.carton_pk "+\
          "join catalogdb.catalog as cat on cat.catalogid=t.catalogid "+\
          "where a.design_id="+str(designid)+" and i.label='APOGEE';"
    data = db.query(sql=sql,fmt="table")
    db.close()
    
    return data

def coords2catid(ra,dec,dcr=1.0):
    """
    Get the sdss_ids (and catalogids) of sources near ra/dec positions.

    Parameters
    ----------
    ra, dec : float or array of float
        Positions, in degrees.
    dcr : float, optional
        Match radius in arcsec.  Default 1.0.

    Returns
    -------
    data : astropy Table
        The matched sdss_ids, with ``sdss_id``, ``ra_sdss_id`` and
        ``dec_sdss_id``.  With the SDSS-5 layout these are the
        ``sdss_id_stacked`` rows (with ``catalogid21/25/31``); with the SDSS-6
        layout, one row per sdss_id with the matched ``catalogid`` and its
        ``version_id``.
    """

    db = apogeedb.DBSession()

    radlim = str(dcr/3600.0)
    ra = np.atleast_1d(ra)
    dec = np.atleast_1d(dec)
    nra = len(ra)
    coords = []
    for k in range(nra):
        coords.append( '('+str(ra[k])+','+str(dec[k])+')' )
    vals = ','.join(coords)
    ctable = '(VALUES '+vals+' ) as v'
    if dblayout(db)['sdss_id_stacked']:
        # SDSS-5: q3c query on catalogdb.sdss_id_stacked
        sql = 'select s.* from '+ctable+',catalogdb.sdss_id_stacked as s'
        sql += ' where q3c_join(v.column1,v.column2,s.ra_sdss_id,s.dec_sdss_id,'+radlim+') LIMIT 1000000'
    else:
        # SDSS-6: sdss_id_flat has no position index, so match on catalogdb.catalog
        # (which has one) and take each catalogid's sdss_id, one row per sdss_id.
        # The match is MATERIALIZED so it runs first (milliseconds); joined
        # directly, the planner picks a plan that takes minutes.
        sql = 'with m as materialized (select c.catalogid from '+ctable+',catalogdb.catalog as c'
        sql += ' where q3c_join(v.column1,v.column2,c.ra,c.dec,'+radlim+'))'
        sql += ' select distinct on (f.sdss_id) f.sdss_id,f.ra_sdss_id,f.dec_sdss_id,'
        sql += 'f.catalogid,f.version_id from m'
        sql += ' join catalogdb.sdss_id_flat as f on f.catalogid=m.catalogid'
        sql += ' order by f.sdss_id,f.version_id desc LIMIT 1000000'
    # Turning this off improves q3c queries
    sql = 'set enable_seqscan=off; '+sql
        
    data = db.query(sql=sql,fmt="table")    
    db.close()

    return data

def checkbrightneighbors(sdssid,ra,dec):
    """ Check for bright neighbors that pollute the 2" fibers."""

    # Can use this for 2MASS sources
    # select original_ext_source_id,count(*) as occurances
    # from catalogdb.gaia_edr3_tmass_psc_xsc_best_neighbour
    # group by original_ext_source_id;

    # but we actually want to check for any bright, close neighbor
    # even if we targeted with gaia

    # Initialize the output table
    nsdssid = len(np.atleast_1d(sdssid))
    dt = [('sdssid',int),('ra',float),('dec',float),('xmatchcount',np.int16),
          ('brightneicount',np.int16),('brightneiflag',np.int16),('fluxfrac',np.float32)]
    data = Table(np.zeros(nsdssid,dtype=np.dtype(dt)))
    data['sdssid'] = sdssid
    data['ra'] = ra
    data['dec'] = dec
    
    db = apogeedb.DBSession()

    # First, count how many Gaia DR3 sources there are within 1"
    # of this position

    dcr = 1.0
    radlim = str(dcr/3600.0)
    ra = np.atleast_1d(ra)
    dec = np.atleast_1d(dec)
    coords = []
    for k in range(nsdssid):
        coords.append( '('+str(sdssid[k])+','+str(ra[k])+','+str(dec[k])+')' )
    vals = ','.join(coords)
    ctable = '(VALUES '+vals+' ) as v'
    # Subquery makes a temporary table from q3c coordinate query with catalogdb.catalog
    sql = 'select v.column1 as sdssid,count(*) as xmatchcount from '+ctable+',catalogdb.gaia_dr3_source as g'
    sql += ' where q3c_join(v.column2,v.column3,g.ra,g.dec,'+radlim+')'
    sql += ' group by sdssid LIMIT 1000000'
    # Turning this off improves q3c queries
    sql = 'set enable_seqscan=off; '+sql
    res = db.query(sql=sql,fmt="table")

    # No results
    if len(res)==0:
        print('No Gaia DR3 sources within 1 arcsec')
        db.close()
        return data
    
    # Put the information in the table
    _,ind1,ind2 = np.intersect1d(data['sdssid'],res['sdssid'],return_indices=True)
    if len(ind1)>0:
        data['xmatchcount'][ind1] = res['xmatchcount'][ind2]
            
    # Next, let's check each star with close neighbors in more detail
    bad, = np.where(data['xmatchcount']>1)

    for i in range(len(bad)):
        sql = 'select source_id,ra,dec,phot_g_mean_mag as gmag,'
        sql += 'q3c_dist(ra,dec,{:},{:})*3600 as dist '.format(data['ra'][bad[i]],data['dec'][bad[i]])
        sql += 'from catalogdb.gaia_dr3_source '
        sql += 'where q3c_radial_query(ra,dec,{:},{:},{:})'.format(data['ra'][bad[i]],data['dec'][bad[i]],dcr/3600.0)
        sql += ' order by dist'
        res = db.query(sql=sql,fmt='table')
        if len(res)<=1:
            continue
        res['gmag'][~np.isfinite(res['gmag'])] = 99.99  # deal with any NaNs
        data['brightneicount'][bad[i]] = len(res)-1        
        # Estimate the relative flux of the target and the neighbor in the fiber
        # Assume the first one (closest) is the source itself
        fratio = 10**((res['gmag'][0]-res['gmag'][1:])/2.5)
        # Take the spatial offset into account
        # If you calculate the intersection of a 2D Gaussian (sigma=1") with a 2" diameter circle
        # and the fraction of flux that enters the circle, this follows a Gaussian with
        # sigma=1.13".  This is *relative" to no offset which of course doesn't fully fill the circle
        fratio *= np.exp(-0.5*res['dist'][1:]**2/1.13**2)
        totfratio = np.sum(fratio)  # total flux fraction, in case there are multiple ones
        data['fluxfrac'][bad[i]] = totfratio
        # Flag based on flux fration
        # >=1     1
        # >=0.5   2
        # >=0.1   3
        # >=0.05  4
        # >=0.01  5
        brightneiflag = 0
        if totfratio>=1.0:
            brightneiflag = 1
        elif totfratio>=0.5:
            brightneiflag = 2
        elif totfratio>=0.1:
            brightneiflag = 3
        elif totfratio>=0.05:
            brightneiflag = 4
        elif totfratio>=0.01:
            brightneiflag = 5            
        data['brightneiflag'][bad[i]] = brightneiflag
    
    db.close()

    return data

def skycheck(ra,dec):
    """
    Check if we can use an unassigned fiber at these positions
    as a sky fiber.
    """

    # but we actually want to check for any bright, close neighbor
    # even if we targeted with gaia

    # Initialize the output table
    nsdssid = len(np.atleast_1d(ra))
    dt = [('sdssid',int),('ra',float),('dec',float),('xmatchcount',np.int16),
          ('brightneicount',np.int16),('brightneiflag',np.int16),('fluxfrac',np.float32)]
    data = Table(np.zeros(nsdssid,dtype=np.dtype(dt)))
    data['id'] = np.arange(len(data))+1
    data['ra'] = ra
    data['dec'] = dec
    
    db = apogeedb.DBSession()

    # First, count how many Gaia DR3 sources there are within 5"
    # of this position

    dcr = 5.0
    radlim = str(dcr/3600.0)
    ra = np.atleast_1d(ra)
    dec = np.atleast_1d(dec)
    coords = []
    for k in range(nsdssid):
        coords.append( '('+str(sdssid[k])+','+str(ra[k])+','+str(dec[k])+')' )
    vals = ','.join(coords)
    ctable = '(VALUES '+vals+' ) as v'
    # Subquery makes a temporary table from q3c coordinate query with catalogdb.catalog
    sql = 'select v.column1 as sdssid,count(*) as xmatchcount from '+ctable+',catalogdb.gaia_dr3_source as g'
    sql += ' where q3c_join(v.column2,v.column3,g.ra,g.dec,'+radlim+')'
    sql += ' group by sdssid LIMIT 1000000'
    # Turning this off improves q3c queries
    sql = 'set enable_seqscan=off; '+sql
    res = db.query(sql=sql,fmt="table")

    # No results
    if len(res)==0:
        print('No Gaia DR3 sources within 5 arcsec')
        db.close()
        return data
    
    # Put the information in the table
    _,ind1,ind2 = np.intersect1d(data['id'],res['id'],return_indices=True)
    if len(ind1)>0:
        data['xmatchcount'][ind1] = res['xmatchcount'][ind2]
            
    # Next, let's check each position with close neighbors in more detail
    bad, = np.where(data['xmatchcount']>1)

    for i in range(len(bad)):
        sql = 'select source_id,ra,dec,phot_g_mean_mag as gmag,'
        sql += 'q3c_dist(ra,dec,{:},{:})*3600 as dist '.format(data['ra'][bad[i]],data['dec'][bad[i]])
        sql += 'from catalogdb.gaia_dr3_source '
        sql += 'where q3c_radial_query(ra,dec,{:},{:},{:})'.format(data['ra'][bad[i]],data['dec'][bad[i]],dcr/3600.0)
        sql += ' order by dist'
        res = db.query(sql=sql,fmt='table')
        if len(res)<=1:
            continue
        res['gmag'][~np.isfinite(res['gmag'])] = 99.99  # deal with any NaNs
                           
        # Estimate Hmag using color-color relationship
        # G-H as a function of G-RP, determined using APOGEE stars
        # coef1 = np.array([ 4.11230869, -0.6752835 ])
        # coef2 = np.array([ 1.04074513,  2.33325908, -0.01339426])
        # coef3 = np.array([ 0.3279905 ,  0.28292441,  2.83800045, -0.1040489 ])
        # valid for  -0.2 < G-RP < 2.4
        # the average color of the APOGEE stars is G-RP=0.98
        # the average Gaia DR3 color for G<20 is G-RP=0.79
        coef = np.array([ 0.3279905 ,  0.28292441,  2.83800045, -0.1040489 ])
        res['grp'] = 0.80
        gd, = np.where(np.isfinite(res['gmag']) & (res['gmag']<50) &
                       np.isfinite(res['rpmag']) & (res['rpmag']<50))
        if len(gd)>0:
            res['grp'][gd] = res['gmag'][gd]-res['rpmag'][gd]
        res['hmag'] = res['gmag']
        gh = np.polyfit(coef,res['grp'])
        # G-H = fxn(G-RP)
        # H = G-fxn(G-RP)
        hmag = res['gmag'] - gh

        
        
        import pdb; pdb.set_trace()
        
                           
        data['brightneicount'][bad[i]] = len(res)-1        
        # Estimate the relative flux of the target and the neighbor in the fiber
        # Assume the first one (closest) is the source itself
        fratio = 10**((res['gmag'][0]-res['gmag'][1:])/2.5)
        # Take the spatial offset into account
        # If you calculate the intersection of a 2D Gaussian (sigma=1") with a 2" diameter circle
        # and the fraction of flux that enters the circle, this follows a Gaussian with
        # sigma=1.13".  This is *relative" to no offset which of course doesn't fully fill the circle
        fratio *= np.exp(-0.5*res['dist'][1:]**2/1.13**2)
        totfratio = np.sum(fratio)  # total flux fraction, in case there are multiple ones
        data['fluxfrac'][bad[i]] = totfratio
        # Flag based on flux fration
        # >=1     1
        # >=0.5   2
        # >=0.1   3
        # >=0.05  4
        # >=0.01  5
        brightneiflag = 0
        if totfratio>=1.0:
            brightneiflag = 1
        elif totfratio>=0.5:
            brightneiflag = 2
        elif totfratio>=0.1:
            brightneiflag = 3
        elif totfratio>=0.05:
            brightneiflag = 4
        elif totfratio>=0.01:
            brightneiflag = 5            
        data['brightneiflag'][bad[i]] = brightneiflag
    
    db.close()

    return data


def sdssidcatalogquery(sdssid,table):
    """
    Query catalogs using sdss_id_to_catalog
    """

    db = apogeedb.DBSession()

    tic_colarr = ['twomass','jmag','e_jmag','hmag','e_hmag','kmag','e_kmag','twomflag',
                  'gaia','pmra','e_pmra','pmdec','e_pmdec','plx','e_plx','gaiamag',
                  'e_gaiamag','gaiabp','e_gaiabp','gaiarp','e_gaiarp']
    tic_cols = ','.join(tic_colarr)
    tmass_colarr = ['designation as twomass','ra as twomass_ra','decl as twomass_dec',
                    'j_m as jmag','j_cmsig as e_jmag','h_m as hmag',
                    'h_cmsig as e_hmag','k_m as kmag','k_cmsig as e_kmag','ph_qual as twomflag']
    tmass_cols = ','.join(tmass_colarr)
    gaia_colarr = ['source_id as gaia_sourceid','ra as gaia_ra','dec as gaia_dec',
                   'pmra as gaia_pmra','pmra_error as gaia_pmra_error','pmdec as gaia_pmdec',
                   'pmdec_error as gaia_pmdec_error','parallax as gaia_plx',
                   'parallax_error as gaia_plx_error','phot_g_mean_mag as gaia_gmag',
                   '2.5*log(1+1/phot_g_mean_flux_over_error) as gaia_gerr','phot_bp_mean_mag as gaia_bpmag',
                   '2.5*log(1+1/phot_bp_mean_flux_over_error) as gaia_bperr','phot_rp_mean_mag as gaia_rpmag',
                   '2.5*log(1+1/phot_rp_mean_flux_over_error) as gaia_rperr']
    gaia_cols = ','.join(gaia_colarr[:10])
    gaia_cols += ',2.5*log(1+1/phot_g_mean_flux_over_error) as gaia_gerr,phot_bp_mean_mag as gaia_bpmag'
    gaia_cols += ',2.5*log(1+1/phot_bp_mean_flux_over_error) as gaia_bperr,phot_rp_mean_mag as gaia_rpmag'
    gaia_cols += ',2.5*log(1+1/phot_rp_mean_flux_over_error) as gaia_rperr'    

    # Get the xmatch IDs first
    #  this returns the results in the correct order
    idata = getxmatchids(sdssid)
    
    if table=='tic' or table=='ticv8' or table=='tic_v8':
        tablename = 'tic_v8'
        cols = tic_cols
        sqlidname = 'id'
        idname = 'tic_v8_id'
        ids = idata[idname]
        cols += ','+sqlidname+' as '+idname  # always return id/key        
        sql = "select "+cols+" from catalogdb.tic_v8"
    elif table=='tmass' or table=='twomass' or table=='twomass_psc':
        tablename = 'twomass_psc'
        cols = tmass_cols
        sqlidname = 'pts_key'
        idname = 'twomass_psc_pts_key'
        ids = idata[idname]
        cols += ','+sqlidname+' as '+idname  # always return id/key        
        sql = "select "+cols+" from catalogdb.twomass_psc"
    elif table=='gaiadr2' or table=='gaia_dr2' or table=='gaia_dr2_source':
        tablename = 'gaia_dr2_source'
        cols = gaia_cols
        sqlidname = 'source_id'
        idname = 'gaia_dr2_source_id'
        ids = idata[idname]
        cols += ','+sqlidname+' as '+idname  # always return id/key        
        sql = "select "+cols+",'dr2' as gaia_release from catalogdb.gaia_dr2_source"
    elif table=='gaiadr3' or table=='gaia_dr3' or table=='gaia_dr3_source':
        tablename = 'gaia_dr3_source'        
        cols = gaia_cols
        sqlidname = 'source_id'
        idname = 'gaia_dr3_source_id'
        ids = idata[idname]
        cols += ','+sqlidname+' as '+idname  # always return id/key
        sql = "select "+cols+",'dr3' as gaia_release from catalogdb.gaia_dr3_source"
    else:
        raise ValueError(str(table)+' not supported')

    # Initializing the output table
    nsdssid = len(np.atleast_1d(sdssid))
    coldata = db.query(sql=sql+' limit 1',fmt='table')  # Get column names/dtypes
    data = Table(np.zeros(nsdssid,dtype=coldata.dtype))
    # Initialize to nans
    for c in data.colnames:
        if data[c].dtype.kind == 'f':
            data[c] = np.nan
        elif data[c].dtype.kind == 'i':
            data[c] = -9999
    data['sdss_id'] = sdssid
    data[tablename+'_match'] = False
    # Add the id for this catalog to table
    data[idname] = ids
    
    # Need good ids
    #  all the IDs returned by getxmatchids() are strings
    gdid, = np.where(data[idname] != '')
    # No good ids to match
    if len(gdid)==0:
        db.close()
        return data
    
    # Multiple IDs
    sql += " where "+sqlidname
    if len(gdid)>1:
        sql += " in (" + ','.join(np.array(ids[gdid]).astype(str)) + ")"
    # Single ID
    else:
        sql += "=" + str(ids[gdid[0]])

    # Do the query
    res = db.query(sql=sql,fmt="table")
    db.close()
    
    # Insert the query results into the output table
    _,ind1,ind2 = np.intersect1d(data[idname][gdid],res[idname],return_indices=True)
    if len(ind1)==0:
        return data
    copycols = res.colnames  # columns to copy over
    copycols.remove(idname)  
    for c in copycols:
        data[c][gdid[ind1]] = res[c][ind2]
    data[tablename+'_match'][gdid[ind1]] = True
    
    return data


def getdata(catid=None,ra=None,dec=None,designid=None,dcr=1.0,
            table='tmass,gaiadr3'):
    """
    Get catalogdb data for objects.  You can either query by
    catalogid or by coordinates (ra/dec).

    Parameters
    ----------
    catid : list
       List or array of catalogids.
    ra : numpy float array
       Array of RA values (need DEC as well). 
    dec : numpy float array
       Array of DEC values.
    dcr : float, optional
       Search radius in arcsec.  Default is 1". 
    table : str, optional
       Table to search.  Can be a comma-separated list.
         Options are "tic", "tmass", "gaiadr2", or "gaiadr3".
         Default is 'tmass,gaiadr3'.

    Returns
    -------
    data : table
       A table of catalogdb information.

    Examples
    --------

    Query using catalogids:
    catalogstr = getdata(catid=catalogids) 

    Query using coordinates:
    catalogstr = getdata(ra=ra,dec=dec)

    """

    # Always get version31 catalogids and sdss_id for all stars
    # Using catalogids
    if catid is not None:
        catid = np.atleast_1d(catid).tolist()
        ddata = getcatalog(catid)
        if len(ddata)==0:
            return []
        sdata = getsdssid(catid)
        if len(sdata)>0:
            del sdata[['catalogid','version_id']]
            data = hstack((ddata,sdata))
        else:
            data = ddata
    # Using designid
    elif designid is not None:
        ddata = getdesign(designid)
        if len(ddata)==0:
            return []
        sdata = getsdssid(ddata['catalogid'].tolist())
        del sdata[['catalogid','version_id']]
        # we can just combine them, they are guaranteed to be matched
        data = hstack((ddata,sdata))
    # Using coordinates
    elif ra is not None and dec is not None:
        data = coords2catid(ra,dec)
    else:
        raise ValueError('Need catid, designid, ra+dec or sdssid')

    # No results
    if len(data)==0:
        print('No results.  Returning')
        return Table(np.array([]))
    
    # No sdss_id
    if len(data)>0 and 'sdss_id' not in data.colnames:
        print('No sdss_id.  Returning')
        return data
    
    # Get healpix
    data['healpix'] = gethealpix(data['ra_sdss_id'],data['dec_sdss_id'])
        
    # Get targeting information
    data['sdss5_target_pks'] = 1000*' '
    data['sdss5_target_carton_pks'] = 1000*' '
    data['sdss5_target_catalogids'] = 1000*' '
    data['sdss5_target_cartons'] = 1000*' '            
    data['sdss5_target_flagshex'] = np.zeros(len(data),(str,150))
    tout = gettargeting(data['sdss_id'].tolist())
    _,ind1,ind2 = np.intersect1d(data['sdss_id'],tout['sdss_id'],
                                 return_indices=True)
    if len(ind1)>0:
        data['sdss5_target_pks'][ind1] = tout['sdss5_target_pks'][ind2]
        data['sdss5_target_catalogids'][ind1] = tout['sdss5_target_catalogids'][ind2]
        data['sdss5_target_carton_pks'][ind1] = tout['sdss5_target_carton_pks'][ind2]
        data['sdss5_target_cartons'][ind1] = tout['sdss5_target_cartons'][ind2]
        data['sdss5_target_flagshex'][ind1] = tout['sdss5_target_flagshex'][ind2]

    # Now query the catalogs
    tables = table.split(',')
    # Query all the tables and merge results
    for t in tables:
        res = sdssidcatalogquery(data['sdss_id'],t)
        # the results are returned in the correct order
        # Add new columns to "data"
        newcols = [c for c in res.colnames if c not in data.colnames]
        for c in res.colnames:
            if c not in data.colnames:
                data[c] = res[c]

    # Check for close neighbors
    neidata = checkbrightneighbors(data['sdss_id'],data['ra_sdss_id'],data['dec_sdss_id'])
    data['brightneicount'] = neidata['brightneicount']
    data['brightneiflag'] = neidata['brightneiflag']
    data['brightneifluxfrac'] = neidata['fluxfrac']    
                
    return data
