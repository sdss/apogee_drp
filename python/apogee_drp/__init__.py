# encoding: utf-8

from __future__ import division
from __future__ import print_function
from __future__ import absolute_import
from __future__ import unicode_literals

import os
import yaml

# Inits the logging system. Only shell logging, and exception and warning catching.
# File logging can be started by calling log.start_file_logger(name).
#from .misc import log


def merge(user, default):
    """Merges a user configuration with the default one."""

    if isinstance(user, dict) and isinstance(default, dict):
        for kk, vv in default.items():
            if kk not in user:
                user[kk] = vv
            else:
                user[kk] = merge(user[kk], vv)

    return user


NAME = 'apogee_drp'


# Loads config
config = yaml.load(open(os.path.dirname(__file__) + '/etc/{0}.yml'.format(NAME)),Loader=yaml.FullLoader)

# If there is a custom configuration file, updates the defaults using it.
custom_config_fn = os.path.expanduser('~/.{0}/{0}.yml'.format(NAME))
if os.path.exists(custom_config_fn):
    config = merge(yaml.load(open(custom_config_fn)), config)


__version__ = '0.1.0'


def dailylsf_enabled():
    """Whether the daily pipeline builds and uses DailyLSF files.

    The ``dailylsf`` setting of the configuration (default False), unless
    the environment variable ``APOGEE_DRP_DAILYLSF`` is set (1/true/yes
    turns it on, anything else off).

    Returns
    -------
    bool
    """
    value = os.environ.get('APOGEE_DRP_DAILYLSF')
    if value is not None:
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(config.get('dailylsf', False))


#: Sky-subtraction methods (:func:`apogee_drp.apred.visit.sky.sky_subtract`).
SKYSUB_METHODS = ('nearest', 'airglow', 'rows', 'hybrid')


def skysub_method():
    """The sky-subtraction method ap1dvisit uses.

    The ``skysub`` setting of the configuration (default ``'nearest'``,
    the production APSKYSUB method), unless the environment variable
    ``APOGEE_DRP_SKYSUB`` is set.  An apPlan ``skysub`` keyword overrides
    both for that visit (:meth:`apogee_drp.apred.visit.visit.Visit.from_planfile`).

    Returns
    -------
    str
        One of :data:`SKYSUB_METHODS`.

    Raises
    ------
    ValueError
        If the setting is not a known method.
    """
    value = os.environ.get('APOGEE_DRP_SKYSUB')
    if value is None or not value.strip():
        value = config.get('skysub', 'nearest')
    value = str(value).strip().lower()
    if value not in SKYSUB_METHODS:
        raise ValueError(f'skysub must be one of {SKYSUB_METHODS}, not {value!r}')
    return value


def fpiwave_method(observatory):
    """Which FPI wavelength solution the daily pipeline writes to apWaveFPI.

    'lines' (the line-by-line solution, fpi.fpiwavesol) or 'physical' (the
    comb model, apred/fpiphys.py), per observatory.  The ``fpiwave`` setting
    of the configuration (a dict keyed by 'apo' and 'lco'; default 'lines'),
    unless the environment variable ``APOGEE_DRP_FPIWAVE`` is set: either one
    method for both ("physical") or per observatory ("apo=physical,lco=lines").

    Parameters
    ----------
    observatory : str
        'apo' or 'lco'.

    Returns
    -------
    str
        'lines' or 'physical'.
    """
    obs = observatory.lower()[:3]
    value = os.environ.get('APOGEE_DRP_FPIWAVE')
    method = None
    if value is not None and value.strip() != '':
        for item in value.split(','):
            item = item.strip().lower()
            if '=' in item:
                k, v = [t.strip() for t in item.split('=', 1)]
                if k == obs:
                    method = v
            else:
                method = item
    if method is None:
        setting = config.get('fpiwave', 'lines')
        method = setting.get(obs, 'lines') if isinstance(setting, dict) else setting
    method = str(method).strip().lower()
    if method not in ('lines', 'physical'):
        raise ValueError('fpiwave must be "lines" or "physical", not ' + repr(method))
    return method
